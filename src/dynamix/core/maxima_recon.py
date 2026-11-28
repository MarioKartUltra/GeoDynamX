# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""A field rebuilt from a selected set of its 2-D WTMM maxima, on the Fourier side.

The inversion operator is the analysis transform itself (:class:`MaximaFrame`): the smoother's
θ̂(a·k) at every scale of the ladder (``smoothers.theta_hat``), the gradient wavelets
ψ̂_{a,x} = i·a·k_x·θ̂ and ψ̂_{a,y} = i·a·k_y·θ̂ with k in cycles per pixel, and the pad and pad
mode the analysis used, at 64 bits on the rfft half grid. The analysis keeps the real part of its
inverse transform, which is the Hermitian part of the multiplier; the Nyquist column of ψ̂_x (even
Nx) and row of ψ̂_y (even Ny) are therefore zeroed, which leaves the transform unchanged and makes
its adjoint exact. The extension P onto the padded torus is a gather over ``np.pad``'s index map
and its adjoint P* the scatter-add over the same map.

The coarse channel S is pinned, never solved for: as data on every pixel it would make the
problem full-rank (a Gaussian low-pass has no zeros) and leave every selection effect to where the
solver stops. Under the canonical dual its share of the field is
f_c = C F⁻¹[c_L Φ̂(a_n k) F S / D], D = c_L Φ̂(a_n k)² + Σ_a |ψ̂_a|², c_L = n_voice/(4 ln 2) (the
Gaussian's discrete Calderón weight), Φ̂ the smoother where θ̂(0) = 1 and the envelope of the
Mexican pair; every division by D is a pseudo-inverse, so a frequency no row sees is absent. S is
the field's low-pass at the top scale (``low_pass``), that low-pass sampled every b pixels and
trig-interpolated back with the M–Z tool's decode (``thumbnail``), or the field's mean
(``mean_only``).

The detail f_d is fitted to the kept coefficients of the field the analysis read, each level's
rows scaled by a, by CGLS from zero: with no prior (``atoms``, the minimum-norm detail, the
orthogonal projection onto the kept atoms) or over Mallat and Zhong's Sobolev norm of the
transform (``mz_sobolev``, their per-component derivative at the width-matched scale c·a). The
third method (``mz_pocs``) is Mallat and Zhong's alternation on the continuous frame: the M–Z
tool's P_Γ on each kept level (its sinh interpolation along the torus rows for the x component,
along the columns for the y), then the exact projection onto the frame's range with S pinned; it
returns the iterate with the smallest constraint residual. The representation is not unique: the
method decides what fills between the kept atoms.
"""
from __future__ import annotations

import functools

import numpy as np

from dynamix.core import fft_policy
from dynamix.core.mz_edges import (_CONVERGED_REL, _PGAMMA_BUDGET, _fourier_upsample_torus,
                                   _mirror2d, _pgamma_apply, _pgamma_operator, _recon_status,
                                   _row_major, _snr_db)
from dynamix.core.smoothers import theta_hat
from dynamix.core.wtmm_backend import PAD_MODES, ComputeCancelled, _nms_extrema_scale

__all__ = ["COARSE", "METHODS", "MaximaFrame", "consistency", "reconstruct"]

METHODS = ("atoms", "mz_sobolev", "mz_pocs")
COARSE = ("low_pass", "thumbnail", "mean_only")

#: Mallat and Zhong's dyadic scale 2^j against the app's a, matched by kernel width: their
#: smoother's σ = 2^j/√12 against σ_a = a/(π√2).
WIDTH_MATCH = np.sqrt(6.0) / np.pi
#: CGLS stops: the data misfit ‖r‖/‖d′‖ under ``atoms``, the stacked system's normal residual
#: under ``mz_sobolev``.
ATOMS_TOL = 1e-4
SOBOLEV_TOL = 1e-6
#: The fraction of its largest value under which D counts as zero: a frequency the ladder and the
#: coarse channel see that weakly is absent, since the dual would amplify whatever P_Γ leaves there
#: by up to 1/√D (the Gaussian ladder's D is about θ̂(a_1 k)² of its peak, so this keeps the band
#: where the finest smoother is above about 3 %).
_D_FLOOR = 1e-3
#: The Gaussian kernel width per unit scale, σ_a = a/(π√2).
_SIGMA_PER_SCALE = 1.0 / (np.pi * np.sqrt(2.0))
#: The coarse envelope of a band-pass smoother.
_ENVELOPE = {"mexican": "gaussian", "q_mexican": "q_gaussian"}


class MaximaFrame:
    """The analysis transform of a (ny, nx) field at ``scales`` (px) with ``wavelet`` and its
    ``smoother_params``, extended by ``pad`` px in ``pad_mode`` (``wtmm_backend.PAD_MODES``), as
    a 64-bit linear operator with its adjoint and the coarse channel of the ladder's top."""

    def __init__(self, shape, scales, wavelet, smoother_params, n_voice, pad, pad_mode):
        if pad_mode not in PAD_MODES:
            raise ValueError(f"unknown pad_mode {pad_mode!r}; expected one of {tuple(PAD_MODES)}")
        ny, nx = (int(v) for v in shape[:2])
        np_mode = PAD_MODES[pad_mode]
        pad = 0 if np_mode is None else max(0, int(pad))
        self.shape = (ny, nx)
        self.scales = np.asarray(scales, dtype=np.float64)
        self.wavelet, self.smoother_params = wavelet, smoother_params
        self.n_voice = int(n_voice)
        self.pad, self.pad_mode = pad, pad_mode
        self.torus = (ny + 2 * pad, nx + 2 * pad)
        self.crop = (slice(pad, pad + ny), slice(pad, pad + nx))
        index = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)
        if pad:
            index = (np.pad(index, pad, mode="constant", constant_values=-1)
                     if np_mode == "constant" else np.pad(index, pad, mode=np_mode))
        self._index = index.ravel()
        self._valid = self._index >= 0
        self._fft = fft_policy.double()
        Ny, Nx = self.torus
        half = (Ny, Nx // 2 + 1)
        self._kx = np.broadcast_to(np.fft.rfftfreq(Nx)[None, :], half).copy()
        self._ky = np.broadcast_to(np.fft.fftfreq(Ny)[:, None], half).copy()
        # the odd multipliers' wavenumbers with the Nyquist lines zeroed (their Hermitian part)
        self._kxs, self._kys = self._kx.copy(), self._ky.copy()
        if Nx % 2 == 0:
            self._kxs[:, -1] = 0.0
        if Ny % 2 == 0:
            self._kys[Ny // 2, :] = 0.0
        self._theta = [theta_hat(wavelet, smoother_params, a * self._kx, a * self._ky)
                       for a in self.scales]
        self.c_L = self.n_voice / (4.0 * np.log(2.0))
        top = self.scales[-1]
        envelope = _ENVELOPE.get(wavelet)
        self.phi_hat = (self._theta[-1] if envelope is None else
                        theta_hat(envelope, smoother_params if envelope != "gaussian" else None,
                                  top * self._kx, top * self._ky))
        gram = np.zeros(half)
        for j in range(len(self.scales)):
            rx, ry = self._real_psi(j)
            gram += rx * rx + ry * ry
        self.gram_wavelets = gram
        self.gram_total = self.c_L * self.phi_hat ** 2 + gram
        seen = self.gram_total > _D_FLOOR * self.gram_total.max()
        self._dinv = np.where(seen, 1.0 / np.where(seen, self.gram_total, 1.0), 0.0)
        self.coarse_weight = self.c_L * self.phi_hat ** 2 * self._dinv
        self.stride = max(1, int(round(2.0 * top * _SIGMA_PER_SCALE)))

    # -- the transform ---------------------------------------------------------------------
    def _real_psi(self, j):
        """``(r_x, r_y)`` of level ``j``, real, with ψ̂_{a,x} = i·r_x and ψ̂_{a,y} = i·r_y."""
        a = self.scales[j]
        return a * self._kxs * self._theta[j], a * self._kys * self._theta[j]

    def _rfft(self, a):
        return self._fft.rfft2(a)

    def _irfft(self, a):
        return self._fft.irfft2(a, s=self.torus)

    def extend(self, f) -> np.ndarray:
        """P: the field on the padded torus, as the analysis pads it."""
        f = np.asarray(f, dtype=np.float64)
        if not self.pad:
            return f.copy()
        return np.where(self._valid, f.ravel()[self._index], 0.0).reshape(self.torus)

    def fold(self, g) -> np.ndarray:
        """P*: a torus array folded back onto the field, each pad pixel added to its source."""
        g = np.asarray(g, dtype=np.float64)
        if not self.pad:
            return g.copy()
        ny, nx = self.shape
        return np.bincount(self._index[self._valid], weights=g.ravel()[self._valid],
                           minlength=ny * nx).reshape(ny, nx)

    def forward(self, f, levels=None) -> np.ndarray:
        """W f: ``dx + i·dy`` per level, (n, ny, nx) complex; only ``levels`` (all by default)
        computed, the others zero."""
        F = self._rfft(self.extend(f))
        out = np.zeros((len(self.scales),) + self.shape, dtype=np.complex128)
        for j in range(len(self.scales)) if levels is None else levels:
            rx, ry = self._real_psi(j)
            out[j] = (self._irfft(F * (1j * rx))[self.crop]
                      + 1j * self._irfft(F * (1j * ry))[self.crop])
        return out

    def adjoint(self, g) -> np.ndarray:
        """W* g for ``g`` shaped as :meth:`forward`'s output (the real part the x rows, the
        imaginary part the y rows)."""
        g = np.asarray(g)
        acc = np.zeros(self._kx.shape, dtype=np.complex128)
        plane = np.zeros(self.torus)
        for j in range(len(self.scales)):
            rx, ry = self._real_psi(j)
            plane[self.crop] = g[j].real
            acc -= 1j * rx * self._rfft(plane)
            plane[self.crop] = g[j].imag
            acc -= 1j * ry * self._rfft(plane)
        return self.fold(self._irfft(acc))

    def carried(self, mask) -> np.ndarray:
        """The torus positions a field mask's constraints sit at: its own pixels, and under
        ``reflect`` their mirror images in the pad. ``edge_pad`` carries none into the pad (its
        index map copies one boundary pixel across the whole pad), nor does ``zero_pad``."""
        mask = np.asarray(mask, dtype=bool)
        if not self.pad:
            return mask.copy()
        if self.pad_mode == "reflect":
            return np.where(self._valid, mask.ravel()[self._index], False).reshape(self.torus)
        out = np.zeros(self.torus, dtype=bool)
        out[self.crop] = mask
        return out

    @functools.cached_property
    def sobolev_symbol(self) -> np.ndarray:
        """q(k) = Σ_a [|ψ̂_{a,x}|² (1 + (2π c a k_x)²) + |ψ̂_{a,y}|² (1 + (2π c a k_y)²)]: Mallat and
        Zhong's norm of the transform, the derivative per component, c the width match."""
        q = np.zeros(self._kx.shape)
        for j, a in enumerate(self.scales):
            rx, ry = self._real_psi(j)
            q += (rx * rx * (1.0 + (2.0 * np.pi * WIDTH_MATCH * a * self._kx) ** 2)
                  + ry * ry * (1.0 + (2.0 * np.pi * WIDTH_MATCH * a * self._ky) ** 2))
        return q

    def _full_sum(self, half) -> float:
        """The sum over the whole frequency grid of a symmetric symbol held on the half grid."""
        w = np.full(half.shape[1], 2.0)
        w[0] = 1.0
        if self.torus[1] % 2 == 0:
            w[-1] = 1.0
        return float(np.sum(half * w[None, :]))

    def prior_scale(self, counts) -> float:
        """tr(data Gram)/tr(Q) from the Fourier symbols and the kept count per level, so a prior
        weight w means the same on any ladder and kept set."""
        data = 0.0
        for j, (a, n) in enumerate(zip(self.scales, counts)):
            if n:
                rx, ry = self._real_psi(j)
                data += a * a * n * self._full_sum(rx * rx + ry * ry)
        return data / (self.shape[0] * self.shape[1] * self._full_sum(self.sobolev_symbol))

    # -- the coarse channel ----------------------------------------------------------------
    def low_pass(self, f0) -> np.ndarray:
        """S0 = F⁻¹[Φ̂(a_n k) F P f0] on the torus."""
        return self._irfft(self.phi_hat * self._rfft(self.extend(f0)))

    def pin(self, f0, mode) -> tuple:
        """``(S, c_L Φ̂ F S)``: the pinned coarse channel on the torus and its term of the dual's
        numerator. Under ``low_pass`` the term is c_L Φ̂² F P f0, formed without S's round trip,
        whose round-off the division by D would amplify where Φ̂ is small."""
        if mode not in COARSE:
            raise ValueError(f"unknown coarse share {mode!r}; choices: {COARSE}")
        if mode == "mean_only":
            S = np.full(self.torus, float(np.mean(f0)))
            return S, self.c_L * self.phi_hat * self._rfft(S)
        F = self._rfft(self.extend(f0))
        S = self._irfft(self.phi_hat * F)
        if mode == "low_pass":
            return S, self.c_L * self.phi_hat ** 2 * F
        S = self.extend(self.decode(self.sample(S[self.crop])))
        return S, self.c_L * self.phi_hat * self._rfft(S)

    def coarse(self, f0, mode) -> tuple:
        """``(S, f_c)``: the pinned coarse channel on the torus and its share of the field,
        C F⁻¹[c_L Φ̂ F S / D]."""
        S, term = self.pin(f0, mode)
        return S, self._irfft(term * self._dinv)[self.crop]

    def band_target(self, f0) -> np.ndarray:
        """What the rows can reach: F⁻¹[min(1, Λ + G_W/max G_W) F P f0], exact in periodic mode."""
        m = np.minimum(1.0, self.coarse_weight + self.gram_wavelets / self.gram_wavelets.max())
        return self._irfft(m * self._rfft(self.extend(f0)))[self.crop]

    def _advance(self, a, by: float) -> np.ndarray:
        """The periodic array ``a`` advanced by ``by`` samples on both axes: the Hermitian part of
        the phase, so the result is the real part of the full complex shift."""
        ny, nx = a.shape
        phase = np.exp(2j * np.pi * (np.fft.fftfreq(ny)[:, None] + np.fft.fftfreq(nx)[None, :])
                       * by)
        flip = phase[(-np.arange(ny)) % ny][:, (-np.arange(nx)) % nx]
        herm = 0.5 * (phase + np.conj(flip))
        return self._fft.irfft2(self._fft.rfft2(a) * herm[:, :nx // 2 + 1], s=a.shape)

    def sample(self, cs0) -> np.ndarray:
        """The coarse channel on the field taken at the centres kb + (b − 1)/2 of b × b blocks:
        mirrored (the half-sample mirror maps the centres onto each other), advanced by (b − 1)/2
        and taken every b-th sample; a grid b does not divide is reflect-extended to the next
        multiple first."""
        b = self.stride
        ny, nx = cs0.shape
        NY, NX = -(-ny // b) * b, -(-nx // b) * b
        c = np.asarray(cs0, dtype=np.float64)
        if (NY, NX) != (ny, nx):
            c = np.pad(c, ((0, NY - ny), (0, NX - nx)), mode="reflect")
        if b == 1:
            return c.copy()
        return self._advance(_mirror2d(c), (b - 1) / 2.0)[:NY:b, :NX:b]

    def decode(self, thumb) -> np.ndarray:
        """The M–Z tool's decode of a thumbnail: mirrored onto its own torus, trig-interpolated
        by b, delayed by (b − 1)/2 and cropped to the field."""
        b = self.stride
        ny, nx = self.shape
        if b == 1:
            return np.asarray(thumb, dtype=np.float64)[:ny, :nx].copy()
        with fft_policy.using(64):
            up = _fourier_upsample_torus(_mirror2d(np.asarray(thumb, dtype=np.float64)), b)
        return self._advance(up, -(b - 1) / 2.0)[:ny, :nx]


class _Stack:
    """The CGLS methods' operator on the field, [diag(a) R W ; √w B]: each kept level's x rows
    then its y rows at the kept pixels (row-major), then, with a prior weight, B = F⁻¹ √q F P
    over the whole torus."""

    def __init__(self, op: MaximaFrame, keeps, prior_weight: float = 0.0):
        self.op = op
        self.levels = [j for j, k in enumerate(keeps) if np.any(k)]
        self.idx = [np.flatnonzero(keeps[j]) for j in self.levels]
        self.data_rows = 2 * sum(i.size for i in self.idx)
        self.prior = np.sqrt(prior_weight * op.sobolev_symbol) if prior_weight > 0 else None
        self.rows = self.data_rows + (op.torus[0] * op.torus[1] if self.prior is not None else 0)

    def apply(self, f) -> np.ndarray:
        op = self.op
        F = op._rfft(op.extend(f))
        parts = []
        for j, idx in zip(self.levels, self.idx):
            for r in op._real_psi(j):
                parts.append(op.scales[j] * op._irfft(F * (1j * r))[op.crop].ravel()[idx])
        if self.prior is not None:
            parts.append(op._irfft(F * self.prior).ravel())
        return np.concatenate(parts) if parts else np.zeros(0)

    def adjoint(self, v) -> np.ndarray:
        op = self.op
        acc = np.zeros(op._kx.shape, dtype=np.complex128)
        plane = np.zeros(op.torus)
        field = np.zeros(op.shape[0] * op.shape[1])
        pos = 0
        for j, idx in zip(self.levels, self.idx):
            for r in op._real_psi(j):
                field[:] = 0.0
                field[idx] = op.scales[j] * v[pos:pos + idx.size]
                pos += idx.size
                plane[op.crop] = field.reshape(op.shape)
                acc -= 1j * r * op._rfft(plane)
        if self.prior is not None:
            acc += self.prior * op._rfft(np.asarray(v[pos:]).reshape(op.torus))
        return op.fold(op._irfft(acc))

    def data(self, coeffs) -> np.ndarray:
        """The right-hand side for coefficients shaped as :meth:`MaximaFrame.forward`'s output."""
        parts = []
        for j, idx in zip(self.levels, self.idx):
            a = self.op.scales[j]
            parts += [a * coeffs[j].real.ravel()[idx], a * coeffs[j].imag.ravel()[idx]]
        if self.prior is not None:
            parts.append(np.zeros(self.rows - self.data_rows))
        return np.concatenate(parts)


def _cgls(stack: _Stack, b, *, tol: float, on_normal: bool, max_iter: int, progress, cancel):
    """CGLS from zero on ``stack`` x = ``b``: ``(x, info)``, stopped at the data misfit
    ‖r_data‖/‖b_data‖ ≤ ``tol``, or with ``on_normal`` at the normal residual ‖Aᵀr‖/‖Aᵀb‖ ≤
    ``tol``, or at ``max_iter``."""
    x = np.zeros(stack.op.shape)
    r = np.array(b, dtype=np.float64)
    s = stack.adjoint(r)
    p = s.copy()
    gamma = float(np.dot(s.ravel(), s.ravel()))
    nb = float(np.linalg.norm(r[:stack.data_rows]))
    ns0 = np.sqrt(gamma)
    misfit = 0.0 if nb == 0 else 1.0
    normal = 0.0 if gamma == 0 else 1.0
    history, n_iter, converged = [], 0, gamma == 0
    while not converged and n_iter < max_iter:
        if cancel is not None and cancel():
            raise ComputeCancelled("reconstruction cancelled")
        q = stack.apply(p)
        qq = float(np.dot(q, q))
        if qq == 0:
            break
        alpha = gamma / qq
        x += alpha * p
        r -= alpha * q
        s = stack.adjoint(r)
        gamma_new = float(np.dot(s.ravel(), s.ravel()))
        n_iter += 1
        misfit = float(np.linalg.norm(r[:stack.data_rows])) / nb
        normal = np.sqrt(gamma_new) / ns0
        history.append(misfit)
        if progress is not None:
            progress(f"reconstruction {n_iter}/{max_iter}", n_iter / max_iter)
        converged = (normal if on_normal else misfit) <= tol
        p = s + (gamma_new / gamma) * p
        gamma = gamma_new
    return x, {"n_iter": n_iter, "status": "converged" if converged else "not converged",
               "resid": history, "misfit": misfit, "normal_resid": float(normal), "tol": tol}


def _pocs(op: MaximaFrame, f0, keeps, pinned, max_iter: int, progress, cancel):
    """Mallat and Zhong's alternation in field form, u ← V(S, P_Γ(T u)) from g = 0, on the torus.
    ``(img, info)``: the output C V(S, T u) of the iterate with the smallest constraint residual,
    its residual history and the M–Z tool's four-way status of the last. ``pinned`` is the
    coarse channel's term c_L Φ̂ F S (:meth:`MaximaFrame.pin`)."""
    crop = op.crop
    F0 = op._rfft(op.extend(f0))
    unkept = np.zeros(op._kx.shape)
    levels, spent, d2 = [], 0, 0.0
    for j in range(len(op.scales)):
        rx, ry = op._real_psi(j)
        if not np.any(keeps[j]):
            unkept += rx * rx + ry * ry
            continue
        gx, gy = op._irfft(F0 * (1j * rx)), op._irfft(F0 * (1j * ry))
        rows, cols = np.nonzero(op.carried(keeps[j]))
        m1, v1 = _row_major(rows, cols, gx[rows, cols], op.torus)
        m2, v2 = _row_major(cols, rows, gy[rows, cols], op.torus[::-1])
        fidx = np.flatnonzero(keeps[j])
        dx, dy = gx[crop].ravel()[fidx], gy[crop].ravel()[fidx]
        d2 += float(np.sum(dx * dx) + np.sum(dy * dy))
        s = WIDTH_MATCH * op.scales[j]
        spent += 2 * m1.size * 32
        cached = ((_pgamma_operator(m1, s), _pgamma_operator(m2, s))
                  if spent <= _PGAMMA_BUDGET else None)
        levels.append({"j": j, "s": s, "m1": m1, "v1": v1, "m2": m2, "v2": v2, "fidx": fidx,
                       "dx": dx, "dy": dy, "ops": cached})

    resid, best, u = [], (np.inf, None, 0), None
    status = "still improving"
    for it in range(1, max_iter + 2):
        if cancel is not None and cancel():
            raise ComputeCancelled("reconstruction cancelled")
        Fu = None if u is None else op._rfft(u)
        acc = None
        if it <= max_iter:
            acc = pinned.copy() if Fu is None else pinned + unkept * Fu
        r2 = 0.0
        for lv in levels:
            rx, ry = op._real_psi(lv["j"])
            if Fu is None:
                gx, gy = np.zeros(op.torus), np.zeros(op.torus)
            else:
                gx, gy = op._irfft(Fu * (1j * rx)), op._irfft(Fu * (1j * ry))
                ex = gx[crop].ravel()[lv["fidx"]] - lv["dx"]
                ey = gy[crop].ravel()[lv["fidx"]] - lv["dy"]
                r2 += float(np.dot(ex, ex) + np.dot(ey, ey))
            if acc is None:
                continue
            opx, opy = lv["ops"] or (_pgamma_operator(lv["m1"], lv["s"]),
                                     _pgamma_operator(lv["m2"], lv["s"]))
            gx = _pgamma_apply(gx, lv["v1"], opx)
            gy = _pgamma_apply(gy.T, lv["v2"], opy).T
            acc -= 1j * (rx * op._rfft(gx) + ry * op._rfft(gy))
        if u is not None:
            resid.append(float(np.sqrt(r2)))
            if resid[-1] < best[0]:
                best = (resid[-1], u, len(resid))
            if progress is not None:
                progress(f"reconstruction {len(resid)}/{max_iter}", len(resid) / max_iter)
            status = _recon_status(resid)
            if status in ("converged", "diverging"):
                break
        if acc is None:
            break
        u = op._irfft(acc * op._dinv)
    out = op._irfft((pinned + op.gram_wavelets * op._rfft(best[1])) * op._dinv)[crop]
    return out, {"n_iter": len(resid), "status": status, "resid": resid,
                 "resid_last": resid[-1], "best_iter": best[2],
                 "misfit": best[0] / np.sqrt(d2) if d2 > 0 else 0.0,
                 "tol": _CONVERGED_REL, "pgamma_width": float(WIDTH_MATCH)}


def reconstruct(f0, keeps, op: MaximaFrame, *, method: str = "atoms", log10_weight: float = -3.0,
                coarse: str = "low_pass", max_iter: int = 300, progress=None, cancel=None):
    """The field ``f0`` (the one the analysis read; NaN pixels filled with the finite mean, as
    the transform fills them) rebuilt from the coefficients at ``keeps`` (one (ny, nx) bool mask
    per level of ``op``) by ``method`` (:data:`METHODS`) over the coarse share ``coarse``
    (:data:`COARSE`). ``progress(msg, frac)`` reports per iteration and ``cancel()`` is checked
    between iterations (``ComputeCancelled``).

    Returns ``(img, diag)``: the (ny, nx) float64 reconstruction and ``method``, ``coarse`` (with
    ``b`` under ``thumbnail``), ``c_L``, ``n_iter``, ``status`` ("converged" or "not converged"
    under CGLS, the M–Z tool's four-way status under ``mz_pocs``), ``resid`` (the data misfit
    per iteration under CGLS, the constraint residual under ``mz_pocs``), ``misfit``, ``kept``
    (per level) and ``kept_fraction`` (of all coefficients), ``snr_db`` against the field and
    ``snr_band_db`` against :meth:`MaximaFrame.band_target` (``band_target`` "exact" without a
    pad, else "approximate"), invalid pixels left out of both; the CGLS methods add
    ``normal_resid``, ``tol``, ``weight`` and ``w_eff``, ``mz_pocs`` ``resid_last``,
    ``best_iter``, ``tol`` and ``pgamma_width`` (P_Γ's width over a)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choices: {METHODS}")
    if int(max_iter) < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter!r}")
    f0 = np.asarray(f0, dtype=np.float64)
    valid = np.isfinite(f0)
    if not valid.all():
        f0 = np.where(valid, f0, f0[valid].mean() if valid.any() else 0.0)
    keeps = [np.asarray(k, dtype=bool) for k in keeps]
    if len(keeps) != len(op.scales) or any(k.shape != op.shape for k in keeps):
        raise ValueError(f"keeps: one {op.shape} mask per level ({len(op.scales)}) expected")
    _S, pinned = op.pin(f0, coarse)
    fc = op._irfft(pinned * op._dinv)[op.crop]
    counts = [int(k.sum()) for k in keeps]
    diag = {"method": method, "coarse": coarse, "c_L": float(op.c_L), "kept": counts,
            "kept_fraction": sum(counts) / (len(counts) * op.shape[0] * op.shape[1])}
    if coarse == "thumbnail":
        diag["b"] = int(op.stride)
    max_iter = int(max_iter)
    if not any(counts):
        img, info = fc, {"n_iter": 0, "status": "converged", "resid": [], "misfit": 0.0}
    elif method == "mz_pocs":
        img, info = _pocs(op, f0, keeps, pinned, max_iter, progress, cancel)
    else:
        w_eff = 0.0
        if method == "mz_sobolev":
            w_eff = 10.0 ** float(log10_weight) * op.prior_scale(counts)
        stack = _Stack(op, keeps, w_eff)
        levels = stack.levels
        b = stack.data(op.forward(f0, levels) - op.forward(fc, levels))
        sobolev = method == "mz_sobolev"
        fd, info = _cgls(stack, b, tol=SOBOLEV_TOL if sobolev else ATOMS_TOL, on_normal=sobolev,
                         max_iter=max_iter, progress=progress, cancel=cancel)
        img = fc + fd
        info.update(weight=10.0 ** float(log10_weight) if sobolev else 0.0, w_eff=float(w_eff))
    diag.update(info)
    diag["snr_db"] = _snr_db(f0[valid], img[valid])
    diag["snr_band_db"] = _snr_db(op.band_target(f0)[valid], img[valid])
    diag["band_target"] = "exact" if op.pad == 0 else "approximate"
    return img, diag


def consistency(img, keeps, op: MaximaFrame, *, thresh: float = 1e-3,
                tie_rule: str = "asymmetric", invalid=None) -> dict:
    """The reconstruction re-read by one forward pass and the analysis's NMS maxima at the kept
    levels: ``still_maxima``, the fraction of kept points that are maxima of it, and
    ``new_maxima``, the count of its maxima that were not kept."""
    levels = [j for j, k in enumerate(keeps) if np.any(k)]
    if not levels:
        return {"still_maxima": None, "new_maxima": 0}
    W = op.forward(img, levels)
    still = new = total = 0
    for j in levels:
        dx, dy = W[j].real, W[j].imag
        found = np.zeros(op.shape, dtype=bool)
        e = _nms_extrema_scale(np.sqrt(dx * dx + dy * dy), np.arctan2(dy, dx), thresh=thresh,
                               invalid=invalid, radius=int(np.ceil(op.scales[j])),
                               tie_rule=tie_rule)
        found[e["y"], e["x"]] = True
        kept = np.asarray(keeps[j], dtype=bool)
        still += int(np.sum(found & kept))
        new += int(np.sum(found & ~kept))
        total += int(kept.sum())
    return {"still_maxima": still / total, "new_maxima": new}
