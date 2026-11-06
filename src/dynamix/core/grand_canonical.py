# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The grand-canonical multifractal formalism of Arnéodo, Bacry, Jaffard and Muzy 1997 (J. Stat.
Phys. 87, 179) on the cylinder leaders (spec 30 §3.10–§3.11).

Every cylinder carries its strongest coefficient, the leader ℓ, and the scale a* that coefficient
sits at. The two-parameter partition function weights the first to the q and the second to the μ
(their p; μ here, since p is the p-leaders' order and γ Touchette and Beck's):

    Z(q, μ, a) = Σ_cells w ℓ(x, a)^q a*(x, a)^μ ∼ a^{τ(q, μ)}                  (their eq. 57)
    D(h, β)    = min_{q, μ} ( q h + μ (1 + β) − τ(q, μ) )                     (their Theorem 6)

A cusp has a* = a and a chirp |x|^h sin(1/|x|^β) has a* ∝ a^{1+β}, so μ is conjugate to 1 + β. At
fixed β the spectrum is the Legendre transform in q of its own τ_β(q) = max_μ (τ(q, μ) − μ (1 + β)),
so a slice carries τ(q), h(q) = τ_β′(q) and D(q); at μ = 0 the column τ(q, 0) is the canonical τ(q)
and max_β D(h, β) is the ordinary D(h).

The sums run in log space and group the samples by the scale their supremum sits at, which takes
only the ladder's values: Z(q, μ, a) = Σ_i a_i^μ S_i(q) with S_i(q) the weighted sum of ℓ^q over the
samples whose a* is the ladder's a_i, so the μ grid costs nothing per sample. The group sums are a
numba kernel (lazy, ``cache=True``) with a numpy twin as its oracle.
"""
from __future__ import annotations

import numpy as np

__all__ = ["group_log_sums", "legendre_2d", "log2_partition", "projection", "slice_curves", "slice_spectrum",
           "tau_table"]

_KERNELS: dict = {}


def _group_sums_py(log_ell, group, weight, q_list, n_groups, out):
    """``out[k, i]`` = Σ_{samples s in group i} weight[s] · exp(q_k · log_ell[s]) · exp(−shift[k, i]),
    with the shift the group's largest q·log ℓ, so the sum stays finite; ``out`` arrives holding
    the shifts in ``out[k, i]`` and leaves holding the shifted sums."""
    n = log_ell.shape[0]
    for k in range(q_list.shape[0]):
        q = q_list[k]
        for s in range(n):
            i = group[s]
            if i >= 0:
                out[k, i] += weight[s] * np.exp(q * log_ell[s] - 0.0)


def _kernel():
    if not _KERNELS:
        try:
            from numba import njit
        except Exception:                                   # pragma: no cover
            _KERNELS["sums"] = _group_sums_py
        else:
            _KERNELS["sums"] = njit(cache=True)(_group_sums_py)
    return _KERNELS["sums"]


def group_log_sums(mods, sup_index, q_list, n_groups: int, weights=None, *, numpy_twin: bool = False) -> np.ndarray:
    """``log S_i(q)``, shape ``(n_q, n_groups)``: the natural log of Σ_{s: a*_s = a_i} w_s ℓ_s^q over one
    scale's samples (``mods`` the leaders, ``sup_index`` the ladder index of each one's supremum,
    −1 to leave a sample out), −inf for an empty group. Each group's sum is shifted by its largest
    q·ln ℓ before the exponentials so no q overflows."""
    ell = np.asarray(mods, dtype=np.float64)
    grp = np.asarray(sup_index, dtype=np.int64)
    q = np.asarray(q_list, dtype=np.float64)
    w = np.ones(ell.shape, dtype=np.float64) if weights is None else np.broadcast_to(np.asarray(weights, float), ell.shape).astype(np.float64)
    keep = np.isfinite(ell) & (ell > 0) & (grp >= 0) & (grp < n_groups)
    log_ell, grp, w = np.log(ell[keep]), grp[keep], w[keep]
    out = np.full((q.size, n_groups), -np.inf)
    if log_ell.size == 0:
        return out
    # the shift per (q, group): the group's largest q·ln ℓ
    shift = np.full((q.size, n_groups), -np.inf)
    for i in range(n_groups):
        m = grp == i
        if m.any():
            lo, hi = log_ell[m].min(), log_ell[m].max()
            shift[:, i] = np.where(q >= 0, q * hi, q * lo)
    sums = np.zeros((q.size, n_groups))
    if numpy_twin:
        for k in range(q.size):
            for i in range(n_groups):
                m = grp == i
                if m.any():
                    sums[k, i] = np.sum(w[m] * np.exp(q[k] * log_ell[m] - shift[k, i]))
    else:
        shifted = log_ell.copy()
        # the kernel takes an already shifted exponent per group: fold the shift into a per-sample
        # offset by running it once per q on (q·ln ℓ − shift[q, group]); the kernel loops over q itself
        for k in range(q.size):
            z = q[k] * shifted - shift[k, grp]
            row = np.zeros((1, n_groups))
            _kernel()(z, grp, w, np.ones(1), n_groups, row)
            sums[k] = row[0]
    with np.errstate(divide="ignore"):
        out = np.where(sums > 0, np.log(np.where(sums > 0, sums, 1.0)) + shift, -np.inf)
    return out


def log2_partition(mods_per_scale, sup_per_scale, scales, q_list, mu_list, weights_per_scale=None, *,
                   numpy_twin: bool = False) -> np.ndarray:
    """``log₂ Z(q, μ, a)`` of shape ``(n_q, n_mu, n_scales)``: per scale the samples' leaders ``mods``
    and the scale their supremum sits at, ``sup`` (px, one of the ladder's values ``scales``), each
    sample weighted by ``weights_per_scale[j]`` (a scalar per scale, the set's cells over samples,
    or None); −inf where a scale has no sample."""
    scales = np.asarray(scales, dtype=np.float64)
    q = np.asarray(q_list, dtype=np.float64)
    mu = np.asarray(mu_list, dtype=np.float64)
    out = np.full((q.size, mu.size, scales.size), -np.inf)
    log_a = np.log(scales)
    for j in range(scales.size):
        sup = np.asarray(sup_per_scale[j], dtype=np.float64)
        idx = np.where(np.isfinite(sup), np.argmin(np.abs(np.log(np.where(sup > 0, sup, 1.0))[:, None] - log_a[None, :]), axis=1), -1)
        w = None if weights_per_scale is None else weights_per_scale[j]
        logS = group_log_sums(mods_per_scale[j], idx, q, scales.size, weights=w, numpy_twin=numpy_twin)
        # Z(q, μ) = Σ_i a_i^μ S_i(q): a log-sum-exp over the groups
        terms = logS[:, None, :] + mu[None, :, None] * log_a[None, None, :]
        finite = np.isfinite(terms).any(axis=2)
        top = np.max(np.where(np.isfinite(terms), terms, -np.inf), axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            acc = np.log(np.sum(np.exp(terms - top[:, :, None]), axis=2))
        out[:, :, j] = np.where(finite, (top + acc) / np.log(2.0), -np.inf)
    return out


def tau_table(log2_Z, scales, lo: float, hi: float) -> dict:
    """``τ(q, μ)`` as the least-squares slope of log₂ Z against log₂ a over the scales with
    ``lo ≤ log₂ a ≤ hi`` (NaN with fewer than two), and its R²; ``{"tau", "r2", "used"}``."""
    x = np.log2(np.asarray(scales, dtype=np.float64))
    use = (x >= lo) & (x <= hi)
    Z = np.asarray(log2_Z, dtype=np.float64)
    tau = np.full(Z.shape[:2], np.nan)
    r2 = np.full(Z.shape[:2], np.nan)
    if use.sum() >= 2:
        xs = x[use]
        for k in range(Z.shape[0]):
            for m in range(Z.shape[1]):
                y = Z[k, m, use]
                ok = np.isfinite(y)
                if ok.sum() >= 2:
                    a, b = np.polyfit(xs[ok], y[ok], 1)
                    res = y[ok] - (a * xs[ok] + b)
                    tot = y[ok] - y[ok].mean()
                    tau[k, m] = a
                    r2[k, m] = 1.0 - float(res @ res) / float(tot @ tot) if float(tot @ tot) > 0 else 1.0
    return {"tau": tau, "r2": r2, "used": use}


def legendre_2d(tau, q_list, mu_list, h_grid, beta_grid) -> dict:
    """``D(h, β) = min_{q, μ} (q h + μ (1 + β) − τ(q, μ))`` on the (h, β) grid (Theorem 6), with the
    minimising (q, μ) indices and ``edge`` = ``q_edge | mu_edge``: the minimum on the q grid's limit,
    or on the μ limit while the profile still falls into it (an upper bound, not a value, as the
    Generalized window flags its γ cap; a tie along μ is a value). NaN where no finite τ enters."""
    q, mu, h, beta = (np.asarray(v, dtype=np.float64) for v in (q_list, mu_list, h_grid, beta_grid))
    t = np.asarray(tau, dtype=np.float64)
    if t.shape != (q.size, mu.size):
        raise ValueError(f"tau shape {t.shape} does not match the q and μ grids ({q.size}, {mu.size})")
    D = np.full((h.size, beta.size), np.nan)
    qi = np.zeros((h.size, beta.size), dtype=np.int64)
    mi = np.zeros((h.size, beta.size), dtype=np.int64)
    falling = np.zeros((h.size, beta.size), dtype=bool)
    tol = 1e-9
    for k, hk in enumerate(h):
        for b, bb in enumerate(beta):
            v = q[:, None] * hk + mu[None, :] * (1.0 + bb) - t
            if np.isfinite(v).any():
                i, j = np.unravel_index(np.nanargmin(v), v.shape)
                D[k, b], qi[k, b], mi[k, b] = v[i, j], i, j
                # on the μ limit the minimum is a bound only while the profile still falls into it:
                # a tie along μ (τ exactly linear in μ, a cusp-like set) is a value, not a bound
                if mu.size > 1 and j == 0:
                    falling[k, b] = bool(v[i, 1] > v[i, 0] + tol) if np.isfinite(v[i, 1]) else True
                elif mu.size > 1 and j == mu.size - 1:
                    falling[k, b] = bool(v[i, j - 1] > v[i, j] + tol) if np.isfinite(v[i, j - 1]) else True
    finite = np.isfinite(D)
    q_edge = ((q[qi] == q.min()) | (q[qi] == q.max())) & finite
    mu_edge = falling & finite
    return {"h": h, "beta": beta, "D": D, "q_index": qi, "mu_index": mi, "edge": q_edge | mu_edge,
            "q_edge": q_edge, "mu_edge": mu_edge}


def slice_curves(tau, q_list, mu_list, beta: float) -> dict:
    """The curves of q of the slice at ``beta``: ``τ_β(q) = max_μ (τ(q, μ) − μ (1 + β))``, ``h(q)`` its
    derivative by central differences, ``D(q) = q h(q) − τ_β(q)``; ``mu_index`` the μ that won per q."""
    q, mu = np.asarray(q_list, dtype=np.float64), np.asarray(mu_list, dtype=np.float64)
    t = np.asarray(tau, dtype=np.float64)
    v = t - mu[None, :] * (1.0 + float(beta))
    finite = np.isfinite(v).any(axis=1)
    tau_b = np.full(q.size, np.nan)
    mi = np.zeros(q.size, dtype=np.int64)
    for k in np.flatnonzero(finite):
        mi[k] = int(np.nanargmax(v[k]))
        tau_b[k] = v[k, mi[k]]
    h = np.full(q.size, np.nan)
    ok = np.isfinite(tau_b)
    if ok.sum() >= 2:
        h[ok] = np.gradient(tau_b[ok], q[ok])
    return {"q": q, "tau": tau_b, "h": h, "D": q * h - tau_b, "mu_index": mi, "beta": float(beta)}


def slice_spectrum(tau, q_list, mu_list, beta: float, h_grid) -> np.ndarray:
    """``D(h, β)`` at one β as the Legendre transform in q of the slice's τ_β(q): identical to the
    (q, μ) minimum of :func:`legendre_2d` at that β."""
    c = slice_curves(tau, q_list, mu_list, beta)
    h = np.asarray(h_grid, dtype=np.float64)
    v = c["q"][:, None] * h[None, :] - c["tau"][:, None]
    out = np.full(h.size, np.nan)
    ok = np.isfinite(v).any(axis=0)
    out[ok] = np.nanmin(v[:, ok], axis=0)
    return out


def projection(D_hb) -> np.ndarray:
    """``max_β D(h, β)``, the ordinary spectrum the two-parameter one projects to (NaN where empty)."""
    D = np.asarray(D_hb, dtype=np.float64)
    out = np.full(D.shape[0], np.nan)
    ok = np.isfinite(D).any(axis=1)
    out[ok] = np.nanmax(D[ok], axis=1)
    return out
