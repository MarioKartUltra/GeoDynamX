# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Reconstruction from selected WTMM maxima on the Fourier side (core/maxima_recon.py): the
analysis transform as a 64-bit operator with its exact adjoint, the coarse channel and its
share, and the three reconstruction methods. Float64 throughout; numpy's FFT is the test's own
oracle where a test rebuilds a multiplier product."""
from __future__ import annotations

import numpy as np
import pytest

from dynamix.core import fft_policy
from dynamix.core import maxima_recon as mr
from dynamix.core.mz_edges import _mirror2d
from dynamix.core.wtmm_backend import _cwt2d_numpy, compute_scales2d

pytestmark = pytest.mark.usefixtures("double_fft")


@pytest.fixture(autouse=True)
def _one_thread_fftw(monkeypatch):
    """The operator's 64-bit FFTW on one thread: at these sizes FFTW's threads cost more than
    the transforms (about 17x at 96^2)."""
    monkeypatch.setattr(fft_policy, "_DOUBLE", fft_policy._PyFFTW(64, threads=1))

#: Every smoother the 2-D WTMM offers, with the parameters its knobs give.
SMOOTHERS = [("gaussian", None), ("mexican", None), ("frac_bspline", {"alpha": 3.0}),
             ("frac_bspline_sep", {"alpha": 3.0}), ("q_gaussian", {"q": 1.5}),
             ("q_mexican", {"q": 1.5, "beta": 0.7}), ("q_meyer", {"q": 1.5})]
MODES = ("reflect", "edge_pad", "zero_pad", "periodic")


def _frame(shape, wavelet="gaussian", params=None, *, n_oct=2, n_voice=2, a_min=0.5, pad=6,
           mode="reflect"):
    scales = compute_scales2d(n_oct, n_voice, a_min)
    return mr.MaximaFrame(shape, scales, wavelet, params, n_voice, pad, mode)


def _dot(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sum(a.real * b.real) + np.sum(a.imag * b.imag))


# ------------------------------------------------------------------ T1 the exact adjoint

@pytest.mark.parametrize("wavelet,params", SMOOTHERS + [("q_meyer_a2", {"q": 1.5})])
@pytest.mark.parametrize("mode", MODES + ("wide",))
@pytest.mark.parametrize("ladder", [(2, 2, 0.5), (1, 3, 1.0)])
@pytest.mark.parametrize("shape", [(128, 120), (127, 119)])
def test_the_adjoint_is_exact(wavelet, params, mode, ladder, shape):
    """<W f, g> = <f, W* g> to 1e-12 relative for random f and g: every smoother (q_meyer also at
    a_min = 2, where D has zeros on the grid), every pad mode and a pad wider than the field, two
    ladders, odd and even shapes. The Nyquist lines of the odd-order multipliers are
    symmetrised, so the real part the analysis keeps is the operator itself."""
    n_oct, n_voice, a_min = ladder
    if wavelet == "q_meyer_a2":
        wavelet, a_min = "q_meyer", 2.0
    pad, pad_mode = (150, "reflect") if mode == "wide" else (12, mode)
    op = _frame(shape, wavelet, params, n_oct=n_oct, n_voice=n_voice, a_min=a_min, pad=pad,
                mode=pad_mode)
    rng = np.random.default_rng(1)
    f = rng.standard_normal(shape)
    n = len(op.scales)
    g = rng.standard_normal((n,) + shape) + 1j * rng.standard_normal((n,) + shape)
    wf = op.forward(f)
    lhs, rhs = _dot(wf, g), _dot(f, op.adjoint(g))
    # relative to Cauchy-Schwarz's bound: a random g makes <W f, g> itself small by cancellation
    assert abs(lhs - rhs) <= 1e-12 * np.linalg.norm(wf) * np.linalg.norm(g)


@pytest.mark.parametrize("mode,pad", [("reflect", 3), ("reflect", 9), ("edge_pad", 4),
                                      ("zero_pad", 4), ("periodic", 4)])
def test_the_fold_is_the_dense_transpose_of_the_extension(mode, pad):
    """P* against the dense transpose of P on a 7x5 field, a pad wider than the field
    included (repeated reflection) and edge_pad's corners."""
    op = _frame((7, 5), pad=pad, mode=mode)
    dense = np.stack([op.extend(e.reshape(7, 5)).ravel() for e in np.eye(35)], axis=1)
    g = np.random.default_rng(2).standard_normal(op.torus)
    np.testing.assert_allclose(op.fold(g).ravel(), dense.T @ g.ravel(), rtol=0, atol=1e-12)


# ------------------------------------------------------------------ T2 one transform

@pytest.mark.parametrize("wavelet,params", SMOOTHERS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", [(128, 120), (127, 119)])
def test_forward_is_the_analysis_transform(wavelet, params, mode, shape):
    """op.forward equals _cwt2d_numpy's internal dx, dy at 64 bits on FFTW, for the same pad
    and mode, to 1e-10 of the level's largest coefficient (the two differ by FFT round-off
    only: the full complex grid there, the half grid here)."""
    scales = compute_scales2d(2, 2, 0.7)
    op = mr.MaximaFrame(shape, scales, wavelet, params, 2, 16, mode)
    f = np.random.default_rng(3).standard_normal(shape).cumsum(0)
    ref = _cwt2d_numpy(f, scales, pad=16, pad_mode=mode, wavelet=wavelet, params=params,
                       fft=fft_policy.double(), verbose=False)
    got = op.forward(f)
    for j in range(len(scales)):
        for part, key in ((got[j].real, "dx"), (got[j].imag, "dy")):
            scale = max(np.abs(ref[key][j]).max(), 1e-300)
            assert np.abs(part - ref[key][j]).max() <= 1e-10 * scale, (j, key)


# ------------------------------------------------------------------ T3 Q and the coarse channel

@pytest.mark.parametrize("wavelet,params", SMOOTHERS)
def test_the_coarse_multiplier_is_one_at_the_origin_and_lambda_in_the_unit_interval(wavelet,
                                                                                    params):
    op = _frame((128, 120), wavelet, params)
    assert op.phi_hat[0, 0] == pytest.approx(1.0, abs=1e-12)
    lam = op.coarse_weight
    assert lam.min() >= 0.0 and lam.max() <= 1.0 + 1e-15


@pytest.mark.parametrize("mode", MODES)
def test_the_sobolev_prior_and_its_adjoint(mode):
    """The stacked operator of mz_sobolev: <A f, v> = <f, A* v>, the prior block <B f, B f> >= 0
    and <B f, B g> = <f, B* B g>."""
    op = _frame((128, 120), "mexican", mode=mode)
    rng = np.random.default_rng(4)
    keeps = [rng.random((128, 120)) < 0.2 for _ in op.scales]
    stack = mr._Stack(op, keeps, prior_weight=0.3)
    f, h = rng.standard_normal((128, 120)), rng.standard_normal((128, 120))
    v = rng.standard_normal(stack.rows)
    lhs, rhs = _dot(stack.apply(f), v), _dot(f, stack.adjoint(v))
    assert abs(lhs - rhs) <= 1e-12 * abs(lhs)
    bf, bh = stack.apply(f)[stack.data_rows:], stack.apply(h)[stack.data_rows:]
    assert _dot(bf, bf) >= 0.0
    prior_only = np.zeros(stack.rows)
    prior_only[stack.data_rows:] = bh
    assert _dot(bf, bh) == pytest.approx(_dot(f, stack.adjoint(prior_only)), rel=1e-12)


@pytest.mark.parametrize("wavelet,params", SMOOTHERS)
@pytest.mark.parametrize("mode", MODES)
def test_the_low_pass_share_is_the_calderon_completion(wavelet, params, mode):
    """low_pass: f_c = C F^-1[Lambda F P f0] to 1e-12 of the field."""
    op = _frame((128, 120), wavelet, params, mode=mode)
    f0 = np.random.default_rng(5).standard_normal((128, 120)).cumsum(1)
    _S, fc = op.coarse(f0, "low_pass")
    Ny, Nx = op.torus
    want = np.fft.irfft2(op.coarse_weight * np.fft.rfft2(op.extend(f0)), s=(Ny, Nx))
    want = want[op.crop]
    np.testing.assert_allclose(fc, want, rtol=0, atol=1e-12 * np.abs(f0).max())


@pytest.mark.parametrize("wavelet,params", SMOOTHERS)
@pytest.mark.parametrize("mode", MODES)
def test_the_mean_only_share_is_the_mean(wavelet, params, mode):
    """mean_only: f_c = mean(f0), and every wavelet row annihilates it except under zero_pad,
    where the extension makes a constant a box."""
    op = _frame((128, 120), wavelet, params, mode=mode)
    f0 = np.random.default_rng(6).standard_normal((128, 120)) + 3.0
    _S, fc = op.coarse(f0, "mean_only")
    np.testing.assert_allclose(fc, f0.mean(), rtol=1e-12)
    w = np.abs(op.forward(fc)).max()
    if mode == "zero_pad":
        assert w > 1e-6
    else:
        assert w <= 1e-12 * abs(f0.mean())


def test_the_pseudo_inverse_leaves_no_nan_where_d_vanishes():
    """q_meyer at a_min = 2: theta-hat is exactly zero past its band edge, so D = 0 there; the
    coarse share and Lambda stay finite, zero at those frequencies."""
    op = _frame((128, 128), "q_meyer", {"q": 1.5}, a_min=2.0, mode="periodic")
    assert (op.gram_total == 0).any()
    f0 = np.random.default_rng(7).standard_normal((128, 128))
    for coarse in mr.COARSE:
        _S, fc = op.coarse(f0, coarse)
        assert np.isfinite(fc).all()
    assert np.isfinite(op.coarse_weight).all()
    assert (op.coarse_weight[op.gram_total == 0] == 0).all()


# ------------------------------------------------------------------ T16 the thumbnail

@pytest.mark.parametrize("wavelet,params", SMOOTHERS)
def test_the_thumbnail_stride_is_twice_the_top_kernel_width(wavelet, params):
    op = _frame((128, 120), wavelet, params, n_oct=3, n_voice=4, a_min=1.0)
    sigma = op.scales[-1] / (np.pi * np.sqrt(2.0))
    assert op.stride == max(1, int(round(2.0 * sigma)))


def _shifted(op, a, by):
    """The periodic array ``a`` advanced by ``by`` samples on both axes (numpy oracle)."""
    ny, nx = a.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(a) * np.exp(2j * np.pi * (kx + ky) * by)))


@pytest.mark.parametrize("a_min,shape,b", [(1.0, (144, 126), 9), (0.9, (128, 136), 8)])
def test_the_decoded_thumbnail_takes_the_coarse_channel_at_the_block_centres(a_min, shape, b):
    """On a grid the stride divides, the decoded channel's shifted mirror equals C S0's at the
    block centres kb + (b - 1)/2, odd and even b alike."""
    op = _frame(shape, "gaussian", n_oct=2, n_voice=2, a_min=a_min, mode="periodic")
    assert op.stride == b
    f0 = np.random.default_rng(8).standard_normal(shape).cumsum(0).cumsum(1)
    S0 = op.low_pass(f0)
    cs0 = S0[op.crop]
    decoded = op.decode(op.sample(cs0))
    sh = (b - 1) / 2.0
    got = _shifted(op, _mirror2d(decoded), sh)[::b, ::b]
    want = _shifted(op, _mirror2d(cs0), sh)[::b, ::b]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * np.abs(cs0).max())


def test_the_decoded_thumbnail_on_a_grid_the_stride_does_not_divide():
    """b odd: the block centres are pixels; inside the field the decoded channel takes C S0's
    values there."""
    op = _frame((137, 130), "gaussian", n_oct=2, n_voice=2, a_min=1.0, mode="reflect")
    b = op.stride
    assert b % 2 == 1 and (137 % b or 130 % b)
    f0 = np.random.default_rng(9).standard_normal((137, 130)).cumsum(0).cumsum(1)
    cs0 = op.low_pass(f0)[op.crop]
    decoded = op.decode(op.sample(cs0))
    sh = (b - 1) // 2
    rows = np.arange(sh, 137, b)
    cols = np.arange(sh, 130, b)
    np.testing.assert_allclose(decoded[np.ix_(rows, cols)], cs0[np.ix_(rows, cols)], rtol=0,
                               atol=1e-10 * np.abs(cs0).max())


def test_the_thumbnail_share_at_stride_one_is_the_low_pass_share():
    """b = 1 (a ladder topping out under 3.3 px): the decode is the identity, and in periodic
    mode, where P C S0 = S0, the thumbnail share equals the low_pass share to 1e-10."""
    op = _frame((128, 120), "gaussian", n_oct=1, n_voice=1, a_min=0.4, mode="periodic")
    assert op.stride == 1
    f0 = np.random.default_rng(10).standard_normal((128, 120))
    np.testing.assert_allclose(op.coarse(f0, "thumbnail")[1], op.coarse(f0, "low_pass")[1],
                               rtol=0, atol=1e-10 * np.abs(f0).max())


# ------------------------------------------------------------------ fixtures for the solvers

def _band_limited(op, seed=11):
    """A random field with no energy where Lambda + G_W / max G_W < 1e-2 (the Gram threshold),
    in periodic mode: the problem with every coefficient kept is diagonal and well posed."""
    Ny, Nx = op.torus
    f = np.random.default_rng(seed).standard_normal(op.torus)
    m = op.coarse_weight + op.gram_wavelets / op.gram_wavelets.max()
    return np.fft.irfft2(np.where(m >= 1e-2, np.fft.rfft2(f), 0.0), s=(Ny, Nx))


def _cosine(shape):
    """A DCT-I cosine field, smooth under the reflect extension."""
    ny, nx = shape
    y, x = np.mgrid[0:ny, 0:nx]
    return (np.cos(np.pi * 3 * x / (nx - 1)) * np.cos(np.pi * 2 * y / (ny - 1))
            + 0.5 * np.cos(np.pi * 5 * x / (nx - 1)))


def _cartoon(n=256, cells=14, seed=0):
    """A piecewise-smooth mosaic: Voronoi cells, each a constant plus a smooth gradient."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    centres = rng.uniform(0, n, (cells, 2))
    lab = ((y[..., None] - centres[:, 0]) ** 2 + (x[..., None] - centres[:, 1]) ** 2).argmin(-1)
    level, gx, gy = rng.normal(0, 1, cells), rng.normal(0, 4e-3, cells), rng.normal(0, 4e-3, cells)
    return level[lab] + gx[lab] * (x - n / 2) + gy[lab] * (y - n / 2)


def _all_maxima(op, f0):
    """Every NMS maximum of every level, as the analysis detects them."""
    from dynamix.core.wtmm_backend import _nms_extrema_scale

    W = op.forward(f0)
    keeps = []
    for j in range(len(op.scales)):
        dx, dy = W[j].real, W[j].imag
        e = _nms_extrema_scale(np.sqrt(dx * dx + dy * dy), np.arctan2(dy, dx),
                               radius=int(np.ceil(op.scales[j])))
        k = np.zeros(op.shape, dtype=bool)
        k[e["y"], e["x"]] = True
        keeps.append(k)
    return keeps


def _every(op):
    return [np.ones(op.shape, dtype=bool) for _ in op.scales]


# ------------------------------------------------------------------ T4 complete cover

@pytest.mark.parametrize("method,weight", [("atoms", -3.0), ("mz_sobolev", -8.0)])
def test_complete_cover_rebuilds_a_band_limited_field(method, weight):
    """Every pixel of every level kept, periodic mode (the problem is exactly diagonal): SNR
    >= 60 dB within the 300-iteration budget, converged."""
    op = _frame((128, 128), "mexican", n_oct=3, n_voice=4, a_min=1.0, mode="periodic")
    f0 = _band_limited(op)
    img, diag = mr.reconstruct(f0, _every(op), op, method=method, log10_weight=weight,
                               max_iter=300)
    assert diag["status"] == "converged"
    assert diag["snr_db"] >= 60.0


def test_complete_cover_under_projections_is_the_field_after_one_iteration():
    """mz_pocs with low_pass and every pixel kept: P_Gamma sets every coefficient, so one
    iteration returns f0 to 1e-10."""
    op = _frame((128, 128), "mexican", n_oct=3, n_voice=4, a_min=1.0, mode="periodic")
    f0 = _band_limited(op)
    img, diag = mr.reconstruct(f0, _every(op), op, method="mz_pocs", max_iter=1)
    assert diag["n_iter"] == 1
    np.testing.assert_allclose(img, f0, rtol=0, atol=1e-10 * np.abs(f0).max())


#: The SNR against the field in dB with every coefficient kept, pinned on first green (atoms,
#: max_iter 500, tolerance 1e-4 on the data misfit, converged after 316, 292 and 95 iterations; a
#: 48 px pad under a top scale of 47 px): the padded modes' operator is not a circulant, so the
#: band-limited argument holds only approximately there.
_PADDED_SNR = {"reflect": 34.96, "edge_pad": 50.93, "zero_pad": 52.86}


@pytest.mark.parametrize("mode", ["reflect", "edge_pad", "zero_pad"])
def test_complete_cover_in_the_padded_modes(mode):
    op = _frame((128, 128), "mexican", n_oct=3, n_voice=4, a_min=1.0, pad=48, mode=mode)
    f0 = _cosine((128, 128))
    img, diag = mr.reconstruct(f0, _every(op), op, max_iter=500)
    assert diag["status"] == "converged"
    # the last tenth of a decibel at 50 dB follows the FFT engine's rounding (52.86 to 52.98 for
    # the zero pad across mlx and FFTW builds)
    assert diag["snr_db"] == pytest.approx(_PADDED_SNR[mode], abs=0.3)


# ------------------------------------------------------------------ T5 the identity trap

@pytest.mark.parametrize("coarse", mr.COARSE)
def test_selection_acts_only_where_the_kept_set_leaves_the_detail_free(coarse):
    """T4's band-limited field with every coefficient kept but a random half of one level:
    the other levels determine the detail, so the converged detail is the complete cover's."""
    op = _frame((128, 128), "mexican", n_oct=3, n_voice=4, a_min=1.0, mode="periodic")
    f0 = _band_limited(op)
    full = _every(op)
    holed = _every(op)
    holed[5] = np.random.default_rng(12).random(op.shape) < 0.5
    _S, fc = op.coarse(f0, coarse)
    a, da = mr.reconstruct(f0, full, op, coarse=coarse)
    b, db = mr.reconstruct(f0, holed, op, coarse=coarse)
    # the two details agree to 85-88 dB (max_iter 300, both converged at a misfit of 1e-4)
    assert da["status"] == db["status"] == "converged"
    assert mr._snr_db(a - fc, b - fc) >= 60.0


# ------------------------------------------------------------------ T6 all maxima

def test_all_maxima_of_a_cartoon():
    """All NMS maxima of a 256^2 piecewise-smooth mosaic kept (periodic, 3 octaves of 2
    voices, 7.9 % of the coefficients): converged at a data misfit <= 1e-4 after 609 iterations
    (atoms, max_iter 1000; at 300 it stops at 2.2e-4, not converged), 21.70 dB against the field
    and 18.44 dB against the band target, pinned on first green. Mallat and Zhong's 28-31 dB come
    from a bank reaching Nyquist; this ladder stops near 0.3 cycles/px, so they are no
    reference."""
    op = _frame((256, 256), "mexican", n_oct=3, n_voice=2, a_min=1.0, mode="periodic")
    f0 = _cartoon()
    img, diag = mr.reconstruct(f0, _all_maxima(op, f0), op, max_iter=1000)
    assert diag["status"] == "converged" and diag["misfit"] <= 1e-4
    assert diag["n_iter"] == pytest.approx(609, abs=10)
    assert diag["snr_db"] == pytest.approx(21.70, abs=0.02)
    assert diag["snr_band_db"] == pytest.approx(18.44, abs=0.02)


# ------------------------------------------------------------------ T14 cancel and progress

@pytest.mark.parametrize("method", mr.METHODS)
def test_cancel_and_progress(method):
    from dynamix.core.wtmm_backend import ComputeCancelled

    op = _frame((128, 128), "mexican", n_oct=2, n_voice=2, a_min=1.0, mode="reflect")
    f0 = _cartoon(128, 8)
    keeps = _all_maxima(op, f0)
    seen = []
    mr.reconstruct(f0, keeps, op, method=method, max_iter=4,
                   progress=lambda msg, frac: seen.append(frac))
    assert seen and seen == sorted(seen) and len(seen) <= 4
    assert seen[0] == pytest.approx(0.25)
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 2

    with pytest.raises(ComputeCancelled):
        mr.reconstruct(f0, keeps, op, method=method, max_iter=50, cancel=cancel)


# ------------------------------------------------------------------ T15 mz_pocs

def test_the_projections_reuse_the_mz_tools_own_objects():
    from dynamix.core import mz_edges

    for name in ("_pgamma_operator", "_pgamma_apply", "_row_major", "_recon_status", "_snr_db",
                 "_mirror2d", "_fourier_upsample_torus", "_PGAMMA_BUDGET", "_CONVERGED_REL"):
        assert getattr(mr, name) is getattr(mz_edges, name), name


def _project(op, s, g):
    """P_V on the joint space (sqrt(c_L) S, g): the orthogonal projection onto the range of
    [sqrt(c_L) Phi; T], from the operator's own multipliers and pseudo-inverse."""
    acc = np.sqrt(op.c_L) * op.phi_hat * np.fft.rfft2(s)
    for j in range(len(op.scales)):
        rx, ry = op._real_psi(j)
        acc = acc - 1j * (rx * np.fft.rfft2(g[j][0]) + ry * np.fft.rfft2(g[j][1]))
    Fu = acc * op._dinv
    out_s = np.fft.irfft2(np.sqrt(op.c_L) * op.phi_hat * Fu, s=op.torus)
    out_g = []
    for j in range(len(op.scales)):
        rx, ry = op._real_psi(j)
        out_g.append((np.fft.irfft2(1j * rx * Fu, s=op.torus),
                      np.fft.irfft2(1j * ry * Fu, s=op.torus)))
    return out_s, out_g


def _joint_dot(x, y):
    return float(np.sum(x[0] * y[0]) + sum(np.sum(a[0] * b[0]) + np.sum(a[1] * b[1])
                                           for a, b in zip(x[1], y[1])))


@pytest.mark.parametrize("wavelet,params,a_min", [("mexican", None, 1.0),
                                                  ("q_meyer", {"q": 1.5}, 2.0)])
@pytest.mark.parametrize("mode", MODES)
def test_the_range_projection_is_idempotent_and_self_adjoint(wavelet, params, a_min, mode):
    op = _frame((128, 120), wavelet, params, n_oct=2, n_voice=2, a_min=a_min, mode=mode)
    rng = np.random.default_rng(13)
    rand = lambda: (rng.standard_normal(op.torus),
                    [(rng.standard_normal(op.torus), rng.standard_normal(op.torus))
                     for _ in op.scales])
    x, y = rand(), rand()
    px = _project(op, *x)
    ppx = _project(op, *px)
    diff = (px[0] - ppx[0], [(a[0] - b[0], a[1] - b[1]) for a, b in zip(px[1], ppx[1])])
    assert np.sqrt(_joint_dot(diff, diff)) <= 1e-12 * np.sqrt(_joint_dot(px, px))
    lhs, rhs = _joint_dot(px, y), _joint_dot(x, _project(op, *y))
    assert abs(lhs - rhs) <= 1e-12 * np.sqrt(_joint_dot(x, x) * _joint_dot(y, y))


def test_no_constraint_sits_in_a_pad_but_under_reflect():
    op = {m: _frame((128, 120), pad=12, mode=m) for m in ("reflect", "edge_pad", "zero_pad")}
    mask = np.zeros((128, 120), dtype=bool)
    mask[0, 0] = mask[1, 1] = True            # reflect mirrors about pixel 0, so (1, 1) has images
    for mode, frame in op.items():
        carried = frame.carried(mask)
        outside = carried.copy()
        outside[frame.crop] = False
        assert outside.any() == (mode == "reflect"), mode
        np.testing.assert_array_equal(carried[frame.crop], mask)


def _explicit_pocs(op, f0, keeps, coarse, n_iter):
    """The M-Z tool's form of the same alternation: every level's coefficient planes stored, P_Gamma
    on the kept levels, the projection, the planes re-read; per iteration the constraint
    residual and the output V(S, T u)."""
    from dynamix.core.mz_edges import _pgamma_apply, _pgamma_operator, _row_major

    _S, pinned = op.pin(f0, coarse)
    F0 = np.fft.rfft2(op.extend(f0))
    planes = [(np.zeros(op.torus), np.zeros(op.torus)) for _ in op.scales]
    cons = {}
    for j in range(len(op.scales)):
        if not keeps[j].any():
            continue
        rx, ry = op._real_psi(j)
        gx = np.fft.irfft2(1j * rx * F0, s=op.torus)
        gy = np.fft.irfft2(1j * ry * F0, s=op.torus)
        rows, cols = np.nonzero(op.carried(keeps[j]))
        m1, v1 = _row_major(rows, cols, gx[rows, cols], op.torus)
        m2, v2 = _row_major(cols, rows, gy[rows, cols], op.torus[::-1])
        s = mr.WIDTH_MATCH * op.scales[j]
        cons[j] = (_pgamma_operator(m1, s), v1, _pgamma_operator(m2, s), v2,
                   gx[op.crop][keeps[j]], gy[op.crop][keeps[j]])
    resid, outs = [], []
    for _ in range(n_iter):
        for j, (o1, v1, o2, v2, _dx, _dy) in cons.items():
            planes[j] = (_pgamma_apply(planes[j][0], v1, o1), _pgamma_apply(planes[j][1].T, v2, o2).T)
        acc = pinned.copy()
        for j in range(len(op.scales)):
            rx, ry = op._real_psi(j)
            acc = acc - 1j * (rx * np.fft.rfft2(planes[j][0]) + ry * np.fft.rfft2(planes[j][1]))
        Fu = acc * op._dinv
        planes = []
        r2 = 0.0
        for j in range(len(op.scales)):
            rx, ry = op._real_psi(j)
            gx = np.fft.irfft2(1j * rx * Fu, s=op.torus)
            gy = np.fft.irfft2(1j * ry * Fu, s=op.torus)
            planes.append((gx, gy))
            if j in cons:
                r2 += np.sum((gx[op.crop][keeps[j]] - cons[j][4]) ** 2)
                r2 += np.sum((gy[op.crop][keeps[j]] - cons[j][5]) ** 2)
        resid.append(np.sqrt(r2))
        out = pinned.copy()
        for j in range(len(op.scales)):
            rx, ry = op._real_psi(j)
            out = out - 1j * (rx * np.fft.rfft2(planes[j][0]) + ry * np.fft.rfft2(planes[j][1]))
        outs.append(np.fft.irfft2(out * op._dinv, s=op.torus)[op.crop])
    return resid, outs


@pytest.mark.parametrize("wavelet,params,a_min", [("mexican", None, 1.0),
                                                  ("q_meyer", {"q": 1.5}, 2.0)])
@pytest.mark.parametrize("mode", MODES)
def test_the_field_form_is_the_mz_tools_form(wavelet, params, a_min, mode):
    """Over 5 iterations on a 64^2 fixture the field form (one spectral accumulator, one level's
    planes at a time) gives the stored-coefficient form's residuals and, from the iterate with
    the smallest residual, its output, to 1e-10."""
    op = _frame((64, 64), wavelet, params, n_oct=2, n_voice=2, a_min=a_min, pad=10, mode=mode)
    f0 = _cartoon(64, 6, seed=3)
    keeps = _all_maxima(op, f0)
    keeps[1][:] = False                       # one level with no kept point passes unchanged
    keeps[0][0, 0] = True
    resid, outs = _explicit_pocs(op, f0, keeps, "low_pass", 5)
    img, diag = mr.reconstruct(f0, keeps, op, method="mz_pocs", max_iter=5)
    k = len(diag["resid"])
    np.testing.assert_allclose(diag["resid"], resid[:k], rtol=1e-10)
    best = int(np.argmin(resid[:k]))
    assert diag["best_iter"] == best + 1
    np.testing.assert_allclose(img, outs[best], rtol=0, atol=1e-10 * np.abs(outs[best]).max())


#: mz_pocs on a 128^2 cartoon, all maxima, max_iter 60, recorded on first green: (status, the
#: iterations run, the relative constraint residual of the best iterate, SNR in dB). low_pass is
#: a consistent pin and still improving; thumbnail and mean_only are soft pins (no u has
#: Phi u = S), which stop at their floor.
_SOFT_PINS = {"low_pass": ("still improving", 60, 0.0096, 14.49),
              "thumbnail": ("converged", 6, 0.1002, 12.18),
              "mean_only": ("converged", 7, 0.2483, 0.75)}


@pytest.mark.parametrize("coarse", mr.COARSE)
def test_projections_under_the_soft_pins_record_their_floor(coarse):
    op = _frame((128, 128), "mexican", n_oct=2, n_voice=2, a_min=1.0, mode="periodic")
    f0 = _cartoon(128, 8, seed=4)
    img, diag = mr.reconstruct(f0, _all_maxima(op, f0), op, method="mz_pocs", coarse=coarse,
                               max_iter=60)
    status, n_iter, floor, snr = _SOFT_PINS[coarse]
    assert (diag["status"], diag["n_iter"]) == (status, n_iter)
    assert diag["misfit"] == pytest.approx(floor, rel=0.01)
    assert diag["snr_db"] == pytest.approx(snr, abs=0.02)


def test_projections_on_the_cartoon_are_recorded():
    """mz_pocs on T6's cartoon, recorded, not gated: at max_iter 50 "still improving", the
    constraint residual 4.56, 1.88, 1.23 ... 0.147, 19.01 dB against the field and 19.08 dB
    against the band target (atoms reaches 21.70 and 18.44 there)."""
    op = _frame((256, 256), "mexican", n_oct=3, n_voice=2, a_min=1.0, mode="periodic")
    f0 = _cartoon()
    img, diag = mr.reconstruct(f0, _all_maxima(op, f0), op, method="mz_pocs", max_iter=50)
    assert diag["status"] in ("diverging", "converged", "rising", "still improving")
    assert len(diag["resid"]) == diag["n_iter"] and np.isfinite(diag["snr_db"])


# ------------------------------------------------------------------ the consistency reading

def test_the_field_itself_is_consistent_with_all_its_maxima():
    """The analysed field re-read keeps every one of its maxima and finds none new; a
    reconstruction from them keeps a fraction and adds some."""
    op = _frame((128, 128), "mexican", n_oct=2, n_voice=2, a_min=1.0, mode="periodic")
    f0 = _cartoon(128, 8, seed=5)
    keeps = _all_maxima(op, f0)
    assert mr.consistency(f0, keeps, op) == {"still_maxima": 1.0, "new_maxima": 0}
    img, _diag = mr.reconstruct(f0, keeps, op, max_iter=100)
    reading = mr.consistency(img, keeps, op)
    assert 0.0 < reading["still_maxima"] < 1.0 and reading["new_maxima"] > 0
    assert mr.consistency(img, [np.zeros_like(k) for k in keeps], op)["still_maxima"] is None
