# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The CWT leaders' kernel (spec 30 §3.3): the exact disc maximum and box sum, and the cylinder
supremum as the disc dilation of the cumulative scale maximum, pinned against brute force."""
from __future__ import annotations

import numpy as np
import pytest


def _brute_disc(src, R, reduce):
    """``reduce`` over every pixel within |Δx|² ≤ R² of each pixel, NaN pixels left out; NaN where
    the disc holds no finite pixel."""
    ny, nx = src.shape
    out = np.full(src.shape, np.nan, dtype=np.float64)
    r = int(np.floor(R))
    for y in range(ny):
        for x in range(nx):
            vals = []
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy <= R * R and 0 <= y + dy < ny and 0 <= x + dx < nx:
                        v = src[y + dy, x + dx]
                        if np.isfinite(v):
                            vals.append(v)
            if vals:
                out[y, x] = reduce(vals)
    return out


@pytest.mark.parametrize("R", [1.0, 2.58, 7.3, 31.0])
def test_disc_dilate_is_the_exact_disc_maximum(R):
    from dynamix.core.cwt_leaders import disc_dilate

    rng = np.random.default_rng(int(R * 10))
    src = rng.standard_normal((40, 52)).astype(np.float32)
    src[3:6, 10:14] = np.nan                                  # a hole: left out, never spread
    got = disc_dilate(src, R)
    want = _brute_disc(src.astype(np.float64), R, max)
    assert got.dtype == np.float32 and got.shape == src.shape
    np.testing.assert_allclose(got, want, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("R", [1.0, 2.58, 7.3])
def test_disc_boxsum_is_the_exact_disc_sum_of_finite_pixels(R):
    from dynamix.core.cwt_leaders import disc_boxsum

    rng = np.random.default_rng(7)
    src = rng.random((33, 29)).astype(np.float32)
    src[20, 5] = np.nan
    got_sum, got_count = disc_boxsum(src, R)
    want_sum = _brute_disc(src.astype(np.float64), R, sum)
    want_count = _brute_disc(np.where(np.isfinite(src), 1.0, np.nan), R, sum)
    np.testing.assert_allclose(got_sum, np.nan_to_num(want_sum), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(got_count, np.nan_to_num(want_count).astype(np.int64))


def test_cylinder_leaders_are_the_disc_dilation_of_the_cumulative_scale_max():
    """L(x, a_j) = max over a_i ≤ a_j and |x' − x| ≤ R_j of M(a_i, x'): the running max over the
    finer scales first, one disc dilation per scale after; a point peak at the finest scale is seen
    by the coarse leader through the coarse disc even though it lies outside the fine disc (the
    cylinder, not the cone)."""
    from dynamix.core.cwt_leaders import cylinder_leaders, disc_dilate

    rng = np.random.default_rng(3)
    mod = rng.random((3, 24, 24)).astype(np.float32) * 0.1
    radii = np.array([1.0, 2.0, 4.0])
    mod[0, 12, 12] = 5.0                                      # a sharp peak at the finest scale
    got = cylinder_leaders(mod, radii, sup_from=0)
    cum = np.maximum.accumulate(mod, axis=0)
    for j in range(3):
        np.testing.assert_array_equal(got[j], disc_dilate(cum[j], radii[j]))
    # the coarse leader at (12, 15) is 3 px from the peak: inside R_2 = 4 (cylinder) and outside
    # R_0 = 1, the cone's radius at the peak's own scale
    assert got[2, 12, 15] == 5.0 and got[0, 12, 15] < 1.0
    # a scale cut from the running max is not seen at all
    cut = cylinder_leaders(mod, radii, sup_from=1)
    assert cut[2, 12, 12] < 1.0


def test_cylinder_leaders_refuse_a_cut_that_leaves_nothing():
    from dynamix.core.cwt_leaders import cylinder_leaders

    with pytest.raises(ValueError, match="sup_from"):
        cylinder_leaders(np.zeros((3, 8, 8), dtype=np.float32), np.array([1.0, 2.0, 4.0]), sup_from=3)


def _brute_argmax(src, R):
    """Brute-force disc maximum and the flat index of its first pixel in row-major order."""
    ny, nx = src.shape
    out, arg = np.full(src.shape, np.nan, np.float32), np.full(src.shape, -1, np.int64)
    for y in range(ny):
        for x in range(nx):
            best, k = -np.inf, -1
            for yy in range(ny):
                for xx in range(nx):
                    if (yy - y) ** 2 + (xx - x) ** 2 <= R * R and np.isfinite(src[yy, xx]) and src[yy, xx] > best:
                        best, k = src[yy, xx], yy * nx + xx
            if k >= 0:
                out[y, x], arg[y, x] = best, k
    return out, arg


@pytest.mark.parametrize("R", [1.0, 2.58, 4.3])
def test_the_disc_argmax_names_the_pixel_the_maximum_came_from(R):
    from dynamix.core.cwt_leaders import disc_argmax
    rng = np.random.default_rng(5)
    src = rng.standard_normal((13, 17)).astype(np.float32)
    src[3, 4] = np.nan
    src[7:9, 10:13] = np.nan
    value, arg = disc_argmax(src, R)
    want, want_arg = _brute_argmax(src, R)
    assert np.allclose(np.nan_to_num(value), np.nan_to_num(want)) and np.array_equal(np.isnan(value), np.isnan(want))
    ok = arg >= 0
    assert np.array_equal(ok, want_arg >= 0)
    assert np.allclose(src.ravel()[arg[ok]], value[ok])                 # the named pixel holds the value
    assert np.array_equal(arg, want_arg)                                # the first on ties, row-major


def test_the_cylinder_supremum_carries_its_own_scale():
    """The scale of the supremum is the scale of the coefficient the leader took: brute force over
    the cylinder on a toy stack where fine peaks and coarse peaks compete inside the discs."""
    from dynamix.core.cwt_leaders import cylinder_leaders, cylinder_leaders_with_scale
    rng = np.random.default_rng(6)
    mod = rng.uniform(0.0, 1.0, (4, 11, 11)).astype(np.float32)
    mod[0, 2, 2] = 5.0                       # a fine-scale peak
    mod[2, 8, 8] = 4.0                       # a coarser one
    mod[1, 5, 5] = np.nan
    radii = [1.0, 1.5, 2.3, 3.2]
    leaders, idx = cylinder_leaders_with_scale(mod, radii)
    assert np.allclose(np.nan_to_num(leaders), np.nan_to_num(cylinder_leaders(mod, radii)))
    for j, R in enumerate(radii):
        for y in range(11):
            for x in range(11):
                best, scale = -np.inf, -1
                for i in range(j + 1):
                    for yy in range(11):
                        for xx in range(11):
                            v = mod[i, yy, xx]
                            if (yy - y) ** 2 + (xx - x) ** 2 <= R * R and np.isfinite(v) and v > best:
                                best, scale = v, i
                assert leaders[j, y, x] == pytest.approx(best) and idx[j, y, x] == scale, (j, y, x)
    assert idx[0, 2, 2] == 0 and idx[3, 8, 8] == 2
    leaders2, idx2 = cylinder_leaders_with_scale(mod, radii, sup_from=2)
    assert np.isnan(leaders2[:2]).all() and (idx2[:2] == -1).all() and idx2[2:].min() >= 2
