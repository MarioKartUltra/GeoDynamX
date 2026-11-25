# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The n-point statistics of a two-phase field against the Boolean model's closed forms (Torquato,
Random Heterogeneous Materials, ch. 3), the periodic against the aperiodic estimator, exact small
fields, and every numba kernel against its numpy twin.

The Boolean realisation is 2048² where a closed-form comparison needs its pair count (S₂, the
lineal path, S₃); the exact constructions run on fields of a few hundred pixels.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

pytest.importorskip("numba")

from dynamix.core import npoint  # noqa: E402

A = 12                                       # disc radius, px
RHO = np.log(2.0) / (np.pi * A ** 2)         # intensity per px²: the void fraction exp(-rho pi a²) is 1/2
N = 2048
REFUSAL = "binarize first (a label field of two or more phases)"


@pytest.fixture(scope="module")
def torus():
    """A 2048² periodic Boolean realisation, its void indicator and the void's periodic and aperiodic
    S₂ lag maps."""
    labels = npoint.boolean_model((N, N), A, RHO, seed=3)
    mask = np.ones((N, N), bool)
    void = labels == 0
    return labels, mask, npoint.s2_lag_map(void, mask, periodic=True), npoint.s2_lag_map(void, mask, periodic=False)


def sigma_void_fraction(n_discs, a, side):
    """The standard deviation of a realisation's void fraction for ``n_discs`` discs at fixed count on a
    side² torus: Var φ̂ = N⁻² Σ over the torus's lags of [S₂(r) − φ²], with S₂(r) = (1 − A₂(r)/N²)ⁿ
    inside 2a (A₂ the union area of two discs) and S₂(∞) = (1 − 2πa²/N²)ⁿ outside."""
    n2 = side * side
    d = np.arange(-2 * a, 2 * a + 1)
    rr = np.hypot(d[:, None], d[None, :])
    inside = rr < 2 * a
    a2 = npoint.union_area_two_discs(rr[inside], a)
    phi = (1 - np.pi * a * a / n2) ** n_discs
    chi_inside = (1 - a2 / n2) ** n_discs - phi * phi
    chi_far = (1 - 2 * np.pi * a * a / n2) ** n_discs - phi * phi
    return np.sqrt((chi_inside.sum() + (n2 - inside.sum()) * chi_far) / n2)


# --- S₂ ----------------------------------------------------------------------------------------------------

def test_periodic_s2_of_the_boolean_model_matches_the_closed_form(torus):
    labels, _, per, _ = torus
    cuts = npoint.radial_cuts(per, 4 * A)
    r, iso = cuts["r_ring"], cuts["iso"]
    phi = float((labels == 0).mean())
    assert abs(iso[0] - phi) < 1e-12
    # Each ring's average is compared at the ring's mean radius (1.21 at k = 1, where S₂ falls by
    # 0.018 a pixel). Tolerance: the realisation's void fraction fluctuates by σ(φ̂) ≈ 2.4e-3 (the
    # fixed-count variance below), which moves S₂ by σ at r = 0 and 2φσ at large r; the ring's own
    # sampling adds a comparable part at r ≲ 2a: about 2e-3 a lag, and over 49 lags 8e-3 is a 4σ
    # bound. The closed form itself holds at fixed count to O(ρ A₂²/N²) ≈ 2e-4.
    sigma = sigma_void_fraction(round(RHO * N * N), A, N)
    assert sigma < 2.5e-3
    oracle = npoint.boolean_s2_void(r, A, RHO)
    assert np.abs(iso - oracle).max() < 8e-3
    assert np.abs(iso[r > 2 * A] - phi ** 2).max() < 8e-3           # independent beyond the diameter: S₂ → φ²


def test_aperiodic_estimator_agrees_with_the_periodic_one_below_a_quarter_side(torus):
    _, _, per, aper = torus
    p = npoint.radial_cuts(per, N // 4)["iso"]
    q = npoint.radial_cuts(aper, N // 4)["iso"]
    assert np.isfinite(q).all()
    # The two share the pairs the image holds; the periodic one adds the wrapped pairs, a share
    # w ≤ 44 % at r = N/4, which pair an edge strip of width r with the opposite one. Beyond 2a the
    # indicators of a pair are independent, so the wrapped share's estimate moves with the strips'
    # void fractions, each fluctuating by σ_s = sqrt(Σ_lags χ / (r N)) ≈ 1e-2 at r = N/4 (Σχ ≈ 103 px²
    # from the closed form): up to w · 2φ · σ_s ≈ 4e-3 before the average over the ring's directions,
    # which brings it under 2e-3; 5e-3 is a 3σ bound (five seeds reach at most 3.5e-3).
    lag = np.arange(-2 * A, 2 * A + 1)
    rr = np.hypot(lag[:, None], lag[None, :])
    chi_sum = (npoint.boolean_s2_void(rr[rr < 2 * A], A, RHO) - 0.25).sum()
    sigma_strip = np.sqrt(chi_sum / (N // 4 * N))
    assert 0.44 * sigma_strip < 5e-3
    assert np.abs(p - q).max() < 5e-3
    # On an independent field the wrapped pairs carry no structure: the two agree to the pair count,
    # sqrt(0.19 w / ((1 − w) N²)) ≈ 2e-4 per lag vector and far less over a ring; 5e-4 bounds the maximum.
    rng = np.random.default_rng(0)
    coin = rng.random((N, N)) < 0.5
    mask = np.ones((N, N), bool)
    p = npoint.radial_cuts(npoint.s2_lag_map(coin, mask, periodic=True), N // 4)["iso"]
    q = npoint.radial_cuts(npoint.s2_lag_map(coin, mask, periodic=False), N // 4)["iso"]
    assert np.abs(p - q).max() < 5e-4


def test_aperiodic_s2_sees_no_pair_across_the_image_edge():
    labels = np.zeros((64, 256))
    labels[:, :16] = 1
    labels[:, 240:] = 1
    mask = np.ones_like(labels, bool)
    phi = labels.mean()
    ind = labels == 1
    per = npoint.s2_lag_map(ind, mask, periodic=True)
    aper = npoint.s2_lag_map(ind, mask, periodic=False)
    assert per[0, 16] == pytest.approx(16 / 256)                     # the right block wraps onto the left one
    assert per[0, 16] > 3 * phi ** 2
    assert aper[0, 16] == pytest.approx(0.0, abs=1e-12)              # no pair the image holds joins them
    assert npoint.radial_cuts(aper, 32)["cuts"][0][16] == pytest.approx(0.0, abs=1e-12)
    assert abs(per[0, 0] - phi) < 1e-12 and abs(aper[0, 0] - phi) < 1e-12


def test_aperiodic_s2_has_no_estimate_below_one_pair():
    labels = np.zeros((8, 8))
    labels[2:5, 2:5] = 1
    mask = np.ones((8, 8), bool)
    m = npoint.s2_lag_map(labels == 1, mask, periodic=False)
    assert m.shape == (16, 16)
    assert np.isnan(m[8, 8])                                          # the lag (−8, −8) has no pair
    assert np.isfinite(m[7, 7]) and m[7, 7] == 0.0                   # one pair, (0, 0) with (7, 7)


def test_radial_cuts_read_the_axes_and_eight_directions():
    rng = np.random.default_rng(0)
    m = rng.random((64, 64))
    cuts = npoint.radial_cuts(m, 20, directions=2)
    assert list(cuts["r"]) == list(range(21))
    assert cuts["r_ring"][0] == 0.0 and cuts["r_ring"][1] == pytest.approx((4 + 4 * np.sqrt(2)) / 8)
    assert np.abs(cuts["r_ring"][5:] - cuts["r"][5:]).max() < 0.15
    assert set(cuts["cuts"]) == {0, 90}
    np.testing.assert_array_equal(cuts["cuts"][0], m[0, :21])
    np.testing.assert_array_equal(cuts["cuts"][90], m[:21, 0])
    eight = npoint.radial_cuts(m, 20, directions=8)["cuts"]
    assert sorted(eight) == [0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5]
    r = np.arange(21)
    for angle in (22.5, 45.0, 135.0):                                 # the nearest pixel to r(cos θ, sin θ), wrapped
        th = np.radians(angle)
        expected = m[np.rint(r * np.sin(th)).astype(int) % 64, np.rint(r * np.cos(th)).astype(int) % 64]
        np.testing.assert_array_equal(eight[angle], expected)
    assert eight[135.0][20] == m[14, 64 - 14]
    # the isotropic average of the ring |r| ∈ [k − ½, k + ½) over signed lags, NaN ignored
    d = np.where(np.arange(64) > 32, np.arange(64) - 64, np.arange(64))
    rr = np.hypot(d[:, None], d[None, :])
    m[3, 5] = np.nan
    cuts = npoint.radial_cuts(m, 20)
    for k in (0, 1, 5, 20):
        ring = (rr >= k - 0.5) & (rr < k + 0.5)
        assert cuts["iso"][k] == pytest.approx(np.nanmean(m[ring]))


def test_autocovariance_lengths_and_specific_surface():
    r = np.arange(201)
    phi, xi = 0.3, 10.5
    s2 = phi ** 2 + phi * (1 - phi) * np.exp(-r / xi)
    out = npoint.autocovariance(s2, phi, r)
    np.testing.assert_allclose(out["chi"], s2 - phi ** 2)
    assert out["xi_e"] == 11.0                                        # the first lag with χ/χ(0) < 1/e
    assert abs(out["xi_int"] - xi) < 0.02                             # the trapezoid's h²/(12ξ) on exp(−r/ξ)
    assert out["specific_surface"] == pytest.approx(-np.pi * (s2[1] - s2[0]))
    stretched = npoint.autocovariance(s2, phi, 2.0 * r)               # the lags carry the units
    assert stretched["xi_e"] == 22.0 and stretched["xi_int"] == pytest.approx(2 * out["xi_int"])
    assert stretched["specific_surface"] == pytest.approx(out["specific_surface"] / 2)
    s2 = phi ** 2 + phi * (1 - phi) * np.cos(r / 4.0)                 # a sign change: the integral stops there
    out = npoint.autocovariance(s2, phi, r)
    k = int(np.flatnonzero(np.cos(r / 4.0) <= 0)[0])
    assert out["xi_int"] == pytest.approx(np.trapezoid(np.cos(r[:k] / 4.0), r[:k]))
    assert np.isnan(npoint.autocovariance(np.full(5, phi ** 2 + 0.1), phi, r[:5])["xi_e"])


# --- chords and the lineal path -----------------------------------------------------------------------------

def test_chords_of_a_striped_field_are_exact_and_border_runs_are_dropped():
    x = np.arange(64)
    labels = np.tile((x // 7) % 2, (10, 1)).astype(float)            # stripes of 7; the last, 63, touches the border
    mask = np.ones_like(labels, bool)
    one = npoint.chords(labels, mask, 1)
    zero = npoint.chords(labels, mask, 0)
    assert one["x"].size == 40 and (one["x"] == 7).all()              # 4 bounded stripes a row
    assert zero["x"].size == 40 and (zero["x"] == 7).all()            # the first stripe, at x = 0, is dropped
    assert one["y"].size == 0 and zero["y"].size == 0                 # a column is one run touching both borders
    labels[4, 10] = np.nan                                            # a hole: the two half-runs have no length
    one = npoint.chords(labels, mask & np.isfinite(labels), 1)
    assert one["x"].size == 39


def test_run_kernel_equals_its_numpy_twin_on_a_random_label_field():
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 3, (40, 50)).astype(float)
    labels[rng.random(labels.shape) < 0.1] = np.nan
    mask = np.isfinite(labels)
    for phase in (0, 1, 2):
        kern, twin = npoint.runs(labels, mask, phase), npoint.runs_numpy(labels, mask, phase)
        for d in ("x", "y"):
            np.testing.assert_array_equal(kern[d][0], twin[d][0])
            np.testing.assert_array_equal(kern[d][1], twin[d][1])
            assert kern[d][1].any() and not kern[d][1].all()
        c, t = npoint.chords(labels, mask, phase), npoint.chords_numpy(labels, mask, phase)
        np.testing.assert_array_equal(c["x"], t["x"])
        np.testing.assert_array_equal(c["y"], t["y"])


def test_lineal_path_is_the_direct_count_through_holes_and_borders():
    rng = np.random.default_rng(6)
    labels = (rng.random((30, 40)) < 0.6).astype(float)
    labels[rng.random(labels.shape) < 0.08] = np.nan
    mask = np.isfinite(labels)
    lengths, _ = npoint.runs(labels, mask, 1)["x"]
    valid, _ = npoint.runs(mask.astype(float), mask, 1)["x"]
    z, L = npoint.lineal_path(lengths, valid, 12)
    for zz in z:                                                      # every start whose segment is valid
        hit = tot = 0
        for row, ok in zip(labels, mask):
            for t in range(40 - zz):
                if ok[t:t + zz + 1].all():
                    tot += 1
                    hit += int((row[t:t + zz + 1] == 1).all())
        assert L[zz] == pytest.approx(hit / tot)
    assert L[0] == pytest.approx(np.count_nonzero(labels == 1) / mask.sum())


def test_lineal_path_of_the_void_phase_matches_the_boolean_closed_form(torus):
    labels, mask, _, _ = torus
    lengths, _ = npoint.runs(labels, mask, 0)["x"]
    z, L = npoint.lineal_path(lengths, np.full(N, N), 2 * A)
    # L(z) is a segment statistic of the same realisation: its error is the void fraction's σ ≈ 2.4e-3
    # (as for S₂) plus the row-sampling noise of 2048 rows; 1e-2 is a 3σ bound.
    assert np.abs(L - npoint.boolean_lineal_void(z, A, RHO)).max() < 1e-2
    assert L[0] == pytest.approx((labels == 0).mean(), abs=1e-12)


# --- the two-point cluster function -------------------------------------------------------------------------

def disc(shape, cy, cx, radius):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.hypot(yy - cy, xx - cx) <= radius


def test_one_disc_has_c2_equal_to_s2_and_the_inventory_counts_one_cluster():
    labels = disc((256, 256), 128, 128, 30).astype(float)
    mask = np.ones_like(labels, bool)
    lags = np.array([0, 1, 2, 4, 8, 16, 32, 48, 64])
    c2, inv = npoint.cluster_function(labels, mask, 1, lags, pairs=200_000, seed=0, periodic=False)
    s2 = npoint.radial_cuts(npoint.s2_lag_map(labels == 1, mask, periodic=False), 64)["iso"][lags]
    # one cluster: every pair in the phase is in the cluster, so C₂ = S₂ up to the Monte Carlo noise
    # sqrt(S₂(1 − S₂)/pairs) ≤ 4.6e-4 at φ = 0.043, and the ring's equal weighting against the draws'
    # rounding of r(cos θ, sin θ) to a pixel, second order for a smooth S₂: 3e-3 is over 4σ.
    assert np.abs(c2 - s2).max() < 3e-3
    assert c2[0] == pytest.approx(labels.mean(), abs=2e-3)
    assert inv["clusters"] == 1 and not inv["spans"]
    assert inv["largest_frac"] == pytest.approx(labels.mean())
    assert inv["sizes"].tolist() == [int(labels.sum())]


def test_two_separated_discs_have_no_c2_beyond_their_diameter_while_s2_sees_the_pair():
    labels = (disc((256, 256), 128, 60, 20) | disc((256, 256), 128, 196, 20)).astype(float)
    mask = np.ones_like(labels, bool)
    lags = np.array([0, 10, 20, 39, 41, 64, 136])
    c2, inv = npoint.cluster_function(labels, mask, 1, lags, pairs=100_000, seed=1, periodic=False)
    s2 = npoint.radial_cuts(npoint.s2_lag_map(labels == 1, mask, periodic=False), 136)["iso"]
    assert (c2[lags > 40] == 0).all()                                 # a cluster's diameter is 40
    assert (c2[lags < 40] > 0).all()
    assert s2[136] > 0 and s2[136] > s2[64]                            # the pair at the centres' separation
    assert inv["clusters"] == 2 and not inv["spans"]
    assert sorted(inv["sizes"].tolist()) == [int(disc((256, 256), 128, 60, 20).sum())] * 2
    assert inv["largest_frac"] == pytest.approx(inv["sizes"].max() / 256 ** 2)


def test_a_spanning_phase_is_reported_and_the_periodic_step_wraps():
    labels = np.zeros((32, 64))
    labels[10:14, :] = 1                                              # a band across the whole width
    mask = np.ones_like(labels, bool)
    c2, inv = npoint.cluster_function(labels, mask, 1, np.array([0, 60]), pairs=50_000, seed=2, periodic=True)
    assert inv["spans"] and inv["clusters"] == 1
    assert c2[0] == pytest.approx(labels.mean(), abs=5e-3)
    assert c2[1] > 0                                                  # a step of 60 along the band wraps onto it
    c2, _ = npoint.cluster_function(labels, mask, 1, np.array([60]), pairs=50_000, seed=2, periodic=False)
    assert c2[0] > 0                                                  # 4 columns in from either end still reach


def walk_the_torus(inside):
    """The clusters of a boolean image on the torus by a walk that keeps each pixel's place in the unrolled
    plane: the labels, and per cluster whether the walk met a pixel at two places (the cluster goes around)."""
    ny, nx = inside.shape
    lab = np.zeros(inside.shape, int)
    around = [False]
    for seed in zip(*np.nonzero(inside)):
        if lab[seed]:
            continue
        lab[seed] = len(around)
        around.append(False)
        place = {seed: seed}
        stack = [seed]
        while stack:
            i, j = stack.pop()
            ui, uj = place[i, j]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = (i + di) % ny, (j + dj) % nx
                    if (di or dj) and inside[a, b]:
                        if (a, b) not in place:
                            place[a, b] = (ui + di, uj + dj)
                            lab[a, b] = lab[seed]
                            stack.append((a, b))
                        elif place[a, b] != (ui + di, uj + dj):
                            around[-1] = True
    return lab, around


def test_periodic_clusters_are_the_torus_clusters():
    """A disc on the corner of the image is one cluster of the torus and four of the image; under the periodic
    boundary every pair of the phase is then in one cluster, so C₂ is S₂."""
    yy, xx = np.mgrid[:64, :64]
    labels = (np.hypot(np.minimum(yy, 64 - yy), np.minimum(xx, 64 - xx)) <= 10).astype(float)
    mask = np.ones_like(labels, bool)
    lags = np.array([0, 2, 4, 8, 12, 16])
    c2, inv = npoint.cluster_function(labels, mask, 1, lags, pairs=200_000, seed=3, periodic=True)
    assert inv["clusters"] == 1 and inv["sizes"].tolist() == [int(labels.sum())]
    assert inv["largest_frac"] == pytest.approx(labels.mean())
    assert inv["torus"] and not inv["spans"]                          # it meets no image of itself
    s2 = npoint.radial_cuts(npoint.s2_lag_map(labels == 1, mask, periodic=True), 16)["iso"][lags]
    assert np.abs(c2 - s2).max() < 3e-3                               # the bound of the one-disc test above
    _, inv = npoint.cluster_function(labels, mask, 1, lags, pairs=1000, seed=3, periodic=False)
    assert inv["clusters"] == 4 and not inv["torus"] and not inv["spans"]


def test_a_cluster_of_the_torus_spans_where_it_meets_its_own_image():
    n = 64
    yy, xx = np.mgrid[:n, :n]
    band = (yy >= 10) & (yy < 14)                                     # around the rows' axis
    oblique = (yy - xx) % n < 3                                        # around both axes at once
    steep = (yy - 2 * xx) % n < 3                                      # twice around one axis for once around the other
    blob = np.hypot(np.minimum(yy, n - yy), xx - 32) <= 9              # across a seam, around nothing
    stair = np.abs(yy - (10 + 30 * xx // (n - 1))) <= 1                # edge to edge, the two ends 30 rows apart
    for cluster, goes in ((band, True), (oblique, True), (steep, True), (blob, False), (stair, False)):
        assert npoint.wraps(cluster) is goes
        assert walk_the_torus(cluster)[1][1:] == [goes]
    mask = np.ones((n, n), bool)
    # the staircase touches the left and the right edge: it spans the image, and it is no ring of the torus
    assert npoint.cluster_function(stair.astype(float), mask, 1, np.array([1]), pairs=100, seed=0, periodic=False)[1]["spans"]
    assert not npoint.cluster_function(stair.astype(float), mask, 1, np.array([1]), pairs=100, seed=0, periodic=True)[1]["spans"]


@pytest.mark.parametrize("seed, phi", [(0, 0.30), (1, 0.41), (2, 0.50), (3, 0.62)])
def test_periodic_inventory_equals_a_walk_of_the_torus(seed, phi):
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.standard_normal((48, 56)), 1.5, mode="wrap")
    mask = rng.random(field.shape) > 0.03                              # holes: an invalid pixel joins nothing
    inside = (field > np.quantile(field, 1 - phi)) & mask
    labels = np.where(mask, inside.astype(float), np.nan)
    lab, around = walk_the_torus(inside)
    sizes = np.bincount(lab.ravel())[1:]
    _, inv = npoint.cluster_function(labels, mask, 1, np.array([1]), pairs=100, seed=0, periodic=True)
    assert inv["clusters"] == len(sizes) and sorted(inv["sizes"].tolist()) == sorted(sizes.tolist())
    assert inv["largest_frac"] == pytest.approx(sizes.max() / mask.sum())
    largest = np.flatnonzero(sizes == sizes.max()) + 1
    if len(largest) == 1:
        assert inv["spans"] is around[largest[0]]
    for k in np.unique(lab)[1:]:
        assert npoint.wraps(lab == k) is around[k]


def test_same_cluster_kernel_equals_its_numpy_twin():
    rng = np.random.default_rng(7)
    lab = rng.integers(-1, 4, (50, 70)).astype(np.int32)              # −1 invalid, 0 void, 1..3 clusters
    y0 = rng.integers(0, 50, 5000)
    x0 = rng.integers(0, 70, 5000)
    y1 = y0 + rng.integers(-60, 61, 5000)
    x1 = x0 + rng.integers(-80, 81, 5000)
    K = npoint.kernels()
    for periodic in (False, True):
        assert K["same_cluster"](lab, y0, x0, y1, x1, periodic) == npoint.same_cluster_numpy(lab, y0, x0, y1, x1, periodic)
    hits, trials = K["same_cluster"](lab, y0, x0, y1, x1, True)
    assert trials == np.count_nonzero((lab[y0, x0] >= 0) & (lab[y1 % 50, x1 % 70] >= 0)) and 0 < hits < trials


# --- S₃ ----------------------------------------------------------------------------------------------------

def test_union_area_oracle_reproduces_the_two_disc_closed_form():
    for r in (0.0, 5.0, 12.0, 20.0, 23.9, 30.0):
        two = npoint.union_area_of_discs(np.array([[0.0, 0.0], [0.0, r]]), A)
        assert two == pytest.approx(npoint.union_area_two_discs(r, A), rel=1e-5, abs=1e-3)
    three = npoint.union_area_of_discs(np.array([[0.0, 0.0], [0.0, 100.0], [100.0, 0.0]]), A)
    assert three == pytest.approx(3 * np.pi * A ** 2, rel=1e-5)


def test_three_point_equilateral_on_the_boolean_model_matches_the_closed_form(torus):
    labels, mask, per, _ = torus
    lags = np.array([0, 6, 9, 12, 18, 24, 36])
    s3 = npoint.three_point(labels, mask, 0, "equilateral", lags, pairs=400_000, seed=0, periodic=True)
    oracle = npoint.boolean_s3_void_equilateral(lags, A, RHO)
    # Monte Carlo noise sqrt(S₃(1 − S₃)/pairs) ≤ 8e-4, and the realisation's void-fraction mode σ(φ̂) ≈
    # 2.4e-3 (the S₂ test) enters S₃ through exp(−ρA₃) as (A₃/πa²) 2φσ, up to 4e-3 near r = a: 1e-2 is
    # over 2σ. The vertices rounded to pixels stretch a side by 0.05 px on average at r = 6 (0.08 at
    # r = 3, where S₃ falls by 0.028 a pixel), so the comparison starts at r = 6.
    assert np.abs(s3 - oracle).max() < 1e-2
    assert s3[0] == pytest.approx((labels == 0).mean(), abs=5e-3)
    s2 = npoint.radial_cuts(per, 72)["iso"]
    col = npoint.three_point(labels, mask, 0, "collinear", lags, pairs=200_000, seed=0, periodic=True)
    assert (col <= s2[lags] + 4e-3).all()                             # three points on a line: S₃ ≤ S₂(r)
    assert (col[1:] < s2[lags[1:]] - 1e-2).all()                      # and strictly below where the third point is free
    iso = npoint.three_point(labels, mask, 0, "right_isosceles", lags, pairs=100_000, seed=0, periodic=True)
    assert (iso <= s2[lags] + 5e-3).all()


def test_three_point_kernel_equals_its_numpy_twin():
    rng = np.random.default_rng(8)
    ind = rng.integers(-1, 2, (40, 60)).astype(np.int8)
    pts = [rng.integers(-10, 50, 4000) for _ in range(3)] + [rng.integers(-10, 70, 4000) for _ in range(3)]
    y0, y1, y2, x0, x1, x2 = pts
    y0, x0 = np.clip(y0, 0, 39), np.clip(x0, 0, 59)                   # anchors are drawn inside the image
    K = npoint.kernels()
    for periodic in (False, True):
        assert K["three_point"](ind, y0, x0, y1, x1, y2, x2, periodic) == npoint.three_point_numpy(ind, y0, x0, y1, x1, y2, x2, periodic)
    hits, trials = K["three_point"](ind, y0, x0, y1, x1, y2, x2, False)
    assert 0 < hits < trials < 4000


def test_three_point_refuses_an_unknown_shape():
    labels = np.zeros((16, 16))
    labels[4:8, 4:8] = 1
    with pytest.raises(ValueError, match="shape"):
        npoint.three_point(labels, np.ones((16, 16), bool), 1, "square", np.array([1]), pairs=10, seed=0, periodic=False)


# --- the Boolean oracle ------------------------------------------------------------------------------------

def test_boolean_model_stamps_every_pixel_within_a_of_a_centre_on_the_torus():
    rng = np.random.default_rng(11)
    shape, a = (48, 64), 5.5
    n = round(0.004 * shape[0] * shape[1])
    cy, cx = rng.uniform(0, shape[0], n), rng.uniform(0, shape[1], n)
    cover = np.zeros(shape, bool)
    npoint.kernels()["stamp_discs"](cover, cy, cx, a)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    dy = np.abs(yy[..., None] - cy)
    dx = np.abs(xx[..., None] - cx)
    dy, dx = np.minimum(dy, shape[0] - dy), np.minimum(dx, shape[1] - dx)   # the torus's shorter way round
    np.testing.assert_array_equal(cover, (np.hypot(dy, dx) <= a).any(axis=-1))
    labels = npoint.boolean_model(shape, a, 0.004, seed=11)
    assert set(np.unique(labels)) == {0.0, 1.0} and labels.dtype == np.float64
    assert npoint.boolean_lineal_void(0.0, a, 0.004) == pytest.approx(npoint.boolean_s2_void(0.0, a, 0.004))


# --- the whole result -------------------------------------------------------------------------------------

def test_npoint_statistics_refuses_a_field_that_is_not_binarized():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=re.escape(REFUSAL)):
        npoint.npoint_statistics(rng.random((32, 32)))
    with pytest.raises(ValueError, match=re.escape(REFUSAL)):
        npoint.npoint_statistics(np.zeros((32, 32)))                  # one phase
    with pytest.raises(ValueError, match=re.escape(REFUSAL)):
        npoint.npoint_statistics(np.where(rng.random((32, 32)) < 0.5, -1.0, 1.0))


def test_npoint_statistics_runs_end_to_end_with_both_estimators():
    labels = npoint.boolean_model((256, 256), 8, 0.003, seed=4)
    labels[:3, :3] = np.nan
    out = npoint.npoint_statistics(labels, phase=0, boundary="both", r_max=256, directions=8, three_point="all",
                                   pairs=20_000, seed=1, quantum=2.0)
    assert out["r_max"] == 128 and out["phases"] == 2
    assert set(out["S2"]) == {"periodic", "aperiodic"}
    valid = np.isfinite(labels)
    phi0 = np.count_nonzero(labels == 0) / valid.sum()
    assert out["phi"][0] == pytest.approx(phi0) and out["phi"][0] + out["phi"][1] == pytest.approx(1.0)
    for est in out["S2"].values():
        assert est["r"].size == 129 and est["iso"].size == 129 and len(est["cuts"]) == 8
        assert est["r_ring"].size == 129 and est["r_ring"][1] == pytest.approx(1.2071, abs=1e-4)
        assert est["iso"][0] == pytest.approx(phi0, abs=1e-12)
        for key in ("chi", "xi_e", "xi_int", "specific_surface"):
            assert key in est
    for p in (0, 1):
        for d in ("x", "y"):
            ch = out["chords"][p][d]
            assert ch["count"] == ch["lengths"].size > 0 and ch["mean"] == pytest.approx(ch["lengths"].mean())
            raw = npoint.chords(labels, valid, p)[d]
            np.testing.assert_allclose(ch["lengths"], raw / 2.0)       # the quantum
            z, L = out["lineal"][p][d]
            assert z[-1] == 128 and L[0] == pytest.approx(out["phi"][p], abs=1e-12)
            assert (np.diff(L) <= 1e-12).all()
    assert out["C2"]["clusters"] >= 1 and out["C2"]["r"][0] == 0
    assert (out["C2"]["values"] <= out["S2"]["aperiodic"]["iso"][out["C2"]["r"]] + 2e-2).all()
    assert set(out["S3"]) == {"equilateral", "right_isosceles", "collinear"}
    for s3 in out["S3"].values():
        assert s3["values"].shape == s3["r"].shape and np.nanmax(s3["values"]) <= 1.0
    assert any("quarter" in w for w in out["warnings"])              # r_max 128 > 64 under the periodic estimator


def test_npoint_statistics_defaults_and_warnings():
    labels = np.zeros((128, 96))
    labels[60:64, 40:44] = 1                                          # a 16-pixel phase: under 1 %, few chords
    out = npoint.npoint_statistics(labels, r_max=16, pairs=5_000)
    assert set(out["S2"]) == {"aperiodic"} and set(out["S3"]) == {"equilateral"}
    assert set(out["S2"]["aperiodic"]["cuts"]) == {0, 90}
    assert out["r_max"] == 16 and "C2" in out and "chords" in out
    assert any(w.startswith("phase 1 covers") for w in out["warnings"])
    assert any("chords along" in w for w in out["warnings"])
    assert not any("quarter" in w for w in out["warnings"])
    out = npoint.npoint_statistics(labels, r_max=16, chords=False, clusters=False, three_point="off", pairs=5_000)
    assert "chords" not in out and "lineal" not in out and "C2" not in out and "S3" not in out


# --- the statistics of a field's own values -------------------------------------------------------------------

def _smoothed(n=512, s=4.0, seed=5):
    """White noise smoothed by a Gaussian of width s on the torus, standardized: ρ(r) = exp(−r² / 4s²)."""
    from scipy import ndimage

    g = ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal((n, n)), s, mode="wrap")
    return (g - g.mean()) / g.std()


def test_the_two_point_map_of_values_is_the_average_over_the_valid_pairs():
    z = _smoothed(n=96)
    mask = np.ones(z.shape, bool)
    periodic = npoint.two_point_lag_map(z, mask, periodic=True)
    for dy, dx in ((0, 0), (0, 1), (3, 0), (5, 7)):
        assert periodic[dy, dx] == pytest.approx(np.mean(z * np.roll(z, (-dy, -dx), axis=(0, 1))), abs=1e-12)
    mask[20:40, 30:55] = False                                              # a hole takes part in no pair
    aperiodic = npoint.two_point_lag_map(np.where(mask, z, np.nan), mask, periodic=False)
    for dy, dx in ((0, 1), (3, 0), (5, 7)):
        a, b = np.where(mask, z, np.nan)[:96 - dy, :96 - dx], np.where(mask, z, np.nan)[dy:, dx:]
        both = np.isfinite(a) & np.isfinite(b)
        assert aperiodic[dy, dx] == pytest.approx(np.mean((a * b)[both]), abs=1e-12)


def test_a_smoothed_noise_has_its_gaussian_correlation_and_lengths():
    s = 4.0
    out = npoint.value_statistics(3.0 + 2.0 * _smoothed(s=s), boundary="both", r_max=32, three_point="off")
    assert out["input"] == "values" and out["mean"] == pytest.approx(3.0) and out["std"] == pytest.approx(2.0)
    assert set(out["S2"]) == {"periodic", "aperiodic"} and "S3" not in out and "phi" not in out
    for stats in out["S2"].values():
        r = stats["r_ring"][:17]
        np.testing.assert_allclose(stats["iso"][:17], np.exp(-r ** 2 / (4 * s * s)), atol=0.02)
        np.testing.assert_array_equal(stats["chi"], stats["iso"])            # the mean is already out
        assert 2 * s < stats["xi_e"] < 2 * s + 1.5 and "specific_surface" not in stats      # the first ring past 2s
    assert out["S2"]["periodic"]["iso"][0] == pytest.approx(1.0, abs=1e-12)


def test_on_a_label_field_the_correlation_is_chi_over_its_value_at_zero():
    labels = npoint.boolean_model((128, 128), 8.0, 0.0028, 0).astype(np.float64)
    of_labels = npoint.npoint_statistics(labels, boundary="periodic", r_max=32, chords=False, clusters=False,
                                         three_point="off")["S2"]["periodic"]
    of_values = npoint.value_statistics(labels, boundary="periodic", r_max=32, three_point="off")["S2"]["periodic"]
    np.testing.assert_allclose(of_values["iso"], of_labels["chi"] / of_labels["chi"][0], atol=1e-12)


def test_sheppards_relation_ties_a_gaussian_fields_median_cut_to_its_correlation():
    z = _smoothed()
    rho = npoint.value_statistics(z, boundary="periodic", r_max=32, three_point="off")["S2"]["periodic"]["iso"]
    cut = (z >= np.median(z)).astype(np.float64)
    s2 = npoint.npoint_statistics(cut, boundary="periodic", r_max=32, chords=False, clusters=False,
                                  three_point="off")["S2"]["periodic"]["iso"]
    np.testing.assert_allclose(s2, 0.25 + np.arcsin(np.clip(rho, -1.0, 1.0)) / (2 * math.pi), atol=0.005)


def test_the_third_moment_kernel_matches_its_numpy_twin():
    rng = np.random.default_rng(3)
    z = rng.standard_normal((40, 56))
    valid = rng.uniform(size=z.shape) > 0.1
    n = 5_000
    y0, x0 = rng.integers(0, 40, n), rng.integers(0, 56, n)
    y1, x1, y2, x2 = (rng.integers(-12, 70, n) for _ in range(4))
    anchored = valid[y0, x0]
    args = (z, valid, y0[anchored], x0[anchored], y1[anchored], x1[anchored], y2[anchored], x2[anchored])
    for periodic in (False, True):
        total, trials = npoint.kernels()["three_point_moment"](*args, periodic)
        twin_total, twin_trials = npoint.three_point_moment_numpy(*args, periodic)
        assert trials == twin_trials and total == pytest.approx(twin_total, rel=1e-12)


def test_the_third_moment_vanishes_for_a_gaussian_field_and_follows_a_lognormals_closed_form():
    s, a = 4.0, 0.3
    z = _smoothed(s=s)
    gauss = npoint.value_statistics(z, boundary="periodic", r_max=32, three_point="equilateral", pairs=200_000)
    assert np.abs(gauss["S3"]["equilateral"]["values"]).max() < 0.05
    out = npoint.value_statistics(np.exp(a * z), boundary="periodic", r_max=32, three_point="equilateral",
                                  pairs=200_000)
    lags, c3 = out["S3"]["equilateral"]["r"], out["S3"]["equilateral"]["values"]
    rho = np.exp(-lags.astype(float) ** 2 / (4 * s * s))                    # the three sides are equal
    closed = (np.exp(3 * a * a * rho) - 3 * np.exp(a * a * rho) + 2) / (math.exp(a * a) - 1) ** 1.5
    assert closed[0] == pytest.approx((math.exp(a * a) + 2) * math.sqrt(math.exp(a * a) - 1))   # the skewness
    np.testing.assert_allclose(c3, closed, atol=0.15)                       # the sample's own skewness wanders


def test_values_need_a_spread_and_two_finite_pixels():
    with pytest.raises(ValueError, match="constant"):
        npoint.value_statistics(np.full((16, 16), 2.0))
    with pytest.raises(ValueError, match="finite"):
        npoint.value_statistics(np.full((16, 16), np.nan))


# --- what a run tells of its progress ---------------------------------------------------------------------------

def _stages_of(run):
    seen = []
    run(lambda stage, share: seen.append((stage, share)))
    return seen


def test_a_run_names_each_stage_with_the_share_of_its_expected_cost_behind_it():
    labels = npoint.boolean_model((128, 128), 8.0, 0.0028, 0).astype(np.float64)
    seen = _stages_of(lambda tell: npoint.npoint_statistics(labels, boundary="both", r_max=32, three_point="all",
                                                            pairs=2_000, progress=tell))
    assert list(dict.fromkeys(stage for stage, _ in seen)) == [
        "S₂ periodic", "S₂ aperiodic", "chords and lineal path", "cluster function", "S₃ equilateral",
        "S₃ right_isosceles", "S₃ collinear"]
    shares = [share for _, share in seen]
    assert shares[0] == 0.0 and shares == sorted(shares) and shares[-1] < 1.0
    lags = len(npoint._lags(32))                       # a Monte Carlo stage moves at every lag
    assert sum(stage == "cluster function" for stage, _ in seen) == lags
    assert sum(stage == "S₃ collinear" for stage, _ in seen) == lags
    off = _stages_of(lambda tell: npoint.npoint_statistics(labels, r_max=32, chords=False, clusters=False,
                                                           three_point="off", progress=tell))
    assert off == [("S₂ aperiodic", 0.0)]              # a statistic switched off is no stage


def test_a_run_on_values_names_the_correlation_and_the_third_moment():
    seen = _stages_of(lambda tell: npoint.value_statistics(_smoothed(n=96), boundary="periodic", r_max=32,
                                                           pairs=2_000, progress=tell))
    assert list(dict.fromkeys(stage for stage, _ in seen)) == ["ρ periodic", "C₃ equilateral"]
    shares = [share for _, share in seen]
    assert shares[0] == 0.0 and shares == sorted(shares) and shares[-1] < 1.0


def test_progress_changes_no_number():
    labels = npoint.boolean_model((96, 96), 8.0, 0.0028, 1).astype(np.float64)
    quiet = npoint.npoint_statistics(labels, r_max=24, pairs=3_000)
    told = npoint.npoint_statistics(labels, r_max=24, pairs=3_000, progress=lambda stage, share: None)
    np.testing.assert_array_equal(quiet["C2"]["values"], told["C2"]["values"])
    np.testing.assert_array_equal(quiet["S3"]["equilateral"]["values"], told["S3"]["equilateral"]["values"])
    np.testing.assert_array_equal(quiet["S2"]["aperiodic"]["iso"], told["S2"]["aperiodic"]["iso"])
