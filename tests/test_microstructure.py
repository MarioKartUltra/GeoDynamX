# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The descriptors of core/microstructure against the Boolean model's closed forms (Torquato ch. 5),
the random checkerboard's (ch. 8), the Gaussian level cut's (8.63), and exact small fields."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from dynamix.core import microstructure as ms, npoint  # noqa: E402

A = 12
RHO = np.log(2.0) / (np.pi * A ** 2)
N = 1024


@pytest.fixture(scope="module")
def void():
    v = npoint.boolean_model((N, N), A, RHO, seed=3) == 0
    return v, npoint.s2_lag_map(v, np.ones((N, N), bool), periodic=True)


def spectral_field(n, hurst, seed):
    """A periodic Gaussian field with spectrum k^(−2(H + 1)): Hölder exponent H in the plane."""
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :])
    k[0, 0] = 1.0
    noise = np.fft.rfft2(np.random.default_rng(seed).standard_normal((n, n)))
    return np.fft.irfft2(noise * k ** (-(hurst + 1.0)), s=(n, n))


def test_pore_size_of_the_boolean_void_within_half_a_pixel(void):
    ps = ms.pore_size(void[0])

    def closed(delta):                                   # (5.33) integrated: F(δ) = exp(−ρπ[(δ + a)² − a²])
        return np.exp(-RHO * np.pi * ((delta + A) ** 2 - A ** 2))

    for d in (2, 5, 8, 12):                              # a pixel disc's edge lies up to a pixel from the circle
        assert closed(d + 1.0) < ps["F"][d] < closed(d - 0.5)
    assert ps["F"][0] == 1.0 and ps["P"].sum() == pytest.approx(1.0)
    assert ps["mean_square"] > ps["mean"] ** 2


def test_pore_size_uses_only_the_points_a_ball_of_that_radius_fits_around():
    phase = np.ones((40, 40), bool)
    phase[20, 20] = False
    ps = ms.pore_size(phase)
    inner = 38 * 38 - 1                                  # the pixels at least one from the border, less the hole
    assert ps["support"][1] == inner and ps["F"][1] == pytest.approx((inner - 8) / inner)   # its eight neighbours fall out


def test_surface_correlations_reach_their_far_values(void):
    sc = ms.surface_correlations(void[0], 64)
    far = slice(40, 64)
    assert np.mean(sc["F_sv"][far]) == pytest.approx(sc["s"] * sc["phi"], rel=0.02)     # (2.63)
    assert np.mean(sc["F_ss"][far]) == pytest.approx(sc["s"] ** 2, rel=0.05)
    r = sc["r"][6:20]                                    # the void's F_sv: ρ[2πa − 2a arccos(r/2a)] S₂(r) inside 2a
    closed = RHO * (2 * np.pi * A - 2 * A * np.arccos(np.clip(r / (2 * A), 0, 1))) * npoint.boolean_s2_void(r, A, RHO)
    assert sc["F_sv"][6:20] / sc["s"] == pytest.approx(closed / (RHO * 2 * np.pi * A * 0.5), rel=0.06)


def test_window_variance_agrees_with_its_two_point_form_and_decays_as_the_area(void):
    sizes = [48, 64, 96, 128, 192]
    c = ms.coarseness(void[0], sizes, lag_map=void[1])
    assert c["variance"] == pytest.approx(c["variance_from_s2"], rel=0.06)              # (11.17), windows inside the map
    assert c["exponent"] == pytest.approx(-2.0, abs=0.25)                                # (11.20) beyond the disc size
    assert c["K"] > 0 and 0 < c["phi_stderr"] < 0.02
    small = np.zeros((4, 4), bool)
    small[:2] = True
    assert ms.window_variance(small, [2])[0] == pytest.approx(np.var([1, 1, 1, 0.5, 0.5, 0.5, 0, 0, 0]))


def test_small_lags_give_the_specific_surface_of_a_smooth_interface(void):
    sl = ms.small_lag(void[1], void[0].mean())
    assert sl["specific_surface"] == pytest.approx(RHO * 2 * np.pi * A * void[0].mean(), rel=0.05)   # (4.20)
    assert sl["exponent"] == pytest.approx(1.0, abs=0.1)
    assert ms.directional_slopes(void[1], void[0].mean())["anisotropy"] < 1.15


@pytest.mark.parametrize("hurst", [0.3, 0.8])
def test_level_set_of_a_rough_field_has_the_fields_exponent(hurst):
    f = spectral_field(512, hurst, seed=1)
    ind = f > np.median(f)
    lag = npoint.s2_lag_map(ind, np.ones(f.shape, bool), periodic=True)
    measured = ms.small_lag(lag, ind.mean())["exponent"]
    assert measured == pytest.approx(hurst, abs=0.17)    # φ − S₂ ∝ r^H; the pixel flattens small H upward
    assert measured < 0.95


def test_stripes_have_one_direction_of_interface():
    ind = np.zeros((128, 128), bool)
    ind[:, ::16] = ind[:, 1::16] = ind[:, 2::16] = ind[:, 3::16] = True
    lag = npoint.s2_lag_map(ind, np.ones(ind.shape, bool), periodic=True)
    d = ms.directional_slopes(lag, ind.mean(), directions=8)
    assert d["angle"][np.argmax(d["slope"])] == 0.0 and d["slope"][4] == pytest.approx(0.0, abs=1e-12)


def test_gaussian_cut_is_the_arcsine_law_at_the_median_and_inverts():
    g = np.linspace(-0.95, 0.99, 40)
    assert ms.gaussian_cut_s2(g, 0.5) == pytest.approx(0.25 + np.arcsin(g) / (2 * np.pi), abs=1e-10)
    for phi in (0.2, 0.5, 0.7):
        assert ms.gaussian_cut_s2(np.array([0.0, 1.0]), phi) == pytest.approx([phi ** 2, phi], abs=1e-6)
        assert ms.gaussian_cut_correlation(ms.gaussian_cut_s2(g, phi), phi) == pytest.approx(g, abs=2e-3)


def short_range_field(seed):
    from scipy import ndimage

    return ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal((512, 512)), 4.0, mode="wrap")


def test_gaussian_field_has_no_residual_and_a_squared_field_has_one():
    g = short_range_field(1)
    gauss = ms.gaussianity_residual(g, 32)
    squared = ms.gaussianity_residual(g ** 2, 32)        # its level set is a two-sided excursion of g
    assert gauss["rms"] < 0.004
    assert squared["rms"] > 5 * gauss["rms"]
    skewed = ms.gaussianity_residual(np.exp(2.0 * g), 32)
    assert skewed["rms"] == pytest.approx(gauss["rms"], abs=1e-9)    # normal scores remove the one-point law


def test_identities_on_formulas_and_on_a_measured_set():
    s2 = np.array([0.4, 0.3, 0.28])
    assert ms.phase_inversion_residual(0.5 * (s2.sum() - 0.5), *s2) == pytest.approx(0.0)
    r = np.array([6.0, 12.0, 20.0])
    two = npoint.boolean_s2_void(r, A, RHO)
    three = npoint.boolean_s3_void_equilateral(r, A, RHO)
    assert np.all(ms.superposition_ratio(three, two, two, two, 0.5) <= 1.0 + 1e-9)      # (5.14)
    labels = npoint.boolean_model((768, 768), A, RHO, seed=4)
    res = npoint.npoint_statistics(labels, phase=0, boundary="periodic", r_max=96, pairs=100_000)
    ck = ms.checks(res)
    assert ck["chord_ratio"]["x"] == pytest.approx(1.0, abs=0.12) and ck["chord_ratio"]["y"] == pytest.approx(1.0, abs=0.12)
    assert ck["cluster_le_s2"] < 0.01 and ck["lineal_le_cluster"] < 0.01                 # (5.24), to the Monte Carlo error


def test_connection_rule_decides_the_clusters():
    diag = np.eye(5, dtype=bool)
    assert ms.cluster_stats(diag, rule=8)["clusters"] == 1 and ms.cluster_stats(diag, rule=4)["clusters"] == 5
    s = ms.cluster_stats(diag, rule=8)
    assert s["spans_x"] and s["spans_y"] and s["largest_frac"] == 1.0
    bar = np.zeros((4, 6), bool)
    bar[1] = True
    bar[3, 0] = True
    s = ms.cluster_stats(bar, rule=4)
    assert s["spans_x"] and not s["spans_y"] and s["mean_size"] == 1.0 and s["largest_frac"] == pytest.approx(6 / 7)


def test_white_noise_at_one_half_spans_under_eight_and_not_under_four():
    noise = np.random.default_rng(0).random((256, 256))
    eight = ms.threshold_sweep(noise, [0.3, 0.5, 0.7], rule=8)
    four = ms.threshold_sweep(noise, [0.3, 0.5, 0.7], rule=4)
    assert list(eight["spans_x"]) == [False, True, True] and list(four["spans_x"]) == [False, False, True]
    assert np.all(np.diff(eight["largest_frac"]) > 0)
    pi = ms.spanning_probability(noise, [0.3, 0.45, 0.6], [16, 64], rule=8)
    assert pi.shape == (3, 2) and np.all(np.diff(pi, axis=0) >= 0)
    assert pi[0, 1] < pi[0, 0] and pi[2, 1] >= pi[2, 0]                                   # sharper at the larger tile (9.22)


def test_same_cell_function_of_square_cells_matches_the_checkerboard_weight():
    cells = np.kron(np.arange(1, 65 * 65 + 1).reshape(65, 65), np.ones((16, 16)))
    w = ms.same_cell_function(cells, [0, 8, 16, 24], pairs=200_000, seed=0)
    assert w[0] == 1.0 and w[3] == 0.0                                                    # beyond the cell's diagonal
    assert w[1] == pytest.approx(1 + (0.25 - 2.0) / np.pi, abs=0.01)                      # (8.43) at half a cell
    assert w[2] == pytest.approx(0.04507, abs=0.006)                                      # Table 8.1 at one cell
