# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The bounds and exact results of Torquato's Part II and the cell-problem solver, against closed
forms: layers (the arithmetic and harmonic means, exact), Dykhne's geometric mean, the planar
duality, the tabulated ζ₂ of overlapping discs (Table 22.2), and the nesting of the bounds."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from dynamix.core import effective as ef, npoint  # noqa: E402


def smooth_field(n, sigma, seed):
    from scipy import ndimage

    g = ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal((n, n)), sigma, mode="wrap")
    return (g - g.mean()) / g.std()


def test_bounds_have_their_closed_values_and_nest():
    lo, hi = ef.hashin_shtrikman(1.0, 10.0, 0.5, d=2)
    assert lo == pytest.approx(5.5 - 20.25 / 6.5) and hi == pytest.approx(5.5 - 20.25 / 15.5)
    assert ef.hashin_shtrikman(10.0, 1.0, 0.5) == pytest.approx((lo, hi))        # the order of the phases is free
    w = ef.wiener(1.0, 10.0, 0.3)
    hs = ef.hashin_shtrikman(1.0, 10.0, 0.3, d=3)
    three = ef.three_point_bounds(1.0, 10.0, 0.3, 0.4, d=3)
    assert w[0] < hs[0] < three[0] < three[1] < hs[1] < w[1]
    four = ef.four_point_bounds_2d(1.0, 10.0, 0.3, 0.4)
    three = ef.three_point_bounds(1.0, 10.0, 0.3, 0.4)
    assert three[0] <= four[0] < four[1] <= three[1]
    assert ef.four_point_bounds_2d(10.0, 1.0, 0.7, 0.6) == pytest.approx(four)   # the same medium, relabelled


def test_three_point_bounds_collapse_onto_hashin_shtrikman_at_the_ends_of_zeta():
    hs = ef.hashin_shtrikman(1.0, 10.0, 0.4)
    assert ef.three_point_bounds(1.0, 10.0, 0.4, 0.0) == pytest.approx((hs[0], hs[0]))
    assert ef.three_point_bounds(1.0, 10.0, 0.4, 1.0) == pytest.approx((hs[1], hs[1]))


def test_elastic_bounds_order_and_reduce_for_equal_phases():
    b = ef.hashin_shtrikman_elastic(1.0, 0.5, 10.0, 4.0, 0.35, d=3)
    assert b["K"][0] < b["K"][1] and b["G"][0] < b["G"][1]
    same = ef.hashin_shtrikman_elastic(2.0, 1.0, 2.0, 1.0, 0.35)
    assert same["K"] == pytest.approx((2.0, 2.0)) and same["G"] == pytest.approx((1.0, 1.0))


def test_zeta2_of_overlapping_discs_matches_the_table_and_the_phases_sum_to_one():
    a = 40
    disc = npoint.boolean_model((2048, 2048), a, np.log(2.0) / (np.pi * a ** 2), seed=0) == 1
    z = ef.zeta2(disc)
    assert z == pytest.approx(0.312, abs=0.02)          # Table 22.2 at φ₂ = 0.5; pixel discs bias it upward
    assert ef.zeta2(~disc) == pytest.approx(1.0 - z, abs=1e-9)


def test_layers_give_the_arithmetic_and_harmonic_means_exactly():
    s = np.ones((48, 64))
    s[:, :16] = 10.0
    r = ef.conductivity(s)
    harmonic, arithmetic = ef.wiener(1.0, 10.0, 0.25)
    assert r["tensor"] == pytest.approx(np.diag([harmonic, arithmetic]), abs=1e-7)


def test_log_symmetric_field_has_the_geometric_mean_and_obeys_duality():
    g = smooth_field(256, 4.0, seed=1)
    sigma = np.exp(0.8 * g)
    direct, dual = ef.conductivity(sigma), ef.conductivity(1.0 / sigma)
    assert direct["isotropic"] * dual["isotropic"] == pytest.approx(1.0, rel=2e-3)      # (15.5) with σ₀ = 1
    assert direct["isotropic"] == pytest.approx(ef.geometric_mean(sigma), rel=0.03)     # (15.36), one realization
    assert ef.matheron(sigma, 2) == pytest.approx(ef.geometric_mean(sigma))
    assert abs(ef.log_asymmetry(sigma)) < 0.3


def test_solved_two_phase_medium_lies_inside_every_bound():
    disc = npoint.boolean_model((384, 384), 12, np.log(2.0) / (np.pi * 144), seed=5) == 1
    rep = ef.two_phase_report(disc, 1.0, 10.0)
    solved = rep["solved"]["isotropic"]
    for name in ("wiener", "hashin_shtrikman", "three_point", "four_point"):
        lo, hi = rep[name]
        assert lo < solved < hi, name
    assert ef.conductivity(np.where(disc, 12.0, 1.0))["isotropic"] > solved             # monotone in σ(x)


def test_conductivity_refuses_a_nonpositive_map():
    with pytest.raises(ValueError, match="finite and positive"):
        ef.conductivity(np.zeros((8, 8)))
