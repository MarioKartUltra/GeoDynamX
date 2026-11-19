# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The checks on a scaling fit: the exponent between neighbouring scales, the critical order,
the part of ζ no lift moves, and two fits against each other; each on closed forms."""
from __future__ import annotations

import numpy as np
import pytest

from dynamix.core import consistency, leaders


def _samples(H=0.5, J=5, n=64, bend=0.0):
    """Every cell of level j holds 2^{jH + bend j²}: ζ(q) = qH exactly when ``bend`` is 0, and
    between levels j and j + 1 it is q (H + bend (2j + 1)) otherwise."""
    values, valid = [], []
    for j in range(1, J + 1):
        side = n // 2 ** j
        values.append(np.full((side, side), 2.0 ** (j * H + bend * j * j)))
        valid.append(np.ones((side, side), bool))
    return {"scales": 2.0 ** np.arange(1, J + 1), "cells": [(n // 2 ** j) ** 2 for j in range(1, J + 1)],
            "d": 2, "sets": {"leaders": {"values": values, "valid": valid}}}


Q = np.array([0.5, 1.0, 2.0, 3.0])


def test_the_exponent_between_neighbouring_scales_is_the_power_laws_at_every_pair():
    table = leaders.tables(_samples(H=0.4), Q)["leaders"]
    local = consistency.local_zeta(table)
    np.testing.assert_allclose(local["log2_a"], [1.5, 2.5, 3.5, 4.5])
    np.testing.assert_allclose(local["zeta"], np.outer(Q, np.full(4, 0.4)), atol=1e-9)


def test_a_bent_law_shows_as_a_drift_of_the_local_exponent():
    table = leaders.tables(_samples(H=0.3, bend=0.05), Q)["leaders"]
    local = consistency.local_zeta(table)
    want = np.outer(Q, 0.3 + 0.05 * (2 * np.arange(1, 5) + 1))
    np.testing.assert_allclose(local["zeta"], want, atol=1e-9)


def test_the_original_frame_takes_the_lift_out_of_the_local_exponent():
    table = leaders.tables(_samples(H=0.9), Q)["leaders"]
    lifted = consistency.local_zeta(table, gamma=0.5, frame="integrated")["zeta"]
    original = consistency.local_zeta(table, gamma=0.5, frame="original")["zeta"]
    np.testing.assert_allclose(lifted - original, np.outer(0.5 * Q, np.ones(4)), atol=1e-12)


def test_the_critical_order_is_where_zeta_reaches_the_dimension():
    q = np.arange(0.5, 5.01, 0.5)
    assert consistency.critical_order(q, 0.8 * q, d=2) == pytest.approx(2.5)
    assert consistency.critical_order(q[::-1], 0.8 * q[::-1], d=2) == pytest.approx(2.5)
    assert np.isnan(consistency.critical_order(q, 0.2 * q, d=2))            # never reaches d
    assert np.isnan(consistency.critical_order(q, 5.0 * q, d=2))            # above d from the first order
    assert np.isnan(consistency.critical_order([-1.0, 0.0], [1.0, 3.0], d=2))   # no positive order


def test_the_nonlinear_part_vanishes_for_a_linear_zeta_and_ignores_a_lift():
    q = np.arange(0.5, 4.01, 0.5)
    np.testing.assert_allclose(consistency.nonlinear_part(q, 0.6 * q), 0.0, atol=1e-12)
    bent = q - 0.1 * q ** 2
    np.testing.assert_allclose(consistency.nonlinear_part(q, bent), -0.1 * (q ** 2 - q), atol=1e-12)
    np.testing.assert_allclose(consistency.nonlinear_part(q, bent + 0.7 * q), consistency.nonlinear_part(q, bent),
                               atol=1e-12)
    assert np.isnan(consistency.nonlinear_part([2.0, 3.0], [1.0, 1.4])).all()   # ζ(1) outside the orders


def test_two_fits_are_compared_on_their_shared_positive_orders():
    a = {"q_list": np.array([-1.0, 1.0, 2.0, 3.0, 4.0]), "zeta": np.array([-0.9, 0.80, 1.55, 2.30, 3.02]),
         "zeta_err": np.full(5, 0.03)}
    b = {"q_list": np.array([1.0, 2.0, 3.0, 4.0, 5.0]), "zeta": np.array([0.90, 1.60, 2.30, 3.00, 3.70]),
         "zeta_err": np.full(5, 0.04)}
    got = consistency.agreement(a, b, d=2)
    np.testing.assert_allclose(got["q"], [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(got["gap"], [-0.10, -0.05, 0.0, 0.02], atol=1e-12)
    np.testing.assert_allclose(got["in_sigma"], np.abs(got["gap"]) / 0.05, atol=1e-12)
    assert got["critical_order"] == pytest.approx(2.0 + 0.4 / 0.7)           # b reaches 2 between 2 and 3
    assert got["largest"] == pytest.approx(0.10) and got["largest_above"] == pytest.approx(0.02)


def test_the_critical_order_is_read_on_the_exponents_as_computed():
    """An original-frame fit has the lift taken out of ζ; the coefficients the leaders were built
    from reach d where ζ + η q does."""
    q = np.arange(0.5, 5.01, 0.5)
    fit = {"q_list": q, "zeta": 0.3 * q, "zeta_err": np.full(q.size, 0.01)}
    assert np.isnan(consistency.agreement(fit, fit, d=2)["critical_order"])
    assert consistency.agreement(fit, fit, d=2, lift=0.5)["critical_order"] == pytest.approx(2.5)
