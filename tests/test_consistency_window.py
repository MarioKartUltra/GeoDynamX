# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Scaling checks window: its fit is the core's structure_fit over the chosen set, positive
orders and range; the checks it draws and reads are the core's; a held fit outlives its window."""
from __future__ import annotations

import numpy as np
import pytest

from dynamix.core import leaders
from dynamix.shell.consistency_window import ConsistencyWindow


def _samples(H=0.5, J=5, n=64, bend=0.0):
    """Every cell of level j holds 2^{jH + bend j²}, the coefficients half of it: ζ(q) = qH for
    both sets when ``bend`` is 0."""
    sets = {}
    for name, scale in (("leaders", 1.0), ("coefficients", 0.5)):
        values, valid = [], []
        for j in range(1, J + 1):
            side = n // 2 ** j
            shape = (3, side, side) if name == "coefficients" else (side, side)
            values.append(np.full(shape, scale * 2.0 ** (j * H + bend * j * j)))
            valid.append(np.ones((side, side), bool))
        sets[name] = {"values": values, "valid": valid}
    sets["coefficients"]["positive_only"] = True
    return {"scales": 2.0 ** np.arange(1, J + 1), "cells": [(n // 2 ** j) ** 2 for j in range(1, J + 1)],
            "d": 2, "sets": sets}


@pytest.fixture(autouse=True)
def _no_held_fits():
    ConsistencyWindow.held.clear()
    yield
    ConsistencyWindow.held.clear()


def test_the_window_fits_the_core_on_positive_orders_over_the_seeded_range(qtbot):
    s = _samples(H=0.8)
    window = ConsistencyWindow(s, levels=(2, 5), source="L1 · sym4")
    qtbot.addWidget(window)
    assert window.windowTitle() == "Scaling checks — L1 · sym4"
    assert [window.set_combo.itemText(i) for i in range(2)] == ["leaders", "coefficients"]
    assert window.against_combo.currentData() == "coefficients"
    fit = window.current_fit()
    assert list(fit["q"]) == list(np.arange(0.5, 5.01, 0.5)) and fit["name"] == "L1 · sym4 · leaders · 4–32 px"
    expect = leaders.structure_fit(leaders.tables(s, fit["q"])["leaders"], 2, 5)
    np.testing.assert_allclose(fit["zeta"], expect["zeta"])
    np.testing.assert_allclose(fit["zeta"], 0.8 * fit["q"], atol=1e-6)
    assert fit["levels"] == 4 and fit["range"] == (2.0, 5.0)


def test_the_panels_draw_the_fit_the_local_exponent_and_both_sets(qtbot):
    window = ConsistencyWindow(_samples(H=0.8), levels=(1, 5))
    qtbot.addWidget(window)
    for points, line in zip(window._sf_points, window._sf_lines):
        assert points.xData.size == 5 and line.xData.size == 2
    for curve in window._local_curves:                       # ζ(q)/q = H at each of the four pairs
        np.testing.assert_allclose(curve.yData, 0.8, atol=1e-6)
        np.testing.assert_allclose(curve.xData, [1.5, 2.5, 3.5, 4.5])
    main, other = window._curves["zeta"]
    np.testing.assert_allclose(main.yData, other.yData, atol=1e-6)      # leaders and coefficients share ζ
    np.testing.assert_allclose(window._curves["part"][0].yData, 0.0, atol=1e-6)
    fit = window.current_fit()
    assert fit["critical_order"] == pytest.approx(2.5)                  # ζ = 0.8 p reaches d = 2
    assert window._pc_line.isVisible() or not window.isVisible()        # placed at the critical order
    assert window._pc_line.value() == pytest.approx(2.5)
    assert fit["agreement"]["largest"] == pytest.approx(0.0, abs=1e-6)
    text = window.readout.text()
    assert "ζ(1) = 0.800" in text and "reaches d at p = 2.50" in text and "Sobolev embeddings hold" in text
    np.testing.assert_allclose(window._d_line.yData, [2.0, 2.0])        # no lift: the level is d itself


def test_a_bent_law_reads_as_a_drift_and_moving_the_range_refits_and_publishes(qtbot):
    window = ConsistencyWindow(_samples(H=0.3, bend=0.05), levels=(1, 5))
    qtbot.addWidget(window)
    low, high = window.current_fit()["drift"]
    assert low == pytest.approx(0.3 + 0.05 * 3) and high == pytest.approx(0.3 + 0.05 * 9)
    seen = []
    window.fitChanged.connect(seen.append)
    before = window.current_fit()["zeta"].copy()
    window.set_scale_window(1.0, 3.0)
    assert seen and seen[-1]["range"] == (1.0, 3.0)
    assert tuple(window._regions[1].getRegion()) == (1.0, 3.0)          # the two regions move together
    assert (window.current_fit()["zeta"] < before).all()                # the fine levels are the flatter ones
    low, high = window.current_fit()["drift"]
    assert low == pytest.approx(0.45) and high == pytest.approx(0.55)


def test_a_held_fit_is_drawn_by_every_window_until_cleared(qtbot):
    first = ConsistencyWindow(_samples(H=0.8), levels=(1, 5), source="A")
    qtbot.addWidget(first)
    first.hold()
    assert [e["name"] for e in ConsistencyWindow.held] == ["A · leaders · 2–32 px"]
    second = ConsistencyWindow(_samples(H=0.4), levels=(1, 5), source="B")
    qtbot.addWidget(second)
    assert len(second._held_items) == 2                                 # one curve in each lower panel
    held = second._held_items[0][1]
    np.testing.assert_allclose(held.yData, 0.8 * held.xData, atol=1e-6)
    second.clear_held()
    assert not ConsistencyWindow.held and not second._held_items


def test_the_set_the_orders_and_the_frame_each_refit(qtbot):
    window = ConsistencyWindow(_samples(H=0.8), gamma=0.5, levels=(1, 5))
    qtbot.addWidget(window)
    np.testing.assert_allclose(window.current_fit()["zeta"], 0.3 * window.current_fit()["q"], atol=1e-6)
    assert window.current_fit()["critical_order"] == pytest.approx(2.5)  # read on ζ + η q, as computed
    np.testing.assert_allclose(window._d_line.yData, [2.0, 2.0 - 0.5 * 5.0])
    window.frame_combo.setCurrentText("integrated")
    np.testing.assert_allclose(window.current_fit()["zeta"], 0.8 * window.current_fit()["q"], atol=1e-6)
    window.hold()                                             # held in the original frame, with its lift
    [entry] = ConsistencyWindow.held
    np.testing.assert_allclose(entry["zeta"], 0.3 * entry["q"], atol=1e-6)
    np.testing.assert_allclose(window._held_items[0][1].yData, 0.8 * entry["q"], atol=1e-6)
    window.frame_combo.setCurrentText("original")
    np.testing.assert_allclose(window._held_items[0][1].yData, 0.3 * entry["q"], atol=1e-6)
    window.frame_combo.setCurrentText("integrated")
    window.q_spin.setValue(3.0)
    assert window.current_fit()["q"][-1] == 3.0
    window.set_combo.setCurrentIndex(1)
    assert window.current_fit()["set"] == "coefficients"
    window.against_combo.setCurrentIndex(0)
    assert window.current_fit()["agreement"] is None and window._curves["zeta"][1].xData is None \
        or window._curves["zeta"][1].xData.size == 0


def test_q_max_reaches_no_lower_than_the_highest_order_the_panels_draw(qtbot):
    from dynamix.shell.consistency_window import ORDERS

    window = ConsistencyWindow(_samples(H=0.8), levels=(1, 5))
    qtbot.addWidget(window)
    window.q_spin.setValue(2.5)
    assert window.q_spin.value() == max(ORDERS) and window.current_fit()["q"][-1] == max(ORDERS)
