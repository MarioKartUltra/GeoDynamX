# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The N-point statistics analyzer on a label field, its window, and the main window's button:
S₂ in both estimators, the chords and the lineal path, the cluster function and S₃, from a
binarized field (spec 52)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dynamix.core.rasterfield import RasterField
from dynamix.devices.binarize import Binarize
from dynamix.devices.npoint_statistics import NPointStatistics
from dynamix.model.device import defaults_for, is_transform


def _field(vals, name="f.npy"):
    return RasterField._from_bare_array(np.asarray(vals, dtype=np.float64), Path(name))


def _labels(n=192, seed=0):
    """A two-phase field: the Boolean model of the core, as the test oracle makes it."""
    from dynamix.core import npoint

    return npoint.boolean_model((n, n), 8.0, 0.0028, seed)


def _params(**over):
    d = defaults_for(NPointStatistics())
    d.update(over)
    return d


def test_the_analyzer_declares_itself_and_refuses_a_field_that_is_not_labels():
    dev = NPointStatistics()
    assert is_transform(dev) and dev.role == "primary" and dev.roi_margin(_params()) == 0
    with pytest.raises(ValueError, match="binarize first"):
        dev.compute(_field(np.random.default_rng(0).normal(size=(32, 32))), _params(r_max=8))
    with pytest.raises(ValueError, match="label FIELD"):
        dev.compute({"h_map": np.zeros((4, 4))}, _params())
    assert dev.inactive_params(_params(clusters=False, three_point="off")) == {"pairs", "seed"}
    assert dev.inactive_params(_params(chords=False)) == {"quantum"}


def test_the_result_carries_both_estimators_the_curve_contract_and_a_reading():
    dev = NPointStatistics()
    labels = _labels()
    res = dev.compute(_field(labels), _params(boundary="both", r_max=48, pairs=20_000))
    assert set(res["S2"]) == {"aperiodic", "periodic"}
    for stats in res["S2"].values():
        assert stats["r"][0] == 0 and stats["r"][-1] == 48 and np.isfinite(stats["iso"][:40]).all()
    phi = res["phi"][1] if 1 in res["phi"] else res["phi"]["1"]
    assert abs(res["S2"]["aperiodic"]["iso"][0] - phi) < 1e-9             # S₂(0) is the phase fraction
    assert res["r"].size == res["L"].size == 49 and abs(res["L"][0] - phi) < 1e-9   # the Curve contract: L(0) = φ
    assert np.all(np.diff(res["L"]) <= 1e-12)                                # L never increases
    assert res["C2"]["values"][0] <= res["S2"]["aperiodic"]["iso"][0] + 1e-9 and "clusters" in res["C2"]
    assert "equilateral" in res["S3"] and res["raster_out"].shape == labels.shape
    text = dev.reading(res, _params())
    assert text.startswith("phase 1: φ") and "clusters" in text
    curves = dev.curves(res, None, _params())
    assert {c.name for c in curves[:3]} == {"S₂ aperiodic", "S₂ periodic", "lineal path L(z)"}


def test_binarize_then_npoint_runs_as_a_chain_of_two_devices():
    rng = np.random.default_rng(3)
    field = _field(rng.normal(size=(128, 128)) + np.where(rng.random((128, 128)) < 0.3, 3.0, 0.0))
    labels = Binarize().compute(field, {**defaults_for(Binarize()), "divide_from": "slider", "divide": 1.5})
    res = NPointStatistics().compute(labels, _params(r_max=16, three_point="off", pairs=5_000))
    assert set(res["S2"]) == {"aperiodic"} and not res.get("S3")
    assert 0.2 < res["phi"].get(1, res["phi"].get("1")) < 0.4


def test_the_window_draws_the_panels_and_the_main_window_button_opens_it(qtbot):
    from dynamix.shell.npoint_window import NPointWindow

    res = NPointStatistics().compute(_field(_labels(128)), _params(boundary="both", r_max=32, pairs=10_000))
    window = NPointWindow(res)
    qtbot.addWidget(window)
    window.show()
    assert {name for name in window.plots} == {"S2", "cuts", "chords", "C2"}
    assert all(len(plot.listDataItems()) >= 1 for plot in window.plots.values())
    assert window.note.text().startswith("phase 1: φ") and window.figure_record()["window"] == "npoint_statistics"
    window.set_result({})
    assert window.note.text().startswith("no n-point statistics")


def test_the_main_window_enables_its_button_on_an_npoint_result(qtbot, clean_registry):
    from dynamix.shell.main_window import MainWindow

    win = MainWindow(steps=())
    qtbot.addWidget(win)
    assert not win._npoint_button.isEnabled()
    res = NPointStatistics().compute(_field(_labels(96)), _params(r_max=16, pairs=5_000, three_point="off"))
    win._active_result = res
    win._refresh_npoint_button()
    assert win._npoint_button.isEnabled()
    win._on_npoint_button_clicked()
    assert win._npoint_window is not None and win._npoint_window.isVisible()
    qtbot.addWidget(win._npoint_window)
