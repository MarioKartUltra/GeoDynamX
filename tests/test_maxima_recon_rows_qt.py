# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The 2-D WTMM's reconstruction rows in the window: with Live off a shown row waits for Run and
requests nothing; Run computes it, and the row reads its iterations, status and SNR while the
Reconstruction section adds the maxima it read; the window edges grey both rows."""
from __future__ import annotations

import re

import numpy as np
import pytest

from dynamix.core import fft_policy
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.model.device import defaults_for, get_device

FAST = {"n_oct": 1, "n_voice": 3, "recon_max_iter": 20}
NOTE = re.compile(r"\d+ it · (converged|not converged) · -?\d+\.\d dB")


@pytest.fixture(autouse=True)
def _one_thread_fftw(monkeypatch):
    monkeypatch.setattr(fft_policy, "_DOUBLE", fft_policy._PyFFTW(64, threads=1))


@pytest.fixture
def builtins(clean_registry):
    from dynamix.devices import register_builtin_devices

    register_builtin_devices()
    return clean_registry


@pytest.fixture
def win(qtbot, builtins):
    from dynamix.shell.main_window import MainWindow

    v = np.random.default_rng(4).standard_normal((40, 50)).cumsum(0).cumsum(1)
    f = RasterField(name="plain", values=v, frame=LocalFrame(), x_axis=np.arange(50.0),
                    y_axis=np.arange(40.0))
    w = MainWindow(steps=())
    qtbot.addWidget(w)
    w.load_field(f, "/nonexistent/plain.npz")
    qtbot.waitUntil(lambda: not w.is_computing, timeout=30000)
    return w


@pytest.fixture
def dispatches(monkeypatch):
    """The names of the output jobs the window starts, in order."""
    import dynamix.shell.main_window as mw

    seen: list = []
    real = mw.OutputWorker

    class _Counted(real):
        def __init__(self, layer, field, cache, source_id, name, **kw):
            seen.append(name)
            super().__init__(layer, field, cache, source_id, name, **kw)

    monkeypatch.setattr(mw, "OutputWorker", _Counted)
    return seen


def _wtmm_layer(win, qtbot):
    desc = [{"device": "wtmm2d", "params": {**defaults_for(get_device("wtmm2d")), **FAST}}]
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win.strips.set_steps(desc, field=win.field)
        win._on_chain_edited(desc)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    return win.layer


def _idle(win, qtbot):
    qtbot.waitUntil(lambda: not win.is_computing and win._out_request is None, timeout=60000)


def _row_text(win, layer, name):
    return win.layer_list._output_items[layer.layer_id][name][0].text(0)


def test_the_rows_wait_for_run_and_read_their_record(win, qtbot, dispatches):
    from dynamix.shell.main_window import _RECON_TITLE

    layer = _wtmm_layer(win, qtbot)
    rows = win.layer_list._output_rows[layer.layer_id]
    assert list(rows) == ["modulus", "argument", "reconstruction", "recon_residual"]
    win.layer_list.outputHideToggled.emit(layer.layer_id, "reconstruction", False)
    _idle(win, qtbot)
    assert dispatches == []
    assert _row_text(win, layer, "reconstruction").endswith("press Run")
    panel = win._recon_panel
    assert not win.right_panel._sections[_RECON_TITLE].isHidden()
    assert {"recon_method", "recon_coarse", "recon_unit", "recon_unowned", "recon_max_iter",
            "recon_live"} <= set(panel.visible_knobs())
    assert "recon_log10_weight" not in panel.visible_knobs()     # under mz_sobolev only
    assert panel.run_button.isEnabled()
    assert panel.run_button.toolTip() == "compute the reconstruction with these knobs"
    assert panel.readout.text() == "manual · press Run"

    key = win._output_keys(layer)["reconstruction"]
    panel.run_button.click()
    qtbot.waitUntil(lambda: key in win.cache, timeout=60000)
    _idle(win, qtbot)
    assert dispatches == ["reconstruction"]
    note = _row_text(win, layer, "reconstruction").split(" · ", 1)[1]
    assert NOTE.fullmatch(note), note
    reading = panel.readout.text()
    assert reading.startswith(note) and "% of coefficients" in reading and "% still maxima" in reading
    np.testing.assert_array_equal(win._derived_fields[layer.layer_id].values,
                                  win.cache.get(key)["raster"].astype(np.float64))


@pytest.mark.parametrize("edge", ["gaussian_taper", "daf_periodic"])
def test_the_window_edges_grey_both_rows(win, qtbot, edge):
    from dynamix.shell.layer_panel import layer_outputs

    layer = _wtmm_layer(win, qtbot)
    win._on_param_changed(0, "edge", edge)
    _idle(win, qtbot)
    step, outputs = layer_outputs(win.layer, win._layer_input())
    disabled = win._output_disabled(win.layer, step, outputs)
    reason = "the reconstruction inverts the padded transform"
    assert disabled.get("reconstruction") == reason and disabled.get("recon_residual") == reason
    assert "modulus" not in disabled
    assert not win._recon_panel.run_button.isEnabled()
    assert win._recon_panel.run_button.toolTip() == reason
