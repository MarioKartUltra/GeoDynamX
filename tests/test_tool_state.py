# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Tool state (spec 48 §3.5): a closed tool window reopens where it was. The Generalized spectrum
window reports its controls and its last result and draws them again with no job; the main window
keeps that state per layer and tool, restores it when the tool is built anew, and marks it stale
when the layer lands anew."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets
from test_fitting_tools_shell import _leaders_result
from test_generalized_spectrum_window import LOG2_L, _two_population_sets

from dynamix.shell.spectra_board import SpectraBoardModel


class _Host(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.spectra_board = SpectraBoardModel(self)
        self.status: list = []
        self._layer_by_id: dict = {}

    def _notify(self, text, tier="status"):
        self.status.append(text)


@pytest.fixture
def host(qtbot):
    widget = _Host()
    qtbot.addWidget(widget)
    return widget


@pytest.fixture
def win(qtbot, clean_registry):
    from dynamix.shell.main_window import MainWindow

    window = MainWindow(steps=())
    qtbot.addWidget(window)
    return window


def _quick(w) -> None:
    """A small grid, so a Compute takes a moment."""
    for label, value in (("q min", -2.0), ("q max", 2.0), ("Δq", 1.0), ("γ min", 0.0), ("γ max", 2.0),
                         ("Δγ", 1.0), ("δ min", 0.0), ("δ max", 1.0), ("Δδ", 0.5), ("Δh", 0.1)):
        w.spins[label].setValue(value)


def test_the_generalized_window_restores_its_controls_and_result_with_no_job(qtbot, host):
    from dynamix.shell.generalized_spectrum_window import GeneralizedSpectrumWindow

    w = GeneralizedSpectrumWindow(_two_population_sets(), log2_L=LOG2_L, parent=host)
    qtbot.addWidget(w)
    _quick(w)
    w.auto_amplitude_check.setChecked(False)
    w.spins["log₂ amplitude reference"].setValue(1.0)
    with qtbot.waitSignal(w.fitChanged, timeout=60000):
        w.apply_button.click()
    assert w._fit is not None and w._last_result is not None
    state = w.tool_state()
    assert state["spins"]["q max"] == 2.0 and state["auto_amplitude"] is False and state["result"] is w._last_result
    w2 = GeneralizedSpectrumWindow(_two_population_sets(), log2_L=LOG2_L, parent=host)
    qtbot.addWidget(w2)
    assert w2._fit is None
    w2.restore_tool_state(state)
    assert w2._jobs == {}                                              # drawn again, no job
    assert w2._fit is not None and w2.spins["q max"].value() == 2.0 and not w2.auto_amplitude_check.isChecked()
    np.testing.assert_allclose(w2.curve.getData()[1], w.curve.getData()[1], equal_nan=True)
    assert w2.spectrum().same_fit_as(w.spectrum())
    assert not w2.readout.text().startswith("The result changed")
    w3 = GeneralizedSpectrumWindow(_two_population_sets(), log2_L=LOG2_L, parent=host)
    qtbot.addWidget(w3)
    w3.restore_tool_state(state, stale=True)
    assert w3._fit is not None and w3.readout.text().startswith("The result changed since this spectrum")
    assert hasattr(w, "_geometry_memory")                              # the window remembers its size


def test_the_main_window_keeps_a_tool_s_state_per_layer_and_restores_it_when_built_anew(win, qtbot):
    win._active_result = _leaders_result()                             # no engine stamp: built anew each click
    win._refresh_samples_buttons()
    win._on_generalized_button_clicked()
    first = win._generalized_window
    qtbot.addWidget(first)
    _quick(first)
    with qtbot.waitSignal(first.fitChanged, timeout=60000):
        first.apply_button.click()
    assert first._fit is not None
    layer_id = win._tools_owner
    state = win.spectra_board.tool_state(layer_id, "GeneralizedSpectrumWindow")
    assert state is not None and state.settings["result"] is first._last_result and state.spectrum is not None
    live = [e for e in win.spectra_board.entries() if e.state == "live" and e.kind == "generalized"]
    assert len(live) == 1
    first.close()
    win._on_generalized_button_clicked()
    second = win._generalized_window
    qtbot.addWidget(second)
    assert second is not first and second._fit is not None and second._jobs == {}   # restored, no job
    assert second.spins["q max"].value() == 2.0
    np.testing.assert_allclose(second.curve.getData()[1], first.curve.getData()[1], equal_nan=True)
    live_after = [e for e in win.spectra_board.entries() if e.state == "live" and e.kind == "generalized"]
    assert [e.key for e in live_after] == [live[0].key]               # the live row followed, not doubled
    win._forget_layer_tools(layer_id)                                  # the layer lands anew
    assert win._generalized_window is None
    assert win.spectra_board.tool_state(layer_id, "GeneralizedSpectrumWindow").stale is True
    win._on_generalized_button_clicked()
    third = win._generalized_window
    qtbot.addWidget(third)
    assert third._fit is not None and third.readout.text().startswith("The result changed since this spectrum")
