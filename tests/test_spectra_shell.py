# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The main window's two windows of spec 48: Spectra opens from its button and comes to the
front on every pin, and the Microcanonical spectra window opens on a result with an h-map, as a
tool of the active result, closed with the layer's other tools."""
from __future__ import annotations

import numpy as np
import pytest
from test_fitting_tools_shell import _leaders_result


@pytest.fixture
def win(qtbot, clean_registry):
    from dynamix.shell.main_window import MainWindow

    window = MainWindow(steps=())
    qtbot.addWidget(window)
    return window


def test_spectra_opens_from_its_button_and_on_every_pin(win, qtbot):
    from dynamix.shell.spectra_window import SpectraWindow

    assert win._spectra_window is None and win._spectra_button.isEnabled()
    win._open_spectra_window()
    spectra = win._spectra_window
    qtbot.addWidget(spectra)
    assert isinstance(spectra, SpectraWindow) and spectra.windowTitle() == "Spectra"
    assert spectra.board is win.spectra_board and spectra.model.rowCount() == 0
    spectra.hide()
    win._active_result = _leaders_result()
    win._refresh_dh_button()
    win._on_microcanonical_button_clicked()
    micro = win._microcanonical_window
    qtbot.addWidget(micro)
    assert micro.send_histogram()
    assert win._spectra_window is spectra and spectra.isVisible()          # the pin brought it back
    kinds = [(spectra.model.entry(i).kind, spectra.model.entry(i).state) for i in range(spectra.model.rowCount())]
    assert kinds == [("histogram", "live"), ("histogram", "pinned")]   # the live row and its snapshot
    win._open_spectra_window()
    assert win._spectra_window is spectra                                  # one per main window


def test_the_microcanonical_button_follows_the_h_map_and_its_window_is_a_tool_of_the_result(win, qtbot):
    assert not win._microcanonical_button.isEnabled()
    assert "h-map" in win._microcanonical_button.toolTip()
    win._active_result = {**_leaders_result(), "_landed": {"analysis_key": "wl-1", "filters": None}}
    win._refresh_dh_button()
    assert win._microcanonical_button.isEnabled() and not win._dh_button.isEnabled()   # an h-map, no tables
    win._on_microcanonical_button_clicked()
    micro = win._microcanonical_window
    qtbot.addWidget(micro)
    assert micro.windowTitle().startswith("Microcanonical spectra")
    assert micro._hist is not None and micro._h_map.shape == (64, 64)
    assert micro.spectrum("histogram").kind == "histogram"
    micro.close()
    win._on_microcanonical_button_clicked()                                # the same stamped result: shown again
    assert win._microcanonical_window is micro and micro.isVisible()
    win._active_result = {"h_map": None}
    win._refresh_dh_button()
    assert not win._microcanonical_button.isEnabled()
    win._active_result = {**_leaders_result(), "_landed": {"analysis_key": "wl-1", "filters": None}}
    win._refresh_dh_button()
    win._forget_layer_tools(win._tools_owner)
    assert win._microcanonical_window is None
    assert np.isfinite(micro._hist[1]).any() if micro._hist is not None else True


def test_pinned_rows_travel_with_the_project_and_removed_rows_do_not(win, qtbot, tmp_path):
    from dynamix.shell.main_window import MainWindow

    win._active_result = _leaders_result()
    win._refresh_dh_button()
    win._on_microcanonical_button_clicked()
    micro = win._microcanonical_window
    qtbot.addWidget(micro)
    assert micro.send_histogram() and micro.send_boxcount()
    pinned = win.spectra_board.board.entries("pinned")
    win.spectra_board.rename(pinned[0].key, "kept")
    win.spectra_board.remove(pinned[1].key)
    path = win._save_project_to(tmp_path / "pins.dynamix")
    assert [r["name"] for r in win.project.spectra] == ["kept"]
    other = MainWindow(steps=())
    qtbot.addWidget(other)
    other._open_project_path(path)
    rows = other.spectra_board.board.entries("pinned")
    assert [r.name for r in rows] == ["kept"] and rows[0].kind == "histogram" and rows[0].visible
    np.testing.assert_allclose(rows[0].D, pinned[0].D)
    other._open_spectra_window()
    qtbot.addWidget(other._spectra_window)
    assert [r["name"] for r in other._spectra_window.drawn_spectra()] == ["kept"]
