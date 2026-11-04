# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The producer protocol (spec 48 §3.1): every fitting tool's ``spectrum()`` is a validating
:class:`~dynamix.model.spectra.Spectrum` with its bars named where the method has them, the
generalized producer's point classes follow its diagnostics, and the main window publishes each
open producer's spectrum as a live row that follows its refits and goes stale when the layer
lands anew, while a pin from the producer's button is a snapshot beside it."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets
from test_fitting_tools_shell import _leaders_result
from test_multifractal_window import _pair

from dynamix.model.spectra import Spectrum
from dynamix.shell.spectra_board import SpectraBoardModel


class _Host(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.spectra_board = SpectraBoardModel(self)
        self.status: list = []
        self.spectra_board.sent.connect(self.status.append)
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


def _check(spectrum, kind, bars: bool, curves: bool) -> None:
    assert isinstance(spectrum, Spectrum) and spectrum.kind == kind
    assert spectrum.h.shape == spectrum.D.shape and np.isfinite(spectrum.D).any()
    assert spectrum.point_class.shape == spectrum.h.shape
    assert spectrum.has_errors == bars and spectrum.bars_named
    assert ("tau" in spectrum.curves) == curves


def test_the_partition_and_construction_windows_produce_canonical_spectra(qtbot, host):
    from dynamix.shell.multifractal_window import MultifractalWindow
    from dynamix.shell.spectrum_window import SpectrumWindow

    fitter = MultifractalWindow(*_pair(), parent=host)
    qtbot.addWidget(fitter)
    _check(fitter.spectrum(), "canonical", bars=True, curves=True)
    assert fitter.spectrum().scale_window is not None
    construction = SpectrumWindow(*_pair(), parent=host)
    qtbot.addWidget(construction)
    s = construction.spectrum()
    _check(s, "canonical", bars=True, curves=True)
    assert s.tangent is None and construction.spectrum(with_tangent=True) is not None


def test_the_microcanonical_window_produces_the_histogram_and_the_box_counting(qtbot, host):
    from dynamix.shell.microcanonical_window import MicrocanonicalWindow

    rng = np.random.default_rng(1)
    window = MicrocanonicalWindow(rng.beta(4, 4, size=(64, 64)) + 0.1, parent=host)
    qtbot.addWidget(window)
    _check(window.spectrum("histogram"), "histogram", bars=True, curves=False)
    _check(window.spectrum("boxcount"), "boxcount", bars=True, curves=False)


def test_the_leaders_tools_produce_their_spectra(win, qtbot):
    win._active_result = _leaders_result()
    win._refresh_samples_buttons()
    win._on_structure_button_clicked()
    sf = win._structure_window
    qtbot.addWidget(sf)
    _check(sf.spectrum(), "structure_functions", bars=True, curves=True)
    win._on_cumulants_button_clicked()
    lc = win._cumulants_window
    qtbot.addWidget(lc)
    _check(lc.spectrum(), "cumulant", bars=False, curves=True)
    win._on_ld_button_clicked()
    ld = win._ld_window
    qtbot.addWidget(ld)
    _check(ld.spectrum(), "large_deviations", bars=False, curves=False)


def test_the_generalized_producer_classes_its_points_as_its_diagnostics_do(qtbot, host):
    from test_dh_comparison_send import _generalized_fit
    from test_spectrum_window import _per_scale_set

    from dynamix.shell.generalized_spectrum_window import GeneralizedSpectrumWindow

    w = GeneralizedSpectrumWindow(_per_scale_set()[0], log2_L=7.0, source="L1", parent=host)
    qtbot.addWidget(w)
    assert w.spectrum() is None
    w._fit = fit = _generalized_fit()
    s = w.spectrum()
    _check(s, "generalized", bars=False, curves=False)
    bounds = np.asarray(fit["boundary"], bool)
    assert (s.point_class[bounds] == "upper_bound").all() and (s.point_class[~bounds] == "estimate").all()
    w._fit["legendre"] = fit["D"] + 0.1
    assert w.spectrum("legendre").kind == "generalized" and not w.spectrum("legendre").has_bounds


def test_the_main_window_publishes_live_rows_that_follow_refits_and_go_stale(win, qtbot):
    board = win.spectra_board
    win._active_result = _leaders_result()
    win._refresh_samples_buttons()
    win._on_structure_button_clicked()
    sf = win._structure_window
    qtbot.addWidget(sf)
    live = [e for e in board.entries() if e.state == "live"]
    assert len(live) == 1 and live[0].kind == "structure_functions" and not live[0].visible
    key = live[0].key
    sf.gamma_spin.setValue(0.5)                                      # a refit: the live row follows
    assert "γ = 0.5" in board.get(key).full_name and len([e for e in board.entries() if e.state == "live"]) == 1
    sf.send_button.click()                                           # a pin: a snapshot beside it
    pinned = [e for e in board.entries() if e.state == "pinned"]
    assert len(pinned) == 1 and pinned[0].same_fit_as(board.get(key)) and pinned[0].visible
    assert board.get(key).colour == pinned[0].colour                 # the producer's hue, kept by the pin
    sf.gamma_spin.setValue(1.0)
    assert "γ = 1 " in board.get(key).full_name and "γ = 0.5" in pinned[0].full_name
    win._forget_layer_tools(win._tools_owner)                        # the layer lands anew
    assert board.get(key).stale is True and board.get(pinned[0].key).stale is False
    assert len(board) == 2                                           # kept, marked, not dropped
