# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Microcanonical spectra window (spec 48 §3.3): the histogram and box-counting constructions
drawn in their own window with their diagnostics, pinned on Spectra only when asked, and the
producer protocol's spectrum with its bars named."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets

from dynamix.shell.microcanonical_window import MicrocanonicalWindow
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


def _h_map(n=96, seed=3):
    """A map of exponents with one broad population: a binomial-like spread around 0.5."""
    rng = np.random.default_rng(seed)
    return rng.beta(4.0, 4.0, size=(n, n)) * 1.2 + 0.1


def _window(qtbot, host, **kw):
    window = MicrocanonicalWindow(_h_map(), scales=[2.0, 4.0, 8.0], parent=host, **kw)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    return window


def test_the_histogram_draws_with_its_bars_and_peak_and_the_controls_recompute(qtbot, host):
    window = _window(qtbot, host)
    h, D = window._hist_curve.getData()
    assert h.size == 80 and np.isfinite(D).sum() > 20
    assert window._peak_text.toPlainText().startswith("h*=")
    names = [label.text for _s, label in window.legend.items]
    assert names == ["microcanonical histogram (eq. 21)"]
    window.bins_spin.setValue(40)
    h2, _D2 = window._hist_curve.getData()
    assert h2.size == 40
    window.r0_combo.setCurrentText("r_min/L")
    assert window._r0_choice == "r_min/L" and 0.0 < window._r0_rel() < 1.0


def test_box_counting_and_the_gradient_histogram_switch_on_and_off(qtbot, host):
    field = np.cumsum(np.cumsum(_h_map(), axis=0), axis=1)
    window = _window(qtbot, host, gh_field=field)
    assert window._box_curve.xData is None or window._box_curve.xData.size == 0
    window.boxcount_check.setChecked(True)
    hb, Db = window._box_curve.getData()
    assert hb.size == 20 and np.isfinite(Db).any()
    assert "box-counting across r (eq. 20)" in [label.text for _s, label in window.legend.items]
    window.gh_check.setChecked(True)
    hg, _Dg = window._gh_curve.getData()
    assert hg.size == 80
    window.boxcount_check.setChecked(False)
    assert window._box_curve.xData is None or window._box_curve.xData.size == 0


def test_nothing_reaches_the_board_until_pinned_and_a_replace_keeps_the_row(qtbot, host):
    window = _window(qtbot, host)
    board = host.spectra_board
    assert len(board) == 0
    assert window.send_histogram()
    [entry] = board.entries()
    assert entry.kind == "histogram" and entry.state == "pinned" and entry.bars_named and entry.visible
    assert entry.err_kind.startswith("binomial")
    assert host.status[-1].startswith("pinned on Spectra: microcanonical histogram")
    key = entry.key
    window.bins_spin.setValue(60)
    assert board.get(key).h.size == 80                                # the pin stays as pinned
    assert window.replace_hist_button.isEnabled()
    assert window.send_histogram(replace=True)
    pinned = [e for e in board.entries() if e.state == "pinned"]
    assert len(pinned) == 1 and pinned[0].key == key and pinned[0].h.size == 60
    assert pinned[0].previous is not None
    assert window.send_boxcount()
    assert [e.kind for e in board.entries() if e.state == "pinned"] == ["histogram", "boxcount"]


def test_the_producer_protocol_gives_named_bars_and_the_pin_shifts_the_curve(qtbot, host):
    window = _window(qtbot, host)
    s = window.spectrum("histogram")
    assert s is not None and s.kind == "histogram" and s.bars_named and s.state == "live"
    np.testing.assert_allclose(s.dD[np.isfinite(s.dD)], (window._hist_dD / 3.0)[np.isfinite(window._hist_dD)])
    b = window.spectrum("boxcount")
    assert b is not None and b.kind == "boxcount" and b.bars_named and b.h.size == 20
    assert not window.pin_check.isEnabled()
    before = window._hist_curve.getData()[1].copy()
    window.set_pin_d0(1.8)
    assert window.pin_check.isEnabled()
    window.pin_check.setChecked(True)
    after = window._hist_curve.getData()[1]
    np.testing.assert_allclose(after - before, -0.2)
    assert "pinned to D₀ = 1.80" in window._hist_curve_name()
    assert window.spectrum("histogram").settings["pin_to_D0"] is True
    window.set_pin_d0(None)
    assert not window.pin_check.isEnabled() and not window.pin_check.isChecked()


def test_the_leaders_label_and_the_punctual_caveat_and_the_record(qtbot, host):
    window = _window(qtbot, host, h_map_method="wavelet_leaders", h_map_estimator="punctual")
    name = window._hist_curve_name()
    assert name.startswith("GMWLP histogram") and name.endswith("(punctual estimator)")
    record = window.figure_record()
    assert record["window"] == "microcanonical" and record["constructions"] == ["histogram"]
    assert record["settings"]["bins"] == 80 and record["range"]["units"] == "h, D(h)"
