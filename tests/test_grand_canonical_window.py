# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Grand-canonical spectrum window (spec 30 §3.11): over a sample set that carries the scale of
the supremum, D(h, β) computed off-thread, drawn as a map, a projection and a slice, and pinned on
Spectra as one slice with its own curves of q."""
import numpy as np
import pytest

from dynamix.shell.grand_canonical_window import NO_SET, GrandCanonicalWindow
from tests.test_spectra_window import _Host


@pytest.fixture
def host(qtbot):
    widget = _Host()
    qtbot.addWidget(widget)
    return widget


def _set(cusp=True, n=2048, seed=0):
    """Two-valued exponents per scale; the supremum at the leader's own scale (a cusp-like set) or
    at a²/64 clipped to the ladder (chirp-like over the coarse scales)."""
    rng = np.random.default_rng(seed)
    scales = 2.0 ** np.arange(1, 7)
    mods, sups = [], []
    for a in scales:
        h = np.where(rng.uniform(size=n) < 0.5, 0.3, 0.8)
        mods.append(a ** h)
        sups.append(np.full(n, a if cusp else float(np.clip(a * a / 64.0, 2.0, 64.0))))
    return {"scales": scales, "mods": mods, "sup_scale": sups, "weights": [1.0] * scales.size}


def _grids(w):
    for label, value in (("q min", -3.0), ("q max", 3.0), ("Δq", 0.5), ("μ min", -3.0), ("μ max", 3.0), ("Δμ", 0.5),
                         ("h min", -0.5), ("h max", 2.0), ("Δh", 0.05), ("β min", -1.0), ("β max", 2.0), ("Δβ", 0.25)):
        w.spins[label].setValue(value)


def test_the_window_offers_only_the_sets_that_carry_the_supremum_scale(qtbot):
    sets = {"CWT leaders": _set(), "CWT p-leaders": {k: v for k, v in _set().items() if k != "sup_scale"}}
    w = GrandCanonicalWindow(sets, log2_L=7.0)
    qtbot.addWidget(w)
    assert [w.source_combo.itemText(i) for i in range(w.source_combo.count())] == ["CWT leaders"]
    none = GrandCanonicalWindow({"CWT p-leaders": sets["CWT p-leaders"]}, log2_L=7.0)
    qtbot.addWidget(none)
    assert none.source_combo.currentText() == NO_SET and not none.apply_button.isEnabled()
    assert none.readout.text() == NO_SET and none.spectrum() is None
    assert not none.send_to_board()


def test_a_cusp_like_set_peaks_at_beta_zero_and_pins_a_slice_with_its_own_curves(qtbot, host):
    w = GrandCanonicalWindow({"CWT leaders": _set()}, log2_L=7.0, source="L1", parent=host)
    qtbot.addWidget(w)
    _grids(w)
    with qtbot.waitSignal(w.fitChanged, timeout=30000, check_params_cb=lambda f: bool(f.get("valid"))):
        w.apply_button.click()
    fit = w.current_fit()
    assert fit["valid"] and fit["D_hb"].shape == (fit["h"].size, fit["beta"].size)
    assert w._peak()[1] == 0.0                                    # the mass sits at β = 0
    b0 = int(np.argmin(np.abs(fit["beta"])))
    ok = np.isfinite(fit["projection"])
    np.testing.assert_allclose(fit["projection"][ok], fit["D_hb"][ok, b0])
    assert "peaks at" in w.readout.text()
    assert w.send_to_board("slice") and "pinned" in host.status[-1]
    [entry] = host.spectra_board.entries()
    assert entry.kind == "grand_canonical" and entry.identity["settings"]["beta"] == 0.0
    assert entry.identity["settings"]["curve"] == "slice" and entry.name.startswith("GC") and "β = 0" in entry.name
    assert {"tau", "h", "D"} <= set(entry.curves) and entry.q.size == fit["q"].size
    np.testing.assert_allclose(entry.D, fit["D_hb"][:, b0])
    assert w.send_to_board("projection")
    rows = host.spectra_board.entries()
    assert len(rows) == 2 and rows[1].identity["settings"]["curve"] == "projection"
    np.testing.assert_allclose(rows[1].D, fit["projection"])
    with qtbot.waitSignal(w.fitChanged):                          # the slice follows the β spin
        w.beta_spin.setValue(0.5)
    assert "β = 0.5" in w.spectrum().full_name and w.current_fit() is fit
    state = w.tool_state()
    again = GrandCanonicalWindow({"CWT leaders": _set()}, log2_L=7.0, source="L1", parent=host)
    qtbot.addWidget(again)
    again.restore_tool_state(state)
    assert again.current_fit() is not None and again.beta_spin.value() == 0.5
    with qtbot.waitSignal(w.fitChanged) as emitted:               # an edit retracts the fit
        w.spins["q max"].setValue(2.5)
    assert emitted.args[0]["valid"] is False and w.current_fit() is None


def test_a_chirp_like_set_moves_its_peak_up_in_beta(qtbot):
    w = GrandCanonicalWindow({"CWT leaders": _set(cusp=False)}, log2_L=7.0)
    qtbot.addWidget(w)
    _grids(w)
    w.spins["log₂a min"].setValue(3.0)                            # where a²/64 climbs the ladder
    with qtbot.waitSignal(w.fitChanged, timeout=30000, check_params_cb=lambda f: bool(f.get("valid"))):
        w.apply_button.click()
    assert w._peak()[1] >= 0.75


def test_the_contours_lie_on_the_map_and_are_replaced_at_every_compute(qtbot):
    import pyqtgraph as pg

    rng = np.random.default_rng(0)
    scales = 2.0 ** np.arange(1, 7)
    counts = [int((256 / a) ** 2) for a in scales]                # a covering: D(h, β) reaches 0 to 1
    sample = {"scales": scales, "mods": [a ** np.where(rng.uniform(size=n) < 0.5, 0.3, 0.8)
                                         for a, n in zip(scales, counts)],
              "sup_scale": [np.full(n, a) for a, n in zip(scales, counts)], "weights": [1.0] * scales.size}
    w = GrandCanonicalWindow({"CWT leaders": sample}, log2_L=8.0)
    qtbot.addWidget(w)
    _grids(w)

    def compute():
        with qtbot.waitSignal(w.fitChanged, timeout=30000, check_params_cb=lambda f: bool(f.get("valid"))):
            w.apply_button.click()
        return [c for c in w.image.childItems() if isinstance(c, pg.IsocurveItem)]

    contours = compute()
    assert contours and len(contours) == len(w.contours)
    image = w.image.mapRectToParent(w.image.boundingRect()).adjusted(-1e-6, -1e-6, 1e-6, 1e-6)
    for contour in contours:                                      # h across, β up, as the map
        assert image.contains(contour.mapRectToItem(w.image.parentItem(), contour.boundingRect()))
    assert len(compute()) == len(w.contours)
    w._retract()
    assert not [c for c in w.image.childItems() if isinstance(c, pg.IsocurveItem)]


def test_a_set_with_no_finite_partition_fit_says_so_and_draws_no_tau(qtbot):
    scales = 2.0 ** np.arange(1, 7)
    counts = [int((256 / a) ** 2) for a in scales]
    flat = {"scales": scales, "mods": [np.zeros(n) for n in counts],          # a constant region
            "sup_scale": [np.full(n, a) for a, n in zip(scales, counts)], "weights": [1.0] * scales.size}
    w = GrandCanonicalWindow({"CWT leaders": flat}, log2_L=8.0)
    qtbot.addWidget(w)
    _grids(w)
    w.apply_button.click()
    qtbot.waitUntil(lambda: not w.readout.text().startswith("Computing"), timeout=10000)
    assert "no finite τ(q, μ)" in w.readout.text() and not w.current_fit()["valid"]
    assert w.tau_curve.yData is None or w.tau_curve.yData.size == 0
