# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The null model's statistics by a send: a layer that shows labels on one dataset, the
realization built on another dataset's grid, and the realization following the labels live."""
from __future__ import annotations

import json

import numpy as np
import pytest
from PySide6 import QtWidgets  # noqa: F401

pytest.importorskip("numba")

from dynamix.core.frames import LocalFrame                        # noqa: E402
from dynamix.core.rasterfield import RasterField                   # noqa: E402
from dynamix.model.chain import Chain, DeviceRef                   # noqa: E402
from tests.test_shell_window import stub_devices, window  # noqa: E402,F401


def _field(name, shape, seed):
    from scipy.ndimage import gaussian_filter

    v = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), 3.0, mode="wrap")
    return RasterField(name=name, values=v / v.std(), frame=LocalFrame(units="px"),
                       x_axis=np.arange(float(shape[1])), y_axis=np.arange(float(shape[0])))


def _child(win, master, field, name, device, params):
    lay = win.project.add_layer(name, master.source_id, Chain((DeviceRef(device, params),)).materialized(),
                                parent_id=master.layer_id)
    win.add_layer_row(lay, field)
    return lay


class _Pick:
    """Stands in for the routing dialog: remembers what it was offered and told, ticks one row."""

    def __init__(self, label):
        self.label, self.offered, self.caption = label, None, None

    def __call__(self, candidates, sends=(), **kwargs):
        self.offered, self.caption = candidates, kwargs.get("caption")
        return self

    def exec(self):
        return True

    def sends(self):
        return [dict(s) for c in self.offered if c["label"] == self.label for s in c["sends"]]


def _labels_of(field, divide):
    from dynamix.model.device import defaults_for, get_device

    dev = get_device("binarize")
    return np.asarray(dev.compute(field, {**defaults_for(dev), "divide_from": "slider", "divide": divide}).values)


@pytest.fixture
def two(window, qtbot):
    """A rock (64 × 64) with a layer that shows its labels, and a canvas (40 × 48) with a null model."""
    win = window
    rock, canvas = _field("rock", (64, 64), 1), _field("canvas", (40, 48), 2)
    with qtbot.waitSignal(win.resolved, timeout=10000):
        win.load_field(rock, "mem:rock")
    rock_master = win.layer
    labels = _child(win, rock_master, rock, "labels", "binarize", {"divide_from": "slider", "divide": 0.0})
    with qtbot.waitSignal(win.resolved, timeout=10000):
        win.load_field(canvas, "mem:canvas")
    null = _child(win, win.layer, canvas, "null", "null_model", {"r_max": 8, "sweeps": 10.0})
    return win, rock, labels, null


def test_the_null_model_takes_the_statistics_of_a_layer_that_shows_labels(two, qtbot, monkeypatch):
    import dynamix.shell.main_window as mw
    from dynamix.model.device import get_device

    win, rock, labels, null = two
    pick = _Pick("labels (layer)")
    monkeypatch.setattr(mw, "BusDialog", pick)
    errors, landed = [], []
    win.errored.connect(errors.append)
    win.layer_list.select_layer(null.layer_id)                     # no send yet: a continuous canvas is refused
    qtbot.waitUntil(lambda: bool(errors) and not win.is_computing, timeout=30000)
    assert "binarize first" in errors[-1]
    errors.clear()
    win.resolved.connect(landed.append)
    win._on_sends_edit_requested(null.layer_id)
    qtbot.waitUntil(lambda: bool(errors or landed) and not win.is_computing, timeout=60000)
    assert not errors, errors
    assert pick.caption == get_device("null_model").sends_caption and "labels (layer)" in {c["label"] for c in pick.offered}
    (send,) = json.loads(null.chain.steps[0].params["_sends"])
    assert send["layer"] == labels.layer_id and send["stamp"] and "role" not in send
    made = np.asarray(win.canvas._field.values)
    want = _labels_of(rock, 0.0)
    assert made.shape == (40, 48) and set(np.unique(made)) == {0.0, 1.0}
    assert made.mean() == pytest.approx(float((want == 1).mean()), abs=1e-3)
    stamp = win.canvas._field.provenance["null_model"]
    assert stamp["target"]["label"] == "labels (layer)" and stamp["target"]["shape"] == [64, 64]
    assert "statistics of labels (layer) (64 × 64 px)" in win.strips.strip(0).reading_label.text()


def test_the_realization_follows_the_labels_it_was_sent(two, qtbot, monkeypatch):
    import dynamix.shell.main_window as mw

    win, rock, labels, null = two
    monkeypatch.setattr(mw, "BusDialog", _Pick("labels (layer)"))
    landed = []
    win.resolved.connect(landed.append)
    win.layer_list.select_layer(null.layer_id)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=30000)
    win._on_sends_edit_requested(null.layer_id)
    qtbot.waitUntil(lambda: bool(landed) and not win.is_computing, timeout=60000)
    before = null.chain.steps[0].params["_sends"]
    first = float(np.asarray(win.canvas._field.values).mean())

    labels.chain = Chain((DeviceRef("binarize", {"divide_from": "slider", "divide": 0.6}),)).materialized()
    win.layer_list.select_layer(labels.layer_id)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=30000)
    landed.clear()
    win.layer_list.select_layer(null.layer_id)
    qtbot.waitUntil(lambda: bool(landed) and not win.is_computing, timeout=60000)
    assert null.chain.steps[0].params["_sends"] != before          # the stamp moved with the labels
    now = float(np.asarray(win.canvas._field.values).mean())
    assert now == pytest.approx(float((_labels_of(rock, 0.6) == 1).mean()), abs=1e-3) and abs(now - first) > 0.05


def test_a_region_s_layer_can_be_the_send(two, qtbot, monkeypatch):
    """Binarize then N-point statistics on a saved region: what that layer shows, the region's
    labels, is what the null model reads; the routing dialog of a tool with roles does not offer it."""
    import dynamix.shell.main_window as mw
    from dynamix.model.device import defaults_for, get_device

    win, rock, labels, null = two
    win.layer_list.select_layer(labels.parent_id)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=30000)
    win._on_roi_save({"roi_row": 10, "roi_col": 6, "roi_h": 40, "roi_w": 48, "boundary": "auto"})
    win.add_device("npoint_statistics")
    qtbot.waitUntil(lambda: not win.is_computing and win.layer.tags.get("roi.window") == "10,6,40,48", timeout=30000)
    region = win.layer
    desc = [{"device": "binarize", "params": {**defaults_for(get_device("binarize")), "divide_from": "slider", "divide": 0.3}},
            {"device": "npoint_statistics", "params": defaults_for(get_device("npoint_statistics"))}]
    win.strips.set_steps(desc, field=win.field)
    win._on_chain_edited(desc)
    qtbot.waitUntil(lambda: not win.is_computing and bool((win._active_result or {}).get("S2")), timeout=60000)

    name = f"{region.name} (layer)"
    assert name not in {c["label"] for c in win._sends_candidates(rock, exclude_layer_id=null.layer_id)}
    pick = _Pick(name)
    monkeypatch.setattr(mw, "BusDialog", pick)
    errors, landed = [], []
    win.layer_list.select_layer(null.layer_id)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=30000)
    win.errored.connect(errors.append)
    win.resolved.connect(landed.append)
    win._on_sends_edit_requested(null.layer_id)
    qtbot.waitUntil(lambda: bool(errors or landed) and not win.is_computing, timeout=60000)
    assert not errors, errors
    stamp = win.canvas._field.provenance["null_model"]
    assert stamp["target"]["shape"] == [40, 48] and stamp["target"]["label"] == name
    want = _labels_of(rock, 0.3)[10:50, 6:54]
    assert stamp["phi"] == pytest.approx(float((want == 1).mean()))
