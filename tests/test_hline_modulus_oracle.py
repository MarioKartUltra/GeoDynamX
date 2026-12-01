# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The chain modulus filter's ``segments`` and ``sup_all_scales`` modes held to their plain twins,
which walk each run, each section and each chain on its own: the same masks, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import fbm2d
from dynamix.core.chain_product import attach_chain_product, materialize_selection, selection_of
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.core.wtmm_backend import run_wtmm2d
from dynamix.devices.filters import (HLineModulus, _chain_sup_at, _layers, _mask_layer, _per_line,
                                     _segments_keep, narrow_selection)


def _reference_chain_sup_at(layer: dict, si: int, chains: list, nx: int) -> np.ndarray:
    mod = np.asarray(layer["mod"], float)
    out = mod.copy()
    pos = np.asarray(layer["y"], np.int64) * nx + np.asarray(layer["x"], np.int64)
    keys, vals = [], []
    for c in chains:
        cx, cy, cm = np.asarray(c["x"], np.int64), np.asarray(c["y"], np.int64), np.asarray(c["mod"], float)
        if si < cx.size:
            keys.append(cy[si] * nx + cx[si])
            vals.append(np.nanmax(cm))
    if not keys:
        return out
    keys, vals = np.asarray(keys), np.asarray(vals)
    order = np.argsort(keys, kind="stable")
    keys, vals = keys[order], vals[order]
    idx = np.searchsorted(keys, pos)
    hit = (idx < keys.size) & (keys[np.minimum(idx, keys.size - 1)] == pos)
    out[hit] = np.maximum(out[hit], vals[idx[hit]])
    return out


def _reference_segments_keep(layer: dict, shape, floor: float) -> np.ndarray:
    from dynamix.core.hlines import hline_runs

    mod = np.asarray(layer["mod"], float)
    keep = mod >= floor
    for run in hline_runs(layer, shape):
        m = mod[run]
        n = m.size
        interior = np.arange(1, n - 1)
        is_min = (m[interior] < m[interior - 1]) & (m[interior] <= m[interior + 1])
        cuts = [0, *interior[is_min].tolist(), n - 1]
        run_keep = np.zeros(n, dtype=bool)
        for a, b in zip(cuts[:-1], cuts[1:]):
            if m[a:b + 1].max() >= floor:
                run_keep[a:b + 1] = True
        keep[run] = run_keep
    return keep


def _reference_apply(result: dict, params: dict) -> dict:
    frac = float(params["frac"])
    if frac <= 0.0:
        return result
    mode = str(params["mode"])
    sel = selection_of(result)
    if sel is not None and mode in ("sup", "mean"):
        prod = result["chain_product"]
        col = np.asarray(prod["h_mod_sup" if mode == "sup" else "h_mod_mean"], float)
        peak = np.asarray(prod["scale_peak"], dtype=float)
        with np.errstate(invalid="ignore"):
            h_keep = col >= frac * peak[np.asarray(prod["h_scale"], np.int64)]
            iso_keep = (np.asarray(prod["iso_mod"], float)
                        >= frac * peak[np.asarray(prod["iso_scale"], np.int64)])
        return narrow_selection(dict(result), sel, h=h_keep, iso_pts=iso_keep)
    if sel is not None:
        result = materialize_selection(result)
    layers = _layers(result)
    chains = result.get("chains") or []
    base = result.get("_scale_idx")
    sis = [int(base)] if (base is not None and len(layers) == 1) else range(len(layers))
    stack_peak = max([float(np.nanmax(np.asarray(l["mod"], float)))
                      for l in layers if l.get("mod") is not None and len(l["mod"])]
                     + [float(np.nanmax(np.asarray(c["mod"], float))) for c in chains if len(c["mod"])],
                     default=0.0)
    out = dict(result)
    kept = []
    for si, layer in zip(sis, layers):
        mod = layer.get("mod")
        if mod is None or len(mod) == 0:
            kept.append(layer)
            continue
        mod = np.asarray(mod, float)
        lid = np.asarray(layer.get("line_id", np.full(mod.size, -1)), np.int64)
        shape = result.get("_shape") or (int(layer["y"].max()) + 1, int(layer["x"].max()) + 1)
        if mode == "segments":
            keep = _reference_segments_keep(layer, shape, frac * float(np.nanmax(mod)))
        elif mode == "sup_all_scales":
            val = _reference_chain_sup_at(layer, si, chains, int(shape[1]))
            keep = _per_line(lid, val, "sup") >= frac * stack_peak
        else:
            keep = _per_line(lid, mod, mode) >= frac * float(np.nanmax(mod))
        kept.append(_mask_layer(layer, keep))
    out["extrema"] = kept
    return out


def _same_layers(a, b):
    assert len(a) == len(b)
    for la, lb in zip(a, b):
        assert la.keys() == lb.keys()
        for k in lb:
            if hasattr(lb[k], "shape"):
                assert la[k].dtype == lb[k].dtype and np.array_equal(la[k], lb[k], equal_nan=True), k
            else:
                assert la[k] is lb[k] or la[k] == lb[k], k


def _same_apply(result, params):
    got, ref = HLineModulus().apply(result, params), _reference_apply(result, params)
    assert got.keys() == ref.keys()
    _same_layers(got.get("extrema") or [], ref.get("extrema") or [])
    for k in ref:
        if k != "extrema":
            assert got[k] is ref[k] or (k == "chains" and got[k] == ref[k]), k
    return got


def _same_helpers(result):
    layers, chains = result["extrema"], result.get("chains") or []
    base = result.get("_scale_idx")
    sis = [int(base)] if (base is not None and len(layers) == 1) else range(len(layers))
    shape = result["_shape"]
    for si, layer in zip(sis, layers):
        got, ref = _chain_sup_at(layer, si, chains, shape[1]), _reference_chain_sup_at(layer, si, chains, shape[1])
        assert got.dtype == ref.dtype and np.array_equal(got, ref, equal_nan=True)
        if len(layer["mod"]):
            for frac in (0.0, 0.2, 0.6, 1.0):
                floor = frac * float(np.nanmax(np.asarray(layer["mod"], float)))
                got, ref = _segments_keep(layer, shape, floor), _reference_segments_keep(layer, shape, floor)
                assert got.dtype == ref.dtype == bool and np.array_equal(got, ref)


MODES = ("segments", "sup_all_scales", "sup", "mean")


@pytest.fixture(scope="module")
def wtmm():
    n = 256
    field = RasterField(name="fbm", values=fbm2d(n, 0.4, seed=3), frame=LocalFrame(units="px"),
                        x_axis=np.arange(float(n)), y_axis=np.arange(float(n)))
    res = run_wtmm2d(field, {"n_oct": 4, "n_voice": 4})
    res["_shape"] = (n, n)
    return res


def test_the_helpers_read_the_reference_on_every_level(wtmm):
    _same_helpers(wtmm)


@pytest.mark.parametrize("mode", MODES)
def test_the_stack_keeps_the_reference_points(wtmm, mode):
    for frac in (0.05, 0.3):
        out = _same_apply(wtmm, {"frac": frac, "mode": mode})
    kept = sum(len(l["x"]) for l in out["extrema"])
    assert 0 < kept < sum(len(l["x"]) for l in wtmm["extrema"])


@pytest.mark.parametrize("mode", MODES)
def test_a_shown_level_keeps_the_reference_points(wtmm, mode):
    for level in (0, len(wtmm["extrema"]) // 2, len(wtmm["extrema"]) - 1):
        shown = dict(wtmm, extrema=[wtmm["extrema"][level]], _scale_idx=level)
        _same_helpers(shown)
        _same_apply(shown, {"frac": 0.3, "mode": mode})


@pytest.mark.parametrize("mode", MODES)
def test_a_selection_keeps_the_reference_points(wtmm, mode):
    stamped = attach_chain_product(dict(wtmm, extrema=[wtmm["extrema"][1]], _scale_idx=1))
    _same_apply(stamped, {"frac": 0.3, "mode": mode})


def _layer(xs, ys, mods, lids):
    return {"x": np.asarray(xs, np.int64), "y": np.asarray(ys, np.int64),
            "mod": np.asarray(mods, float), "arg": np.zeros(len(xs)), "line_id": np.asarray(lids, np.int64)}


def _chain(xs, ys, mods):
    return {"x": np.asarray(xs, np.int64), "y": np.asarray(ys, np.int64), "mod": np.asarray(mods, float)}


def test_edge_cases_keep_the_reference_points():
    # one level: a line with ties and a NaN, a two-point line, a singleton, a one-point chain
    l0 = _layer([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14], [0] * 12,
                [5.0, 2.0, 2.0, 3.0, 1.0, 1.0, 4.0, np.nan, 0.5, 2.0, 0.1, 3.0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1])
    l1 = _layer([0, 3, 10], [1, 1, 1], [1.0, 2.0, 0.5], [0, 0, -1])
    l2 = _layer([], [], [], [])
    chains = [_chain([0, 0], [0, 1], [5.0, 1.0]), _chain([3, 3, 3], [0, 1, 2], [3.0, np.nan, 9.0]),
              _chain([10], [0], [2.0]), _chain([14, 10], [0, 1], [np.nan, np.nan]),
              _chain([3], [0], [7.0]),                       # a repeated position: the first chain's
              _chain([], [], [])]
    res = {"extrema": [l0, l1, l2], "chains": chains, "_shape": (4, 16)}
    all_nan = _layer([1, 2], [3, 3], [np.nan, np.nan], [0, 0])   # the stack's peak is then NaN
    _same_helpers(res)
    _same_helpers(dict(res, extrema=[all_nan, l0, l1]))
    for mode in MODES:
        for frac in (0.0, 0.1, 0.5, 0.9, 1.0):
            _same_apply(res, {"frac": frac, "mode": mode})
            _same_apply(dict(res, extrema=[all_nan, l0, l1]), {"frac": frac, "mode": mode})
            _same_apply(dict(res, chains=[]), {"frac": frac, "mode": mode})
            _same_apply(dict(res, chains=chains[:1]), {"frac": frac, "mode": mode})
            _same_apply(dict(res, extrema=[l0], _scale_idx=0), {"frac": frac, "mode": mode})
            _same_apply(dict(res, extrema=[l1], _scale_idx=1), {"frac": frac, "mode": mode})
            _same_apply({"extrema": [], "chains": chains}, {"frac": frac, "mode": mode})
    _same_helpers(dict(res, chains=[]))
