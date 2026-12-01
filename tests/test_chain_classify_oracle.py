# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The seam classifier's straightness held to its plain per-chain twin, the scan of the level for
each chain's finest point: the same value for every chain to the rounding of a mean, and the same
tags."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import fbm2d
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.core.wtmm_backend import run_wtmm2d
from dynamix.devices.chain_classify import (_FIT_A_MAX_FRACTION, ChainClassify, _fit_masked,
                                            chain_straightness)
from dynamix.devices.estimators import HOLDER_ESTIMATORS


def _reference_chain_straightness(chain: dict, extrema0: dict) -> float:
    arg = extrema0.get("arg")
    line_id = extrema0.get("line_id")
    if arg is None or line_id is None:
        return float("nan")

    ex = np.asarray(extrema0.get("x", ()))
    ey = np.asarray(extrema0.get("y", ()))
    cx = chain.get("x")
    cy = chain.get("y")
    if cx is None or cy is None or len(cx) == 0 or len(cy) == 0:
        return float("nan")
    if len(ex) == 0 or len(ey) == 0:
        return float("nan")

    match = np.flatnonzero((ex == cx[0]) & (ey == cy[0]))
    if match.size == 0:
        return float("nan")

    line_id = np.asarray(line_id)
    lid = int(line_id[match[0]])
    if lid < 0:
        return float("nan")

    on_line = line_id == lid
    if not on_line.any():
        return float("nan")

    arg_line = np.asarray(arg, dtype=np.float64)[on_line]
    return float(np.abs(np.mean(np.exp(2j * arg_line))))


def _reference_apply(result: dict, params: dict) -> dict:
    chains = result.get("chains") or []
    extrema = result.get("extrema") or []
    extrema0 = extrema[0] if extrema else {}
    estimator = HOLDER_ESTIMATORS[str(params["estimator"])]
    fit_a_min = float(params["fit_a_min"])
    shape = result.get("_shape")
    fit_a_max = min(shape) * _FIT_A_MAX_FRACTION if shape else None

    classified = []          # [(chain, tagged_bool), ...], order preserved
    for chain in chains:
        h = estimator(_fit_masked(chain, fit_a_min, fit_a_max))
        straightness = _reference_chain_straightness(chain, extrema0)
        tags = []
        if straightness >= float(params["straightness_min"]):
            if params["h_step_lo"] <= h <= params["h_step_hi"]:
                tags.append("seam_step")
            if params["h_delta_lo"] <= h <= params["h_delta_hi"]:
                tags.append("seam_delta")
        if tags:
            tagged_chain = dict(chain)
            tagged_chain["tags"] = tags
            tagged_chain["tag_origin"] = "device:chain_classify"
            classified.append((tagged_chain, True))
        else:
            classified.append((chain, False))

    out = dict(result)
    if params["action"] == "exclude":
        out["chains"] = [c for c, tagged in classified if not tagged]
        out["chains_excluded"] = [c for c, tagged in classified if tagged]
        out["_chains_dropped"] = len(out["chains_excluded"])
    else:
        out["chains"] = [c for c, _tagged in classified]
    out["_show_ghosts"] = bool(params["show_ghosts"])
    return out


def _params(**over):
    d = {p.name: p.default for p in ChainClassify.params}
    d.update(over)
    return d


#: Bands wide enough that the straightness cut alone decides most tags.
WIDE = dict(h_step_lo=-3.0, h_step_hi=3.0, h_delta_lo=-3.0, h_delta_hi=0.0)


@pytest.fixture(scope="module")
def wtmm():
    n = 256
    field = RasterField(name="fbm", values=fbm2d(n, 0.4, seed=3), frame=LocalFrame(units="px"),
                        x_axis=np.arange(float(n)), y_axis=np.arange(float(n)))
    res = run_wtmm2d(field, {"n_oct": 4, "n_voice": 4})
    res["_shape"] = (n, n)
    return res


def _same_straightness(chains, extrema0):
    ref = np.array([_reference_chain_straightness(c, extrema0) for c in chains], dtype=np.float64)
    one = np.array([chain_straightness(c, extrema0) for c in chains], dtype=np.float64)
    assert all(type(chain_straightness(c, extrema0)) is float for c in chains[:3])
    # a line's mean is summed as a row of an array here and as a vector there
    np.testing.assert_allclose(one, ref, rtol=1e-12, atol=0.0, equal_nan=True)
    return ref


def _same_apply(result, params):
    got = ChainClassify().apply(result, params)
    ref = _reference_apply(result, params)
    assert got.keys() == ref.keys()
    for key in ref:
        if key in ("chains", "chains_excluded"):
            assert len(got[key]) == len(ref[key])
            for a, b in zip(got[key], ref[key]):
                assert a.keys() == b.keys()
                assert a.get("tags") == b.get("tags") and a.get("tag_origin") == b.get("tag_origin")
                assert all(a[k] is b[k] for k in b if k not in ("tags", "tag_origin"))
        else:
            assert got[key] is ref[key] or got[key] == ref[key]
    return got


def test_every_chain_of_a_wtmm_result_reads_the_reference_straightness(wtmm):
    ref = _same_straightness(wtmm["chains"], wtmm["extrema"][0])
    assert np.isfinite(ref).sum() > 100


@pytest.mark.parametrize("over", [{}, WIDE, dict(WIDE, straightness_min=0.5),
                                  dict(WIDE, straightness_min=1.0), dict(WIDE, action="exclude")])
def test_the_tags_of_a_wtmm_result_are_the_reference_tags(wtmm, over):
    got = _same_apply(wtmm, _params(**over))
    if over and over.get("straightness_min") == 0.5:
        assert any(c.get("tags") for c in got["chains"])


def test_a_shown_level_reads_the_reference_straightness(wtmm):
    """With a level shown the device sees that level alone as ``extrema``."""
    for level in (1, len(wtmm["extrema"]) // 2, len(wtmm["extrema"]) - 1):
        shown = dict(wtmm, extrema=[wtmm["extrema"][level]])
        _same_straightness(wtmm["chains"], shown["extrema"][0])
        _same_apply(shown, _params(**WIDE, straightness_min=0.5))


def _level(xs, ys, line_ids, args):
    return {"x": np.asarray(xs, dtype=np.int64), "y": np.asarray(ys, dtype=np.int64),
            "mod": np.ones(len(xs)), "arg": np.asarray(args, dtype=np.float64),
            "line_id": np.asarray(line_ids, dtype=np.int64)}


def _chain(xs, ys, slope=0.0):
    k = len(xs)
    log2_scales = np.arange(1, k + 1, dtype=np.float64)
    return {"x": np.asarray(xs, dtype=np.int64), "y": np.asarray(ys, dtype=np.int64),
            "mod": 2.0 ** (slope * log2_scales), "log2_mod": slope * log2_scales,
            "log2_scales": log2_scales}


def test_edge_cases_read_the_reference_straightness():
    rng = np.random.default_rng(5)
    level = _level(
        xs=[0, 1, 2, 3, 4, 5, 6, 3, 9, 9],
        ys=[0, 0, 0, 0, 0, 0, 0, 0, 4, 5],
        line_ids=[0, 0, 0, 1, 1, -1, 2, 2, 3, 3],
        args=[0.1, 0.2, 0.15, 1.0, 1.1, 0.0, np.nan, 0.3, 2.0, 2.0])
    chains = [
        _chain([0], [0]),                        # one point
        _chain([1, 1, 2], [0, 1, 2]),            # two chains on one line
        _chain([2, 2], [0, 1]),
        _chain([3, 3], [0, 1]),                  # a repeated position: the first index's line leads
        _chain([5, 5], [0, 1]),                  # a singleton, line_id -1
        _chain([6, 6], [0, 1]),                  # a NaN argument on its line
        _chain([7, 7], [7, 8]),                  # no maximum there
        _chain([9, 9], [5, 6]),
        {"x": np.array([], np.int64), "y": np.array([], np.int64), "log2_mod": np.array([]),
         "log2_scales": np.array([])},           # an empty chain
        {"log2_mod": np.array([]), "log2_scales": np.array([])},   # no position at all
    ]
    _same_straightness(chains, level)
    _same_straightness([], level)
    _same_straightness(chains[:1], level)
    _same_straightness(chains, {})
    _same_straightness(chains, _level([], [], [], []))
    no_arg = dict(level)
    del no_arg["arg"]
    _same_straightness(chains, no_arg)
    no_ids = dict(level)
    del no_ids["line_id"]
    _same_straightness(chains, no_ids)

    # straight lines of many lengths at one argument, where the mean's rounding decides 1.0
    xs, ys, ids, args, straight = [], [], [], [], []
    for lid, n in enumerate(range(1, 120)):
        xs += list(range(n)); ys += [lid] * n; ids += [lid] * n
        args += [np.pi / 2] * n if lid % 2 else list(rng.normal(0.4, 0.01, n))
        straight.append(_chain([0, 0], [lid, lid + 1]))
    lines = _level(xs, ys, ids, args)
    _same_straightness(straight, lines)
    for over in ({}, dict(WIDE, straightness_min=1.0), dict(WIDE, straightness_min=0.999)):
        _same_apply({"chains": straight, "extrema": [lines]}, _params(**over))


def test_edge_case_results_read_the_reference_tags():
    level = _level([0, 1, 2], [0, 0, 0], [0, 0, 0], [0.0, 0.0, 0.0])
    for chains in ([], [_chain([0, 0], [0, 1])], [_chain([0], [0], slope=-1.0)]):
        for extrema in ([level], [], None):
            res = {"chains": chains, "extrema": extrema}
            _same_apply(res, _params())
            _same_apply(res, _params(action="exclude", show_ghosts=False))
    _same_apply({"extrema": [level]}, _params())
