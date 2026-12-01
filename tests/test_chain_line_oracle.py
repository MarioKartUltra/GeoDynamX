# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Skeleton line filter's end points at a_max held to their plain twin, which flattens one
chain at a time: the same sides, the same tags and the same hints, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import fbm2d
from dynamix.core import chain_stats
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.core.wtmm_backend import run_wtmm2d
from dynamix.devices.chain_filters import _NO_HINT, ChainLineFilter


def _reference_sides(chains: list, params: dict) -> tuple:
    slope, intercept = float(params["slope"]), float(params["intercept"])
    if str(params["rule"]) == "exponent":
        h = chain_stats.stats_for(chains, str(params["estimator"]))
        finite = np.isfinite(h)
        return np.where(finite, h >= slope, False), finite
    above = np.zeros(len(chains), dtype=bool)
    finite = np.zeros(len(chains), dtype=bool)
    for i, ch in enumerate(chains):
        _ids, _ks, ls, lm = chain_stats._concat_log2([ch])
        ok = np.isfinite(ls) & np.isfinite(lm)
        if not ok.any():
            continue
        k = int(np.flatnonzero(ok)[-1])                     # the coarsest finite point, a_max
        finite[i] = True
        above[i] = bool(lm[k] >= slope * ls[k] + intercept)
    return above, finite


def _reference_data_hints(result: dict, params: dict) -> dict:
    chains = result.get("chains") or []
    if not chains:
        return {"intercept": _NO_HINT, "slope": _NO_HINT}
    slope = float(params["slope"])
    ends = []
    for ch in chains:
        _ids, _ks, ls, lm = chain_stats._concat_log2([ch])
        ok = np.isfinite(ls) & np.isfinite(lm)
        if ok.any():
            k = int(np.flatnonzero(ok)[-1])
            ends.append(float(lm[k] - slope * ls[k]))
    h = chain_stats.stats_for(chains, str(params.get("estimator", "ols")))
    h = h[np.isfinite(h)]
    return {"intercept": (min(ends), max(ends), min(ends)) if ends else _NO_HINT,
            "slope": (float(h.min()), float(h.max()), float(h.min())) if h.size else _NO_HINT}


def _params(**over):
    d = {p.name: p.default for p in ChainLineFilter.params}
    d.update(over)
    return d


def _reference_apply(result, params):
    """The device's own apply with the reference sides in place of its own."""
    dev = ChainLineFilter()
    dev._sides = _reference_sides
    return dev.apply(result, params)


def _same(result, params):
    chains = result.get("chains") or []
    got, ref = ChainLineFilter._sides(chains, params), _reference_sides(chains, params)
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype == bool and np.array_equal(a, b)
    hints, ref_hints = ChainLineFilter().data_hints(result, params), _reference_data_hints(result, params)
    assert repr(hints) == repr(ref_hints)                  # repr tells -0.0 from 0.0
    if chains:
        out, ref_out = ChainLineFilter().apply(result, params), _reference_apply(result, params)
        assert out.keys() == ref_out.keys() and out["_line_summary"] == ref_out["_line_summary"]
        assert [c.get("tags") for c in out["chains"]] == [c.get("tags") for c in ref_out["chains"]]
        assert [id(c) for c in out["chains"] if "tags" not in c] == \
            [id(c) for c in ref_out["chains"] if "tags" not in c]
    return got


@pytest.fixture(scope="module")
def wtmm():
    n = 256
    field = RasterField(name="fbm", values=fbm2d(n, 0.4, seed=3), frame=LocalFrame(units="px"),
                        x_axis=np.arange(float(n)), y_axis=np.arange(float(n)))
    return run_wtmm2d(field, {"n_oct": 4, "n_voice": 4})


@pytest.mark.parametrize("over", [dict(rule="at_max"), dict(rule="at_max", slope=0.4),
                                  dict(rule="at_max", slope=-1.0, side="faster", action="keep"),
                                  dict(rule="exponent"), dict(rule="exponent", estimator="max")])
def test_a_wtmm_result_reads_the_reference_sides_and_hints(wtmm, over):
    params = _params(**over)
    lo, hi, _snap = _reference_data_hints(wtmm, params)["intercept"]
    params["intercept"] = 0.5 * (lo + hi)                  # the reference line through the lines
    above, finite = _same(wtmm, params)
    assert finite.sum() > 100 and 0 < above.sum() < finite.sum()


def test_a_shown_level_reads_the_reference_sides_and_hints(wtmm):
    shown = dict(wtmm, extrema=[wtmm["extrema"][len(wtmm["extrema"]) // 2]])
    _same(shown, _params(rule="at_max", slope=0.3))


def _chain(ls, lm):
    return {"x": np.zeros(len(lm), np.int64), "y": np.zeros(len(lm), np.int64),
            "log2_scales": np.asarray(ls, dtype=np.float64), "log2_mod": np.asarray(lm, dtype=np.float64)}


def test_edge_cases_read_the_reference_sides_and_hints():
    chains = [
        _chain([0.0], [1.0]),                                  # one point
        _chain([0.0, 1.0, 2.0], [1.0, 0.5, np.nan]),           # the coarsest point not finite
        _chain([0.0, 1.0], [np.nan, np.nan]),                  # nothing finite
        _chain([0.0, 1.0, 2.0, 3.0], [1.0, 2.0]),              # scales longer than moduli
        _chain([0.0, np.inf], [1.0, 1.0]),                     # an infinite scale
        _chain([], []),                                        # empty
        {"x": np.zeros(2, np.int64), "log2_scales": np.array([0.0, 1.0])},   # no moduli at all
        _chain([1.0, 2.0], [-1.0, 0.0]),                       # on the reference line: a tie
        _chain([0.0, -1.0], [-0.0, 0.0]),                      # signed zeros at the end point
    ]
    for over in (dict(rule="at_max"), dict(rule="at_max", slope=1.0, intercept=-2.0),
                 dict(rule="at_max", slope=0.0, side="faster", action="keep"), dict(rule="exponent")):
        _same({"chains": chains}, _params(**over))
        _same({"chains": chains[:1]}, _params(**over))
        _same({"chains": chains[2:3]}, _params(**over))
        _same({"chains": []}, _params(**over))
        _same({}, _params(**over))
