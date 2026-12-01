# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The CSR chain product held to its plain twin, which gathers each run of each scale on its own:
every column the same, value for value and dtype for dtype."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import fbm2d
from dynamix.core.chain_product import _derive_h_metrics, _derive_v_metrics, build_chain_product
from dynamix.core.frames import LocalFrame
from dynamix.core.hlines import hline_runs
from dynamix.core.rasterfield import RasterField
from dynamix.core.wtmm_backend import run_wtmm2d


def _reference_build_chain_product(extrema, chains, scales, shape, *, runs=None) -> dict:
    ny, nx = int(shape[0]), int(shape[1])

    has_sub = bool(extrema) and "x_sub" in extrema[0]
    h_xs, h_ys, h_mods, h_args, h_srcs, h_lens, h_scales = [], [], [], [], [], [], []
    h_xfs, h_yfs, iso_xfs, iso_yfs = [], [], [], []
    iso_xs, iso_ys, iso_mods, iso_args, iso_scs, iso_srcs = [], [], [], [], [], []
    scale_peak = np.full(len(extrema), np.nan)
    for si, layer in enumerate(extrema):
        lx = np.asarray(layer["x"], dtype=np.int64)
        ly = np.asarray(layer["y"], dtype=np.int64)
        lmod = np.asarray(layer["mod"], dtype=np.float64)
        larg = layer.get("arg")
        larg = np.asarray(larg, dtype=np.float64) if larg is not None \
            else np.full(lx.size, np.nan)
        if has_sub:
            lxf = np.asarray(layer["x_sub"], dtype=np.float64)
            lyf = np.asarray(layer["y_sub"], dtype=np.float64)
        if lmod.size and np.isfinite(lmod).any():
            scale_peak[si] = float(np.nanmax(lmod))
        layer_runs = runs[si] if runs is not None and si < len(runs) \
            else hline_runs(layer, shape)
        covered = np.zeros(lx.size, dtype=bool)
        for run in layer_runs:
            covered[run] = True
            h_xs.append(lx[run])
            h_ys.append(ly[run])
            h_mods.append(lmod[run])
            h_args.append(larg[run])
            h_srcs.append(run.astype(np.int64))
            h_lens.append(run.size)
            h_scales.append(si)
            if has_sub:
                h_xfs.append(lxf[run])
                h_yfs.append(lyf[run])
        iso = np.flatnonzero(~covered)
        if iso.size:
            iso_xs.append(lx[iso])
            iso_ys.append(ly[iso])
            iso_mods.append(lmod[iso])
            iso_args.append(larg[iso])
            iso_scs.append(np.full(iso.size, si, dtype=np.int64))
            iso_srcs.append(iso)
            if has_sub:
                iso_xfs.append(lxf[iso])
                iso_yfs.append(lyf[iso])

    h_len = np.asarray(h_lens, dtype=np.int64)
    h_off = np.concatenate([[0], np.cumsum(h_len)]).astype(np.int64)
    h_x = np.concatenate(h_xs) if h_xs else np.zeros(0, dtype=np.int64)
    h_y = np.concatenate(h_ys) if h_ys else np.zeros(0, dtype=np.int64)
    h_mod = np.concatenate(h_mods) if h_mods else np.zeros(0)
    h_arg = np.concatenate(h_args) if h_args else np.zeros(0)
    h_src = np.concatenate(h_srcs) if h_srcs else np.zeros(0, dtype=np.int64)
    h_mod_sup, h_mod_mean = _derive_h_metrics(h_mod, h_off, h_len)
    iso_x = np.concatenate(iso_xs) if iso_xs else np.zeros(0, dtype=np.int64)
    iso_y = np.concatenate(iso_ys) if iso_ys else np.zeros(0, dtype=np.int64)
    iso_mod = np.concatenate(iso_mods) if iso_mods else np.zeros(0)
    iso_arg = np.concatenate(iso_args) if iso_args else np.zeros(0)
    iso_scale = np.concatenate(iso_scs) if iso_scs else np.zeros(0, dtype=np.int64)
    iso_src = np.concatenate(iso_srcs) if iso_srcs else np.zeros(0, dtype=np.int64)

    n_v = len(chains)
    v_counts = np.asarray([len(np.asarray(c["x"])) for c in chains], dtype=np.int64)
    v_off = np.concatenate([[0], np.cumsum(v_counts)]).astype(np.int64)

    def _vcat(key, dtype):
        if n_v:
            return np.concatenate([np.asarray(c[key], dtype=dtype) for c in chains])
        return np.zeros(0, dtype=dtype)

    v_x = _vcat("x", np.int64)
    v_y = _vcat("y", np.int64)
    v_mod = _vcat("mod", np.float64)
    v_scale = (np.concatenate([np.arange(k, dtype=np.int64) for k in v_counts])
               if n_v else np.zeros(0, dtype=np.int64))
    chain_id = np.repeat(np.arange(n_v, dtype=np.int64), v_counts)

    v_persist = np.asarray([len(c["mod"]) for c in chains], dtype=np.int64)
    ls = _vcat("log2_scales", np.float64)
    lm = _vcat("log2_mod", np.float64)
    v_mod_finest, v_mod_sup, v_holder_ols, v_holder_max, v_max_log2_mod = \
        _derive_v_metrics(v_mod, v_off, chain_id, n_v, ls, lm)

    v_arg = np.full(v_x.size, np.nan)
    pos = v_y * nx + v_x
    for si in np.unique(v_scale) if v_x.size else ():
        if si >= len(extrema):
            continue
        layer = extrema[int(si)]
        larg = layer.get("arg")
        if larg is None:
            continue
        lpos = np.asarray(layer["y"], np.int64) * nx + np.asarray(layer["x"], np.int64)
        if lpos.size == 0:
            continue
        order = np.argsort(lpos, kind="stable")
        lpos_sorted = lpos[order]
        larg_sorted = np.asarray(larg, dtype=np.float64)[order]
        sel = np.flatnonzero(v_scale == si)
        idx = np.searchsorted(lpos_sorted, pos[sel])
        ok = (idx < lpos_sorted.size)
        ok[ok] &= lpos_sorted[idx[ok]] == pos[sel][ok]
        v_arg[sel[ok]] = larg_sorted[idx[ok]]
    if v_arg.size and n_v:
        v_arg_finest = np.where(v_counts > 0,
                                v_arg[np.minimum(v_off[:-1], v_arg.size - 1)], np.nan)
    else:
        v_arg_finest = np.full(n_v, np.nan)

    out_sub = {}
    if has_sub:
        out_sub = {
            "h_xf": np.concatenate(h_xfs) if h_xfs else np.zeros(0),
            "h_yf": np.concatenate(h_yfs) if h_yfs else np.zeros(0),
            "iso_xf": np.concatenate(iso_xfs) if iso_xfs else np.zeros(0),
            "iso_yf": np.concatenate(iso_yfs) if iso_yfs else np.zeros(0),
        }
    return {
        **out_sub,
        "h_x": h_x, "h_y": h_y, "h_off": h_off, "h_mod": h_mod, "h_arg": h_arg,
        "h_src": h_src,
        "h_scale": np.asarray(h_scales, dtype=np.int64), "h_len": h_len,
        "h_mod_sup": h_mod_sup, "h_mod_mean": h_mod_mean,
        "iso_x": iso_x, "iso_y": iso_y, "iso_mod": iso_mod, "iso_arg": iso_arg,
        "iso_scale": iso_scale, "iso_src": iso_src, "scale_peak": scale_peak,
        "v_x": v_x, "v_y": v_y, "v_off": v_off, "v_mod": v_mod, "v_scale": v_scale,
        "v_arg": v_arg, "v_persist": v_persist, "v_mod_finest": v_mod_finest,
        "v_mod_sup": v_mod_sup, "v_holder_ols": v_holder_ols, "v_holder_max": v_holder_max,
        "v_max_log2_mod": v_max_log2_mod, "v_arg_finest": v_arg_finest,
        "scales": np.asarray(scales, dtype=np.float64).copy(),
        "n_scales": len(np.asarray(scales).reshape(-1)),
        "shape": (ny, nx),
    }


def _same(extrema, chains, scales, shape, runs=None):
    got = build_chain_product(extrema, chains, scales, shape, runs=runs)
    ref = _reference_build_chain_product(extrema, chains, scales, shape, runs=runs)
    assert list(got) == list(ref)
    for key, want in ref.items():
        if isinstance(want, np.ndarray):
            assert got[key].dtype == want.dtype and got[key].shape == want.shape, key
            assert np.array_equal(got[key], want, equal_nan=True), key
        else:
            assert type(got[key]) is type(want) and got[key] == want, key
    return got


@pytest.fixture(scope="module")
def wtmm():
    n = 256
    field = RasterField(name="fbm", values=fbm2d(n, 0.4, seed=3), frame=LocalFrame(units="px"),
                        x_axis=np.arange(float(n)), y_axis=np.arange(float(n)))
    res = run_wtmm2d(field, {"n_oct": 4, "n_voice": 4})
    res["_hline_runs"] = [hline_runs(layer, (n, n)) for layer in res["extrema"]]
    return res, (n, n)


def test_a_wtmm_result_builds_the_reference_product(wtmm):
    res, shape = wtmm
    p = _same(res["extrema"], res["chains"], res["scales"], shape, runs=res["_hline_runs"])
    assert p["h_len"].size > 1000 and p["iso_x"].size > 100
    _same(res["extrema"], res["chains"], res["scales"], shape)


def test_subpixel_columns_build_the_reference_product(wtmm):
    res, shape = wtmm
    stamped = [dict(l, x_sub=np.asarray(l["x"], float) + 0.4, y_sub=np.asarray(l["y"], float) - 0.3)
               for l in res["extrema"]]
    _same(stamped, res["chains"], res["scales"], shape, runs=res["_hline_runs"])


def test_a_shown_level_builds_the_reference_product(wtmm):
    """With a level shown a reader may hold that level alone as ``extrema``."""
    res, shape = wtmm
    for level in (0, len(res["extrema"]) // 2):
        _same([res["extrema"][level]], res["chains"], res["scales"][level:level + 1], shape,
              runs=[res["_hline_runs"][level]])
        _same([res["extrema"][level]], res["chains"], res["scales"][level:level + 1], shape)


def test_fewer_runs_than_scales_build_the_reference_product(wtmm):
    res, shape = wtmm
    _same(res["extrema"], res["chains"], res["scales"], shape, runs=res["_hline_runs"][:3])


def _layer(xs, ys, line_ids, mods=None, args=True):
    n = len(xs)
    out = {"x": np.asarray(xs, dtype=np.int64), "y": np.asarray(ys, dtype=np.int64),
           "mod": np.asarray(mods if mods is not None else np.linspace(1.0, 0.5, n), dtype=np.float64),
           "line_id": np.asarray(line_ids, dtype=np.int64)}
    if args:
        out["arg"] = np.linspace(-1.0, 1.0, n)
    return out


def _chain(xs, ys, mods):
    mod = np.asarray(mods, dtype=np.float64)
    return {"x": np.asarray(xs, dtype=np.int64), "y": np.asarray(ys, dtype=np.int64), "mod": mod,
            "log2_mod": np.log2(mod), "log2_scales": np.arange(mod.size, dtype=np.float64)}


def test_edge_cases_build_the_reference_product():
    shape = (8, 16)
    l0 = _layer([0, 1, 2, 3, 4, 5, 6], [0] * 7, [0, 0, 0, -1, 1, 1, -1],
                mods=[1.0, np.nan, 0.5, 0.2, 0.2, 0.2, np.nan])
    l1 = _layer([0, 1, 2], [2, 2, 2], [-1, -1, -1])                 # singletons only, no run
    l2 = _layer([], [], [])                                          # an empty level
    l3 = _layer([0, 1], [4, 4], [0, 0], args=False)                  # no argument
    chains = [_chain([0, 0, 0], [0, 2, 4], [1.0, 0.7, 0.4]), _chain([4], [0], [0.2]),
              _chain([9, 9], [7, 7], [0.3, 0.3])]
    _same([], [], np.asarray([]), shape)
    _same([l0], [], np.asarray([1.0]), shape)
    _same([], chains, np.asarray([]), shape)
    _same([l0, l1, l2, l3], chains, np.asarray([1.0, 2.0, 4.0, 8.0]), shape)
    _same([l0, l1, l2, l3], chains[:1], np.asarray([1.0, 2.0, 4.0, 8.0]), shape)
    _same([l0], chains[1:2], np.asarray([1.0]), shape)
    runs = [hline_runs(l, shape) for l in (l0, l1, l2, l3)]
    _same([l0, l1, l2, l3], chains, np.asarray([1.0, 2.0, 4.0, 8.0]), shape, runs=runs)
    # runs handed in by a caller: a repeated point, an empty run between two, int32 indices
    given = [[np.array([0, 1], np.int64), np.array([], np.int64), np.array([1, 2], np.int32)],
             [], [], [np.array([0, 1])]]
    _same([l0, l1, l2, l3], chains, np.asarray([1.0, 2.0, 4.0, 8.0]), shape, runs=given)
    _same([dict(l, x_sub=l["x"] + 0.25, y_sub=l["y"] - 0.25) for l in (l0, l1, l2, l3)], chains,
          np.asarray([1.0, 2.0, 4.0, 8.0]), shape, runs=given)
