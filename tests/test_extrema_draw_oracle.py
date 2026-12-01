# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The group painter held to its plain twin, which scans the level once per tagged line and looks
every point up in a dictionary: the same colour at every point."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import fbm2d
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.core.wtmm_backend import run_wtmm2d
from dynamix.geo.extrema_draw import group_rgb


def _reference_group_rgb(chains, scale_idx: int, cols, rows, ext=None):
    out = np.full((len(cols), 3), -1, dtype=np.int64)
    where = {}
    for chain in chains or ():
        if not any(str(t).startswith("group:") for t in chain.get("tags") or ()):
            continue
        x, y = np.asarray(chain["x"]), np.asarray(chain["y"])
        if scale_idx < len(x):
            where[(int(x[scale_idx]), int(y[scale_idx]))] = tuple(int(v) for v in (chain.get("group_color") or (128, 128, 128)))
    if not where:
        return out
    ci, ri = np.rint(np.asarray(cols, dtype=np.float64)).astype(int), np.rint(np.asarray(rows, dtype=np.float64)).astype(int)
    if ext is not None and "line_id" in ext and "x" in ext and "y" in ext:
        ex, ey = np.asarray(ext["x"]).astype(int), np.asarray(ext["y"]).astype(int)
        lid = np.asarray(ext["line_id"]).astype(int)
        colour_of_line = {}
        for (c, r), colour in where.items():
            hit = np.flatnonzero((ex == c) & (ey == r))
            for h in hit:
                if lid[h] >= 0:
                    colour_of_line[int(lid[h])] = colour
        if colour_of_line:
            key = {(int(c), int(r)): int(l) for c, r, l in zip(ex, ey, lid)}
            for i, (c, r) in enumerate(zip(ci, ri)):
                line = key.get((int(c), int(r)))
                if line is not None and line in colour_of_line:
                    out[i] = colour_of_line[line]
    for i, (c, r) in enumerate(zip(ci, ri)):
        if (int(c), int(r)) in where:
            out[i] = where[(int(c), int(r))]
    return out


def _same(chains, scale_idx, cols, rows, ext=None):
    got = group_rgb(chains, scale_idx, cols, rows, ext=ext)
    ref = _reference_group_rgb(chains, scale_idx, cols, rows, ext=ext)
    assert got.dtype == ref.dtype and got.shape == ref.shape and np.array_equal(got, ref)
    return got


@pytest.fixture(scope="module")
def tagged():
    n = 256
    field = RasterField(name="fbm", values=fbm2d(n, 0.4, seed=3), frame=LocalFrame(units="px"),
                        x_axis=np.arange(float(n)), y_axis=np.arange(float(n)))
    res = run_wtmm2d(field, {"n_oct": 4, "n_voice": 4})
    rng = np.random.default_rng(7)
    chains = [dict(c) for c in res["chains"]]
    palette = [(220, 60, 60), (60, 110, 230), (30, 200, 90)]
    for i in rng.choice(len(chains), size=len(chains) // 4, replace=False):
        chains[i]["tags"] = [f"group:g{i % 3}"]
        chains[i]["group_color"] = palette[i % 3]
    return res["extrema"], chains


def test_a_tagged_wtmm_result_paints_the_reference_colours(tagged):
    extrema, chains = tagged
    for level in (0, 1, len(extrema) // 2, len(extrema) - 1):
        ext = extrema[level]
        whole = _same(chains, level, ext["x"], ext["y"], ext=ext)
        _same(chains, level, ext["x"], ext["y"])
        # subpixel positions round to their pixel, halves to even
        jitter = np.random.default_rng(level).uniform(-0.5, 0.5, (2, len(ext["x"])))
        _same(chains, level, ext["x"] + jitter[0], ext["y"] + jitter[1], ext=ext)
        if level == 0:
            assert 0 < (whole[:, 0] >= 0).sum() < len(ext["x"])


def test_edge_cases_paint_the_reference_colours():
    ext = {"x": np.array([2, 3, 4, 5, 2, 3, 4, 5, 9, 9, 7]), "y": np.array([3, 3, 3, 3, 5, 5, 5, 5, 9, 9, 1]),
           "line_id": np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, -1, -1])}       # (9, 9) twice: the last is a singleton
    chains = [
        {"x": np.array([3, 3]), "y": np.array([3, 3]), "tags": ["group:a"], "group_color": (220, 60, 60)},
        {"x": np.array([4]), "y": np.array([5]), "tags": ["group:b", "seam_step"]},       # no colour: grey
        {"x": np.array([5]), "y": np.array([5]), "tags": ["group:c"], "group_color": (1.7, 2.2, 3.9)},
        {"x": np.array([3]), "y": np.array([3]), "tags": ["group:d"], "group_color": (9, 9, 9)},  # same point again
        {"x": np.array([9]), "y": np.array([9]), "tags": ["group:e"], "group_color": (5, 6, 7)},
        {"x": np.array([7]), "y": np.array([1]), "tags": ["group:f"], "group_color": (1, 2, 3)},  # a singleton
        {"x": np.array([40]), "y": np.array([40]), "tags": ["group:g"], "group_color": (4, 4, 4)},  # off the level
        {"x": np.array([2]), "y": np.array([3]), "tags": ["seam_step"]},                  # not a group
        {"x": np.array([2]), "y": np.array([5])},                                         # untagged
    ]
    cols = np.array([2, 3, 4, 5, 2, 3, 4, 5, 9, 7, 8, 40, 2.5, 3.5, -0.4])
    rows = np.array([3, 3, 3, 3, 5, 5, 5, 5, 9, 1, 8, 40, 3.0, 5.0, 3.0])
    for scale_idx in (0, 1, 5):
        _same(chains, scale_idx, cols, rows, ext=ext)
        _same(chains, scale_idx, cols, rows)
        _same(chains[:1], scale_idx, cols, rows, ext=ext)
        _same(chains[::-1], scale_idx, cols, rows, ext=ext)
    _same(chains, 0, cols, rows, ext={"x": ext["x"], "y": ext["y"]})               # no line ids
    _same(chains, 0, cols, rows, ext={"x": np.array([], int), "y": np.array([], int),
                                      "line_id": np.array([], int)})
    _same(chains, 0, np.array([]), np.array([]), ext=ext)
    _same([], 0, cols, rows, ext=ext)
    _same(None, 0, cols, rows, ext=ext)
    _same(chains[7:], 0, cols, rows, ext=ext)
