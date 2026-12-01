# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The (θ, ω)-leaders' window held to its plain twin, which rolls the whole fine level once per
offset and samples the coarse cells at the end: the same sup at every coarse cell, bit for bit."""
from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import fbm2d
from dynamix.core import leaders as L


def _reference_window_max(fine, depth: int, width: float, *, anchor="centre"):
    f = 2 ** int(depth)
    o = (f - 1) / 2.0 if anchor == "centre" else 0.0
    lo, hi = math.ceil(o - width * f - 1e-9), math.floor(o + width * f + 1e-9)
    out = fine
    for ax in range(fine.ndim):
        acc = None
        for t in range(lo, hi + 1):
            r = np.roll(out, -t, axis=ax)
            acc = r if acc is None else np.maximum(acc, r)
        out = acc
    return out[tuple(slice(0, None, f) for _ in range(fine.ndim))]


def _reference_wse(coef: dict, schedule: list, *, anchor="centre") -> list:
    mods, out = coef["mods"], []
    for j in range(1, coef["levels"] + 1):
        acc = None
        for D, w in schedule[j - 1]:
            if j - int(D) < 1:
                continue
            win = _reference_window_max(mods[j - int(D) - 1].max(axis=0), int(D), float(w), anchor=anchor)
            acc = win if acc is None else np.maximum(acc, win)
        out.append(acc)
    return out


def _same_window(fine, depth, width, anchor="centre"):
    got = L._window_max(fine, depth, width, anchor=anchor)
    ref = _reference_window_max(fine, depth, width, anchor=anchor)
    assert got.dtype == ref.dtype and got.shape == ref.shape
    assert np.array_equal(got, ref, equal_nan=True)


@pytest.fixture(scope="module")
def coef():
    return L.coefficients(fbm2d(256, 0.4, seed=3), "sym4", 5)


@pytest.mark.parametrize("anchor", ["centre", "origin"])
def test_the_wse_of_an_fbm_field_is_the_reference(coef, anchor):
    for schedule in (L.wse_schedule(5, rule="dumeur", log2_n=8.0),
                     L.wse_schedule(5, rule="dumeur", log2_n=11.0),
                     L.wse_schedule(5, rule="fixed", depth=2, width=1.5),
                     L.wse_schedule(5, rule="fixed", depth=0, width=0.0)):
        got, ref = L.wse(coef, schedule, anchor=anchor), _reference_wse(coef, schedule, anchor=anchor)
        assert len(got) == len(ref)
        for a, b in zip(got, ref):
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def test_edge_cases_take_the_reference_window():
    rng = np.random.default_rng(9)
    square = rng.random((16, 16))
    for depth, width in ((0, 0.0), (0, 1.0), (1, 0.25), (1, 1.0), (2, 2.5), (3, 9.0), (1, 40.0)):
        for anchor in ("centre", "origin"):
            _same_window(square, depth, width, anchor)                    # (3, 9.0) and (1, 40.0) wrap past the edge
            _same_window(rng.random((12, 20)), depth, width, anchor)      # sides not multiples of 2^depth
            _same_window(rng.random(24), depth, width, anchor)            # one axis
            _same_window(rng.random((1, 1)), depth, width, anchor)
    holes = square.copy()
    holes[3, 5] = np.nan
    holes[10, 0] = np.nan
    for depth, width in ((0, 1.0), (1, 1.0), (2, 0.5)):
        _same_window(holes, depth, width)
    ties = np.zeros((8, 8))
    ties[::3, ::2] = 1.0
    _same_window(ties, 1, 1.0)


def test_an_empty_window_fails_as_the_reference_does():
    """Centred at depth 1 and over, a width below half a fine cell holds no offset."""
    fine = np.ones((8, 8))
    for args in ((fine, 1, 0.0), (fine, 2, 0.1), (fine[0], 1, 0.0)):
        with pytest.raises(TypeError):
            _reference_window_max(*args)
        with pytest.raises(TypeError):
            L._window_max(*args)
