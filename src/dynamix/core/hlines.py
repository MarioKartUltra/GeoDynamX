# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Ordered point runs of each horizontal maxima line (chain) at one scale.

One ordering for every surface that draws chains as lines rather than dots: the 2-D canvas
(``shell/canvas.py::hline_polylines``, which predates this module and keeps its own NaN-separated
form) and the 3-D scene (``shell/arrangement/scene.py``). Both follow the topology's own walk,
:func:`dynamix.core.wtmm_backend._order_lines` -- a PRIVATE name in a verbatim EQSelect copy, so
this is the third call site carrying that coupling. :func:`kernels` holds the walk over a run's
points that hands each span to the maxima line owning it (``topology.wtmm.owned_spans``).
"""
from __future__ import annotations

import numpy as np

from dynamix.core.wtmm_backend import _order_lines


def hline_runs(ext: dict, shape) -> list[np.ndarray]:
    """Index arrays into ``ext["x"]``/``ext["y"]``, one per contiguous run, each ordered along
    its chain. Singletons (``line_id == -1``) are not lines and never appear; a branching line
    yields one run per walk restart (``seg`` changes), exactly as the canvas splits them."""
    x = np.asarray(ext.get("x", ()), dtype=np.int64)
    y = np.asarray(ext.get("y", ()), dtype=np.int64)
    line_id = np.asarray(ext.get("line_id", ()), dtype=np.int64)
    if x.size == 0 or not np.any(line_id >= 0):
        return []
    ny, nx = int(shape[0]), int(shape[1])
    grid = np.full(ny * nx, -1, dtype=np.int64)
    grid[y * nx + x] = np.arange(x.size, dtype=np.int64)
    order, seg, starts = _order_lines(x, y, line_id, grid, nx, ny)
    order = np.asarray(order, dtype=np.int64)
    seg = np.asarray(seg)
    starts = np.asarray(starts, dtype=np.int64)
    if order.size == 0:
        return []
    # One pass over the whole ordering: a run breaks where the walk restarts (``seg`` changes)
    # and at every line's start; ``np.split`` once on the sorted union, then keep the walks
    # with an edge. Per line this was three numpy calls times tens of thousands of lines.
    breaks = np.nonzero(seg[1:] != seg[:-1])[0] + 1
    cuts = np.unique(np.concatenate([breaks, starts[(starts > 0) & (starts < order.size)]]))
    bounds = np.concatenate([[0], cuts, [order.size]])
    return [order[i:j] for i, j in zip(bounds[:-1], bounds[1:]) if j - i >= 2]      # a line needs an edge


_KERNELS = None


def kernels() -> dict:
    """The compiled kernels, built once per process."""
    global _KERNELS
    if _KERNELS is None:
        import numba

        _KERNELS = _build(numba)
    return _KERNELS


def _build(numba) -> dict:
    njit = numba.njit

    @njit(cache=True)
    def leftmost_min(mod, order, base, start, count, m):
        """The offset in ``0..count`` of the smallest finite ``mod`` along the walk from walk
        position ``start`` (cyclic over ``m``), the first on ties; 0 when none is finite."""
        best, low = 0, np.inf
        for t in range(count):
            v = mod[order[base + (start + t) % m]]
            if v == v and v < low:
                best, low = t, v
        return best

    @njit(cache=True)
    def owners(order, starts, closed, own, mod, out):
        """Each run's points given to the line owning the span they lie in: between adjacent
        owners the walk is cut at the smallest modulus strictly between them (the point there
        goes to the later owner), the ends of an open run go to its end owners, and a closed
        run with two or more owners is cut across the closure as well."""
        for r in range(starts.size - 1):
            a, m = starts[r], starts[r + 1] - starts[r]
            n_own = 0
            for k in range(m):
                if own[order[a + k]] >= 0:
                    n_own += 1
            if n_own == 0:
                continue
            pos = np.empty(n_own, dtype=np.int64)
            i = 0
            for k in range(m):
                if own[order[a + k]] >= 0:
                    pos[i] = k
                    i += 1
            for i in range(n_own - 1):
                lo, hi = pos[i], pos[i + 1]
                cut = hi
                if hi - lo > 1:
                    cut = lo + 1 + leftmost_min(mod, order, a, lo + 1, hi - lo - 1, m)
                for k in range(lo + 1, cut):
                    out[order[a + k]] = own[order[a + lo]]
                for k in range(cut, hi):
                    out[order[a + k]] = own[order[a + hi]]
            first, last = pos[0], pos[n_own - 1]
            gap = m - 1 - last + first
            if closed[r] and n_own > 1:
                if gap > 0:
                    cut = leftmost_min(mod, order, a, last + 1, gap, m)
                    for t in range(cut):
                        out[order[a + (last + 1 + t) % m]] = own[order[a + last]]
                    for t in range(cut, gap):
                        out[order[a + (last + 1 + t) % m]] = own[order[a + first]]
            else:
                for k in range(first):
                    out[order[a + k]] = own[order[a + first]]
                for k in range(last + 1, m):
                    out[order[a + k]] = own[order[a + last]]

    return {"owners": owners}
