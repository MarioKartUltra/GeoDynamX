# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Extrema drawn as xsmurf's ``econvert`` draws them: one block per maximum, never joined, an
argument tick from each block's centre of length ``3 + 30 * M / M_max`` pixels
(``widgets/ConvExt.c`` ``_line2_``). Pure geometry in the pixel frame; ``to_axes`` carries it
onto a grid's own axes, so a pixel-frame angle never reaches a map as a map angle."""
from __future__ import annotations

import numpy as np


def block_positions(ext: dict, *, subpixel: bool):
    use_sub = subpixel and "x_sub" in ext and "y_sub" in ext
    cols = np.asarray(ext["x_sub"] if use_sub else ext["x"], dtype=np.float64)
    rows = np.asarray(ext["y_sub"] if use_sub else ext["y"], dtype=np.float64)
    return cols, rows


def tick_ends(cols, rows, arg, mod, m_max: float):
    mod = np.abs(np.asarray(mod, dtype=np.float64))
    length = 3.0 + (30.0 * mod / m_max if m_max > 0 else 0.0 * mod)
    a = np.asarray(arg, dtype=np.float64)
    return cols + length * np.cos(a), rows + length * np.sin(a)


def modulus_scalars(mod, mode: str = "linear", q: float = 1.0):
    m = np.abs(np.asarray(mod, dtype=np.float64))
    if m.size == 0 or not np.any(m > 0):
        return np.zeros(m.shape)
    if mode == "log":
        lm = np.log(np.where(m > 0, m, np.nan))
        lo, hi = np.nanmin(lm), np.nanmax(lm)
        return np.nan_to_num((lm - lo) / (hi - lo) if hi > lo else lm * 0.0)
    p = q if mode == "q" else 1.0
    return m ** p / np.max(m) ** p


def group_rgb(chains, scale_idx: int, cols, rows, ext=None):
    """Per point of ``(cols, rows)`` the RGB of the group a tagged maxima line gives it at
    ``scale_idx``, −1 where none. A tagged line passes through one maximum per scale; with
    ``ext`` (that scale's extrema, with ``line_id``) every point of the chain that maximum lies
    on takes the colour, as the segmentation paper paints its chains; without ``ext`` only the
    point itself does. The same rule for the Raster tab, the Map and the Vector view."""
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
    wx, wy = np.array(list(where), dtype=np.int64).T
    colour = np.array(list(where.values()), dtype=np.int64)
    if ext is not None and "line_id" in ext and "x" in ext and "y" in ext:
        # the colour of every chain a tagged line touches, by the chain's id at this scale; of two
        # tagged lines on one chain, the one later in ``where`` gives it
        ex, ey = np.asarray(ext["x"]).astype(int), np.asarray(ext["y"]).astype(int)
        lid = np.asarray(ext["line_id"]).astype(int)
        tag = _last_at(wx, wy, ex, ey)
        touched = (tag >= 0) & (lid >= 0)
        if touched.any():
            line_tag = np.full(int(lid.max()) + 1, -1)
            np.maximum.at(line_tag, lid[touched], tag[touched])
            # the points asked for, matched to the extrema by position (the last maximum at a
            # repeated one), then by their chain's id
            at = _last_at(ex, ey, ci, ri)
            line = np.where(at >= 0, lid[at], -1)
            on = line >= 0
            on[on] = line_tag[line[on]] >= 0
            out[on] = colour[line_tag[line[on]]]
    own = _last_at(wx, wy, ci, ri)
    out[own >= 0] = colour[own[own >= 0]]
    return out


def _last_at(tx, ty, qx, qy) -> np.ndarray:
    """Per query position ``(qx, qy)``, the index of the last table position ``(tx, ty)`` equal
    to it, −1 where none. ``y + i·x`` sorts the positions row by row (complex numbers order by
    real, then imaginary part), and the stable sort keeps a repeated position's entries in
    index order, so the right-hand search lands on the last of them."""
    if tx.size == 0:
        return np.full(qx.size, -1)
    key = ty + 1j * tx
    order = np.argsort(key, kind="stable")
    at = order[np.maximum(np.searchsorted(key[order], qy + 1j * qx, side="right") - 1, 0)]
    return np.where((tx[at] == qx) & (ty[at] == qy), at, -1)


def colour_index(scalars) -> np.ndarray:
    """[0, 1] modulus scalars as indices into a 256-entry table; a non-finite scalar (a zero
    modulus under a negative power) lands on an end of the table instead of outside it."""
    k = np.nan_to_num(np.asarray(scalars, dtype=np.float64) * 255, nan=0.0, posinf=255.0,
                      neginf=0.0)
    return np.clip(k.astype(int), 0, 255)


def paint_rgb(base_rgb, chains, scale_idx: int, cols, rows, ext=None) -> np.ndarray:
    """The one painter of the maxima, for the Raster tab, the Map and the Vector view alike:
    ``base_rgb`` ``(n, 3)`` is each maximum's own colour (its modulus through a table, or a flat
    colour); a group a Skeleton line or a group painter gave a maxima line colours its whole
    chain over that, whatever the base (:func:`group_rgb`). Returns ``(n, 3)`` uint8."""
    rgb = np.asarray(base_rgb, dtype=np.uint8)
    own = group_rgb(chains, scale_idx, cols, rows, ext=ext)
    grouped = own[:, 0] >= 0
    if grouped.any():
        rgb = rgb.copy()
        rgb[grouped] = own[grouped].astype(np.uint8)
    return rgb


def line_scale(result: dict, scale_idx: int) -> int:
    """The index along the maxima lines of the extrema layer ``scale_idx`` of ``result``. A
    result reduced to the level on show holds that level's extrema alone, names the level in
    ``_scale_idx`` and keeps its lines whole, so a line is read at that level."""
    if len(result.get("extrema") or ()) == 1:
        return int(result.get("_scale_idx", scale_idx))
    return int(scale_idx)


_LINE_TABLES: "dict[int, tuple]" = {}
_LINE_TABLES_MAX = 4


def _line_table(lines):
    """``(x, y, mod)`` per (maxima line, scale), -1 and NaN past a line's end, packed once per
    list of lines (results are immutable, so the list's identity names its content)."""
    hit = _LINE_TABLES.get(id(lines))
    if hit is not None and hit[0] is lines:
        return hit[1]
    depth = max((len(c["x"]) for c in lines), default=0)
    x = np.full((len(lines), depth), -1, dtype=np.int64)
    y = np.full((len(lines), depth), -1, dtype=np.int64)
    mod = np.full((len(lines), depth), np.nan)
    for i, c in enumerate(lines):
        k = len(c["x"])
        x[i, :k], y[i, :k], mod[i, :k] = np.asarray(c["x"]), np.asarray(c["y"]), np.asarray(c["mod"])
    _LINE_TABLES[id(lines)] = (lines, (x, y, mod))
    while len(_LINE_TABLES) > _LINE_TABLES_MAX:
        del _LINE_TABLES[next(iter(_LINE_TABLES))]
    return x, y, mod


def line_values_on_maxima(lines, values, scale_idx: int, ext: dict) -> np.ndarray:
    """Per maximum of ``ext`` the number its chain's maxima line carries (``values``, one per
    line: an exponent, a weight, a score), NaN where it has none. A line passes through one
    maximum per scale and every maximum of the chain that one lies on takes the line's number,
    as a group's colour spreads (:func:`group_rgb`); of several lines on one chain the one with
    the largest modulus at this scale gives it, with no second choice when that line has none."""
    out = np.full(len(ext["x"]), np.nan)
    if not len(lines) or "line_id" not in ext or not out.size:
        return out
    x, y, mod = _line_table(lines)
    if scale_idx >= x.shape[1]:
        return out
    alive = x[:, scale_idx] >= 0
    ex, ey = np.asarray(ext["x"]).astype(np.int64), np.asarray(ext["y"]).astype(np.int64)
    lid = np.asarray(ext["line_id"]).astype(np.int64)
    at = _last_at(ex, ey, x[alive, scale_idx], y[alive, scale_idx])
    chain = np.where(at >= 0, lid[np.maximum(at, 0)], -1)
    on = chain >= 0
    if not on.any():
        return out
    order = np.lexsort((mod[alive, scale_idx][on], chain[on]))       # by chain, the strongest last
    ordered = chain[on][order]
    strongest = np.r_[ordered[1:] != ordered[:-1], True]
    per_chain = np.full(int(lid.max()) + 1, np.nan)
    per_chain[ordered[strongest]] = np.asarray(values, dtype=np.float64)[alive][on][order][strongest]
    out[lid >= 0] = per_chain[lid[lid >= 0]]
    return out


#: What a ramp over the maxima can run over (:func:`maxima_scalars`).
EXTREMA_BY = ("modulus", "h", "sign", "weight", "score")


def maxima_scalars(result: dict, ext: dict, scale_idx: int, by: str, line_values=None) -> np.ndarray:
    """One number per maximum of ``ext``, the extrema layer ``scale_idx`` of ``result``, for a
    ramp to run over, NaN where the maximum has none: ``modulus`` the log2 of its modulus;
    ``sign`` the sign the WTMM's Sign knob gave it; ``h`` the exponent of its chain's maxima line
    (the least-squares slope of log2 M on log2 a along the line); ``weight`` and ``score`` the
    number ``line_values`` holds for that line, one per maxima line of the result."""
    if by not in EXTREMA_BY:
        raise ValueError(f"by must be one of {EXTREMA_BY}; got {by!r}")
    n = len(ext["x"])
    if by == "modulus":
        mod = np.abs(np.asarray(ext.get("mod", np.full(n, np.nan)), dtype=np.float64))
        return np.log2(np.where(mod > 0, mod, np.nan))
    if by == "sign":
        return np.asarray(ext["sign"], dtype=np.float64) if "sign" in ext else np.full(n, np.nan)
    lines = result.get("chains") or []
    if by == "h":
        from dynamix.core.chain_stats import stats_for

        line_values = stats_for(lines, "ols") if len(lines) else None
    if line_values is None or len(line_values) != len(lines):
        return np.full(n, np.nan)
    return line_values_on_maxima(lines, line_values, line_scale(result, scale_idx), ext)


def ramp_rgb(scalars, lut, limits=None) -> tuple:
    """``(rgb, finite)``: the finite ``scalars`` through the colour table ``lut`` between
    ``limits`` (their 2nd and 98th percentile when None), clipped at both ends."""
    s = np.asarray(scalars, dtype=np.float64)
    finite = np.isfinite(s)
    rgb = np.zeros((s.size, 3), dtype=np.uint8)
    if not finite.any():
        return rgb, finite
    table = np.asarray(lut, dtype=np.uint8)[:, :3]
    lo, hi = limits if limits is not None else np.percentile(s[finite], [2.0, 98.0])
    t = np.clip((s[finite] - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros(int(finite.sum()))
    rgb[finite] = table[np.rint(t * (len(table) - 1)).astype(np.intp)]
    return rgb, finite


def maxima_rgb(ext: dict, lines, scale_idx: int, *, colour, negative=None, lut=None, scalars=None,
               limits=None, shown=None) -> np.ndarray:
    """Every view's colour of each maximum of ``ext`` (of the ``shown`` ones under a mask),
    ``(n, 3)`` uint8: the single ``colour``, with ``negative`` where the maximum's sign is
    negative; given a table ``lut`` and one number per maximum ``scalars``, the ramp over them
    where a maximum has a number, its limits those of every maximum of the scale whatever is
    shown; then a group's colour over its chain (:func:`paint_rgb`)."""
    keep = np.ones(len(ext["x"]), dtype=bool) if shown is None else np.asarray(shown, dtype=bool)
    rgb = np.empty((int(keep.sum()), 3), dtype=np.uint8)
    rgb[:] = colour
    if negative is not None and "sign" in ext:
        rgb[np.asarray(ext["sign"])[keep] < 0] = negative
    if lut is not None and scalars is not None:
        ramp, finite = ramp_rgb(scalars, lut, limits)
        rgb[finite[keep]] = ramp[keep & finite]
    return paint_rgb(rgb, lines, scale_idx, np.asarray(ext["x"])[keep], np.asarray(ext["y"])[keep], ext=ext)


def to_axes(cols, rows, x_axis, y_axis):
    from dynamix.geo.mapping import axis_at

    return axis_at(x_axis, cols), axis_at(y_axis, rows)
