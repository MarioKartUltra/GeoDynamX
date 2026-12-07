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


def to_axes(cols, rows, x_axis, y_axis):
    from dynamix.geo.mapping import axis_at

    return axis_at(x_axis, cols), axis_at(y_axis, rows)
