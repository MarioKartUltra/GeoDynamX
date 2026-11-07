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
    if ext is not None and "line_id" in ext and "x" in ext and "y" in ext:
        # the colour of every chain a tagged line touches, by the chain's id at this scale
        ex, ey = np.asarray(ext["x"]).astype(int), np.asarray(ext["y"]).astype(int)
        lid = np.asarray(ext["line_id"]).astype(int)
        colour_of_line = {}
        for (c, r), colour in where.items():
            hit = np.flatnonzero((ex == c) & (ey == r))
            for h in hit:
                if lid[h] >= 0:
                    colour_of_line[int(lid[h])] = colour
        if colour_of_line:
            # the points asked for, matched to the extrema by position, then by their chain's id
            key = {(int(c), int(r)): int(l) for c, r, l in zip(ex, ey, lid)}
            for i, (c, r) in enumerate(zip(ci, ri)):
                line = key.get((int(c), int(r)))
                if line is not None and line in colour_of_line:
                    out[i] = colour_of_line[line]
    for i, (c, r) in enumerate(zip(ci, ri)):
        if (int(c), int(r)) in where:
            out[i] = where[(int(c), int(r))]
    return out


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


def to_axes(cols, rows, x_axis, y_axis):
    from dynamix.geo.mapping import axis_at

    return axis_at(x_axis, cols), axis_at(y_axis, rows)
