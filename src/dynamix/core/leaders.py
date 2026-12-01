# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Wavelet leaders, p-leaders and (θ, ω)-leaders on the critically sampled dyadic pyramid of
:mod:`dynamix.core.dwt`, with what the regularity tool publishes: the quantities as per-level
sample sets, admissibility and a local exponent per cell. The structure functions
(:func:`tables`, :func:`structure_fit`) and the log-cumulants (:func:`cumulants`;
:func:`dynamix.core.spectra.cumulant_regression` per order) are read from the sample sets by the
fitting tools, with their own moment orders and scale ranges.

Level j = 1 is the finest; a level-j cell λ has side 2^j px and, once every band is rolled onto
the field's dyadic grid by :func:`dwt.registration`, owns the 2^d cells of level j − 1 under it.
Coefficients are L¹ (2^{−dj/2} times PyWavelets' orthonormal ones), so a quantity built from
them scales like 2^{jh} at a singularity of exponent h. Over the three bands of the 2-D pyramid
(the one band in 1-D), with 3λ the 3^d block of cells around λ:

- the leader ℓ(λ) = sup |d| over the cells of 3λ and all their descendants (Jaffard; Dumeur,
  Saës, Abry, Ciuciu, Wendt and Jaffard 2025, Definition 1.2);
- the p-leader ℓ^{(p)}(λ) = (Σ over the same set of |d|^p 2^{−d (j − j')})^{1/p} (Jaffard, Melot,
  Leonarduzzi, Wendt, Abry, Roux and Torres 2016), times the finite-resolution factor
  ((1 − 2^{−jη}) / (1 − 2^{−η}))^{−1/p} when the coefficients' η(p) is positive (Leonarduzzi,
  Wendt, Abry, Jaffard, Roux and Torres 2017);
- the (θ, ω)-leader ℓ^w(λ) = sup |d| over the levels j, j − 1, …, j − D and, at each, the cells
  whose centre lies within ω coarse cells (sup norm) of λ's centre (Dumeur et al. 2025,
  Definition 2.2), the window of Meyer's weak scaling exponent; its schedule (D and ω per level)
  is fixed, or the paper's θ(j) = j + j^β, ω(j) = j in the resolution index.

The oscillation ratio o = log2(ℓ / ℓ^w) is 0 at a cusp and large at a chirp when the window
lies inside 3λ. η is the coefficient lift, the pseudo-fractional integration of the coefficients (× 2^{ηj}); every
readout carries the integrated frame as computed and the original one shifted back.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from dynamix.core import dwt

__all__ = ["BANDS", "EDGE_MODES", "METHODS", "admissibility", "coefficients", "cumulants", "grid_layout", "leaders",
           "local_exponent", "oscillation", "paint", "partition_table", "pleaders", "run_leaders",
           "sample_sets", "sobolev_condition", "structure_fit", "tables", "valid_cells", "wse", "wse_schedule"]

BANDS = ("horizontal", "vertical", "diagonal")
METHODS = ("leaders", "p-leaders", "wse")
#: How the field is continued to the working image the periodized transform sees, by numpy's
#: pad mode: ``mirror`` repeats the edge sample and folds (one period of an even image,
#: continuous at every edge, the WTMM's ``reflect`` by another name), ``reflect`` folds without
#: repeating it, ``edge_pad`` and ``zero_pad`` hold a constant, ``periodic`` wraps the field
#: itself — for a field that is periodic already (a Periodic extension's output), where no edge
#: exists and no border is lost.
EDGE_MODES = {"mirror": "symmetric", "reflect": "reflect", "edge_pad": "edge", "zero_pad": "constant",
              "periodic": "wrap"}


# ----------------------------------------------------------------------------------- coefficients

def _extend(x, W, edge: str, pad=None):
    """``x`` continued to the working shape ``W`` by ``edge`` (:data:`EDGE_MODES`): the mirror
    through :func:`dwt.mirror` (the DWT tools' own construction), the others by numpy's pad
    after the data. ``pad`` puts that many pixels of the same continuation before the data per
    axis, which is where the dyadic grid's offset lives: the data then starts at ``pad`` in the
    working image."""
    if edge not in EDGE_MODES and edge != "mirror":
        raise ValueError(f"leaders: edge {edge!r}, expected one of {tuple(EDGE_MODES)}")
    if pad is not None and any(int(p) for p in pad):
        x = np.pad(x, tuple((int(p), 0) for p in pad),
                   mode="symmetric" if edge == "mirror" else EDGE_MODES[edge])
    if edge == "mirror":
        return dwt.mirror(x, W)
    after = tuple((0, int(w) - int(n)) for w, n in zip(W, x.shape))
    return np.pad(x, after, mode=EDGE_MODES[edge])


def grid_layout(shape, level, *, edge="mirror", anchor=None):
    """The phase, leading pad and working shape used by the dyadic transform."""
    cell = 2 ** int(level)
    phase = (tuple((int(n) % cell) // 2 for n in shape) if anchor is None
             else tuple(int(a) % cell for a in anchor))
    pad = tuple((cell - p) % cell for p in phase)
    padded = tuple(int(n) + p for n, p in zip(shape, pad))
    work = (tuple(int(math.ceil(int(n) / cell)) * cell for n in padded) if edge == "periodic"
            else dwt.working_shape(padded, level))
    return phase, pad, work


def coefficients(values, name: str, level: int, *, gamma: float = 0.0, edge: str = "mirror",
                 origin=(0, 0), block=None, anchor=None) -> dict:
    """The detail moduli of the field continued by ``edge`` to the working image, L¹, registered
    and lifted by 2^{ηj}: ``mods[j-1]`` is the stack ``(n_bands, *cells)`` of |d| at level
    j = 1..``level``; ``bad[j-1]`` marks the cells holding a non-finite pixel (filled with the
    finite mean for the transform); ``block[j-1]`` is the cell range per axis, ``(lo, hi)``, that
    lies inside the data — the whole field, or the real block of a Periodic extension's output
    starting at ``origin`` with ``block`` pixels per axis. Under ``periodic`` the working image is
    the field wrapped to the next multiple of 2^J per axis, not doubled: a periodic field has no
    edge to hide.

    The dyadic grid's place on the data: ``anchor`` names, per axis, the data pixel on which a
    coarsest-cell boundary falls (modulo 2^J); without it the remainder of the extent over 2^J is
    split between the two edges, so the partial cells, and the border the bank costs beyond them,
    are the same width on every side. A region of a larger field passes the field's own phase
    shifted by the region's origin, and so keeps the field's cells. The data starts at ``pad``
    in the working image."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"leaders: a 1-D signal or a 2-D band, not shape {x.shape}")
    J = int(level)
    phase, pad, W = grid_layout(x.shape, J, edge=edge, anchor=anchor)
    finite = np.isfinite(x)
    filled = np.where(finite, x, float(x[finite].mean()) if finite.any() else 0.0)
    work = _extend(filled, W, edge, pad)
    bad = _extend((~finite).astype(np.float64), W, "zero_pad" if edge in ("zero_pad", "edge_pad") else edge, pad) > 0.5
    size = tuple(int(n) for n in x.shape) if block is None else tuple(int(n) for n in block)
    start = tuple(int(o) + p for o, p in zip(origin, pad))
    reg = dwt.registration(name, J)
    d = x.ndim
    mods = []
    if d == 2:
        pyr = dwt.pyramid(work, name, J)
        for j in range(1, J + 1):
            rolled = [np.roll(b, reg[(j, band)][:2], axis=(0, 1))
                      for b, band in zip(pyr[J + 1 - j], BANDS)]
            mods.append(np.abs(np.stack(rolled)) * 2.0 ** ((gamma - 1.0) * j))
    else:
        pywt = dwt.require_pywt()
        coeffs = pywt.wavedec(work, dwt.wavelet(name), mode="periodization", level=J)
        for j in range(1, J + 1):
            rolled = np.roll(coeffs[J + 1 - j], reg[(j, "detail")][0])
            mods.append(np.abs(rolled)[None] * 2.0 ** ((gamma - 0.5) * j))
    cells = [tuple((int(math.ceil(o / 2 ** j)), int((o + n) // 2 ** j)) for o, n in zip(start, size))
             for j in range(1, J + 1)]
    # Wrapping a field to a working size that is not its own period puts a seam at the working
    # image's wrap: a border there, like any padded edge.
    seam = edge == "periodic" and tuple(W) != tuple(x.shape)
    return {"mods": mods, "bad": [_pool_to(bad, j, np.any) for j in range(1, J + 1)],
            "block": cells, "levels": J, "ndim": d, "shape": tuple(x.shape), "work_shape": tuple(W),
            "data_shape": size, "origin": start, "edge": edge, "seam": seam, "pad": pad,
            "phase": phase, "registration": reg, "gamma": float(gamma), "wavelet": name}


def _pool(a, op):
    """One pooling step: the 2^d children of every cell reduced by ``op`` (max or sum)."""
    shape = []
    for n in a.shape:
        shape += [n // 2, 2]
    return op(a.reshape(shape), axis=tuple(range(1, 2 * a.ndim, 2)))


def _pool_to(a, level: int, op):
    for _ in range(int(level)):
        a = _pool(a, op)
    return a


def _box(a, radius: int, op):
    """The separable box of half-width ``radius`` cells reduced by ``op``, periodic on the
    working grid (the mirror extension makes it one period of an even image)."""
    out = a
    for ax in range(a.ndim):
        acc = out
        for t in range(1, int(radius) + 1):
            acc = op(op(acc, np.roll(out, t, axis=ax)), np.roll(out, -t, axis=ax))
        out = acc
    return out


def _window_max(fine, depth: int, width: float, *, anchor="centre"):
    """The sup over the fine cells (``depth`` levels below) whose centre lies within ``width``
    coarse cells of each coarse cell's centre, on the coarse grid."""
    f = 2 ** int(depth)
    o = (f - 1) / 2.0 if anchor == "centre" else 0.0
    lo, hi = math.ceil(o - width * f - 1e-9), math.floor(o + width * f + 1e-9)
    out = fine
    for ax in range(fine.ndim):
        # The window read at the coarse cells alone (every f-th cell along this axis): on the
        # field repeated once along the axis, offset t is one strided slice.
        n = out.shape[ax]
        twice = np.concatenate((out, out), axis=ax)
        out = functools.reduce(np.maximum, (twice[(slice(None),) * ax + (slice(t % n, t % n + n, f),)]
                                            for t in range(lo, hi + 1)))
    return out


def valid_cells(coef: dict, margin, seam_margin=0) -> list:
    """Per level, the cells that enter maps and statistics: inside the data's block at least
    ``margin`` cells from each of its edges, at least ``seam_margin`` cells from the working
    image's wrap (the seam a wrapped field of another period has there), and no cell with a
    non-finite pixel within ``margin`` cells. Either margin is one number for every level or one
    per level."""
    levels = len(coef["bad"])
    margins = list(margin) if np.ndim(margin) else [margin] * levels
    seams = list(seam_margin) if np.ndim(seam_margin) else [seam_margin] * levels
    out = []
    for bad, block, margin, seam_margin in zip(coef["bad"], coef["block"], margins, seams):
        v = np.zeros(bad.shape, dtype=bool)
        window = [(max(lo + margin, seam_margin), min(hi - margin, n - seam_margin))
                  for (lo, hi), n in zip(block, bad.shape)]
        if all(hi > lo for lo, hi in window):
            v[tuple(slice(lo, hi) for lo, hi in window)] = True
        if bad.any():
            v &= ~_box(bad, margin, np.logical_or) if margin else ~bad
        out.append(v)
    return out


def one_domain(valid: list, region=None) -> list:
    """``valid`` (one mask per level, cells of 2^j px on one working grid) cut to the cells wholly
    inside ``region`` = ``((row0, col0), (h, w))`` in working-grid pixels when given, then to those
    wholly inside the coarsest non-empty level's valid pixels: the statistics sum over one domain
    at every scale (Jaffard, Lashermes and Abry 2006, Def. 14). A border growing as e·2^j would
    sample the centre alone at the coarse scales and bias c₂ on a field that varies across the
    domain; maps keep each level's own mask."""
    def inside(mask, k, bounds):
        f = 2 ** (k + 1)
        box = np.zeros_like(mask)
        box[tuple(slice(-(-lo // f), hi // f) for lo, hi in bounds)] = True
        return mask & box

    out = list(valid)
    if region is not None:
        (r0, c0), (h, w) = region
        out = [inside(v, k, ((r0, r0 + h), (c0, c0 + w))) for k, v in enumerate(out)]
    k = max((k for k, v in enumerate(out) if v.any()), default=None)
    if k is None:
        return out
    f = 2 ** (k + 1)
    bounds = []
    for axis in range(out[k].ndim):
        idx = np.flatnonzero(out[k].any(axis=tuple(a for a in range(out[k].ndim) if a != axis)))
        bounds.append((int(idx[0]) * f, (int(idx[-1]) + 1) * f))
    return [inside(v, j, bounds) for j, v in enumerate(out)]


# ------------------------------------------------------------------------------------ the quantities

def leaders(coef: dict) -> list:
    """ℓ_j per level: the sup over the bands and over the subtree of 3λ."""
    out, S = [], None
    for mods in coef["mods"]:
        top = mods.max(axis=0)
        S = top if S is None else np.maximum(top, _pool(S, np.max))
        out.append(_box(S, 1, np.maximum))
    return out


def pleaders(coef: dict, p: float, *, eta: "float | None" = None) -> list:
    """ℓ^{(p)}_j per level, the finer levels weighted 2^{−d} per level down; the
    finite-resolution factor applied when ``eta`` (the coefficients' η(p)) is positive."""
    d, p = coef["ndim"], float(p)
    out, T = [], None
    for j, mods in enumerate(coef["mods"], start=1):
        top = (mods ** p).sum(axis=0)
        T = top if T is None else top + 2.0 ** (-d) * _pool(T, np.sum)
        lp = _box(T, 1, np.add) ** (1.0 / p)
        if eta is not None and eta > 0:
            lp = lp * ((1.0 - 2.0 ** (-j * eta)) / (1.0 - 2.0 ** (-eta))) ** (-1.0 / p)
        out.append(lp)
    return out


def wse_schedule(levels: int, *, rule: str = "dumeur", depth: int = 1, width: float = 1.0,
                 beta: float = 0.25, log2_n: float = 10.0) -> list:
    """Per level j = 1..``levels``, the ``(depth, half-width)`` pairs of the (θ, ω) window, the
    half-width in coarse cells. ``fixed``: depths 0..``depth`` at ``width``. ``dumeur``: the
    paper's θ(j) = j + j^β and ω(j') = j' in the resolution index j_r = ``log2_n`` − j (the
    field's log2 side less the level), i.e. the depth floor(j_r^β) and the half-width j_r + D at
    depth D (Dumeur et al. 2025, Figures 4 and 5: β = 1/4)."""
    out = []
    for j in range(1, int(levels) + 1):
        if rule == "fixed":
            out.append([(D, float(width)) for D in range(int(depth) + 1)])
        elif rule == "dumeur":
            jr = max(1.0, float(log2_n) - j)
            out.append([(D, jr + D) for D in range(int(math.floor(jr ** beta)) + 1)])
        else:
            raise ValueError(f"wse rule {rule!r}: 'dumeur' or 'fixed'")
    return out


def wse(coef: dict, schedule: list, *, anchor="centre") -> list:
    """ℓ^w_j per level: the sup of |d| over the window ``schedule[j-1]`` lists as (depth,
    half-width) pairs, each depth taken at the level that many steps finer."""
    mods, out = coef["mods"], []
    for j in range(1, coef["levels"] + 1):
        acc = None
        for D, w in schedule[j - 1]:
            if j - int(D) < 1:
                continue
            win = _window_max(mods[j - int(D) - 1].max(axis=0), int(D), float(w), anchor=anchor)
            acc = win if acc is None else np.maximum(acc, win)
        out.append(acc)
    return out


def oscillation(lead: list, weak: list) -> list:
    """o_j = log2(ℓ_j / ℓ^w_j) per level, NaN where either is 0."""
    out = []
    for a, b in zip(lead, weak):
        with np.errstate(divide="ignore", invalid="ignore"):
            o = np.log2(a / b)
        out.append(np.where(np.isfinite(o), o, np.nan))
    return out


# --------------------------------------------------------------------------------------- readouts

def _slope(x, y) -> tuple:
    """OLS slope and R² of ``y`` against ``x`` over the finite pairs; NaN below two points."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    m = np.isfinite(y)
    if m.sum() < 2:
        return float("nan"), float("nan")
    s, b = np.polyfit(x[m], y[m], 1)
    res = y[m] - (s * x[m] + b)
    tot = y[m] - y[m].mean()
    return float(s), float(1.0 - (res @ res) / max(float(tot @ tot), 1e-300))


def admissibility(coef: dict, valid: list, j_min: int, p: float) -> dict:
    """h_min, the slope of log2 max |d| against the level over the fitted levels and the valid
    cells of every band, and η(p), the slope of log2 mean |d|^p; both as computed on the
    lifted coefficients and shifted back to the original frame (h_min − η, η(p) − pη).
    Verdicts: leaders need h_min > 0, p-leaders η(p) > 0, (θ, ω)-leaders nothing; for a method
    that fails, the total lift η in steps of ½ that would clear 0 by ¼ (pymultifracs' rule)."""
    J, gamma, p = coef["levels"], coef["gamma"], float(p)
    js = np.arange(int(j_min), J + 1, dtype=np.float64)
    top, mean = [], []
    for j in range(int(j_min), J + 1):
        m = coef["mods"][j - 1][:, valid[j - 1]]
        top.append(np.log2(m.max()) if m.size and m.max() > 0 else np.nan)
        mean.append(np.log2(np.mean(m ** p)) if m.size and np.mean(m ** p) > 0 else np.nan)
    h_min, _ = _slope(js, top)
    eta, _ = _slope(js, mean)

    def suggest(margin_needed: float, per_gamma: float) -> float:
        if not np.isfinite(margin_needed) or margin_needed <= 0.0:
            return gamma
        return gamma + math.ceil(margin_needed / per_gamma / 0.5) * 0.5

    return {"gamma": gamma, "p": p,
            "h_min": {"integrated": h_min, "original": h_min - gamma},
            "eta": {"integrated": eta, "original": eta - p * gamma},
            "leaders": {"admissible": bool(h_min > 0), "suggested_gamma": suggest(0.25 - h_min, 1.0)},
            "p-leaders": {"admissible": bool(eta > 0), "suggested_gamma": suggest(0.25 - eta, p)},
            "wse": {"admissible": True, "suggested_gamma": gamma}}


def _flatten(per_level: list, valid: list) -> list:
    """Each level's values over its valid cells as one 1-D array (every band of a banded grid)."""
    return [np.asarray(m)[..., v].ravel() if np.ndim(m) > np.ndim(v) else np.asarray(m)[v]
            for m, v in zip(per_level, valid)]


def partition_table(per_level: list, valid: list, q_list, cells, *, scales=None,
                    positive_only: bool = False, pooled: int = 1, independent=None) -> dict:
    """The structure functions of one quantity in the partition schema the fitter reads:
    ``tau_qa`` = log2 of the mean of M^q over the valid cells of each level times the field's
    cell count there (``cells``, Π_i n_i / 2^j per level), so that the count scales exactly as
    2^{−dj} whatever the border takes and τ(q) = ζ(q) − d (the critically sampled cells standing
    where the WTMM's maxima count stands); ``h_qa``, ``D_qa``, their σ's, ``N_a`` (the valid
    cells) and ``lnT_moments``; rows with q ≤ 0 NaN when ``positive_only`` (the bare
    coefficients, whose zeros make negative moments meaningless). ``pooled`` grids of one field
    (cycle spinning, :func:`pool_sample_sets`) share their information: ``N_a`` and the σ's are
    one grid's. ``independent`` (a continuous set's independent discs per scale, its pixels being
    correlated within one) is ``N_a``, the σ's widened by √(samples / independent): Wendt, Abry
    and Jaffard 2007 weight a scale by its independent count."""
    from dynamix.core.microcanonical import partition_tables

    samples = _flatten(per_level, valid)
    # The set's own scales when the contract carries them (a continuous ladder); the dyadic
    # 2^j of the pyramid's levels otherwise.
    scales = (np.asarray(scales, dtype=np.float64) if scales is not None
              else 2.0 ** np.arange(1, len(per_level) + 1))
    table = partition_tables(samples, scales, np.asarray(q_list, dtype=np.float64), d=0.0)
    with np.errstate(divide="ignore"):
        shift = np.array([np.log2(float(n) / max(x.size, 1)) for n, x in zip(cells, samples)])
    table["tau_qa"] += shift[None, :]
    table["D_qa"] -= shift[None, :]
    if pooled > 1:
        table["N_a"] = table["N_a"] / pooled
        for k in ("sigma_tau_qa", "sigma_h_qa", "sigma_D_qa"):
            table[k] = table[k] * math.sqrt(pooled)
    if independent is not None:
        n = np.array([x.size for x in samples], dtype=np.float64)
        free = np.asarray(independent, dtype=np.float64)
        ratio = np.where((free > 0) & (n > free), n / np.maximum(free, 1e-300), 1.0)
        table["N_a"] = table["N_a"] / ratio
        for k in ("sigma_tau_qa", "sigma_h_qa", "sigma_D_qa"):
            table[k] = table[k] * np.sqrt(ratio)[None, :]
    if positive_only:
        rows = table["q_list"] <= 0
        for k in ("tau_qa", "h_qa", "D_qa", "sigma_tau_qa", "sigma_h_qa", "sigma_D_qa"):
            table[k][rows] = np.nan
    return table


def tables(samples: dict, q_list) -> dict:
    """One structure-function table (:func:`partition_table`) per set of the ``Samples`` contract
    (:mod:`dynamix.model.contracts`), at the moment orders ``q_list``."""
    return {name: partition_table(s["values"], s["valid"], q_list, s.get("cells", samples["cells"]),
                                  scales=samples.get("scales"),
                                  positive_only=bool(s.get("positive_only", False)),
                                  pooled=int(s.get("pooled", 1)),
                                  independent=(None if samples.get("dyadic")
                                               else s.get("cells", samples["cells"])))
            for name, s in samples["sets"].items()}


def pool_sample_sets(grids: list) -> dict:
    """One ``Samples`` dict from the sample sets of several phases of the dyadic grid on one
    field (cycle spinning): each set's level holds every grid's valid values, the cell counts and
    the other keys stay the first grid's, and ``pooled`` records how many grids share them, so the
    structure functions are the average over the grids with one grid's counts and σ's."""
    first = grids[0]
    sets = {}
    for name, s in first["sets"].items():
        flat = [_flatten(g["sets"][name]["values"], g["sets"][name]["valid"]) for g in grids]
        values = [np.concatenate([f[j] for f in flat]) for j in range(len(s["values"]))]
        sets[name] = {**s, "values": values, "valid": [np.ones(v.size, dtype=bool) for v in values],
                      "pooled": len(grids)}
    return {**first, "sets": sets}


#: The moment orders of the structure-function table a leaders result carries for the Partition
#: functions window: the WTMM's own default q grid (q_min −3, q_max 6, step ½), so a leaders
#: layer and a default WTMM run compare on one grid.
TABLE_Q = np.round(np.arange(-3.0, 6.0 + 1e-9, 0.5), 6)


def structure_table(samples: dict, set_name: str) -> dict:
    """One set's structure functions in the partition schema at :data:`TABLE_Q`, carrying the
    set's name and whether its ladder is dyadic (the windows then label the scale axis j), so a
    leaders result opens the Partition functions window beside the WTMM's own tables."""
    table = tables({**samples, "sets": {set_name: samples["sets"][set_name]}}, TABLE_Q)[set_name]
    table["set"] = set_name
    table["dyadic"] = bool(samples.get("dyadic"))
    return table


def generalized_table(samples: dict, set_name: str, q_list, gamma: float, delta: float = 0.0, *,
                      length_px: float | None = None, reference_amplitude="auto") -> dict:
    """One set's generalized structure functions (Leonarduzzi et al. 2019; Touchette & Beck at
    δ = 0) in the partition schema, at one (γ, δ): the set's cells per sample as the
    multiplicities, so at γ = 0 this is :func:`tables`' table entry for entry
    (:func:`dynamix.core.nonconcave.generalized_partition_table`)."""
    from dynamix.core.nonconcave import generalized_partition_table
    s = samples["sets"][set_name]
    flat = _flatten(s["values"], s["valid"])
    cells = s.get("cells", samples["cells"])
    counts = [np.full(x.size, float(n) / max(x.size, 1)) for n, x in zip(cells, flat)]
    table = generalized_partition_table(flat, samples["scales"], q_list, gamma, delta, counts_per_scale=counts,
                                        length_px=length_px, reference_amplitude=reference_amplitude)
    if s.get("positive_only"):
        rows = table["q_list"] <= 0
        for k in ("tau_qa", "h_qa", "h2_qa", "D_qa", "sigma_tau_qa", "sigma_h_qa", "sigma_D_qa"):
            table[k][rows] = np.nan
    table["set"] = set_name
    table["dyadic"] = bool(samples.get("dyadic"))
    return table


def structure_fit(table: dict, j_min: int, j_max: int, *, weights=None, gamma: float = 0.0,
                  frame: str = "original", d: int = 2) -> dict:
    """The scaling exponents off one structure-function table over the levels ``j_min..j_max``
    by weighted least squares against log2 a: ζ(q) is the slope of log2 S(q, j) (Wendt, Abry and
    Jaffard 2007, eq. 7, with their weights w_j, Σ w_j = 0, Σ j w_j = 1; ``weights`` None for
    uniform, else one per level, the valid counts n_j being the paper's choice), τ(q) = ζ(q) − d,
    and h(q), D(q) the slopes of the tilted means (their eqs. 12 and 13). The σ's propagate the
    table's per-level σ's through the slope. ``frame`` original takes the pseudo-fractional
    lift back out: τ − η q, ζ − η q, h − η. ``tau_0``, ``h_0``, ``D_0`` are the fitted
    lines' values at log2 a = 0, in the frame as computed, so a panel can draw the fits."""
    log2_s = np.asarray(table["log2_scales"], dtype=np.float64)
    inside = (log2_s >= j_min) & (log2_s <= j_max)
    x = log2_s[inside]
    w = np.ones(x.size) if weights is None else np.asarray(weights, dtype=np.float64)[inside]
    out = {"q_list": np.asarray(table["q_list"], dtype=np.float64), "levels": x,
           "weights": "uniform" if weights is None else "counts", "frame": frame, "gamma": float(gamma), "d": d}
    for key, name in (("tau_qa", "tau"), ("h_qa", "h"), ("D_qa", "D")):
        slope, err, at_zero = _weighted_slopes(x, w, np.asarray(table[key], dtype=np.float64)[:, inside],
                                               np.asarray(table["sigma_" + key], dtype=np.float64)[:, inside])
        out[name], out[name + "_err"], out[name + "_0"] = slope, err, at_zero
    if frame == "original" and gamma:
        out["tau"] = out["tau"] - gamma * out["q_list"]
        out["h"] = out["h"] - gamma
    out["zeta"], out["zeta_err"] = out["tau"] + d, out["tau_err"]
    out["sobolev"] = sobolev_condition(out["q_list"], out["zeta"], d)
    return out


def sobolev_condition(q_list, zeta, d: int = 2) -> dict:
    """Jaffard 1997 Part I (3.6): for q ≥ p > 0 any wavelet scaling function satisfies
    (ζ(q) − ζ(p)) / (q − p) ≥ (ζ(p) − d) / p, the Sobolev embeddings between the L^{p,s}; a fitted
    ζ that breaks it is numerically wrong whatever produced it. Over the consecutive positive
    orders: ``margin`` the smallest chord slope less its bound, ``at_q`` the p where it is taken,
    ``holds`` whether every margin is nonnegative (True with fewer than two positive orders)."""
    q = np.asarray(q_list, dtype=np.float64)
    z = np.asarray(zeta, dtype=np.float64)
    keep = (q > 0) & np.isfinite(z)
    q, z = q[keep], z[keep]
    order = np.argsort(q)
    q, z = q[order], z[order]
    if q.size < 2:
        return {"holds": True, "margin": float("nan"), "at_q": float("nan")}
    chord = np.diff(z) / np.diff(q)
    bound = (z[:-1] - d) / q[:-1]
    margins = chord - bound
    i = int(np.argmin(margins))
    return {"holds": bool(np.all(margins >= 0.0)), "margin": float(margins[i]), "at_q": float(q[i])}


def _weighted_slopes(x, w, Y, S) -> tuple:
    """Per row of ``Y``: the weighted least-squares slope against ``x`` over the row's finite
    entries, its σ from the per-point σ's ``S`` (finite, positive ones) and the fitted line's
    value at x = 0 (to draw it); NaN below three points."""
    V = np.isfinite(Y)
    W = np.where(V, w[None, :], 0.0)
    n = V.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xbar = (W * x[None, :]).sum(axis=1) / W.sum(axis=1)
        dx = x[None, :] - xbar[:, None]
        denom = (W * dx * dx).sum(axis=1)
        Y0 = np.where(V, Y, 0.0)
        slope = (W * dx * Y0).sum(axis=1) / denom
        ybar = (W * Y0).sum(axis=1) / W.sum(axis=1)
        S0 = np.where(np.isfinite(S) & (S > 0), S, 0.0)
        err = np.sqrt((W * W * dx * dx * S0 * S0).sum(axis=1)) / denom
    ok = (n >= 3) & (denom > 0)
    return np.where(ok, slope, np.nan), np.where(ok, err, np.nan), np.where(ok, ybar - slope * xbar, np.nan)


def cumulants(table: dict, j_min: int, j_max: int, gamma: float) -> dict:
    """The log-cumulants c1..c3 of ln M over the fitted levels, from the table's per-level
    moments, in the leaders literature's sign (τ(q) = −d + c1 q + c2 q²/2 + …, c2 < 0 for a
    multifractal), as computed and in the original frame (c1 − η)."""
    from dynamix.core.spectra import cumulants_from_moments

    integrated = cumulants_from_moments(table["lnT_moments"], table["scales"], float(j_min),
                                        float(j_max), max_order=3)
    original = dict(integrated)
    original["c1"] = integrated["c1"] - float(gamma)
    return {"integrated": integrated, "original": original}


def local_exponent(per_level: list, valid: list, j_min: int, *, min_levels: int = 3) -> tuple:
    """Per cell of level ``j_min``, the slope of log2 M against the level over the levels of
    the cell's chain (the cell and its ancestors up to the coarsest level) that are valid and
    positive there, with its R² and the number of levels fitted; NaN below ``min_levels``. The
    pointwise exponent is a fine-scale limit, so a cell near the edge, where only the finer
    levels lie inside the border, is read off those; a cell with every level valid gets the
    regression over the whole chain."""
    J = len(per_level)
    base = np.asarray(per_level[j_min - 1]).shape
    rows = []
    for j in range(j_min, J + 1):
        a, v = np.asarray(per_level[j - 1], dtype=np.float64), valid[j - 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(v & (a > 0), np.log2(np.where(a > 0, a, 1.0)), np.nan)
        rows.append(paint(y, j - j_min, base))
    Y = np.stack(rows)
    W = np.isfinite(Y)
    n = W.sum(axis=0)
    x = np.arange(j_min, J + 1, dtype=np.float64).reshape((-1,) + (1,) * len(base))
    Y0 = np.where(W, Y, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        xw = (W * x).sum(axis=0) / n
        yw = Y0.sum(axis=0) / n
        dx = np.where(W, x - xw, 0.0)
        dy = np.where(W, Y0 - yw, 0.0)
        slope = (dx * dy).sum(axis=0) / (dx * dx).sum(axis=0)
        res = dy - slope * dx
        r2 = 1.0 - (res ** 2).sum(axis=0) / (dy ** 2).sum(axis=0)
    ok = n >= int(min_levels)
    return np.where(ok, slope, np.nan), np.where(ok, r2, np.nan), n


def paint(cells, level: int, shape, pad=None) -> np.ndarray:
    """A level-``level`` cell grid painted over its 2^level-px blocks, cropped to ``shape``
    from ``pad``, where the data starts in the working image."""
    out = np.asarray(cells)
    f = 2 ** int(level)
    for ax in range(out.ndim):
        out = np.repeat(out, f, axis=ax)
    start = (0,) * out.ndim if pad is None else tuple(int(p) for p in pad)
    return out[tuple(slice(p, p + int(n)) for p, n in zip(start, shape))]


# ------------------------------------------------------------------------------------------- run

def run_leaders(values, *, wavelet: str = "sym4", scale_min: int = 4, scale_max: int = 64,
                gamma: float = 0.0, p: float = 2.0, wse_rule: str = "dumeur", wse_depth: int = 1,
                wse_width: float = 1.0, wse_beta: float = 0.25, edge: str = "mirror",
                origin=(0, 0), block=None, anchor=None, resolution_side=None, methods=METHODS,
                region=None, progress=None) -> dict:
    """The three quantities on one band (or 1-D signal): the pyramid to J = log2 ``scale_max``,
    the local exponent over the levels from log2 ``scale_min``, the admissibility, and the
    quantities and bare coefficients over their valid cells as ``samples`` (the ``Samples``
    contract, what :func:`tables` and the fitting tools read). ``edge`` continues the field
    (:data:`EDGE_MODES`); under ``periodic`` no border is lost. ``origin`` and ``block`` name
    the data's real block inside the field (a Periodic extension's output); ``anchor`` places the
    dyadic grid (:func:`coefficients`), and the returned ``pad`` is where the data starts in the
    working image, what :func:`paint` crops from. ``resolution_side`` is the N of the WSE's
    resolution index j_r = log2 N − j, the data's smaller side by default; a region of a larger
    file passes the file's, so its schedule is the whole file's. ``methods`` names the quantities
    computed, with their masks, local exponents and sample sets; the oscillation ratio needs the
    leaders and the WSE (None otherwise)."""
    J, j_min = _level_of(scale_max, "scale_max"), _level_of(scale_min, "scale_min")
    if j_min >= J:
        raise ValueError(f"leaders: scale_min {scale_min} px must be below scale_max {scale_max} px")
    x = np.asarray(values, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"leaders: a 1-D signal or a 2-D band, not shape {x.shape}")
    if min(x.shape) < 2 ** J:
        raise ValueError(f"leaders: the field's smaller side {min(x.shape)} px is below scale_max "
                         f"{2 ** J} px")
    tick = progress or (lambda frac: None)

    coef = coefficients(x, wavelet, J, gamma=gamma, edge=edge, origin=origin, block=block, anchor=anchor)
    tick(0.3)
    # The border the continuation costs: the bank's cells for a padded edge, none on a torus;
    # a wrapped field whose period is not the working size has a seam at the wrap, a border there.
    border = dwt.border_cells(wavelet)
    e = 0 if edge == "periodic" else border
    seam = border if coef["seam"] else 0
    e_coef, seam_coef = max(e - 1, 0), max(seam - 1, 0)
    schedule = wse_schedule(J, rule=wse_rule, depth=wse_depth, width=wse_width, beta=wse_beta,
                            log2_n=math.log2(resolution_side or min(coef["data_shape"])))
    # Each level's (θ, ω) window reaches its own number of cells sideways, so each level's WSE
    # margin is its own reach.
    reach = [0 if edge == "periodic" and not coef["seam"] else max(math.ceil(w) for _, w in level)
             for level in schedule]
    methods = tuple(m for m in METHODS if m in methods)
    if not methods:
        raise ValueError(f"leaders: at least one of {METHODS} to compute")
    valid = {"coefficients": valid_cells(coef, e_coef, seam_coef)}
    for m in ("leaders", "p-leaders"):
        if m in methods:
            valid[m] = valid_cells(coef, e, seam)
    if "wse" in methods:
        valid["wse"] = valid_cells(coef, [e_coef + (r if edge != "periodic" else 0) for r in reach],
                                   [seam_coef + (r if coef["seam"] else 0) for r in reach])
    # An ROI run's ``region`` (field pixels) in the working grid, which starts ``pad`` before it.
    work_region = (None if region is None else
                   (tuple(int(o) + int(q) for o, q in zip(region[0], coef["pad"])), tuple(region[1])))
    adm = admissibility(coef, one_domain(valid["coefficients"], work_region), j_min, p)
    eta = adm["eta"]["integrated"]
    quantity = {}
    if "leaders" in methods:
        quantity["leaders"] = leaders(coef)
    if "p-leaders" in methods:
        quantity["p-leaders"] = pleaders(coef, p, eta=eta if np.isfinite(eta) else None)
    if "wse" in methods:
        quantity["wse"] = wse(coef, schedule, anchor="origin" if wse_rule == "dumeur" else "centre")
    osc = oscillation(quantity["leaders"], quantity["wse"]) if {"leaders", "wse"} <= set(quantity) else None
    tick(0.6)
    if "leaders" in quantity:
        for m, v in zip(quantity["leaders"], valid["leaders"]):
            v &= np.isfinite(m)
    local = {k: local_exponent(quantity[k], valid[k], j_min) for k in methods}
    first = methods[0]
    tick(1.0)
    scales = 2.0 ** np.arange(1, J + 1)
    return {"levels": J, "j_min": j_min, "scales": scales, "ndim": x.ndim,
            "shape": coef["shape"], "edge": edge, "seam": coef["seam"], "origin": coef["origin"],
            "data_shape": coef["data_shape"], "pad": coef["pad"], "phase": coef["phase"], "block": coef["block"],
            "wavelet": wavelet, "gamma": float(gamma), "p": float(p),
            "coefficients": coef["mods"], "quantity": quantity, "oscillation": osc, "valid": valid,
            "samples": sample_sets(quantity, coef["mods"], valid, scales, coef["data_shape"], region=work_region,
                                   wse_schedule=schedule if wse_rule == "dumeur" else None),
            "admissibility": adm, "local": local, "work_region": work_region,
            "registration": coef["registration"], "border_cells": e, "wse_schedule": schedule,
            "wse_truncated": [any(D >= j for D, _ in lev) for j, lev in enumerate(schedule, 1)],
            "valid_cells": {k: [int(v.sum()) for v in vs] for k, vs in valid.items()},
            "zero_cells": [int(((m == 0) & v).sum())
                           for m, v in zip(quantity[first], valid[first])]}


def sample_sets(quantity: dict, mods: list, valid: dict, scales, data_shape, *, wse_schedule=None,
                region=None) -> dict:
    """The ``Samples`` contract over the three quantities and the bare coefficients: references
    to the per-level grids, each set's masks on one domain (:func:`one_domain`, an ROI's
    ``region`` in working-grid pixels), each set's valid cell count per level and the field's
    dimension ``d``."""
    valid = {k: one_domain(v, region) for k, v in valid.items()}
    sets = {k: {"values": quantity[k], "valid": valid[k], "cells": [int(v.sum()) for v in valid[k]]}
            for k in METHODS if k in quantity}
    sets["coefficients"] = {"values": mods, "valid": valid["coefficients"], "positive_only": True,
                            "cells": [int(v.sum()) for v in valid["coefficients"]]}
    # One pixel domain at every level makes each set's valid count fall as 2^{-dj} exactly, the
    # normalisation the structure function needs.
    cells = sets["coefficients"]["cells"]
    if wse_schedule is not None and "wse" in sets:
        masks, effective, strides = [], [], []
        for j, (v, schedule) in enumerate(zip(valid["wse"], wse_schedule), 1):
            omega = schedule[0][1]
            stride = max(1, int(math.floor(2*omega)))
            mask = np.zeros_like(v)
            slices = tuple(slice(0, None, stride) for _ in v.shape)
            mask[slices] = v[slices]
            masks.append(mask)
            # omega^d times the decimated sum, with the same border correction as
            # other sets. Tensor-product normalization extends definition 2.4 to 2D.
            effective.append(float(omega**len(data_shape)*mask.sum()))
            strides.append(stride)
        sets["wse"].update(valid=masks, cells=effective, decimation=strides,
                           normalization="omega^d times decimated sum (Dumeur 2.4)")
    return {"scales": scales, "cells": cells, "d": len(data_shape), "sets": sets, "dyadic": True}


def _level_of(scale_px, name: str) -> int:
    j = math.log2(float(scale_px))
    if scale_px <= 1 or abs(j - round(j)) > 1e-9:
        raise ValueError(f"leaders: {name} {scale_px} px is not a power of two above 1")
    return int(round(j))
