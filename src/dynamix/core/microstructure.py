# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Descriptors of a two-phase map beyond the n-point functions of :mod:`dynamix.core.npoint`, after
Torquato, Random Heterogeneous Materials (Springer 2002), Part I; two dimensions throughout.

- The pore-size functions P(δ), F(δ) of a phase (§2.6) from a Euclidean distance transform, with the
  points nearer the border or an invalid pixel than the interface left out.
- The surface correlation functions F_sv, F_ss (§2.3) from the modulus of the indicator's gradient.
- The local volume fraction in a square window of side L (chapter 11): its variance directly and
  from S₂ by (11.17), the coarseness, the large-window constant and the standard error of φ.
- The small-lag law of φ − S₂ along the axes: the slope (the specific surface of a smooth interface,
  (2.36)) and the exponent (below one for a rough interface), and the directional slopes, each half
  the interface length per area projected across that direction.
- The level cut of a Gaussian field (§8.2.2): S₂ from the field's correlation by (8.63) and back, and
  the residual of a field against it.
- The identities a measured set must satisfy: the mean chord against πφ/s (2.75), L ≤ C₂ ≤ S₂ (5.24),
  phase-inversion symmetry at one half (2.17), Kirkwood's superposition (3.41).
- Percolation on the pixel lattice (chapter 9): cluster statistics under the 4- or 8-neighbour rule,
  a threshold sweep, and the spanning probability over tiles of several sizes (finite-size scaling).
- The same-cell function W₂⁽¹⁾(r) of a cell partition (8.19), a grain map's two-point function.

Whole-array work is numpy and scipy.ndimage; the pair loop of W₂ is the ``same_cluster`` kernel of
:mod:`dynamix.core.npoint`; every FFT runs through :mod:`dynamix.core.fft_policy` at 64 bits.
"""
from __future__ import annotations

import math

import numpy as np

from dynamix.core import fft_policy, npoint

RULES = {4: np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool), 8: np.ones((3, 3), bool)}


# --- pore sizes ------------------------------------------------------------------------------------------

def pore_size(phase, mask=None) -> dict:
    """The pore-size functions of the region where ``phase`` is true (§2.6). δ of a pixel is the
    distance from its centre to the nearest pixel of another phase less half a pixel. ``F[t]`` is the
    fraction of the region with δ ≥ t at t = 0, 1, 2, …, estimated over the pixels whose distance to
    the border or to an invalid pixel is at least t (the reduced-sample estimator: a ball of radius t
    about a pixel nearer the edge may reach an interface outside the map); ``support[t]`` counts them
    and F stops where fewer than a hundred remain. ``P`` = −ΔF is the density on unit bins;
    ``mean`` = ∫F dδ and ``mean_square`` = 2∫δ F dδ (2.83) are the moments that bound the survival and
    relaxation times."""
    from scipy import ndimage

    phase = np.asarray(phase, bool)
    mask = np.ones(phase.shape, bool) if mask is None else np.asarray(mask, bool)
    region = phase & mask
    delta = ndimage.distance_transform_edt(~(mask & ~phase))[region] - 0.5
    room = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1][region] - 0.5
    top = int(math.ceil(delta.max())) + 1 if delta.size else 1
    support = np.array([np.count_nonzero(room >= t) for t in range(top + 1)])
    top = int(np.flatnonzero(support >= 100)[-1]) if np.any(support >= 100) else 0
    t = np.arange(top + 1)
    f = np.array([np.count_nonzero((room >= k) & (delta >= k)) / max(support[k], 1) for k in t])
    return {"t": t, "F": f, "P": -np.diff(np.r_[f, 0.0]), "support": support[:top + 1],
            "mean": float(np.trapezoid(f, t)) if top else float("nan"),
            "mean_square": float(2 * np.trapezoid(t * f, t)) if top else float("nan")}


# --- surface correlations ---------------------------------------------------------------------------------

def _correlate(a, b):
    """⟨a(x) b(x + r)⟩ on the torus as a lag map."""
    fft = fft_policy.double()
    return np.asarray(fft.irfft2(np.conj(fft.rfft2(a)) * fft.rfft2(b), s=a.shape)) / a.size


def surface_correlations(indicator, r_max: int) -> dict:
    """The surface–void and surface–surface functions of a periodic boolean image (§2.3) as ring
    averages: M = |∇I| by central differences, F_sv(r) = ⟨M(x) I(x + r)⟩, F_ss(r) = ⟨M(x) M(x + r)⟩, and
    ``s`` = ⟨M⟩. A pixel interface has thickness two pixels under the central difference, so F_ss is
    meaningful beyond a few pixels; the far values are s φ and s² (2.63)."""
    ind = np.asarray(indicator, dtype=np.float64)
    gy = 0.5 * (np.roll(ind, -1, 0) - np.roll(ind, 1, 0))
    gx = 0.5 * (np.roll(ind, -1, 1) - np.roll(ind, 1, 1))
    m = np.hypot(gx, gy)
    sv = npoint.radial_cuts(_correlate(m, ind), r_max)
    ss = npoint.radial_cuts(_correlate(m, m), r_max)
    return {"r": sv["r_ring"], "F_sv": sv["iso"], "F_ss": ss["iso"], "s": float(m.mean()), "phi": float(ind.mean())}


# --- the local volume fraction ----------------------------------------------------------------------------

def window_variance(indicator, sizes) -> np.ndarray:
    """The variance of the local volume fraction ξ of a boolean image over every L × L window inside it
    (11.1), for each L of ``sizes``, by a summed-area table."""
    ind = np.asarray(indicator, dtype=np.float64)
    table = np.pad(ind.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    out = np.empty(len(sizes))
    for i, n in enumerate(sizes):
        n = int(n)
        xi = (table[n:, n:] - table[:-n, n:] - table[n:, :-n] + table[:-n, :-n]) / (n * n)
        out[i] = xi.var()
    return out


def window_variance_from_s2(lag_map, phi: float, sizes) -> np.ndarray:
    """The same variance from the two-point function, (11.17) with the square window's overlap (11.18):
    σ_ξ²(L) = L⁻⁴ Σ over lags |x|, |y| < L of [S₂(r) − φ²] (L − |x|)(L − |y|); ``lag_map`` as
    :func:`dynamix.core.npoint.s2_lag_map` returns it (indices above half the size are negative lags)."""
    out = np.empty(len(sizes))
    for i, n in enumerate(sizes):
        n = int(n)
        lags = np.r_[0:n, -(n - 1):0]
        weight = n - np.abs(lags)
        chi = lag_map[np.ix_(lags, lags)] - phi ** 2
        out[i] = float(np.nansum(chi * weight[:, None] * weight[None, :])) / n ** 4
    return out


def coarseness(indicator, sizes, *, lag_map=None) -> dict:
    """The coarseness C(L) = σ_ξ/φ of a boolean image (11.6) with what it implies: ``exponent``, the
    log–log slope of σ_ξ² against L over ``sizes`` (−2 in the plane for a short-range medium, (11.20);
    above it for long-range correlation, below for a hyperuniform one), and from a lag map the
    large-window constant ``K`` of (11.21), the integral ``chi_integral`` = Σ χ and the standard error
    of the image's own φ, √(Σχ / area)."""
    ind = np.asarray(indicator, bool)
    phi = float(ind.mean())
    sizes = np.asarray(sizes, dtype=np.int64)
    var = window_variance(ind, sizes)
    out = {"L": sizes, "variance": var, "C": np.sqrt(var) / phi, "phi": phi,
           "exponent": float(np.polyfit(np.log(sizes), np.log(var), 1)[0]) if sizes.size > 1 else float("nan")}
    if lag_map is not None:
        out["variance_from_s2"] = window_variance_from_s2(lag_map, phi, sizes)
        half = min(lag_map.shape) // 4
        lags = np.r_[0:half, -(half - 1):0]
        total = float(np.nansum(lag_map[np.ix_(lags, lags)] - phi ** 2))
        out["chi_integral"] = total
        out["K"] = math.sqrt(max(total, 0.0)) / phi
        out["phi_stderr"] = math.sqrt(max(total, 0.0) / ind.size)
    return out


# --- small lags -------------------------------------------------------------------------------------------

def small_lag(lag_map, phi: float, *, lags: int = 6) -> dict:
    """The law of φ − S₂ over the first ``lags`` pixels along the two axes: ``slope`` its value at one
    pixel per axis, ``specific_surface`` = π times the axes' mean slope (the plane's (2.36), for a
    smooth isotropic interface), and ``exponent`` the log–log slope of the axes' mean, one for a smooth
    interface and H < 1 for a level set of a rough field, where the specific surface is undefined and
    the exponent is the quantity to report."""
    r = np.arange(1, lags + 1)
    defect = {"x": phi - lag_map[0, r], "y": phi - lag_map[r, 0]}
    mean = 0.5 * (defect["x"] + defect["y"])
    return {"r": r, "defect": defect, "slope": {k: float(v[0]) for k, v in defect.items()},
            "specific_surface": float(math.pi * mean[0]), "exponent": float(np.polyfit(np.log(r), np.log(mean), 1)[0])}


def directional_slopes(lag_map, phi: float, *, radius: float = 3.0, directions: int = 16) -> dict:
    """[φ − S₂(r u)] / r at |r| = ``radius`` along ``directions`` unit vectors u over the half circle,
    the angle in degrees from +x (columns) towards +y (rows) in the pixel frame, the lag read by
    bilinear interpolation. For a smooth interface this is half the interface length per area
    projected across u, ½⟨|m·u|⟩ s, m the interface normal: its dependence on the angle is the cosine
    transform of the normals' distribution. ``anisotropy`` is the ratio of its extremes."""
    from scipy import ndimage

    angle = np.arange(directions) * 180.0 / directions
    th = np.radians(angle)
    side = int(math.ceil(radius)) + 2
    signed = np.r_[0:side + 1, -side:0]
    window = np.fft.fftshift(lag_map[np.ix_(signed, signed)])
    centre = side
    value = ndimage.map_coordinates(window, [centre + radius * np.sin(th), centre + radius * np.cos(th)], order=1)
    slope = (phi - value) / radius
    return {"angle": angle, "slope": slope, "anisotropy": float(slope.max() / slope.min())}


# --- the level cut of a Gaussian field ---------------------------------------------------------------------

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)


def gaussian_cut_s2(g, phi: float):
    """S₂ of the phase above a level cut of a unit Gaussian field with correlation ``g`` between the
    two points, the phase's fraction ``phi``, (8.63): φ² + (1/2π) ∫₀ᵍ exp[−F₀²/(1 + t)] dt/√(1 − t²) with
    F₀ the cut; with t = sin u the integrand is smooth. At φ = 1/2 this is 1/4 + arcsin(g)/2π."""
    from scipy.special import ndtri

    g = np.clip(np.asarray(g, dtype=np.float64), -1.0, 1.0)
    f0 = float(ndtri(1.0 - phi))
    upper = np.arcsin(g)
    u = 0.5 * upper[..., None] * (_NODES + 1.0)
    integral = 0.5 * upper * np.sum(_WEIGHTS * np.exp(-f0 ** 2 / (1.0 + np.sin(u))), axis=-1)
    return phi ** 2 + integral / (2.0 * math.pi)


def gaussian_cut_correlation(s2, phi: float):
    """The inverse of :func:`gaussian_cut_s2`: the field correlation whose level cut has the two-point
    value ``s2``, by interpolation in a table over g in [−1, 1]; values outside the cut's range clip."""
    table_g = np.sin(np.linspace(-0.5 * math.pi, 0.5 * math.pi, 4097))
    return np.interp(np.asarray(s2, dtype=np.float64), gaussian_cut_s2(table_g, phi), table_g)


def gaussianity_residual(field, r_max: int, *, quantile: float = 0.5, normal_scores: bool = True) -> dict:
    """A periodic continuous field against the Gaussian level cut: the ring-averaged S₂ of the phase
    above its ``quantile`` beside the value (8.63) gives from the field's normalized autocovariance
    G(r). ``residual`` = measured − predicted, zero at every lag when the field's dependence is
    Gaussian; ``rms`` over lags 1 … r_max. With ``normal_scores`` the field is first mapped to normal
    scores by rank, so the one-point law plays no part and the residual reads the dependence between
    points alone (a level cut is unchanged by a monotone map, the autocovariance is not). The identity
    is between ensemble averages: a map that holds only a few correlation lengths of a long-range
    field shows a residual of its own, so read it beside :func:`coarseness`'s exponent."""
    from scipy.special import ndtri

    f = np.asarray(field, dtype=np.float64)
    ind = f > np.quantile(f, quantile)
    phi = float(ind.mean())
    mask = np.ones(f.shape, bool)
    s2 = npoint.radial_cuts(npoint.s2_lag_map(ind, mask, periodic=True), r_max)
    if normal_scores:
        rank = np.empty(f.size)
        rank[np.argsort(f, axis=None, kind="stable")] = np.arange(f.size)
        f = ndtri((rank + 0.5) / f.size).reshape(f.shape)
    z = (f - f.mean()) / f.std()
    g = npoint.radial_cuts(_correlate(z, z), r_max)["iso"]
    predicted = gaussian_cut_s2(g, phi)
    residual = s2["iso"] - predicted
    return {"r": s2["r_ring"], "S2": s2["iso"], "G": g, "predicted": predicted, "residual": residual,
            "rms": float(np.sqrt(np.mean(residual[1:] ** 2))), "phi": phi}


# --- identities -------------------------------------------------------------------------------------------

def phase_inversion_residual(s3, s2_r, s2_s, s2_t):
    """S₃ − ½[S₂(r) + S₂(s) + S₂(t) − ½], zero for a medium with phase-inversion symmetry at φ = 1/2
    (2.17), (8.36): a symmetric-cell material, a median cut of a field with a symmetric law."""
    return np.asarray(s3) - 0.5 * (np.asarray(s2_r) + np.asarray(s2_s) + np.asarray(s2_t) - 0.5)


def superposition_ratio(s3, s2_r, s2_s, s2_t, phi: float):
    """S₃ φ³ / [S₂(r) S₂(s) S₂(t)], one where Kirkwood's superposition (3.41) holds; at most one for the
    void of overlapping discs (5.14)."""
    return np.asarray(s3) * phi ** 3 / (np.asarray(s2_r) * np.asarray(s2_s) * np.asarray(s2_t))


def checks(result: dict, phase: int | None = None) -> dict:
    """The identities of chapters 2 and 5 on a result of
    :func:`dynamix.core.npoint.npoint_statistics`: ``chord_ratio``, the mean chord of the phase along
    each axis over πφ/s (one for an isotropic smooth medium, (2.75)); ``lineal_le_cluster`` and
    ``cluster_le_s2``, the largest violations of L ≤ C₂ ≤ S₂ (5.24) over the common lags (at most the
    Monte Carlo error when they hold)."""
    phase = result["phase"] if phase is None else phase
    s2 = next(iter(result["S2"].values()))
    phi = result["phi"][phase]
    out = {}
    if "chords" in result and phase == result["phase"]:
        ideal = math.pi * phi / s2["specific_surface"]
        out["chord_ratio"] = {d: c["mean"] / ideal for d, c in result["chords"][phase].items()}
    if "C2" in result:
        r = np.asarray(result["C2"]["r"])
        c2 = np.asarray(result["C2"]["values"])
        s2_at = np.interp(r, s2["r_ring"], s2["iso"])
        out["cluster_le_s2"] = float(np.nanmax(c2 - s2_at))
        if "lineal" in result:
            z, lx = result["lineal"][phase]["x"]
            ly = result["lineal"][phase]["y"][1]
            keep = r <= z[-1]
            lineal = np.interp(r[keep], z, 0.5 * (lx + ly))
            out["lineal_le_cluster"] = float(np.nanmax(lineal - c2[keep]))
    return out


# --- percolation on the pixel lattice ----------------------------------------------------------------------

def cluster_stats(phase, mask=None, *, rule: int = 8) -> dict:
    """The clusters of the region where ``phase`` is true under the ``rule``-neighbour connection
    (chapter 9): ``sizes``; ``largest_frac``, the largest cluster's share of the phase (the finite
    map's percolation probability); ``mean_size``, S of (9.4) over the clusters other than the
    largest; ``spans_x`` and ``spans_y``, whether one cluster touches both opposite edges across
    columns and across rows. An uncorrelated phase spans near φ = 0.593 under 4 and 0.407 under 8."""
    from scipy import ndimage

    region = np.asarray(phase, bool) if mask is None else np.asarray(phase, bool) & np.asarray(mask, bool)
    lab, n = ndimage.label(region, structure=RULES[rule])
    sizes = np.bincount(lab.ravel())[1:]
    if not n:
        return {"clusters": 0, "sizes": sizes, "largest_frac": 0.0, "mean_size": 0.0, "spans_x": False, "spans_y": False}
    rest = np.delete(sizes, np.argmax(sizes)).astype(np.float64)
    spans_x = np.intersect1d(lab[:, 0][lab[:, 0] > 0], lab[:, -1]).size > 0
    spans_y = np.intersect1d(lab[0][lab[0] > 0], lab[-1]).size > 0
    return {"clusters": int(n), "sizes": sizes, "largest_frac": float(sizes.max() / sizes.sum()),
            "mean_size": float(np.sum(rest ** 2) / rest.sum()) if rest.size else 0.0,
            "spans_x": bool(spans_x), "spans_y": bool(spans_y)}


def threshold_sweep(field, fractions, *, rule: int = 8) -> dict:
    """The phase above each quantile of a continuous field, for target fractions ``fractions`` of that
    phase: the order parameter (``largest_frac``), the susceptibility (``mean_size``) and the spanning
    flags of the geometric transition as the threshold moves."""
    f = np.asarray(field, dtype=np.float64)
    mask = np.isfinite(f)
    levels = np.quantile(f[mask], 1.0 - np.asarray(fractions, dtype=np.float64))
    stats = [cluster_stats(f > level, mask, rule=rule) for level in levels]
    return {"fraction": np.asarray(fractions, dtype=np.float64), "level": levels,
            **{k: np.array([s[k] for s in stats]) for k in ("largest_frac", "mean_size", "spans_x", "spans_y")}}


def spanning_probability(field, fractions, sizes, *, rule: int = 8) -> np.ndarray:
    """The fraction of L × L tiles of the map in which the phase above the map-wide quantile spans the
    tile along either axis, for each target fraction (rows) and each L of ``sizes`` (columns): the
    data of a finite-size scaling collapse (9.22), Π against (φ − φ_c) L^{1/ν}. Tiles with an invalid
    pixel are left out; NaN where no tile qualifies."""
    f = np.asarray(field, dtype=np.float64)
    mask = np.isfinite(f)
    levels = np.quantile(f[mask], 1.0 - np.asarray(fractions, dtype=np.float64))
    out = np.full((len(levels), len(sizes)), np.nan)
    for j, n in enumerate(sizes):
        n = int(n)
        tiles = [(i0, j0) for i0 in range(0, f.shape[0] - n + 1, n) for j0 in range(0, f.shape[1] - n + 1, n)
                 if mask[i0:i0 + n, j0:j0 + n].all()]
        if not tiles:
            continue
        for i, level in enumerate(levels):
            hits = 0
            for i0, j0 in tiles:
                s = cluster_stats(f[i0:i0 + n, j0:j0 + n] > level, rule=rule)
                hits += s["spans_x"] or s["spans_y"]
            out[i, j] = hits / len(tiles)
    return out


# --- cells -------------------------------------------------------------------------------------------------

def same_cell_function(cells, lags, *, pairs: int = 200_000, seed: int = 0, periodic: bool = False) -> np.ndarray:
    """W₂⁽¹⁾(r), the probability that two points a distance r apart lie in one cell of a partition
    (8.19): ``cells`` holds a positive integer per cell and zero or NaN where no cell is assigned.
    With cells coloured independently the two-point function of any mark is its variance times this
    function (8.25), so it is the reference a measured orientation correlation is divided by."""
    c = np.asarray(cells, dtype=np.float64)
    lab = np.where(np.isfinite(c) & (c > 0), c, -1).astype(np.int32)
    rng = np.random.default_rng(seed)
    valid_flat = np.flatnonzero(lab > 0)
    kernel = npoint.kernels()["same_cluster"]
    out = np.empty(len(lags))
    for i, r in enumerate(lags):
        y0, x0 = npoint._anchors(rng, valid_flat, lab.shape[1], pairs)
        y1, x1 = npoint._vertex(y0, x0, r, rng.uniform(0.0, 2 * np.pi, pairs))
        hits, trials = kernel(lab, y0, x0, y1, x1, periodic)
        out[i] = hits / trials if trials else np.nan
    return out
