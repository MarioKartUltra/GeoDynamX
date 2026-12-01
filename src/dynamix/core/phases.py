# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Phases of a field: a divide seeded from its histogram, and the label field the divides make.

A two-phase medium in Torquato's sense (Random Heterogeneous Materials, 2002, ch. 2) is an indicator
field; here the indicator comes from thresholding any field, a raster, a Hölder map, an increment
field, at divides the analyst slides. The seed for one divide is the floor between the two highest
separated modes of the smoothed histogram when two exist, the median otherwise.
"""
from __future__ import annotations

import numpy as np

__all__ = ["binarize", "quantile_divides", "valley"]


def valley(values, *, bins: int = 80, smooth_bins: float = 2.0, min_separation: int = 5) -> tuple:
    """``(divide, how)``: the floor between the two highest modes of the histogram of the finite
    values (density smoothed by a Gaussian of ``smooth_bins`` bins over the 1–99 % range), the
    modes at least ``min_separation`` bins apart; ``how`` is ``"valley"``, or ``"median"`` with the
    median when one mode stands alone or fewer than ten values are finite."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size < 10:
        return (float(np.median(v)) if v.size else float("nan")), "median"
    lo, hi = np.percentile(v, [1.0, 99.0])
    if not hi > lo:
        return float(np.median(v)), "median"
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    half = int(np.ceil(3.0 * smooth_bins))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / smooth_bins) ** 2)
    dens = np.convolve(counts.astype(np.float64), k / k.sum(), mode="same")
    peaks = [i for i in range(1, bins - 1) if dens[i] >= dens[i - 1] and dens[i] > dens[i + 1]]
    peaks.sort(key=lambda i: -dens[i])
    for b in peaks[1:]:                                  # the highest mode's highest separated partner, on either side
        if abs(b - peaks[0]) >= min_separation:
            left, right = sorted((peaks[0], b))
            return float(centres[left + int(np.argmin(dens[left:right + 1]))]), "valley"
    return float(np.median(v)), "median"


def quantile_divides(values, phases: int) -> np.ndarray:
    """The ``phases − 1`` divides that split the finite values into equal-count phases."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    q = np.linspace(0.0, 100.0, int(phases) + 1)[1:-1]
    return np.percentile(v, q) if v.size else np.full(max(int(phases) - 1, 0), np.nan)


def binarize(values, divides, *, high_is_one: bool = True) -> np.ndarray:
    """The label field of ``values`` under the sorted ``divides``: label k where
    ``divides[k − 1] <= value < divides[k]`` (phase 0 below the first divide), float32 with NaN
    where the value is not finite. ``high_is_one`` off reverses the labels, so with one divide the
    values below it are phase 1."""
    v = np.asarray(values, dtype=np.float64)
    d = np.sort(np.asarray(divides, dtype=np.float64).ravel())
    finite = np.isfinite(v)
    labels = np.searchsorted(d, np.where(finite, v, 0.0), side="right").astype(np.float32)
    if not high_is_one:
        labels = float(d.size) - labels
    labels[~finite] = np.nan
    return labels
