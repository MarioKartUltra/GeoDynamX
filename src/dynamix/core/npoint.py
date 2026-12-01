# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The n-point statistics of a two-phase (or n-phase) label field, after Torquato, Random
Heterogeneous Materials (Springer 2002), chapters 2 and 3, and of a field's own values; two
dimensions throughout.

A label field holds integer phases 0 … k − 1 and NaN where it is invalid; an invalid pixel takes
part in no pair. The two-point probability function S₂(r) of a phase is the autocorrelation of its
indicator, in a periodic estimator (the image a torus) and an aperiodic one (zero-padded, each lag
normalised by the pairs the image holds). From S₂ follow the autocovariance χ = S₂ − φ², its 1/e and
integral lengths and the specific surface. The chord-length distribution and the lineal path L(z)
come from the runs of a phase along rows and columns; the two-point cluster function C₂(r) and the
three-point function S₃ on a triangle family by Monte Carlo over the pixels. A field that holds
no phases is read through the same estimators (:func:`value_statistics`): the correlation function
of its standardized values and their third moment on the triangles. The module ends with the Boolean
model (fully penetrable discs) and its closed forms, the tests' oracles.

Every FFT runs through :mod:`dynamix.core.fft_policy` at 64 bits; every loop over pixels, runs or
pairs is a numba kernel built on first use by :func:`kernels`, with a plain-numpy twin kept as its
test oracle.
"""
from __future__ import annotations

import math

import numpy as np

from dynamix.core import fft_policy

REFUSAL = "binarize first (a label field of two or more phases)"
SHAPES = ("equilateral", "right_isosceles", "collinear")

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
    def runs(lab, phase, length, bounded):
        """Every maximal run of ``phase`` along the rows of ``lab`` (−1 marks an invalid pixel): its
        length and whether both neighbours are finite pixels of another phase. Returns the count."""
        ny, nx = lab.shape
        n = 0
        for i in range(ny):
            j = 0
            while j < nx:
                if lab[i, j] != phase:
                    j += 1
                    continue
                s = j
                while j < nx and lab[i, j] == phase:
                    j += 1
                length[n] = j - s
                bounded[n] = s > 0 and j < nx and lab[i, s - 1] >= 0 and lab[i, j] >= 0
                n += 1
        return n

    @njit(cache=True)
    def same_cluster(lab, y0, x0, y1, x1, periodic):
        """Over pairs of pixels: the trials whose two pixels are valid (periodic: after the wrap;
        aperiodic: inside the image) and the hits where both lie in one cluster (``lab`` > 0,
        −1 invalid, 0 the other phase)."""
        ny, nx = lab.shape
        hits = 0
        trials = 0
        for k in range(y0.shape[0]):
            i, j = y1[k], x1[k]
            if periodic:
                i %= ny
                j %= nx
            elif i < 0 or i >= ny or j < 0 or j >= nx:
                continue
            a, b = lab[y0[k], x0[k]], lab[i, j]
            if a < 0 or b < 0:
                continue
            trials += 1
            if a > 0 and a == b:
                hits += 1
        return hits, trials

    @njit(cache=True)
    def three_point(ind, y0, x0, y1, x1, y2, x2, periodic):
        """Over triangles of pixels: the trials whose three vertices are valid pixels and the hits
        where all three lie in the phase (``ind`` 1 the phase, 0 another, −1 invalid)."""
        ny, nx = ind.shape
        hits = 0
        trials = 0
        for k in range(y0.shape[0]):
            i1, j1, i2, j2 = y1[k], x1[k], y2[k], x2[k]
            if periodic:
                i1 %= ny
                j1 %= nx
                i2 %= ny
                j2 %= nx
            elif i1 < 0 or i1 >= ny or j1 < 0 or j1 >= nx or i2 < 0 or i2 >= ny or j2 < 0 or j2 >= nx:
                continue
            a, b, c = ind[y0[k], x0[k]], ind[i1, j1], ind[i2, j2]
            if a < 0 or b < 0 or c < 0:
                continue
            trials += 1
            if a == 1 and b == 1 and c == 1:
                hits += 1
        return hits, trials

    @njit(cache=True)
    def three_point_moment(z, valid, y0, x0, y1, x1, y2, x2, periodic):
        """Over triangles of pixels: the trials whose three vertices are valid pixels and the sum of
        the products of ``z`` at the three."""
        ny, nx = z.shape
        total = 0.0
        trials = 0
        for k in range(y0.shape[0]):
            i1, j1, i2, j2 = y1[k], x1[k], y2[k], x2[k]
            if periodic:
                i1 %= ny
                j1 %= nx
                i2 %= ny
                j2 %= nx
            elif i1 < 0 or i1 >= ny or j1 < 0 or j1 >= nx or i2 < 0 or i2 >= ny or j2 < 0 or j2 >= nx:
                continue
            if not (valid[y0[k], x0[k]] and valid[i1, j1] and valid[i2, j2]):
                continue
            trials += 1
            total += z[y0[k], x0[k]] * z[i1, j1] * z[i2, j2]
        return total, trials

    @njit(cache=True)
    def stamp_discs(cover, cy, cx, a):
        """Set every pixel whose centre lies within ``a`` of a disc centre, wrapping on the torus."""
        ny, nx = cover.shape
        a2 = a * a
        for n in range(cy.shape[0]):
            for i in range(int(math.floor(cy[n] - a)), int(math.ceil(cy[n] + a)) + 1):
                di = i - cy[n]
                for j in range(int(math.floor(cx[n] - a)), int(math.ceil(cx[n] + a)) + 1):
                    dj = j - cx[n]
                    if di * di + dj * dj <= a2:
                        cover[i % ny, j % nx] = True

    return {"runs": runs, "same_cluster": same_cluster, "three_point": three_point,
            "three_point_moment": three_point_moment, "stamp_discs": stamp_discs}


# --- S₂ ----------------------------------------------------------------------------------------------------

def s2_lag_map(indicator, mask, *, periodic: bool) -> np.ndarray:
    """The two-point probability function of a boolean indicator over a validity mask as a map over
    the lag vector: S₂(r) = Σₓ I(x) I(x + r) M(x) M(x + r) / Σₓ M(x) M(x + r), the pairs of the phase
    over the valid pairs at that lag (Torquato ch. 2, S₂ as the indicator's autocorrelation).
    Periodic: both sums on the field's own grid, the image a torus. Aperiodic: on the zero-padded
    (2ny, 2nx) grid, the lags −N … N − 1 wrapped, so a lag counts only the pairs the image holds and
    has no estimate (NaN) below one pair."""
    ind = np.where(mask, indicator, False).astype(np.float64)
    valid = np.asarray(mask, dtype=np.float64)
    shape = ind.shape if periodic else (2 * ind.shape[0], 2 * ind.shape[1])
    num, den = np.rint(_autocorrelation(ind, shape)), np.rint(_autocorrelation(valid, shape))   # both count pixel pairs
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.5, num / den, np.nan)


def _autocorrelation(a, shape) -> np.ndarray:
    """The cyclic autocorrelation of ``a``, zero-padded to ``shape``, at every lag."""
    fft = fft_policy.double()
    if a.shape != shape:
        padded = np.zeros(shape)
        padded[:a.shape[0], :a.shape[1]] = a
        a = padded
    spectrum = fft.rfft2(a)
    return np.asarray(fft.irfft2(spectrum * np.conj(spectrum), s=shape))


def two_point_lag_map(values, mask, *, periodic: bool) -> np.ndarray:
    """The two-point function of real ``values`` over a validity mask as a map over the lag vector:
    Σₓ f(x) f(x + r) M(x) M(x + r) / Σₓ M(x) M(x + r), the mean product over the valid pairs at that
    lag, in the two estimators of :func:`s2_lag_map`, which is this map of an indicator."""
    v = np.where(mask, values, 0.0).astype(np.float64)
    valid = np.asarray(mask, dtype=np.float64)
    shape = v.shape if periodic else (2 * v.shape[0], 2 * v.shape[1])
    num, den = _autocorrelation(v, shape), np.rint(_autocorrelation(valid, shape))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.5, num / den, np.nan)


def radial_cuts(lag_map, r_max: int, *, directions: int = 2) -> dict:
    """Ring averages and direction cuts of a lag map whose indices above half its size are negative
    lags. ``iso[k]`` is the mean over the ring k − ½ ≤ |r| < k + ½ of the finite values and
    ``r_ring[k]`` the mean |r| of those lags, the radius the average belongs to (1.21 at k = 1, where
    the ring holds the four axial lags and the four diagonals); ``cuts`` maps an angle in degrees
    from +x (columns) towards +y (rows) to the map read at the nearest pixel along that ray, for the
    axes (``directions`` 2: 0 and 90) or eight directions 22.5° apart."""
    r = np.arange(r_max + 1)
    signed = np.r_[0:r_max + 1, -r_max:0]
    window = lag_map[np.ix_(signed, signed)]
    radius = np.hypot(signed[:, None], signed[None, :])
    ring = np.rint(radius).astype(np.int64)
    sel = np.isfinite(window) & (ring <= r_max)
    with np.errstate(invalid="ignore", divide="ignore"):
        count = np.bincount(ring[sel], minlength=r_max + 1)[:r_max + 1]
        iso = np.bincount(ring[sel], weights=window[sel], minlength=r_max + 1)[:r_max + 1] / count
        r_ring = np.bincount(ring[sel], weights=radius[sel], minlength=r_max + 1)[:r_max + 1] / count
    angles = (0.0, 90.0) if directions == 2 else tuple(22.5 * k for k in range(8))
    side = signed.size
    cuts = {}
    for angle in angles:
        th = math.radians(angle)
        dy = np.rint(r * math.sin(th)).astype(np.int64) % side
        dx = np.rint(r * math.cos(th)).astype(np.int64) % side
        cuts[angle] = window[dy, dx]
    return {"r": r, "r_ring": r_ring, "iso": iso, "cuts": cuts}


def autocovariance(s2_iso, phi: float, r) -> dict:
    """The autocovariance χ(r) = S₂(r) − φ² over the lags ``r`` of ``s2_iso`` and its lengths
    (Torquato ch. 2): ``xi_e`` the first lag where χ/χ(0) < 1/e (NaN when it never does), ``xi_int``
    the integral length ∫ χ/χ(0) dr by the trapezoid rule up to the first lag where it is no longer
    positive, and ``specific_surface`` from the slope at the origin, S₂′(0) = −s/π in two dimensions,
    read as the forward difference between the first two lags."""
    chi = np.asarray(s2_iso, dtype=np.float64) - phi ** 2
    r = np.asarray(r, dtype=np.float64)
    c = chi / chi[0]
    below = np.flatnonzero(c < math.exp(-1))
    stop = np.flatnonzero(~(c > 0))
    k = int(stop[0]) if stop.size else c.size
    return {"chi": chi,
            "xi_e": float(r[below[0]]) if below.size else float("nan"),
            "xi_int": float(np.trapezoid(c[:k], r[:k])) if k > 1 else 0.0,
            "specific_surface": float(-math.pi * (chi[1] - chi[0]) / (r[1] - r[0]))}


# --- chords and the lineal path -----------------------------------------------------------------------------

def _int_labels(labels, mask):
    return np.where(mask, labels, -1).astype(np.int64)


def runs(labels, mask, phase: int) -> dict:
    """The maximal runs of ``phase`` along x (rows) and y (columns): ``{"x": (lengths, bounded),
    "y": ...}`` with ``bounded`` true where both ends meet a finite pixel of another phase, false for
    a run touching the border or an invalid pixel."""
    lab = _int_labels(labels, mask)
    kernel = kernels()["runs"]
    out = {}
    for name, a in (("x", lab), ("y", np.ascontiguousarray(lab.T))):
        capacity = a.shape[0] * (a.shape[1] // 2 + 1)
        length = np.empty(capacity, np.int64)
        bounded = np.empty(capacity, np.bool_)
        n = kernel(a, phase, length, bounded)
        out[name] = (length[:n].copy(), bounded[:n].copy())
    return out


def runs_numpy(labels, mask, phase: int) -> dict:
    """The numpy twin of :func:`runs`."""
    lab = _int_labels(labels, mask)
    out = {}
    for name, a in (("x", lab), ("y", lab.T)):
        v = np.pad(a, ((0, 0), (1, 1)), constant_values=-2)
        d = np.diff((v == phase).astype(np.int8), axis=1)
        si, sj = np.nonzero(d == 1)
        ei, ej = np.nonzero(d == -1)
        out[name] = (ej - sj, (v[si, sj] >= 0) & (v[ei, ej + 1] >= 0))
    return out


def chords(labels, mask, phase: int) -> dict:
    """The chord lengths of ``phase`` along x and y (Torquato ch. 2, the chord-length density): the
    runs bounded on both ends by another finite phase; a run touching the border or an invalid pixel
    has no length and is dropped."""
    return {d: lengths[bounded] for d, (lengths, bounded) in runs(labels, mask, phase).items()}


def chords_numpy(labels, mask, phase: int) -> dict:
    """The numpy twin of :func:`chords`."""
    return {d: lengths[bounded] for d, (lengths, bounded) in runs_numpy(labels, mask, phase).items()}


def lineal_path(lengths, valid_lengths, z_max: int):
    """The lineal path L(z), the probability that a segment of length z along the direction lies
    wholly in the phase (Torquato ch. 2): over the phase's runs ℓ (bounded or not) and the runs m of
    valid pixels, L(z) = Σ max(ℓ − z, 0) / Σ max(m − z, 0), the segments inside the phase over the
    segments inside the valid region, for z = 0 … z_max."""
    z = np.arange(z_max + 1)

    def segments(ell):
        n = np.bincount(np.asarray(ell, dtype=np.int64), minlength=z_max + 2)
        k = np.arange(n.size)
        return (n[None, :] * np.maximum(k[None, :] - z[:, None], 0)).sum(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        return z, segments(lengths) / segments(valid_lengths)


# --- Monte Carlo pairs and triangles ----------------------------------------------------------------------

def _anchors(rng, valid_flat, nx, pairs):
    y, x = np.divmod(valid_flat[rng.integers(0, valid_flat.size, pairs)], nx)
    return y.astype(np.int64), x.astype(np.int64)


def _vertex(y0, x0, r, th):
    return (np.rint(y0 + r * np.sin(th)).astype(np.int64), np.rint(x0 + r * np.cos(th)).astype(np.int64))


def clusters(inside, *, periodic: bool):
    """The 8-connected clusters of a boolean image, labelled 1 … n, and n. The boundary rule is part of what a
    cluster is (Torquato §12.4.4). Aperiodic, the free boundary of Lee and Torquato: a cluster is what the image
    holds of it. Periodic: the image is a torus, and the clusters that touch across a seam are one cluster."""
    if not periodic:
        from scipy import ndimage

        return ndimage.label(inside, structure=np.ones((3, 3), bool))
    from dynamix.core.mz_edges import _torus_components

    rows, cols = np.nonzero(inside)
    lab = np.zeros(np.shape(inside), np.int32)
    lab[rows, cols] = _torus_components(rows, cols, lab.shape) + 1
    return lab, int(lab.max())


def wraps(cluster) -> bool:
    """Whether a cluster of the torus meets its own periodic image, the torus's sample-spanning. On the torus
    doubled along both axes a cluster that goes around neither axis has four separate copies; one that goes
    around has fewer, since a ring that closes once is cut open by no doubling."""
    return clusters(np.tile(np.asarray(cluster, bool), (2, 2)), periodic=True)[1] < 4


def cluster_function(labels, mask, phase: int, lags, *, pairs: int, seed: int, periodic: bool, progress=None):
    """The two-point cluster function C₂(r), the probability that two points a distance r apart lie
    in the same cluster of the phase (Torquato ch. 2), the clusters by 8-connectivity under the boundary
    rule of :func:`clusters`, by Monte Carlo over ``pairs`` valid anchors and uniform directions per lag,
    the end pixel rounded; a draw counts when its end is a valid pixel (periodic: after the wrap). Returns
    ``(C2, inventory)`` with the cluster count, the largest's share of the valid pixels, whether it spans
    (aperiodic: the field between two opposite edges; periodic, ``torus``: it meets its own image), and the
    sizes. ``progress`` is told the share of the lags done."""
    if progress is not None:
        progress(0.0)
    mask = np.asarray(mask, bool)
    lab, n = clusters(mask & (np.asarray(labels) == phase), periodic=periodic)
    lab = np.where(mask, lab, -1).astype(np.int32)
    sizes = np.bincount(lab[lab > 0])[1:]
    rng = np.random.default_rng(seed)
    valid_flat = np.flatnonzero(mask)
    kernel = kernels()["same_cluster"]
    c2 = np.empty(len(lags))
    for i, r in enumerate(lags):
        if progress is not None and i:
            progress(i / len(lags))
        y0, x0 = _anchors(rng, valid_flat, lab.shape[1], pairs)
        y1, x1 = _vertex(y0, x0, r, rng.uniform(0.0, 2 * np.pi, pairs))
        hits, trials = kernel(lab, y0, x0, y1, x1, periodic)
        c2[i] = hits / trials if trials else np.nan
    spans = False
    if sizes.size:
        big = lab == int(np.argmax(sizes)) + 1
        rows, cols = big.any(axis=1), big.any(axis=0)
        spans = wraps(big) if periodic else bool((rows[0] and rows[-1]) or (cols[0] and cols[-1]))
    inventory = {"clusters": int(n), "largest_frac": float(sizes.max() / max(valid_flat.size, 1)) if sizes.size else 0.0,
                 "spans": spans, "torus": bool(periodic), "sizes": sizes}
    return c2, inventory


def same_cluster_numpy(lab, y0, x0, y1, x1, periodic: bool):
    """The numpy twin of the ``same_cluster`` kernel."""
    ny, nx = lab.shape
    if periodic:
        y1, x1, inside = y1 % ny, x1 % nx, np.ones(y1.shape, bool)
    else:
        inside = (y1 >= 0) & (y1 < ny) & (x1 >= 0) & (x1 < nx)
    b = np.full(y1.shape, -1, lab.dtype)
    b[inside] = lab[y1[inside], x1[inside]]
    a = lab[y0, x0]
    return int(np.count_nonzero((a > 0) & (a == b))), int(np.count_nonzero((a >= 0) & (b >= 0)))


def three_point_numpy(ind, y0, x0, y1, x1, y2, x2, periodic: bool):
    """The numpy twin of the ``three_point`` kernel."""
    ny, nx = ind.shape

    def read(y, x):
        if periodic:
            return ind[y % ny, x % nx]
        inside = (y >= 0) & (y < ny) & (x >= 0) & (x < nx)
        v = np.full(y.shape, -1, ind.dtype)
        v[inside] = ind[y[inside], x[inside]]
        return v

    a, b, c = ind[y0, x0], read(y1, x1), read(y2, x2)
    valid = (a >= 0) & (b >= 0) & (c >= 0)
    return int(np.count_nonzero(valid & (a == 1) & (b == 1) & (c == 1))), int(np.count_nonzero(valid))


def _indicator(labels, mask, phase):
    return np.where(mask, np.asarray(labels) == phase, -1).astype(np.int8)


def _triangles(rng, valid_flat, nx, shape, r, pairs):
    y0, x0 = _anchors(rng, valid_flat, nx, pairs)
    th = rng.uniform(0.0, 2 * np.pi, pairs)
    y1, x1 = _vertex(y0, x0, r, th)
    if shape == "equilateral":
        y2, x2 = _vertex(y0, x0, r, th + np.pi / 3)
    elif shape == "right_isosceles":
        y2, x2 = _vertex(y0, x0, r, th + np.pi / 2)
    elif shape == "collinear":
        y2, x2 = _vertex(y0, x0, 2 * r, th)
    else:
        raise ValueError(f"unknown triangle shape {shape!r}; one of {SHAPES}")
    return y0, x0, y1, x1, y2, x2


def _s3(ind, shape, lags, *, pairs, seed, periodic, progress=None):
    rng = np.random.default_rng(seed)
    valid_flat = np.flatnonzero(ind >= 0)
    kernel = kernels()["three_point"]
    s3 = np.empty(len(lags))
    for i, r in enumerate(lags):
        if progress is not None:
            progress(i / len(lags))
        hits, trials = kernel(ind, *_triangles(rng, valid_flat, ind.shape[1], shape, r, pairs), periodic)
        s3[i] = hits / trials if trials else np.nan
    return s3


def three_point(labels, mask, phase: int, shape: str, lags, *, pairs: int, seed: int, periodic: bool) -> np.ndarray:
    """The three-point probability function S₃ of the phase on a triangle family at each scale r
    (Torquato ch. 2): the fraction of Monte Carlo triangles, anchored at a valid pixel with a uniform
    orientation and the vertices rounded to pixels, whose three vertices lie in the phase, among the
    triangles whose vertices are all valid pixels. ``shape``: ``equilateral`` (sides r),
    ``right_isosceles`` (legs r at the anchor), ``collinear`` (the points at 0, r and 2r on a line)."""
    if shape not in SHAPES:
        raise ValueError(f"unknown triangle shape {shape!r}; one of {SHAPES}")
    return _s3(_indicator(labels, mask, phase), shape, lags, pairs=pairs, seed=seed, periodic=periodic)


# --- the whole result ----------------------------------------------------------------------------------------

def validate_labels(labels) -> int:
    """The phase count k of a label field whose finite values are integers 0 … k − 1 with at least
    two phases present; otherwise ``ValueError`` asking to binarize first."""
    v = labels[np.isfinite(labels)]
    if v.size == 0 or not np.all(v == np.rint(v)) or v.min() < 0 or np.unique(v).size < 2:
        raise ValueError(REFUSAL)
    return int(v.max()) + 1


def _lags(r_max):
    return np.unique(np.concatenate(([0], np.rint(np.geomspace(1, r_max, 24)))).astype(np.int64))


# What a stage costs, in seconds where it was measured: an estimator's pair of transforms and a pass
# of the runs per pixel, the clusters' labelling per pixel, a Monte Carlo draw of a pair and of a
# triangle. A run's progress uses their ratios alone.
_COST = {"periodic": 1.7e-8, "aperiodic": 7.5e-8, "runs": 7.3e-9, "label": 1.1e-8, "pair": 3.3e-8, "triangle": 6e-8}


def _stages(progress, costs: dict):
    """``at(stage, part=0.0)`` for a run whose stages are the keys of ``costs`` in the order they
    run, each with its expected cost: ``progress`` is told the stage and the share of the run's cost
    behind it, ``part`` of the stage itself included. Without ``progress`` nothing is told."""
    if progress is None:
        return lambda stage, part=0.0: None
    names, total = list(costs), sum(costs.values())

    def at(stage, part=0.0):
        behind = sum(costs[name] for name in names[:names.index(stage)])
        progress(stage, (behind + part * costs[stage]) / total)

    return at


def npoint_statistics(labels, *, phase=1, boundary="aperiodic", r_max=256, directions=2, chords=True, clusters=True,
                      three_point="equilateral", pairs=200_000, seed=0, quantum=1.0, progress=None) -> dict:
    """Every statistic of a label field for the device: ``phi`` per phase over the valid pixels; ``S2``
    per estimator (``periodic``, ``aperiodic``, both under ``boundary="both"``), each the ring averages
    and direction cuts with the autocovariance's keys; ``chords`` per phase and direction (the lengths
    in units of ``quantum``, their mean and count) and ``lineal`` per phase and direction, (z, L) up to
    min(r_max, 512); ``C2`` with the clusters' inventory; ``S3`` per triangle shape; ``warnings``. The
    Monte Carlo statistics wrap only under ``boundary="periodic"``. ``r_max`` is capped at half the
    shorter side. ``progress(stage, share)`` is told each stage as it starts, and a Monte Carlo stage
    at every lag, with the share of the run's expected cost behind it."""
    labels = np.asarray(labels, dtype=np.float64)
    k = validate_labels(labels)
    if not 0 <= phase < k:
        raise ValueError(f"phase {phase}: the field holds the phases 0 … {k - 1}")
    mask = np.isfinite(labels)
    lab = _int_labels(labels, mask)
    side = min(lab.shape)
    r_max = int(min(r_max, side // 2))
    n_valid = int(mask.sum())
    phi = {p: float(np.count_nonzero(lab == p) / n_valid) for p in range(k)}
    warnings = [f"phase {p} covers {100 * f:.2f} % of the valid area" for p, f in phi.items() if f < 0.01]
    out = {"phase": phase, "phases": k, "r_max": r_max, "phi": phi, "S2": {}, "warnings": warnings}
    estimators = ("periodic", "aperiodic") if boundary == "both" else (boundary,)
    shapes = () if three_point == "off" else SHAPES if three_point == "all" else (three_point,)
    lags = _lags(r_max)
    draws = len(lags) * pairs
    at = _stages(progress, {**{f"S₂ {name}": _COST[name] * lab.size for name in estimators},
                            **({"chords and lineal path": _COST["runs"] * lab.size * (k + 1)} if chords else {}),
                            **({"cluster function": _COST["label"] * lab.size + _COST["pair"] * draws} if clusters else {}),
                            **{f"S₃ {shape}": _COST["triangle"] * draws for shape in shapes}})
    for name in estimators:
        at(f"S₂ {name}")
        cuts = radial_cuts(s2_lag_map(lab == phase, mask, periodic=name == "periodic"), r_max, directions=directions)
        out["S2"][name] = {**cuts, **autocovariance(cuts["iso"], phi[phase], cuts["r_ring"])}
    if "periodic" in estimators and r_max > side // 4:
        warnings.append(f"r_max {r_max} beyond a quarter of the shorter side ({side}) under the periodic estimator")
    if chords:
        at("chords and lineal path")
        z_max = min(r_max, 512)
        valid_runs = {d: lengths for d, (lengths, _) in runs(mask.astype(np.float64), mask, 1).items()}
        out["chords"], out["lineal"] = {}, {}
        for p in range(k):
            out["chords"][p], out["lineal"][p] = {}, {}
            for d, (lengths, bounded) in runs(labels, mask, p).items():
                chord = lengths[bounded] / quantum
                out["chords"][p][d] = {"lengths": chord, "mean": float(chord.mean()) if chord.size else float("nan"),
                                       "count": int(chord.size)}
                if chord.size < 100:
                    warnings.append(f"phase {p}: {chord.size} chords along {d}")
                out["lineal"][p][d] = lineal_path(lengths, valid_runs[d], z_max)
    wrap = boundary == "periodic"
    if clusters:
        c2, inventory = cluster_function(labels, mask, phase, lags, pairs=pairs, seed=seed, periodic=wrap,
                                         progress=lambda part: at("cluster function", part))
        out["C2"] = {"r": lags, "values": c2, **inventory}
    if shapes:
        ind = _indicator(labels, mask, phase)
        out["S3"] = {s: {"r": lags, "values": _s3(ind, s, lags, pairs=pairs, seed=seed, periodic=wrap,
                                                  progress=lambda part, s=s: at(f"S₃ {s}", part))} for s in shapes}
    return out


# --- a field's own values --------------------------------------------------------------------------------------

def three_point_moment_numpy(z, valid, y0, x0, y1, x1, y2, x2, periodic: bool):
    """The numpy twin of the ``three_point_moment`` kernel."""
    ny, nx = z.shape
    if periodic:
        y1, x1, y2, x2 = y1 % ny, x1 % nx, y2 % ny, x2 % nx
        inside = np.ones(y0.shape, dtype=bool)
    else:
        inside = (y1 >= 0) & (y1 < ny) & (x1 >= 0) & (x1 < nx) & (y2 >= 0) & (y2 < ny) & (x2 >= 0) & (x2 < nx)
        y1, x1, y2, x2 = (np.where(inside, a, 0) for a in (y1, x1, y2, x2))
    ok = inside & valid[y0, x0] & valid[y1, x1] & valid[y2, x2]
    return float(np.sum((z[y0, x0] * z[y1, x1] * z[y2, x2])[ok])), int(np.count_nonzero(ok))


def _c3(z, valid, shape, lags, *, pairs, seed, periodic, progress=None):
    rng = np.random.default_rng(seed)
    valid_flat = np.flatnonzero(valid)
    kernel = kernels()["three_point_moment"]
    c3 = np.empty(len(lags))
    for i, r in enumerate(lags):
        if progress is not None:
            progress(i / len(lags))
        total, trials = kernel(z, valid, *_triangles(rng, valid_flat, z.shape[1], shape, r, pairs), periodic)
        c3[i] = total / trials if trials else np.nan
    return c3


def value_statistics(values, *, boundary="aperiodic", r_max=256, directions=2, three_point="equilateral",
                     pairs=200_000, seed=0, progress=None) -> dict:
    """The statistics of a field's own values, any real numbers, NaN invalid, read through the
    estimators of the label field. With z = (f − mean) / standard deviation over the valid pixels:
    ``S2`` per estimator holds the correlation ρ(r) = ⟨z(x) z(x + r)⟩, its ring averages, direction
    cuts and the lengths of :func:`autocovariance` (``chi`` is ρ itself, the mean being out; no
    specific surface, a set's); ``S3`` per triangle shape holds the third moment ⟨z z z⟩ by Monte
    Carlo, the connected three-point function, which tends to the skewness as the triangle closes and
    is zero for a Gaussian field. On a two-phase label field ρ is χ/χ(0). ``r_max`` is capped at half
    the shorter side; the Monte Carlo wraps only under ``boundary="periodic"``. ``progress`` is told
    the stages as :func:`npoint_statistics` tells them."""
    values = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(values)
    if int(mask.sum()) < 2:
        raise ValueError("no finite values to correlate")
    mean, std = float(values[mask].mean()), float(values[mask].std())
    if not std > 0:
        raise ValueError("a constant field has no correlation function")
    z = np.where(mask, (values - mean) / std, 0.0)
    side = min(values.shape)
    r_max = int(min(r_max, side // 2))
    warnings = []
    out = {"input": "values", "mean": mean, "std": std, "r_max": r_max, "S2": {}, "warnings": warnings}
    estimators = ("periodic", "aperiodic") if boundary == "both" else (boundary,)
    shapes = () if three_point == "off" else SHAPES if three_point == "all" else (three_point,)
    lags = _lags(r_max)
    at = _stages(progress, {**{f"ρ {name}": _COST[name] * z.size for name in estimators},
                            **{f"C₃ {shape}": _COST["triangle"] * len(lags) * pairs for shape in shapes}})
    for name in estimators:
        at(f"ρ {name}")
        cuts = radial_cuts(two_point_lag_map(z, mask, periodic=name == "periodic"), r_max, directions=directions)
        lengths = autocovariance(cuts["iso"], 0.0, cuts["r_ring"])
        del lengths["specific_surface"]
        out["S2"][name] = {**cuts, **lengths}
    if "periodic" in estimators and r_max > side // 4:
        warnings.append(f"r_max {r_max} beyond a quarter of the shorter side ({side}) under the periodic estimator")
    if shapes:
        out["S3"] = {s: {"r": lags, "values": _c3(z, mask, s, lags, pairs=pairs, seed=seed, periodic=boundary == "periodic",
                                                  progress=lambda part, s=s: at(f"C₃ {s}", part))} for s in shapes}
    return out


# --- the Boolean model, the tests' oracle (Torquato ch. 3) ---------------------------------------------------

def boolean_model(shape, a: float, rho: float, seed: int) -> np.ndarray:
    """A realisation of fully penetrable discs of radius ``a`` px at intensity ``rho`` per px² on the
    periodic grid ``shape``: phase 1 where a disc covers the pixel's centre, phase 0 the void. The
    count of discs is fixed at round(rho · area) (the binomial model), under which the Poisson closed
    forms below hold to O(rho A²/area), about 1e-4 at the tests' sizes."""
    rng = np.random.default_rng(seed)
    n = round(rho * shape[0] * shape[1])
    cover = np.zeros(tuple(shape), np.bool_)
    kernels()["stamp_discs"](cover, rng.uniform(0, shape[0], n), rng.uniform(0, shape[1], n), float(a))
    return cover.astype(np.float64)


def union_area_two_discs(r, a: float):
    """The union area of two discs of radius a at distance r: 2πa² − 2a² arccos(r/2a) + (r/2) √(4a² − r²)
    for r < 2a, else 2πa²."""
    r = np.asarray(r, dtype=np.float64)
    inside = np.clip(r / (2 * a), 0.0, 1.0)
    return 2 * np.pi * a * a - 2 * a * a * np.arccos(inside) + 0.5 * r * np.sqrt(np.maximum(4 * a * a - r * r, 0.0))


def boolean_s2_void(r, a: float, rho: float):
    """The void phase's S₂(r) = exp(−rho A₂(r)), A₂ the union area of two discs of radius a at distance r
    (:func:`union_area_two_discs`)."""
    return np.exp(-rho * union_area_two_discs(r, a))


def boolean_lineal_void(z, a: float, rho: float):
    """The void phase's lineal path L(z) = exp(−rho (πa² + 2az)), the area swept by a disc moved along
    a segment of length z."""
    return np.exp(-rho * (np.pi * a * a + 2 * a * np.asarray(z, dtype=np.float64)))


def union_area_of_discs(centres, a: float, n: int = 200_001) -> float:
    """The area of the union of discs of radius ``a`` at ``centres`` (rows of (y, x)), by the trapezoid
    rule over x of the exact union length of the discs' cross-sections."""
    cy, cx = np.asarray(centres, dtype=np.float64).T
    x = np.linspace(cx.min() - a, cx.max() + a, n)
    half = np.sqrt(np.maximum(a * a - (x[None, :] - cx[:, None]) ** 2, 0.0))
    lo, hi = cy[:, None] - half, cy[:, None] + half
    order = np.argsort(lo, axis=0)
    lo, hi = np.take_along_axis(lo, order, 0), np.take_along_axis(hi, order, 0)
    length = hi[0] - lo[0]
    end = hi[0]
    for k in range(1, lo.shape[0]):
        length = length + np.maximum(hi[k] - np.maximum(lo[k], end), 0.0)
        end = np.maximum(end, hi[k])
    return float(np.trapezoid(length, x))


def boolean_s3_void_equilateral(r, a: float, rho: float):
    """The void phase's S₃ on an equilateral triangle of side r: exp(−rho A₃(r)), A₃ the union area
    of three discs of radius a centred on the triangle's vertices (:func:`union_area_of_discs`)."""
    r = np.atleast_1d(np.asarray(r, dtype=np.float64))
    area = np.array([union_area_of_discs([[0.0, 0.0], [0.0, s], [s * np.sqrt(3) / 2, s / 2]], a) for s in r])
    return np.exp(-rho * area)
