# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Realizations of a medium with prescribed lower-order statistics, after Torquato, Random
Heterogeneous Materials (Springer 2002), §12.6 and §8.2: null models for a measured map and the
ensemble over which a prediction is tested on statistics held out of the construction.

- :func:`anneal`: Yeong and Torquato's stochastic optimization (12.14)–(12.16) on a periodic binary
  image. The energy is the squared mismatch of the two-point function along rows and columns to a
  target, with the lineal path of the marked phase as an optional second term; a move swaps a pixel
  of each phase (the fraction is kept) and is accepted by the Metropolis rule at a temperature
  lowered geometrically. A swap changes the pair counts at each lag by the four neighbours at that
  lag and the run-length histograms of one row and one column, so a trial costs the number of lags.
- :func:`gaussian_level_cut`: the level cut of a Gaussian field whose correlation is the inverse of
  (8.63) on the target S₂: a realization with the target's two-point function and Gaussian
  higher-order structure, in one transform.
- :func:`phase_randomized`: a continuous field with the amplitude spectrum of the input and
  independent phases, the two-point surrogate of a continuous field.

The swap loop is a numba kernel built on first use by :func:`kernels`; :func:`directional_s2` and
:func:`directional_lineal` are its numpy oracles. Every FFT runs through
:mod:`dynamix.core.fft_policy` at 64 bits.
"""
from __future__ import annotations

import math

import numpy as np

from dynamix.core import fft_policy
from dynamix.core.microstructure import gaussian_cut_correlation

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
    def pair_delta(img, i, j, sign, dx, dy):
        """Add ``sign`` times the pairs pixel (i, j) forms at each lag along its row and its column."""
        ny, nx = img.shape
        for r in range(1, dx.shape[0]):
            dx[r] += sign * (img[i, (j + r) % nx] + img[i, (j - r) % nx])
            dy[r] += sign * (img[(i + r) % ny, j] + img[(i - r) % ny, j])

    @njit(cache=True)
    def arms(img, i, j, axis):
        """The lengths of the runs of ones on either side of pixel (i, j) along ``axis`` (0 the row),
        on the torus, the pixel itself left out; together at most the line's length less one."""
        ny, nx = img.shape
        n = nx if axis == 0 else ny
        a = 0
        while a < n - 1:
            ii, jj = (i, (j - a - 1) % nx) if axis == 0 else ((i - a - 1) % ny, j)
            if img[ii, jj] == 0:
                break
            a += 1
        b = 0
        while a + b < n - 1:
            ii, jj = (i, (j + b + 1) % nx) if axis == 0 else ((i + b + 1) % ny, j)
            if img[ii, jj] == 0:
                break
            b += 1
        return a, b

    @njit(cache=True)
    def lineal_delta(a, b, n, sign, d):
        """Add to the segment counts d[z] the change when a pixel joins (``sign`` +1) or splits (−1)
        runs of lengths a and b on a line of ``n`` pixels: a run of length ℓ holds max(ℓ − z, 0)
        segments of length z, and the run that closes the whole line on the torus holds one from each
        of its n pixels at every z."""
        whole = a + b + 1
        for z in range(d.shape[0]):
            v = (n if whole == n else max(whole - z, 0)) - max(a - z, 0) - max(b - z, 0)
            d[z] += sign * v

    @njit(cache=True)
    def anneal(img, target_s2, target_l, weight_l, trials, t0, cool, block, seed, trace):
        """Swap pixels of ``img`` (0/1, periodic) toward the targets; returns the final energy and the
        accepted count. ``target_s2[r]`` is the two-point value at lag r along either axis (index 0
        unused), ``target_l[z]`` the lineal path (used when ``weight_l`` > 0). The temperature starts
        at ``t0`` and is multiplied by ``cool`` every ``block`` trials; ``trace`` receives the energy
        at each cooling step."""
        np.random.seed(seed)
        ny, nx = img.shape
        size = ny * nx
        nr, nz = target_s2.shape[0], target_l.shape[0]
        cx, cy = np.zeros(nr), np.zeros(nr)
        for i in range(ny):
            for j in range(nx):
                if img[i, j]:
                    for r in range(1, nr):
                        cx[r] += img[i, (j + r) % nx]
                        cy[r] += img[(i + r) % ny, j]
        lx, ly = np.zeros(nz), np.zeros(nz)
        if weight_l > 0:
            for i in range(ny):
                for j in range(nx):
                    if img[i, j]:
                        if img[i, (j - 1) % nx] == 0:
                            a, b = arms(img, i, j, 0)
                            for z in range(nz):
                                lx[z] += max(b + 1 - z, 0)
                        if img[(i - 1) % ny, j] == 0:
                            a, b = arms(img, i, j, 1)
                            for z in range(nz):
                                ly[z] += max(b + 1 - z, 0)
            for i in range(ny):                          # a line of ones has no start: n at every z
                if img[i].sum() == nx:
                    lx += nx
            for j in range(nx):
                if img[:, j].sum() == ny:
                    ly += ny

        def energy(cx, cy, lx, ly):
            e = 0.0
            for r in range(1, nr):
                e += (cx[r] / size - target_s2[r]) ** 2 + (cy[r] / size - target_s2[r]) ** 2
            if weight_l > 0:
                for z in range(nz):
                    e += weight_l * ((lx[z] / size - target_l[z]) ** 2 + (ly[z] / size - target_l[z]) ** 2)
            return e

        e = energy(cx, cy, lx, ly)
        dx, dy = np.zeros(nr), np.zeros(nr)
        dlx, dly = np.zeros(nz), np.zeros(nz)
        temp = t0
        accepted = 0
        step = 0
        for trial in range(trials):
            if trial % block == 0:
                if step < trace.shape[0]:
                    trace[step] = e
                step += 1
                if trial:
                    temp *= cool
            while True:
                i1, j1 = np.random.randint(ny), np.random.randint(nx)
                if img[i1, j1] == 1:
                    break
            while True:
                i0, j0 = np.random.randint(ny), np.random.randint(nx)
                if img[i0, j0] == 0:
                    break
            dx[:] = 0.0
            dy[:] = 0.0
            dlx[:] = 0.0
            dly[:] = 0.0
            pair_delta(img, i1, j1, -1.0, dx, dy)
            if weight_l > 0:
                a, b = arms(img, i1, j1, 0)
                lineal_delta(a, b, nx, -1.0, dlx)
                a, b = arms(img, i1, j1, 1)
                lineal_delta(a, b, ny, -1.0, dly)
            img[i1, j1] = 0
            pair_delta(img, i0, j0, 1.0, dx, dy)
            if weight_l > 0:
                a, b = arms(img, i0, j0, 0)
                lineal_delta(a, b, nx, 1.0, dlx)
                a, b = arms(img, i0, j0, 1)
                lineal_delta(a, b, ny, 1.0, dly)
            img[i0, j0] = 1
            e_new = energy(cx + dx, cy + dy, lx + dlx, ly + dly)
            if e_new <= e or np.random.random() < math.exp(-(e_new - e) / temp):
                cx += dx
                cy += dy
                lx += dlx
                ly += dly
                e = e_new
                accepted += 1
            else:
                img[i0, j0] = 0
                img[i1, j1] = 1
        return e, accepted

    return {"anneal": anneal, "arms": arms}


# --- the numpy oracles and the targets ----------------------------------------------------------------------

def directional_s2(img, r_max: int) -> dict:
    """S₂ of the ones of a periodic binary image along rows (``x``) and columns (``y``) at lags
    0 … r_max, by rolling."""
    a = np.asarray(img, dtype=np.float64)
    return {"x": np.array([np.mean(a * np.roll(a, -r, 1)) for r in range(r_max + 1)]),
            "y": np.array([np.mean(a * np.roll(a, -r, 0)) for r in range(r_max + 1)])}


def directional_lineal(img, z_max: int) -> dict:
    """The lineal path of the ones of a periodic binary image along rows and columns at z = 0 … z_max:
    the fraction of positions from which a segment of z + 1 pixels lies in the phase."""
    a = np.asarray(img, bool)
    out = {}
    for name, axis in (("x", 1), ("y", 0)):
        inside = a.copy()
        values = [inside.mean()]
        for z in range(1, z_max + 1):
            inside = inside & np.roll(a, -z, axis)
            values.append(inside.mean())
        out[name] = np.array(values)
    return out


def targets(img, r_max: int, z_max: int = 0) -> dict:
    """The annealer's targets from a binary image treated as periodic: the mean over the two axes of
    its S₂ at lags 0 … r_max and, with ``z_max``, of its lineal path."""
    s2 = directional_s2(img, r_max)
    out = {"s2": 0.5 * (s2["x"] + s2["y"]), "phi": float(np.mean(img))}
    if z_max:
        lin = directional_lineal(img, z_max)
        out["lineal"] = 0.5 * (lin["x"] + lin["y"])
    return out


def anneal(target_s2, phi: float, shape, *, target_lineal=None, weight_lineal: float = 1.0, sweeps: float = 40.0,
           cool: float = 0.9, temperature: float | None = None, seed: int = 0, start=None) -> dict:
    """A periodic binary image of ``shape`` whose marked phase has fraction ``phi`` and the two-point
    function ``target_s2`` (lags 0 … R along the axes) and, when given, the lineal path
    ``target_lineal``, by Yeong and Torquato's annealing. ``sweeps`` trials per pixel in all; the
    temperature starts where a typical uphill move from the start is accepted half the time and is
    multiplied by ``cool`` every tenth of a sweep; ``temperature`` sets the starting value instead (a
    small one refines a ``start`` image, which replaces the random initial image, without melting it).
    Returns the ``image``, the final ``energy``, the ``trace`` of the energy and the acceptance rate."""
    ny, nx = shape
    rng = np.random.default_rng(seed)
    if start is None:
        img = np.zeros(ny * nx, np.int8)
        img[rng.choice(ny * nx, int(round(phi * ny * nx)), replace=False)] = 1
        img = img.reshape(ny, nx)
    else:
        img = np.ascontiguousarray(start, dtype=np.int8).copy()
    marked = int(img.sum())
    if not 0 < marked < ny * nx:                         # a swap takes a pixel of each phase
        raise ValueError(f"the annealing needs both phases on its canvas: {marked} of its {ny * nx} pixels "
                         f"({ny} × {nx}) are marked at the fraction {float(phi):.4g}")
    t_s2 = np.ascontiguousarray(target_s2, dtype=np.float64)
    use_l = target_lineal is not None
    t_l = np.ascontiguousarray(target_lineal if use_l else np.zeros(1), dtype=np.float64)
    weight = float(weight_lineal) if use_l else 0.0
    kernel = kernels()["anneal"]
    block = max(ny * nx // 10, 1)
    if temperature is None:                              # a short hot run sizes the energy's steps
        probe, trace = img.copy(), np.zeros(4)
        e0, _ = kernel(probe, t_s2, t_l, weight, 0, 1.0, 1.0, block, seed, trace)
        e1, _ = kernel(probe, t_s2, t_l, weight, 2000, 1e30, 1.0, block, seed, trace)
        t0 = max(abs(e1 - e0) / 2000.0, 1e-18) / math.log(2.0) * 10.0
    else:
        t0 = float(temperature)
    trials = int(sweeps * ny * nx)
    trace = np.zeros(trials // block + 1)
    energy, accepted = kernel(img, t_s2, t_l, weight, trials, t0, cool, block, seed, trace)
    return {"image": img.astype(bool), "energy": float(energy), "trace": trace, "acceptance": accepted / max(trials, 1),
            "t0": t0}


# --- one-transform constructions -----------------------------------------------------------------------------

def _radial_map(values, shape):
    """A function of the lag's length given at integer lags, laid on the torus's lag grid by linear
    interpolation, zero beyond its last lag."""
    ny, nx = shape
    y = np.fft.fftfreq(ny, 1.0 / ny)[:, None]
    x = np.fft.fftfreq(nx, 1.0 / nx)[None, :]
    return np.interp(np.hypot(y, x), np.arange(len(values)), values, right=0.0)


def gaussian_level_cut(target_s2, phi: float, shape, *, seed: int = 0) -> dict:
    """The level cut of a Gaussian field that reproduces an isotropic target: ``target_s2`` at integer
    lags 0 … R gives the field correlation G(r) by the inverse of (8.63), tapered to zero at R; its
    transform, negative values set to zero, is the spectrum of the field; the cut is at the quantile
    that gives ``phi``. Returns the boolean ``image``, the ``field`` and ``clipped``, the share of the
    spectrum's weight that was negative (zero for a target a Gaussian cut can realize)."""
    g = gaussian_cut_correlation(np.asarray(target_s2, dtype=np.float64), phi)
    g = g * np.cos(0.5 * math.pi * np.arange(g.size) / (g.size - 1)) ** 2
    g[0] = 1.0
    fft = fft_policy.double()
    spectrum = np.asarray(fft.rfft2(_radial_map(g, shape))).real
    clipped = float(-spectrum[spectrum < 0].sum() / np.abs(spectrum).sum())
    amplitude = np.sqrt(np.maximum(spectrum, 0.0))
    noise = np.random.default_rng(seed).standard_normal(shape)
    field = np.asarray(fft.irfft2(amplitude * fft.rfft2(noise), s=tuple(shape)))
    return {"image": field > np.quantile(field, 1.0 - phi), "field": field, "clipped": clipped}


def phase_randomized(field, *, seed: int = 0) -> np.ndarray:
    """A periodic field with the amplitude spectrum (so the autocovariance) of ``field`` and the
    phases of an independent white noise: every statistic beyond two points is that of a Gaussian
    field with this spectrum, apart from the mean, which is kept."""
    f = np.asarray(field, dtype=np.float64)
    fft = fft_policy.double()
    spec = np.asarray(fft.rfft2(f))
    noise = np.asarray(fft.rfft2(np.random.default_rng(seed).standard_normal(f.shape)))
    phase = noise / np.maximum(np.abs(noise), 1e-300)
    phase[0, 0] = np.sign(spec[0, 0].real) or 1.0
    out = np.abs(spec) * phase
    out[0, 0] = spec[0, 0]
    return np.asarray(fft.irfft2(out, s=f.shape))
