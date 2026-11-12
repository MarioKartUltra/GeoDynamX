# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Effective properties of a two-phase or continuous map, after Torquato, Random Heterogeneous
Materials (Springer 2002), Part II: the rigorous bounds a measured microstructure allows, the exact
planar results, and the map's own effective conductivity by direct solution.

Bounds on a class A property (conductivity, dielectric constant, diffusion coefficient) of a
macroscopically isotropic two-phase medium in d dimensions, each needing one more level of
statistics: the arithmetic and harmonic means (the fractions), Hashin and Shtrikman's (21.21),
(21.22) (the fractions, attained by coated spheres), the three-point bounds (21.34), (21.35) with
the parameter ζ₂ of (20.63), and in the plane Milton's four-point bounds (21.43), (21.44), which
need ζ₂ alone there. Hashin and Shtrikman's bounds on the bulk and shear moduli. Dykhne's planar
results: σₑ = √(σ₁σ₂) under phase-inversion symmetry at one half (15.24) and the geometric mean of a
field whose ln σ has an even law (15.36), with Matheron's d-dimensional form (15.38).

ζ₂ of a periodic image comes from one transform pair: with I′ the indicator's fluctuation and h
the dipole field of I′ along a unit vector (ĥ = (k̂k̂ − 1/d)·e Î′), ⟨I′ |h|²⟩ is the operator (20.64)
applied to the three-point function of I′, which gives ζ₂ = φ₂ + d² ⟨I′|h|²⟩ / ((d − 1) φ₁φ₂).

:func:`conductivity` solves the cell problem of chapter 13 on the periodic image: div σ(E + ∇u) = 0
by conjugate gradients on u with spectral derivatives, preconditioned by the homogeneous operator;
σₑ·E is the mean flux. Every FFT runs through :mod:`dynamix.core.fft_policy` at 64 bits.
"""
from __future__ import annotations

import math

import numpy as np

from dynamix.core import fft_policy


def _pair(lo, hi):
    return (lo, hi) if lo <= hi else (hi, lo)


def wiener(c1: float, c2: float, phi2: float) -> tuple[float, float]:
    """The harmonic and arithmetic means (1.3), (1.2): the bounds for any microstructure with the
    given fractions, attained by layers across and along the field."""
    phi1 = 1.0 - phi2
    return 1.0 / (phi1 / c1 + phi2 / c2), phi1 * c1 + phi2 * c2


def _hs(c1, c2, phi2, d, core):
    phi1 = 1.0 - phi2
    return phi1 * c1 + phi2 * c2 - phi1 * phi2 * (c2 - c1) ** 2 / (c1 * phi2 + c2 * phi1 + (d - 1) * core)


def hashin_shtrikman(c1: float, c2: float, phi2: float, d: int = 2) -> tuple[float, float]:
    """Hashin and Shtrikman's bounds on a class A property of an isotropic two-phase medium, (21.21)
    and (21.22): ⟨σ⟩ − φ₁φ₂(σ₂ − σ₁)² / (⟨σ̃⟩ + (d − 1)σᵢ), i the phase on the outside of the coated
    spheres that attain the bound."""
    return _pair(_hs(c1, c2, phi2, d, c1), _hs(c1, c2, phi2, d, c2))


def three_point_bounds(c1: float, c2: float, phi2: float, zeta2: float, d: int = 2) -> tuple[float, float]:
    """The three-point bounds (21.34), (21.35): Hashin and Shtrikman's form with σᵢ replaced by the
    ζ-weighted harmonic and arithmetic means of the phase values, ζ₁ = 1 − ζ₂."""
    zeta1 = 1.0 - zeta2
    return _pair(_hs(c1, c2, phi2, d, 1.0 / (zeta1 / c1 + zeta2 / c2)), _hs(c1, c2, phi2, d, zeta1 * c1 + zeta2 * c2))


def four_point_bounds_2d(c1: float, c2: float, phi2: float, zeta2: float) -> tuple[float, float]:
    """Milton's four-point bounds in the plane, (21.43) and (21.44) with d = 2, where the four-point
    parameters vanish and the bounds need the fractions and ζ₂ alone."""
    if c2 < c1:
        c1, c2, phi2, zeta2 = c2, c1, 1.0 - phi2, 1.0 - zeta2
    phi1, zeta1 = 1.0 - phi2, 1.0 - zeta2
    b21, b12 = (c2 - c1) / (c2 + c1), (c1 - c2) / (c1 + c2)
    lo = c1 * (1 + phi2 * b21 - phi1 * zeta2 * b21 ** 2) / (1 - phi2 * b21 - phi1 * zeta2 * b21 ** 2)
    hi = c2 * (1 + phi1 * b12 - phi2 * zeta1 * b12 ** 2) / (1 - phi1 * b12 - phi2 * zeta1 * b12 ** 2)
    return _pair(lo, hi)


def hashin_shtrikman_elastic(k1: float, g1: float, k2: float, g2: float, phi2: float, d: int = 2) -> dict:
    """Hashin and Shtrikman's bounds on the bulk modulus K and the shear modulus G of an isotropic
    two-phase medium in d dimensions (well-ordered phases, (K₂ − K₁)(G₂ − G₁) ≥ 0): the class A form
    with the core term 2(d − 1)Gᵢ/d for K and Hᵢ = Gᵢ[dKᵢ/2 + (d + 1)(d − 2)Gᵢ/d] / (Kᵢ + 2Gᵢ) for G."""
    phi1 = 1.0 - phi2

    def bound(c1, c2, core):
        return phi1 * c1 + phi2 * c2 - phi1 * phi2 * (c2 - c1) ** 2 / (c1 * phi2 + c2 * phi1 + core)

    def h(k, g):
        return g * (d * k / 2 + (d + 1) * (d - 2) * g / d) / (k + 2 * g)

    return {"K": _pair(bound(k1, k2, 2 * (d - 1) * g1 / d), bound(k1, k2, 2 * (d - 1) * g2 / d)),
            "G": _pair(bound(g1, g2, h(k1, g1)), bound(g1, g2, h(k2, g2)))}


def geometric_mean(sigma) -> float:
    """exp⟨ln σ⟩ over the finite values: the exact effective conductivity of an isotropic planar field
    whose ln σ has an even law (Dykhne, (15.36))."""
    s = np.asarray(sigma, dtype=np.float64)
    return float(np.exp(np.mean(np.log(s[np.isfinite(s)]))))


def matheron(sigma, d: int) -> float:
    """Matheron's form exp⟨ln σ⟩ exp[β²(1/2 − 1/d)], β² the variance of ln σ (15.38): exact for
    d = 1, 2 and ∞ for a log-normal field, an estimate otherwise."""
    ln = np.log(np.asarray(sigma, dtype=np.float64))
    ln = ln[np.isfinite(ln)]
    return float(np.exp(ln.mean() + ln.var() * (0.5 - 1.0 / d)))


def log_asymmetry(sigma) -> float:
    """The skewness of ln σ: zero for the even law under which the geometric mean is exact."""
    ln = np.log(np.asarray(sigma, dtype=np.float64))
    ln = ln[np.isfinite(ln)] - np.mean(ln[np.isfinite(ln)])
    return float(np.mean(ln ** 3) / np.mean(ln ** 2) ** 1.5)


def _wavevectors(shape):
    """ky (ny, 1) and kx (1, nx//2 + 1) for the real transform, the Nyquist rows zeroed so a spectral
    derivative of a real field stays real."""
    ny, nx = shape
    ky = 2 * np.pi * np.fft.fftfreq(ny)[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(nx)[None, :]
    if ny % 2 == 0:
        ky = ky.copy()
        ky[ny // 2] = 0.0
    if nx % 2 == 0:
        kx = kx.copy()
        kx[0, -1] = 0.0
    return ky, kx


def zeta2(indicator) -> float:
    """The three-point parameter ζ₂ of the phase marked by a boolean periodic image, (20.63) with
    d = 2, from the dipole field of the indicator's fluctuation (the module docstring's identity)."""
    ind = np.asarray(indicator, dtype=np.float64)
    phi2 = ind.mean()
    fluct = ind - phi2
    fft = fft_policy.double()
    ky, kx = _wavevectors(ind.shape)
    k2 = ky ** 2 + kx ** 2
    k2[k2 == 0] = 1.0                                   # the mean and the zeroed Nyquist modes carry nothing
    spec = fft.rfft2(fluct)
    hxx = np.asarray(fft.irfft2((kx ** 2 / k2 - 0.5) * spec, s=ind.shape))
    hxy = np.asarray(fft.irfft2((kx * ky / k2) * spec, s=ind.shape))
    t3 = float(np.mean(fluct * (hxx ** 2 + hxy ** 2)))
    return phi2 + 4.0 * t3 / (phi2 * (1.0 - phi2))


def conductivity(sigma, *, tol: float = 1e-8, max_iter: int = 2000) -> dict:
    """The effective conductivity tensor of a positive periodic conductivity map: for the unit mean
    fields along x and y the cell problem div σ(E + ∇u) = 0 by preconditioned conjugate gradients,
    σₑ·E = ⟨σ(E + ∇u)⟩. Returns ``tensor`` (index 0 the x axis, columns; 1 the y axis, rows), its ``isotropic`` value
    √det (the planar invariant of (15.33)), and the iteration counts. The spectral derivatives ring
    at a sharp interface; the tests bound the error at the contrasts used."""
    s = np.asarray(sigma, dtype=np.float64)
    if not np.all(np.isfinite(s)) or s.min() <= 0:
        raise ValueError("the conductivity map must be finite and positive")
    fft = fft_policy.double()
    ky, kx = _wavevectors(s.shape)
    k2 = ky ** 2 + kx ** 2
    null = k2 == 0
    k2[null] = 1.0
    pre = 1.0 / (0.5 * (s.min() + s.max()) * k2)
    pre[null] = 0.0

    def grad(u_hat):
        return np.asarray(fft.irfft2(1j * kx * u_hat, s=s.shape)), np.asarray(fft.irfft2(1j * ky * u_hat, s=s.shape))

    def div_hat(jx, jy):
        return 1j * kx * fft.rfft2(jx) + 1j * ky * fft.rfft2(jy)

    def apply(u_hat):                                   # the transform of −div(σ ∇u)
        gx, gy = grad(u_hat)
        return -div_hat(s * gx, s * gy)

    def dot(a, b):                                      # the real inner product of two half-spectra
        w = np.full(a.shape, 2.0)
        w[:, 0] = 1.0
        if s.shape[1] % 2 == 0:
            w[:, -1] = 1.0
        return float(np.sum(w * (a.real * b.real + a.imag * b.imag)))

    tensor = np.empty((2, 2))
    iterations = []
    for col, (ex, ey) in enumerate(((1.0, 0.0), (0.0, 1.0))):
        b = div_hat(s * ex, s * ey)
        u = np.zeros_like(b)
        r = b.copy()
        norm_b = math.sqrt(dot(b, b))
        n = 0
        if norm_b > 0:
            z = pre * r
            p = z.copy()
            rz = dot(r, z)
            for n in range(1, max_iter + 1):
                ap = apply(p)
                alpha = rz / dot(p, ap)
                u += alpha * p
                r -= alpha * ap
                if math.sqrt(dot(r, r)) <= tol * norm_b:
                    break
                z = pre * r
                rz_new = dot(r, z)
                p = z + (rz_new / rz) * p
                rz = rz_new
        gx, gy = grad(u)
        tensor[0, col] = np.mean(s * (ex + gx))
        tensor[1, col] = np.mean(s * (ey + gy))
        iterations.append(n)
    tensor = 0.5 * (tensor + tensor.T)
    return {"tensor": tensor, "isotropic": float(math.sqrt(max(np.linalg.det(tensor), 0.0))),
            "principal": np.linalg.eigvalsh(tensor), "iterations": iterations}


def two_phase_report(indicator, c1: float, c2: float, *, solve: bool = True) -> dict:
    """Everything this module states about a periodic two-phase image with phase values ``c1`` where
    the indicator is false and ``c2`` where it is true: the fractions, ζ₂, the nested bounds, and with
    ``solve`` the image's own effective tensor."""
    ind = np.asarray(indicator, dtype=bool)
    phi2 = float(ind.mean())
    z = zeta2(ind)
    out = {"phi2": phi2, "zeta2": z, "wiener": wiener(c1, c2, phi2), "hashin_shtrikman": hashin_shtrikman(c1, c2, phi2),
           "three_point": three_point_bounds(c1, c2, phi2, z), "four_point": four_point_bounds_2d(c1, c2, phi2, z),
           "geometric": math.sqrt(c1 * c2)}
    if solve:
        out["solved"] = conductivity(np.where(ind, c2, c1))
    return out
