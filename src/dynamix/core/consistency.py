# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Checks on a scaling fit that theory supplies, read off the structure-function tables and fits
of :mod:`dynamix.core.leaders`.

- :func:`local_zeta`: ζ(q) between neighbouring scales. A scaling range is where it stays flat;
  a drift says the exponent fitted over the range blends several.
- :func:`critical_order`: the order p_c at which a scaling function reaches the dimension,
  ζ(p_c) = d. A leader is at least its own coefficient, and above p_c the sum of the leaders'
  powers over a level is bounded by the coefficients' sums over the finer levels, which converge:
  leaders and coefficients then share their exponents. Below p_c the leaders carry what the
  coefficients miss.
- :func:`nonlinear_part`: ζ(q) − q ζ(1), which a lift, a fractional integration or a
  normalization of the wavelet leaves alone (each adds a multiple of q): what two tools, two
  wavelets or two lifts can be compared on.
- :func:`agreement`: two fits' ζ against each other on their shared positive orders, in units of
  their standard errors.
"""
from __future__ import annotations

import numpy as np

__all__ = ["agreement", "critical_order", "local_zeta", "nonlinear_part"]


def local_zeta(table: dict, *, gamma: float = 0.0, frame: str = "original", d: int = 2) -> dict:
    """ζ(q) between each pair of neighbouring scales of a structure-function table
    (:func:`dynamix.core.leaders.partition_table`): ``log2_a`` the pairs' midpoints and ``zeta``
    of shape ``(n_q, n_scales − 1)``, NaN where a level holds no cell. ``frame`` original takes
    the lift η out, ζ − η q."""
    x = np.asarray(table["log2_scales"], dtype=np.float64)
    zeta = np.diff(np.asarray(table["tau_qa"], dtype=np.float64), axis=1) / np.diff(x) + d
    if frame == "original" and gamma:
        zeta = zeta - gamma * np.asarray(table["q_list"], dtype=np.float64)[:, None]
    return {"log2_a": 0.5 * (x[:-1] + x[1:]), "zeta": zeta}


def critical_order(q, zeta, d: float = 2.0) -> float:
    """The positive order at which ζ rises through d, by linear interpolation between the two
    orders around it; NaN when ζ stays on one side of d over the positive orders."""
    q, z = np.asarray(q, dtype=np.float64), np.asarray(zeta, dtype=np.float64)
    keep = (q > 0) & np.isfinite(z)
    order = np.argsort(q[keep])
    q, z = q[keep][order], z[keep][order]
    rise = np.flatnonzero((z[:-1] < d) & (z[1:] >= d))
    if not rise.size:
        return float("nan")
    i = int(rise[0])
    return float(q[i] + (d - z[i]) * (q[i + 1] - q[i]) / (z[i + 1] - z[i]))


def nonlinear_part(q, zeta) -> np.ndarray:
    """ζ(q) − q ζ(1), ζ(1) by linear interpolation over the finite orders; NaN throughout when
    1 lies outside them."""
    q, z = np.asarray(q, dtype=np.float64), np.asarray(zeta, dtype=np.float64)
    ok = np.isfinite(z)
    if ok.sum() < 2 or not q[ok].min() <= 1.0 <= q[ok].max():
        return np.full(q.shape, np.nan)
    order = np.argsort(q[ok])
    return z - q * float(np.interp(1.0, q[ok][order], z[ok][order]))


def agreement(fit_a: dict, fit_b: dict, d: float = 2.0, *, lift: float = 0.0) -> dict:
    """Two structure fits (:func:`dynamix.core.leaders.structure_fit`) on the positive orders
    they share: ``gap`` = ζ_a − ζ_b, ``in_sigma`` its size in the two fits' combined standard
    error, ``critical_order`` of b, ``largest`` |gap| and ``largest_above`` the largest at the
    orders from the critical one up (NaN without one). The critical order belongs to the
    coefficients as computed, so ``lift`` is the η an original-frame fit had taken out, put back
    (ζ + η q) before ζ is held against d."""
    qa, qb = (np.asarray(f["q_list"], dtype=np.float64) for f in (fit_a, fit_b))
    q = np.array([v for v in qa if v > 0 and np.isclose(qb, v).any()])
    ia = [int(np.flatnonzero(np.isclose(qa, v))[0]) for v in q]
    ib = [int(np.flatnonzero(np.isclose(qb, v))[0]) for v in q]
    gap = np.asarray(fit_a["zeta"], dtype=np.float64)[ia] - np.asarray(fit_b["zeta"], dtype=np.float64)[ib]
    sigma = np.hypot(np.asarray(fit_a["zeta_err"], dtype=np.float64)[ia],
                     np.asarray(fit_b["zeta_err"], dtype=np.float64)[ib])
    with np.errstate(divide="ignore", invalid="ignore"):
        in_sigma = np.where(sigma > 0, np.abs(gap) / sigma, np.nan)
    p_c = critical_order(qb, np.asarray(fit_b["zeta"], dtype=np.float64) + lift * qb, d)
    above = np.abs(gap[q >= p_c]) if np.isfinite(p_c) else np.array([])
    finite = np.abs(gap[np.isfinite(gap)])
    return {"q": q, "gap": gap, "in_sigma": in_sigma, "critical_order": p_c,
            "largest": float(finite.max()) if finite.size else float("nan"),
            "largest_above": float(np.nanmax(above)) if above.size and np.isfinite(above).any() else float("nan")}
