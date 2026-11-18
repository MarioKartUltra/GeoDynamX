# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Finite differences of a field at a lag.

``x`` runs along the columns and ``y`` along the rows, in storage order. The first-order stencils
at lag ``l`` are central ``(f(x + l) - f(x - l)) / 2l``, forward ``(f(x + l) - f(x)) / l`` and
backward ``(f(x) - f(x - l)) / l``; the second-order ones are central
``(f(x + l) - 2 f(x) + f(x - l)) / l²``, forward ``(f(x + 2l) - 2 f(x + l) + f(x)) / l²`` and
backward its mirror. ``magnitude`` is ``sqrt(dx² + dy²)`` of the two differences of the same
scheme and order. ``angle`` is ``arctan2(dy, dx)`` of the two first differences, in radians in
the pixel frame of a WTMM argument (:mod:`dynamix.core.orientation`), NaN where both vanish;
``laplacian`` is the sum of the two second differences, the five-point stencil in the central
scheme; each of the two fixes its own order.

The boundary says what the stencil reads past the edge: ``aperiodic`` leaves
NaN exactly where the stencil leaves the field, ``periodic`` wraps, ``reflect`` mirrors without
repeating the edge pixel (``np.pad``'s ``reflect``). A stencil that touches a NaN gives NaN.

A stencil is a table of offsets (in lags) and weights, so one ``njit(cache=True)`` kernel per
axis serves every scheme and order; it reads a padded copy of the field, which carries the
boundary. :func:`difference_numpy` is the kernel's twin from ``np.roll`` and ``np.pad``, the
oracle of the tests.
"""
from __future__ import annotations

import numpy as np

#: ``(scheme, order)`` -> ``(offsets in lags, weights)``; the weights still want ``/ lag**order``.
_STENCILS = {
    ("central", 1): ((1, -1), (0.5, -0.5)),
    ("forward", 1): ((1, 0), (1.0, -1.0)),
    ("backward", 1): ((0, -1), (1.0, -1.0)),
    ("central", 2): ((1, 0, -1), (1.0, -2.0, 1.0)),
    ("forward", 2): ((2, 1, 0), (1.0, -2.0, 1.0)),
    ("backward", 2): ((0, -1, -2), (1.0, -2.0, 1.0)),
}
_PAD_MODES = {"periodic": "wrap", "reflect": "reflect"}
_AXES = {"x": 1, "y": 0}
#: The directions built from both axes' differences, and the order each one fixes (``None``:
#: the caller's).
_COMPOSED = {"magnitude": None, "angle": 1, "laplacian": 2}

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
    def diff_x(p, reach, lag, offsets, weights, out):
        """``out[i, j] = sum_k weights[k] p[i, j + reach + offsets[k] lag]`` over the field
        padded by ``reach`` columns on each side."""
        ny, nx = out.shape
        for i in range(ny):
            for j in range(nx):
                s = 0.0
                for k in range(offsets.shape[0]):
                    s += weights[k] * p[i, j + reach + offsets[k] * lag]
                out[i, j] = s

    @njit(cache=True)
    def diff_y(p, reach, lag, offsets, weights, out):
        """``out[i, j] = sum_k weights[k] p[i + reach + offsets[k] lag, j]`` over the field
        padded by ``reach`` rows on each side."""
        ny, nx = out.shape
        for i in range(ny):
            for j in range(nx):
                s = 0.0
                for k in range(offsets.shape[0]):
                    s += weights[k] * p[i + reach + offsets[k] * lag, j]
                out[i, j] = s

    return {"x": diff_x, "y": diff_y}


def _stencil(scheme: str, order: int, lag: int):
    """``(offsets, weights)`` arrays of the scheme at the order, the weights scaled by the lag."""
    if lag < 1:
        raise ValueError(f"finite difference: the lag must be at least 1, got {lag}")
    try:
        offsets, weights = _STENCILS[(scheme, int(order))]
    except KeyError:
        raise ValueError(f"finite difference: no {scheme!r} stencil of order {order}") from None
    return (np.asarray(offsets, dtype=np.int64),
            np.asarray(weights, dtype=np.float64) / float(lag) ** int(order))


def _padded(values, axis: int, reach: int, boundary: str):
    """The field padded by ``reach`` pixels at both ends of ``axis``, carrying the boundary."""
    width = [(0, 0), (0, 0)]
    width[axis] = (reach, reach)
    if boundary == "aperiodic":
        return np.pad(values, width, mode="constant", constant_values=np.nan)
    try:
        return np.pad(values, width, mode=_PAD_MODES[boundary])
    except KeyError:
        raise ValueError(f"finite difference: no boundary {boundary!r}") from None


def _checked(values, direction: str):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"finite difference: a 2-D field, got shape {values.shape}")
    if direction not in _AXES and direction not in _COMPOSED:
        raise ValueError(f"finite difference: no direction {direction!r}")
    return values


def order_of(direction: str, order) -> int:
    """The order of the differences ``direction`` is built from: 1 for the angle and 2 for the
    Laplacian whatever ``order`` says, ``order`` for the others."""
    return _COMPOSED.get(direction) or int(order)


def _compose(direction: str, dx, dy) -> np.ndarray:
    """The x and y differences as one field."""
    if direction == "magnitude":
        return np.hypot(dx, dy)
    if direction == "laplacian":
        return dx + dy
    return np.where((dx == 0) & (dy == 0), np.nan, np.arctan2(dy, dx))


def difference(values, *, lag: int, direction: str, scheme: str, order: int,
               boundary: str) -> np.ndarray:
    """The finite difference of the 2-D ``values`` (float64 out, the shape kept)."""
    values = _checked(values, direction)
    if direction in _COMPOSED:
        kw = dict(lag=lag, scheme=scheme, order=order_of(direction, order), boundary=boundary)
        return _compose(direction, difference(values, direction="x", **kw),
                        difference(values, direction="y", **kw))
    offsets, weights = _stencil(scheme, order, lag)
    axis = _AXES[direction]
    reach = int(np.abs(offsets).max()) * int(lag)
    padded = _padded(values, axis, reach, boundary)
    out = np.empty_like(values)
    kernels()[direction](padded, reach, int(lag), offsets, weights, out)
    return out


def difference_numpy(values, *, lag: int, direction: str, scheme: str, order: int,
                     boundary: str) -> np.ndarray:
    """:func:`difference` from whole-array shifts: ``np.roll`` for the periodic boundary, a
    slice of the padded field for the others; the weights applied to the shifted arrays and the
    lag divided out at the end."""
    values = _checked(values, direction)
    if direction in _COMPOSED:
        kw = dict(lag=lag, scheme=scheme, order=order_of(direction, order), boundary=boundary)
        return _compose(direction, difference_numpy(values, direction="x", **kw),
                        difference_numpy(values, direction="y", **kw))
    offsets, weights = _STENCILS[(scheme, int(order))]
    axis = _AXES[direction]
    n = values.shape[axis]

    def shifted(o):
        """``f(x + o lag)`` along the axis under the boundary."""
        if boundary == "periodic":
            return np.roll(values, -o * lag, axis=axis)
        reach = abs(o) * lag
        return np.take(_padded(values, axis, reach, boundary),
                       np.arange(n) + reach + o * lag, axis=axis)

    acc = sum(w * shifted(o) for o, w in zip(offsets, weights))
    return acc / float(lag) ** int(order)
