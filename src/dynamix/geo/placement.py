# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Where a field's image sits in map coordinates, display-only reprojection, the frame
family that decides whether two native-frame rasters place together, and the FILE pixel grid
behind a window or a display picture, which a sample's placements and the readout read. Display
only: analysis never reads anything made here. ``rasterio`` is imported lazily."""
from __future__ import annotations

import numpy as np


def field_crs(field) -> "str | None":
    crs = (getattr(field, "provenance", None) or {}).get("crs")
    return str(crs) if crs else None


def image_convention(field) -> bool:
    """Whether row 0 is the top of the picture: a non-geographic frame whose y axis grows with
    the row index, the way a plain image or an EBSD scan is stored. A y-up view draws such a
    field with its rows running downward (the Map view inverts its y axis, the 3-D scene negates
    y in frame mode), as the Raster tab already does; a geographic field keeps its latitude
    direction, and a north-first projected GeoTIFF (descending y) already has row 0 on top."""
    from dynamix.core.frames import GeographicFrame

    y = getattr(field, "y_axis", None)
    if y is None or len(y) < 2 or isinstance(getattr(field, "frame", None), GeographicFrame):
        return False
    return float(y[-1]) > float(y[0])


def crs_metres(crs) -> "tuple | None":
    """``(metres per CRS unit, unit label)`` for a CRS the unit parser could not name (a bare
    EPSG code): ``(None, "deg")`` for a geographic one, ``(factor, "m")`` for a projected one;
    ``None`` when PROJ cannot read it. Display only."""
    try:
        from rasterio.crs import CRS

        obj = CRS.from_user_input(str(crs))
        if obj.is_geographic:
            return None, "deg"
        return float(obj.linear_units_factor[1] or 1.0), "m"
    except Exception:                                                # noqa: BLE001
        return None


def image_transform(field, s: int = 1):
    """``(x0, y0, sx, sy)``: the map coordinate of item pixel (0, 0)'s corner and the step of
    one drawn pixel at decimation ``s``. A display picture registers on its native file grid. A
    drawn pixel shows every ``s``-th sample and is centred on the one it shows, so the corner is
    half of the drawn pixel's own width before that sample's centre."""
    from dynamix.roi.picture import display_stride, file_pixel_grid

    stride = display_stride(field)
    grid = file_pixel_grid(field) if stride > 1 else None
    if grid is not None:
        x0, dx, y0, dy, _nx, _ny = grid
        back = 0.5 + 0.5 * (s - 1) * stride          # a picture's sample is a block from its first file pixel
        return x0 - back * dx, y0 - back * dy, dx * stride * s, dy * stride * s
    x = np.asarray(field.x_axis, dtype=np.float64)
    y = np.asarray(field.y_axis, dtype=np.float64)
    dx = (x[-1] - x[0]) / (x.size - 1) if x.size > 1 else 1.0
    dy = (y[-1] - y[0]) / (y.size - 1) if y.size > 1 else 1.0
    return x[0] - 0.5 * dx * s, y[0] - 0.5 * dy * s, dx * s, dy * s


def file_grid(field) -> "tuple | None":
    """``(xf, dx, yf, dy, nx, ny)``: the pixel grid of the file ``field`` was read from, with
    (xf, yf) the frame coordinates of file pixel (0, 0)'s centre, the signed steps and the file's
    columns and rows. A display picture gives its native grid (moved half a stride when its
    samples sit at file pixels k*s rather than at block centres); any other field its own axes
    less the window it records, sized by ``full_dims`` (the array's own without a window).
    ``None`` for a window that records no ``full_dims``: its file's size is unknown."""
    from dynamix.core.bus import native_grid
    from dynamix.roi.picture import display_stride, file_pixel_grid

    prov = getattr(field, "provenance", None) or {}
    grid = file_pixel_grid(field)
    if grid is not None:
        xf, dx, yf, dy, nx, ny = grid
        if prov.get("display_anchor") == "sample":
            half = display_stride(field) // 2
            xf, yf = xf + half * dx, yf + half * dy
        return xf, dx, yf, dy, nx, ny
    window = prov.get("window") or {}
    if prov.get("window") and not prov.get("full_dims"):
        return None
    ny, nx, x0, dx, y0, dy, _crs = native_grid(field)
    if prov.get("full_dims"):
        ny, nx = (int(n) for n in prov["full_dims"])
    return (x0 - int(window.get("col_off", 0)) * dx, dx,
            y0 - int(window.get("row_off", 0)) * dy, dy, nx, ny)


def file_pixel_at(field, x, y):
    """``(column, row)``, fractional, of the frame point (x, y) on ``field``'s file grid
    (:func:`file_grid`); scalars or arrays. ``None`` when the field has no file grid."""
    grid = file_grid(field)
    if grid is None:
        return None
    xf, dx, yf, dy, _nx, _ny = grid
    col = (np.asarray(x, dtype=np.float64) - xf) / dx
    row = (np.asarray(y, dtype=np.float64) - yf) / dy
    return col[()], row[()]


def frame_of(field) -> "dict | None":
    """``{"unit", "step": (dx, dy), "size": (nx, ny)}``: the frame a placement records of
    ``field`` (unit and signed steps) and the file's size, from :func:`file_grid`."""
    grid = file_grid(field)
    if grid is None:
        return None
    _xf, dx, _yf, dy, nx, ny = grid
    unit = getattr(getattr(field, "frame", None), "units", "") or ""
    return {"unit": str(unit), "step": (float(dx), float(dy)), "size": (int(nx), int(ny))}


def placed_affine(matrix, x0: float, y0: float, step_x: float, step_y: float) -> tuple:
    """A placement ``matrix`` (L11, L12, t1, L21, L22, t2) after an item's axis map
    x = x0 + step_x*j, y = y0 + step_y*i (:func:`image_transform`), in the order
    ``QTransform(m11, m12, m21, m22, m31, m32)`` takes, which maps item pixel (j, i) to
    (m11*j + m21*i + m31, m12*j + m22*i + m32)."""
    l11, l12, t1, l21, l22, t2 = (float(v) for v in matrix)
    return (l11 * step_x, l21 * step_x, l12 * step_y, l22 * step_y,
            l11 * x0 + l12 * y0 + t1, l21 * x0 + l22 * y0 + t2)


def reproject_for_display(values, field, dst_crs: str, s: int = 1, max_dim: int = 1024):
    """``values`` (2-D, ``field``'s grid decimated by ``s``) reprojected into ``dst_crs`` at
    most ``max_dim`` pixels on the long side, nearest neighbour; NaN outside."""
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    v = np.asarray(values, dtype=np.float64)
    x0, y0, sx, sy = image_transform(field, s)
    ny, nx = v.shape
    src = Affine(sx, 0.0, x0, 0.0, sy, y0)
    xs, ys = (x0, x0 + nx * sx), (y0, y0 + ny * sy)
    dst, w, h = calculate_default_transform(field_crs(field), dst_crs, nx, ny,
                                            min(xs), min(ys), max(xs), max(ys))
    k = max(w, h) / max_dim
    if k > 1:
        dst = dst * Affine.scale(k)
        w, h = int(np.ceil(w / k)), int(np.ceil(h / k))
    out = np.full((h, w), np.nan)
    reproject(v, out, src_transform=src, src_crs=field_crs(field), dst_transform=dst,
              dst_crs=dst_crs, resampling=Resampling.nearest, src_nodata=np.nan,
              dst_nodata=np.nan)
    return out, (dst.c, dst.f, dst.a, dst.e)


def same_frame_family(a, b) -> bool:
    """Same frame type, units and pixel size; the anchors may differ (a fork is a slice of its
    parent's grid and places by its own axes)."""
    from dynamix.core.frames import LocalFrame

    if type(a) is not type(b):
        return False
    if isinstance(a, LocalFrame):
        return (a.units == b.units and np.isclose(a.dx, b.dx, rtol=1e-9)
                and np.isclose(a.dy, b.dy, rtol=1e-9))
    return True
