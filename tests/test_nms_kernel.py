# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The NMS peak detection finds the same maxima with the numba kernel and with its whole-array
numpy twin: the same peak mask, the same modulus maximum and, through a whole WTMM run, the same
extrema and chains, bit for bit. The kernel repeats ``map_coordinates(order=1, mode="nearest")``
operation for operation (the footprint indices clamped into the image, the second weight one
minus the first, the four products summed with the column index fastest) and takes the cosine
and sine numpy computed, so no decision can rest on a rounding difference. The NaN halo read from
one chessboard distance transform per field is the iterated 3x3 dilation it replaces."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import fbm2d, make_field
from dynamix.core import wtmm_backend as wb


@pytest.fixture
def twin(monkeypatch):
    """Run ``_nms_peaks_scale`` on its numpy twin: the kernel taken out of the kernel table."""
    def run(fn, *args, **kwargs):
        with monkeypatch.context() as mp:
            mp.delitem(wb._line_kernels(), "nms", raising=False)
            return fn(*args, **kwargs)
    return run


def _same_peaks(twin, mod, arg, **kwargs):
    got = wb._nms_peaks_scale(mod, arg, **kwargs)
    want = twin(wb._nms_peaks_scale, mod, arg, **kwargs)
    assert got[0].dtype == want[0].dtype == bool
    np.testing.assert_array_equal(got[0], want[0])
    assert got[1] == want[1] or (np.isnan(got[1]) and np.isnan(want[1]))
    return got[0]


def _fields():
    """fBm fields of three sizes (one odd and not square) and the modulus and argument of their
    transform at scales from under 2 px to a quarter of the field."""
    b = wb.PythonWTMMBackend()
    for shape, seed in (((64, 64), 1), ((257, 190), 2), ((512, 512), 3)):
        f = fbm2d(max(shape), 0.4, seed=seed)[:shape[0], :shape[1]].copy()
        scales = [1.6, 4.0, 11.0, min(shape) / 4.0]
        yield shape, f, scales, b.cwt2d(f, scales)


@pytest.mark.parametrize("rule", wb.TIE_RULES)
def test_the_kernel_finds_the_twins_peaks_on_fbm_fields(twin, rule):
    for shape, f, scales, cwt in _fields():
        invalid = np.zeros(shape, dtype=bool)
        invalid[shape[0] // 3: shape[0] // 3 + 9, shape[1] // 2: shape[1] // 2 + 5] = True
        invalid[-1, 0] = True
        grid = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
        dist = wb._invalid_distance(invalid)
        for s, scale in enumerate(scales):
            mod, arg = cwt["mod"][s], cwt["arg"][s]
            radius = int(np.ceil(scale))
            n = _same_peaks(twin, mod, arg, tie_rule=rule).sum()
            assert n > 0
            _same_peaks(twin, mod.astype(np.float64), arg.astype(np.float64), grid=grid,
                        tie_rule=rule)
            _same_peaks(twin, mod, arg, invalid=invalid, radius=radius, tie_rule=rule)
            _same_peaks(twin, mod, arg, invalid=invalid, radius=radius, grid=grid,
                        invalid_dist=dist, tie_rule=rule)
            _same_peaks(twin, mod, arg, invalid=invalid, radius=0, tie_rule=rule)
            _same_peaks(twin, mod, arg, real_block=(shape[0] // 2, shape[1] - 7),
                        real_origin=(3, 5), tie_rule=rule)
            _same_peaks(twin, mod, arg, real_block=shape, tie_rule=rule)


@pytest.mark.parametrize("rule", wb.TIE_RULES)
def test_nan_in_the_modulus_or_the_argument_is_never_a_peak_on_either_path(twin, rule):
    rng = np.random.default_rng(5)
    for shape, f, scales, cwt in _fields():
        mod = cwt["mod"][1].astype(np.float64)
        arg = cwt["arg"][1].astype(np.float64)
        mod[rng.random(shape) < 0.01] = np.nan
        arg[rng.random(shape) < 0.01] = np.nan
        mod[0, :] = np.nan                            # the clamped edge row read with weight 0
        arg[:, -1] = np.inf
        mod[5, 7] = np.inf
        peak = _same_peaks(twin, mod, arg, tie_rule=rule)
        assert not peak[np.isnan(mod) | ~np.isfinite(arg)].any()


def _plateaus(n=96):
    """Integer-valued steps (exact ties everywhere along a step) under gradient angles that are
    exact multiples of 45 deg, angles within xsmurf's nearest-pixel cone and arbitrary ones."""
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    mod = np.floor(np.hypot(y - 40.3, x - 51.7) / 4.0) + np.floor(x / 9.0)
    rng = np.random.default_rng(9)
    choices = np.concatenate([np.arange(-4, 5) * np.pi / 4,
                              [0.01, -0.02, 0.0316, np.pi / 2 - 0.03, np.pi - 0.0315,
                               np.arccos(0.9995), -np.arcsin(0.9995)]])
    arg = rng.choice(choices, size=(n, n))
    arg[: n // 3] = np.arctan2(y - 40.3, x - 51.7)[: n // 3]
    return mod, arg


@pytest.mark.parametrize("rule", wb.TIE_RULES)
def test_exact_ties_constant_fields_and_thin_images_agree(twin, rule):
    mod, arg = _plateaus()
    assert _same_peaks(twin, mod, arg, tie_rule=rule).sum() > 0
    _same_peaks(twin, mod.astype(np.float32), arg.astype(np.float32), tie_rule=rule)
    _same_peaks(twin, np.zeros_like(mod), arg, tie_rule=rule)
    _same_peaks(twin, np.full_like(mod, 3.0), np.zeros_like(mod), tie_rule=rule)
    constant = wb.PythonWTMMBackend().cwt2d(np.full((70, 50), 2.5), [1.6, 6.0])
    _same_peaks(twin, constant["mod"][0], constant["arg"][0], tie_rule=rule)
    _same_peaks(twin, constant["mod"][1], constant["arg"][1], tie_rule=rule)
    for shape in ((1, 30), (30, 1), (2, 2), (1, 1), (3, 40)):
        _same_peaks(twin, mod[:shape[0], :shape[1]], arg[:shape[0], :shape[1]], tie_rule=rule)


def test_the_kernel_is_the_default_path():
    """Where numba is installed ``_nms_peaks_scale`` runs the kernel, once per call."""
    assert "nms" in wb._line_kernels()
    mod, arg = _plateaus(24)
    calls = []
    kernel = wb._line_kernels()["nms"]

    def spy(*args):
        calls.append(1)
        return kernel(*args)

    wb._line_kernels()["nms"] = spy
    try:
        wb._nms_peaks_scale(mod, arg)
    finally:
        wb._line_kernels()["nms"] = kernel
    assert calls == [1]


def test_the_nan_halo_from_one_distance_transform_is_the_iterated_dilation():
    from scipy.ndimage import binary_dilation

    rng = np.random.default_rng(3)
    for trial in range(60):
        ny, nx = (int(v) for v in rng.integers(1, 48, 2))
        invalid = rng.random((ny, nx)) < (0.003, 0.03, 0.3)[trial % 3]
        invalid[rng.integers(ny), rng.integers(nx)] = True
        dist = wb._invalid_distance(invalid)
        for radius in range(1, 60, 3):
            want = binary_dilation(invalid, structure=np.ones((3, 3)), iterations=radius)
            np.testing.assert_array_equal(dist <= radius, want)
    assert wb._invalid_distance(None) is None
    assert wb._invalid_distance(np.zeros((4, 5), dtype=bool)) is None


@pytest.mark.parametrize("stage_cache", [None, {}], ids=["extrema2d", "peaks2d"])
def test_a_whole_run_finds_the_same_extrema_and_chains_on_both_paths(twin, stage_cache):
    f = fbm2d(256, 0.4, seed=6)
    f[100:130, 40:61] = np.nan
    params = {"n_oct": 4, "n_voice": 4}
    got = wb.run_wtmm2d(make_field(f), params, stage_cache=stage_cache)
    want = twin(wb.run_wtmm2d, make_field(f), params,
                stage_cache=None if stage_cache is None else {})
    assert len(got["extrema"]) == len(want["extrema"]) == 16
    for a, b in zip(got["extrema"], want["extrema"]):
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert len(got["chains"]) == len(want["chains"]) > 0
    for a, b in zip(got["chains"], want["chains"]):
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    for table in ("hd_std", "hd_cmax"):
        for k in want[table]:
            np.testing.assert_array_equal(got[table][k], want[table][k], err_msg=f"{table} {k}")
