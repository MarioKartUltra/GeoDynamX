# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The transform builds only the derivative filters it reads: a filter built alone is the same
array, bit for bit, as the one built beside the other eight, for every smoother and both real
precisions, and a first-derivative transform equals the first derivatives of a full one."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import fbm2d
from dynamix.core.smoothers import NAMES
from dynamix.core.wtmm_backend import (_DERIVATIVE_NAMES, PythonWTMMBackend,
                                       _build_wavelet_filters_numpy, compute_scales2d)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("wavelet", NAMES)
def test_a_filter_built_alone_is_the_one_built_with_all_nine(wavelet, dtype):
    k = np.fft.fftfreq(70).astype(dtype)
    kx, ky = np.meshgrid(k, np.fft.fftfreq(53).astype(dtype))
    for scale in (0.9, 7.0, 31.0):
        full = _build_wavelet_filters_numpy(kx, ky, scale, wavelet=wavelet, dtype=dtype)
        assert tuple(full) == _DERIVATIVE_NAMES
        for names in (("dx", "dy"), ("dyy",), ("dxxy", "dx"), _DERIVATIVE_NAMES):
            some = _build_wavelet_filters_numpy(kx, ky, scale, wavelet=wavelet, dtype=dtype,
                                                names=names)
            assert tuple(some) == names
            for name in names:
                assert some[name].dtype == full[name].dtype
                np.testing.assert_array_equal(some[name], full[name], err_msg=f"{scale} {name}")


@pytest.mark.parametrize("engine", ["fftw", "mlx"])
@pytest.mark.parametrize("wavelet", ["gaussian", "mexican", "frac_bspline", "q_gaussian"])
def test_a_first_derivative_transform_is_the_full_ones_first_derivatives(wavelet, engine):
    if engine == "mlx":
        pytest.importorskip("mlx.core")
    field = fbm2d(80, 0.4, seed=3)[:71, :]
    field[20:31, 40:47] = np.nan
    scales = compute_scales2d(3, 2, 1.0)
    b = PythonWTMMBackend()
    for pad_mode in ("reflect", "periodic"):
        first = b.cwt2d(field, scales, wavelet=wavelet, derivs="first", _engine=engine,
                        pad_mode=pad_mode)
        full = b.cwt2d(field, scales, wavelet=wavelet, derivs="all", _engine=engine,
                       pad_mode=pad_mode)
        for key in ("mod", "arg"):
            assert first[key].dtype == full[key].dtype
            np.testing.assert_array_equal(first[key], full[key], err_msg=f"{pad_mode} {key}")
