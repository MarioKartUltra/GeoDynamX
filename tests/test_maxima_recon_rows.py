# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The 2-D WTMM's reconstruction rows through the engine: their keys, their refusals, the
coarse share when nothing is kept, the residual, the record, the lift and the input
integration."""
from __future__ import annotations

import numpy as np
import pytest

from dynamix.core import fft_policy
from dynamix.core import maxima_recon as mr
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.devices.wtmm import smoother_params
from dynamix.engine.cache import Cache
from dynamix.engine.resolve import output_key, resolve, resolve_output, selection_recipe
from dynamix.model.chain import Chain, DeviceRef
from dynamix.model.device import declared_outputs, get_device, keyed_params, validate_params
from dynamix.model.layer import Layer

FAST = {"n_oct": 2, "n_voice": 2}
RECON_KNOBS = ("recon_method", "recon_log10_weight", "recon_coarse", "recon_unit",
               "recon_unowned", "recon_max_iter")


@pytest.fixture(autouse=True)
def _one_thread_fftw(monkeypatch):
    """The reconstruction's 64-bit FFTW on one thread: at 128^2 its threads cost more than the
    transforms."""
    monkeypatch.setattr(fft_policy, "_DOUBLE", fft_policy._PyFFTW(64, threads=1))


@pytest.fixture
def builtins(clean_registry):
    from dynamix.devices import register_builtin_devices

    register_builtin_devices()
    return clean_registry


def _field(values, name="f"):
    ny, nx = values.shape
    return RasterField(name=name, values=values, frame=LocalFrame(units="px"),
                       x_axis=np.arange(float(nx)), y_axis=np.arange(float(ny)))


def _values(seed=0, n=128):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    return (rng.standard_normal((n, n)).cumsum(0).cumsum(1) / n
            + 3.0 * ((x - n / 2) ** 2 + (y - n / 3) ** 2 < (n / 4) ** 2))


def _layer(wtmm=None, *filters, tags=None):
    steps = (DeviceRef("wtmm2d", {**FAST, **(wtmm or {})}),
             *(DeviceRef(n, dict(p)) for n, p in filters))
    return Layer(layer_id=1, name="L", source_id="s", chain=Chain(steps).materialized(),
                 tags=dict(tags or {}))


def _output(name):
    return next(o for o in declared_outputs(get_device("wtmm2d")) if o.name == name)


def _keys(layer, field, cache):
    r = resolve(layer, field, cache)
    device = get_device("wtmm2d")
    params = validate_params(device, layer.chain.steps[0].params)
    return r.analysis_key, {name: output_key("wtmm2d", _output(name), params, r.analysis_key,
                                             selection_recipe(layer))
                            for name in ("reconstruction", "recon_residual")}


# ------------------------------------------------------------------ T11 rows

def test_the_keys_fold_in_the_filters_and_the_knobs_and_not_the_analysis(builtins):
    field, cache = _field(_values()), Cache()
    base_analysis, base = _keys(_layer(), field, cache)
    changed = {"recon_method": "mz_sobolev", "recon_log10_weight": -5.0,
               "recon_coarse": "thumbnail", "recon_unit": "line_points", "recon_unowned": False,
               "recon_max_iter": 40}
    for knob, value in changed.items():
        analysis, keys = _keys(_layer({knob: value}), field, cache)
        assert analysis == base_analysis, knob
        assert keys["reconstruction"] != base["reconstruction"], knob
    analysis, keys = _keys(_layer({"recon_live": True}), field, cache)
    assert (analysis, keys) == (base_analysis, base)          # Live changes no result
    _a, keys = _keys(_layer(None, ("chain_holder", {"cutoff": 0.1})), field, cache)
    assert keys["reconstruction"] != base["reconstruction"]
    dev = get_device("wtmm2d")
    assert not set(RECON_KNOBS) & set(keyed_params(dev, validate_params(dev, changed)))


@pytest.mark.parametrize("edge", ["gaussian_taper", "daf_periodic"])
def test_the_window_edges_refuse_the_rows(builtins, edge):
    dev = get_device("wtmm2d")
    params = validate_params(dev, {**FAST, "edge": edge})
    for name in ("reconstruction", "recon_residual"):
        assert dev.output_refusal(name, params) == "the reconstruction inverts the padded transform"
    assert dev.output_refusal("modulus", params) is None
    assert dev.output_refusal("reconstruction", validate_params(dev, FAST)) is None
    with pytest.raises(ValueError, match="inverts the padded transform"):
        resolve_output(_layer({"edge": edge}), _field(_values()), Cache(), "reconstruction")


def test_an_roi_result_refuses_the_rows(builtins):
    layer = _layer(tags={"roi.window": "10,10,64,64"})
    with pytest.raises(ValueError, match="not computed on ROI results yet"):
        resolve_output(layer, _field(_values()), Cache(), "reconstruction")


def _frame(layer, field, cache):
    r = resolve(layer, field, cache)
    raw = cache.get(r.analysis_key)
    params = validate_params(get_device("wtmm2d"), layer.chain.steps[0].params)
    return mr.MaximaFrame(field.values.shape, raw["scales"], params["wavelet"],
                          smoother_params(params), params["n_voice"], raw["params"]["pad"],
                          raw["params"]["pad_mode"])


@pytest.mark.parametrize("method", mr.METHODS)
def test_nothing_kept_is_the_coarse_share_at_any_budget(builtins, method):
    """Every line dropped and the unowned maxima with them: the rows return f_c, the same at
    max_iter 50 and 500. Under the CGLS methods the solver itself returns a zero detail on no
    rows; under the projections the early path does, since with no constraint the alternation's
    output form C V(S, T u) is not f_c."""
    field = _field(_values())
    drop_all = ("chain_holder", {"cutoff": 10.0})
    got = []
    for budget in (50, 500):
        cache = Cache()
        layer = _layer({"recon_method": method, "recon_unowned": False, "recon_max_iter": budget},
                       drop_all)
        value = resolve_output(layer, field, cache, "reconstruction")
        assert value["diag"]["kept"] == [0] * 4 and value["diag"]["n_iter"] == 0
        got.append(value["raster"])
        op = _frame(layer, field, cache)
    np.testing.assert_array_equal(got[0], got[1])
    _S, fc = op.coarse(field.values, "low_pass")
    np.testing.assert_allclose(got[0], fc.astype(np.float32), rtol=0, atol=1e-6)
    if method != "mz_pocs":
        empty = [np.zeros(op.shape, dtype=bool) for _ in op.scales]
        stack = mr._Stack(op, empty, 0.1 if method == "mz_sobolev" else 0.0)
        fd, info = mr._cgls(stack, np.zeros(stack.rows), tol=mr.ATOMS_TOL, on_normal=False,
                            max_iter=50, progress=None, cancel=None)
        assert not fd.any() and info["n_iter"] == 0


def test_the_residual_keeps_the_inputs_nodata(builtins):
    values = _values()
    values[20:30, 40:55] = np.nan
    field, cache = _field(values), Cache()
    layer = _layer({"recon_max_iter": 30})
    recon = resolve_output(layer, field, cache, "reconstruction")
    residual = resolve_output(layer, field, cache, "recon_residual")
    assert np.isfinite(recon["raster"]).all()
    assert np.isnan(residual["raster"][20:30, 40:55]).all()
    ok = np.isfinite(values)
    np.testing.assert_allclose(residual["raster"][ok], (values - recon["raster"])[ok], rtol=0,
                               atol=1e-5)
    assert residual["diag"] is recon["diag"] or residual["diag"] == recon["diag"]
    assert np.isfinite(recon["diag"]["snr_db"])


def test_the_record_carries_every_reading_and_a_capped_run_reads_not_converged(builtins):
    from dynamix.shell.main_window import _output_note, _recon_readout

    layer = _layer({"recon_max_iter": 10, "recon_coarse": "thumbnail"})
    value = resolve_output(layer, _field(_values()), Cache(), "reconstruction")
    diag = value["diag"]
    for field in ("method", "coarse", "b", "c_L", "unit", "unowned", "n_iter", "status",
                  "snr_db", "snr_band_db", "band_target", "resid", "misfit", "normal_resid",
                  "tol", "weight", "w_eff", "kept", "kept_fraction", "still_maxima",
                  "new_maxima", "h_band", "h_band_less_eta"):
        assert field in diag, field
    assert diag["status"] == "not converged" and diag["n_iter"] == 10
    assert len(diag["kept"]) == 4 and 0 < diag["kept_fraction"] < 1
    assert _output_note(value).startswith("10 it · not converged · ")
    assert _output_note(value).endswith(" dB")
    assert "% still maxima" in _recon_readout(value)


# ------------------------------------------------------------------ T13 the lift and s

def test_the_lift_moves_the_selection_and_never_the_fit(builtins):
    """With no line filter the kept set is every maximum whatever eta is, and the rebuilt field
    is the same at eta = 0 and 0.5: the constraints are the field's own un-lifted coefficients.
    The record gives the kept lines' h as the filter reads it and less eta."""
    field = _field(_values())
    a = resolve_output(_layer({"recon_max_iter": 40}), field, Cache(), "reconstruction")
    b = resolve_output(_layer({"recon_max_iter": 40, "fracint_alpha": 0.5}), field, Cache(),
                       "reconstruction")
    assert a["diag"]["kept"] == b["diag"]["kept"]
    np.testing.assert_allclose(a["raster"], b["raster"], rtol=0, atol=1e-10)
    lo, hi = b["diag"]["h_band"]
    assert b["diag"]["h_band_less_eta"] == pytest.approx([lo - 0.5, hi - 0.5])


def test_the_rows_rebuild_and_score_the_integrated_field(builtins):
    from dynamix.core.mz_edges import _snr_db
    from dynamix.devices.wtmm import WTMM2D

    values = _values()
    field, cache = _field(values), Cache()
    layer = _layer({"recon_max_iter": 40, "integration_order": 0.5})
    recon = resolve_output(layer, field, cache, "reconstruction")
    residual = resolve_output(layer, field, cache, "recon_residual")
    raw = cache.get(resolve(layer, field, cache).analysis_key)
    params = validate_params(get_device("wtmm2d"), layer.chain.steps[0].params)
    integrated = WTMM2D._analysed(values, raw, params)
    assert np.abs(integrated - values).max() > 1e-3
    np.testing.assert_allclose(residual["raster"], integrated - recon["raster"], rtol=0, atol=1e-5)
    assert recon["diag"]["snr_db"] == pytest.approx(_snr_db(integrated, recon["raster"]), abs=1e-3)
