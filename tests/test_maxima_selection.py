# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Which maxima a reconstruction reads: the span of its chain each maxima line owns
(``topology.wtmm.owned_spans``), the kept lines the engine hands a selecting output, the two
selection units (``devices.wtmm.recon_masks``) and Line Hölder's upper bound."""
from __future__ import annotations

import json

import numpy as np
import pytest

from dynamix.core import chain_stats
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.devices.chain_filters import ChainHolderFilter
from dynamix.devices.wtmm import WTMM2D, recon_masks
from dynamix.engine.cache import Cache
from dynamix.engine.resolve import kept_lines, level_keeps, resolve
from dynamix.model.chain import Chain, DeviceRef
from dynamix.model.device import defaults_for, get_device, validate_params
from dynamix.model.layer import Layer
from dynamix.topology.wtmm import owned_spans, owned_spans_numpy
from tests.conftest import FIXED_EDGES


def _ext(points, mods, line_ids):
    pts = np.asarray(points, dtype=np.int64)
    return {"x": pts[:, 0].copy(), "y": pts[:, 1].copy(), "mod": np.asarray(mods, float),
            "arg": np.zeros(len(pts)), "line_id": np.asarray(line_ids, dtype=np.int64)}


def _lines(*paths):
    return [{"x": np.asarray([p[0] for p in path]), "y": np.asarray([p[1] for p in path])}
            for path in paths]


def _both(result, level=0):
    """The kernel's owners, checked against its numpy twin."""
    got = owned_spans(result, level)
    np.testing.assert_array_equal(got, owned_spans_numpy(result, level))
    return got


# ------------------------------------------------------------------ T8 ownership

@pytest.mark.parametrize("stamped", [True, False])
def test_two_lines_on_one_chain_split_at_the_modulus_minimum(stamped):
    points = [(x, 5) for x in range(10)]
    mods = [5, 4, 3, 2, 1.5, 1, 0.5, 1, 2, 3]
    res = {"extrema": [_ext(points, mods, [0] * 10)], "_shape": (12, 12),
           "chains": _lines([(2, 5)], [(8, 5)])}
    if stamped:
        res["_hline_runs"] = [[np.arange(10)]]
    owner = _both(res)
    np.testing.assert_array_equal(owner[:6], 0)
    np.testing.assert_array_equal(owner[7:], 1)
    if stamped:
        assert owner[6] == 1                    # the minimum goes to the later owner on the walk


def _ring():
    """The 20 pixels of a square ring, in cyclic order."""
    return ([(x, 2) for x in range(2, 8)] + [(7, y) for y in range(3, 8)]
            + [(x, 7) for x in range(6, 1, -1)] + [(2, y) for y in range(6, 2, -1)])


def test_a_ring_is_cut_across_its_closure_at_the_minimum():
    """Owners at ring positions 0 and 9, minima at 5 and 15; the stamped walk starts at 12, so
    an open walk would cut the arc 9 -> 0 at its start instead of at 15."""
    ring = _ring()
    mods = np.full(20, 5.0)
    mods[5], mods[15] = 1.0, 0.5
    res = {"extrema": [_ext(ring, mods, [0] * 20)], "_shape": (10, 10),
           "chains": _lines([ring[0]], [ring[9]]), "_hline_runs": [[np.roll(np.arange(20), -12)]]}
    owner = _both(res)
    want = np.array([0] * 5 + [1] * 10 + [0] * 5)
    np.testing.assert_array_equal(owner, want)


def test_a_ring_one_line_crosses_is_that_lines_whole():
    ring = _ring()
    res = {"extrema": [_ext(ring, np.linspace(1, 2, 20), [0] * 20)], "_shape": (10, 10),
           "chains": _lines([ring[7]])}
    np.testing.assert_array_equal(_both(res), 0)


def test_an_owner_owns_only_its_own_run_of_a_branched_chain():
    across = [(x, 3) for x in range(9)]
    down = [(4, y) for y in range(4, 9)]
    res = {"extrema": [_ext(across + down, np.ones(14), [0] * 14)], "_shape": (12, 12),
           "chains": _lines([(1, 3)]), "_hline_runs": [[np.arange(9), np.arange(9, 14)]]}
    owner = _both(res)
    np.testing.assert_array_equal(owner[:9], 0)
    np.testing.assert_array_equal(owner[9:], -1)


def test_a_shared_point_goes_to_the_higher_line_and_unowned_points_to_none():
    """Two lines merge at scale 1 on one pixel: the higher index owns it and the run; a run no
    line crosses, and a singleton, are owned by none."""
    level0 = _ext([(2, 5), (9, 5), (3, 9)], [1, 1, 1], [-1, -1, -1])
    run = [(x, 5) for x in range(3, 8)]
    stray = [(x, 9) for x in range(1, 5)]
    level1 = _ext(run + stray + [(9, 1)], np.ones(10), [0] * 5 + [1] * 4 + [-1])
    res = {"extrema": [level0, level1], "_shape": (12, 12),
           "chains": _lines([(2, 5), (5, 5)], [(9, 5), (5, 5)])}
    np.testing.assert_array_equal(_both(res, 0), [0, 1, -1])
    owner = _both(res, 1)
    np.testing.assert_array_equal(owner[:5], 1)
    np.testing.assert_array_equal(owner[5:], -1)


# ------------------------------------------------------------------ the kam64 stack

@pytest.fixture
def builtins(clean_registry):
    from dynamix.devices import register_builtin_devices

    register_builtin_devices()
    return clean_registry


def _kam64():
    return RasterField.load_npz("tests/fixtures/kam_64.npz")


_WTMM = dict(FIXED_EDGES, fracint_alpha=0.0)


def _resolved(*filters):
    """``(layer, raw, renderable)`` for wtmm2d on kam64 followed by ``filters``."""
    chain = Chain((DeviceRef("wtmm2d", _WTMM), *(DeviceRef(n, dict(p)) for n, p in filters)))
    layer = Layer(layer_id=1, name="L", source_id="kam64", chain=chain.materialized())
    cache = Cache()
    r = resolve(layer, _kam64(), cache)
    return layer, cache.get(r.analysis_key), r


def _keeps(layer, raw):
    device = get_device("wtmm2d")
    params = validate_params(device, _WTMM)
    return [level_keeps(layer, raw, device, params, l) for l in range(1, len(raw["extrema"]) + 1)]


def _pixels(raw, keeps):
    ny, nx = raw["_shape"][:2]
    out = []
    for ext, keep in zip(raw["extrema"], keeps):
        m = np.zeros((ny, nx), dtype=bool)
        m[np.asarray(ext["y"])[keep], np.asarray(ext["x"])[keep]] = True
        out.append(m)
    return out


def test_the_kernel_and_its_twin_agree_on_every_level_of_a_real_stack():
    res = WTMM2D().compute(_kam64(), dict(defaults_for(WTMM2D()), **_WTMM))
    for level in range(len(res["extrema"])):
        np.testing.assert_array_equal(owned_spans(res, level), owned_spans_numpy(res, level))


def test_a_finest_maximum_starts_at_most_one_line(builtins):
    _layer, raw, _r = _resolved()
    finest = [(int(c["x"][0]), int(c["y"][0])) for c in raw["chains"]]
    assert len(set(finest)) == len(finest)


# ------------------------------------------------------------------ T9 kept lines

@pytest.mark.parametrize("filters", [(), (("chain_holder", {"cutoff": -10.0}),)])
def test_without_a_line_filter_the_masks_are_the_filters_keeps(builtins, filters):
    layer, raw, r = _resolved(*filters)
    keeps = _keeps(layer, raw)
    assert kept_lines(raw, r.result).size == len(raw["chains"])
    for unowned in (True, False):
        got = recon_masks(raw, keeps, kept_lines(raw, r.result), "spans", unowned)
        for a, b in zip(got, _pixels(raw, keeps)):
            np.testing.assert_array_equal(a, b)


def _dropped(raw, cutoff):
    h = chain_stats.stats_for(raw["chains"], "ols")
    return ~(np.isfinite(h) & (h >= cutoff))


@pytest.mark.parametrize("unowned", [True, False])
def test_a_cutoff_drops_exactly_the_owned_spans_of_the_dropped_lines(builtins, unowned):
    layer, raw, r = _resolved(("chain_holder", {"cutoff": 0.0}))
    dropped = _dropped(raw, 0.0)
    assert 0 < dropped.sum() < len(raw["chains"])
    np.testing.assert_array_equal(kept_lines(raw, r.result), np.flatnonzero(~dropped))
    keeps = _keeps(layer, raw)
    got = recon_masks(raw, keeps, kept_lines(raw, r.result), "spans", unowned)
    changed = False
    for j, ext in enumerate(raw["extrema"]):
        owner = owned_spans(raw, j)
        lose = np.where(owner >= 0, dropped[np.maximum(owner, 0)], not unowned)
        m = np.zeros(raw["_shape"][:2], dtype=bool)
        k = keeps[j] & ~lose
        m[np.asarray(ext["y"])[k], np.asarray(ext["x"])[k]] = True
        np.testing.assert_array_equal(got[j], m)
        changed |= bool(lose.any())
    assert changed


def test_line_points_keep_exactly_the_points_a_kept_line_passes_through(builtins):
    for filters in ((), (("chain_holder", {"cutoff": 0.0}),)):
        layer, raw, r = _resolved(*filters)
        kept = kept_lines(raw, r.result)
        got = recon_masks(raw, _keeps(layer, raw), kept, "line_points", True)
        for j in range(len(raw["extrema"])):
            want = np.zeros(raw["_shape"][:2], dtype=bool)
            for i in kept:
                c = raw["chains"][i]
                if len(c["x"]) > j:
                    want[int(c["y"][j]), int(c["x"][j])] = True
            np.testing.assert_array_equal(got[j], want)


def test_a_shared_point_is_kept_under_line_points_while_either_line_is():
    """The chainer on kam64 never merges two lines on one point, so the merge is hand-built:
    under spans the higher line owns the shared point, under line points it stays while either
    line is kept."""
    level0 = _ext([(2, 5), (9, 5)], [1, 1], [-1, -1])
    level1 = _ext([(x, 5) for x in range(3, 8)], np.ones(5), [0] * 5)
    res = {"extrema": [level0, level1], "_shape": (12, 12),
           "chains": _lines([(2, 5), (5, 5)], [(9, 5), (5, 5)])}
    for keep_one in (0, 1):
        assert recon_masks(res, None, [keep_one], "line_points", True)[1][5, 5]
    assert not recon_masks(res, None, [], "line_points", True)[1][5, 5]
    assert recon_masks(res, None, [1], "spans", False)[1][5, 3:8].all()
    assert not recon_masks(res, None, [0], "spans", False)[1].any()


def test_extrema_and_line_filters_combine_by_and(builtins):
    layer, raw, r = _resolved(("modulus_threshold", {"frac": 0.3}),
                              ("chain_holder", {"cutoff": 0.0}))
    keeps = _keeps(layer, raw)
    assert sum(int((~k).sum()) for k in keeps) > 0
    kept = kept_lines(raw, r.result)
    for unit in ("spans", "line_points"):
        both = recon_masks(raw, keeps, kept, unit, False)
        lines_only = recon_masks(raw, None, kept, unit, False)
        for a, k, ln in zip(both, _pixels(raw, keeps), lines_only):
            np.testing.assert_array_equal(a, k & ln)


def test_matching_by_the_finest_point_survives_copied_line_dicts(builtins):
    """The Skeleton line's tag action copies every line it tags; the group filter then keeps
    those copies."""
    layer, raw, r = _resolved(("chain_line", {"slope": 0.0, "side": "slower", "action": "tag"}),
                              ("group_filter", {"group": "slower", "mode": "keep"}))
    held = r.result["chains"]
    assert held and not any(c is raw["chains"][0] for c in held)
    h = chain_stats.stats_for(raw["chains"], "ols")
    np.testing.assert_array_equal(kept_lines(raw, r.result), np.flatnonzero(np.isfinite(h) & (h >= 0)))


def test_a_selecting_output_receives_the_kept_lines(builtins):
    from dynamix.engine.resolve import resolve_output
    from dynamix.model.device import DEVICES, Output

    seen = {}

    class Capture(WTMM2D):
        name = "capture_wtmm"
        outputs = (Output("picked", "raster", lazy=True, selects=True),)

        def compute_output(self, name, values, result, params, *, fetch, progress=None,
                           cancel=None, keeps=None, kept_lines=None, level=None):
            seen.update(keeps=keeps, kept_lines=kept_lines)
            return {"raster": np.zeros(values.shape[:2], np.float32), "diag": {}}

    DEVICES["capture_wtmm"] = Capture()
    chain = Chain((DeviceRef("capture_wtmm", _WTMM),
                   DeviceRef("chain_holder", {"cutoff": 0.0}))).materialized()
    layer = Layer(layer_id=1, name="L", source_id="kam64", chain=chain)
    cache = Cache()
    resolve_output(layer, _kam64(), cache, "picked")
    raw = cache.get(resolve(layer, _kam64(), cache).analysis_key)
    np.testing.assert_array_equal(seen["kept_lines"], np.flatnonzero(~_dropped(raw, 0.0)))
    assert len(seen["keeps"]) == len(raw["extrema"])


# ------------------------------------------------------------------ T10 cutoff_max

@pytest.fixture(scope="module")
def stack():
    return WTMM2D().compute(_kam64(), dict(defaults_for(WTMM2D()), **_WTMM))


def _bare(stack):
    return {k: v for k, v in stack.items() if k not in ("chain_product", "_selection")}


def test_the_upper_bound_is_pass_all_at_its_default(stack):
    p = validate_params(ChainHolderFilter(), {"cutoff": -1.0})
    assert p["cutoff_max"] == 10.0
    with_key = ChainHolderFilter().apply(_bare(stack), p)
    without = ChainHolderFilter().apply(_bare(stack), {"cutoff": -1.0, "estimator": "ols"})
    assert len(with_key["chains"]) == len(without["chains"])


def test_a_band_keeps_cutoff_to_cutoff_max_on_both_branches(stack, monkeypatch):
    from dynamix.core import chain_product
    from dynamix.core.chain_product import materialize_selection, selection_of

    band = {"cutoff": -0.5, "cutoff_max": 0.3, "estimator": "ols"}
    h = chain_stats.stats_for(stack["chains"], "ols")
    want = int(np.sum(np.isfinite(h) & (h >= -0.5) & (h <= 0.3)))
    assert 0 < want < len(stack["chains"])
    out = ChainHolderFilter().apply(_bare(stack), band)
    assert len(out["chains"]) == want
    kept = chain_stats.stats_for(out["chains"], "ols")
    assert kept.min() >= -0.5 and kept.max() <= 0.3
    monkeypatch.setattr(chain_product, "_SELECTION_ENABLED", True)
    res = chain_product.attach_chain_product(dict(stack))
    assert selection_of(res) is not None
    assert len(materialize_selection(ChainHolderFilter().apply(res, band))["chains"]) == want


def test_the_upper_bound_hints_its_range_and_never_snaps(stack):
    out = ChainHolderFilter().apply(_bare(stack), {"cutoff": -3.0, "estimator": "ols"})
    hints = ChainHolderFilter().data_hints(out, {"cutoff": -3.0, "cutoff_max": 10.0,
                                                 "estimator": "ols"})
    lo, hi, snap = hints["cutoff_max"]
    assert (lo, hi) == hints["cutoff"][:2] and snap == 10.0
    low = ChainHolderFilter().data_hints(out, {"cutoff": -3.0, "cutoff_max": -5.0,
                                               "estimator": "ols"})["cutoff_max"]
    assert low[0] == -5.0 and low[2] == -5.0          # current never below the hint's floor


def test_an_old_chain_without_the_bound_loads_to_it_and_keeps_its_key(builtins):
    from dynamix.engine.resolve import selection_recipe

    old = Chain.from_payload({"steps": [{"device": "wtmm2d", "params": {}},
                                        {"device": "chain_holder",
                                         "params": {"cutoff": 0.2, "estimator": "ols"}}]})
    assert old.steps[1].params["cutoff_max"] == 10.0
    layer = Layer(layer_id=1, name="L", source_id="s", chain=old)
    recipe = selection_recipe(layer)
    assert recipe == [["chain_holder", {"cutoff": 0.2, "estimator": "ols"}]]
    assert json.dumps(recipe, sort_keys=True) == json.dumps(
        [["chain_holder", {"cutoff": 0.2, "estimator": "ols"}]], sort_keys=True)


# ------------------------------------------------------------------ T7 selection does what it says

@pytest.fixture
def _one_thread_fftw(monkeypatch):
    """The reconstruction's 64-bit FFTW on one thread: at 256^2 its threads cost more than the
    transforms."""
    from dynamix.core import fft_policy

    monkeypatch.setattr(fft_policy, "_DOUBLE", fft_policy._PyFFTW(64, threads=1))


def _mosaic(n, cells, seed):
    """Periodic Voronoi cells: the label field and each pixel's distance to a cell boundary."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    c = rng.uniform(0, n, (cells, 2))
    dy = (y[..., None] - c[:, 0] + n / 2) % n - n / 2
    dx = (x[..., None] - c[:, 1] + n / 2) % n - n / 2
    lab = (dy ** 2 + dx ** 2).argmin(-1)
    edge = (lab != np.roll(lab, 1, 0)) | (lab != np.roll(lab, 1, 1))
    return lab, ndimage.distance_transform_edt(~edge), rng


def _fbm(n, H, rng):
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :])
    amp = np.zeros_like(k)
    amp[k > 0] = k[k > 0] ** -(H + 1.0)
    return np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))


def _analysed(values):
    from dynamix.model.device import defaults_for

    n = values.shape[0]
    field = RasterField(name="t7", values=values, frame=LocalFrame(units="px"),
                        x_axis=np.arange(float(n)), y_axis=np.arange(float(n)))
    params = dict(defaults_for(WTMM2D()), fracint_alpha=0.0, edge="periodic", border_cut="none")
    return WTMM2D().compute(field, params), params


def _line_h(raw, dist, min_len):
    lines = raw["chains"]
    h = chain_stats.stats_for(lines, "ols")
    ok = np.isfinite(h) & np.array([len(c["x"]) >= min_len for c in lines])
    d0 = np.array([dist[int(c["y"][0]), int(c["x"][0])] for c in lines])
    return h, ok, d0


#: Pinned on first green (atoms, max_iter 300, not converged; the detail's SNR on the edge band
#: against the steps' own detail in dB, and the in-cell variance of the detail over the
#: texture's own): the step band carries the steps and drops most of the texture, the texture
#: band the reverse.
_BANDS = {(-0.25, 0.25): (-1.28, 0.267), (0.35, 0.65): (-1.90, 0.617)}


@pytest.mark.usefixtures("_one_thread_fftw")
def test_an_h_band_rebuilds_its_singularity_class():
    """A 256^2 periodic mosaic of 5 sharp-stepped cells plus an fBm texture (H = 0.5) inside
    them, the step contrast the texture's increment at the top scale, analysed at eta = 0 and
    s = 0 on the default ladder. Lines of 3 levels or more do not separate (the texture's lines
    read h near 0 as the steps' do: medians -0.01 and -0.02); lines across the whole ladder do
    (0.21 against 0.57), so the bands select among those. Rebuilt from h in [-0.25, 0.25] the
    steps return and the texture's variance falls; from [0.35, 0.65] the reverse."""
    from dynamix.core import fft_policy
    from dynamix.core import maxima_recon as mr
    from dynamix.devices.wtmm import smoother_params

    fft_policy.configure("fftw", 64)
    n = 256
    lab, dist, rng = _mosaic(n, 5, 7)
    fbm = _fbm(n, 0.5, rng)
    lag = int(round(6.0 / 0.86 * 2 ** 2.75))
    fbm /= np.std(np.roll(fbm, lag, 1) - fbm)
    steps = rng.normal(0.0, 1.0, 5)[lab]
    f0 = steps + fbm
    raw, params = _analysed(f0)
    n_levels = len(raw["scales"])
    h, ok, d0 = _line_h(raw, dist, 3)
    assert abs(np.median(h[ok & (d0 <= 2)]) - np.median(h[ok & (d0 > 20)])) < 0.1
    h, ok, d0 = _line_h(raw, dist, n_levels)
    assert np.median(h[ok & (d0 <= 2)]) < 0.25 < 0.35 < np.median(h[ok & (d0 > 20)])

    op = mr.MaximaFrame((n, n), raw["scales"], params["wavelet"], smoother_params(params),
                        params["n_voice"], raw["params"]["pad"], raw["params"]["pad_mode"])
    _S, fc = op.coarse(f0, "low_pass")
    _S, sc = op.coarse(steps, "low_pass")
    _S, tc = op.coarse(fbm, "low_pass")
    band, inside = dist <= 2, dist > 20
    got = {}
    for (lo, hi), (edge_db, texture) in _BANDS.items():
        kept = np.flatnonzero(ok & (h >= lo) & (h <= hi))
        img, diag = mr.reconstruct(f0, recon_masks(raw, None, kept, "spans", False), op,
                                   max_iter=300)
        assert diag["status"] == "not converged"
        got[lo] = (mr._snr_db((steps - sc)[band], (img - fc)[band]),
                   np.var((img - fc)[inside]) / np.var((fbm - tc)[inside]))
        assert got[lo][0] == pytest.approx(edge_db, abs=0.02)
        assert got[lo][1] == pytest.approx(texture, abs=0.003)
    assert got[-0.25][0] > got[0.35][0] and got[-0.25][1] < got[0.35][1]


def test_a_blurred_steps_lines_read_inside_the_texture_band_on_the_default_ladder():
    """The mosaic's steps blurred by a 2 px Gaussian, no texture: its lines of 3 levels or more
    near the boundaries read a median h of 0.65 on the default ladder (pinned on first green),
    inside the texture band, where a sharp step reads 0."""
    from scipy import ndimage

    lab, dist, rng = _mosaic(256, 10, 7)
    blurred = ndimage.gaussian_filter(rng.normal(0.0, 2.0, 10)[lab], 2.0, mode="wrap")
    raw, _params = _analysed(blurred)
    h, ok, d0 = _line_h(raw, dist, 3)
    assert np.median(h[ok & (d0 <= 2)]) == pytest.approx(0.654, abs=0.02)
