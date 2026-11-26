# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The CWT leaders device (spec 30 §5): the scaling laws on fields with a known answer, the
stage-reuse law, the maxima measure, the ROI law and the Samples contract."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import fbm2d
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField


def _field(values, name="f"):
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    return RasterField(name=name, values=values, frame=LocalFrame(),
                       x_axis=np.arange(nx, dtype=np.float64), y_axis=np.arange(ny, dtype=np.float64))


def _params(dev, **over):
    from dynamix.model.device import defaults_for

    p = defaults_for(dev)
    p.update({"wavelet": "gaussian", "n_oct": 4, "a_min": 1.0, "edge": "reflect", "p": 0.0})
    p.update(over)
    return p


def _zeta(res, qs, set_name="cwt-leaders"):
    """The structure-function slopes ζ(q) over the device's own fit range: log of the mean of
    L^q over the valid pixels against log a."""
    s = res["samples"]["sets"][set_name]
    lo, hi = res["samples"]["fit_range"]
    scales = np.asarray(res["scales"])
    use = [j for j, a in enumerate(scales) if lo <= a <= hi]
    out = {}
    for q in qs:
        logs = [np.log(np.mean(s["values"][j][s["valid"][j]].astype(np.float64) ** q)) for j in use]
        out[q] = float(np.polyfit(np.log(scales[use]), logs, 1)[0])
    return out


@pytest.fixture
def builtins(clean_registry):
    from dynamix.devices import register_builtin_devices

    register_builtin_devices()
    return clean_registry


@pytest.fixture
def dev(builtins):
    return builtins["cwt_leaders"]


@pytest.mark.parametrize("H", [0.3, 0.7])
def test_fbm_gives_linear_zeta_with_slope_h(dev, H):
    """ζ(q) = qH for fractional Brownian motion: the leaders' structure functions over the fit
    range, for q of both signs; finite size on 512² sets the tolerance."""
    res = dev.compute(_field(fbm2d(512, H, seed=3)), _params(dev))
    z = _zeta(res, (-1.0, 1.0, 2.0))
    for q, zeta in z.items():
        # the log of a mean is biased low by its variance, more at large |q| and at the coarse
        # end where the independent discs are few (spec 30 §2): the tolerance grows with |q|
        assert zeta == pytest.approx(q * H, abs=0.1 * max(1.0, abs(q))), (q, zeta, z)


def test_negative_moments_are_finite_on_noisy_fbm(dev):
    rng = np.random.default_rng(0)
    f = fbm2d(256, 0.5, seed=1) + 0.05 * rng.standard_normal((256, 256))
    res = dev.compute(_field(f), _params(dev, n_oct=3))
    s = res["samples"]["sets"]["cwt-leaders"]
    for q in (-10.0, -4.0, -1.0):
        for j, a in enumerate(res["scales"]):
            m = np.mean(s["values"][j][s["valid"][j]].astype(np.float64) ** q)
            assert np.isfinite(m) and m > 0, (q, a)


@pytest.mark.parametrize("h,operator,wavelet", [(0.3, "gradient", "gaussian"), (0.6, "gradient", "gaussian"),
                                                (0.3, "none", "mexican"), (0.6, "none", "mexican")])
def test_an_isotropic_cusp_returns_its_own_exponent_at_the_centre(dev, h, operator, wavelet):
    """|x − x₀|^h: the leader at x₀ scales as a^h, so the h-map's centre reads h. This also pins
    the stage's L¹ normalisation (an L² stage would read h + 1) for both operators."""
    n = 512                                   # four scales keep their 16 independent discs
    y, x = np.mgrid[:n, :n] - n / 2 + 0.5
    r = np.hypot(x, y)
    res = dev.compute(_field(r ** h), _params(dev, operator=operator, wavelet=wavelet))
    c = n // 2
    centre = np.nanmean(res["h_map"][c - 2:c + 2, c - 2:c + 2])
    assert centre == pytest.approx(h, abs=0.06), (centre, res["record"]["fit_range"])


def test_a_leaders_run_after_a_wtmm_run_reuses_the_cwt_stage(dev, builtins):
    wtmm = builtins["wtmm2d"]
    from dynamix.model.device import defaults_for

    f = _field(fbm2d(128, 0.5, seed=2), name="shared")
    cache: dict = {}
    wp = defaults_for(wtmm)
    wp.update({"wavelet": "gaussian", "n_oct": 4, "n_voice": 1, "a_min": 1.0, "edge": "reflect"})
    wtmm.compute(f, wp, stage_cache=cache)
    res = dev.compute(f, _params(dev), stage_cache=cache)
    assert res["record"]["cwt_cache_hits"] == ["cwt"]


def test_the_maxima_measure_covers_only_the_wtmms_maxima(dev):
    f = _field(fbm2d(128, 0.5, seed=4), name="maxima")
    cache: dict = {}
    every = dev.compute(f, _params(dev, n_oct=3), stage_cache=cache)
    only = dev.compute(f, _params(dev, n_oct=3, measure="wtmm"), stage_cache=cache)
    assert only["record"]["cwt_cache_hits"] == ["cwt"]            # the shared stage again
    smaller_somewhere = False
    for j in range(len(every["scales"])):
        n_every, n_only = every["_valid"][j].sum(), only["_valid"][j].sum()
        # a disc with no maximum inside has no leader; on a dense field most discs have one
        assert 0 < n_only <= n_every, (j, n_only, n_every)
        # a sup over a subset never exceeds the sup over the set
        both = every["_valid"][j] & only["_valid"][j]
        assert np.all(only["_leaders"][j][both] <= every["_leaders"][j][both] + 1e-6)
        smaller_somewhere |= bool(np.any(only["_leaders"][j][both] < every["_leaders"][j][both] - 1e-6))
    assert smaller_somewhere
    # the result carries the maxima it measured, one level per scale, so the views draw them at the
    # scale shown; the measure over every pixel has none
    assert every["extrema"] == [] and len(only["extrema"]) == len(only["scales"])
    for j, level in enumerate(only["extrema"]):
        pts = set(zip(np.asarray(level["x"]).tolist(), np.asarray(level["y"]).tolist()))
        assert pts == {(int(c), int(r)) for r, c in np.argwhere(only["_support"][j])}


def test_a_region_equals_the_whole_field_cut_to_it(dev):
    """The ROI law: the region's leaders are the whole field's inside the region, to the float32
    tolerance of the 1 % of the kernel's energy that lies beyond R99 (spec 30 §3.4)."""
    from dynamix.roi.runner import run_on_region

    f = _field(fbm2d(192, 0.5, seed=5), name="roi")
    params = _params(dev, n_oct=3)
    m = dev.roi_margin(params)
    assert m > 0
    r, c, h, w = 64, 70, 48, 40
    whole = dev.compute(f, params)
    got = run_on_region([(dev, params)], f, (r, c, h, w))
    assert got["_shape"] == (h, w) and got["_leaders"].shape[1:] == (h, w)
    for j in range(len(whole["scales"])):
        ref = whole["_leaders"][j, r:r + h, c:c + w]
        np.testing.assert_allclose(got["_leaders"][j], ref, rtol=2e-3, atol=1e-4)


def test_a_region_on_the_maxima_measure_carries_its_maxima_cut_to_it(dev):
    """The region's result keeps the per-scale maxima inside the region, region-local, one level
    per scale, the pixels its own support marks."""
    from dynamix.roi.runner import run_on_region

    f = _field(fbm2d(192, 0.5, seed=5), name="roi")
    params = _params(dev, n_oct=3, measure="wtmm")
    r, c, h, w = 64, 70, 48, 40
    got = run_on_region([(dev, params)], f, (r, c, h, w))
    assert got["_shape"] == (h, w) and len(got["extrema"]) == len(got["scales"])
    for j, level in enumerate(got["extrema"]):
        x, y = np.asarray(level["x"]), np.asarray(level["y"])
        assert x.size > 0 and x.min() >= 0 and x.max() < w and y.min() >= 0 and y.max() < h
        pts = set(zip(x.tolist(), y.tolist()))
        assert pts == {(int(cc), int(rr)) for rr, cc in np.argwhere(got["_support"][j])}


def test_the_sample_sets_reach_the_windows_with_their_weights(dev):
    from dynamix.model.samples import has_sample_sets, sample_sets

    res = dev.compute(_field(fbm2d(128, 0.5, seed=6)), _params(dev, n_oct=3, p=2.0))
    assert has_sample_sets(res)
    sets = sample_sets(res)
    assert "CWT leaders" in sets and "CWT p-leaders" in sets
    cells = res["samples"]["cells"]
    for j, (mods, weight) in enumerate(zip(sets["CWT leaders"]["mods"], sets["CWT leaders"]["weights"])):
        assert mods.size == int(res["_valid"][j].sum()) and np.all(np.isfinite(mods))
        assert weight == pytest.approx(cells[j] / mods.size)
    assert res["samples"]["fit_range"] == res["record"]["fit_range"]


def test_the_lazy_outputs_and_the_reading(dev):
    res = dev.compute(_field(fbm2d(96, 0.5, seed=7)), _params(dev, n_oct=3, p=2.0))
    for name in ("leader", "p_leader"):
        out = dev.compute_output(name, None, res, _params(dev), fetch=None, level=1)
        assert out["raster"].shape == (96, 96) and out["diag"]["level"] == 1
        assert out["diag"]["radius_px"] == pytest.approx(res["_radii"][1])
    text = dev.reading(res, _params(dev))
    assert "gradient of gaussian" in text and "R " in text and "p = 2" in text
    with pytest.raises(ValueError, match="p_leader"):
        dev.compute_output("p_leader", None, dev.compute(_field(fbm2d(64, 0.5)), _params(dev, n_oct=2)),
                           _params(dev), fetch=None)


def test_sup_from_and_radius_k_do_not_move_zeta_beyond_its_error(dev):
    f = _field(fbm2d(512, 0.5, seed=8))
    base = _zeta(dev.compute(f, _params(dev)), (1.0, 2.0))
    cut = _zeta(dev.compute(f, _params(dev, sup_from=1)), (1.0, 2.0))
    wide = _zeta(dev.compute(f, _params(dev, radius_k=2.0)), (1.0, 2.0))
    for q in (1.0, 2.0):
        assert abs(cut[q] - base[q]) < 0.1 and abs(wide[q] - base[q]) < 0.1, (q, base, cut, wide)


# ----------------------------------------------------------- the edge rule and the cell count


def _step(n: int) -> np.ndarray:
    """A single step edge down the middle column of an n-square: one line of maxima."""
    return (np.arange(n)[None, :] >= n // 2).astype(np.float64) * np.ones((n, 1))


def test_the_valid_mask_is_the_wtmms_own_edge_group_with_no_shrink(dev):
    """Under reflect padding with no Border cut every pixel carries a leader at every scale: the
    disc sup over the frame is what the kernel computes, a mirrored coefficient is attenuated and
    a sup forgives it, so no validity shrink of R(a) + the reach is taken off the border. The
    cell count is then the whole domain's discs, A / πR², and equals N_eff."""
    res = dev.compute(_field(fbm2d(64, 0.5, seed=9)), _params(dev, n_oct=3))
    assert all(v.all() for v in res["_valid"])
    assert "shrink_px" not in res["record"]["edge"]
    for j, r in enumerate(res["_radii"]):
        assert res["samples"]["cells"][j] == pytest.approx(64 * 64 / max(np.pi * r * r, 1.0))
        assert res["record"]["n_eff"][j] == pytest.approx(res["samples"]["cells"][j])


def test_the_border_cut_knob_restores_the_conservative_mask(dev):
    """The Border cut of the WTMM's edge group masks the leaders as it drops the WTMM's maxima:
    a pixel is valid when its distance to every edge is at least the cut's width at that scale
    (``k × scale`` with k = 2, per scale, here)."""
    res = dev.compute(_field(fbm2d(64, 0.5, seed=9)),
                      _params(dev, n_oct=3, border_cut="k_scale", border_k=2.0, border_scope="per_scale"))
    y, x = np.mgrid[:64, :64]
    inside = np.minimum.reduce([x, y, 63 - x, 63 - y])
    for j, a in enumerate(res["scales"]):
        np.testing.assert_array_equal(res["_valid"][j], inside >= 2.0 * a)
    assert res["record"]["edge"]["borders_px"] == pytest.approx([2.0 * a for a in res["scales"]])


def test_the_maxima_measure_sums_one_term_per_wtmmm(dev):
    """The maxima measure's partition sums run over each scale's WTMMM, the points the WTMM's own
    sums count (the author's rule, superseding Jaffard's occupied-disc count): the sample set is the
    leaders read at the valid WTMMM, one term each, the count their number, and the windows weight
    them by one. On a textureless step edge every point of the line is a WTMMM (the ties pass), so
    the count and the modulus are constant in scale and τ(q) reads the count's own exponent."""
    from dynamix.core import leaders
    from dynamix.core.wtmm_backend import get_backend
    from dynamix.model.samples import sample_sets

    n = 256
    res = dev.compute(_field(_step(n)), _params(dev, n_oct=4, measure="wtmm"))     # 7 … 56 px
    assert res["record"]["sampling"].startswith("one term per WTMMM")
    points = get_backend("python").single_maxima2d(res["extrema"])
    s = res["samples"]["sets"]["cwt-leaders"]
    for j, pt in enumerate(points):
        x_, y_ = np.asarray(pt["x"], int), np.asarray(pt["y"], int)
        kept = res["_valid"][j][y_, x_]
        assert 0 < kept.sum() < 0.5 * n * n and res["samples"]["cells"][j] == float(kept.sum())
        assert s["values"][j].shape == (int(kept.sum()),) and s["valid"][j].all()
        np.testing.assert_array_equal(s["values"][j], res["_leaders"][j][y_[kept], x_[kept]])
        assert s["sup_scale"][j].shape == s["values"][j].shape
    assert all(w == pytest.approx(1.0) for w in sample_sets(res)["CWT leaders"]["weights"])
    table = leaders.tables(res["samples"], [0.0, 1.0, 2.0])["cwt-leaders"]
    np.testing.assert_allclose(table["N_a"], res["samples"]["cells"], rtol=1e-9)
    fit = leaders.structure_fit(table, 2.0, 6.0)
    counts = np.polyfit(np.log2(res["scales"]), np.log2(res["samples"]["cells"]), 1)[0]
    assert fit["tau"][0] == pytest.approx(counts, abs=0.15), (fit["tau"], counts)   # τ(0): the count's exponent


def test_a_region_counts_its_own_wtmmm(dev):
    """A region's sample sets are its own WTMMM, region-local and inside its valid mask, one term each."""
    from dynamix.core.wtmm_backend import get_backend
    from dynamix.roi.runner import run_on_region

    f = _field(_step(128), name="roi-maxima")
    got = run_on_region([(dev, _params(dev, n_oct=3, measure="wtmm"))], f, (40, 44, 32, 36))
    points = get_backend("python").single_maxima2d(got["extrema"])
    s = got["samples"]["sets"]["cwt-leaders"]
    for j, pt in enumerate(points):
        x_, y_ = np.asarray(pt["x"], int), np.asarray(pt["y"], int)
        assert x_.size and x_.max() < 36 and y_.max() < 32
        kept = got["_valid"][j][y_, x_]
        assert got["samples"]["cells"][j] == float(kept.sum()) == got["record"]["n_eff"][j]
        np.testing.assert_array_equal(s["values"][j], got["_leaders"][j][y_[kept], x_[kept]])


def test_the_result_carries_structure_tables_for_the_partition_functions_window(clean_registry):
    """A leaders result opens the Partition functions window like the moment route's: its
    samples become one structure-function table in the partition schema at the WTMM's default
    moment orders (the same grid a default WTMM run fits), the same table under both keys."""
    import numpy as np
    from conftest import fbm2d, make_field
    from dynamix.core.leaders import tables
    from dynamix.devices import register_builtin_devices
    from dynamix.model.device import defaults_for, get_device

    register_builtin_devices()
    dev = get_device("cwt_leaders")
    params = dict(defaults_for(dev), wavelet="gaussian", n_oct=3, a_min=1.0, edge="reflect", p=0.0)
    res = dev.compute(make_field(fbm2d(96, 0.5, seed=12)), params)
    assert res["hd_kind"] == "structure" and res["hd_std"] is res["hd_cmax"]
    assert res["hd_source"] == "CWT leaders"
    q = np.arange(-3.0, 6.0 + 1e-9, 0.5)
    expected = tables(res["samples"], q)["cwt-leaders"]
    np.testing.assert_allclose(res["hd_std"]["q_list"], q)
    np.testing.assert_allclose(res["hd_std"]["tau_qa"], expected["tau_qa"], equal_nan=True)
    np.testing.assert_allclose(res["hd_std"]["log2_scales"], np.log2(res["scales"]))


def test_the_maxima_measure_reads_fbm_with_the_bump_weighted_p_leader(dev):
    """Before spec 30 §3.8 the maxima measure published no p-leaders: a disc mean over the sparse
    skeleton read c₁ = −0.04 for an fBm of H = 0.3. With each maximum weighted by the area it
    represents (§3.8, the author's construction) the per-octave increment of log2 S(1, a) is H, read
    at the partition-function level, and the set is published."""
    res = dev.compute(_field(fbm2d(256, 0.3, seed=2)), _params(dev, n_oct=3, measure="wtmm", p=2.0))
    assert res["_p_leaders"] is not None and "cwt-p-leaders" in res["samples"]["sets"]
    a, levels = _levels(res, (1.0,), "cwt-p-leaders")
    octaves = np.log2(a[-1] / a[0])
    assert octaves >= 1.0, a
    assert (levels[1.0][-1] - levels[1.0][0]) / octaves == pytest.approx(0.3, abs=0.15), levels


def test_missing_pixels_and_everything_their_reach_touches_are_not_data(dev):
    """The transform fills a missing pixel; every leader whose disc or kernel reaches one reads
    that fill, so those pixels leave every scale's valid set (1 % missing moved c₁ by 0.03)."""
    x = fbm2d(128, 0.5, seed=7)
    x[56:72, 56:72] = np.nan
    res = dev.compute(_field(x), _params(dev, n_oct=3))
    y, x_ = np.mgrid[:128, :128]
    dist = np.hypot(np.maximum.reduce([56 - y, 0 * y, y - 71]), np.maximum.reduce([56 - x_, 0 * x_, x_ - 71]))
    for j, v in enumerate(res["_valid"]):
        reach = res["record"]["radii_px"][j] + res["record"]["energy_radius_per_scale"] * res["scales"][j]
        assert not v[dist <= reach - 1].any()
        assert v[dist > reach + 1].any() or reach > 40


def test_a_continuous_sets_counts_and_sigmas_are_its_independent_discs(dev):
    """A CWT set's pixels are correlated within one disc: N_a is the disc count, not the pixel
    count, and the σ's widen by √(pixels / discs) (they were 15–40 times too small)."""
    from dynamix.core import leaders as L

    res = dev.compute(_field(fbm2d(128, 0.5, seed=5)), _params(dev, n_oct=3))
    s = res["samples"]["sets"]["cwt-leaders"]
    pixels = np.array([int(np.isfinite(np.asarray(v)[np.asarray(m)]).sum()) for v, m in zip(s["values"], s["valid"])])
    discs = np.asarray(s.get("cells", res["samples"]["cells"]), dtype=np.float64)
    t = L.tables(res["samples"], [2.0])["cwt-leaders"]
    np.testing.assert_allclose(t["N_a"], discs, rtol=1e-9)
    raw = L.partition_table(s["values"], s["valid"], [2.0], discs, scales=res["samples"]["scales"])
    np.testing.assert_allclose(t["sigma_tau_qa"], raw["sigma_tau_qa"] * np.sqrt(pixels / discs)[None, :], rtol=1e-9)


# ------------------------------------------------- the p-leaders on the maxima measure (spec 30 §3.8)

def _levels(res, qs, set_name):
    """log2 of the mean of L^q over the valid pixels, per scale inside the device's fit range: the
    partition-function levels themselves, never a fitted spectrum."""
    s = res["samples"]["sets"][set_name]
    lo, hi = res["samples"]["fit_range"]
    scales = np.asarray(res["scales"])
    use = [j for j, a in enumerate(scales) if lo <= a <= hi]
    out = {}
    for q in qs:
        out[q] = np.array([np.log2(np.mean(s["values"][j][s["valid"][j]].astype(np.float64) ** q)) for j in use])
    return scales[use], out


def _cascade_density(n_levels=8, seed=0):
    """A 2-D binomial cascade density (test_leaders' construction): four quadrant weights permuted per cell."""
    rng = np.random.default_rng(seed)
    w = np.array([0.1, 0.2, 0.3, 0.4])
    mu = np.ones((1, 1))
    for _ in range(n_levels):
        ny, nx = mu.shape
        perm = np.stack([rng.permutation(w) for _ in range(ny * nx)]).reshape(ny, nx, 2, 2)
        mu = (mu[:, :, None, None] * perm).transpose(0, 2, 1, 3).reshape(2 * ny, 2 * nx)
    return mu / mu.mean()


def test_p_leaders_exist_on_the_maxima_measure_and_their_output_draws(dev):
    """The author's construction (spec 30 §3.8): on the WTMM maxima each maximum stands for its bump, so
    the p-leader is the bump-weighted L^p sum over the maxima in the cylinder; the device computes it,
    publishes its sample set, draws its output, and no longer warns that p-leaders need every pixel."""
    res = dev.compute(_field(fbm2d(256, 0.6, seed=1)), _params(dev, n_oct=3, measure="wtmm", p=2.0))
    assert res["_p_leaders"] is not None and "cwt-p-leaders" in res["samples"]["sets"]
    assert not any("defined on every coefficient" in w for w in res["warnings"])
    assert "maxima" in res["record"]["p_leader"] and np.isfinite(res["record"]["eta_p"])
    out = dev.compute_output("p_leader", None, res, _params(dev, measure="wtmm", p=2.0), fetch=None, level=1)
    assert out["raster"].shape == (256, 256) and np.isfinite(out["raster"]).any()


@pytest.mark.parametrize("dataset", ["fbm 0.4", "fbm 0.7", "cascade"])
def test_the_maxima_p_leader_matches_the_dense_one_at_the_partition_function_level(dev, dataset):
    """Sparse against dense, compared where fitting biases cannot enter: log2 S(q, a) scale by scale.
    The bump sum stands in for the disc integral up to a constant per q, so the level difference must
    be flat across the scales, and the increment over the fit range (the exponent read without a fit)
    must agree; on fBm that increment per octave is qH for both."""
    if dataset.startswith("fbm"):
        H = float(dataset.split()[1])
        values, operator = fbm2d(512, H, seed=5), "gradient"
    else:
        H, values, operator = None, _cascade_density(9, seed=2), "none"
    dense = dev.compute(_field(values), _params(dev, p=2.0, operator=operator, measure="leaders"))
    sparse = dev.compute(_field(values), _params(dev, p=2.0, operator=operator, measure="wtmm"))
    for q in (1.0, 2.0, 3.0):
        a_d, ld = _levels(dense, (q,), "cwt-p-leaders")
        a_s, ls = _levels(sparse, (q,), "cwt-p-leaders")
        common = np.intersect1d(a_d, a_s)
        assert common.size >= 4, (a_d, a_s)
        d = ld[q][np.isin(a_d, common)]
        s = ls[q][np.isin(a_s, common)]
        diff = s - d
        octaves = np.log2(common[-1] / common[0])
        assert np.ptp(diff) <= 0.15 * q * max(octaves, 1.0), (dataset, q, diff)          # a constant offset
        assert abs((s[-1] - s[0]) - (d[-1] - d[0])) <= 0.15 * q * octaves, (dataset, q, s, d)
        if H is not None:
            assert (s[-1] - s[0]) / octaves == pytest.approx(q * H, abs=0.15 * q), (dataset, q, s)


def test_the_sample_lattice_applies_to_the_dense_measure_only(dev):
    """The lattice knob samples the dense field; on the maxima measure the WTMMM are the samples, so
    the knob does not apply (hidden by the zone) and a value set on it changes nothing there."""
    p = next(q for q in dev.params if q.name == "sample_stride")
    assert p.active_when == ("measure", ("leaders",))
    f = _field(fbm2d(64, 0.5, seed=3))
    a = dev.compute(f, _params(dev, n_oct=2, measure="wtmm"))
    b = dev.compute(f, _params(dev, n_oct=2, measure="wtmm", sample_stride=1.0))
    assert a["samples"]["cells"] == b["samples"]["cells"]
    for j in range(len(a["scales"])):
        np.testing.assert_array_equal(a["_valid"][j], b["_valid"][j])


def test_the_p_leader_output_message_is_truthful(dev):
    """p = 0 means no p-leaders on either measure, and the message says p = 0; nothing else raises."""
    for measure in ("leaders", "wtmm"):
        res = dev.compute(_field(fbm2d(64, 0.5)), _params(dev, n_oct=2, measure=measure))
        with pytest.raises(ValueError, match=r"p_leader.*p = 0"):
            dev.compute_output("p_leader", None, res, _params(dev, measure=measure), fetch=None)


# ------------------------------------- the dyadic p-leader theory translated to the cylinder (spec 30 §3.9)

def _increment(levels, scales):
    """The per-octave increment of a level curve over its range: the exponent read without a fit."""
    return float((levels[-1] - levels[0]) / np.log2(scales[-1] / scales[0]))


def _frac_integrate(values, order):
    """I^s of a periodic field on the torus: Fourier amplitude |k|^{-s} (the signal's fractional integration of
    order s, the app's "Input integration s" and Jaffard–Melot's covariance variable, which is not the stage's
    lift η of the coefficients)."""
    v = np.asarray(values, dtype=np.float64)
    k = 2 * np.pi * np.fft.fftfreq(v.shape[0])
    ky, kx = np.meshgrid(k, k, indexing="ij")
    kk = np.hypot(kx, ky)
    kk[0, 0] = 1.0
    gain = kk ** (-order)
    gain[0, 0] = 0.0
    out = np.real(np.fft.ifft2(np.fft.fft2(v - v.mean()) * gain))
    return out / out.std()


def test_the_p_leader_tends_to_the_leader_as_p_grows(dev):
    """T^p_α → C^α as p → ∞ (Jaffard, Abry & Wendt 2016): the cylinder's L^p mean tends to its supremum, so at
    large p the p-leader and the leader levels differ by a constant across the scales and their increments
    agree; at p = 1 they need not."""
    f = _field(fbm2d(512, 0.5, seed=11))
    res = dev.compute(f, _params(dev, p=8.0))
    a_l, ll = _levels(res, (1.0, 2.0), "cwt-leaders")
    a_p, lp = _levels(res, (1.0, 2.0), "cwt-p-leaders")
    assert np.array_equal(a_l, a_p)
    for q in (1.0, 2.0):
        diff = lp[q] - ll[q]
        assert np.ptp(diff) <= 0.1 * q * np.log2(a_l[-1] / a_l[0]), (q, diff)
        assert abs(_increment(lp[q], a_p) - _increment(ll[q], a_l)) <= 0.1 * q


@pytest.mark.parametrize("dataset,order", [("fbm 0.4", 0.3), ("fbm 0.2", 0.5), ("cascade", 0.5)])
def test_the_p_exponent_is_covariant_under_fractional_integration_of_the_signal(dev, dataset, order):
    """h_p(I^s f) = h_p(f) + s for the T^p_α spaces (Jaffard & Melot 2005): integrating the SIGNAL by s shifts
    the p-leaders' per-octave increment of log2 S(q, a) by qs, read at the partition-function level. This is
    the covariance the dyadic p-leaders inherit from the spaces; the cylinder must inherit it too.

    The gradient of the Gaussian has one vanishing moment, so the lifted field must stay under H ≈ 0.7 for it
    to read the shift in full; operator "none" with the Gaussian is the mass kernel, which has none and reads
    no covariance at all (it is the box reading of a measure, spec 30 §3.9)."""
    if dataset.startswith("fbm"):
        values, eta = fbm2d(512, float(dataset.split()[1]), seed=12), 0.0
    else:
        # a density is not uniformly L^p-regular (η(2) < 0 on the raw coefficients): the covariance is a
        # statement on the admissible range, so the same lift η = 1 is applied to both runs (it adds the same
        # qη per octave to each and cancels in the shift)
        values, eta = _cascade_density(9, seed=3), 1.0
    base = dev.compute(_field(values), _params(dev, p=2.0, operator="gradient", fracint_alpha=eta))
    lifted = dev.compute(_field(_frac_integrate(values, order)), _params(dev, p=2.0, operator="gradient", fracint_alpha=eta))
    assert base["record"]["eta_p"] > 0 and lifted["record"]["eta_p"] > 0, (base["record"]["eta_p"], lifted["record"]["eta_p"])
    for q in (1.0, 2.0):
        a0, l0 = _levels(base, (q,), "cwt-p-leaders")
        a1, l1 = _levels(lifted, (q,), "cwt-p-leaders")
        common = np.intersect1d(a0, a1)
        assert common.size >= 3
        s0 = l0[q][np.isin(a0, common)]
        s1 = l1[q][np.isin(a1, common)]
        shift = _increment(s1, common) - _increment(s0, common)
        assert shift == pytest.approx(q * order, abs=0.15 * q), (dataset, q, shift, s0, s1)


@pytest.mark.parametrize("dataset", ["fbm 0.4", "fbm 0.7", "cascade"])
def test_the_cylinder_p_leaders_agree_with_the_dyadic_ones_at_the_partition_function_level(dev, clean_registry, dataset):
    """The same field through the dyadic p-leaders (the 2016 definition on the sym4 pyramid) and through the
    cylinder: the per-octave increments of log2 S(q, a) agree over the common octaves. The two normalisations
    and neighbourhoods differ, so the levels may differ by a constant; the increments may not."""
    from dynamix.devices.wavelet_leaders import WaveletLeaders
    from dynamix.model.device import defaults_for
    if dataset.startswith("fbm"):
        values, gamma = fbm2d(512, float(dataset.split()[1]), seed=13), 0.0
    else:
        values, gamma = _cascade_density(9, seed=4), 1.0           # the same lift on both sides, see above
    cwt = dev.compute(_field(values), _params(dev, p=2.0, operator="gradient", fracint_alpha=gamma))
    dwt_dev = WaveletLeaders()
    dp = defaults_for(dwt_dev)
    dp.update({"p": 2.0, "gamma": gamma, "scale_min": 4, "scale_max": 64, "with_p_leaders": True})
    dwt = dwt_dev.compute(_field(values), dp)
    sd = dwt["samples"]["sets"]["p-leaders"]
    d_scales = np.asarray(dwt["scales"], float)
    for q in (1.0, 2.0):
        a_c, lc = _levels(cwt, (q,), "cwt-p-leaders")
        use = [j for j, a in enumerate(d_scales) if 4 <= a <= 64 and sd["valid"][j].sum() >= 16]
        ld = np.array([np.log2(np.mean(sd["values"][j][sd["valid"][j]].astype(np.float64) ** q)) for j in use])
        a_d = d_scales[use]
        lo, hi = max(a_c[0], a_d[0]), min(a_c[-1], a_d[-1])
        kc = (a_c >= lo) & (a_c <= hi)
        kd = (a_d >= lo) & (a_d <= hi)
        assert kc.sum() >= 2 and kd.sum() >= 2, (a_c, a_d)
        inc_c = _increment(lc[q][kc], a_c[kc])
        inc_d = _increment(ld[kd], a_d[kd])
        assert abs(inc_c - inc_d) <= 0.15 * q, (dataset, q, inc_c, inc_d)


def _radial(kind, n=512, s=2, h=0.5, beta=1.0):
    """A radial cusp r^h or chirp r^h sin(1/r^β) about the centre, r in units of the side, sampled with s × s
    pixel averaging."""
    yy, xx = np.indices((n * s, n * s))
    rr = np.hypot((yy + 0.5) / s - n / 2, (xx + 0.5) / s - n / 2) / n
    f = rr ** h if kind == "cusp" else rr ** h * np.sin(1.0 / rr ** beta)
    return f.reshape(n, s, n, s).mean(axis=(1, 3))


def _sup_scale_at_centre(dev, field, params):
    """The leader at the centre and the scale at which the cylinder's supremum is attained, per scale: the
    cylinder's own scale a_cyl of Arnéodo, Bacry, Jaffard & Muzy 1997 (eq. 57), by masking the disc."""
    from dynamix.core.wtmm_backend import run_cwt_stage
    backend, _, _ = dev._front(field, params)
    stage = run_cwt_stage(field, backend, operator="gradient")
    mod, scales = np.asarray(stage["mod"], np.float64), np.asarray(stage["scales"], float)
    radii = float(params["radius_k"]) * dev._c(params) * scales
    c = mod.shape[1] // 2
    yy, xx = np.indices(mod.shape[1:])
    dist = np.hypot(yy - c + 0.5, xx - c + 0.5)
    lead, a_star = np.zeros(len(scales)), np.zeros(len(scales))
    for j in range(len(scales)):
        inside = dist <= radii[j]
        best = (-np.inf, 0)
        for i in range(j + 1):
            v = float(np.max(np.where(inside, mod[i], -np.inf)))
            if v > best[0]:
                best = (v, i)
        lead[j], a_star[j] = best
    return scales, lead, scales[a_star.astype(int)]


def test_the_cylinder_carries_the_grand_canonical_pair_at_a_chirp_and_at_a_cusp(dev):
    """Arnéodo, Bacry, Jaffard & Muzy 1997: each cylinder carries its strongest coefficient and the scale a_cyl
    at which it sits; a cusp has a_cyl = a, a chirp r^h sin(1/r^β) has a_cyl ∝ a^{β+1}; D(h, β) is the Legendre
    transform in (q, p) of the two-parameter partition function (Theorem 6), and β = dh_s/ds − 1 under the
    signal's fractional integration of order s (their ε-primitive, Definition 3). On the cylinder: the leader at the centre reads h for both, the scale
    of the supremum reads 1 + β from its per-octave slope, and the signal's integration by s shifts the chirp's
    leader slope by s(1 + β) (spec 30 §3.10). Read where the chirp's ridge at the disc's edge is resolved."""
    order, lo, hi = 0.2, 28.0, 130.0
    params = _params(dev, operator="gradient", a_min=0.3, n_oct=7, n_voice=2, p=0.0, fit_min=lo, fit_max=hi)
    got = {}
    for kind in ("cusp", "chirp"):
        scales, lead, a_star = _sup_scale_at_centre(dev, _field(_radial(kind)), params)
        fit = (scales >= lo) & (scales <= hi)
        got[kind] = (_increment(np.log2(lead[fit]), scales[fit]), _increment(np.log2(a_star[fit]), scales[fit]))
    assert got["cusp"][0] == pytest.approx(0.5, abs=0.05), got
    assert got["cusp"][1] == pytest.approx(1.0, abs=0.05), got
    assert got["chirp"][0] == pytest.approx(0.5, abs=0.15), got
    assert got["chirp"][1] == pytest.approx(2.0, abs=0.3), got
    scales, lead, _ = _sup_scale_at_centre(dev, _field(_frac_integrate(_radial("chirp"), order)), params)
    fit = (scales >= lo) & (scales <= hi)
    lifted = _increment(np.log2(lead[fit]), scales[fit])
    assert lifted - got["chirp"][0] == pytest.approx(order * 2.0, abs=0.15), (lifted, got)


def test_the_device_keeps_the_scale_of_the_supremum_and_reads_beta_from_it(dev):
    """The device's supremum scale at the centre is the brute force's; the β output reads 0 at the cusp
    and about 1 at the chirp over the fit range; the leaders' sample set carries the supremum's scale."""
    from dynamix.model.samples import sample_sets
    lo, hi = 28.0, 130.0
    params = _params(dev, operator="gradient", a_min=0.3, n_oct=7, n_voice=2, p=0.0, fit_min=lo, fit_max=hi)
    c = 256
    for kind, want in (("cusp", 0.0), ("chirp", 1.0)):
        field = _field(_radial(kind))
        res = dev.compute(field, params)
        scales, _lead, a_star = _sup_scale_at_centre(dev, field, params)
        got = res["_sup_scale"][:, c - 1:c + 1, c - 1:c + 1]
        assert np.allclose(np.nanmax(got, axis=(1, 2)), a_star)
        beta = dev.compute_output("beta", None, res, params, fetch=None)["raster"]
        assert beta.shape == (512, 512) and beta[c, c] == pytest.approx(want, abs=0.3 if kind == "chirp" else 0.05)
        out = dev.compute_output("sup_scale", None, res, params, fetch=None, level=5)["raster"]
        assert np.isfinite(out[c, c]) and 2.0 ** out[c, c] == pytest.approx(a_star[5])
        sets = sample_sets(res)
        assert "sup_scale" in sets["CWT leaders"] and all(
            s.size == m.size for s, m in zip(sets["CWT leaders"]["sup_scale"], sets["CWT leaders"]["mods"]))
        assert "sup_scale" not in sets.get("CWT p-leaders", {})


# ------------------------------------------------------- the method choice and the region's per-scale outputs

def test_the_method_chooses_the_h_map_and_the_table_without_a_recompute(dev):
    """Like the dyadic device's Method: leaders or p-leaders feed the h-map and the Partition functions
    window's table; the choice is a view, built from the same stacks, so a switch recomputes nothing."""
    from dynamix.devices.cwt_leaders import _slopes
    p = _params(dev, p=2.0)
    res = dev.compute(_field(fbm2d(128, 0.5, seed=21)), p)
    assert res["record"]["h_from"] == "leaders" and res["hd_std"]["set"] == "cwt-leaders"
    assert dev.view(res, p) is res
    v = dev.view(res, {**p, "method": "p-leaders"})
    assert v is not res and v["_leaders"] is res["_leaders"] and v["params"]["method"] == "p-leaders"
    assert v["hd_std"]["set"] == "cwt-p-leaders" and v["hd_source"] == "CWT p-leaders"
    assert v["record"]["h_from"] == "p-leaders" and "h-map of the p-leaders" in dev.reading(v, v["params"])
    fit = res["_fit"]
    want, _ = _slopes(res["_p_leaders"][fit], np.asarray(res["scales"])[fit],
                      np.logical_and.reduce([res["_valid"][j] for j in fit]))
    assert np.allclose(np.nan_to_num(v["h_map"]), np.nan_to_num(want))
    assert not np.allclose(np.nan_to_num(v["h_map"]), np.nan_to_num(res["h_map"]))
    assert dev.view(res, {**p, "method": "p-leaders"}) is v                 # kept with the result
    with pytest.raises(ValueError, match="p > 0"):
        dev.check({**_params(dev, p=0.0), "method": "p-leaders"})


def test_the_per_scale_outputs_are_computed_on_a_region_layer(builtins):
    """An ROI layer's per-scale leader and p-leader maps come from the region's own result (its cut
    stacks), placed by the region's axes, and equal the whole field's maps cut to the region."""
    from conftest import make_field, make_layer
    from dynamix.engine.cache import Cache
    from dynamix.engine.resolve import output_raster, resolve, resolve_output
    field = make_field(fbm2d(256, 0.5, seed=22))
    P = {"wavelet": "gaussian", "n_oct": 4, "a_min": 1.0, "edge": "reflect", "p": 2.0}
    cache = Cache()
    roi = make_layer(("cwt_leaders", P), window="64,64,96,96")
    res = resolve(roi, field, cache).result
    assert res["h_map"].shape == (96, 96)
    whole = make_layer(("cwt_leaders", P))
    for name in ("leader", "p_leader", "sup_scale"):
        v = resolve_output(roi, field, cache, name, level=2)
        r = output_raster(v)
        assert r.shape == (96, 96) and np.isfinite(r).all() and v.get("roi_axes") is not None
        assert v["diag"]["scale_px"] == pytest.approx(float(res["scales"][2]))
        full = output_raster(resolve_output(whole, field, cache, name, level=2))
        if name != "p_leader":
            assert np.allclose(r, full[64:160, 64:160], atol=1e-3)
        else:
            # the p-leader's finite-resolution factor takes η(p) from the window's own coefficients, a
            # per-scale constant: the region's log2 map is the whole field's up to an offset
            assert np.ptp(r - full[64:160, 64:160]) < 1e-2 and abs(float(np.mean(r - full[64:160, 64:160]))) < 1.0


@pytest.mark.parametrize("made_with", ["leaders", "p-leaders"])
def test_a_run_made_with_paint_on_the_reach_paints_the_reach(dev, made_with):
    """Paint and Method are view-only choices, so a result is computed under whichever were set. A
    run made with Paint on the reach has the dense map as its h-map for the method it was computed
    with, as for the other method's view; the chains are then the view."""
    p = _params(dev, measure="wtmm", p=2.0, paint="reach", method=made_with)
    res = dev.compute(_field(fbm2d(128, 0.5, seed=23)), p)
    reach_h, _reach_r2 = res["_reach"]
    on = res["_support"][res["_fit"][0]]
    assert res["record"]["paint"] == "reach" and res["_painted_on_maxima"] is False
    assert dev.view(res, p) is res
    for method in ("leaders", "p-leaders"):
        v = dev.view(res, {**p, "method": method})
        assert np.isfinite(v["h_map"]).mean() > 0.9 and np.isfinite(v["h_map"][~on]).any(), method
        assert v["record"]["paint"] == "reach" and v["_painted_on_maxima"] is False
    assert np.allclose(np.nan_to_num(res["h_map"]), np.nan_to_num(reach_h))
    assert res["record"]["h_from"] == made_with
    chains = dev.view(res, {**p, "paint": "chains"})
    assert np.array_equal(np.isfinite(chains["h_map"]), on & np.isfinite(reach_h))
    assert chains["_painted_on_maxima"] is True and chains["record"]["paint"] == "chains"


def test_on_the_maxima_measure_the_h_map_paints_the_chains_and_the_reach_is_a_view(dev):
    """The dilation spreads each maximum's reading over its disc, so off the chains a pixel only repeats
    the nearest chain's value: the h-map and the per-scale maps paint the maxima pixels (the finest scale
    in the fit range for the h-map, each scale's own for the per-scale maps); the dense map is the reach,
    a view-only Paint choice built without a recompute."""
    p = _params(dev, measure="wtmm", p=0.0)
    res = dev.compute(_field(fbm2d(128, 0.5, seed=23)), p)
    fit = res["_fit"]
    support = res["_support"]
    assert support is not None and support.shape == res["_leaders"].shape and support.dtype == bool
    on = support[fit[0]]
    assert on.sum() > 0 and np.isnan(res["h_map"][~on]).all()
    reach_h, _reach_r2 = res["_reach"]
    assert np.array_equal(np.isfinite(res["h_map"]), on & np.isfinite(reach_h))
    assert np.allclose(res["h_map"][on], reach_h[on], equal_nan=True)
    assert np.isfinite(reach_h).mean() > 0.9                           # the reach covers the field
    assert res["record"]["paint"] == "chains" and "painted on the chains" in dev.reading(res, p)
    v = dev.view(res, {**p, "paint": "reach"})
    assert v is not res and v["_leaders"] is res["_leaders"] and v["record"]["paint"] == "reach"
    assert np.allclose(np.nan_to_num(v["h_map"]), np.nan_to_num(reach_h)) and "painted over the reach" in dev.reading(v, v["params"])
    assert dev.view(res, p) is res and dev.view(res, {**p, "paint": "reach"}) is v
    out = dev.compute_output("leader", None, res, p, fetch=None, level=2)["raster"]
    assert np.array_equal(np.isfinite(out), support[2] & res["_valid"][2])
    dense = dev.compute_output("leader", None, res, {**p, "paint": "reach"}, fetch=None, level=2)["raster"]
    assert np.isfinite(dense).sum() > np.isfinite(out).sum()
    every = dev.compute(_field(fbm2d(64, 0.5, seed=24)), _params(dev, p=0.0))
    assert every["_support"] is None and every["record"]["paint"] == "every pixel"
    assert dev.view(every, {**_params(dev, p=0.0), "paint": "reach"}) is every   # no maxima: nothing to switch
    # The painted h-map follows the Transport: the scale step takes the device's view of the level,
    # the reach read at the maxima of the scale shown, so the one skeleton on screen is that scale's;
    # the views mark themselves painted on their maxima for the canvas, the reach and the dense
    # measure do not.
    from dynamix.devices.filters import ScaleSelect
    assert res["_painted_on_maxima"] is True and res["_level_device"] == "cwt_leaders"
    at2 = dev.level_view(res, 2)
    assert np.array_equal(np.isfinite(at2["h_map"]), support[2] & np.isfinite(reach_h))
    assert np.allclose(at2["h_map"][support[2]], reach_h[support[2]], equal_nan=True)
    shown = ScaleSelect().apply(res, {"scale_idx": 2})
    assert np.array_equal(np.isfinite(shown["h_map"]), np.isfinite(at2["h_map"])) and shown["_scale_idx"] == 2
    assert v["_painted_on_maxima"] is False and dev.level_view(v, 2) == {}
    assert every["_painted_on_maxima"] is False and dev.level_view(every, 1) == {}
    assert np.array_equal(np.isfinite(ScaleSelect().apply(v, {"scale_idx": 2})["h_map"]), np.isfinite(reach_h))


def test_the_maxima_measure_takes_the_extrema_alone_and_the_method_is_a_view_through_the_engine(builtins, monkeypatch):
    """On the maxima measure the device needs the per-scale maxima only: the WTMM runs its CWT and
    extrema stages off the shared stage cache and never links the maxima lines nor builds the
    partition tables; a Method switch through the engine is a view on the cached result, and a
    change of p recomputes the leaders without a second CWT."""
    from conftest import make_field, make_layer
    from dynamix.core import wtmm_backend as backend_module
    from dynamix.engine.cache import Cache
    from dynamix.engine.resolve import resolve

    def refuse(*_a, **_k):
        raise AssertionError("the maxima measure must not link maxima lines or build partition tables")
    monkeypatch.setattr(backend_module.PythonWTMMBackend, "chains2d", refuse)
    monkeypatch.setattr(backend_module.PythonWTMMBackend, "partition2d", refuse)
    field = make_field(fbm2d(128, 0.5, seed=31))
    P = {"wavelet": "gaussian", "n_oct": 3, "a_min": 1.0, "edge": "reflect", "p": 2.0, "measure": "wtmm"}
    cache = Cache()
    res = resolve(make_layer(("cwt_leaders", P)), field, cache).result
    assert res["record"]["measure"] == "wtmm" and res["_support"] is not None and res["chains"] == []
    viewed = resolve(make_layer(("cwt_leaders", {**P, "method": "p-leaders"})), field, cache).result
    assert viewed["params"]["method"] == "p-leaders" and viewed["_leaders"] is res["_leaders"]    # a cache hit, viewed
    assert viewed["hd_std"]["set"] == "cwt-p-leaders"
    again = resolve(make_layer(("cwt_leaders", {**P, "p": 3.0})), field, cache).result
    assert again["record"]["p"] == 3.0 and again["_leaders"] is not res["_leaders"]
    assert "cwt" in again["record"]["cwt_cache_hits"] and "cwt" in again["record"]["maxima_cache_hits"]
    assert "extrema" in again["record"]["maxima_cache_hits"]                     # the maxima stage, served again
