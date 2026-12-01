# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The datasets of one sample in a shared frame, headless: the placement record and its algebra,
the forest of links, the header route on synthetic TESCAN headers, the file grid, and saving and
opening. Headers are written here with only the keys the route reads."""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib

import numpy as np
import pytest

from dynamix.core import sample_frame as sf
from dynamix.core.sample_frame import IDENTITY, Placement, PlacementRefused
from dynamix.model.project import Project, SampleRelation

UM = "µm"


def _t(tx, ty):
    return (1.0, 0.0, float(tx), 0.0, 1.0, float(ty))


def _linear(a, b, c, d, tx=0.0, ty=0.0):
    return (float(a), float(b), float(tx), float(c), float(d), float(ty))


def _frame(step, size=(2048, 2288), unit=UM):
    return {"unit": unit, "step": (float(step), float(step)), "size": size}


def _close(got, want, rel):
    """Relative to the coordinates' magnitude, as a placement's numbers are read."""
    want = np.asarray(want, dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=rel, atol=rel * float(np.max(np.abs(want))))


def _project(*names, sample="OR90"):
    """Sources ``src0``, ``src1``, ... named ``names``, in one sample unless ``sample`` is None."""
    p = Project()
    for n in names:
        p.add_source(f"/data/{n}.tif", label=n)
    if sample is not None:
        s = p.add_sample(sample)
        for sid in p.sources:
            sf.set_sample(p, sid, s.sample_id)
    return p


def _put(p, member, anchor, matrix=IDENTITY, uncertainty=0.0, **kw):
    kw.setdefault("family", "affine")
    kw.setdefault("method", "points")
    return sf.place(p, member, Placement(relative_to=anchor, matrix=matrix,
                                         uncertainty=uncertainty, **kw))


# --------------------------------------------------------------------------- the record


def test_a_placement_round_trips_and_its_fingerprint_is_its_canonical_json():
    import hashlib

    p = Placement(relative_to="src0", family="translation", method="header",
                  matrix=_t(969.7938, 307.2838),
                  domain={"member": {"unit": UM, "step": [0.15, 0.15]},
                          "anchor": {"unit": UM, "step": [0.79, 0.79]}},
                  evidence={"minutes": 10.45, "convention": {"sense": (-1, 1)}},
                  uncertainty=76.125, sha256=("a" * 64, None))
    back = Placement.from_payload(json.loads(json.dumps(p.to_payload())))
    assert back.to_payload() == p.to_payload()
    assert back.fingerprint == p.fingerprint
    canonical = json.dumps(p.to_payload(), sort_keys=True, separators=(",", ":"))
    assert p.fingerprint == hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    assert dataclasses.replace(p, matrix=_t(969.7939, 307.2838)).fingerprint != p.fingerprint
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.uncertainty = 0.0                                         # type: ignore[misc]


def test_a_placement_refuses_an_unknown_family_or_method_or_a_short_matrix():
    with pytest.raises(ValueError, match="family"):
        Placement(relative_to="src0", family="projective")
    with pytest.raises(ValueError, match="method"):
        Placement(relative_to="src0", method="guessed")
    with pytest.raises(ValueError, match="six"):
        Placement(relative_to="src0", matrix=(1.0, 0.0, 0.0, 1.0))


# --------------------------------------------------------------------------- algebra


def _well_conditioned(rng):
    while True:
        lin = rng.uniform(-2.0, 2.0, (2, 2))
        if np.linalg.cond(lin) < 10:
            t = rng.uniform(-24000.0, 24000.0, 2)
            return (lin[0, 0], lin[0, 1], t[0], lin[1, 0], lin[1, 1], t[1])


def test_compose_and_invert_round_trip_to_1e_12():
    rng = np.random.default_rng(54)
    x, y = rng.uniform(0.0, 24000.0, (2, 64))
    for _ in range(200):
        m, n = _well_conditioned(rng), _well_conditioned(rng)
        _close(sf.invert(sf.invert(m)), m, 1e-12)
        _close(sf.apply(sf.compose(sf.invert(m), m), x, y), (x, y), 1e-12)
        _close(sf.apply(sf.compose(m, n), x, y), sf.apply(m, *sf.apply(n, x, y)), 1e-12)
    _close(sf.compose(IDENTITY, _t(3, 4)), _t(3, 4), 1e-15)


def test_between_through_two_links_is_the_composite():
    rng = np.random.default_rng(7)
    p = _project("zone", "zoom", "closer")
    m1, m2 = _well_conditioned(rng), _well_conditioned(rng)
    _put(p, "src1", "src0", m1)
    _put(p, "src2", "src1", m2)
    x, y = rng.uniform(0.0, 2000.0, (2, 32))
    forward, _u = sf.between(p, "src2", "src0")
    _close(sf.apply(forward, x, y), sf.apply(m1, *sf.apply(m2, x, y)), 1e-9)
    backward, _u = sf.between(p, "src0", "src2")
    _close(sf.apply(backward, *sf.apply(m1, *sf.apply(m2, x, y))), (x, y), 1e-9)
    # siblings meet at their common anchor
    _put(p, "src2", "src0", m2)
    across, _u = sf.between(p, "src2", "src1")
    _close(sf.apply(across, x, y), sf.apply(sf.invert(m1), *sf.apply(m2, x, y)), 1e-9)
    assert sf.between(p, "src1", "src1") == (IDENTITY, 0.0)


def test_between_sums_the_links_uncertainties_in_the_targets_unit():
    p = _project("a", "b", "c")
    _put(p, "src1", "src0", _linear(2, 0, 0, 2), uncertainty=4.0)    # in a's unit
    _put(p, "src2", "src1", _t(1, 1), uncertainty=3.0)               # in b's unit
    _m, u = sf.between(p, "src2", "src0")
    assert u == pytest.approx(math.hypot(3.0 * 2.0, 4.0))
    _m, u = sf.between(p, "src0", "src2")
    assert u == pytest.approx(math.hypot(3.0, 4.0 / 2.0))


def test_decompose_reads_rotation_stretches_shear_and_parity():
    phi = math.radians(30.0)
    rot = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    v = np.array([[math.cos(0.4), -math.sin(0.4)], [math.sin(0.4), math.cos(0.4)]])
    lin = rot @ v @ np.diag([2.0, 1.5]) @ v.T
    d = sf.decompose(_linear(*lin.ravel(), 5.0, 6.0))
    assert d["stretches"] == pytest.approx((2.0, 1.5))
    assert d["angle"] == pytest.approx(30.0)
    assert d["shear"] == pytest.approx(2.0 / 1.5 - 1.0)
    assert d["parity"] == 1
    mirrored = sf.decompose(_linear(*(lin @ np.diag([1.0, -1.0])).ravel()))
    assert mirrored["parity"] == -1
    assert mirrored["stretches"] == pytest.approx((2.0, 1.5))
    assert mirrored["angle"] == pytest.approx(30.0)


def test_a_y_up_member_in_a_y_down_one_reads_unmirrored():
    flip = _linear(1, 0, 0, -1)
    d = sf.decompose(flip, member_step=(0.5, -0.5), anchor_step=(0.8, 0.8))
    assert d["parity"] == 1 and d["angle"] == pytest.approx(0.0)
    assert sf.decompose(flip)["parity"] == -1


def test_placed_affine_maps_an_item_pixel_as_qt_does():
    from dynamix.geo.placement import placed_affine

    phi = math.radians(30.0)
    lin = (np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
           @ np.diag([1.3, 0.7]) @ np.diag([1.0, -1.0]))
    m = _linear(*lin.ravel(), 840.5, -120.25)
    x0, y0, step_x, step_y = 3.0, -2.0, 0.25, 0.5
    m11, m12, m21, m22, m31, m32 = placed_affine(m, x0, y0, step_x, step_y)
    for j, i in ((0, 0), (17, 0), (0, 9), (17, 9)):
        qt = (m11 * j + m21 * i + m31, m12 * j + m22 * i + m32)
        _close(qt, sf.apply(m, x0 + step_x * j, y0 + step_y * i), 1e-12)


# --------------------------------------------------------------------------- the forest


def test_a_member_holds_one_link_and_a_new_placement_replaces_it():
    p = _project("zone", "zoom", "overview")
    _put(p, "src1", "src0", _t(1, 2))
    _put(p, "src1", "src2", _t(5, 6))
    assert p.sources["src1"].placement.relative_to == "src2"
    assert p.sources["src0"].placement is None
    assert sf.group_of(p, "src1") == ["src1", "src2"]
    assert sf.group_of(p, "src0") == ["src0"]


def test_a_link_that_would_close_a_cycle_is_refused():
    p = _project("a", "b", "c")
    _put(p, "src1", "src0")
    _put(p, "src2", "src1")
    with pytest.raises(PlacementRefused, match="cycle"):
        _put(p, "src0", "src2")
    with pytest.raises(PlacementRefused, match="itself"):
        _put(p, "src0", "src0")
    with pytest.raises(PlacementRefused, match="no dataset"):
        _put(p, "src0", "src9")
    assert p.sources["src0"].placement is None


def test_two_groups_and_two_samples_are_refused():
    p = _project("a", "b", "c", "d")
    _put(p, "src1", "src0")
    _put(p, "src3", "src2")
    with pytest.raises(PlacementRefused, match="not tied"):
        sf.between(p, "src1", "src3")
    other = p.add_sample("deformed")
    sf.set_sample(p, "src2", other.sample_id)                    # moves its whole group
    assert p.sources["src3"].sample == other.sample_id
    with pytest.raises(PlacementRefused, match="different samples"):
        sf.between(p, "src1", "src3")
    with pytest.raises(PlacementRefused, match="another sample"):
        _put(p, "src3", "src1")


def test_a_fork_of_a_dataset_in_no_sample_is_linked_and_joins_with_it():
    p = _project("zone", "fork", sample=None)
    sf.link_fork(p, "src1", "src0")
    with pytest.raises(PlacementRefused, match="no sample"):
        sf.between(p, "src1", "src0")
    s = p.add_sample("OR90")
    sf.set_sample(p, "src0", s.sample_id)
    assert p.sources["src1"].sample == s.sample_id
    assert sf.between(p, "src1", "src0") == (IDENTITY, 0.0)


def test_removing_a_placement_leaves_the_member_in_its_sample_at_the_top_of_its_group():
    p = _project("zone", "zoom")
    _put(p, "src1", "src0", _t(3, 4))
    sf.remove_placement(p, "src1")
    assert p.sources["src1"].placement is None
    assert p.sources["src1"].sample == p.sources["src0"].sample
    assert sf.top_of(p, "src1") == "src1"


def test_the_root_is_the_largest_footprint_and_a_larger_member_moves_it():
    p = _project("zone", "zoom", "zoom2")
    _put(p, "src1", "src0", _t(969.7938, 307.2838), family="translation", method="header")
    _put(p, "src2", "src0", _t(848.8403, 234.4803), family="translation", method="header")
    frames = {"src0": _frame(0.79057), "src1": _frame(0.15083), "src2": _frame(0.14639)}
    sid = p.sources["src0"].sample
    assert sf.root(p, sid, frames) == "src0"
    records = json.dumps(p.to_payload()["sources"], sort_keys=True)
    seen = sf.between(p, "src1", "src2")
    # the overview joins, placed by points on the zone image: it holds a link and becomes root
    p.add_source("/data/overview.tif", label="overview")
    sf.set_sample(p, "src3", sid)
    _put(p, "src3", "src0", _t(-9000, -9000), family="translation")
    frames["src3"] = _frame(11.938)
    assert sf.root(p, sid, frames) == "src3"
    assert json.dumps(p.to_payload()["sources"][:3], sort_keys=True) == records
    assert sf.between(p, "src1", "src2") == seen
    assert sf.display_member(p, "src1", frames) == "src3"         # the root need not top it
    assert sf.top_of(p, "src1") == "src0"


def test_a_member_in_pixels_takes_its_area_through_its_placement():
    p = _project("zone", "photo")
    _put(p, "src1", "src0", _linear(2.0, 0, 0, 2.0), family="similarity")
    frames = {"src0": _frame(1.0, size=(100, 100)),
              "src1": _frame(1.0, size=(100, 100), unit="px")}
    assert sf.footprint(p, "src1", frames) == pytest.approx(4.0 * 100 * 100)
    assert sf.root(p, p.sources["src0"].sample, frames) == "src1"
    frames["src1"]["size"] = (50, 50)
    assert sf.root(p, p.sources["src0"].sample, frames) == "src0"   # a tie goes to the earlier


def test_a_group_not_tied_to_the_root_reads_in_its_tops_frame():
    p = _project("zone", "zoom", "map", "map detail")
    _put(p, "src1", "src0", _t(1, 1))
    _put(p, "src3", "src2", _t(2, 2))
    frames = {"src0": _frame(0.79), "src1": _frame(0.15), "src2": _frame(0.5, size=(300, 300)),
              "src3": _frame(0.1, size=(300, 300))}
    assert sf.display_member(p, "src1", frames) == "src0"
    assert sf.display_member(p, "src3", frames) == "src2"
    assert sf.between(p, "src3", "src2") == (_t(2, 2), 0.0)
    unplaced = Project()
    unplaced.add_source("/data/x.tif")
    assert sf.display_member(unplaced, "src0", {}) == "src0"


def test_a_group_whose_top_is_not_loaded_reads_in_its_largest_loaded_members_frame():
    p = _project("overview", "zone", "zoom", "other")
    _put(p, "src1", "src0", _t(1, 1))
    _put(p, "src2", "src1", _t(2, 2))
    # the overview holds no frame (a removed dataset keeps its record and the links onto it)
    # and the sample's root is a member no link ties to this group
    frames = {"src1": _frame(0.5, size=(300, 300)), "src2": _frame(0.1, size=(300, 300)),
              "src3": _frame(4.0)}
    assert sf.root(p, p.sources["src0"].sample, frames) == "src3"
    assert sf.top_of(p, "src2") == "src0"
    assert sf.display_member(p, "src1", frames) == "src1"
    assert sf.display_member(p, "src2", frames) == "src1"
    assert sf.between(p, "src2", "src1") == (_t(2, 2), 0.0)
    del frames["src1"]
    assert sf.display_member(p, "src2", frames) == "src2"
    assert sf.display_member(p, "src1", {"src3": _frame(4.0)}) == "src1"   # none loaded: itself


# --------------------------------------------------------------------------- the header route

#: One session's four cathodoluminescence images: pixel size (µm), the stage's move from the zone
#: image (µm) and the time of each. The stage origin itself is made up.
CL = {"zone": (0.79057, (0.0, 0.0), "14:17:59"),
      "zoom": (0.15083, (-314.70, -347.81), "14:28:26"),
      "zoom2": (0.14639, (-189.20, -425.16), "14:36:03"),
      "zoom3": (0.077735, (-305.40, -414.69), "14:39:48")}
STAGE_ORIGIN_M = (-2.5e-3, -0.75e-3)
#: translation (µm), the correlation's measured offset from the zone centre (µm), the centre's
#: miss against it (µm), the uncertainty (µm)
EXPECTED = {"zoom": ((969.7938, 307.2838), (296.86, -361.69), 22.6, 76.1),
            "zoom2": ((848.8403, 234.4803), (149.81, -443.11), 43.3, 95.2),
            "zoom3": ((1035.3430, 315.2530), (263.66, -436.00), 46.9, 104.5)}
ROWS, COLS, STRIP = 2288, 2048, 240


def _header_text(name, **override):
    px, move, time = CL[name]
    keys = {"MAIN": {"Date": "2021-11-30", "Device": "SEM-1", "ImageStripSize": str(STRIP),
                     "PixelSizeX": f"{px}e-6", "PixelSizeY": f"{px}e-6", "Time": time},
            "SEM": {"ImageShiftX": "0.0", "ImageShiftY": "0.0", "ScanRotation": "0.0",
                    "StageRotation": "0.0", "StageTilt": "0.0",
                    "StageX": repr(STAGE_ORIGIN_M[0] + move[0] * 1e-6),
                    "StageY": repr(STAGE_ORIGIN_M[1] + move[1] * 1e-6)}}
    for key, value in override.items():
        for section in keys.values():
            if key in section:
                section[key] = value
    return "".join(f"[{s}]\n" + "".join(f"{k}={v}\n" for k, v in kv.items()) + "\n"
                   for s, kv in keys.items())


@pytest.fixture(scope="module")
def cl_set(tmp_path_factory):
    """The four images as TIFFs of 2048 x 2288 with 240 info-strip rows, a header beside each."""
    rasterio = pytest.importorskip("rasterio")
    folder = tmp_path_factory.mktemp("cl")
    for name in CL:
        tif = folder / f"{name}.tif"
        with rasterio.open(tif, "w", driver="GTiff", height=ROWS, width=COLS, count=1,
                           dtype="uint8") as dst:
            dst.write(np.zeros((ROWS, COLS), dtype="uint8"), 1)
        (folder / f"{name}-tif.hdr").write_text(_header_text(name), encoding="utf-8")
    return folder


def _whole(folder, name):
    from dynamix.core.rasterfield import RasterField

    f = RasterField.from_file(folder / f"{name}.tif")
    f.provenance.setdefault("full_dims", (ROWS, COLS))      # as every opened raster records
    return f


def _window(folder, name, *, full_dims=True):
    from dynamix.core.rasterfield import RasterField

    f = RasterField.from_geotiff_window(folder / f"{name}.tif", row_off=100, col_off=200,
                                        height=40, width=60)
    if full_dims:
        f.provenance.setdefault("full_dims", (ROWS, COLS))
    return f


def _picture(folder, name):
    from dynamix.roi.picture import read_picture

    return read_picture(folder / f"{name}.tif", max_dim=512)


def _with_header(field, folder, name, **override):
    from dynamix.core.sem_header import read_tescan

    hdr = folder / f"{name}-{'-'.join(override)}.hdr"
    hdr.write_text(_header_text(name, **override), encoding="utf-8")
    return dataclasses.replace(field, provenance={**field.provenance,
                                                  "sem_header": read_tescan(hdr)})


def test_stage_pose_reads_the_header_keys(cl_set):
    from dynamix.core.sem_header import (TESCAN_STAGE_SENSE, TESCAN_STAGE_SENSE_STATUS,
                                         read_tescan, stage_pose)

    pose = stage_pose(read_tescan(cl_set / "zoom-tif.hdr"))
    assert pose["device"] == "SEM-1" and pose["date"] == "2021-11-30"
    assert pose["time"] == "14:28:26"
    assert pose["stage_m"] == pytest.approx((STAGE_ORIGIN_M[0] - 314.70e-6,
                                             STAGE_ORIGIN_M[1] - 347.81e-6))
    assert (pose["stage_rotation_deg"], pose["stage_tilt_deg"], pose["scan_rotation_deg"]) \
        == (0.0, 0.0, 0.0)
    assert pose["image_shift"] == (0.0, 0.0)
    assert TESCAN_STAGE_SENSE == (-1, +1) and pose["sense"] == TESCAN_STAGE_SENSE
    assert TESCAN_STAGE_SENSE_STATUS.startswith("assumed")
    assert pose["keys"]["SEM.StageX"] == repr(STAGE_ORIGIN_M[0] - 314.70e-6)
    with pytest.raises(ValueError, match="no stage reader"):
        stage_pose(None)


@pytest.mark.parametrize("name", ["zoom", "zoom2", "zoom3"])
def test_the_header_places_each_closer_view_on_the_zone_image(cl_set, name):
    from dynamix.geo.placement import file_grid

    zone, view = _window(cl_set, "zone"), _window(cl_set, name)
    (t1, t2), measured, miss, uncertainty = EXPECTED[name]
    p = sf.from_stage(view, zone, "src0")
    assert (p.family, p.method, p.relative_to) == ("translation", "header", "src0")
    assert p.matrix[0:2] == (1.0, 0.0) and p.matrix[3:5] == (0.0, 1.0)
    assert p.matrix[2] == pytest.approx(t1, abs=0.01)
    assert p.matrix[5] == pytest.approx(t2, abs=0.01)
    assert p.uncertainty == pytest.approx(uncertainty, abs=0.05)
    cx, cy = sf.scan_centre(file_grid(view), STRIP)
    zx, zy = sf.scan_centre(file_grid(zone), STRIP)
    x, y = sf.apply(p.matrix, cx, cy)
    move = CL[name][1]
    assert (x - zx, y - zy) == pytest.approx((-move[0], move[1]), abs=1e-6)
    assert math.hypot(x - zx - measured[0], y - zy - measured[1]) == pytest.approx(miss, abs=0.05)
    assert miss < uncertainty
    for sense in ((1, 1), (1, -1), (-1, -1)):
        q = sf.from_stage(view, zone, "src0", sense=sense)
        x, y = sf.apply(q.matrix, cx, cy)
        assert math.hypot(x - zx - measured[0], y - zy - measured[1]) > 300.0
    ev = p.evidence
    assert ev["convention"] == {"sense": [-1, 1], "status": "assumed beyond that session"}
    assert ev["acquired"] == {"member": f"2021-11-30 {CL[name][2]}",
                              "anchor": "2021-11-30 14:17:59"}
    assert ev["pixel_size_ratio"] == pytest.approx([0.79057 / CL[name][0]] * 2)
    assert ev["keys"]["member"]["SEM.StageY"] is not None
    assert p.domain == {"member": {"unit": UM, "step": [pytest.approx(CL[name][0])] * 2},
                        "anchor": {"unit": UM, "step": [pytest.approx(0.79057)] * 2}}


@pytest.mark.parametrize("override,reason", [
    ({"Date": "2021-10-12"}, "another session"),
    ({"StageRotation": "358.12"}, "stage rotation 358.12"),
    ({"ScanRotation": "2.0"}, "scan rotation"),
    ({"ImageShiftX": "1e-6"}, "image shift"),
    ({"Device": "SEM-2"}, "another instrument"),
])
def test_a_pair_from_another_session_or_with_a_shift_is_refused(cl_set, override, reason):
    zone = _window(cl_set, "zone")
    view = _with_header(_window(cl_set, "zoom"), cl_set, "zoom", **override)
    with pytest.raises(PlacementRefused, match=reason):
        sf.from_stage(view, zone, "src0")


def test_a_dataset_without_a_header_or_in_pixels_is_refused(cl_set):
    zone, view = _window(cl_set, "zone"), _window(cl_set, "zoom")
    bare = dataclasses.replace(view, provenance={k: v for k, v in view.provenance.items()
                                                 if k != "sem_header"})
    with pytest.raises(PlacementRefused, match="no microscope header"):
        sf.from_stage(bare, zone, "src0")
    from dynamix.core.frames import LocalFrame

    pixels = dataclasses.replace(view, frame=LocalFrame(units="px"))
    with pytest.raises(PlacementRefused, match="not in µm"):
        sf.from_stage(pixels, zone, "src0")


def test_a_window_and_a_display_picture_give_the_whole_files_translation(cl_set):
    whole = sf.from_stage(_whole(cl_set, "zoom3"), _whole(cl_set, "zone"), "src0").matrix
    picture = _picture(cl_set, "zoom3")
    assert picture.provenance["display_stride"] == 5
    for view, zone in ((_window(cl_set, "zoom3"), _whole(cl_set, "zone")),
                       (picture, _picture(cl_set, "zone")),
                       (_whole(cl_set, "zoom3"), _window(cl_set, "zone"))):
        _close(sf.from_stage(view, zone, "src0").matrix, whole, 1e-12)
    with pytest.raises(PlacementRefused, match="full_dims"):
        sf.from_stage(_window(cl_set, "zoom3", full_dims=False), _whole(cl_set, "zone"), "src0")


def test_file_pixel_at_gives_the_whole_files_column_and_row(cl_set):
    from dynamix.geo.placement import file_grid, file_pixel_at

    dx = CL["zoom3"][0]
    x, y = 300.5 * dx, 150.5 * dx                       # the centre of file pixel (300, 150)
    for field in (_whole(cl_set, "zoom3"), _window(cl_set, "zoom3"), _picture(cl_set, "zoom3")):
        assert file_pixel_at(field, x, y) == pytest.approx((300.0, 150.0), abs=1e-9)
        assert file_grid(field)[4:] == (COLS, ROWS)
    assert file_grid(_window(cl_set, "zoom3", full_dims=False)) is None
    assert file_pixel_at(_window(cl_set, "zoom3", full_dims=False), x, y) is None


def test_file_grid_of_a_picture_anchored_at_its_samples():
    from dynamix.core.frames import LocalFrame
    from dynamix.core.rasterfield import RasterField
    from dynamix.geo.placement import file_grid, file_pixel_at

    s, d = 3, 0.5
    f = RasterField(name="p", values=np.zeros((4, 5)), frame=LocalFrame(dx=d, dy=d, units=UM),
                    x_axis=10.0 + s * d * np.arange(5), y_axis=20.0 + s * d * np.arange(4),
                    provenance={"display_stride": s, "display_anchor": "sample",
                                "full_dims": (12, 15)})
    assert file_grid(f) == pytest.approx((10.0, d, 20.0, d, 15, 12))
    assert file_pixel_at(f, f.x_axis[2], f.y_axis[1]) == pytest.approx((6.0, 3.0))
    plain = RasterField(name="q", values=np.zeros((4, 5)), frame=LocalFrame(units="px"),
                        x_axis=np.arange(5) + 0.5, y_axis=np.arange(4) + 0.5)
    assert file_grid(plain) == pytest.approx((0.5, 1.0, 0.5, 1.0, 5, 4))


def test_the_anchor_offered_is_the_member_nearest_in_time(cl_set):
    from dynamix.core.sem_header import read_tescan, stage_pose

    poses = {n: stage_pose(read_tescan(cl_set / f"{n}-tif.hdr")) for n in CL}
    others = {n: poses[n] for n in ("zone", "zoom", "zoom2")}
    assert sf.nearest_in_time(poses["zoom3"], others) == "zoom2"
    assert sf.nearest_in_time(poses["zoom"], {"zone": poses["zone"]}) == "zone"
    assert sf.nearest_in_time(poses["zoom"], {}) is None


# --------------------------------------------------------------------------- saving and opening


def _files(tmp_path, *names):
    out = []
    for n in names:
        path = tmp_path / f"{n}.tif"
        path.write_bytes(n.encode("utf-8"))
        out.append(str(path))
    return out


def test_samples_placements_and_relations_round_trip(tmp_path):
    from dynamix.model.projectfile import open_project, save_project

    p = Project()
    for path in _files(tmp_path, "zone", "zoom", "undeformed"):
        p.add_source(path)
    before = p.add_sample("OR90")
    after = p.add_sample("OR90 deformed")
    sf.set_sample(p, "src0", before.sample_id)
    sf.set_sample(p, "src1", before.sample_id)
    sf.set_sample(p, "src2", after.sample_id)
    placed = sf.place(p, "src1", Placement(relative_to="src0", family="translation",
                                          method="header", matrix=_t(969.7938, 307.2838),
                                          evidence={"minutes": 10.45}, uncertainty=76.125))
    p.sample_relations.append(SampleRelation(name="OR90 before and after", kind="before and after",
                                             samples=(before.sample_id, after.sample_id)))
    back = open_project(save_project(p, tmp_path / "scenes"))
    assert [(s.sample_id, s.name, s.reference) for s in back.samples] \
        == [(before.sample_id, "OR90", None), (after.sample_id, "OR90 deformed", None)]
    assert back.sample_relations == p.sample_relations
    assert [s.sample for s in back.sources.values()] == [before.sample_id] * 2 + [after.sample_id]
    assert back.sources["src1"].placement == placed
    assert back.sources["src1"].placement.fingerprint == placed.fingerprint
    assert back.add_sample("next").sample_id not in {before.sample_id, after.sample_id}
    assert sf.between(back, "src1", "src0") == (placed.matrix, placed.uncertainty)


def _older_payload():
    """A payload as saved before samples and placements existed."""
    p = Project(title="before samples")
    s = p.add_source("/data/zone.tif", label="zone")
    p.add_roi(1, 2, 30, 40, source_id=s.source_id)
    payload = json.loads(json.dumps(p.to_payload()))
    for key in ("samples", "sample_relations"):
        payload.pop(key)
    for src in payload["sources"]:
        src.pop("sample")
        src.pop("placement")
    return payload


def test_a_project_saved_before_opens_with_every_dataset_unplaced(tmp_path):
    from dynamix.model.projectfile import open_project

    path = tmp_path / "old.dynamix"
    path.write_text(json.dumps(_older_payload()), encoding="utf-8")
    p = open_project(path)
    assert p.samples == [] and p.sample_relations == []
    assert all(s.sample is None and s.placement is None for s in p.sources.values())
    assert sf.group_of(p, "src0") == ["src0"]


def test_an_older_style_payload_round_trips():
    old = _older_payload()
    again = Project.from_payload(old).to_payload()
    assert again["samples"] == [] and again["sample_relations"] == []
    assert {k: v for k, v in again.items() if k not in ("samples", "sample_relations", "sources")} \
        == {k: v for k, v in old.items() if k != "sources"}
    assert again["sources"] == [{**s, "sample": None, "placement": None} for s in old["sources"]]
    assert Project.from_payload(again).to_payload() == again


def test_a_changed_frame_or_a_missing_anchor_sets_a_placement_aside():
    p = _project("zone", "zoom")
    frames = {"src0": _frame(0.79057), "src1": _frame(0.15083)}
    sf.place(p, "src1", Placement(relative_to="src0", family="translation", method="header",
                                  matrix=_t(969.79, 307.28),
                                  domain=sf.make_domain(frames["src1"], frames["src0"])))
    assert sf.review_at_open(p, frames) == {}
    gone = {**frames, "src1": _frame(1.0, unit="px")}                  # its sidecar gone
    reasons = sf.review_at_open(p, gone)
    assert "px" in reasons["src1"] and p.sources["src1"].placement_aside == reasons["src1"]
    assert p.sources["src1"].placement is not None                     # kept, and saved
    assert p.to_payload()["sources"][1]["placement"] is not None
    assert sf.top_of(p, "src1") == "src1"
    with pytest.raises(PlacementRefused, match="not tied"):
        sf.between(p, "src1", "src0")
    resized = {**frames, "src0": _frame(0.8)}
    assert "pixel size" in sf.review_at_open(p, resized)["src1"]
    assert "missing" in sf.review_at_open(p, frames, missing={"src0"})["src1"]
    assert sf.review_at_open(p, frames) == {}                          # back as it was
    assert sf.between(p, "src1", "src0")[0] == _t(969.79, 307.28)
    p.sources["src1"].placement = Placement(relative_to="src7")        # a source no longer there
    assert "missing" in sf.review_at_open(p, frames)["src1"]


def test_a_changed_file_hash_marks_a_placement_and_keeps_it(tmp_path):
    from dynamix.model.projectfile import relocate_source, save_project

    p = Project()
    zone, zoom, other = _files(tmp_path, "zone", "zoom", "zone2")
    p.add_source(zone)
    p.add_source(zoom)
    s = p.add_sample("OR90")
    sf.set_sample(p, "src0", s.sample_id)
    sf.set_sample(p, "src1", s.sample_id)
    save_project(p, tmp_path / "p")                                   # the save hashes both
    placed = sf.place(p, "src1", Placement(relative_to="src0", family="translation",
                                           method="header", matrix=_t(5, 6)))
    assert placed.sha256 == (p.sources["src1"].sha256, p.sources["src0"].sha256)
    assert sf.placement_marks(p) == {}
    assert sf.placement_marks(p, drifted={"src0"}) == {"src1": sf.FILE_CHANGED}
    relocate_source(p, "src0", other)
    assert sf.placement_marks(p) == {"src1": sf.FILE_CHANGED}
    assert sf.between(p, "src1", "src0")[0] == _t(5, 6)


def test_a_save_composes_a_placement_through_a_temporary_dataset():
    p = _project("zone", "scratch", "zoom", "lone", "scratch top")
    for sid in ("src1", "src4"):
        p.sources[sid].temporary = True
    _put(p, "src1", "src0", _t(10, 0), uncertainty=3.0, family="translation", method="header")
    first = _put(p, "src2", "src1", _t(0, 5), uncertainty=4.0, family="translation",
                 method="header", sha256=("b" * 64, None))
    second = p.sources["src1"].placement
    _put(p, "src3", "src4", _t(1, 1))
    saved = {s["source_id"]: s for s in p.to_payload()["sources"]}
    assert set(saved) == {"src0", "src2", "src3"}
    composed = Placement.from_payload(saved["src2"]["placement"])
    assert (composed.relative_to, composed.method, composed.family) \
        == ("src0", "composed", "translation")
    assert composed.matrix == pytest.approx(_t(10, 5))
    assert composed.uncertainty == pytest.approx(5.0)
    assert composed.evidence["composed_of"] == [first.fingerprint, second.fingerprint]
    assert composed.sha256 == ("b" * 64, None)
    assert saved["src3"]["placement"] is None                         # nothing saved on its path
    assert p.sources["src2"].placement == first                        # the live project keeps it


def test_a_fork_lands_on_its_parent_when_made_and_when_opened():
    p = _project("zone")
    p.add_source("/scratch/fork.npz", label="fork")
    sf.link_fork(p, "src1", "src0")
    assert p.sources["src1"].sample == p.sources["src0"].sample
    assert p.sources["src1"].placement.method == "identity"
    assert sf.between(p, "src1", "src0") == (IDENTITY, 0.0)
    p.sources["src0"].sha256 = "c" * 64
    p.add_source("/scratch/old_fork.npz", label="older fork")          # forked before the build
    p.add_source("/scratch/stranger.npz", label="stranger")
    linked = sf.link_forks_at_open(p, {"src2": "c" * 64, "src3": "d" * 64, "src1": "c" * 64})
    assert linked == ["src2"]
    assert sf.between(p, "src2", "src0") == (IDENTITY, 0.0)
    assert p.sources["src3"].placement is None


@pytest.fixture
def builtin(clean_registry):
    from dynamix.devices import register_builtin_devices

    register_builtin_devices()
    return clean_registry


def test_a_placement_leaves_the_source_identity_and_every_cache_key_unchanged(builtin):
    from dynamix.core.frames import LocalFrame
    from dynamix.core.rasterfield import RasterField
    from dynamix.engine.cache import Cache
    from dynamix.engine.resolve import resolve, source_identity
    from dynamix.model.chain import Chain, DeviceRef

    p = _project("zone", "zoom")
    layer = p.add_layer("zoom", "src1", Chain([DeviceRef("holder_map", {})]))
    rng = np.random.default_rng(0)
    field = RasterField(name="zoom", values=rng.standard_normal((32, 32)).cumsum(0).cumsum(1),
                        frame=LocalFrame(units=UM), x_axis=np.arange(32.0), y_axis=np.arange(32.0))

    def keys():
        cache = Cache()
        shown = resolve(layer, field, cache)
        return (source_identity(layer), shown.analysis_key,
                sorted(e["key"] for e in cache.snapshot()["entries"]),
                json.dumps(layer.to_payload(), sort_keys=True))

    before = keys()
    _put(p, "src1", "src0", _t(1, 2), family="translation", method="header")
    assert keys() == before
    _put(p, "src1", "src0", _t(3, 4), family="translation", method="header")
    assert keys() == before
    sf.remove_placement(p, "src1")
    assert keys() == before


# --------------------------------------------------------------------------- the reviewer's probes


def test_header_placements_compose_along_any_path_and_invert_when_swapped(cl_set):
    zone, zoom, zoom2 = (_whole(cl_set, n) for n in ("zone", "zoom", "zoom2"))
    p = _project("zone", "zoom", "zoom2")
    sf.place(p, "src1", sf.from_stage(zoom, zone, "src0"))
    sf.place(p, "src2", sf.from_stage(zoom2, zone, "src0"))
    _close(sf.between(p, "src2", "src1")[0], sf.from_stage(zoom2, zoom, "src1").matrix, 1e-12)
    _close(sf.from_stage(zone, zoom, "src1").matrix,
           sf.invert(sf.from_stage(zoom, zone, "src0").matrix), 1e-12)


def test_a_save_through_temporaries_writes_what_between_reads():
    p = _project("saved", "scratch", "scratch2", "member")
    for sid in ("src1", "src2"):
        p.sources[sid].temporary = True
    _put(p, "src2", "src0", _linear(1.5, 0.2, -0.1, 1.2, 30.0, -40.0), uncertainty=4.0)
    _put(p, "src1", "src2", _linear(3.0, 0.0, 0.0, 3.0, 5.0, 6.0), uncertainty=2.0)
    _put(p, "src3", "src1", _linear(2.0, 0.0, 0.0, 2.0, 7.0, 8.0), uncertainty=1.0)
    composed = sf.saved_placement(p, "src3")
    matrix, uncertainty = sf.between(p, "src3", "src0")
    assert (composed.relative_to, composed.method, composed.family) == ("src0", "composed", "affine")
    _close(composed.matrix, matrix, 1e-12)
    assert composed.uncertainty == pytest.approx(uncertainty, rel=1e-12)


def test_a_cycle_through_a_link_set_aside_at_open_is_refused():
    p = _project("a", "b")
    frames = {"src0": _frame(0.5), "src1": _frame(0.25)}
    _put(p, "src1", "src0", domain=sf.make_domain(frames["src1"], frames["src0"]))
    assert sf.review_at_open(p, {**frames, "src0": _frame(0.3)})
    with pytest.raises(PlacementRefused, match="cycle"):
        _put(p, "src0", "src1")


def test_a_forks_removed_placement_stays_removed_at_open():
    p = _project("zone")
    p.sources["src0"].sha256 = "c" * 64
    p.add_source("/scratch/fork.npz", label="fork")
    sf.link_fork(p, "src1", "src0")
    sf.remove_placement(p, "src1")
    back = Project.from_payload(json.loads(json.dumps(p.to_payload())))
    assert sf.link_forks_at_open(back, {"src1": "c" * 64}) == []
    assert back.sources["src1"].placement is None
    assert back.sources["src1"].sample == p.sources["src0"].sample


def test_siblings_sum_both_links_uncertainties_in_the_targets_unit():
    p = _project("zone", "coarse", "fine")
    _put(p, "src1", "src0", _linear(2.0, 0, 0, 2.0), uncertainty=4.0)    # in zone's unit
    _put(p, "src2", "src0", _linear(0.5, 0, 0, 0.5), uncertainty=3.0)    # in zone's unit
    _m, u = sf.between(p, "src2", "src1")
    assert u == pytest.approx(math.hypot(3.0 / 2.0, 4.0 / 2.0))
    _m, u = sf.between(p, "src1", "src2")
    assert u == pytest.approx(math.hypot(3.0 * 2.0, 4.0 * 2.0))


DEMO_CL = pathlib.Path(__file__).resolve().parents[1] / "docs" / "demo" / "zoneEBSDmap-CL.tif"


@pytest.mark.skipif(not DEMO_CL.is_file(), reason="the instrument's demo image is local only")
def test_the_instruments_own_header_reads_and_places_its_image_on_itself():
    from dynamix.core.rasterfield import RasterField
    from dynamix.core.sem_header import read_sidecar, stage_pose
    from dynamix.geo.placement import file_grid

    pose = stage_pose(read_sidecar(DEMO_CL))
    assert pose["device"] and sf.acquired(pose) is not None
    assert None not in (*pose["stage_m"], *pose["image_shift"], pose["stage_rotation_deg"],
                        pose["stage_tilt_deg"], pose["scan_rotation_deg"])
    field = RasterField.from_file(DEMO_CL)
    field.provenance.setdefault("full_dims", np.asarray(field.values).shape)
    assert file_grid(field)[4:] == (COLS, ROWS) and field.provenance["image_strip_rows"] == STRIP
    placed = sf.from_stage(field, field, "src0")
    assert placed.matrix == IDENTITY and placed.uncertainty == sf.HEADER_UNCERTAINTY_UM
