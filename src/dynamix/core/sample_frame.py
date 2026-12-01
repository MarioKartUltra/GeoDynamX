# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The datasets of one sample placed relative to one another.

One sample is often seen several times: a map, an overview of the whole section, closer views
inside it. Each such dataset is a MEMBER of the sample, and a :class:`Placement` records where a
member sits relative to another, its ANCHOR: the affine map X = L11*x + L12*y + t1,
Y = L21*x + L22*y + t2 from the member's frame coordinates to the anchor's. The record sits beside
the data (``SourceRef.placement``): no analysis reads it, neither the source identity nor any cache
key holds it, and every dataset keeps running on its own grid.

The stored links form a forest. A member holds at most one link, a new placement replaces it, and
a link that would close a cycle is refused. A member with no link tops its GROUP, the members its
links connect; :func:`between` composes the links on the path between two members of one group,
with the root sum of squares of their uncertainties. The sample's ROOT, the member of largest
footprint, is derived from the members and never stored, so a larger member joining moves it and
rewrites no record. A group that holds the root reads in the root's frame, any other group in its
top's.

The header route, :func:`from_stage`, places two images of one microscope session by the stage
positions their headers record; the vendor's keys and stage sense stay in
:mod:`dynamix.core.sem_header`.

Headless: numpy; :mod:`dynamix.geo.placement` (the file grid) and the header reader are imported
where they are used.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np

__all__ = ["FAMILIES", "FILE_CHANGED", "HEADER_DRIFT_UM_PER_MINUTE", "HEADER_UNCERTAINTY_UM",
           "IDENTITY", "METHODS", "Placement", "PlacementRefused", "acquired", "apply",
           "between", "compose", "decompose", "display_member", "footprint", "from_stage",
           "group_of", "invert", "link_fork", "link_forks_at_open", "make_domain",
           "nearest_in_time", "path_up", "place", "placement_marks", "remove_placement",
           "review_at_open", "root", "saved_placement", "scan_centre", "set_sample", "top_of"]

#: The families a placement is fitted in, narrowest first.
FAMILIES = ("identity", "translation", "rigid", "similarity", "affine")
#: How a placement's matrix was obtained.
METHODS = ("identity", "header", "points", "refined", "composed")
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
#: The header route's uncertainty until a session is calibrated: a fixed part and a part that
#: grows with the minutes between the two acquisitions, as the stage drifts during a session.
HEADER_UNCERTAINTY_UM = 50.0
HEADER_DRIFT_UM_PER_MINUTE = 2.5
#: The mark of a placement made on a file whose hash has changed since.
FILE_CHANGED = "file changed since placed"

#: Micrometres per frame unit, for the footprint that picks the root.
_MICRONS = {"µm": 1.0, "μm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6, "metre": 1e6,
            "meter": 1e6, "km": 1e9}
_SIDES = (("member", "this dataset's"), ("anchor", "the anchor's"))


class PlacementRefused(ValueError):
    """A placement, a path or a conversion that cannot be made; the message is the reason."""


def _plain(value):
    """``value`` as JSON reads it back (tuples become lists), so a record compares equal to its
    saved form and its fingerprint survives a round trip."""
    return json.loads(json.dumps(value))


@dataclasses.dataclass(frozen=True)
class Placement:
    """Where a member sits relative to its anchor ``relative_to`` (a source id).

    ``matrix`` (L11, L12, t1, L21, L22, t2) maps the member's frame coordinates to the anchor's and
    is saved whatever the method; ``family`` is one of :data:`FAMILIES` and ``method`` one of
    :data:`METHODS`. ``domain`` holds the unit and signed axis steps of both frames when the
    placement was made (:func:`make_domain`), against which an open checks the loaded frames;
    ``evidence`` what the method read; ``residuals`` a fit's per pair, rms and maximum;
    ``uncertainty`` one figure in the anchor's unit; ``sha256`` the member's and the anchor's file
    hashes when made."""

    relative_to: str
    family: str = "identity"
    method: str = "identity"
    matrix: tuple = IDENTITY
    domain: "dict | None" = None
    evidence: dict = dataclasses.field(default_factory=dict)
    residuals: "dict | None" = None
    uncertainty: float = 0.0
    sha256: tuple = (None, None)

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"family {self.family!r} is not one of {FAMILIES}")
        if self.method not in METHODS:
            raise ValueError(f"method {self.method!r} is not one of {METHODS}")
        if len(self.matrix) != 6:
            raise ValueError(f"a placement's matrix holds six numbers, not {len(self.matrix)}")
        for name, value in (("matrix", tuple(float(v) for v in self.matrix)),
                            ("uncertainty", float(self.uncertainty)),
                            ("sha256", tuple(self.sha256)), ("domain", _plain(self.domain)),
                            ("evidence", _plain(self.evidence)),
                            ("residuals", _plain(self.residuals))):
            object.__setattr__(self, name, value)

    def to_payload(self) -> dict:
        return {"relative_to": self.relative_to, "family": self.family, "method": self.method,
                "matrix": list(self.matrix), "domain": self.domain, "evidence": self.evidence,
                "residuals": self.residuals, "uncertainty": self.uncertainty,
                "sha256": list(self.sha256)}

    @classmethod
    def from_payload(cls, d: dict) -> "Placement":
        return cls(relative_to=d["relative_to"], family=d.get("family", "identity"),
                   method=d.get("method", "identity"), matrix=tuple(d.get("matrix") or IDENTITY),
                   domain=d.get("domain"), evidence=d.get("evidence") or {},
                   residuals=d.get("residuals"), uncertainty=d.get("uncertainty", 0.0),
                   sha256=tuple(d.get("sha256") or (None, None)))

    @property
    def fingerprint(self) -> str:
        """The first 12 hex digits of the sha256 of the record's canonical JSON."""
        canonical = json.dumps(self.to_payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- algebra


def _m3(m) -> np.ndarray:
    l11, l12, t1, l21, l22, t2 = (float(v) for v in m)
    return np.array([[l11, l12, t1], [l21, l22, t2], [0.0, 0.0, 1.0]])


def compose(outer, inner) -> tuple:
    """``outer`` after ``inner``: a point goes through ``inner`` first."""
    a = _m3(outer) @ _m3(inner)
    return (float(a[0, 0]), float(a[0, 1]), float(a[0, 2]),
            float(a[1, 0]), float(a[1, 1]), float(a[1, 2]))


def invert(m) -> tuple:
    """The inverse map; refused for a singular linear part."""
    l11, l12, t1, l21, l22, t2 = (float(v) for v in m)
    det = l11 * l22 - l12 * l21
    if not math.isfinite(det) or det == 0.0:
        raise PlacementRefused("a singular placement has no inverse")
    a, b, c, d = l22 / det, -l12 / det, -l21 / det, l11 / det
    return (a, b, -(a * t1 + b * t2), c, d, -(c * t1 + d * t2))


def apply(m, x, y):
    """``(X, Y)`` of the points (x, y), scalars or arrays."""
    l11, l12, t1, l21, l22, t2 = (float(v) for v in m)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return (l11 * x + l12 * y + t1)[()], (l21 * x + l22 * y + t2)[()]


def _stretch(m) -> float:
    """The mean stretch sqrt|det L| of the linear part: how a length scales on average."""
    return math.sqrt(abs(m[0] * m[4] - m[1] * m[3]))


def decompose(matrix, member_step=(1.0, 1.0), anchor_step=(1.0, 1.0)) -> dict:
    """The polar form R(phi)·U·diag(1, parity) of the linear part read between the two datasets'
    image axes, each frame axis signed to run with its index (``*_step`` are the signed axis
    steps). ``stretches``: U's two, the larger first (calibration ratios); ``angle``: phi in
    degrees, from +column toward +row; ``shear``: the larger stretch over the smaller less 1;
    ``parity``: -1 only when one picture mirrors the other."""
    l11, l12, _t1, l21, l22, _t2 = (float(v) for v in matrix)
    lin = (np.diag(np.sign(anchor_step)) @ np.array([[l11, l12], [l21, l22]])
           @ np.diag(np.sign(member_step)))
    parity = -1 if np.linalg.det(lin) < 0 else 1
    w, s, vt = np.linalg.svd(lin @ np.diag([1.0, float(parity)]))
    rot = w @ vt
    return {"stretches": (float(s[0]), float(s[1])),
            "angle": math.degrees(math.atan2(rot[1, 0], rot[0, 0])),
            "shear": float(s[0] / s[1] - 1.0), "parity": parity}


# --------------------------------------------------------------------------- the forest


def _ref(project, source_id):
    ref = project.sources.get(source_id)
    if ref is None:
        raise PlacementRefused(f"no dataset {source_id}")
    return ref


def _name(project, source_id) -> str:
    ref = project.sources.get(source_id)
    if ref is None:
        return str(source_id)
    return ref.label or Path(ref.path).stem or source_id


def _anchor(project, source_id, stored: bool):
    ref = project.sources.get(source_id)
    placement = getattr(ref, "placement", None)
    if placement is None or placement.relative_to not in project.sources:
        return None
    if not stored and ref.placement_aside:
        return None
    return placement.relative_to


def path_up(project, source_id, *, stored: bool = False) -> list:
    """``source_id`` and the anchors above it, to the top of its group. ``stored`` follows every
    stored link, those set aside at open included."""
    path = [source_id]
    while (up := _anchor(project, path[-1], stored)) is not None and up not in path:
        path.append(up)
    return path


def top_of(project, source_id) -> str:
    """The member that tops ``source_id``'s group: the one up its path that holds no link."""
    return path_up(project, source_id)[-1]


def group_of(project, source_id, *, stored: bool = False) -> list:
    """The members ``source_id``'s links connect it to, itself included, in source order."""
    top = path_up(project, source_id, stored=stored)[-1]
    return [m for m in project.sources if path_up(project, m, stored=stored)[-1] == top]


def set_sample(project, source_id, sample_id) -> None:
    """Put ``source_id`` and every member its stored links connect into ``sample_id`` (``None``:
    no sample), so that a group lies in one sample."""
    _ref(project, source_id)
    if sample_id is not None and sample_id not in {s.sample_id for s in project.samples}:
        raise PlacementRefused(f"no sample {sample_id}")
    for member in group_of(project, source_id, stored=True):
        project.sources[member].sample = sample_id


def place(project, source_id, placement: Placement) -> Placement:
    """Store ``placement`` on ``source_id``, replacing the link it held. Refused for an unknown
    dataset, a dataset relative to itself, an anchor in another sample and a link that would close
    a cycle. A placement given without file hashes records the two sources' hashes."""
    member = _ref(project, source_id)
    if placement.relative_to == source_id:
        raise PlacementRefused("a dataset cannot be placed relative to itself")
    anchor = _ref(project, placement.relative_to)
    if member.sample != anchor.sample:
        raise PlacementRefused(f"{_name(project, placement.relative_to)} is in another sample "
                               f"than {_name(project, source_id)}")
    if source_id in path_up(project, placement.relative_to, stored=True):
        raise PlacementRefused(f"placing {_name(project, source_id)} relative to "
                               f"{_name(project, placement.relative_to)} would close a cycle")
    if tuple(placement.sha256) == (None, None):
        placement = dataclasses.replace(placement, sha256=(member.sha256, anchor.sha256))
    member.placement = placement
    member.placement_aside = ""
    return placement


def remove_placement(project, source_id) -> None:
    """Drop ``source_id``'s link: it stays in its sample and tops its own group."""
    ref = _ref(project, source_id)
    ref.placement = None
    ref.placement_aside = ""


def between(project, source, target) -> tuple:
    """``(matrix, uncertainty)``: the map from ``source``'s frame coordinates to ``target``'s,
    composed along the links between them (a link's matrix up the path, its inverse down), and
    the root sum of squares of those links' uncertainties, each carried from its anchor's unit
    into the target's by the mean stretch between them. Refused for a dataset in no sample, two
    samples and two groups."""
    for sid in (source, target):
        if _ref(project, sid).sample is None:
            raise PlacementRefused(f"{_name(project, sid)} is in no sample")
    if project.sources[source].sample != project.sources[target].sample:
        raise PlacementRefused(f"{_name(project, source)} and {_name(project, target)} belong "
                               "to different samples")
    if source == target:
        return IDENTITY, 0.0
    up_s, up_t = path_up(project, source), path_up(project, target)
    if up_s[-1] != up_t[-1]:
        raise PlacementRefused(f"{_name(project, source)} is not tied to "
                               f"{_name(project, target)}")
    common = next(m for m in up_s if m in up_t)

    def to_common(path):
        maps = {common: IDENTITY}
        for k in range(path.index(common) - 1, -1, -1):
            maps[path[k]] = compose(maps[path[k + 1]], project.sources[path[k]].placement.matrix)
        return maps

    from_s, from_t = to_common(up_s), to_common(up_t)
    back = invert(from_t[target])
    total = 0.0
    for path, maps in ((up_s, from_s), (up_t, from_t)):
        for k in range(path.index(common)):
            link = project.sources[path[k]].placement
            total += (link.uncertainty * _stretch(compose(back, maps[path[k + 1]]))) ** 2
    return compose(back, from_s[source]), math.sqrt(total)


def footprint(project, source_id, frames: dict) -> float:
    """The area ``source_id``'s file covers, in µm²: from its own frame when its unit is a length,
    through its placement to a member of its group in a length unit otherwise; 0 without either.
    ``frames`` maps source ids to :func:`dynamix.geo.placement.frame_of` descriptions."""
    frame = frames.get(source_id)
    if frame is None:
        return 0.0
    (dx, dy), (nx, ny) = frame["step"], frame["size"]
    area = abs(dx * dy) * nx * ny
    if frame["unit"] in _MICRONS:
        return area * _MICRONS[frame["unit"]] ** 2
    for other in group_of(project, source_id):
        known = frames.get(other)
        if known is not None and known["unit"] in _MICRONS:
            matrix, _u = between(project, source_id, other)
            return area * _stretch(matrix) ** 2 * _MICRONS[known["unit"]] ** 2
    return 0.0


def root(project, sample_id, frames: dict):
    """The sample's root: the member whose footprint is largest, the earlier source on a tie;
    ``None`` for a sample with no member in ``frames``."""
    best, largest = None, -1.0
    if sample_id is None:
        return None
    for sid, ref in project.sources.items():
        if ref.sample == sample_id and sid in frames:
            area = footprint(project, sid, frames)
            if area > largest:
                best, largest = sid, area
    return best


def display_member(project, source_id, frames: dict) -> str:
    """The member whose frame ``source_id``'s group reads in: the sample's root when the group
    holds it, the group's top otherwise; the dataset itself when it is in no sample. A top that
    holds no frame (a removed dataset keeps its record and the links onto it) gives way to the
    group's member of largest footprint among those in ``frames``, the earlier source on a tie,
    and to the dataset itself when none is."""
    sample = _ref(project, source_id).sample
    if sample is None:
        return source_id
    group = group_of(project, source_id)
    r = root(project, sample, frames)
    if r in group:
        return r
    top = top_of(project, source_id)
    if top in frames:
        return top
    held = [m for m in group if m in frames]
    return max(held, key=lambda m: footprint(project, m, frames), default=source_id)


# --------------------------------------------------------------------------- the header route


def make_domain(member_frame: dict, anchor_frame: dict) -> dict:
    """The ``domain`` a placement records: the unit and signed steps of both frames, from
    :func:`dynamix.geo.placement.frame_of` descriptions."""
    return {side: {"unit": f["unit"], "step": [float(f["step"][0]), float(f["step"][1])]}
            for side, f in (("member", member_frame), ("anchor", anchor_frame))}


def scan_centre(grid, strip: int = 0) -> tuple:
    """The centre of the scanned rows on a file grid ``(xf, dx, yf, dy, nx, ny)``
    (:func:`dynamix.geo.placement.file_grid`), the info strip's ``strip`` rows under the image
    left out."""
    xf, dx, yf, dy, nx, ny = grid
    return xf + (nx - 1) / 2 * dx, yf + (ny - strip - 1) / 2 * dy


def acquired(pose) -> "_dt.datetime | None":
    """When the image of a stage pose was acquired, from its date and time; ``None`` when they
    cannot be read."""
    try:
        return _dt.datetime.fromisoformat(f"{pose['date']}T{pose['time']}")
    except (KeyError, TypeError, ValueError):
        return None


def nearest_in_time(pose, candidates: dict):
    """The key of the pose in ``candidates`` acquired nearest in time to ``pose`` (the anchor the
    header dialog offers first); ``None`` when no time can be compared."""
    when = acquired(pose)
    best, gap = None, math.inf
    for key, other in candidates.items():
        then = acquired(other)
        if when is None or then is None:
            continue
        seconds = abs((then - when).total_seconds())
        if seconds < gap:
            best, gap = key, seconds
    return best


def _same_session(member, anchor) -> None:
    """Refuse a pair the header route cannot place: another instrument or session (date, stage
    rotation, stage tilt), a scan rotation or an image shift, or a key either header lacks."""
    roles = (("this dataset", member), ("the anchor", anchor))
    for role, pose in roles:
        for key, word in (("device", "instrument"), ("date", "date"), ("time", "time")):
            if not pose.get(key):
                raise PlacementRefused(f"the header of {role} names no {word}")
        if acquired(pose) is None:
            raise PlacementRefused(f"the date and time of {role} cannot be read")
        for key, word in (("stage_m", "stage position"), ("image_shift", "image shift")):
            if None in pose[key]:
                raise PlacementRefused(f"the header of {role} has no {word}")
        for key, word in (("stage_rotation_deg", "stage rotation"),
                          ("stage_tilt_deg", "stage tilt"), ("scan_rotation_deg", "scan rotation")):
            if pose.get(key) is None:
                raise PlacementRefused(f"the header of {role} has no {word}")
    if (member["vendor"], member["device"]) != (anchor["vendor"], anchor["device"]):
        raise PlacementRefused(f"another instrument: {member['device']} against "
                               f"{anchor['device']}")
    if member["date"] != anchor["date"]:
        raise PlacementRefused(f"another session: dated {member['date']} against {anchor['date']}")
    for key, word in (("stage_rotation_deg", "stage rotation"), ("stage_tilt_deg", "stage tilt")):
        if not math.isclose(member[key], anchor[key], rel_tol=0.0, abs_tol=1e-9):
            raise PlacementRefused(f"another session: {word} {member[key]:g}° against "
                                   f"{anchor[key]:g}°")
    for role, pose in roles:
        if pose["scan_rotation_deg"] != 0.0:
            raise PlacementRefused(f"a scan rotation of {pose['scan_rotation_deg']:g}° on {role}: "
                                   "a header placement takes none")
        if any(v != 0.0 for v in pose["image_shift"]):
            raise PlacementRefused(f"an image shift on {role}: a header placement takes none")


def from_stage(member, anchor, relative_to: str, *, sense=None) -> Placement:
    """``member``'s placement relative to ``anchor`` (``relative_to``, the anchor's source id)
    from the stage positions their microscope headers record.

    Both frames carry their header pixel sizes in µm, so the placement is a translation with a
    unit linear part: t1 = xc(anchor) - xc(member) + senseX·moveX and
    t2 = yc(anchor) - yc(member) + senseY·moveY, where (xc, yc) is the centre of the scanned rows
    on each FILE grid (:func:`scan_centre`; a window or a display picture gives the whole file's)
    and the stage move is the member's stage position less the anchor's, in µm. That the stage
    names this centre is an assumption the header placements of one session support. ``sense``
    is the vendor's (``sem_header``) unless given. The uncertainty is
    :data:`HEADER_UNCERTAINTY_UM` + :data:`HEADER_DRIFT_UM_PER_MINUTE` per minute between the
    acquisitions. Refused with the reason for a dataset without a header, a frame not in µm, a
    window without ``full_dims``, a pair from two instruments or sessions (date, stage rotation,
    stage tilt), and a scan rotation or an image shift on either."""
    from dynamix.core.sem_header import stage_pose
    from dynamix.geo.placement import file_grid, frame_of

    sides = []
    for role, field in (("this dataset", member), ("the anchor", anchor)):
        prov = getattr(field, "provenance", None) or {}
        if not prov.get("sem_header"):
            raise PlacementRefused(f"{role} has no microscope header")
        try:
            pose = stage_pose(prov["sem_header"])
        except ValueError as exc:
            raise PlacementRefused(f"{role}: {exc}") from exc
        grid = file_grid(field)
        if grid is None:
            raise PlacementRefused(f"{role} is a window that records no full_dims, so the grid "
                                   "of its file is unknown")
        frame = frame_of(field)
        if _MICRONS.get(frame["unit"]) != 1.0:
            raise PlacementRefused(f"{role} is in {frame['unit'] or 'no unit'}, not in µm from "
                                   "its header")
        sides.append((pose, frame, scan_centre(grid, int(prov.get("image_strip_rows") or 0))))
    (pm, fm, cm), (pa, fa, ca) = sides
    _same_session(pm, pa)
    if sense is None:
        sense, status = pa["sense"], pa["sense_status"]
    else:
        status = "given"
    move_x = (pm["stage_m"][0] - pa["stage_m"][0]) * 1e6
    move_y = (pm["stage_m"][1] - pa["stage_m"][1]) * 1e6
    t1 = ca[0] - cm[0] + sense[0] * move_x
    t2 = ca[1] - cm[1] + sense[1] * move_y
    minutes = abs((acquired(pm) - acquired(pa)).total_seconds()) / 60.0
    evidence = {"vendor": pa["vendor"], "keys": {"member": pm["keys"], "anchor": pa["keys"]},
                "acquired": {"member": f"{pm['date']} {pm['time']}",
                             "anchor": f"{pa['date']} {pa['time']}"},
                "minutes": minutes,
                "convention": {"sense": [int(sense[0]), int(sense[1])], "status": status},
                "pixel_size_ratio": [abs(fa["step"][0] / fm["step"][0]),
                                     abs(fa["step"][1] / fm["step"][1])]}
    return Placement(relative_to=relative_to, family="translation", method="header",
                     matrix=(1.0, 0.0, t1, 0.0, 1.0, t2), domain=make_domain(fm, fa),
                     evidence=evidence,
                     uncertainty=HEADER_UNCERTAINTY_UM + HEADER_DRIFT_UM_PER_MINUTE * minutes)


# --------------------------------------------------------------------------- open, save, forks


def _domain_mismatch(domain, member_frame, anchor_frame) -> "str | None":
    for (side, whose), frame in zip(_SIDES, (member_frame, anchor_frame)):
        was = (domain or {}).get(side)
        if not was or frame is None:
            continue
        if was["unit"] != frame["unit"]:
            return f"{whose} frame is in {frame['unit']}, placed in {was['unit']}"
        if not np.allclose(was["step"], frame["step"], rtol=1e-9, atol=0.0):
            return f"{whose} pixel size changed since placed"
    return None


def review_at_open(project, frames: dict, missing=()) -> dict:
    """Set aside, for this session, each placement whose anchor is missing (no such source, or a
    source in ``missing``) or whose ``domain`` differs from a loaded frame (``frames``, as
    :func:`dynamix.geo.placement.frame_of` gives them): its member tops its own group and
    ``SourceRef.placement_aside`` holds the reason. The record itself stays and is saved again.
    Returns ``{source_id: reason}``."""
    reasons = {}
    for sid, ref in project.sources.items():
        ref.placement_aside = ""
        p = ref.placement
        if p is None:
            continue
        if p.relative_to not in project.sources or p.relative_to in missing:
            reason = f"its anchor {_name(project, p.relative_to)} is missing"
        else:
            reason = _domain_mismatch(p.domain, frames.get(sid), frames.get(p.relative_to))
        if reason:
            ref.placement_aside = reason
            reasons[sid] = reason
    return reasons


def placement_marks(project, drifted=()) -> dict:
    """``{source_id: FILE_CHANGED}`` for each placement made on a file that has changed since: its
    own or its anchor's hash differs from the one recorded when it was made, or that source is in
    ``drifted`` (``projectfile.changed_sources``). A marked placement stays in use."""
    marks = {}
    for sid, ref in project.sources.items():
        p = ref.placement
        if p is None:
            continue
        for made, now_id in zip(p.sha256, (sid, p.relative_to)):
            now = project.sources.get(now_id)
            if now is not None and (now_id in drifted
                                    or (made and now.sha256 and made != now.sha256)):
                marks[sid] = FILE_CHANGED
    return marks


def saved_placement(project, source_id) -> "Placement | None":
    """The placement a save writes for ``source_id``: its own, or, when its anchor is a temporary
    dataset (which a save leaves out), its links composed through the temporary ones to the next
    saved member up its path (method "composed"), the uncertainties summed as :func:`between`
    sums them; ``None`` when no saved member lies up the path."""
    p = project.sources[source_id].placement
    if p is None:
        return None
    links, anchor = [p], project.sources.get(p.relative_to)
    if anchor is None or not anchor.temporary:
        return p
    seen = {source_id}
    while anchor is not None and anchor.temporary:
        if anchor.placement is None or anchor.source_id in seen:
            return None
        seen.add(anchor.source_id)
        links.append(anchor.placement)
        anchor = project.sources.get(anchor.placement.relative_to)
    if anchor is None:
        return None
    to_saved, total = IDENTITY, 0.0
    for link in reversed(links):
        total += (link.uncertainty * _stretch(to_saved)) ** 2
        to_saved = compose(to_saved, link.matrix)
    domain = ({"member": p.domain["member"], "anchor": links[-1].domain["anchor"]}
              if p.domain and links[-1].domain else None)
    return Placement(relative_to=anchor.source_id, method="composed", matrix=to_saved,
                     family=max((link.family for link in links), key=FAMILIES.index),
                     domain=domain,
                     evidence={"composed_of": [link.fingerprint for link in links],
                               "through": [_name(project, link.relative_to)
                                           for link in links[:-1]]},
                     uncertainty=math.sqrt(total), sha256=(p.sha256[0], links[-1].sha256[1]))


def link_fork(project, fork_id, parent_id, domain=None) -> Placement:
    """A derivative fork's link: its axes are its parent's frame coordinates, so it stands at
    identity relative to the parent, and it joins the parent's sample."""
    set_sample(project, fork_id, _ref(project, parent_id).sample)
    return place(project, fork_id, Placement(relative_to=parent_id, method="identity",
                                             domain=domain))


def link_forks_at_open(project, from_sha256: dict, frames: "dict | None" = None) -> list:
    """Link each fork saved before placements existed, one that holds no placement and joins no
    sample, to the source whose hash its file records as its parent's (``from_sha256``: fork
    source id to ``derived.from_sha256``). A fork that holds a placement or joins a sample keeps
    what it has, so a link removed from a fork in a sample stays removed; a fork whose parent hash
    names no other source is left as it is. Returns the ids linked."""
    frames = frames or {}
    linked = []
    for fork_id, digest in from_sha256.items():
        ref = project.sources.get(fork_id)
        if ref is None or ref.placement is not None or ref.sample is not None or not digest:
            continue
        parent = next((sid for sid, s in project.sources.items()
                       if sid != fork_id and s.sha256 == digest), None)
        if parent is None:
            continue
        domain = (make_domain(frames[fork_id], frames[parent])
                  if fork_id in frames and parent in frames else None)
        try:
            link_fork(project, fork_id, parent, domain=domain)
        except PlacementRefused:
            continue
        linked.append(fork_id)
    return linked
