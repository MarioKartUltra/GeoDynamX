# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The spectrum pipeline's objects and its registry (spec 48), without Qt.

A :class:`PartitionFunctions` is what a fitting tool holds and shows: the scale-side tables of
one method over one sample set. A :class:`Spectrum` is what a tool publishes and what the
Spectra window draws: the four curves of q (τ, h, D, c) when the method has them, the D(h)
points, a class per point (an estimate, an upper bound where a finite-grid minimum sat on an
edge, or a value still falling at γ max), the bars with their kind, one tangent or none, the
spectrum's type (of a function, read as h and D(h); of a measure, read as α and f(α)), the
identity the fit ran under, and the display state. The :class:`SpectrumRegistry` keeps the
session's rows in legend order in two states: a live row is a producer's current estimate,
replaced in place on every publish and kept, marked stale, when its layer lands anew; a pinned
row is a snapshot that changes only in name, symbology, visibility and tangent. A pin identical
to a pinned row (one kind, one identity: the producing result's tool identity, the scale window,
the fit mode, the table and the producer's settings) updates it in place; a replace swaps a
producer's latest pin for a new fit and keeps the superseded state in ``previous``, so a record
shows what changed. The registry also keeps each tool's state per layer, so a closed tool window
reopens where it was. Pinned rows save with the project; a row removed before any export leaves
no record."""
from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field

import numpy as np

from dynamix.core.spectra import CUMULANT_SIGN, specific_heat

__all__ = ["CURVES", "KINDS", "PF_KINDS", "POINT_CLASSES", "PartitionFunctions", "STATES", "Spectrum",
           "SpectrumRegistry", "Symbology", "TANGENT_KEYS", "TYPES", "ToolState", "plain", "renyi_dq",
           "tangent_at"]

#: What produced a spectrum: the partition fitter's canonical fit, its histogram and box-counting
#: constructions, the generalized (Touchette-Beck) inversion, large deviations, the log-cumulant
#: expansion, the structure functions, and the partition fitter over the DWT or CWT leaders' table.
KINDS = ("canonical", "histogram", "boxcount", "generalized", "large_deviations", "cumulant",
         "structure_functions", "dwt_leaders", "cwt_leaders", "grand_canonical")
#: The kinds of scale-side tables a tool holds.
PF_KINDS = ("wtmm", "structure_functions", "cumulants", "large_deviations", "generalized")
#: The curves of q a spectrum may carry.
CURVES = ("tau", "h", "D", "c")
#: A point's class: a minimum reached inside the grid, one that sat on a q or δ edge (an upper
#: bound), one still falling at γ max (an upper bound too, looser).
POINT_CLASSES = ("estimate", "upper_bound", "unconverged")
#: A function's spectrum reads h and D(h); a measure's reads α and f(α) with the Rényi D_q.
TYPES = ("function", "measure")
#: A live row follows its producer; a pinned row is a snapshot.
STATES = ("live", "pinned")
#: The keys a tangent holds: the point of contact, its slope (the q) and its D-intercept
#: (−τ(q)); ``origin`` says where the q came from and is optional.
TANGENT_KEYS = ("q_c", "h_c", "D_c", "slope", "intercept")
TANGENT_ORIGINS = ("kink", "chosen", "supporting")
#: The identity keys whose change ``previous`` reports.
_IDENTITY_KEYS = ("tool", "scale_window", "fit_mode", "table", "settings")


def _array(values) -> "np.ndarray | None":
    return None if values is None else np.asarray(values, dtype=np.float64).ravel()


def plain(value):
    """``value`` in JSON's types: arrays and tuples as lists, numpy scalars as Python numbers,
    non-finite floats as None."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _identity_text(identity: dict) -> str:
    return json.dumps(plain(identity), sort_keys=True)


@dataclass
class Symbology:
    """How a row draws beyond its colour: the marker and its size, the line and its width, the
    tangent's line and width, its label (off, the intercept's value alone, or the full statement)
    and where the label was dragged to (None: at the intercept, x = 0)."""

    marker: str = "o"
    marker_size: float = 4.0
    line: str = "solid"
    line_width: float = 1.4
    tangent_line: str = "dashed"
    tangent_width: float = 1.2
    tangent_label: str = "value"
    tangent_label_pos: "list | None" = None

    MARKERS = ("o", "s", "t", "d", "x", "none")
    LINES = ("none", "solid", "dashed", "dotted")
    TANGENT_LINES = ("solid", "dashed", "dotted")
    LABELS = ("off", "value", "full")

    def __post_init__(self) -> None:
        if self.marker not in self.MARKERS:
            raise ValueError(f"unknown marker {self.marker!r}; expected one of {self.MARKERS}")
        if self.line not in self.LINES:
            raise ValueError(f"unknown line {self.line!r}; expected one of {self.LINES}")
        if self.tangent_line not in self.TANGENT_LINES:
            raise ValueError(f"unknown tangent line {self.tangent_line!r}; expected one of {self.TANGENT_LINES}")
        if self.tangent_label not in self.LABELS:
            raise ValueError(f"unknown tangent label {self.tangent_label!r}; expected one of {self.LABELS}")
        self.marker_size, self.line_width = float(self.marker_size), float(self.line_width)
        self.tangent_width = float(self.tangent_width)
        if self.tangent_label_pos is not None:
            x, y = self.tangent_label_pos
            self.tangent_label_pos = [float(x), float(y)]

    def as_dict(self) -> dict:
        return {"marker": self.marker, "marker_size": self.marker_size, "line": self.line,
                "line_width": self.line_width, "tangent_line": self.tangent_line,
                "tangent_width": self.tangent_width, "tangent_label": self.tangent_label,
                "tangent_label_pos": self.tangent_label_pos}


@dataclass(eq=False)
class PartitionFunctions:
    """The scale-side tables of one method over one sample set: the grids ``q`` and ``log2_a``,
    the arrays by name (``Z``, ``h``, ``D``, ``c`` for the WTMM; ``S`` for the structure
    functions; ``C`` for the cumulants; ``counts`` for the large deviations; ``tau_g`` with its
    ``gamma`` and ``delta`` grids for the generalized inversion), the samples per scale, the sample
    set with its table choice, the identity (layer, result, recipe) and the tool's settings. A
    table of the WTMM or structure-function kinds is checked against the grids; the others keep
    their own axes."""

    kind: str
    q: np.ndarray
    log2_a: np.ndarray
    tables: dict = field(default_factory=dict)
    occupation: "np.ndarray | None" = None
    sample_set: dict = field(default_factory=dict)
    identity: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    key: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        if self.kind not in PF_KINDS:
            raise ValueError(f"unknown table kind {self.kind!r}; expected one of {PF_KINDS}")
        self.q, self.log2_a = _array(self.q), _array(self.log2_a)
        self.tables = {str(k): np.asarray(v) for k, v in dict(self.tables).items()}
        if self.kind in ("wtmm", "structure_functions"):
            for name, table in self.tables.items():
                if table.shape[:2] != (self.q.size, self.log2_a.size):
                    raise ValueError(f"table {name!r} is {table.shape}, the grids are "
                                     f"({self.q.size}, {self.log2_a.size})")
        if self.occupation is not None:
            self.occupation = np.asarray(self.occupation, dtype=np.float64).ravel()
            if self.occupation.size != self.log2_a.size:
                raise ValueError("occupation has one count per scale")

    def record(self) -> dict:
        """The tables as a record lists them: the grids, the names and shapes, the occupation,
        the sample set, the identity and the settings."""
        return plain({"kind": self.kind, "key": self.key, "q": self.q, "log2_a": self.log2_a,
                      "tables": {k: list(v.shape) for k, v in self.tables.items()},
                      "occupation": self.occupation, "sample_set": self.sample_set,
                      "identity": self.identity, "settings": self.settings})


def _current_set_names(record: dict) -> dict:
    """``record`` (an identity or a producer) with a legacy sample-set name, in its ``table`` and its
    settings' ``set``, mapped to the current one (:data:`dynamix.model.samples.LEGACY_SET_NAMES`)."""
    from dynamix.model.samples import set_name

    out = copy.deepcopy(dict(record))
    if "table" in out:
        out["table"] = set_name(out["table"])
    settings = out.get("settings")
    if isinstance(settings, dict) and "set" in settings:
        settings["set"] = set_name(settings["set"])
    return out


def _tables(value):
    """A generalized row's tables as arrays, validated; None stays None."""
    if value is None:
        return None
    t = {k: np.asarray(value[k], dtype=np.float64) for k in ("q", "gamma", "delta", "tau", "h", "D")}
    shape = (t["q"].size, t["gamma"].size, t["delta"].size)
    for k in ("tau", "h", "D"):
        if t[k].ndim == 2:
            t[k] = t[k][:, :, None]
        if t[k].shape != shape:
            raise ValueError(f"tables: {k} has shape {t[k].shape}, expected {shape}")
    return t


def curves_at(tables: dict, gamma: float, delta: float) -> tuple:
    """The curves of q of a generalized row at the grid pair nearest ``(gamma, delta)``: τ(q), h(q)
    and D(q) from the tables and c(q) = −q² τ″ from that τ(q). Returns ``(curves, γ, δ)`` with the
    pair used. At γ = 0 every δ gives the same curves, the Legendre ones."""
    t = _tables(tables)
    gi = int(np.argmin(np.abs(t["gamma"] - float(gamma))))
    di = int(np.argmin(np.abs(t["delta"] - float(delta))))
    q, tau = t["q"], t["tau"][:, gi, di]
    curves = {"tau": (q, tau), "h": (q, t["h"][:, gi, di]), "D": (q, t["D"][:, gi, di])}
    c = specific_heat(q, tau)
    if np.isfinite(c).any():
        curves["c"] = (q, c)
    return curves, float(t["gamma"][gi]), float(t["delta"][di])


@dataclass(eq=False)
class Spectrum:
    """One spectrum: the D(h) points ``h`` and ``D`` with their bars (None without), a class per
    point, the curves of q the method has, the tangent when one was set, the identity an identical
    pin matches, the producer (the sending window, the producing tool and the table, without the
    scale window) a replace matches, the state and the display state. ``q`` and ``tau`` mirror
    the ``tau`` curve for the drawing code that reads them. Every bar spans ±1σ; ``err_kind``
    names which σ in a few words and ``err_method`` says how it was computed."""

    name: str
    full_name: str
    kind: str
    h: np.ndarray
    D: np.ndarray
    dh: "np.ndarray | None" = None
    dD: "np.ndarray | None" = None
    q: "np.ndarray | None" = None
    tau: "np.ndarray | None" = None
    tangent: "dict | None" = None
    err_kind: str = ""
    err_method: str = ""
    identity: dict = field(default_factory=dict)
    producer: dict = field(default_factory=dict)
    colour: str = ""
    visible: bool = True
    show_errors: bool = True
    show_tangent: bool = True
    default_name: str = ""
    renamed: bool = False
    key: str = field(default_factory=lambda: uuid.uuid4().hex)
    curves: dict = field(default_factory=dict)
    #: A generalized row's whole (q, γ, δ) tables (``q``, ``gamma``, ``delta`` grids; ``tau``, ``h``,
    #: ``D`` of shape (n_q, n_γ, n_δ)), so its curves of q can be read at any pair (:func:`curves_at`).
    tables: "dict | None" = None
    point_class: "np.ndarray | None" = None
    type: str = "function"
    tangent_origin: str = "kink"
    previous: "dict | None" = None
    source: "str | None" = None
    state: str = "live"
    stale: bool = False
    symbology: Symbology = field(default_factory=Symbology)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown spectrum kind {self.kind!r}; expected one of {KINDS}")
        if self.type not in TYPES:
            raise ValueError(f"unknown spectrum type {self.type!r}; expected one of {TYPES}")
        if self.state not in STATES:
            raise ValueError(f"unknown state {self.state!r}; expected one of {STATES}")
        self.h, self.D = _array(self.h), _array(self.D)
        if self.h.shape != self.D.shape:
            raise ValueError(f"h and D differ in length: {self.h.size} and {self.D.size}")
        self.dh, self.dD, self.q, self.tau = (_array(a) for a in (self.dh, self.dD, self.q, self.tau))
        for name, err in (("dh", self.dh), ("dD", self.dD)):
            if err is not None and err.shape != self.h.shape:
                raise ValueError(f"{name} differs in length from h: {err.size} and {self.h.size}")
        if (self.q is None) != (self.tau is None) or (self.q is not None and self.q.shape != self.tau.shape):
            raise ValueError("q and tau come together, of one length")
        self.curves = {str(k): self._curve(k, v) for k, v in dict(self.curves).items()}
        if self.q is not None and "tau" not in self.curves:
            self.curves["tau"] = {"q": self.q, "values": self.tau, "errors": None}
        if "tau" in self.curves and self.q is None:
            self.q, self.tau = self.curves["tau"]["q"], self.curves["tau"]["values"]
        self.tables = _tables(self.tables)
        if self.point_class is None:
            self.point_class = np.full(self.h.size, "estimate", dtype="<U12")
        else:
            self.point_class = np.asarray(self.point_class, dtype="<U12").ravel()
            if self.point_class.shape != self.h.shape:
                raise ValueError("one class per point")
            bad = sorted(set(self.point_class.tolist()) - set(POINT_CLASSES))
            if bad:
                raise ValueError(f"unknown point classes {bad}; expected {POINT_CLASSES}")
        if self.tangent is not None:
            missing = [k for k in TANGENT_KEYS if k not in self.tangent]
            if missing:
                raise ValueError(f"the tangent lacks {missing}")
            if "origin" in self.tangent:
                self.tangent_origin = str(self.tangent["origin"])
            self.tangent = {k: float(self.tangent[k]) for k in TANGENT_KEYS}
        if self.tangent_origin not in TANGENT_ORIGINS:
            raise ValueError(f"unknown tangent origin {self.tangent_origin!r}; expected {TANGENT_ORIGINS}")
        if isinstance(self.symbology, dict):
            self.symbology = Symbology(**self.symbology)
        self.name = str(self.name or self.full_name)
        self.default_name = str(self.default_name or self.name)

    @staticmethod
    def _curve(name: str, value) -> dict:
        if name not in CURVES:
            raise ValueError(f"unknown curve {name!r}; expected one of {CURVES}")
        if isinstance(value, dict):
            q, values, errors = value.get("q"), value.get("values"), value.get("errors")
        else:
            q, values, errors = (tuple(value) + (None,))[:3]
        q, values, errors = _array(q), _array(values), _array(errors)
        if q is None or values is None or q.shape != values.shape:
            raise ValueError(f"curve {name!r}: q and values come together, of one length")
        if errors is not None and errors.shape != q.shape:
            raise ValueError(f"curve {name!r}: errors differ in length from q")
        return {"q": q, "values": values, "errors": errors}

    # -- what the drawing and the records read ---------------------------------------------

    @property
    def has_errors(self) -> bool:
        return self.dD is not None or self.dh is not None

    @property
    def bars_named(self) -> bool:
        """Whether bars, when present, say what they are; the producers' contract test checks
        it, since a producer without a kind is a producer to fix, not a row to refuse."""
        return not self.has_errors or bool(self.err_kind)

    @property
    def has_bounds(self) -> bool:
        return bool((self.point_class != "estimate").any())

    @property
    def layer_id(self):
        return (self.identity.get("tool") or {}).get("layer_id")

    @property
    def scale_window(self):
        return self.identity.get("scale_window")

    @property
    def fit_mode(self):
        return self.identity.get("fit_mode")

    @property
    def table(self):
        return self.identity.get("table")

    @property
    def settings(self) -> dict:
        return dict(self.identity.get("settings") or {})

    def tooltip(self) -> str:
        """The full name, then for an entry with bars their kind and how they were computed."""
        if not self.has_errors:
            return self.full_name
        kind = f": {self.err_kind}" if self.err_kind else ""
        method = f"\n{self.err_method}" if self.err_method else ""
        return f"{self.full_name}\nbars ±1σ{kind}{method}"

    def same_fit_as(self, other: "Spectrum") -> bool:
        """Whether ``other`` is this spectrum fitted again: one kind, one identity (the tool
        identity, the scale window, the fit mode, the table and the settings); the name, the
        state and the symbology do not count."""
        return self.kind == other.kind and _identity_text(self.identity) == _identity_text(other.identity)

    same_as = same_fit_as

    def same_producer_as(self, other: "Spectrum") -> bool:
        """Whether ``other`` comes from this spectrum's producer on this layer: the live row a
        publish replaces."""
        return (self.kind == other.kind and self.layer_id == other.layer_id
                and _identity_text(self.producer) == _identity_text(other.producer))

    def record(self) -> dict:
        """The row as a figure record lists it: the names, the kind, the type, the identity, the
        scale window, the fit mode and the table, the point classes, whether its bars were drawn
        (each ±1σ, its kind and method named), the tangent drawn with it, the state, the
        symbology and what it superseded; a log-cumulant expansion also names its sign."""
        ident = dict(self.identity)
        out = {"name": self.name, "full_name": self.full_name, "kind": self.kind, "type": self.type,
               "identity": {k: v for k, v in ident.items() if k not in ("scale_window", "fit_mode", "table")},
               "scale_window": ident.get("scale_window"), "fit_mode": ident.get("fit_mode"),
               "table": ident.get("table"), "source": self.source,
               "point_class": self.point_class.tolist(),
               "errors": bool(self.show_errors and self.has_errors),
               "bars": "±1σ" if self.has_errors else None,
               "err_kind": self.err_kind or None, "err_method": self.err_method or None,
               "tangent": self.tangent if self.show_tangent else None,
               "tangent_origin": self.tangent_origin if (self.tangent is not None and self.show_tangent) else None,
               "state": self.state, "stale": self.stale,
               "symbology": {"colour": self.colour, **self.symbology.as_dict(), "bars": self.show_errors,
                             "tangent": self.show_tangent},
               "previous": self.previous}
        if self.kind == "cumulant":
            out["cumulant_sign"] = CUMULANT_SIGN
        return plain(out)

    def saved(self) -> dict:
        """The row as the project file keeps it: the record plus the arrays, so it draws again
        without a recomputation."""
        return plain({**self.record(), "key": self.key, "default_name": self.default_name,
                      "renamed": self.renamed, "visible": self.visible, "producer": self.producer,
                      "identity_full": self.identity, "h": self.h, "D": self.D, "dh": self.dh, "dD": self.dD,
                      "curves": {k: {"q": v["q"], "values": v["values"], "errors": v["errors"]}
                                 for k, v in self.curves.items()},
                      "tables": self.tables,
                      "tangent_set": self.tangent, "tangent_origin_set": self.tangent_origin})

    @classmethod
    def from_saved(cls, saved: dict) -> "Spectrum":
        """The row a project file kept, pinned."""
        sym = dict(saved.get("symbology") or {})
        colour = sym.pop("colour", "")
        bars, tangent_on = sym.pop("bars", True), sym.pop("tangent", True)
        curves = {k: (v["q"], v["values"], v.get("errors")) for k, v in (saved.get("curves") or {}).items()}
        identity, producer = _current_set_names(saved.get("identity_full") or {}), _current_set_names(saved.get("producer") or {})
        return cls(name=saved["name"], full_name=saved["full_name"], kind=saved["kind"],
                   h=saved["h"], D=saved["D"], dh=saved.get("dh"), dD=saved.get("dD"),
                   tangent=saved.get("tangent_set"), err_kind=saved.get("err_kind") or "",
                   err_method=saved.get("err_method") or "", identity=identity,
                   producer=producer, colour=colour, visible=bool(saved.get("visible", True)),
                   show_errors=bool(bars), show_tangent=bool(tangent_on),
                   default_name=saved.get("default_name") or "", renamed=bool(saved.get("renamed", False)),
                   key=saved.get("key") or uuid.uuid4().hex, curves=curves, tables=saved.get("tables"),
                   point_class=saved.get("point_class"), type=saved.get("type") or "function",
                   tangent_origin=saved.get("tangent_origin_set") or "kink",
                   previous=saved.get("previous"), source=saved.get("source"), state="pinned",
                   symbology=Symbology(**sym) if sym else Symbology())


@dataclass
class ToolState:
    """What a tool window holds for one layer: its settings, its tables, the spectrum it
    published, its geometry, and whether the layer landed anew since."""

    tool_id: str
    layer_id: object
    settings: dict = field(default_factory=dict)
    partition_functions: "PartitionFunctions | None" = None
    spectrum: "Spectrum | None" = None
    geometry: "bytes | None" = None
    stale: bool = False


def tangent_at(spectrum: Spectrum, q: float, origin: str = "chosen") -> dict:
    """The tangent of slope ``q`` to ``spectrum``. With the τ, h and D curves it is exact: the
    line D = q h − τ(q) through (h(q), D(q)), the curves read at ``q`` on their grid (linear
    between nodes, ``q`` inside the grid). Without them it is the supporting line of slope ``q``
    to the points, touching at the point that maximises D − q h, and its origin reads
    ``supporting`` whatever was asked."""
    q = float(q)
    c = spectrum.curves
    if all(k in c for k in ("tau", "h", "D")) and origin != "supporting":
        grid = c["tau"]["q"]
        if not (grid.min() <= q <= grid.max()):
            raise ValueError(f"q = {q:g} is outside the curves' grid [{grid.min():g}, {grid.max():g}]")
        order = np.argsort(grid)
        tau = float(np.interp(q, grid[order], c["tau"]["values"][order]))
        h_c = float(np.interp(q, c["h"]["q"][np.argsort(c["h"]["q"])], c["h"]["values"][np.argsort(c["h"]["q"])]))
        D_c = float(np.interp(q, c["D"]["q"][np.argsort(c["D"]["q"])], c["D"]["values"][np.argsort(c["D"]["q"])]))
        return {"q_c": q, "h_c": h_c, "D_c": D_c, "slope": q, "intercept": -tau,
                "origin": origin if origin in TANGENT_ORIGINS else "chosen"}
    finite = np.isfinite(spectrum.h) & np.isfinite(spectrum.D)
    if not finite.any():
        raise ValueError("no finite point to support a tangent")
    gap = np.where(finite, spectrum.D - q * spectrum.h, -np.inf)
    i = int(np.argmax(gap))
    return {"q_c": q, "h_c": float(spectrum.h[i]), "D_c": float(spectrum.D[i]), "slope": q,
            "intercept": float(gap[i]), "origin": "supporting"}


def renyi_dq(spectrum: Spectrum) -> "dict | None":
    """The Rényi dimensions of a measure's spectrum: from the direct h and D curves,
    D_q = [q h(q) − D(q)] / (q − 1) away from q = 1 and D₁ = D(1) at q = 1, read on the grid
    or between its nodes, never as a limit; from a τ curve alone, τ(q)/(q − 1) with q = 1
    interpolated between its neighbours, and ``interpolated`` says so. None without curves."""
    c = spectrum.curves
    if "h" in c and "D" in c:
        q, h = c["h"]["q"], c["h"]["values"]
        D = np.interp(q, c["D"]["q"][np.argsort(c["D"]["q"])], c["D"]["values"][np.argsort(c["D"]["q"])])
        at_one = np.isclose(q, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            dq = np.where(at_one, D, (q * h - D) / (q - 1.0))
        return {"q": q, "D_q": dq, "interpolated": False}
    if "tau" in c:
        q, tau = c["tau"]["q"], c["tau"]["values"]
        order = np.argsort(q)
        q, tau = q[order], tau[order]
        with np.errstate(divide="ignore", invalid="ignore"):
            dq = tau / (q - 1.0)
        at_one = np.isclose(q, 1.0)
        if at_one.any():
            off = ~at_one
            dq[at_one] = np.interp(1.0, q[off], dq[off]) if off.sum() >= 2 else np.nan
        return {"q": q, "D_q": dq, "interpolated": True}
    return None


def _previous_of(old: Spectrum, new: Spectrum) -> dict:
    """What ``new`` supersedes in ``old``: the identity's keys that changed, and the old window
    and settings, for the record."""
    changed = [k for k in _IDENTITY_KEYS
               if _identity_text(old.identity.get(k)) != _identity_text(new.identity.get(k))]
    return plain({"identity": old.identity, "scale_window": old.scale_window, "settings": old.settings,
                  "changed": changed})


class SpectrumRegistry:
    """The session's rows in legend order, live and pinned, and the tools' states per layer."""

    def __init__(self) -> None:
        self._entries: list[Spectrum] = []
        self._sent: dict[str, int] = {}             # key -> when last pinned or replaced
        self._clock = 0
        self._tool_states: dict[tuple, ToolState] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self, state: "str | None" = None) -> list[Spectrum]:
        """The rows in legend order; ``state`` keeps one state only."""
        return [e for e in self._entries if state is None or e.state == state]

    def get(self, key: str) -> Spectrum:
        for entry in self._entries:
            if entry.key == key:
                return entry
        raise KeyError(key)

    def _stamp(self, key: str) -> str:
        self._clock += 1
        self._sent[key] = self._clock
        return key

    def _take_over(self, i: int, spectrum: Spectrum, *, previous: bool = False) -> str:
        """``spectrum`` in place of entry ``i``: the data and the producer's display name are the
        new ones; the key, the legend position, the name a rename gave, the colour, the symbology,
        the visibility, the type and the bars and tangent switches the old entry's; with
        ``previous``, the old state is kept on the new row for the record."""
        old = self._entries[i]
        spectrum.key, spectrum.colour, spectrum.visible = old.key, old.colour, old.visible
        spectrum.show_errors, spectrum.show_tangent = old.show_errors, old.show_tangent
        spectrum.symbology, spectrum.type, spectrum.state = old.symbology, old.type, old.state
        if old.renamed:
            spectrum.name, spectrum.renamed = old.name, True
        if previous:
            spectrum.previous = _previous_of(old, spectrum)
        spectrum.stale = False
        self._entries[i] = spectrum
        return self._stamp(spectrum.key)

    # -- live rows -----------------------------------------------------------------------

    def publish(self, spectrum: Spectrum) -> str:
        """A producer's current estimate: its live row updated in place, or a new live row,
        listed but not drawn until ticked or pinned. A row that was stale records what changed."""
        spectrum.state = "live"
        for i, old in enumerate(self._entries):
            if old.state == "live" and old.same_producer_as(spectrum):
                return self._take_over(i, spectrum, previous=old.stale)
        spectrum.visible = False
        self._entries.append(spectrum)
        return spectrum.key

    def mark_stale(self, layer_id) -> list[str]:
        """The layer landed anew: its live rows and tool states are stale until refit. Returns
        the keys marked."""
        marked = []
        for entry in self._entries:
            if entry.state == "live" and entry.layer_id == layer_id:
                entry.stale = True
                marked.append(entry.key)
        for (lid, _tool), state in self._tool_states.items():
            if lid == layer_id:
                state.stale = True
        return marked

    # -- pinned rows ---------------------------------------------------------------------

    def pin(self, key: str) -> str:
        """A snapshot of the live row ``key``, drawn, in its producer's colour; a pin identical
        to a pinned row updates that row in place. Returns the pinned row's key."""
        live = self.get(key)
        snap = copy.deepcopy(live)
        snap.key, snap.state, snap.stale, snap.visible, snap.previous = uuid.uuid4().hex, "pinned", False, True, None
        return self.add(snap)

    def add(self, spectrum: Spectrum) -> str:
        """Append ``spectrum`` as a pinned row, or update in place the pinned row it is
        identical to (one kind, one identity). Returns the row's key."""
        spectrum.state = "pinned"
        for i, old in enumerate(self._entries):
            if old.state == "pinned" and old.same_fit_as(spectrum):
                return self._take_over(i, spectrum)
        self._entries.append(spectrum)
        return self._stamp(spectrum.key)

    def replace(self, key: str, spectrum: Spectrum) -> str:
        """``spectrum`` in place of the pinned row ``key``, keeping its key, legend position,
        colour, visibility, switches and a name a rename gave, and keeping the superseded
        identity in ``previous``. When another pinned row is identical to ``spectrum`` the two
        would be duplicates: the earlier of them in board order takes ``spectrum`` and the later
        goes. Returns the key that holds ``spectrum``."""
        spectrum.state = "pinned"
        i = self._entries.index(self.get(key))
        twin = next((j for j, e in enumerate(self._entries)
                     if j != i and e.state == "pinned" and e.same_fit_as(spectrum)), None)
        if twin is not None:
            i, later = min(i, twin), max(i, twin)
            self._sent.pop(self._entries.pop(later).key, None)
        return self._take_over(i, spectrum, previous=True)

    def latest_of(self, kind: str, producer: dict) -> "str | None":
        """The key of the most recently pinned or replaced row of ``kind`` from ``producer``,
        else None."""
        text = _identity_text(producer)
        keys = [e.key for e in self._entries
                if e.state == "pinned" and e.kind == kind and _identity_text(e.producer) == text]
        return max(keys, key=self._sent.__getitem__, default=None)

    # -- display state -------------------------------------------------------------------

    def remove(self, key: str) -> None:
        self._entries.remove(self.get(key))
        self._sent.pop(key, None)

    def rename(self, key: str, name: str) -> None:
        """The display name; an empty one restores the producer's display name."""
        entry, text = self.get(key), str(name).strip()
        entry.name = text or entry.default_name
        entry.renamed = entry.name != entry.default_name

    def set_visible(self, key: str, on: bool) -> None:
        self.get(key).visible = bool(on)

    def set_show_errors(self, key: str, on: bool) -> None:
        self.get(key).show_errors = bool(on)

    def set_show_tangent(self, key: str, on: bool) -> None:
        self.get(key).show_tangent = bool(on)

    def set_colour(self, key: str, colour: str) -> None:
        self.get(key).colour = str(colour)

    def set_symbology(self, key: str, symbology: "Symbology | dict") -> None:
        self.get(key).symbology = symbology if isinstance(symbology, Symbology) else Symbology(**symbology)

    def set_type(self, key: str, type_: str) -> None:
        if type_ not in TYPES:
            raise ValueError(f"unknown spectrum type {type_!r}; expected one of {TYPES}")
        self.get(key).type = type_

    def set_curves_at(self, key: str, gamma: float, delta: float) -> tuple:
        """A generalized row's curves of q read at the (γ, δ) of its tables nearest the pair asked
        (the Spectra window's "Curves at γ, δ…"): τ(q), h(q), D(q) and c(q) replaced, the pair
        recorded in the identity's settings as ``curves_at``, a tangent re-read at its q on the
        new curves. Returns the pair used. Refused on a row without tables."""
        entry = self.get(key)
        if entry.tables is None:
            raise ValueError(f"{entry.name}: no (q, γ, δ) tables on this row")
        curves, g, d = curves_at(entry.tables, gamma, delta)
        entry.curves = {k: entry._curve(k, v) for k, v in curves.items()}
        entry.q, entry.tau = entry.curves["tau"]["q"], entry.curves["tau"]["values"]
        entry.identity.setdefault("settings", {})["curves_at"] = {"gamma": g, "delta": d}
        if entry.tangent is not None and entry.tangent.get("slope") is not None:
            self.set_tangent(key, tangent_at(entry, float(entry.tangent["slope"])))
        return g, d

    def set_tangent(self, key: str, tangent: "dict | None") -> None:
        """The row's one tangent (None takes it off); the dict as :func:`tangent_at` makes it."""
        entry = self.get(key)
        entry.tangent = None
        if tangent is not None:
            entry.tangent = dict(tangent)
            entry.__post_init__()           # splits the origin off and checks the keys
        entry.show_tangent = tangent is not None

    def move(self, key: str, step: int) -> None:
        """Move the row ``step`` places (negative: towards the front), stopping at the ends."""
        entry = self.get(key)
        i = self._entries.index(entry)
        j = min(max(i + int(step), 0), len(self._entries) - 1)
        self._entries.insert(j, self._entries.pop(i))

    # -- tool state ----------------------------------------------------------------------

    def tool_state(self, layer_id, tool_id: str) -> "ToolState | None":
        return self._tool_states.get((layer_id, str(tool_id)))

    def set_tool_state(self, state: ToolState) -> None:
        self._tool_states[(state.layer_id, str(state.tool_id))] = state

    def forget_tool_states(self, layer_id) -> None:
        for key in [k for k in self._tool_states if k[0] == layer_id]:
            self._tool_states.pop(key)

    # -- the project file ----------------------------------------------------------------

    def saved(self) -> list[dict]:
        """The pinned rows, in order, as the project file keeps them."""
        return [e.saved() for e in self._entries if e.state == "pinned"]

    def load_saved(self, rows: list) -> list[str]:
        """The project file's rows appended as pinned rows. Returns their keys."""
        keys = []
        for row in rows or []:
            spectrum = Spectrum.from_saved(row)
            self._entries.append(spectrum)
            keys.append(self._stamp(spectrum.key))
        return keys
