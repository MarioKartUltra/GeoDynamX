# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The D(h) comparison board on the shell side: the board as a QObject that says when it changes,
the path every fitting window sends a spectrum by, the comparison drawn on a D(h) panel and the
board's inspector.

The main window owns one :class:`SpectraBoardModel` (``MainWindow.spectra_board``); a window
finds it through its parents (:func:`board_of`). A sender builds a
:class:`~dynamix.model.spectra_board.SentSpectrum` from its fit (:func:`from_fit`) and hands it to
:func:`send`, which adds it, or with ``replace`` swaps the most recent entry of its kind from the
same window and producing tool (the :class:`ReplaceButton` beside each Send); the board's
``sent`` signal carries the status line naming what was sent or replaced and
``boardChanged`` redraws the comparison (:class:`BoardComparison`, the D(h) construction
window's)."""
from __future__ import annotations

import weakref

import numpy as np
from PySide6 import QtCore, QtWidgets

from dynamix.model import spectra as spectra_model
from dynamix.core import spectra
from dynamix.model.samples import CHAINS, CHAINS_SUP, H_CHAINS, RAW
from dynamix.model.spectra_board import SentSpectrum, SpectraBoard

__all__ = ["BOARD_HUES", "EQ39_SIGMAS", "ERROR_BARS", "ReplaceButton",
           "SpectraBoardModel", "ancestor_with", "board_of", "dh_view_range", "from_fit", "generalized_entry",
           "jackknife_se", "kind_of_method", "landed_dialog", "method_of", "producer_of", "say", "send", "send_button", "send_landed", "short_name",
           "tool_identity"]

#: One hue per sent spectrum, in sending order: DATA identity (which spectrum a curve is), the
#: Theme-Rule carve-out the partition fitter's source hues document, as numeric RGB.
BOARD_HUES = ((242, 169, 59), (76, 201, 240), (241, 91, 181), (158, 240, 26), (255, 107, 107),
              (179, 136, 255), (64, 224, 168), (255, 214, 102))


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(c) for c in rgb))


#: A producer's hue by the kind of spectrum it makes (spec 48, the author: the producer's hue is
#: the default, changed at will); a second row of a kind takes the next free hue.
KIND_HUES = {"canonical": 0, "histogram": 1, "generalized": 2, "large_deviations": 3, "cumulant": 4,
             "structure_functions": 5, "dwt_leaders": 6, "cwt_leaders": 7, "boxcount": 1, "grand_canonical": 8}


class SpectraBoardModel(QtCore.QObject):
    """The session's :class:`~dynamix.model.spectra_board.SpectraBoard`: every change emits
    ``boardChanged``; a send also emits ``sent`` with the status line naming the spectrum."""

    boardChanged = QtCore.Signal()
    sent = QtCore.Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.board = SpectraBoard()

    def __len__(self) -> int:
        return len(self.board)

    def entries(self) -> list:
        return self.board.entries()

    def get(self, key: str) -> SentSpectrum:
        return self.board.get(key)

    def next_colour(self) -> str:
        """The first hue no entry wears, else the palette again in turn."""
        used = {e.colour for e in self.board.entries()}
        for rgb in BOARD_HUES:
            if _hex(rgb) not in used:
                return _hex(rgb)
        return _hex(BOARD_HUES[len(self.board) % len(BOARD_HUES)])

    def hue_for(self, kind: str) -> str:
        """The producer's hue for ``kind`` while no row wears it, else the next free hue."""
        colour = _hex(BOARD_HUES[KIND_HUES.get(kind, 0) % len(BOARD_HUES)])
        used = {e.colour for e in self.board.entries()}
        return colour if colour not in used else self.next_colour()

    def add(self, spectrum: SentSpectrum) -> str:
        """``spectrum`` pinned, or the pinned row it is identical to updated in place; a pin wears
        its producer's live row's colour when that row exists, else the producer's hue."""
        if not spectrum.colour:
            live = next((e for e in self.board.entries() if e.state == "live" and e.same_producer_as(spectrum)), None)
            spectrum.colour = live.colour if live is not None and live.colour else self.hue_for(spectrum.kind)
        replaced = any(e.state == "pinned" and e.same_as(spectrum) for e in self.board.entries())
        key = self.board.add(spectrum)
        self.sent.emit(f"{'pinned again' if replaced else 'pinned'} on Spectra: {spectrum.full_name}")
        self.boardChanged.emit()
        return key

    def replace(self, key: str, spectrum: SentSpectrum) -> str:
        old, before = self.board.get(key).name, self.board.entries()
        key = self.board.replace(key, spectrum)
        kept = {e.key for e in self.board.entries()}
        dropped = [e.name for e in before if e.key not in kept]
        twin = "".join(f" (its duplicate {name} removed)" for name in dropped)
        self.sent.emit(f"replaced {old} on Spectra by {spectrum.full_name}{twin}")
        self.boardChanged.emit()
        return key

    def latest_of(self, kind: str, producer: dict) -> "str | None":
        return self.board.latest_of(kind, producer)

    def _changed(self, method, key, *args) -> None:
        method(key, *args)
        self.boardChanged.emit()

    def remove(self, key: str) -> None:
        self._changed(self.board.remove, key)

    def rename(self, key: str, name: str) -> None:
        self._changed(self.board.rename, key, name)

    def set_visible(self, key: str, on: bool) -> None:
        self._changed(self.board.set_visible, key, on)

    def set_show_errors(self, key: str, on: bool) -> None:
        self._changed(self.board.set_show_errors, key, on)

    def set_show_tangent(self, key: str, on: bool) -> None:
        self._changed(self.board.set_show_tangent, key, on)

    def set_colour(self, key: str, colour: str) -> None:
        self._changed(self.board.set_colour, key, colour)

    def move(self, key: str, step: int) -> None:
        self._changed(self.board.move, key, step)

    def set_curves_at(self, key: str, gamma: float, delta: float) -> None:
        self._changed(self.board.set_curves_at, key, gamma, delta)

    # -- the registry's verbs of spec 48, each a board change ----------------------------
    def publish(self, spectrum) -> str:
        """A producer's current estimate as its live row (listed, drawn once ticked or pinned)."""
        if not spectrum.colour:
            spectrum.colour = self.hue_for(spectrum.kind)
        key = self.board.publish(spectrum)
        self.boardChanged.emit()
        return key

    def pin(self, key: str) -> str:
        """A snapshot of the live row ``key``; an identical pin updates the pinned row in place."""
        live = self.board.get(key)
        before = {e.key for e in self.board.entries()}
        pinned = self.board.pin(key)
        self.sent.emit(f"{'pinned again' if pinned in before else 'pinned'} on Spectra: {live.full_name}")
        self.boardChanged.emit()
        return pinned

    def set_symbology(self, key: str, symbology) -> None:
        self._changed(self.board.set_symbology, key, symbology)

    def set_type(self, key: str, type_: str) -> None:
        self._changed(self.board.set_type, key, type_)

    def set_tangent(self, key: str, tangent) -> None:
        self._changed(self.board.set_tangent, key, tangent)

    def mark_stale(self, layer_id) -> list:
        keys = self.board.mark_stale(layer_id)
        if keys:
            self.boardChanged.emit()
        return keys

    def tool_state(self, layer_id, tool_id: str):
        return self.board.tool_state(layer_id, tool_id)

    def load_project_rows(self, rows) -> list:
        """A reopened project's pinned rows in place of the pinned rows on the board; the live
        rows stay. Returns the keys loaded."""
        for entry in [e for e in self.board.entries() if e.state == "pinned"]:
            self.board.remove(entry.key)
        keys = self.board.load_saved(rows)
        self.boardChanged.emit()
        return keys

    def set_tool_state(self, state) -> None:
        self.board.set_tool_state(state)


def ancestor_with(widget, attr: str):
    """``widget`` or its nearest parent that has ``attr`` set, else None."""
    while widget is not None:
        if getattr(widget, attr, None) is not None:
            return widget
        widget = widget.parentWidget()
    return None


def board_of(widget) -> "SpectraBoardModel | None":
    """The board ``widget`` sends to: its own ``spectra_board``, else its nearest parent's."""
    holder = ancestor_with(widget, "spectra_board")
    return None if holder is None else holder.spectra_board


def say(widget, text: str) -> None:
    """``text`` on the main window's status line, when ``widget`` has one above it."""
    holder = ancestor_with(widget, "_notify")
    if holder is not None:
        holder._notify(text, "status")


def tool_identity(window) -> dict:
    """The producing result's tool identity as the main window stamped it on ``window``
    (``_opened_on``: the layer's id, the landed analysis key and the filters; ``_method``: what
    :func:`method_of` read off the result), with the layer's name; None in each field for a
    window opened on no landed result, the method then the device that made the window's h-map
    when it names one."""
    layer_id, recipe, filters = getattr(window, "_opened_on", None) or (None, None, None)
    holder = ancestor_with(window.parentWidget(), "_layer_by_id")
    layer = holder._layer_by_id.get(layer_id) if holder is not None else None
    method = getattr(window, "_method", None) or {"device": getattr(window, "_h_map_method", "") or None}
    return {"recipe": recipe, "layer_id": layer_id, "layer": getattr(layer, "name", None),
            "filters": filters, "method": dict(method)}


#: The devices whose partition tables are the WTMM's, a no-sup (std) and a sup (cmax) table.
WTMM_DEVICES = ("wtmm2d", "wtmm2d_roi")
#: The analysis devices a short name tells apart.
_PRODUCERS = (*WTMM_DEVICES, "wavelet_leaders", "cwt_leaders", "holder_measure", "holder_multiaffine", "holder_map")


def method_of(result) -> dict:
    """What produced ``result``, as :func:`short_name` reads it: ``device``, the latest analysis
    device in its execution stamps (else its record's method, else None); for the dyadic leaders
    ``set``, the leaders set its partition table holds; for the CWT leaders ``measure``, every
    pixel (``leaders``) or the WTMM maxima (``wtmm``)."""
    from dynamix.core.execution import KEY

    if not isinstance(result, dict):
        return {"device": None}
    record = result.get("record") or {}
    stamps = [s.get("device") for s in result.get(KEY) or () if isinstance(s, dict)]
    device = next((d for d in reversed(stamps) if d in _PRODUCERS), record.get("method") or None)
    out = {"device": device}
    if device == "wavelet_leaders":
        out["set"] = str(result.get("hd_source") or "dyadic leaders").removeprefix("dyadic ")
    elif device == "cwt_leaders":
        out["measure"] = record.get("measure", "leaders")
    return out


def _set_short(name, method: dict) -> "str | None":
    """A leaders or WTMM sample set's short name, by its name in the ``Samples`` contract or its
    label on a menu: WL, p-L and wse-L for the leaders, p-leaders and weak-scaling leaders, the
    dyadic ones (dwt), the CWT ones over every pixel (cwt) or over the WTMM maxima (wtmm); a WTMM
    set's menu name is its short name."""
    cwt = "wtmm" if method.get("measure") == "wtmm" else "cwt"
    return {"leaders": "WL (dwt)", "p-leaders": "p-L (dwt)", "wse": "wse-L (dwt)", "WSE leaders": "wse-L (dwt)",
            "coefficients": "coef (dwt)", "cwt-leaders": f"WL ({cwt})", "CWT leaders": f"WL ({cwt})",
            "cwt-p-leaders": f"p-L ({cwt})", "CWT p-leaders": f"p-L ({cwt})",
            CHAINS: CHAINS, CHAINS_SUP: CHAINS_SUP, RAW: RAW, H_CHAINS: H_CHAINS}.get(str(name))


def short_name(kind: str, identity: dict) -> "str | None":
    """The short method name a sent spectrum is shown under, from its kind and its identity (the
    tool identity's method, the table, the settings); None when the method is not one of these:

    ============================  ==================================================================
    canonical (WTMM tables)       WTMM (sup) for the cmax table, WTMM (no sup) for std
    canonical (moment route)      GMWP – measure (Moments), GMWP – multiaffine (Moments)
    dwt_leaders                   WL (dwt), p-L (dwt), wse-L (dwt) by the table's set
    cwt_leaders                   WL (cwt) over every pixel, WL (wtmm) over the maxima
    histogram                     WTMM (histogram); GMWLP over leaders (Cardo & Corvalán 2009),
                                  GMWLP (cwt | wtmm) over CWT leaders; GMWP – measure,
                                  GMWP – multiaffine for the microcanonical tools
    boxcount                      WTMM (box), GMWLP (box), GMWP – measure (box), …
    generalized                   the set's short name + (gen), or + (Legendre) for the γ = 0 curve
    large_deviations, cumulant    LD · set, LC · set
    structure_functions           WLSF · set (SF · coef (dwt) over the coefficients)
    ============================  ==================================================================

    A window opened on no landed result names no device: its tables are read as the WTMM's."""
    tool = identity.get("tool") or {}
    method = tool.get("method") or {}
    device, table = method.get("device"), identity.get("table")
    settings = identity.get("settings") or {}
    cwt = "wtmm" if method.get("measure") == "wtmm" else "cwt"
    wtmm = device is None or device in WTMM_DEVICES
    by_map = {"wavelet_leaders": "GMWLP", "cwt_leaders": f"GMWLP ({cwt})",
              "holder_measure": "GMWP – measure", "holder_multiaffine": "GMWP – multiaffine"}
    if kind == "canonical":
        if wtmm:
            return {"cmax": "WTMM (sup)", "std": "WTMM (no sup)"}.get(table)
        return f"{by_map[device]} (Moments)" if device in ("holder_measure", "holder_multiaffine") else None
    if kind == "dwt_leaders":
        return _set_short(method.get("set") or "leaders", method)
    if kind == "cwt_leaders":
        return _set_short("cwt-leaders", method)
    if kind == "histogram":
        return "WTMM (histogram)" if wtmm else by_map.get(device)
    if kind == "boxcount":
        if wtmm:
            return "WTMM (box)"
        base = by_map.get(device)
        return None if base is None else (f"{base[:-1]}, box)" if base.endswith(")") else f"{base} (box)")
    if kind == "grand_canonical":
        # the grand-canonical tool's slice at a β, or its projection over β (spec 30 §3.11)
        curve = str(settings.get("curve") or "slice")
        beta = settings.get("beta")
        return f"GC ({cwt}) projection" if curve == "projection" else (
            f"GC ({cwt}) β = {float(beta):g}" if beta is not None else f"GC ({cwt}) slice")
    if kind == "generalized":
        base = _set_short(settings.get("set"), method)
        return None if base is None else f"{base} ({'Legendre' if settings.get('curve') == 'legendre' else 'gen'})"
    prefix = {"large_deviations": "LD", "cumulant": "LC", "structure_functions": "WLSF"}.get(kind)
    if prefix is None:
        return None
    base = _set_short(table, method)
    if kind == "structure_functions" and table == "coefficients":
        prefix = "SF"
    return prefix if base is None and not table else f"{prefix} · {base or table}"


def producer_of(window, origin=None, curve=None, table=None) -> dict:
    """What a Replace from ``window`` matches: the window's class, the producing result's tool
    identity (``origin``, else the window's), the ``table`` (std or cmax, a sample set; so a sup
    fit never replaces a no-sup one) and, for the generalized window, the ``curve``; the scale
    window and the settings are left out, so a Replace swaps a fit sent under any of them."""
    out = {"window": type(window).__name__, "tool": dict(origin) if origin is not None else tool_identity(window),
           "table": table}
    if curve is not None:
        out["curve"] = curve
    return out


#: How many characters of the layer's name a display name carries as its tag.
LAYER_TAG = 12

#: How many binomial σ Turiel 2006 eq. 39's histogram band spans: 3 / (√N_h |ln r₀|), quoted at
#: 99 %, is three times one bin count's binomial σ, 1 / (√N_h |ln r₀|).
EQ39_SIGMAS = 3.0

#: Every bar on the board spans ±1σ; per kind, which σ (``err_kind``) and how it was computed
#: (``err_method``). Large deviations, the log-cumulant expansion and the generalized window's
#: Legendre curve send no bars.
_FIT_SE = "The standard error of the least-squares slope over the scale window, each {} σ propagated through the slope."
ERROR_BARS = {
    "canonical": ("fit SE (propagated per-scale σ over the fitted window)", _FIT_SE.format("scale's sample-variance")),
    "dwt_leaders": ("fit SE (propagated)", _FIT_SE.format("level's sample-variance")),
    "cwt_leaders": ("fit SE (propagated)", _FIT_SE.format("scale's sample-variance")),
    "structure_functions": ("fit SE (propagated)", _FIT_SE.format("level's")),
    "histogram": ("binomial 1σ (from the 99 % band)",
                  "Turiel 2006 eq. 39's band 3 / (√N_h |ln r₀|), quoted at 99 %, divided by 3: one binomial σ "
                  "of the bin's count, 1 / (√N_h |ln r₀|)."),
    "boxcount": ("fit SE", "The standard error of the slope of log N_r on log r over the box sizes (eq. 20)."),
    "generalized": ("jackknife SE over scales (leave-one-out)",
                    "σ = √((n − 1)/n · Σᵢ (Dᵢ − D̄)²) over the n refits that each leave one scale of the "
                    "window out, c₁,₀ held.")}


def _log2_text(value: float) -> str:
    """log2 a as a name shows it: an integer, else one decimal."""
    return f"{round(float(value), 1) + 0.0:g}"


def from_fit(window, fit: dict, kind: str, *, scale_window=None, fit_mode=None, table=None,
             settings=None, tangent=None, keep=None, origin=None) -> SentSpectrum:
    """A :class:`SentSpectrum` from a producer's fit dict: the full name its ``name`` (the layer's
    name after it when the name lacks it) with the scale window (``log2 a lo–hi``) and
    ", tangent" when a tangent is carried; the display name the method's :func:`short_name`, the
    layer's tag (its name's first :data:`LAYER_TAG` characters) and the scale window
    (``WTMM (sup) · layer · a lo–hi``), the full name for a method without a short name; ``h`` and ``D`` with
    ``h_err`` and ``D_err`` as the bars when the fit has them (a histogram's eq. 39 band as one σ,
    divided by :data:`EQ39_SIGMAS`; the kind's :data:`ERROR_BARS` naming them), ``q`` (or ``q_list``) and ``tau``
    when the fit carries a τ(q) row per point; ``keep`` selects the points sent. The identity is
    the window's tool identity (or ``origin``, another result's), the scale window, the fit mode,
    the table and the settings; the producer :func:`producer_of` the window, the origin, the table
    and the settings' ``curve`` (the generalized window's)."""
    origin = dict(origin) if origin is not None else tool_identity(window)
    name = str(fit.get("name") or kind)
    layer = origin.get("layer")
    if layer and layer not in name:
        name = f"{name} · {layer}"
    h = np.asarray(fit["h"], dtype=np.float64).ravel()
    keep = np.ones(h.size, bool) if keep is None else np.asarray(keep, bool)

    def column(key):
        value = fit.get(key)
        if value is None or np.ndim(value) != 1 or np.size(value) != h.size:
            return None
        return np.asarray(value, dtype=np.float64)[keep]

    dh, dD = column("h_err"), column("D_err")
    if kind == "histogram" and dD is not None:
        dD = dD / EQ39_SIGMAS
    err_kind, err_method = ERROR_BARS.get(kind, ("", "")) if dh is not None or dD is not None else ("", "")
    q = column("q") if fit.get("q") is not None else column("q_list")
    tau = column("tau")
    if q is None or tau is None:
        q = tau = None
    # The curves of q the fit carries (spec 48 §3.1): h(q) and D(q) per q row, c(q) = −q² τ″ the
    # fit's own when it has one, else from its τ(q); they fill the h(q) and c(q) panels and make
    # the tangent at a chosen q exact (tangent_at).
    curves = {}
    if q is not None:
        curves["h"] = (q, h[keep])
        D = column("D")
        if D is not None:
            curves["D"] = (q, D)
        cq = column("cq")
        if cq is None:
            grid = np.asarray(fit["q"] if fit.get("q") is not None else fit["q_list"], dtype=np.float64)
            cq = spectra.specific_heat(grid, np.asarray(fit["tau"], dtype=np.float64))[keep]
        if np.isfinite(cq).any():
            curves["c"] = (q, cq)
    full_name = name
    if scale_window is not None:
        lo, hi = (round(float(v), 2) for v in scale_window)
        full_name += f" · log2 a {lo:g}–{hi:g}"
    if tangent is not None:
        full_name += ", tangent"
    identity = {"tool": origin,
                "scale_window": None if scale_window is None else [float(v) for v in scale_window],
                "fit_mode": fit_mode, "table": table, "settings": dict(settings or {})}
    short = short_name(kind, identity)
    tag = str(layer or "")[:LAYER_TAG].strip()
    if short is not None and tag:
        short += f" · {tag}"
    if short is not None and scale_window is not None:
        lo, hi = sorted(float(v) for v in scale_window)
        short += f" · a {_log2_text(lo)}–{_log2_text(hi)}"
    return SentSpectrum(name=short or full_name, full_name=full_name, kind=kind, h=h[keep], D=column("D"),
                        dh=dh, dD=dD, q=q, tau=tau, tangent=tangent, err_kind=err_kind, err_method=err_method,
                        identity=identity, producer=producer_of(window, origin, (settings or {}).get("curve"), table),
                        curves=curves)


def _grid(value):
    """A settings value as the identity keeps it: a grid as its ends and its length."""
    if np.ndim(value) == 1 and np.size(value) > 2:
        a = np.asarray(value, dtype=np.float64)
        return {"min": float(a.min()), "max": float(a.max()), "n": int(a.size)}
    return value


def jackknife_se(rows) -> np.ndarray:
    """The jackknife standard error per column of ``rows`` (one row per leave-one-out refit):
    σ = √((n − 1)/n · Σᵢ (Dᵢ − D̄)²) over a column's n finite rows, NaN below two."""
    rows = np.asarray(rows, dtype=np.float64)
    ok = np.isfinite(rows)
    n = ok.sum(axis=0)
    mean = np.where(ok, rows, 0.0).sum(axis=0) / np.maximum(n, 1)
    ss = np.where(ok, (rows - mean) ** 2, 0.0).sum(axis=0)
    return np.where(n >= 2, np.sqrt((n - 1) / np.maximum(n, 1) * ss), np.nan)


def generalized_entry(window, fit: dict, curve: str) -> "SentSpectrum | None":
    """The generalized spectrum window's ``curve`` from its fit: ``converged``, the estimate on
    the points the curve draws (the converged minima when the fit marks them, else the minima off
    the grid's boundary) with the jackknife standard error over the leave-one-scale-out refits
    (:func:`jackknife_se`) as bars when the fit carries the band (its own window draws the
    band's min–max); ``legendre``, the Legendre spectrum of the same τ table at γ = 0, without bars. The
    table is the sample set the fit ran over, so a Replace never swaps another set's curve. None
    when the fit holds no such curve."""
    h, D = np.asarray(fit["h"], dtype=np.float64), np.asarray(fit["D"], dtype=np.float64)
    dD = None
    if curve == "legendre":
        if fit.get("legendre") is None:
            return None
        D, name = np.asarray(fit["legendre"], dtype=np.float64), f"{fit['name']}, Legendre (γ = 0)"
    else:
        finite = np.isfinite(D)
        solid = np.asarray(fit["solid"], bool) if "solid" in fit else ~np.asarray(fit["boundary"], bool) & finite
        name = f"{fit['name']}, converged"
        if (fit.get("settings") or {}).get("lift"):
            name += f", {fit.get('frame', 'integrated')} frame"
        band = fit.get("band")
        dD = None if band is None else jackknife_se(band["D"])
    settings = {"curve": curve, **{k: _grid(v) for k, v in (fit.get("settings") or {}).items()
                                   if k not in ("lo", "hi")}}
    entry = from_fit(window, {"name": name, "h": h, "D": D, "D_err": dD}, "generalized",
                     scale_window=fit.get("window"), table=(fit.get("settings") or {}).get("set"),
                     settings=settings)
    if curve != "legendre":
        # Every finite minimum travels with its class (spec 48 §3.1): a converged minimum inside the
        # grid is the estimate, one on a q or δ limit an upper bound, one still falling at γ max
        # an upper bound too; the bars belong to the estimates alone.
        pinned = np.asarray(fit.get("pinned", fit.get("boundary", np.zeros(h.size, bool))), bool)
        classes = np.where(solid, "estimate", np.where(pinned, "upper_bound", "unconverged")).astype("<U12")
        entry.point_class = classes
        if entry.dD is not None:
            entry.dD = np.where(solid, entry.dD, np.nan)
        g = fit.get("ensemble")
        if isinstance(g, dict) and g.get("tau") is not None and np.ndim(g["tau"]) in (2, 3):
            # The row carries the whole (q, γ, δ) tables and its curves of q at one pair: γ max, where a converged value has stopped falling, and the δ most of the
            # converged minima took (δ_star), so the τ(q), h(q) and c(q) panels fill and the tangent at
            # a q is exact; "Curves at γ, δ…" on the row reads them at any other pair.
            entry.tables = {"q": g["q"], "gamma": g["gamma"], "delta": g.get("delta", [0.0]),
                            "tau": g["tau"], "h": g["h"], "D": g["D"]}
            deltas = np.asarray(entry.tables["delta"], dtype=np.float64)
            star = fit.get("delta_star")
            d0 = float(deltas[np.argmin(np.abs(deltas))])
            if star is not None:
                taken = np.asarray(star, dtype=np.float64)[solid] if np.size(star) == h.size else np.asarray(star, float)
                taken = taken[np.isfinite(taken)]
                if taken.size:
                    values, counts = np.unique(taken, return_counts=True)
                    d0 = float(values[np.argmax(counts)])
            curves, g0, d0 = spectra_model.curves_at(entry.tables, float(np.max(entry.tables["gamma"])), d0)
            entry.curves = {k: entry._curve(k, v) for k, v in curves.items()}
            entry.q, entry.tau = entry.curves["tau"]["q"], entry.curves["tau"]["values"]
            entry.identity.setdefault("settings", {})["curves_at"] = {"gamma": g0, "delta": d0}
    return entry


def send(window, spectrum: "SentSpectrum | None", nothing: str = "nothing to send", *,
         replace: bool = False) -> bool:
    """Put ``spectrum`` on the board ``window`` sends to (the board's ``sent`` names it on the
    status line); with ``replace``, in place of the most recent entry of its kind and producer;
    ``nothing`` goes to the status line instead when there is no spectrum."""
    board = board_of(window)
    if spectrum is None or not np.isfinite(spectrum.D).any():
        say(window, nothing)
        return False
    if board is None:
        return False
    if not replace:
        # A pin from the producer's button: the row appended, or the identical pinned row updated
        # in place; the producer's live row is the main window's to publish (``_watch_producer``).
        board.add(spectrum)
        return True
    key = board.latest_of(spectrum.kind, spectrum.producer)
    if key is None:
        say(window, "nothing of this window's on Spectra to replace")
        return False
    board.replace(key, spectrum)
    return True


def send_button(what: str, slot) -> QtWidgets.QToolButton:
    """A small Send button beside a construction's own controls that calls ``slot``."""
    button = QtWidgets.QToolButton()
    button.setText("Pin")
    button.setToolTip(f"Pin the {what} on Spectra; a pin identical to a pinned row updates it in place")
    button.clicked.connect(lambda _c=False: slot())
    return button


class ReplaceButton(QtWidgets.QToolButton):
    """Replace beside a Send: ``slot(replace=True)`` swaps the most recent entry of ``kind``
    from ``window`` (:func:`producer_of`, with ``curve`` and ``table``) for the current fit.
    ``kind`` and ``table`` are values or functions of the window read when the button is judged,
    never kept from its build (functions of the window, not bound to it: a bound one would hold
    the window in a cycle through its own button). Enabled only while the board holds such an entry and ``send``, the Send
    beside it, is enabled; judged again on every board change, on the window's ``fitChanged``
    and on any signal handed to :meth:`watch`."""

    def __init__(self, window, kind, slot, what: str, send: QtWidgets.QAbstractButton, curve=None,
                 table=None) -> None:
        super().__init__()
        # A weak reference: the window holds this button, and a strong one back would keep the
        # window's wrapper alive in a cycle after Qt has deleted the window.
        self._window, self._kind, self._send, self._curve = weakref.ref(window), kind, send, curve
        self._table = table
        self.setText("Replace")
        self.setToolTip(f"Replace the {what} this window pinned last on Spectra by the current one, keeping "
                        "its colour, place, switches and a name you gave it; the record keeps what it replaced")
        self.clicked.connect(lambda _c=False: slot(replace=True))
        send.installEventFilter(self)
        board = board_of(window)
        if board is not None:
            board.boardChanged.connect(self.sync)
        if isinstance(getattr(type(window), "fitChanged", None), QtCore.Signal):
            window.fitChanged.connect(self.sync)
        self.sync()

    def watch(self, *signals) -> None:
        """Judge the button again on each of ``signals`` (a table or a pin the producer reads)."""
        for signal in signals:
            signal.connect(self.sync)

    @staticmethod
    def _now(value, window):
        return value(window) if callable(value) else value

    def sync(self, *_args) -> None:
        window = self._window()
        board = None if window is None else board_of(window)
        self.setEnabled(board is not None and self._send.isEnabled() and board.latest_of(
            self._now(self._kind, window),
            producer_of(window, curve=self._curve, table=self._now(self._table, window))) is not None)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._send and event.type() == QtCore.QEvent.Type.EnabledChange:
            self.sync()
        return super().eventFilter(watched, event)

    def showEvent(self, event) -> None:
        self.sync()                    # the window's tool identity is stamped after it is built
        super().showEvent(event)


def kind_of_method(method: str) -> str:
    """What a spectrum fitted over ``method``'s partition tables is on the board: the DWT or CWT
    leaders' table, else the canonical fit."""
    return {"wavelet_leaders": "dwt_leaders", "cwt_leaders": "cwt_leaders"}.get(str(method or ""), "canonical")


def landed_dialog(parent, landed) -> "tuple[QtWidgets.QDialog, QtWidgets.QListWidget]":
    """The list of the other layers' landed results, one unchecked row each."""
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("Send landed results")
    box = QtWidgets.QVBoxLayout(dialog)
    box.addWidget(QtWidgets.QLabel("Fitted under this window's scale window, fit mode, η and frame:"))
    rows = QtWidgets.QListWidget()
    for source in landed:
        item = QtWidgets.QListWidgetItem(source["name"])
        item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(QtCore.Qt.CheckState.Unchecked)
        rows.addItem(item)
    box.addWidget(rows)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                         | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    box.addWidget(buttons)
    return dialog, rows


def send_landed(window, landed, names=None, *, lo: float, hi: float, mode: str, eta: float, frame: str,
                log2_L=None, table: str = "cmax", settings=None) -> int:
    """Send the landed results named in ``names`` (asked in :func:`landed_dialog` when None) from
    ``window``: a result's ``table`` (``std`` or ``cmax``, its only one when it has one) fitted
    over ``(lo, hi)`` under ``mode``, ``eta`` and ``frame``, its histogram construction as drawn.
    Returns how many spectra were sent."""
    if names is None:
        dialog, rows = landed_dialog(window, landed)
        accepted = dialog.exec()
        names = [rows.item(i).text() for i in range(rows.count())
                 if rows.item(i).checkState() == QtCore.Qt.CheckState.Checked] if accepted else []
        dialog.deleteLater()
    sent = 0
    for source in (s for s in landed if s["name"] in names):
        origin = source.get("identity") or {}
        hd = (source.get("hd_cmax" if table == "cmax" else "hd_std") or source.get("hd_std")
              or source.get("hd_cmax"))
        if hd is not None:
            fit = spectra.fit_spectra(hd, float(lo), float(hi), eta=eta, frame=frame, fit_mode=mode,
                                      log2_L=log2_L if mode != "naive" else None)
            one = source.get("hd_cmax") is None or source.get("hd_std") is source.get("hd_cmax")
            entry = from_fit(window, {**fit, "name": source["name"]}, kind_of_method(source.get("method")),
                             scale_window=(lo, hi), fit_mode=mode, table=None if one else table,
                             settings=settings, origin=origin)
            sent += send(window, entry, f"{source['name']}: no finite D(h) to send")
        if source.get("dh_hist") is not None:
            h, D, dD = source["dh_hist"]
            entry = from_fit(window, {"name": f"{source['name']} (histogram)", "h": h, "D": D, "D_err": dD},
                             "histogram", settings={"pin_to_D0": False}, origin=origin)
            sent += send(window, entry, f"{source['name']}: the histogram has no finite D(h)")
    return sent


def dh_view_range(plot) -> dict:
    """The D(h) range ``plot`` shows, as a figure record names it."""
    (x0, x1), (y0, y1) = plot.getViewBox().viewRange()
    return {"x": [x0, x1], "y": [y0, y1], "units": "h, D(h)"}
