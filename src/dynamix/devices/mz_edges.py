# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""mz_edges — the Mallat-Zhong multiscale edges as a peer Transform device.

Two engines sit behind the Algorithm knob. ``"lastwave"`` (the default) is the authors' own 2-D
pipeline, ported exactly from LastWave's ``dwtrans2d`` (``core.mz_lastwave``): the dyadic
transform by direct FIR convolution, run on the field's 2N mirror (Border = mirror) or on the
field itself as a torus (periodic), ``extrema2``'s detection (level 1 optionally co-located) and
``e2recons``' alternating projections. ``"printed"`` is the algorithm as the paper prints it
(``core.mz_edges`` over ``mzlib``), kept selectable for comparison with the research scripts;
Dither, Interpolate and Mode are its own knobs. Both run the dyadic spline wavelet.

Both emit the app's extrema/line_id schema per dyadic scale 2**l (l = 1..J). Cross-scale maxima lines
are Mallat-Hwang SVII machinery (reserved script 11) -- "chains" is stamped empty deliberately. A
LastWave result carries ``_display_offset = (-0.5, -0.5)``: its maxima and its coarse channel
register half a pixel west and north of the pixel index they are stored at.

The edges are the analysis; everything else the tool shows is a LAZY output computed from the
cached analysis on request (``compute_output``, through ``engine.resolve.resolve_output``): the
full-resolution coarse channel S_J, its 2^J thumbnail, the reconstruction from the multiscale
edges with S_J pinned or with S = 0, the residual (field minus reconstruction), and for the
LastWave engine the one-iteration preview a reconstruction continues from. The reconstruction
knobs (``section="reconstruction"``) and Show are view-only, so the analysis always runs with the
full coarse channel and flipping one of them never re-runs it. Live (``recon_live``) tells the
window whether the reconstruction rows compute on their own (the recon row through its preview) or
wait for Run; no output reads it.
"""
from __future__ import annotations

import numpy as np

from dynamix.model.contracts import ALPHA, EXTREMA, FIELD
from dynamix.model.origin import LASTWAVE_DERIVED
from dynamix.model.device import Output, keyed_params
from dynamix.devices.precision import PRECISION_PARAM
from dynamix.model.param import Param, ParamKind

_LASTWAVE = ("algorithm", ("lastwave",))
_FRACTIONAL = ("wavelet", ("frac_bspline",))


def _engine(params: dict) -> str:
    """The engine a run uses. The fractional B-spline's refinement filter is an infinite
    impulse response, so it runs the Fourier (printed) engine on the torus whatever Algorithm
    says -- its reconstruction is the Fourier synthesis pair, never LastWave's FIR."""
    if params.get("wavelet") == "frac_bspline":
        return "printed"
    return str(params.get("algorithm", "lastwave"))
_PRINTED = ("algorithm", ("printed",))
_RECON = "reconstruction"

#: Every setting a reconstruction reads; each keys its own cache entry.
_RECON_PARAMS = ("kappa", "clip", "run_mode", "iterations", "tolerance", "coarse", "mode")

#: The settings that choose the maxima a reconstruction reads (``core.mz_lastwave.select``).
_SELECT_PARAMS = ("recon_levels", "per_level", "near_radius", "alpha_check", "alpha_tol",
                  "alpha_fallback")
_ALPHA_CHECK = (_LASTWAVE, ("alpha_check", (True,)))

#: Where LastWave's maxima and coarse channel register relative to their pixel index (x, y).
_DISPLAY_OFFSET = (-0.5, -0.5)


class MZEdges:
    name = "mz_edges"
    capabilities = frozenset({"OutputProducer", "RegionAware", "Viewable"})
    role = "primary"
    chain_producer = True
    label = "Mallat–Zhong edges"
    origin = LASTWAVE_DERIVED
    families = ("Edge detection", "Regularity", "Reconstruction")
    consumes = ((FIELD,),)

    @staticmethod
    def produces(params: dict) -> tuple:
        """The LastWave engine stamps a per-point α on every level; the printed one
        does not."""
        if _engine(params) == "lastwave":
            return (EXTREMA, ALPHA)
        return (EXTREMA,)

    params = (
        Param("n_levels", ParamKind.INT, default=4, min=1, max=10,
              soft_min=2, soft_max=6, label="Levels J"),
        Param("algorithm", ParamKind.CHOICE, default="lastwave",
              choices=("lastwave", "printed"), label="Algorithm"),
        # Unser & Blu's symmetric fractional B-spline as the smoother: theta_alpha' is the
        # wavelet (one vanishing moment, as Mallat-Zhong's); alpha >= 1 so the derivative is a
        # function (alpha = 1 the box pair, 3 the classical quadratic spline).
        Param("wavelet", ParamKind.CHOICE, default="mz_spline",
              choices=("mz_spline", "frac_bspline"), label="Wavelet"),
        Param("alpha", ParamKind.FLOAT, default=3.0, min=1.0, max=8.0, soft_min=1.0,
              soft_max=5.0, label="α", active_when=_FRACTIONAL),
        # LastWave's transform is periodic: "mirror" runs it on the field's 2N mirror and crops,
        # "periodic" on the field as given.
        Param("border", ParamKind.CHOICE, default="mirror", choices=("mirror", "periodic"),
              label="Border", active_when=_LASTWAVE),
        # Detect level 1 on the 2-tap co-located gradient, which sits where the coarser levels
        # do; the stored values stay the raw level-1 gradient.
        Param("colocate_l1", ParamKind.BOOL, default=False, label="Co-locate level 1",
              active_when=_LASTWAVE),
        Param("dither", ParamKind.BOOL, default=False, label="Dither", active_when=_PRINTED),
        # The wtmm2d subpixel/value refinement, on the dyadic maxima. POCS input (mz_maxima)
        # stays integer-supported regardless -- reconstruction is pixel-exact by the papers'
        # own numerics.
        Param("interpolate", ParamKind.BOOL, default=False, label="Interpolate",
              active_when=_PRINTED),
        # When the window computes the reconstruction rows: on, the recon row's one-iteration
        # preview follows the row and every decay, clipping or coarse change; off, no
        # reconstruction row (recon, recon (edges only), residual) computes until Run, and each
        # draws a cached result (the recon row also a cached preview), else the field. It changes
        # no result, so no output reads it.
        Param("recon_live", ParamKind.BOOL, default=False, label="Live", view=True,
              section=_RECON, active_when=_LASTWAVE),
        # The projection's decay a = exp(-kappa / 2**l): 1 is the published constant, 2 ln 5.8
        # (about 3.516) LastWave's, which the engine then computes with the C's own expression.
        Param("kappa", ParamKind.FLOAT, default=1.0, min=0.1, max=10.0,
              soft_min=0.5, soft_max=4.0, label="Decay κ", view=True, section=_RECON,
              active_when=_LASTWAVE),
        Param("clip", ParamKind.BOOL, default=False, label="Clip", view=True, section=_RECON,
              active_when=_LASTWAVE),
        # "converge" iterates until the relative change drops under Tolerance, capped at
        # Iterations; "fixed" runs Iterations. Iterations is the total in both.
        Param("run_mode", ParamKind.CHOICE, default="converge", choices=("converge", "fixed"),
              label="Run mode", view=True, section=_RECON, active_when=_LASTWAVE),
        Param("iterations", ParamKind.INT, default=20, min=1, max=500,
              soft_min=1, soft_max=50, label="Iterations", view=True, section=_RECON),
        Param("tolerance", ParamKind.FLOAT, default=1e-3, min=1e-6, max=1e-1,
              label="Tolerance", view=True, section=_RECON, active_when=_LASTWAVE),
        # Which coarse channel the reconstruction pins: S_J at full resolution, or the one
        # decoded from its 2^J thumbnail (which needs the grid divisible by 2^J).
        Param("coarse", ParamKind.CHOICE, default="full",
              choices=("full", "thumbnail"), label="Coarse", view=True, section=_RECON),
        # How the printed algorithm's P_Gamma interpolates between the maxima: the vectorized
        # separable operator, the same one row by row through mzlib (the reference), or the
        # maxima values alone. The choices are ``core.mz_edges.RECON_MODES``, spelled here so
        # the device module stays free of the core import.
        Param("mode", ParamKind.CHOICE, default="separable",
              choices=("separable", "separable_mzlib", "set_points"), label="Mode",
              view=True, section=_RECON, active_when=_PRINTED),
        # Which maxima each level contributes (``core.mz_lastwave.select``): the JSON table of
        # level states and, with Per-level filters, each level's own filter settings.
        Param("recon_levels", ParamKind.TEXT, default="", label="Levels", view=True,
              section=_RECON, active_when=_LASTWAVE),
        # On: the rack's filter knobs edit the level the Scale slider shows, and every level
        # keeps its own settings; off: every "own" level uses the rack's.
        Param("per_level", ParamKind.BOOL, default=False, label="Per-level filters", view=True,
              section=_RECON, active_when=_LASTWAVE),
        Param("near_radius", ParamKind.INT, default=1, min=0, max=8, soft_min=0, soft_max=4,
              units="px", label="Near radius", view=True, section=_RECON,
              active_when=_LASTWAVE),
        # A "near" maximum must also fit its source chain's decay 2**(alpha (l - s)) to within
        # Tolerance (log2 units); an unfitted chain uses the fallback exponent.
        Param("alpha_check", ParamKind.BOOL, default=False, label="α check", view=True,
              section=_RECON, active_when=_LASTWAVE),
        Param("alpha_tol", ParamKind.FLOAT, default=0.5, min=0.05, max=4.0, soft_min=0.1,
              soft_max=1.5, label="α tolerance", view=True, section=_RECON,
              active_when=_ALPHA_CHECK),
        Param("alpha_fallback", ParamKind.FLOAT, default=0.0, min=-3.0, max=2.0,
              soft_min=-2.0, soft_max=1.0, label="α fallback", view=True, section=_RECON,
              active_when=_LASTWAVE),
        # The raster output drawn in place of the field ("edges": the field itself, with the
        # maxima over it); each other choice names a lazy output below.
        Param("show", ParamKind.CHOICE, default="edges",
              choices=("edges", "coarse", "thumbnail", "recon", "recon_edges_only",
                       "residual", "modulus", "argument"), label="Show", view=True),
        PRECISION_PARAM,
    )

    outputs = (
        Output("edges", "vector", label="edges"),
        Output("coarse", "raster", lazy=True, label="coarse"),
        Output("thumbnail", "raster", lazy=True, label="thumbnail", grid="stride"),
        Output("recon", "raster", lazy=True, params=_RECON_PARAMS + _SELECT_PARAMS,
               label="recon (edges + coarse)", selects=True),
        Output("recon_edges_only", "raster", lazy=True,
               params=tuple(p for p in _RECON_PARAMS if p != "coarse") + _SELECT_PARAMS,
               label="recon (edges only)", selects=True),
        Output("residual", "raster", lazy=True, params=_RECON_PARAMS + _SELECT_PARAMS,
               label="residual", selects=True),
        # The LastWave initial pass and one iteration, which a reconstruction with the same
        # decay, clipping, coarse and selection continues from; drawn on the recon row.
        Output("recon_preview", "raster", lazy=True,
               params=("kappa", "clip", "coarse") + _SELECT_PARAMS, label="recon preview",
               row=False, selects=True),
        # The gradient modulus and argument of one dyadic level, at the level the Transport
        # shows: one entry per level, computed on request.
        Output("modulus", "raster", lazy=True, label="modulus", per_level=True),
        Output("argument", "raster", lazy=True, label="argument", per_level=True),
    )

    def wavelet_profile(self, params: dict, scale_px: float, level: int):
        """The level's wavelet at scale 2^level (the wavelet scale bar): the quadratic spline,
        or the fractional B-spline's at its order."""
        from dynamix.core.wavelet_profiles import mz_profile

        alpha = float(params.get("alpha", 3.0)) if params.get("wavelet") == "frac_bspline" else 3.0
        return mz_profile(int(round(np.log2(float(scale_px)))), alpha=alpha)

    def compute(self, field, params: dict, *, progress=None) -> dict:
        from dynamix.core import mz_edges

        values = np.asarray(field.values)
        mz_edges._require_finite(values, "M–Z edge detection")
        if _engine(params) == "lastwave":
            bundle = self._lastwave(values, params, progress)
        else:
            # Always the full coarse channel: the thumbnail is derived from it on request, and
            # the Coarse knob only chooses what a reconstruction pins.
            bundle = mz_edges.analyze(
                values,
                params["n_levels"],
                coarse="full",
                dither=params["dither"],
                wavelet=params.get("wavelet", "mz_spline"),
                alpha=float(params.get("alpha", 3.0)),
                interpolate=params["interpolate"],
                progress=progress,
            )
        bundle["algorithm"] = _engine(params)
        bundle["chains"] = []
        bundle["params"] = dict(params)
        bundle["_frame"] = field.frame
        bundle["_shape"] = values.shape
        return bundle

    @staticmethod
    def _lastwave(values, params: dict, progress) -> dict:
        """The LastWave analysis bundle: per level the extrema on the field's grid (row-major),
        ``mod`` the magnitude normalised as ``extrema2`` stores it; ``_lastwave`` is
        ``(S_J, extrep)``, the working field's fact-scaled coarse channel and its extrema, which
        is all the lazy outputs read. The rest of the transform (every level's S, Wx and Wy on
        the working field, the 2N mirror by default) is not kept with the cached result."""
        from dynamix.core import mz_lastwave as lw
        from dynamix.core.mz_lastwave import select

        J = int(params["n_levels"])
        if progress is not None:
            progress("M–Z (LastWave) analysis", 0.0)
        t, ex = lw.analyze(values, J, border=params["border"],
                           colocate_l1=params["colocate_l1"])
        extrema = []
        for l in range(1, J + 1):
            mask, mag, arg = lw.primary_extrema(t, ex, l)
            y, x = np.nonzero(mask)
            extrema.append({"x": x.astype(np.int64), "y": y.astype(np.int64),
                            "mod": mag[mask], "arg": arg[mask],
                            "line_id": _line_ids(mask)})
        for e, alpha in zip(extrema, select.chain_alpha(extrema, values.shape)):
            e["alpha"] = alpha
        if progress is not None:
            progress("M–Z (LastWave) analysis", 1.0)
        return {
            "extrema": extrema,
            "scales": (2.0 ** np.arange(1, J + 1)).astype(np.float64),
            "_lastwave": (t.S_full[J], ex),
            "_display_offset": _DISPLAY_OFFSET,
        }

    def run_rows(self, params: dict) -> tuple:
        """The rows that compute on Run while Live is off: the LastWave engine's reconstruction
        rows; the printed algorithm computes them when shown."""
        return ("recon", "recon_edges_only", "residual") if _engine(params) == "lastwave" else ()

    def view(self, result: dict, params: dict) -> dict:
        """The view-only knobs pick or shape a lazy output, which the engine computes and caches
        under its own key; the analysis arrays are shown unchanged. The returned copy's
        ``params`` carry the current view-only knobs (the cached bundle keeps the ones it was
        first computed with), so a label read from ``params["show"]`` names what is shown."""
        current = {p.name: params[p.name] for p in self.params if p.view}
        return {**result, "params": {**result.get("params", {}), **current}}

    def compute_output(self, name: str, values, result: dict, params: dict, *, fetch,
                       progress=None, cancel=None, keeps=None, kept_lines=None,
                       level=None) -> dict:
        """The lazy output ``name`` from the cached analysis ``result`` of ``values``:
        ``{"raster": float32 ndarray, "diag": dict}``, plus ``display_stride``/``full_dims``
        for the thumbnail, whose samples sit every 2^J pixels of the (ny, nx) field. The
        residual is ``values`` minus the recon ``fetch`` returns, so it reuses that one's work.
        On the LastWave engine the coarse and the thumbnail also carry ``display_offset``
        (``(dx, dy)`` in pixels, where their samples register), and ``recon``,
        ``recon_edges_only`` and ``recon_preview`` carry ``state``, the ``ReconState`` a
        further run continues from. ``keeps`` (per level, what the chain's filters keep there)
        and the selection knobs choose the maxima a LastWave reconstruction reads
        (:meth:`_selected`); the printed algorithm reads them all. ``kept_lines`` (the maxima
        lines the filters keep) is not read: the dyadic analysis has no maxima lines.
        ``modulus`` and ``argument`` are one dyadic level's gradient (:meth:`_level_output`)."""
        values = np.asarray(values)
        if name in ("modulus", "argument"):
            return self._level_output(name, values, params, level)
        if name == "residual":
            recon = fetch("recon")
            return {"raster": (values - recon["raster"]).astype(np.float32),
                    "diag": recon["diag"]}
        if _engine(params) == "lastwave":
            return self._lastwave_output(name, values, result, params, fetch=fetch,
                                         progress=progress, cancel=cancel, keeps=keeps)
        from dynamix.core import mz_edges

        if name == "coarse":
            return {"raster": mz_edges.coarse_image(values, result).astype(np.float32),
                    "diag": {}}
        if name == "thumbnail":
            return {"raster": mz_edges.coarse_thumbnail(values, result), "diag": {},
                    "display_stride": 2 ** len(result["mz_maxima"]),
                    "full_dims": tuple(values.shape)}
        if name in ("recon", "recon_edges_only"):
            coarse = params["coarse"] if name == "recon" else "none"
            img, diag = mz_edges.reconstruct(values, result, n_iter=params["iterations"],
                                             mode=params["mode"], coarse=coarse,
                                             progress=progress, cancel=cancel)
            diag = {**diag, "iterations": diag["n_iter"], "stop": "fixed"}
            return {"raster": img.astype(np.float32), "diag": diag}
        if name == "recon_preview":
            raise ValueError(f"{self.name}: the one-iteration preview is the LastWave "
                             f"engine's; this result ran algorithm 'printed' (choose "
                             f"'lastwave')")
        raise ValueError(f"{self.name}: no lazy output named {name!r}")

    def _lastwave_output(self, name, values, result, params, *, fetch, progress, cancel,
                         keeps=None):
        """The LastWave engine's lazy outputs. The coarse channel is S_J divided by the
        ``fact(J)`` the transform multiplied it by, back in the field's units; the
        reconstructions pin the scaled working-field S_J itself. ``recon`` continues from the
        ``recon_preview`` of the same decay, clipping and coarse, so the preview's iteration is
        never run twice: Iterations is the total, which a fixed run completes and a converge run
        caps."""
        from dynamix.core import mz_lastwave as lw

        S_J, ex = result["_lastwave"]
        J = ex.J
        ny, nx = values.shape
        if name in ("coarse", "thumbnail"):
            coarse = S_J[:ny, :nx] / lw.fact(J)
            if name == "coarse":
                return {"raster": coarse.astype(np.float32), "diag": {},
                        "display_offset": _DISPLAY_OFFSET}
            step = 2 ** J
            return {"raster": coarse[::step, ::step].astype(np.float32), "diag": {},
                    "display_stride": step, "full_dims": tuple(values.shape),
                    "display_offset": _DISPLAY_OFFSET}
        knobs = dict(kappa=params["kappa"], clip=params["clip"], border=params["border"],
                     progress=progress, cancel=cancel)
        ex = self._selected(values, result, params, keeps)
        if name == "recon_preview":
            img, diag, state = lw.e2recons(values, ex, S_J, J, k=1, mode="fixed",
                                           state=None, coarse=params["coarse"], **knobs)
        elif name in ("recon", "recon_edges_only"):
            total, mode = int(params["iterations"]), params["run_mode"]
            state, k, coarse = None, total, "none"
            if name == "recon":
                coarse = params["coarse"]
                state = fetch("recon_preview")["state"]
                if mode == "fixed":
                    k = max(0, total - state.iterations)
            img, diag, state = lw.e2recons(values, ex, S_J, J, k=k, mode=mode,
                                           tol=params["tolerance"], state=state,
                                           coarse=coarse, **knobs)
        else:
            raise ValueError(f"{self.name}: no lazy output named {name!r}")
        return {"raster": img.astype(np.float32), "diag": diag, "state": state}

    def _level_output(self, name, values, params, level):
        """The gradient modulus or argument of dyadic level ``l = level + 1`` (``level``
        0-based, clipped into 0..J-1) on the field's grid, from the transform the analysis ran,
        computed through level l alone (its first l levels are the J-level run's). LastWave:
        ``dwt2d`` on the analysis's border, the modulus normalised as ``extrema2`` stores it, so
        a stored maximum reads its own ``mod``; registered as the maxima are. Printed:
        ``atrous2d_forward`` on the field dithered as the analysis dithered it, cropped from the
        torus."""
        J = int(params["n_levels"])
        idx = int(np.clip(0 if level is None else int(level), 0, J - 1))
        l = idx + 1
        diag = {"level": idx, "scale_px": float(2 ** l)}
        if _engine(params) == "lastwave":
            from dynamix.core import mz_lastwave as lw
            from dynamix.core.mz_lastwave.detect import _g1_factor

            t = lw.dwt2d(values, l, border=params["border"])
            M, A = lw.polar(t, l)
            raster = (M * _g1_factor(l)) * (1.0 / lw.fact(l)) if name == "modulus" else A
            return {"raster": np.asarray(raster, dtype=np.float32), "diag": diag,
                    "display_offset": _DISPLAY_OFFSET}
        from dynamix.core import mzlib
        from dynamix.core.mz_edges import _dithered, measure_lsb

        work = np.asarray(values, dtype=np.float64)
        lsb = measure_lsb(values) if params["dither"] else None
        if lsb:
            work = _dithered(work, lsb)
        _S, pairs = mzlib.atrous2d_forward(work, l)
        W1, W2 = pairs[l - 1]
        ny, nx = values.shape
        raster = np.hypot(W1, W2) if name == "modulus" else np.arctan2(W2, W1)
        return {"raster": np.asarray(raster[:ny, :nx], dtype=np.float32), "diag": diag}

    def _selected(self, values, result, params, keeps):
        """The working-field extrema a LastWave reconstruction reads: each level's per its state in
        ``recon_levels`` (``core.mz_lastwave.select``), ``own`` taking ``keeps`` (all of them
        without). A coder level reads its own transform, computed again here."""
        from dynamix.core import mz_lastwave as lw
        from dynamix.core.mz_lastwave import select

        _S_J, ex = result["_lastwave"]
        extrema = result["extrema"]
        table = select.parse_levels(params["recon_levels"], ex.J)

        def keep_of(l):
            if keeps is None:
                return np.ones(np.size(extrema[l - 1]["x"]), bool)
            return keeps[l - 1]

        primary = select.primary_selection(
            extrema, values.shape, table, keep_of, radius=int(params["near_radius"]),
            alpha_check=bool(params["alpha_check"]), alpha_tol=float(params["alpha_tol"]),
            alpha_fallback=float(params["alpha_fallback"]))
        transform = None
        if any(e["state"] == "coder" for e in table["levels"].values()):
            transform = lw.dwt2d(values, ex.J, border=params["border"])
        return select.working_extrep(ex, extrema, values.shape, table, primary,
                                     transform=transform,
                                     alpha_fallback=float(params["alpha_fallback"]))

    def filter_overrides(self, params: dict, level: int) -> dict:
        """``{step key: params}`` the chain's filters use at ``level`` (the engine's
        ``level_keeps``): the level's own settings with Per-level filters on, none otherwise."""
        if _engine(params) != "lastwave" or not params.get("per_level"):
            return {}
        from dynamix.core.mz_lastwave import select

        return select.level_filters(params.get("recon_levels", ""), level)

    def shown_constraints(self, result: dict, raw: dict, params: dict, keeps_at) -> dict:
        """What the display draws at the level on show (``result`` holds that one level, after
        the filters): the maxima a LastWave reconstruction reads there
        (``core.mz_lastwave.select.shown_level``; ``keeps_at(l)`` is what the filters keep at
        level l), and ``_recon_reading``, the level's state and how many maxima it keeps. An
        ``own`` level is the filters' result itself."""
        layers = result.get("extrema") or []
        idx = result.get("_scale_idx")
        if (_engine(params) != "lastwave" or "_lastwave" not in raw or idx is None
                or len(layers) != 1):
            return result
        from dynamix.core.mz_lastwave import select

        extrema = raw["extrema"]
        l = int(idx) + 1
        total = np.size(extrema[l - 1]["x"])
        try:
            table = select.parse_levels(params["recon_levels"], len(extrema))
            state = table["levels"][l]["state"]
            if state == "own":
                shown = layers[0]
            else:
                primary = select.primary_selection(
                    extrema, raw["_shape"], table, keeps_at, radius=int(params["near_radius"]),
                    alpha_check=bool(params["alpha_check"]),
                    alpha_tol=float(params["alpha_tol"]),
                    alpha_fallback=float(params["alpha_fallback"]), only=(l,))
                shown = select.shown_level(extrema, table, primary, l,
                                           alpha_fallback=float(params["alpha_fallback"]))
        except ValueError as exc:
            return {**result, "_recon_reading": f"level {l}: {exc}"}
        out = {**result, "extrema": [shown]}
        if state in ("coder", "predict"):
            s = table["levels"][l]["source"]
            out["_ext_base"] = shown                    # positions of another level
            out.pop("_ext_base_runs", None)
            out.pop("_ext_base_closed", None)
            what = f"{state} from level {s}"
        else:
            what = state
        n = np.size(shown["x"])
        out["_recon_reading"] = f"level {l} ({2 ** l} px): {what} · {n} of {total} maxima"
        return out

    def roi_margin(self, params: dict) -> int:
        """How far outside an ROI the analysis reads, so the window's own border (the mirror
        seam or the periodic wrap the transform folds onto the WINDOW edge) never reaches it.

        LastWave: exact from the FIR filters. The level-l gradient reads the input through the
        H1 chain of levels 1..l-1 and the level's G1, each filter reaching its first-tap offset
        plus (taps - 2) dilations; detection then compares each point with its neighbours 1 px
        away, 2 px at level 1 (the gap-filling pass reads extrema decided 1 px further out), one
        more with Co-locate level 1 (the 2-tap average). Printed: the transform's own measured
        impulse reach at the coarsest level (``mz_edges.mz_impulse_reach``) + 2 px for the
        bilinear NMS probes and the subpixel refinement."""
        J = int(params["n_levels"])
        if _engine(params) == "lastwave":
            return _lastwave_margin(J, bool(params["colocate_l1"]))
        from dynamix.core.mz_edges import mz_impulse_reach

        return mz_impulse_reach(J) + 2

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key as _k

        return _k(self.name, source_id, keyed_params(self, params))


def _line_ids(mask) -> np.ndarray:
    """``line_id`` of the points of ``mask`` in row-major order: the 8-connected component of the
    mask each belongs to (0-based), or -1 for a component of one point (not a line)."""
    from scipy import ndimage

    labels, _n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    ids = labels[mask]
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return np.where(counts[inverse] == 1, -1, ids - 1).astype(np.int64)


def _fir_reach(name: str, scale: int) -> int:
    """How far (px, on either side) one LastWave filter reads at dilation ``scale``."""
    from dynamix.core.mz_lastwave.transform import FILTERS, _l1r1

    size, shift, _sym, _taps = FILTERS[name]
    if size < 2:
        return 0
    l1, r1 = _l1r1(shift, scale)
    return max(l1, r1) + (size - 2) * scale


def _lastwave_margin(J: int, colocate_l1: bool) -> int:
    """The widest reach of any level's detection (see ``MZEdges.roi_margin``)."""
    margin, chain = 0, 0
    for l in range(1, J + 1):
        scale = 2 ** (l - 1)
        probe = 2 + int(colocate_l1) if l == 1 else 1
        margin = max(margin, chain + _fir_reach("G1", scale) + probe)
        chain += _fir_reach("H1", scale)
    return margin
