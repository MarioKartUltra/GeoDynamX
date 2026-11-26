# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Wavelet leaders on the WTMM's continuous transform (spec 30): the device.

The leader at x and scale a is the supremum of the lifted CWT modulus over the scale-space
cylinder, every finer scale within the disc of radius R(a) = k·c·a (``core/cwt_leaders``). The
front end is the WTMM's own, the smoother, the ladder, η and the edge handling, so the ``cwt``
stage is shared with ``wtmm2d``; the measure is either every pixel (Jaffard's leaders) or the
WTMM's maxima only (his repair of the wavelet-maxima method). No fitting here: the sample sets
go to the fitting windows, the h-map is the per-pixel slope over the fit range.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from dynamix.core import cwt_leaders as core
from dynamix.devices.wtmm import BOUNDARY_PARAMS, SMOOTHER_PARAMS, WTMM2D, resolved_boundary, smoother_params
from dynamix.model.contracts import FIELD, HMAP, SAMPLES
from dynamix.model.device import Output, keyed_params
from dynamix.model.origin import FIRST_PARTY
from dynamix.model.param import Param, ParamKind

HD_SOURCE = "CWT leaders"
#: The sample set and the table source each h-map method reads (the dyadic device's ``method`` idiom).
_SET_OF = {"leaders": "cwt-leaders", "p-leaders": "cwt-p-leaders"}
_HD_SOURCE_OF = {"leaders": HD_SOURCE, "p-leaders": "CWT p-leaders"}

_WTMM = {p.name: p for p in WTMM2D.params}
_LADDER = ("n_oct", "n_voice", "a_min", "fracint_alpha")
_MAXIMA = ("thresh", "detector", "tie_rule", "interpolate")
_FRONT_KEYS = ("n_oct", "n_voice", "a_min", "wavelet", "fracint_alpha")


def _reused(name: str, **changes) -> Param:
    p = _WTMM[name]
    return dataclasses.replace(p, **changes) if changes else p


class CwtLeaders:
    provenance_precision = "float32"

    @staticmethod
    def provenance_outcome(result, params):
        from dynamix.engine.execution import resolved_outcome
        return resolved_outcome(result, params)

    name = "cwt_leaders"
    label = "CWT leaders"
    origin = dataclasses.replace(FIRST_PARTY, citation="Jaffard 1994 Lemma 1; Jaffard, Lashermes & Abry 2006; "
                                 "the cylinder supremum on the WTMM's transform (spec 30); "
                                 "GMWLP histogram: Cardo & Corvalán (2009), Fractals")
    families = ("Regularity",)
    role = "primary"
    consumes = ((FIELD,),)
    produces = (HMAP, SAMPLES)
    capabilities = frozenset({"SelfReporting", "RegionAware", "Viewable", "OutputProducer", "StripExtras"})
    uses_stage_cache = True
    #: The region result keeps the cut per-scale stacks, so the engine computes the per-scale outputs
    #: of an ROI layer from it (as the dyadic device's), instead of refusing them.
    region_outputs_from_result = True
    params = (
        *SMOOTHER_PARAMS,
        _reused("n_oct"), _reused("n_voice", default=1), _reused("a_min"), _reused("fracint_alpha"),
        *BOUNDARY_PARAMS,
        Param("operator", ParamKind.CHOICE, default="gradient", choices=("gradient", "none"),
              choice_labels=("gradient of θ (the WTMM's modulus)", "θ itself (g2 / q-g2; the mass kernel)"),
              label="Operator"),
        Param("measure", ParamKind.CHOICE, default="leaders", choices=("leaders", "wtmm"),
              choice_labels=("every pixel (leaders)", "the WTMM's maxima (Jaffard's repair)"), label="Measure"),
        *(dataclasses.replace(_WTMM[n], active_when=("measure", ("wtmm",))) for n in _MAXIMA),
        Param("p", ParamKind.FLOAT, default=2.0, min=0.0, max=8.0, soft_min=0.5, soft_max=4.0,
              label="p (p-leaders; 0 = off)"),
        Param("method", ParamKind.CHOICE, default="leaders", choices=("leaders", "p-leaders"),
              choice_labels=("leaders (the cylinder sup)", "p-leaders (the cylinder L^p mean)"), label="Method",
              view=True),
        Param("paint", ParamKind.CHOICE, default="chains", choices=("chains", "reach"),
              choice_labels=("the chains (the maxima pixels)", "the reach (every pixel a maximum governs)"),
              label="Paint", view=True, active_when=("measure", ("wtmm",))),
        Param("energy", ParamKind.FLOAT, default=0.99, min=0.9, max=0.999, label="Energy fraction",
              level="advanced"),
        Param("radius_k", ParamKind.FLOAT, default=1.0, min=0.5, max=2.0, label="Radius × R99", level="advanced"),
        Param("sup_from", ParamKind.INT, default=0, min=0, max=9, label="Finest octave in the sup",
              level="advanced"),
        Param("sample_stride", ParamKind.FLOAT, default=0.0, min=0.0, max=1.0,
              label="Sample lattice (× R; 0 = every pixel)", level="advanced",
              active_when=("measure", ("leaders",))),
        Param("fit_min", ParamKind.FLOAT, default=0.0, min=0.0, max=4096.0, units="px",
              label="Fit from (scale; 0 = auto)", level="advanced"),
        Param("fit_max", ParamKind.FLOAT, default=0.0, min=0.0, max=4096.0, units="px",
              label="Fit to (scale; 0 = auto)", level="advanced"),
        Param("show", ParamKind.CHOICE, default="h_map", choices=("h_map", "leader", "p_leader", "sup_scale", "beta"),
              choice_labels=("h-map", "log2 leader", "log2 p-leader", "log2 scale of the sup", "β (oscillation)"),
              label="Show", view=True),
    )
    outputs = (
        Output("leader", "raster", lazy=True, label="log2 leader", per_level=True),
        Output("p_leader", "raster", lazy=True, label="log2 p-leader", per_level=True),
        Output("sup_scale", "raster", lazy=True, label="log2 scale of the sup (px)", per_level=True),
        Output("beta", "raster", lazy=True, label="β (oscillation)"),
    )
    param_groups = {
        "SMOOTHER": tuple(p.name for p in SMOOTHER_PARAMS),
        "LADDER": _LADDER,
        "EDGE": tuple(p.name for p in BOUNDARY_PARAMS),
        "LEADERS": ("operator", "measure", "p", "method", "paint", "energy", "radius_k", "sup_from", "sample_stride"),
        "MAXIMA": _MAXIMA,
        "FIT": ("fit_min", "fit_max"),
    }

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key

        return cache_key(self.name, source_id, keyed_params(self, params))

    def check(self, params: dict) -> None:
        if str(params.get("method", "leaders")) == "p-leaders" and float(params.get("p", 0.0)) <= 0.0:
            raise ValueError("cwt_leaders: the p-leaders method needs p > 0")
        if int(params["sup_from"]) >= int(params["n_oct"]):
            raise ValueError(f"cwt_leaders: sup_from {params['sup_from']} octaves leaves nothing finer to take "
                             f"the supremum over ({params['n_oct']} octaves)")

    # ------------------------------------------------------------------------------ the radius

    @staticmethod
    def _c(params: dict) -> float:
        return core.energy_radius(params["wavelet"], params["operator"], smoother_params(params) or {},
                                  float(params["energy"]))

    def roi_margin(self, params: dict) -> int:
        """What an ROI must read beyond its window: the disc plus the kernel's reach at the
        coarsest scale, 2 R(a_max) with k = 1 (spec 30 §3.4)."""
        from dynamix.core.wtmm_backend import compute_scales2d

        a_max = float(compute_scales2d(params["n_oct"], params["n_voice"], params["a_min"])[-1])
        return int(math.ceil((1.0 + float(params["radius_k"])) * self._c(params) * a_max))

    # ------------------------------------------------------------------------------ compute

    @staticmethod
    def _front(field, params: dict) -> tuple:
        """``(backend params, padding record, edge used)``: the WTMM's own resolve of the
        smoother, ladder, lift and edge, so the stage key matches `wtmm2d`'s."""
        edge, border = resolved_boundary(params, field)
        if edge not in ("reflect", "periodic", "edge_pad", "zero_pad"):
            raise ValueError(f"cwt_leaders: Edge {edge!r} runs the WTMM scale by scale through the halo; "
                             "this tool takes reflect, periodic, edge-value or zero padding")
        params = dict(params, edge=edge, border_cut=border)
        backend = {"n_oct": params["n_oct"], "n_voice": params["n_voice"], "a_min": params["a_min"],
                   "wavelet": params["wavelet"], "smoother_params": smoother_params(params),
                   "fracint_alpha": params["fracint_alpha"]}
        backend, padding = WTMM2D._boundary(field, params, backend)
        return backend, padding, edge

    def compute(self, field, params: dict, *, progress=None, cancel=None, stage_cache=None) -> dict:
        from dynamix.core.wtmm_backend import run_cwt_stage, run_wtmm2d

        values = np.asarray(field.values)
        if values.ndim != 2:
            raise ValueError(f"cwt_leaders: a single-band field is required, got shape {values.shape}")
        self.check(params)
        backend, padding, edge = self._front(field, params)
        stage = run_cwt_stage(field, backend, operator=params["operator"], progress=progress,
                              cancel=cancel, stage_cache=stage_cache)
        mod, scales = np.asarray(stage["mod"], dtype=np.float32), np.asarray(stage["scales"], dtype=np.float64)
        c = self._c(params)
        radii = float(params["radius_k"]) * c * scales
        warnings = []
        if radii[0] < 3.0:
            warnings.append(f"R(a_min) = {radii[0]:.1f} px: discs under 3 px are lumpy; those scales are outside "
                            "the default fit range")

        sup_from = int(params["sup_from"]) * int(params["n_voice"])
        measured = mod
        maxima_hits: set = set()
        extrema: list = []                   # the maxima measure's per-scale maxima, what the views draw
        if params["measure"] == "wtmm":
            # the per-scale maxima alone: the WTMM's extrema stage off the shared CWT stage, without the
            # maxima lines and the partition tables the device never reads
            res = run_wtmm2d(field, dict(backend, **{k: params[k] for k in _MAXIMA}), progress=progress,
                             cancel=cancel, stage_cache=stage_cache, extrema_only=True)
            maxima_hits = set(res.get("cache_hits", ()))
            extrema = list(res["extrema"][:len(scales)])
            measured = np.full(mod.shape, np.nan, dtype=np.float32)
            for i, ext in enumerate(extrema):
                y, x = np.asarray(ext["y"], dtype=np.int64), np.asarray(ext["x"], dtype=np.int64)
                measured[i, y, x] = mod[i, y, x]
        # The leader and, beside it, the scale its supremum sits at: a cusp's is the leader's own
        # scale, a chirp's a finer one, Arnéodo's second exponent (spec 30 §3.10–§3.11).
        leaders, sup_index = core.cylinder_leaders_with_scale(measured, radii, sup_from=sup_from)
        sup_scale = np.where(sup_index >= 0, scales[np.maximum(sup_index, 0)], np.nan).astype(np.float32)

        # The admissibility of the coefficients over the admitted scales, against log2 a: h_min the
        # slope of log2 max M (leaders need h_min > 0) and η(p) the slope of log2 mean M^p, the
        # coefficient structure function Z̃(a, p) of Jaffard 1997 Part I (p-leaders need η(p) > 0).
        p = float(params["p"])
        admitted = list(range(sup_from, len(scales)))
        log2_a = np.log2(scales[sup_from:])
        h_min, eta_p = float("nan"), float("nan")
        on_maxima = params["measure"] == "wtmm"
        area = float(mod.shape[1] * mod.shape[2])
        bump = None
        if on_maxima:
            # Each maximum stands for the area it represents: the disc of its own scale, shared with the
            # maxima inside that disc (the neighbours along a chain with the gradient operator, none
            # for an isolated maximum of the Mexican hat), so π R(a)² over their count (spec 30 §3.8).
            bump = np.full(mod.shape, np.nan, dtype=np.float64)
            for i in range(len(scales)):
                present = np.isfinite(measured[i]).astype(np.float64)
                near, _ = core.disc_boxsum(present, float(radii[i]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    bump[i] = np.where(present > 0, math.pi * float(radii[i]) ** 2 / np.maximum(near, 1.0), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            if len(admitted) >= 2:
                h_min = float(np.polyfit(log2_a, [np.log2(np.nanmax(mod[i])) for i in admitted], 1)[0])
                if p > 0 and on_maxima:
                    # the maxima's own structure function: each maximum weighted by its bump, π R(a)² px²,
                    # over the domain area (spec 30 §3.8)
                    eta_p = float(np.polyfit(log2_a, [np.log2(np.nansum(measured[i].astype(np.float64) ** p
                                                                         * bump[i]) / area)
                                                      for i in admitted], 1)[0])
                elif p > 0:
                    eta_p = float(np.polyfit(log2_a, [np.log2(np.nanmean(mod[i].astype(np.float64) ** p))
                                                      for i in admitted], 1)[0])
        if h_min <= 0:
            warnings.append(f"h_min = {h_min:.2f}: the field is not uniformly Hölder, the leaders need h_min > 0; "
                            "a lift η would clear it")
        if p > 0 and eta_p <= 0:
            warnings.append(f"η({p:g}) = {eta_p:.2f}: the coefficients are not in L^{p:g} at this p, the p-leaders need "
                            "η(p) > 0; a lift η would clear it")
        # The p-leader: the disc mean of M^p at each admitted scale, summed over the scales up to the
        # leader's own (the log-scale measure, one term per voice), divided by the finite-resolution
        # factor (1 − 2^{−nη/v})/(1 − 2^{−η/v}) of Leonarduzzi, Wendt, Abry, Jaffard, Roux and Torres
        # 2017 with η = η(p) and v the voices per octave, applied when η > 0: the partial geometric
        # sum of a pure power law, so a^{ph} returns as itself however few scales are admitted.
        # The transcription of the local L^p norm behind the T^p_α spaces (Jaffard and Melot 2005);
        # no published CWT p-leader exists, and a mean over the scales is not a power law.
        p_leaders = None
        factors = []
        # On every coefficient the p-leader is the disc mean of M^p summed over the admitted scales. On
        # the maxima measure each maximum stands for its bump, of area π R(a')² at its own scale, so the
        # local L^p norm is the bump-weighted sum over the maxima in the disc divided by the disc's area:
        # the weight (R(a')/R(a))² is the dyadic p-leaders' 2^{−d(j'−j)} (spec 30 §3.8, the author's
        # construction). The finite-resolution factor is the same on both.
        with_p = p > 0
        if with_p:
            p_leaders = np.full(mod.shape, np.nan, dtype=np.float32)
            acc = None
            voice = 1.0 / int(params["n_voice"])
            for j in admitted:
                term = np.where(np.isfinite(measured[j]), measured[j].astype(np.float64) ** p, np.nan)
                if on_maxima:
                    term = term * bump[j]
                acc = term if acc is None else np.where(np.isfinite(term), np.nan_to_num(acc) + term, acc)
                total, count = core.disc_boxsum(acc, float(radii[j]))
                n = j - sup_from + 1
                factor = ((1.0 - 2.0 ** (-n * eta_p * voice)) / (1.0 - 2.0 ** (-eta_p * voice))
                          if eta_p > 0 else 1.0)
                factors.append(float(factor))
                with np.errstate(divide="ignore", invalid="ignore"):
                    denominator = (math.pi * float(radii[j]) ** 2) if on_maxima else count
                    mean = total / (denominator * factor)
                p_leaders[j] = np.where(count > 0, mean ** (1.0 / p), np.nan).astype(np.float32)

        # The valid mask is the WTMM's own edge group: the disc sup over the frame is what the
        # kernel computes, a mirrored coefficient is attenuated (the gradient's normal component
        # suppressed, the tangential one boosted) and a sup forgives it, so reflect padding with
        # no Border cut keeps every pixel; the Border cut's band at each scale is the same one
        # that drops the WTMM's maxima (spec 30 §3.4).
        ny, nx = values.shape
        borders = [0.0] * len(scales)
        if backend["border_cut"] != "none":
            from dynamix.core.edges import border_widths
            borders = [float(b) for b in border_widths(
                list(scales), backend["border_cut"], wavelet=backend["wavelet"],
                smoother_params=backend["smoother_params"], eps=backend["edge_eps"],
                pct=backend["border_pct"], k=backend["border_k"], scope=backend["border_scope"],
                run_grid=max(ny, nx) + 2 * int(backend["pad"]))]
        y, x = np.ogrid[:ny, :nx]
        inside = np.minimum(np.minimum(y, ny - 1 - y), np.minimum(x, nx - 1 - x))
        # A missing pixel is filled for the transform, so every leader whose disc or kernel reaches
        # one, R(a) + c·a px at scale a, reads the fill: those pixels are not data.
        missing = (~np.isfinite(np.asarray(values, dtype=np.float64))).astype(np.float64)
        valid = []
        for j in range(len(scales)):
            m = np.isfinite(leaders[j])
            if missing.any():
                m &= core.disc_boxsum(missing, float(radii[j] + c * scales[j]))[0] <= 0
            if borders[j] > 0:
                m &= inside >= borders[j]
            if float(params["sample_stride"]) > 0 and not on_maxima:
                stride = max(1, int(round(float(params["sample_stride"]) * radii[j])))
                lattice = np.zeros_like(m)
                lattice[::stride, ::stride] = True
                m &= lattice
            valid.append(m)
        # The cell count is the independent discs over the valid area, A_valid / πR²: on a full
        # field the whole domain's discs, scaling as a^-2 as the dyadic device's cube count does;
        # on the maxima measure the occupied discs, Jaffard's sum over occupied cells.
        cells = n_eff = [float(v.sum()) / max(math.pi * r * r, 1.0) for v, r in zip(valid, radii)]
        # On the maxima measure the samples are each scale's WTMMM, the points the WTMM's own partition
        # sums count, with the leaders read at them: one term per WTMMM, their number the count (the
        # author's rule); the dense stacks stay for the maps.
        wtmmm_sets = None
        if on_maxima:
            wtmmm_sets, cells = _wtmmm_samples(extrema, leaders, p_leaders, sup_scale, valid,
                                               bool(params.get("smooth", False)))
            n_eff = cells

        lo, hi = float(params["fit_min"]), float(params["fit_max"])
        # The default range: discs of at least 3 px and at least 16 independent discs (the dyadic
        # device's floor); an explicit range is taken as given.
        fit = [j for j in range(sup_from, len(scales))
               if (radii[j] >= 3.0 and n_eff[j] >= 16.0 if lo <= 0 else scales[j] >= lo)
               and (hi <= 0 or scales[j] <= hi)]
        if lo <= 0 and any(n_eff[j] < 16.0 for j in range(sup_from, len(scales))):
            warnings.append("scales with fewer than 16 independent discs are outside the default fit range")
        # The h-map and the partition table of the method chosen, a view-only choice: the other
        # method's view is built from the same stacks without a recompute (``view``).
        method = str(params.get("method", "leaders"))
        stack = p_leaders if method == "p-leaders" else leaders
        if len(fit) < 2:
            warnings.append("fewer than two scales in the fit range: no h-map")
            h_map = np.full(values.shape, np.nan, dtype=np.float32)
            r2_map = h_map.copy()
        else:
            h_map, r2_map = _slopes(stack[fit], scales[fit], np.logical_and.reduce([valid[j] for j in fit]))
        fit_range = (float(scales[fit[0]]), float(scales[fit[-1]])) if fit else (float("nan"), float("nan"))
        # On the maxima measure the dilation spreads each maximum's reading over its disc, so a pixel off
        # the chains only repeats the nearest chain's value: the h-map paints the chains (the maxima pixels
        # of the finest scale in the fit range) and keeps the dense map as the reach, a Paint choice. Paint
        # is view-only, so a run is made under either: the map is the one the choice names.
        support = np.isfinite(measured) if on_maxima else None
        h_map_reach, r2_map_reach = h_map, r2_map
        if on_maxima and fit and str(params.get("paint", "chains")) == "chains":
            h_map, r2_map = _on_chains(h_map, r2_map, support[fit[0]])

        sets = {"cwt-leaders": {"values": [leaders[j] for j in range(len(scales))], "valid": valid,
                                "sup_scale": [sup_scale[j] for j in range(len(scales))]}}
        if p_leaders is not None:
            sets["cwt-p-leaders"] = {"values": [p_leaders[j] for j in range(len(scales))], "valid": valid}
        if wtmmm_sets is not None:
            sets = wtmmm_sets
        record = {
            "method": self.name, "operator": params["operator"], "measure": params["measure"],
            "wavelet": params["wavelet"], "smoother_params": smoother_params(params),
            "ladder": {k: params[k] for k in ("n_oct", "n_voice", "a_min")}, "scales": scales.tolist(),
            "energy_radius_per_scale": c, "radius_k": float(params["radius_k"]), "radii_px": radii.tolist(),
            "energy": float(params["energy"]), "sup_from_octaves": int(params["sup_from"]),
            "eta": float(params["fracint_alpha"]), "p": p, "h_min": h_min, "eta_p": eta_p, "h_from": method,
            "paint": (str(params.get("paint", "chains")) if on_maxima else "every pixel"),
            "p_leader": (("(sum over the admitted scales of the sum of M^p over the maxima in the disc, each "
                          "weighted by the area it represents, π R(a')² over the maxima inside its own disc, over "
                          "the disc area and the finite-resolution factor)^(1/p)")
                         if on_maxima else
                         "(sum over the admitted scales of the disc mean of M^p, over the finite-resolution "
                         "factor)^(1/p)") if with_p else None,
            "finite_resolution_factor": factors,
            "n_eff": n_eff, "cells": cells, "edge": {"used": edge, "padding": padding, "borders_px": borders},
            "sampling": ("one term per WTMMM of each scale" if on_maxima
                         else "every valid pixel, the independent discs as the count"),
            "fit_range": fit_range, "sample_stride": float(params["sample_stride"]),
            "cwt_cache_hits": sorted(stage["cache_hits"]), "maxima_cache_hits": sorted(maxima_hits),
            "warnings": warnings,
        }
        samples = {"scales": scales, "cells": cells, "d": 2, "fit_range": fit_range, "sets": sets}
        hd = self._structure_table(samples, _SET_OF[method])
        return {
            "h_map": h_map, "r2_map": r2_map, "chains": [], "extrema": extrema, "scales": scales,
            "params": dict(params),
            "samples": samples, "hd_std": hd, "hd_cmax": hd, "hd_source": _HD_SOURCE_OF[method], "hd_kind": "structure",
            "_leaders": leaders, "_p_leaders": p_leaders, "_sup_scale": sup_scale, "_valid": valid, "_radii": radii,
            "_fit": list(fit), "_support": support, "_reach": (h_map_reach, r2_map_reach),
            "_frame": getattr(field, "frame", None), "_shape": tuple(values.shape),
            "_level_device": self.name, "_painted_on_maxima": bool(on_maxima and record["paint"] == "chains"),
            "record": record, "warnings": warnings,
        }

    def level_view(self, result: dict, idx: int) -> dict:
        """The scale step's view of the level ``idx``: on the maxima measure under Paint = chains the
        h-map paints the maxima of the scale shown (the reach read at them), so the painted skeleton
        follows the Transport; nothing to change otherwise."""
        support = result.get("_support")
        if support is None or not result.get("_painted_on_maxima") or result.get("_reach") is None:
            return {}
        idx = int(np.clip(int(idx), 0, len(support) - 1))
        h_map, r2_map = _on_chains(*result["_reach"], support[idx])
        return {"h_map": h_map, "r2_map": r2_map}

    def wavelet_profile(self, params: dict, scale_px: float, level: int):
        """The analysing wavelet's section and λ* at ``scale_px`` (the wavelet scale bar and the
        fitters' physical axis): the WTMM's own families."""
        from dynamix.core.wavelet_profiles import wtmm_profile
        return wtmm_profile(params["wavelet"], scale_px, smoother_params(params))

    @staticmethod
    def _structure_table(samples: dict, set_name: str = "cwt-leaders") -> dict:
        """The leaders' structure functions in the partition schema the Partition functions
        window fits (spec 30 §5.7), at the WTMM's default moment orders so a leaders layer and a
        default WTMM run compare on one q grid; the Structure functions window keeps reading the
        samples themselves at its own orders."""
        from dynamix.core.leaders import structure_table
        return structure_table(samples, set_name)

    def compute_roi(self, window, core_rect, params: dict, *, info=None, progress=None, cancel=None,
                    stage_cache=None) -> dict:
        """The region's own result: the whole window computed, then every per-scale array and map
        cut to the core and the independent-disc counts recounted there."""
        from dynamix.roi.runner import crop_result_to_roi

        m, _m, h, w = (int(v) for v in core_rect)
        res = self.compute(window, params, progress=progress, cancel=cancel, stage_cache=stage_cache)
        cut = (slice(m, m + h), slice(m, m + w))
        if res["extrema"]:
            res["extrema"] = crop_result_to_roi({"extrema": res["extrema"]}, m, h, w,
                                                np.asarray(window.values).shape[:2])["extrema"]
        res["_leaders"] = res["_leaders"][:, cut[0], cut[1]]
        res["_sup_scale"] = res["_sup_scale"][:, cut[0], cut[1]]
        if res.get("_support") is not None:
            res["_support"] = res["_support"][:, cut[0], cut[1]]
        res["_reach"] = tuple(m[cut] for m in res["_reach"])
        if res["_p_leaders"] is not None:
            res["_p_leaders"] = res["_p_leaders"][:, cut[0], cut[1]]
        res["_valid"] = [v[cut] for v in res["_valid"]]
        for key in ("h_map", "r2_map"):
            res[key] = res[key][cut]
        cells = n_eff = [float(v.sum()) / max(math.pi * r * r, 1.0) for v, r in zip(res["_valid"], res["_radii"])]
        sets = {"cwt-leaders": {"values": [res["_leaders"][j] for j in range(len(res["scales"]))],
                                "valid": res["_valid"],
                                "sup_scale": [res["_sup_scale"][j] for j in range(len(res["scales"]))]}}
        if res["_p_leaders"] is not None:
            sets["cwt-p-leaders"] = {"values": [res["_p_leaders"][j] for j in range(len(res["scales"]))],
                                     "valid": res["_valid"]}
        if res.get("_support") is not None:
            sets, cells = _wtmmm_samples(res["extrema"], res["_leaders"], res["_p_leaders"], res["_sup_scale"],
                                         res["_valid"], bool(params.get("smooth", False)))
            n_eff = cells
        res["samples"] = dict(res["samples"], cells=cells, sets=sets)
        res["hd_std"] = res["hd_cmax"] = self._structure_table(res["samples"], _SET_OF[res["record"]["h_from"]])
        res.pop("_views", None)
        res["record"] = dict(res["record"], n_eff=n_eff, cells=cells)
        res["_shape"] = (h, w)
        return res

    # ------------------------------------------------------------------------------ products

    def compute_output(self, name: str, values, result: dict, params: dict, *, fetch,
                       progress=None, cancel=None, level=None) -> dict:
        """log2 of the leader, the p-leader or the scale of the supremum at the level shown, or β,
        the oscillation exponent (the per-pixel slope of log2 a* against log2 a over the fit range,
        less one); NaN outside the valid region."""
        if name == "beta":
            fit = list(result.get("_fit") or ())
            if len(fit) < 2:
                raise ValueError(f"{self.name}: beta needs two scales in the fit range")
            scales = np.asarray(result["scales"], dtype=np.float64)
            slope, _r2 = _slopes(result["_sup_scale"][fit], scales[fit],
                                 np.logical_and.reduce([result["_valid"][j] for j in fit]))
            return {"raster": (slope - 1.0).astype(np.float32),
                    "diag": {"fit_range": [float(scales[fit[0]]), float(scales[fit[-1]])]}}
        stack = {"leader": result["_leaders"], "p_leader": result["_p_leaders"],
                 "sup_scale": result.get("_sup_scale")}.get(name)
        if stack is None:
            raise ValueError(f"{self.name}: no lazy output named {name!r}"
                             + ((" (p = 0)" if float(params.get("p", 0.0)) == 0.0 else " (no p-leaders in this result)")
                                if name == "p_leader" else ""))
        idx = int(np.clip(0 if level is None else int(level), 0, len(result["scales"]) - 1))
        keep = result["_valid"][idx]
        support = result.get("_support")
        if support is not None and str(params.get("paint", "chains")) == "chains":
            keep = keep & support[idx]                       # this scale's own maxima pixels
        with np.errstate(divide="ignore", invalid="ignore"):
            raster = np.where(keep, np.log2(stack[idx]), np.nan).astype(np.float32)
        return {"raster": raster, "diag": {"level": idx, "scale_px": float(result["scales"][idx]),
                                           "radius_px": float(result["_radii"][idx]),
                                           "n_eff": float(result["record"]["n_eff"][idx])}}

    def reading(self, result: dict, params: dict) -> str:
        rec = result["record"]
        scales, radii, cells = rec["scales"], rec["radii_px"], rec["n_eff"]
        lo, hi = rec["fit_range"]
        parts = [f"{rec['operator']} of {rec['wavelet']}" + (" · WTMM maxima" if rec["measure"] == "wtmm" else ""),
                 f"{len(scales)} scales {scales[0]:.3g}–{scales[-1]:.3g} px",
                 f"R {radii[0]:.1f}–{radii[-1]:.1f} px", f"fit {lo:.3g}–{hi:.3g} px",
                 (f"WTMMM {min(cells):.0f}–{max(cells):.0f}" if rec["measure"] == "wtmm"
                  else f"N_eff {min(cells):.0f}–{max(cells):.0f}")]
        if rec["eta"]:
            parts.append(f"η {rec['eta']:g}")
        if np.isfinite(rec["h_min"]):
            parts.append(f"h_min = {rec['h_min']:.2f}")
        if rec.get("h_from") == "p-leaders":
            parts.append("h-map of the p-leaders")
        if rec["measure"] == "wtmm":
            parts.append("painted on the chains" if rec.get("paint") == "chains" else "painted over the reach")
        if rec["p"] > 0:
            parts.append(f"p = {rec['p']:g}")
            if np.isfinite(rec["eta_p"]):
                parts.append(f"η({rec['p']:g}) = {rec['eta_p']:.2f}")
        return " · ".join(parts + rec["warnings"])

    def view(self, result: dict, params: dict) -> dict:
        """The h-map and the partition table of ``method``: the result itself for the method it was
        computed with, else a view built once per method from the same stacks and kept with the
        result (the dyadic device's idiom), so a change of method recomputes nothing."""
        if "_leaders" not in result:
            return result
        own = result["params"]
        method = str(params.get("method", own.get("method", "leaders")))
        on_maxima = result.get("_support") is not None
        paint = str(params.get("paint", own.get("paint", "chains"))) if on_maxima else "chains"
        same_paint = (not on_maxima) or paint == str(own.get("paint", "chains"))
        if (method == own.get("method", "leaders") and same_paint) or method not in _SET_OF:
            return result
        views = result.setdefault("_views", {})
        key = (method, paint)
        if key not in views:
            stack = result["_p_leaders"] if method == "p-leaders" else result["_leaders"]
            if stack is None:
                return result
            fit = list(result.get("_fit") or ())
            scales = np.asarray(result["scales"], dtype=np.float64)
            if method == own.get("method", "leaders"):
                h_map, r2_map = result["_reach"]
            elif len(fit) >= 2:
                h_map, r2_map = _slopes(stack[fit], scales[fit],
                                        np.logical_and.reduce([result["_valid"][j] for j in fit]))
            else:
                h_map = np.full(result["h_map"].shape, np.nan, dtype=np.float32)
                r2_map = h_map.copy()
            reach = (h_map, r2_map)
            if on_maxima and paint == "chains" and fit:
                h_map, r2_map = _on_chains(h_map, r2_map, result["_support"][fit[0]])
            hd = result["hd_std"] if method == own.get("method", "leaders") else \
                self._structure_table(result["samples"], _SET_OF[method])
            views[key] = {**result, "h_map": h_map, "r2_map": r2_map, "hd_std": hd, "hd_cmax": hd,
                          "hd_source": _HD_SOURCE_OF[method], "_reach": reach,
                          "_painted_on_maxima": bool(on_maxima and paint == "chains"),
                          "record": {**result["record"], "h_from": method,
                                     "paint": paint if on_maxima else "every pixel"},
                          "params": {**result["params"], "method": method, "paint": paint}}
        return views[key]


def _wtmmm_samples(extrema, leaders, p_leaders, sup_scale, valid, smooth: bool) -> tuple:
    """The maxima measure's sample sets: each scale's WTMMM (xsmurf's ``ssm``, the maxima of the
    modulus along the chains, the points the WTMM's partition sums count and the chainer links)
    with the leader, the p-leader and the scale of the sup read at them, the valid ones kept; one
    term per WTMMM, so the cell count per scale is their number. ``(sets, cells)`` in the Samples
    schema, every set's values 1-D per scale."""
    from dynamix.core.wtmm_backend import get_backend

    points = get_backend("python").single_maxima2d(list(extrema), smooth=smooth)
    values, p_values, sups, keeps, cells = [], [], [], [], []
    for j, pt in enumerate(points):
        x, y = np.asarray(pt["x"], dtype=np.int64), np.asarray(pt["y"], dtype=np.int64)
        keep = valid[j][y, x] & np.isfinite(leaders[j][y, x])
        x, y = x[keep], y[keep]
        values.append(np.asarray(leaders[j][y, x], dtype=np.float32))
        sups.append(np.asarray(sup_scale[j][y, x], dtype=np.float32))
        if p_leaders is not None:
            p_values.append(np.asarray(p_leaders[j][y, x], dtype=np.float32))
        keeps.append(np.ones(x.size, dtype=bool))
        cells.append(float(x.size))
    sets = {"cwt-leaders": {"values": values, "valid": keeps, "sup_scale": sups}}
    if p_leaders is not None:
        sets["cwt-p-leaders"] = {"values": p_values, "valid": [k.copy() for k in keeps]}
    return sets, cells


def _on_chains(h_map, r2_map, support) -> tuple:
    """The maps restricted to the maxima pixels ``support``: NaN elsewhere."""
    keep = np.asarray(support, bool)
    return (np.where(keep, h_map, np.nan).astype(np.float32), np.where(keep, r2_map, np.nan).astype(np.float32))


def _slopes(stack, scales, valid) -> tuple:
    """Per-pixel least-squares slope of log2 L against log2 a over the stack's scales, and r²;
    NaN where any leader is invalid."""
    x = np.log2(np.asarray(scales, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log2(np.asarray(stack, dtype=np.float64))
    xm = x - x.mean()
    ym = y - y.mean(axis=0)
    sxx = float((xm * xm).sum())
    sxy = np.tensordot(xm, ym, axes=(0, 0))
    syy = (ym * ym).sum(axis=0)
    slope = sxy / sxx
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(syy > 0, (sxy * sxy) / (sxx * syy), np.nan)
    ok = valid & np.isfinite(y).all(axis=0)
    return (np.where(ok, slope, np.nan).astype(np.float32), np.where(ok, r2, np.nan).astype(np.float32))
