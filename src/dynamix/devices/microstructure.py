# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Microstructure and bounds of a label field, an analyzer beside N-point statistics.

The medium is the label field a Binarize stage produced. From the chosen phase's indicator it reads
what Torquato's Random Heterogeneous Materials (2002) asks of an image beyond the n-point functions:
the pore-size functions of the phase and of its complement (§2.6), the small-lag law of φ − S₂ (its
slope the specific surface of a smooth interface, its exponent below one for a rough one), the local
volume fraction's variance against the window size with the standard error of φ (chapter 11), the
clusters under the 4- or the 8-neighbour rule (chapter 9), and, for two phase values typed by the
user, the bounds on a class A effective property (conductivity, diffusivity, permittivity): the
arithmetic and harmonic means, Hashin and Shtrikman's, and the three- and four-point bounds from the
image's own ζ₂ (chapters 20, 21). With Solve the map's own effective tensor is computed, the image a
periodic cell. The result's curve, the Curve contract's ``r`` and ``L``, is the phase's lineal path as
the lineal-path tool defines it. The estimators live in :mod:`dynamix.core.microstructure` and
:mod:`dynamix.core.effective`.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from dynamix.model.contracts import CURVE, FIELD
from dynamix.model.origin import FIRST_PARTY
from dynamix.model.param import Param, ParamKind

__all__ = ["Microstructure"]

_PERIODIC = "the image holds invalid pixels: the periodic statistics (window variance, ζ₂, the bounds beyond Hashin–Shtrikman, Solve) are left out"


class Microstructure:
    """Pore sizes, the small-lag law, coarseness, clusters and property bounds of a label field."""

    @staticmethod
    def provenance_outcome(result, params):
        """The lag the run used: r max held to half the field's shorter side."""
        return {"r_max": int(result["r_max"])}

    name = "microstructure"
    origin = dataclasses.replace(FIRST_PARTY, citation="Torquato (2002), Random Heterogeneous Materials, "
                                 "ch. 2, 9, 11, 20, 21: descriptors of a two-phase medium and the bounds they give")
    label = "Microstructure and bounds"
    families = ("Microstructure",)
    role = "primary"
    consumes = ((FIELD,),)
    produces = frozenset({CURVE})
    capabilities = frozenset({"SelfReporting", "RegionAware", "Viewable"})

    params = (
        Param("phase", ParamKind.INT, default=1, min=0, max=7, soft_min=0, soft_max=3, label="Phase"),
        Param("rule", ParamKind.CHOICE, default="8", choices=("8", "4"), choice_labels=("8 neighbours", "4 neighbours"),
              label="Connection"),
        Param("r_max", ParamKind.INT, default=128, min=8, max=4096, soft_min=16, soft_max=512, label="r max (px)"),
        Param("value_phase", ParamKind.FLOAT, default=10.0, min=1e-9, max=1e12, soft_min=0.01, soft_max=100.0,
              label="Property of the phase"),
        Param("value_other", ParamKind.FLOAT, default=1.0, min=1e-9, max=1e12, soft_min=0.01, soft_max=100.0,
              label="Property of the rest"),
        Param("solve", ParamKind.BOOL, default=False, label="Solve"),
    )

    def roi_margin(self, params: dict) -> int:
        return 0

    def compute(self, field, params: dict, *, progress=None) -> dict:
        from dynamix.core import effective, microstructure as ms, npoint
        from dynamix.devices.lineal_path import lineal_path

        if isinstance(field, dict):
            raise ValueError("microstructure runs on a label FIELD: binarize a field first")
        values = np.asarray(field.values, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("microstructure: a single-band label field (binarize the band first)")
        npoint.validate_labels(values)
        phase, rule = int(params["phase"]), int(params["rule"])
        mask = np.isfinite(values)
        ind = mask & (values == phase)
        whole = bool(mask.all())
        phi = float(ind.sum() / mask.sum())
        if not 0.0 < phi < 1.0:
            raise ValueError(f"microstructure: phase {phase} covers {phi:.0%} of the field")
        side = min(values.shape)
        r_max = int(min(int(params["r_max"]), side // 2))
        c1, c2 = float(params["value_other"]), float(params["value_phase"])
        warnings = [] if whole else [_PERIODIC]
        lag = npoint.s2_lag_map(ind, mask, periodic=False)
        out = {"phase": phase, "rule": rule, "phi": phi, "r_max": r_max,
               "small_lag": ms.small_lag(lag, phi, lags=min(6, r_max)),
               "pore": {"phase": ms.pore_size(ind, mask), "rest": ms.pore_size(mask & ~ind, mask)},
               "clusters": {k: ms.cluster_stats(ind, mask, rule=k) for k in (4, 8)},
               "bounds": {"wiener": effective.wiener(c1, c2, phi), "hashin_shtrikman": effective.hashin_shtrikman(c1, c2, phi)}}
        if whole:
            sizes = np.unique(np.rint(np.geomspace(4, max(side // 4, 5), 10)).astype(np.int64))
            out["coarseness"] = ms.coarseness(ind, sizes, lag_map=npoint.s2_lag_map(ind, mask, periodic=True))
            zeta = effective.zeta2(ind)
            out["zeta2"] = zeta
            out["bounds"]["three_point"] = effective.three_point_bounds(c1, c2, phi, zeta)
            out["bounds"]["four_point"] = effective.four_point_bounds_2d(c1, c2, phi, zeta)
            if params.get("solve", False):
                out["solved"] = effective.conductivity(np.where(ind, c2, c1))
        L = lineal_path(ind, min(r_max, side - 1), "both")
        record = {"phase": phase, "rule": rule, "r_max": r_max, "phi": phi, "values": [c1, c2],
                  "solve": bool(params.get("solve", False)), "warnings": list(warnings)}
        return {**out, "values": (c1, c2), "r": np.arange(len(L), dtype=np.float64), "L": np.asarray(L, dtype=np.float64),
                "raster_out": values.astype(np.float32), "record": record, "warnings": warnings,
                "_shape": tuple(values.shape)}

    def view(self, result: dict, params: dict) -> dict:
        return result

    def curves(self, result, field, params: dict) -> list:
        """For the Curve window: the pore-size distributions F(δ) of the phase and the rest, φ − S₂ at
        small lags, the coarseness against the window, and the lineal path."""
        from dynamix.model.curves import Curve

        if not isinstance(result, dict) or "pore" not in result:
            return []
        out = []
        for who, pore in result["pore"].items():
            out.append(Curve(f"pore-size F(δ), {who}", np.asarray(pore["t"], float), np.asarray(pore["F"], float),
                             "δ (px)", "F"))
        sl = result["small_lag"]
        for axis, defect in sl["defect"].items():
            out.append(Curve(f"φ − S₂ along {axis}", np.asarray(sl["r"], float), np.asarray(defect, float),
                             "r (px)", "φ − S₂", logx=True, logy=True))
        co = result.get("coarseness")
        if co is not None:
            out.append(Curve("coarseness C(L)", np.asarray(co["L"], float), np.asarray(co["C"], float),
                             "L (px)", "C", logx=True, logy=True))
        out.append(Curve("lineal path L(z)", np.asarray(result["r"], float), np.asarray(result["L"], float),
                         "z (px)", "L", logx=True))
        return out

    def reading(self, result, params: dict) -> str:
        if not isinstance(result, dict) or "pore" not in result:
            return "no label field analysed yet"
        co = result.get("coarseness") or {}
        err = f" ± {co['phi_stderr']:.3f}" if "phi_stderr" in co else ""
        sl = result["small_lag"]
        cl = result["clusters"][result["rule"]]
        spans = " and ".join(a for a, k in (("x", "spans_x"), ("y", "spans_y")) if cl[k])
        parts = [f"phase {result['phase']}: φ {result['phi']:.3f}{err}",
                 f"φ − S₂ ∝ r^{sl['exponent']:.2f}" + (f", s {sl['specific_surface']:.3g}/px" if sl["exponent"] > 0.9 else ""),
                 f"pore ⟨δ⟩ {result['pore']['phase']['mean']:.1f} px, rest {result['pore']['rest']['mean']:.1f} px",
                 f"{cl['clusters']} clusters ({result['rule']}-rule), largest {cl['largest_frac']:.1%}"
                 + (f", spans {spans}" if spans else "")]
        if "exponent" in co:
            parts.append(f"window variance ∝ L^{co['exponent']:.2f}")
        bounds = result["bounds"]
        best = bounds.get("four_point") or bounds["hashin_shtrikman"]
        tag = f"four-point, ζ₂ {result['zeta2']:.2f}" if "four_point" in bounds else "Hashin–Shtrikman"
        parts.append(f"property {best[0]:.4g} … {best[1]:.4g} ({tag})")
        if "solved" in result:
            p = result["solved"]["principal"]
            parts.append(f"solved {p[0]:.4g}, {p[1]:.4g}")
        if result.get("warnings"):
            parts.append("; ".join(str(w) for w in result["warnings"]))
        return " · ".join(parts)

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key as _k
        from dynamix.model.device import keyed_params

        return _k(self.name, source_id, keyed_params(self, params))
