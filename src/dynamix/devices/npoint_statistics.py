# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""N-point statistics of a two-phase (or n-phase) label field, an analyzer.

The medium is the label field a Binarize stage (or any tool) produced: integers 0 … k − 1, NaN
invalid. The statistics are Torquato's (Random Heterogeneous Materials, 2002, ch. 2) over the grid:
the two-point probability function S₂ of the chosen phase in a periodic estimator (the field a
torus) and an aperiodic one (zero-padded, normalised by the valid pairs), with the autocovariance,
its lengths and the specific surface; S₂ along directions; the chord-length densities of every
phase; the lineal path L(z); the two-point cluster function C₂ and the cluster inventory; the
three-point function S₃ on triangle shapes. The result's own curve, the Curve contract's ``r`` and
``L``, is the chosen phase's lineal path along both directions, the definition of the lineal-path
tool (:mod:`dynamix.devices.lineal_path`). The estimators live in :mod:`dynamix.core.npoint`.

Under Input "values" the field is read as it is, with no phases: the same two estimators give the
correlation ρ(r) of its standardized values, the Monte Carlo their third moment C₃ on the triangle
shapes, and the statistics of a set (chords, lineal path, clusters, encore's catalog) are off. The
result keeps its keys (``S2`` holds ρ, ``S3`` holds C₃) and its own curve is ρ.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

from dynamix.model.contracts import CURVE, FIELD
from dynamix.model.origin import FIRST_PARTY
from dynamix.model.param import Param, ParamKind

__all__ = ["NPointStatistics"]

_SHAPES = ("off", "equilateral", "right_isosceles", "collinear", "all")


def _told(progress, *, whole: bool):
    """The core's ``(stage, share)`` as the window shows it: the stage under the tool's name and,
    once a second has passed, the time left at the pace so far. ``whole`` false: the statistics are
    the first half of a run whose second half (encore) has no estimate, and no time is named."""
    if progress is None:
        return None
    began = time.perf_counter()

    def tell(stage, share):
        elapsed = time.perf_counter() - began
        left = f", about {elapsed * (1 - share) / share:.0f} s left" if whole and share > 0 and elapsed >= 1 else ""
        progress(f"N-point: {stage}{left}", share if whole else 0.5 * share)

    return tell


class NPointStatistics:
    """S₂, χ, chords, L(z), C₂ and S₃ of a label field, in both boundary estimators."""

    @staticmethod
    def provenance_outcome(result, params):
        """The lag the statistics reached, r max held to half the shorter side of the field read
        (the region's, on a region), and, when encore ran, the largest radius and the number of
        points it was handed."""
        out = {"r_max": int(result["r_max"])}
        encore = result.get("encore")
        if encore and encore.get("available"):
            out["encore"] = {"rmax": encore["rmax"], "n_points": encore["n_points"]}
        return out

    name = "npoint_statistics"
    origin = dataclasses.replace(FIRST_PARTY, citation="Torquato (2002), Random Heterogeneous "
                                 "Materials, ch. 2: the n-point probability functions of a two-phase medium")
    label = "N-point statistics"
    families = ("Microstructure",)
    role = "primary"                    # a drop on a layer forks a sibling over the same field
    consumes = ((FIELD,),)
    produces = frozenset({CURVE})
    capabilities = frozenset({"SelfReporting", "RegionAware", "Viewable"})

    params = (
        Param("input", ParamKind.CHOICE, default="labels", choices=("labels", "values"), label="Input"),
        Param("phase", ParamKind.INT, default=1, min=0, max=7, soft_min=0, soft_max=3, label="Phase"),
        Param("boundary", ParamKind.CHOICE, default="aperiodic", choices=("aperiodic", "periodic", "both"),
              label="Boundary"),
        Param("r_max", ParamKind.INT, default=256, min=8, max=4096, soft_min=16, soft_max=512, label="r max (px)"),
        Param("directions", ParamKind.CHOICE, default="2", choices=("2", "8"), choice_labels=("x and y", "8 directions"),
              label="Directions"),
        Param("chords", ParamKind.BOOL, default=True, label="Chord lengths"),
        Param("clusters", ParamKind.BOOL, default=True, label="Cluster function"),
        Param("three_point", ParamKind.CHOICE, default="equilateral", choices=_SHAPES, label="Three-point shape"),
        Param("pairs", ParamKind.INT, default=200_000, min=1_000, max=2_000_000, soft_min=20_000, soft_max=500_000,
              label="Monte Carlo draws"),
        Param("seed", ParamKind.INT, default=0, min=0, max=2**31 - 1, soft_min=0, soft_max=64, label="Seed"),
        Param("quantum", ParamKind.INT, default=1, min=1, max=64, soft_min=1, soft_max=8, label="Chord quantum (px)"),
        Param("encore", ParamKind.BOOL, default=False, label="encore multipoles"),
        Param("encore_orders", ParamKind.TEXT, default="2,3", label="encore orders"),
        Param("encore_points", ParamKind.INT, default=100_000, min=1_000, max=2_000_000, soft_min=10_000,
              soft_max=300_000, label="encore points"),
        Param("encore_randoms", ParamKind.BOOL, default=True, label="encore random catalog"),
        Param("encore_precision", ParamKind.CHOICE, default="cpu", choices=("cpu", "metal_float", "metal_mixed"),
              label="encore precision"),
        Param("encore_rmin", ParamKind.FLOAT, default=2.0, min=0.0, max=4096.0, soft_min=1.0, soft_max=16.0,
              label="encore r min (px)"),
    )

    def roi_margin(self, params: dict) -> int:
        return 0

    def inactive_params(self, params: dict, sends=None) -> set:
        off = set()
        values = str(params.get("input", "labels")) == "values"
        if values:
            off.update({"phase", "chords", "clusters", "encore"})           # the statistics of a set
        if (values or not params.get("clusters", True)) and str(params.get("three_point", "off")) == "off":
            off.update({"pairs", "seed"})
        if values or not params.get("chords", True):
            off.add("quantum")
        if values or not params.get("encore", False):
            off.update({"encore_orders", "encore_points", "encore_randoms", "encore_precision", "encore_rmin"})
        return off

    def compute(self, field, params: dict, *, progress=None) -> dict:
        from dynamix.core import npoint
        from dynamix.devices.lineal_path import lineal_path

        if isinstance(field, dict):
            raise ValueError("npoint_statistics runs on a label FIELD: binarize a field first")
        values = np.asarray(field.values, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("npoint_statistics: a single-band label field (binarize the band first)")
        if str(params.get("input", "labels")) == "values":
            return self._of_values(values, params, progress)
        phase = int(params["phase"])
        stats = npoint.npoint_statistics(
            values, phase=phase, boundary=str(params["boundary"]), r_max=int(params["r_max"]),
            directions=int(params["directions"]), chords=bool(params["chords"]), clusters=bool(params["clusters"]),
            three_point=str(params["three_point"]), pairs=int(params["pairs"]), seed=int(params["seed"]),
            quantum=float(params["quantum"]), progress=_told(progress, whole=not params.get("encore", False)))
        mask = np.isfinite(values) & (values == phase)
        r_max = min(int(params["r_max"]), min(values.shape) - 1)
        L = lineal_path(mask, r_max, "both")
        encore = None
        if params.get("encore", False):
            from dynamix.core import encore_backend

            if progress is not None:
                progress("N-point: encore multipoles", 0.5)
            orders = [int(t) for t in str(params.get("encore_orders", "2,3")).replace(";", ",").split(",") if t.strip()]
            encore = encore_backend.npcf(values, np.isfinite(values), phase, orders=orders,
                                         boundary=str(params["boundary"]), n_points=int(params["encore_points"]),
                                         seed=int(params["seed"]), rmin=float(params["encore_rmin"]),
                                         rmax=float(stats["r_max"]), precision=str(params["encore_precision"]),
                                         randoms=bool(params["encore_randoms"]))
            for w in encore.get("warnings") or []:
                stats.setdefault("warnings", []).append(str(w))
            if not encore.get("available"):
                stats.setdefault("warnings", []).append(f"encore: {encore.get('reason', 'unavailable')}")
        record = {"phase": phase, "boundary": str(params["boundary"]), "r_max": int(stats["r_max"]),
                  "directions": int(params["directions"]), "pairs": int(params["pairs"]), "seed": int(params["seed"]),
                  "quantum": int(params["quantum"]), "three_point": str(params["three_point"]),
                  "phi": stats.get("phi"), "warnings": list(stats.get("warnings") or [])}
        if encore is not None:
            record["encore"] = {k: encore.get(k) for k in ("available", "orders", "n_points", "rmin", "rmax", "nside",
                                                          "precision", "commands", "timings", "root")}
        return {**stats, "encore": encore, "phase": phase, "quantum": float(params["quantum"]),
                "r": np.arange(r_max + 1, dtype=np.float64), "L": np.asarray(L, dtype=np.float64),
                "raster_out": values.astype(np.float32), "record": record,
                "warnings": list(stats.get("warnings") or []), "_shape": tuple(values.shape)}

    def _of_values(self, values, params: dict, progress=None) -> dict:
        """The result under Input "values": the core's statistics, the Curve contract's ``r`` and
        ``L`` the correlation under the first estimator, no raster of its own."""
        from dynamix.core import npoint

        stats = npoint.value_statistics(
            values, boundary=str(params["boundary"]), r_max=int(params["r_max"]), directions=int(params["directions"]),
            three_point=str(params["three_point"]), pairs=int(params["pairs"]), seed=int(params["seed"]),
            progress=_told(progress, whole=True))
        first = next(iter(stats["S2"].values()))
        record = {"input": "values", "mean": stats["mean"], "std": stats["std"], "boundary": str(params["boundary"]),
                  "r_max": int(params["r_max"]), "directions": int(params["directions"]), "pairs": int(params["pairs"]),
                  "seed": int(params["seed"]), "three_point": str(params["three_point"]),
                  "warnings": list(stats["warnings"])}
        return {**stats, "encore": None, "r": np.asarray(first["r_ring"], dtype=np.float64),
                "L": np.asarray(first["iso"], dtype=np.float64), "record": record, "_shape": tuple(values.shape)}

    def view(self, result: dict, params: dict) -> dict:
        return result

    def curves(self, result, field, params: dict) -> list:
        """For the Curve window: S₂ per estimator, the lineal path, C₂ and S₃ per shape."""
        from dynamix.model.curves import Curve

        if not isinstance(result, dict) or not result.get("S2"):
            return []
        out = []
        values = result.get("input") == "values"
        two, three = ("ρ", "C₃") if values else ("S₂", "S₃")
        for estimator, stats in result["S2"].items():
            out.append(Curve(f"{two} {estimator}", np.asarray(stats["r"], float), np.asarray(stats["iso"], float),
                             "r (px)", two, logx=True))
        if not values:
            out.append(Curve("lineal path L(z)", np.asarray(result["r"], float), np.asarray(result["L"], float),
                             "z (px)", "L", logx=True))
        c2 = result.get("C2") or {}
        if c2.get("values") is not None:
            out.append(Curve("two-point cluster function C₂", np.asarray(c2["r"], float),
                             np.asarray(c2["values"], float), "r (px)", "C₂", logx=True))
        for shape, s3 in (result.get("S3") or {}).items():
            out.append(Curve(f"{three} {shape.replace('_', ' ')}", np.asarray(s3["r"], float),
                             np.asarray(s3["values"], float), "r (px)", three, logx=True))
        return out

    def reading(self, result, params: dict) -> str:
        if not isinstance(result, dict) or not result.get("S2"):
            return "no label field analysed yet"
        if result.get("input") == "values":
            parts = [f"values: mean {float(result['mean']):.4g}, σ {float(result['std']):.4g}"]
        else:
            phi = result.get("phi") or {}
            phase = int(result.get("phase", params.get("phase", 1)))
            p = phi.get(phase, phi.get(str(phase), float("nan")))
            parts = [f"phase {phase}: φ {float(p):.3f}"]
        for estimator, stats in result["S2"].items():
            xi = stats.get("xi_e")
            if xi is not None and np.isfinite(xi):
                parts.append(f"ξ {estimator} {float(xi):.0f} px")
        c2 = result.get("C2") or {}
        if "clusters" in c2:
            parts.append(f"{c2['clusters']} clusters, largest {float(c2.get('largest_frac', float('nan'))):.1%}"
                         + ((", wraps" if c2.get("torus") else ", spans") if c2.get("spans") else ""))
        enc = result.get("encore")
        if enc and enc.get("available"):
            secs = sum(sum(t.values()) for t in (enc.get("timings") or {}).values())
            parts.append(f"encore {','.join(str(o) for o in enc['orders'])}PCF on {enc['n_points']} points in {secs:.1f} s")
        if result.get("warnings"):
            parts.append("; ".join(str(w) for w in result["warnings"]))
        return " · ".join(parts)

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key as _k
        from dynamix.model.device import keyed_params

        return _k(self.name, source_id, keyed_params(self, params))
