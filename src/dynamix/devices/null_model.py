# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Null model, a field stage: a realization that keeps the field's lower-order statistics and
nothing else, to run the same chain on and hold against the field's own result.

On a label field (after Binarize) the marked phase is rebuilt from its two-point function: by
Yeong and Torquato's annealing (Random Heterogeneous Materials, 2002, §12.6) on S₂ along the axes,
with the lineal path as a second target when asked, or in one step as the level cut of a Gaussian
field (§8.2). On a continuous field the phases of its spectrum are randomized, which keeps the
autocovariance. Every method treats the field as periodic and needs it free of invalid pixels.
What the chain then measures on the null model (clusters, pore sizes, S₃, a spectrum, a property)
is the part of the field's result that the kept statistics already explain. The constructions live
in :mod:`dynamix.core.reconstruction`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

from dynamix.model.contracts import FIELD, RECEIVED
from dynamix.model.origin import FIRST_PARTY
from dynamix.model.param import Param, ParamKind

__all__ = ["NullModel"]

_METHODS = ("anneal_s2", "anneal_s2_lineal", "gaussian_cut", "phase_randomized")
_LABELS = ("Annealed: S₂", "Annealed: S₂ and lineal path", "Gaussian level cut", "Randomized phases")


class NullModel:
    """A realization with the field's two-point statistics; the stamp on the field."""

    name = "null_model"
    origin = dataclasses.replace(FIRST_PARTY, citation="Yeong & Torquato (1998), Phys. Rev. E 57, 495; "
                                 "Torquato (2002), Random Heterogeneous Materials, §8.2, §12.6")
    label = "Null model"
    families = ("Data preparation",)
    capabilities = frozenset({"FieldStage", "RegionAware", "SelfReporting"})
    consumes = ((FIELD,),)
    produces = (RECEIVED,)              # a single-band field in, a single-band field out
    field_stage = True

    params = (
        Param("method", ParamKind.CHOICE, default="anneal_s2", choices=_METHODS, choice_labels=_LABELS, label="Keep"),
        Param("phase", ParamKind.INT, default=1, min=0, max=7, soft_min=0, soft_max=3, label="Phase"),
        Param("r_max", ParamKind.INT, default=48, min=4, max=512, soft_min=8, soft_max=128, label="r max (px)"),
        Param("sweeps", ParamKind.FLOAT, default=60.0, min=1.0, max=2000.0, soft_min=10.0, soft_max=300.0,
              label="Sweeps"),
        Param("seed", ParamKind.INT, default=0, min=0, max=2**31 - 1, soft_min=0, soft_max=64, label="Seed"),
    )

    def roi_margin(self, params: dict) -> int:
        return 0

    def inactive_params(self, params: dict, sends=None) -> set:
        method = str(params.get("method", "anneal_s2"))
        if method == "phase_randomized":
            return {"phase", "r_max", "sweeps"}
        return {"sweeps"} if method == "gaussian_cut" else set()

    def compute(self, field, params: dict, *, progress=None):
        from dynamix.core import npoint, reconstruction as rc

        if isinstance(field, dict):
            raise ValueError("null_model runs on the FIELD, before the analysing transform -- drag it "
                             "ahead of the analyzer in the chain")
        values = np.asarray(field.values, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("null_model: a single-band field (select the band first)")
        if not np.isfinite(values).all():
            raise ValueError("null_model: the field holds invalid pixels; fill them or run on a region without them")
        method, seed = str(params["method"]), int(params["seed"])
        stamp = {"method": method, "seed": seed}
        if method == "phase_randomized":
            out = rc.phase_randomized(values, seed=seed)
        else:
            npoint.validate_labels(values)
            ind = values == int(params["phase"])
            phi = float(ind.mean())
            if not 0.0 < phi < 1.0:
                raise ValueError(f"null_model: phase {int(params['phase'])} covers {phi:.0%} of the field")
            r_max = int(min(int(params["r_max"]), min(values.shape) // 2 - 1))
            stamp.update(phase=int(params["phase"]), phi=phi, r_max=r_max)
            if method == "gaussian_cut":
                iso = npoint.radial_cuts(npoint.s2_lag_map(ind, np.ones(ind.shape, bool), periodic=True), r_max)["iso"]
                made = rc.gaussian_level_cut(iso, phi, ind.shape, seed=seed)
                stamp["clipped"] = made["clipped"]
            else:
                lineal = method == "anneal_s2_lineal"
                target = rc.targets(ind, r_max, r_max if lineal else 0)
                made = rc.anneal(target["s2"], target["phi"], ind.shape, target_lineal=target.get("lineal"),
                                 sweeps=float(params["sweeps"]), seed=seed)
                stamp.update(energy=made["energy"], acceptance=made["acceptance"], sweeps=float(params["sweeps"]))
            got = rc.directional_s2(made["image"], r_max)
            want = rc.directional_s2(ind, r_max)
            stamp["s2_miss"] = float(max(np.abs(got[k] - 0.5 * (want["x"] + want["y"])).max() for k in "xy"))
            out = made["image"].astype(np.float64)       # the marked phase 1, the rest 0
        keyed = {p.name: params.get(p.name) for p in self.params}
        tag = hashlib.sha1(json.dumps(keyed, sort_keys=True, default=str).encode()).hexdigest()[:8]
        prov = {**(getattr(field, "provenance", None) or {}), "null_model": stamp}
        return dataclasses.replace(field, values=out, name=f"{field.name}+null{tag}", provenance=prov)

    def reading(self, result, params: dict) -> str:
        stamp = (getattr(result, "provenance", None) or {}).get("null_model") if result is not None else None
        if not stamp:
            return ""
        if stamp["method"] == "phase_randomized":
            return "phases randomized: the autocovariance kept"
        text = f"{dict(zip(_METHODS, _LABELS))[stamp['method']]} · φ {stamp['phi']:.3f} · S₂ within {stamp['s2_miss']:.4f} to {stamp['r_max']} px"
        if "energy" in stamp:
            text += f" · energy {stamp['energy']:.2e}"
        if "clipped" in stamp:
            text += f" · {stamp['clipped']:.1%} of the spectrum clipped"
        return text

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key as _k
        from dynamix.model.device import keyed_params

        return _k(self.name, source_id, keyed_params(self, params))
