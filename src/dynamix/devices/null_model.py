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

With a send (:mod:`dynamix.core.bus`: a band of a file, or what another layer shows, live) the
statistics are read from the sent field, whole and on its own grid, and the realization is built on
the field the stage sits on, which then only fixes the size: a region's worth of a whole map's
statistics, one sample's on another's canvas. The two grids share the pixel step, since the lags
are counted in pixels.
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

    @staticmethod
    def provenance_outcome(result, params):
        """What the knobs do not hold, from the stamp on the realization: φ, the lag the statistics
        were kept to (r max held inside both grids), the miss on S₂, the annealing's energy and
        acceptance or the level cut's clipped share, the realization's size and, with a send, the
        size of the field the statistics were read from."""
        stamp = result.provenance["null_model"]
        out = {k: stamp[k] for k in ("phi", "r_max", "s2_miss", "energy", "acceptance", "clipped") if k in stamp}
        out["shape"] = [int(n) for n in np.shape(result.values)]
        if "target" in stamp:
            out["target"] = {"shape": stamp["target"]["shape"]}
        return out

    name = "null_model"
    origin = dataclasses.replace(FIRST_PARTY, citation="Yeong & Torquato (1998), Phys. Rev. E 57, 495; "
                                 "Torquato (2002), Random Heterogeneous Materials, §8.2, §12.6")
    label = "Null model"
    families = ("Data preparation",)
    capabilities = frozenset({"FieldStage", "RegionAware", "SelfReporting"})
    consumes = ((FIELD,),)
    produces = (RECEIVED,)              # a single-band field in, a single-band field out
    field_stage = True
    #: One send, read on its own grid; the shell's routing dialog shows this in place of the roles.
    declares_sends = True
    sends_caption = ("Tick the field whose statistics the null model keeps: a layer that shows labels "
                     "(Binarize) or a band of labels. It is read whole, on its own grid; this layer's "
                     "field then only sets the size.")

    params = (
        Param("method", ParamKind.CHOICE, default="anneal_s2", choices=_METHODS, choice_labels=_LABELS, label="Keep"),
        Param("phase", ParamKind.INT, default=1, min=0, max=7, soft_min=0, soft_max=3, label="Phase"),
        Param("r_max", ParamKind.INT, default=48, min=4, max=512, soft_min=8, soft_max=128, label="r max (px)"),
        Param("sweeps", ParamKind.FLOAT, default=60.0, min=1.0, max=2000.0, soft_min=10.0, soft_max=300.0,
              label="Sweeps"),
        Param("seed", ParamKind.INT, default=0, min=0, max=2**31 - 1, soft_min=0, soft_max=64, label="Seed"),
        Param("_sends", ParamKind.TEXT, default="[]", label="Sends", keyed_at_default=False),
    )

    def roi_margin(self, params: dict) -> int:
        return 0

    def inactive_params(self, params: dict, sends=None) -> set:
        method = str(params.get("method", "anneal_s2"))
        if method == "phase_randomized":
            return {"phase", "r_max", "sweeps"}
        return {"sweeps"} if method == "gaussian_cut" else set()

    @staticmethod
    def _sent(field, sends: list) -> tuple:
        """``(values, what the stamp says of it)``: the one sent plane, whole and on its own grid."""
        from dynamix.core.bus import whole_plane

        if len(sends) != 1:
            raise ValueError("null_model: one send, the field its statistics are read from "
                             "(right-click the layer, Edit sends…)")
        send = sends[0]
        label = str(send.get("label") or send.get("path") or f"layer {send.get('layer')}")
        values, dx, dy = whole_plane(send)
        x, y = np.asarray(field.x_axis, dtype=np.float64), np.asarray(field.y_axis, dtype=np.float64)
        tdx = abs(float(x[1] - x[0])) if x.size > 1 else 1.0
        tdy = abs(float(y[1] - y[0])) if y.size > 1 else 1.0
        if abs(abs(dx) - tdx) > 1e-6 * max(tdx, 1e-12) or abs(abs(dy) - tdy) > 1e-6 * max(tdy, 1e-12):
            raise ValueError(f"null_model: {label}: pixel step ({abs(dx):g}, {abs(dy):g}) is not this field's "
                             f"({tdx:g}, {tdy:g}); the lags are counted in pixels")
        if not np.isfinite(values).all():
            raise ValueError(f"null_model: {label} holds invalid pixels; fill them or send a field without them")
        return values, {"label": label, "shape": [int(n) for n in values.shape], "send": dict(send)}

    def compute(self, field, params: dict, *, progress=None):
        from dynamix.core import npoint, reconstruction as rc
        from dynamix.core.bus import parse_sends

        if isinstance(field, dict):
            raise ValueError("null_model runs on the FIELD, before the analysing transform -- drag it "
                             "ahead of the analyzer in the chain")
        host = np.asarray(field.values)
        if host.ndim != 2:
            raise ValueError("null_model: a single-band field (select the band first)")
        shape = host.shape
        sends = parse_sends(params.get("_sends"))
        if sends:                                            # the statistics' field; the host fixes the size
            values, target = self._sent(field, sends)
        else:
            values, target = host.astype(np.float64), None
            if not np.isfinite(values).all():
                raise ValueError("null_model: the field holds invalid pixels; fill them or run on a region without them")
        method, seed = str(params["method"]), int(params["seed"])
        stamp = {"method": method, "seed": seed, **({"target": target} if target else {})}
        if method == "phase_randomized":
            if values.shape != shape:
                raise ValueError(f"null_model: Randomized phases keeps a field's own spectrum, so the sent field "
                                 f"must have the size of this field ({shape[0]} × {shape[1]} px, not "
                                 f"{values.shape[0]} × {values.shape[1]})")
            out = rc.phase_randomized(values, seed=seed)
        else:
            npoint.validate_labels(values)
            ind = values == int(params["phase"])
            phi = float(ind.mean())
            if not 0.0 < phi < 1.0:
                raise ValueError(f"null_model: phase {int(params['phase'])} covers {phi:.0%} of the field")
            r_max = int(min(int(params["r_max"]), min(values.shape) // 2 - 1, min(shape) // 2 - 1))
            stamp.update(phase=int(params["phase"]), phi=phi, r_max=r_max)
            if method == "gaussian_cut":
                iso = npoint.radial_cuts(npoint.s2_lag_map(ind, np.ones(ind.shape, bool), periodic=True), r_max)["iso"]
                made = rc.gaussian_level_cut(iso, phi, shape, seed=seed)
                stamp["clipped"] = made["clipped"]
            else:
                lineal = method == "anneal_s2_lineal"
                goal = rc.targets(ind, r_max, r_max if lineal else 0)
                made = rc.anneal(goal["s2"], goal["phi"], shape, target_lineal=goal.get("lineal"),
                                 sweeps=float(params["sweeps"]), seed=seed)
                stamp.update(energy=made["energy"], acceptance=made["acceptance"], sweeps=float(params["sweeps"]))
            got = rc.directional_s2(made["image"], r_max)
            want = rc.directional_s2(ind, r_max)
            stamp["s2_miss"] = float(max(np.abs(got[k] - 0.5 * (want["x"] + want["y"])).max() for k in "xy"))
            out = made["image"].astype(np.float64)       # the marked phase 1, the rest 0
        keyed = {p.name: params.get(p.name) for p in self.params if p.name != "_sends" or sends}
        tag = hashlib.sha1(json.dumps(keyed, sort_keys=True, default=str).encode()).hexdigest()[:8]
        prov = {**(getattr(field, "provenance", None) or {}), "null_model": stamp}
        return dataclasses.replace(field, values=out, name=f"{field.name}+null{tag}", provenance=prov)

    def reading(self, result, params: dict) -> str:
        stamp = (getattr(result, "provenance", None) or {}).get("null_model") if result is not None else None
        if not stamp:
            return ""
        source = stamp.get("target")
        of = f" · statistics of {source['label']} ({source['shape'][0]} × {source['shape'][1]} px)" if source else ""
        if stamp["method"] == "phase_randomized":
            return "phases randomized: the autocovariance kept" + of
        text = f"{dict(zip(_METHODS, _LABELS))[stamp['method']]} · φ {stamp['phi']:.3f} · S₂ within {stamp['s2_miss']:.4f} to {stamp['r_max']} px"
        if "energy" in stamp:
            text += f" · energy {stamp['energy']:.2e}"
        if "clipped" in stamp:
            text += f" · {stamp['clipped']:.1%} of the spectrum clipped"
        return text + of

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key as _k
        from dynamix.model.device import keyed_params

        return _k(self.name, source_id, keyed_params(self, params))
