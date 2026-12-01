# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Binarize: any field into a label field of two or more phases, a field stage.

The two-phase medium of Torquato (Random Heterogeneous Materials, 2002, ch. 2) is an indicator
field. This stage makes one from whatever field the chain holds, a raster, a forked Hölder map,
a Fill's or a finite difference's output, at a divide the analyst slides or at the divide the
histogram seeds (:func:`dynamix.core.phases.valley`: the floor between two separated modes, else
the median). More phases split by quantiles or by explicit edges. The output is a field of float32
labels 0 … phases − 1 with NaN where the input was, so the n-point statistics, a mask or a plain
look read it like any other field. As the Fill stage does, the stamp rides on the produced field's
provenance and the raw source moves aside, so no downstream reader reaches past the labels.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

from dynamix.core import phases
from dynamix.model.contracts import FIELD, STACK
from dynamix.model.origin import FIRST_PARTY
from dynamix.model.param import Param, ParamKind

__all__ = ["Binarize"]


def _edges(text: str) -> np.ndarray:
    try:
        vals = [float(t) for t in str(text or "").replace(";", ",").split(",") if t.strip()]
    except ValueError as exc:
        raise ValueError(f"binarize: edges must be numbers separated by commas, got {text!r}") from exc
    return np.sort(np.asarray(vals, dtype=np.float64))


class Binarize:
    """Labels 0 … phases − 1 from the field's values at the divides; the stamp on the field."""

    @staticmethod
    def provenance_outcome(result, params):
        """The divides the labels were cut at and how they were found, from the stamp on the field."""
        stamp = result.provenance["binarize"]
        return {"divides": stamp["divides"], "how": stamp["how"]}

    name = "binarize"
    origin = dataclasses.replace(FIRST_PARTY, citation="Torquato (2002), Random Heterogeneous "
                                 "Materials, ch. 2: the indicator field of a phase")
    label = "Binarize"
    families = ("Data preparation",)
    capabilities = frozenset({"FieldStage", "RegionAware", "SelfReporting"})
    consumes = ((FIELD,), (STACK,))
    produces = (FIELD,)                 # a label field whatever came in: a stack collapses to its band's labels
    field_stage = True

    params = (
        Param("divide_from", ParamKind.CHOICE, default="histogram", choices=("histogram", "slider"),
              label="Divide from"),
        Param("divide", ParamKind.FLOAT, default=0.0, min=-1e12, max=1e12, soft_min=-1.0, soft_max=2.0,
              label="Divide"),
        Param("phases", ParamKind.INT, default=2, min=2, max=8, soft_min=2, soft_max=4, label="Phases"),
        Param("edges", ParamKind.TEXT, default="", label="Edges"),
        Param("high_is_one", ParamKind.BOOL, default=True, label="High values are phase 1"),
        Param("target_band", ParamKind.TEXT, default="", label="Band"),
    )

    def roi_margin(self, params: dict) -> int:
        return 0

    def inactive_params(self, params: dict, sends=None) -> set:
        off = set()
        if int(params.get("phases", 2)) == 2:
            off.add("edges")
        if str(params.get("divide_from", "histogram")) == "histogram" and int(params.get("phases", 2)) == 2:
            off.add("divide")
        return off

    @staticmethod
    def divides_for(values, params: dict) -> tuple:
        """``(divides, how)``: one divide seeded by the histogram or taken from the slider for two
        phases; the quantiles, or the edges typed, for more."""
        k = int(params.get("phases", 2))
        if k == 2:
            if str(params.get("divide_from", "histogram")) == "slider":
                return np.array([float(params.get("divide", 0.0))]), "slider"
            d, how = phases.valley(values)
            return np.array([d]), how
        edges = _edges(params.get("edges", ""))
        if edges.size:
            if edges.size != k - 1:
                raise ValueError(f"binarize: {k} phases need {k - 1} edges, got {edges.size}")
            return edges, "edges"
        return phases.quantile_divides(values, k), "quantiles"

    def compute(self, field, params: dict, *, progress=None):
        if isinstance(field, dict):
            raise ValueError("binarize runs on the FIELD, before the analysing transform -- drag it "
                             "ahead of the analyzer in the chain")
        from dynamix.devices.inpaint import _target_band

        values, band = _target_band(field, params, self.name)
        divides, how = self.divides_for(values, params)
        labels = phases.binarize(values, divides, high_is_one=bool(params.get("high_is_one", True)))
        finite = np.isfinite(labels)
        k = int(params.get("phases", 2))
        fractions = [float(np.mean(labels[finite] == i)) if finite.any() else float("nan") for i in range(k)]
        keyed = {p.name: params.get(p.name) for p in self.params}
        tag = hashlib.sha1(json.dumps(keyed, sort_keys=True, default=str).encode()).hexdigest()[:8]
        v = values[np.isfinite(values)]
        stamp = {"divides": [float(d) for d in divides], "how": how, "phases": k, "fractions": fractions,
                 "high_is_one": bool(params.get("high_is_one", True)), "band": band,
                 "source_range": [float(v.min()), float(v.max())] if v.size else None}
        prov = {**(getattr(field, "provenance", None) or {}), "binarize": stamp}
        for key in ("source", "subdataset"):
            if prov.get(key):
                prov[f"binarize_{key}"] = prov.pop(key)
        return dataclasses.replace(field, values=labels, name=f"{field.name}+binarize{tag}", provenance=prov)

    def sketch(self, field, params: dict, stride: int = 1) -> np.ndarray:
        """The labels a run makes of ``field``, at every ``stride``-th sample: the divides found on
        the whole field as a run finds them. What the window draws while a knob moves."""
        from dynamix.devices.inpaint import _target_band

        values, _band = _target_band(field, params, self.name)
        divides, _how = self.divides_for(values, params)
        return phases.binarize(values[::stride, ::stride], divides,
                               high_is_one=bool(params.get("high_is_one", True)))

    def reading(self, result, params: dict) -> str:
        stamp = (getattr(result, "provenance", None) or {}).get("binarize") if result is not None else None
        if not stamp:
            return ""
        divides = ", ".join(f"{d:.4g}" for d in stamp["divides"])
        fractions = ", ".join(f"{f:.1%}" for f in stamp["fractions"])
        return f"divide {divides} ({stamp['how']}) · phases {fractions}"

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key as _k
        from dynamix.model.device import keyed_params

        return _k(self.name, source_id, keyed_params(self, params))

    def data_hints(self, result, params: dict) -> dict:
        """The slider spans the field's own range and sits at the divide the histogram found, so a
        switch to the slider starts there."""
        stamp = (getattr(result, "provenance", None) or {}).get("binarize") if result is not None else None
        if not stamp or not stamp.get("source_range"):
            return {}
        lo, hi = stamp["source_range"]
        return {"divide": (float(lo), float(hi), float(stamp["divides"][0]))}
