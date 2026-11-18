# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Finite difference: a field stage that hands the next step an increment, gradient or
Laplacian field.

The stencils and boundaries are :mod:`dynamix.core.finite_difference`'s. A stack is differenced
band by band. The produced field keeps the source's provenance and adds the stencil under
``finite_difference``; its name keys on the five params, so a stage cache never hands one
stencil's run to another.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

from dynamix.core.finite_difference import difference, order_of
from dynamix.model.contracts import FIELD, RECEIVED, STACK
from dynamix.model.param import Param, ParamKind


class FiniteDifference:
    """The finite difference of the field at a lag, ahead of the analysing transform."""

    name = "finite_difference"
    capabilities = frozenset({"FieldStage", "RegionAware"})
    label = "Finite difference"
    families = ("Data preparation",)
    consumes = ((FIELD,), (STACK,))
    #: Input-preserving: a differenced field stays a field, a differenced stack a stack.
    produces = (RECEIVED,)
    field_stage = True

    params = (
        Param("lag", ParamKind.INT, default=1, min=1, max=256, soft_min=1, soft_max=32,
              label="Lag (px)"),
        Param("direction", ParamKind.CHOICE, default="x",
              choices=("x", "y", "magnitude", "angle", "laplacian"),
              choice_labels=("x", "y", "magnitude", "angle", "Laplacian"), label="Direction"),
        Param("scheme", ParamKind.CHOICE, default="central",
              choices=("central", "forward", "backward"), label="Scheme"),
        Param("order", ParamKind.CHOICE, default="1", choices=("1", "2"), label="Order",
              active_when=("direction", ("x", "y", "magnitude"))),
        Param("boundary", ParamKind.CHOICE, default="aperiodic",
              choices=("aperiodic", "periodic", "reflect"), label="Boundary"),
    )

    def roi_margin(self, params: dict) -> int:
        """The stencil's reach: ``order`` lags for the one-sided stencils, which the central
        ones stay inside."""
        return int(params["lag"]) * order_of(params["direction"], params["order"])

    def compute(self, field, params: dict, *, progress=None):
        if isinstance(field, dict):
            raise ValueError("finite_difference runs on the FIELD, before the analysing "
                             "transform -- drag it ahead of the analyzer in the chain")
        stamp = {"lag": int(params["lag"]), "direction": str(params["direction"]),
                 "scheme": str(params["scheme"]),
                 "order": order_of(str(params["direction"]), params["order"]),
                 "boundary": str(params["boundary"])}
        values = np.asarray(field.values, dtype=np.float64)
        if values.ndim == 3:
            out = np.stack([difference(values[..., k], **stamp) for k in range(values.shape[2])],
                           axis=-1)
        else:
            out = difference(values, **stamp)
        tag = hashlib.sha1(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:8]
        prov = {**(getattr(field, "provenance", None) or {}), "finite_difference": stamp}
        return dataclasses.replace(field, values=out, name=f"{field.name}+diff{tag}",
                                   provenance=prov)

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key as _k

        return _k(self.name, source_id, params)
