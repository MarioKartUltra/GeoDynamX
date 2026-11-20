# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Wavelet leaders: the regularity of a band read three ways on the dyadic pyramid.

The leaders, p-leaders and (θ, ω)-leaders of :mod:`dynamix.core.leaders` on the critically
sampled pyramid of :mod:`dynamix.core.dwt` (each level half the resolution of the last), in one
pass: a local exponent per cell painted on the native grid as the h-map, the per-level quantities
on the Scale slider, and the quantities over their valid cells as per-level sample sets (the
``Samples`` contract) for the tools that fit them with their own moment orders and scale ranges.
Nothing is fitted here. Each method's admissibility on the data at hand is stamped (h_min > 0 for
the leaders, η(p) > 0 for the p-leaders, nothing for the (θ, ω)-leaders) with the
coefficient lift η that would clear it. ``method`` chooses which of the three the
h-map shows; switching it recomputes nothing.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from dynamix.core import dwt, leaders
from dynamix.devices.holder_map import field_values_2d
from dynamix.devices.wtmm import filled_block, filled_origin
from dynamix.model.contracts import FIELD, HMAP, SAMPLES
from dynamix.model.device import Output, defaults_for, keyed_params
from dynamix.model.param import Param, ParamKind
from dynamix.model.origin import FIRST_PARTY

__all__ = ["WaveletLeaders"]

#: Lazy output name -> the quantity it paints.
_OUTPUT_OF = {"leader": "leaders", "p_leader": "p-leaders", "wse": "wse", "oscillation": "oscillation"}
_METHOD_LABEL = {"leaders": "leaders", "p-leaders": "p-leaders", "wse": "WSE leaders"}


class WaveletLeaders:
    """Leaders, p-leaders and (θ, ω)-leaders of a band, with the h-map and the sample sets."""

    provenance_precision = "float64"

    @staticmethod
    def provenance_outcome(result, params):
        from dynamix.engine.execution import resolved_outcome
        return resolved_outcome(result, params)

    provenance_libraries = (('pywt', 'PyWavelets'),)

    name = "wavelet_leaders"
    label = "Wavelet leaders"
    origin = dataclasses.replace(FIRST_PARTY, citation="Jaffard, Lashermes & Abry (2006), Wavelet "
                                 "Analysis and Applications, Birkhäuser, 201–246; p-leaders: "
                                 "Jaffard et al. (2016), Leonarduzzi et al. (2017); (θ, "
                                 "ω)-leaders: Dumeur et al. (2025); GMWLP histogram: Cardo & "
                                 "Corvalán (2009), Fractals")
    families = ("Regularity",)
    #: A knob change marks the layer pending until Run: the three quantities are chosen before a
    #: run, the WSE costing about as much as the transform.
    waits_for_run = True
    #: Region results retain the processing window's cell pyramids and their ROI placement.
    region_outputs_from_result = True
    #: The boxes a chain saved before them reopens with: it computed all three.
    params_added_later = {"with_leaders": True, "with_p_leaders": True, "with_wse": True}
    role = "primary"                    # a drop on a layer forks a sibling over the same field
    consumes = ((FIELD,),)
    produces = (HMAP, SAMPLES)
    capabilities = frozenset({"SelfReporting", "RegionAware", "Viewable", "OutputProducer",
                              "StripExtras"})
    params = (
        Param("wavelet", ParamKind.CHOICE, default="sym4", choices=dwt.BANKS, label="Wavelet"),
        # How the field is continued to the pyramid's working image: auto reads a Periodic
        # extension's stamp and runs periodic, with no border lost; else the mirror.
        Param("edge", ParamKind.CHOICE, default="auto",
              choices=("auto", "mirror", "reflect", "periodic", "edge_pad", "zero_pad"),
              choice_labels=("auto", "mirror", "reflect", "periodic", "edge-value padding", "zero padding"),
              label="Edge"),
        Param("scale_min", ParamKind.INT, default=4, min=2, max=512, soft_min=2, soft_max=16,
              units="px", label="Finest fitted cell", dyadic=True),
        Param("scale_max", ParamKind.INT, default=64, min=4, max=1024, soft_min=16, soft_max=128,
              units="px", label="Coarsest fitted cell", dyadic=True),
        Param("gamma", ParamKind.FLOAT, default=0.0, min=-2.0, max=4.0, soft_min=0.0, soft_max=2.0,
              label="Coefficient lift η"),
        Param("dither", ParamKind.BOOL, default=False, label="Dither"),
        Param("with_leaders", ParamKind.BOOL, default=True, label="Leaders"),
        Param("with_p_leaders", ParamKind.BOOL, default=True, label="p-leaders"),
        Param("with_wse", ParamKind.BOOL, default=False, label="WSE leaders"),
        Param("spin", ParamKind.INT, default=1, min=1, max=4, soft_max=4, label="Cycle spin (grids per axis)"),
        Param("p", ParamKind.FLOAT, default=2.0, min=0.25, max=16.0, soft_min=0.5, soft_max=4.0,
              label="p"),
        Param("wse_rule", ParamKind.CHOICE, default="dumeur", choices=("dumeur", "fixed"),
              choice_labels=("resolution-indexed (Dumeur)", "fixed depth and width"), label="Window"),
        Param("wse_beta", ParamKind.FLOAT, default=0.25, min=0.05, max=0.95, soft_min=0.1, soft_max=0.5,
              label="θ exponent β", active_when=("wse_rule", ("dumeur",))),
        Param("wse_depth", ParamKind.INT, default=1, min=0, max=4, label="Depth (octaves)",
              active_when=("wse_rule", ("fixed",))),
        Param("wse_width", ParamKind.FLOAT, default=1.0, min=0.0, max=8.0, soft_min=0.0, soft_max=3.0,
              label="Half-width (cells)", active_when=("wse_rule", ("fixed",))),
        # View-only: what the h-map shows, and the raster drawn.
        Param("method", ParamKind.CHOICE, default="leaders", choices=tuple(leaders.METHODS),
              choice_labels=tuple(_METHOD_LABEL[m] for m in leaders.METHODS), label="Method", view=True),
        Param("show", ParamKind.CHOICE, default="h_map",
              choices=("h_map", "leader", "p_leader", "wse", "oscillation"),
              choice_labels=("h-map", "log2 leader", "log2 p-leader", "log2 WSE leader",
                             "oscillation ratio"),
              label="Show", view=True),
    )
    outputs = (
        Output("leader", "raster", lazy=True, label="log2 leader", per_level=True),
        Output("p_leader", "raster", lazy=True, label="log2 p-leader", per_level=True),
        Output("wse", "raster", lazy=True, label="log2 WSE leader", per_level=True),
        Output("oscillation", "raster", lazy=True, label="oscillation ratio", per_level=True),
    )
    param_groups = {
        "PYRAMID": ("wavelet", "edge", "scale_min", "scale_max", "gamma", "dither"),
        "P-LEADERS": ("p",),
        "WSE": ("wse_rule", "wse_beta", "wse_depth", "wse_width"),
    }

    # ------------------------------------------------------------------------------ the knobs

    @staticmethod
    def _levels(params: dict) -> tuple:
        """``(j_min, J)``: the finest and coarsest fitted levels, both powers of two."""
        out = []
        for key in ("scale_min", "scale_max"):
            v = int(params[key])
            if v < 2 or v & (v - 1):
                raise ValueError(f"wavelet_leaders: {key} {v} px is not a power of two")
            out.append(int(round(math.log2(v))))
        return tuple(out)

    @staticmethod
    def _edge(field, params: dict) -> str:
        """The continuation used: ``auto`` is periodic on a Periodic extension's output (its
        ``edges.filled`` stamp), the mirror otherwise."""
        asked = params.get("edge", "auto")
        if asked != "auto":
            return asked
        return "periodic" if filled_block(field) is not None else "mirror"

    @staticmethod
    def _methods(params: dict) -> tuple:
        """The quantities the boxes tick, in :data:`leaders.METHODS`' order."""
        ticked = {"leaders": params.get("with_leaders", True), "p-leaders": params.get("with_p_leaders", True),
                  "wse": params.get("with_wse", True)}
        return tuple(m for m in leaders.METHODS if ticked[m])

    def output_refusal(self, name: str, params: dict) -> "str | None":
        """Why the per-level output ``name`` cannot be shown with these boxes, or None."""
        need = {"leader": ("leaders",), "p_leader": ("p-leaders",), "wse": ("wse",),
                "oscillation": ("leaders", "wse")}.get(name, ())
        missing = [m for m in need if m not in self._methods(params)]
        if not missing:
            return None
        return "tick " + " and ".join(_METHOD_LABEL[m] for m in missing) + " and Run"

    def check(self, params: dict) -> None:
        if not self._methods(params):
            raise ValueError("wavelet_leaders: tick at least one of Leaders, p-leaders and WSE leaders")
        j_min, J = self._levels(params)
        if J - j_min < 2:
            raise ValueError(f"wavelet_leaders: at least three fitted levels: scale_min {params['scale_min']} "
                             f"px to scale_max {params['scale_max']} px spans {J - j_min + 1}")

    def roi_margin(self, params: dict, field=None) -> int:
        """What an ROI must read beyond its window, plus one coarsest cell for the partial cell its
        grid may start with when it keeps the file's cells: the leaders' bank border in coarsest
        cells, or more for the WSE, whose level j reaches its own (θ, ω) width beyond the bank's
        border less one, a reach that grows with the file's resolution index (``field``'s
        dimensions; the field's own size when it carries none)."""
        J = int(round(math.log2(int(params["scale_max"]))))
        e = dwt.border_cells(params["wavelet"])
        leaders_px = e * 2 ** J
        side = self.resolution_side(field) if field is not None else None
        if side is None and field is not None and getattr(field, "values", None) is not None:
            side = float(min(np.shape(field.values)[:2]))
        schedule = leaders.wse_schedule(J, rule=params["wse_rule"], depth=int(params["wse_depth"]),
                                        width=float(params["wse_width"]), beta=float(params["wse_beta"]),
                                        log2_n=math.log2(side) if side else 16.0)
        wse_px = max((max(e - 1, 0) + max(math.ceil(w) for _, w in level)) * 2 ** j
                     for j, level in enumerate(schedule, 1)) if params.get("with_wse", True) else 0
        return max(leaders_px, wse_px) + 2 ** J

    @staticmethod
    def resolution_side(field):
        """The N of the WSE's resolution index for a region of a larger file: the file's smaller
        side, from the provenance a processing window carries; None for a field that is its own
        dataset (its own size) or a reduced display picture."""
        prov = getattr(field, "provenance", None) or {}
        if not prov.get("window") or not prov.get("full_dims") or int(prov.get("display_stride", 1) or 1) > 1:
            return None
        return float(min(int(n) for n in prov["full_dims"]))

    @staticmethod
    def grid_anchor(field, scale_max: int):
        """Where the coarsest cell's boundary falls on this field's pixels, so a region keeps the
        whole field's cells: the field's centred phase shifted by the region's origin in it, from
        the provenance a processing window carries; None for a field that is the whole file."""
        prov = getattr(field, "provenance", None) or {}
        win, full = prov.get("window"), prov.get("full_dims")
        if not win or not full:
            return None
        cell = int(scale_max)
        return tuple(((int(n) % cell) // 2 - int(off)) % cell
                     for n, off in zip(full, (win.get("row_off", 0), win.get("col_off", 0))))

    def derived_reading(self, name: str, value, field, params: dict | None = None) -> str | None:
        """The fitted cells in the field's units beside ``scale_min`` and ``scale_max``; beside
        ``edge``, what ``auto`` resolves to and how much real data a region reads around itself
        before the continuation applies (:meth:`roi_margin`)."""
        if name == "wse_beta":
            return f"θ(j) = j + j^{float(value):g}; ω(j′) = j′ · resolution index j"
        if name == "edge":
            if field is None:
                return None
            used = self._edge(field, dict(params or {}, edge=value))
            head = (f"→ {used}" + (" (Periodic extension output)" if used == "periodic" else "")
                    if value == "auto" else "")
            if used == "periodic":
                # The working image is the field wrapped to a multiple of 2^J: a size that is not
                # one leaves a seam at the wrap, a border again.
                J = self._levels(params or {})[1] if params else None
                shape = tuple(int(n) for n in np.shape(getattr(field, "values", ()))[:2])
                if J is not None and shape and any(n % 2 ** J for n in shape):
                    seam = f"{shape[0]} × {shape[1]} px is no multiple of {2 ** J}: the wrap is a seam, bordered"
                    return f"{head} · {seam}" if head else seam
                return head or None
            full = {**defaults_for(self), **dict(params or {})}
            halo = f"a region reads {self.roi_margin(full, field=field)} px of real data around it first"
            return f"{head} at the data's edge · {halo}" if head else None
        if name not in ("scale_min", "scale_max"):
            return None
        from dynamix.core.units import px_to_metres

        px, unit = px_to_metres(field)
        if px is None or unit == "px":
            return None
        return f"{int(value)} px ≈ {int(value) * px:.3g} {unit}"

    footprint_knobs = frozenset({'wavelet', 'edge', 'scale_min', 'scale_max', 'with_wse',
                                  'wse_rule', 'wse_depth', 'wse_width', 'wse_beta', 'spin'})

    def footprint(self, field, params, level, stride=1):
        """The working grid, edge exclusions and representative cell without a transform."""
        shape = tuple(int(n) for n in np.shape(field.values)[:2])
        return self._footprint(field, params, level, stride, shape, (0, 0), 0,
                               self.grid_anchor(field, int(params['scale_max'])),
                               self._edge(field, params), self.resolution_side(field))

    def roi_footprint(self, field, params, rect, level, stride=1):
        """The region's full processing window, sampled through the file's reflected edge."""
        from types import SimpleNamespace
        from dynamix.roi.picture import display_stride
        prov = getattr(field, 'provenance', None) or {}
        win = prov.get('window') or {}
        wr, wc = int(win.get('row_off',0)), int(win.get('col_off',0))
        k = display_stride(field)
        full = tuple(int(n) for n in prov.get('full_dims',
                            (np.shape(field.values)[0]*k, np.shape(field.values)[1]*k)))
        r,c,h,w = (int(v) for v in rect)
        proxy = SimpleNamespace(provenance={'full_dims':full,
                            'window':{'row_off':wr+r,'col_off':wc+c}}, values=field.values)
        margin = self.roi_margin(params, proxy)
        proxy.provenance['window'] = {'row_off':wr+r-margin,'col_off':wc+c-margin}
        return self._footprint(field, params, level, stride, (h+2*margin,w+2*margin),
                               (r,c), margin, self.grid_anchor(proxy,int(params['scale_max'])),
                               'mirror', min(full))

    def _footprint(self, field, params, level, stride, shape, origin, margin, anchor, edge, side):
        from dynamix.roi.picture import display_stride
        J = self._levels(params)[1]
        j = min(max(int(level) + 1, 1), J)
        step = 2 ** j
        phase, pad, work = leaders.grid_layout(shape, J, edge=edge, anchor=anchor)
        r, c = origin
        processing_origin = (r-margin, c-margin)
        y0, x0 = processing_origin
        h, w = shape
        roi_shape = (h-2*margin, w-2*margin)
        s = max(1,int(stride)) * display_stride(field)
        values = np.asarray(field.values)
        values = values[...,0] if values.ndim==3 else values
        prov = getattr(field,'provenance',None) or {}
        win = prov.get('window') or {}
        wr,wc = int(win.get('row_off',0)),int(win.get('col_off',0))
        k = display_stride(field)
        full = tuple(int(n) for n in prov.get('full_dims', (values.shape[0]*k,values.shape[1]*k)))

        def reflect(indices,n):
            if n<=1:return np.zeros_like(indices)
            indices=np.mod(indices,2*(n-1))
            return np.where(indices<n,indices,2*(n-1)-indices)

        def sampled_axis(axis):
            if margin:
                # ROI continuation is the runner's reflect rule, independent of DWT edge mode.
                source=reflect(processing_origin[axis]+(wr,wc)[axis]+np.arange(0,shape[axis],s),full[axis])
            else:
                indices=leaders._extend(np.arange(shape[axis]),(work[axis],),edge,(pad[axis],))[::s]
                source=indices + (wr,wc)[axis]
            local=np.floor_divide(source-(wr,wc)[axis],k).astype(int)
            available=(local>=0)&(local<values.shape[axis])
            if not margin and edge=='zero_pad':
                support=leaders._extend(np.ones(shape[axis]),(work[axis],),edge,(pad[axis],))[::s]>0
            else:
                support=np.ones(local.shape,bool)
            return np.clip(local,0,values.shape[axis]-1),available,support

        rows,rok,rsupport=sampled_axis(0)
        cols,cok,csupport=sampled_axis(1)
        padded=np.asarray(values[np.ix_(rows,cols)],float)
        padded=np.where(rsupport[:,None]&csupport[None,:],padded,0.)
        padded=np.where(rok[:,None]&cok[None,:],padded,np.nan)
        border=dwt.border_cells(params['wavelet'])
        e=0 if edge=='periodic' else border
        seam=border if edge=='periodic' and tuple(work)!=tuple(shape) else 0
        schedule=leaders.wse_schedule(J,rule=params['wse_rule'],depth=int(params['wse_depth']),
                    width=float(params['wse_width']),beta=float(params['wse_beta']),
                    log2_n=math.log2(side or min(shape)))
        reach=max(math.ceil(width) for _,width in schedule[j-1])
        wse_margin=max(e-1,0)+reach if e or seam else 0
        block=filled_block(field) if not margin else None
        data_origin=filled_origin(field) if not margin else (0,0)
        block=tuple(block or shape)

        def bounds(cells,wrap):
            intervals=[]
            for n,p,o,b,W in zip(shape,pad,data_origin,block,work):
                lo=max(math.ceil((p+o)/step)+cells,wrap)
                hi=min((p+o+b)//step-cells,W//step-wrap)
                intervals.append((lo*step-p, max(lo,hi)*step-p))
            return (y0+intervals[0][0],x0+intervals[1][0],
                    intervals[0][1]-intervals[0][0],intervals[1][1]-intervals[1][0])

        outer=(y0,x0,h,w)
        exclusions=[{'kind':'leaders','outer':outer,'inner':bounds(e,seam)}]
        if params.get('with_wse',True):
            exclusions.append({'kind':'WSE','outer':outer,
                               'inner':bounds(wse_margin,max(seam-1,0)+reach if seam else 0)})
        centre=tuple((math.floor((margin+n/2+p)/step)+.5)*step-p+o
                     for n,p,o in zip(roi_shape,pad,processing_origin))
        support=(len(dwt.wavelet(params['wavelet']).dec_lo)-1)*step
        return {'shape':roi_shape,'origin':origin,'shown':margin if margin else max(work),
                'pad':margin if margin else pad,'padded':padded,'stride':s,
                'offset':-margin if margin else -pad[0], 'padded_origin':
                    processing_origin if margin else (y0-pad[0],x0-pad[1]),
                'border':0,'band':'edge exclusion','edge':edge,
                'outline':outer if margin else (y0-pad[0],x0-pad[1],*work),
                'grid':{'cell':step,'pad':pad,'phase':phase,'origin':processing_origin,
                        'shape':shape,'remainder':tuple(n % (2**J) for n in shape)},
                'exclusions':exclusions,
                'cell':{'centre':centre,'size':step,'three_lambda':3*step,'atom':support,
                        'wse':(2*reach+1)*step if params.get('with_wse',True) else None},
                'legend':(f'{step} px cells · {params.get("spin",1)**2} shifted grid(s) · edge exclusion\n'
                          f'Cell {step} px · 3λ {3*step} px · wavelet support {support} px'
                          + (f' · WSE {(2*reach+1)*step} px' if params.get('with_wse',True) else '')),
                'reflected_support':bool(margin and (y0<0 or x0<0 or y0+h>full[0] or x0+w>full[1]))}

    def wavelet_profile(self, params: dict, scale_px: float, level: int):
        """The bank's wavelet at the level whose cell is ``scale_px`` (the wavelet scale bar)."""
        from dynamix.core.wavelet_profiles import dwt_profile

        return dwt_profile(params["wavelet"], int(round(math.log2(float(scale_px)))))

    # ------------------------------------------------------------------------------- compute

    def _fits(self, shape, params: dict, edge: str) -> tuple:
        """Whether every fitted level keeps at least 16 cells inside the border (4 × 4), the
        border (none on a torus), and the largest ``scale_max`` whose three coarsest levels all
        do (0 when none)."""
        j_min, J = self._levels(params)
        e = 0 if edge == "periodic" else dwt.border_cells(params["wavelet"])
        side = min(int(n) for n in shape)
        fits = all(side // 2 ** j - 2 * e >= 4 for j in range(j_min, J + 1))
        largest = max((2 ** j for j in range(3, 12) if side // 2 ** j - 2 * e >= 4), default=0)
        return fits, largest, e

    def knob_warnings(self, field, params: dict) -> dict:
        """The strip's ⚠ on the coarsest cell when a fitted level would keep fewer than 16 cells
        inside the bank's border on this field; nothing before a field is loaded."""
        values = getattr(field, "values", None)
        if values is None or np.ndim(values) < 2 or not params:
            return {}
        try:
            self.check(params)
        except ValueError:
            return {}
        fits, largest, e = self._fits(filled_block(field) or np.shape(values)[:2], params, self._edge(field, params))
        if fits:
            return {}
        where = (f"levels above {largest} px keep fewer than 16 cells inside {params['wavelet']}'s border of "
                 f"{e} cells on this field; their moments are thin or empty" if largest else
                 f"no level keeps 16 cells inside {params['wavelet']}'s border of {e} cells on this field")
        return {"scale_max": where}

    def compute_roi(self, window, core, params: dict, *, info=None, progress=None) -> dict:
        """An ROI run: the pyramid on the processing window, whose halo carries each level's
        support, and every statistic (sample sets, structure table, admissibility) over the cells
        wholly inside the ROI ``core`` (Jaffard, Lashermes and Abry 2006, Def. 14 sums over the
        analysed set). Maps and rasters keep the window, which the runner crops."""
        from dynamix.roi.runner import crop_result_to_roi

        r, c, h, w = (int(v) for v in core)
        full = self.compute(window, params, progress=progress, region=((r, c), (h, w)))
        res = crop_result_to_roi(full, r, h, w, np.asarray(window.values).shape[:2])
        res["_shape"] = (h, w)
        return res

    def compute(self, field, params: dict, *, progress=None, region=None) -> dict:
        vals = field_values_2d(field, self.name)
        self.check(params)
        edge = self._edge(field, params)
        block, origin = filled_block(field), filled_origin(field)
        _fits, _largest, e = self._fits(block or vals.shape, params, edge)
        if params["dither"]:
            from dynamix.core.mz_edges import _dithered, measure_lsb

            vals = _dithered(vals, measure_lsb(vals))
        tick = (lambda frac: progress("wavelet leaders", frac)) if progress is not None else None
        kw = dict(wavelet=params["wavelet"], scale_min=int(params["scale_min"]),
                  scale_max=int(params["scale_max"]), gamma=float(params["gamma"]), p=float(params["p"]),
                  wse_rule=params["wse_rule"], wse_depth=int(params["wse_depth"]),
                  wse_width=float(params["wse_width"]), wse_beta=float(params["wse_beta"]),
                  edge=edge, origin=origin, block=block, resolution_side=self.resolution_side(field),
                  methods=self._methods(params), region=region)
        run = leaders.run_leaders(vals, **kw, anchor=self.grid_anchor(field, int(params["scale_max"])), progress=tick)
        j_min, J = run["j_min"], run["levels"]
        computed = self._methods(params)
        first = computed[0]
        warnings = []
        truncated = [j for j, flag in enumerate(run["wse_truncated"], 1) if flag and j >= j_min]
        if truncated and "wse" in computed:
            warnings.append(f"WSE finer-scale neighborhoods truncated at levels {truncated}; compare a coarser fit range")
        adm = run["admissibility"]
        for m in computed:
            if not adm[m]["admissible"]:
                warnings.append(f"{_METHOD_LABEL[m]} inadmissible on this field (h_min "
                                f"{adm['h_min']['integrated']:.2f}, η({params['p']:g}) "
                                f"{adm['eta']['integrated']:.2f}); a lift η ≥ {adm[m]['suggested_gamma']:g} would clear it")
        rows, cols = block or vals.shape
        # The pyramid reaches every level; a fitted level that keeps fewer than 16 cells inside
        # the border is thin and one with none carries no statistics: warnings, never a refusal.
        for j in range(j_min, J + 1):
            n_j = int(run["valid_cells"][first][j - 1])
            if n_j == 0:
                warnings.append(f"level {j} ({2 ** j} px): no cells inside {params['wavelet']}'s border of {e} "
                                "cells; the level carries no statistics")
            elif n_j < 16:
                warnings.append(f"level {j} ({2 ** j} px): {n_j} cells inside the border, fewer than 16; "
                                "its moments are thin")
        for j in range(j_min, J + 1):
            inside = (rows // 2 ** j - 2 * e) * (cols // 2 ** j - 2 * e)
            if inside > 0 and run["valid_cells"][first][j - 1] < inside / 2:
                warnings.append(f"level {j} ({2 ** j} px): more than half its cells touch non-finite pixels")
            if run["zero_cells"][j - 1] > 0.01 * max(run["valid_cells"][first][j - 1], 1):
                warnings.append(f"level {j} ({2 ** j} px): {run['zero_cells'][j - 1]} leaders are exactly zero "
                                "(quantised data); the dither knob perturbs by half a least significant bit")
                break
        # The pointwise exponents in the original frame: the lift η raises every coefficient by 2^{ηj},
        # so every local exponent by η.
        lift = float(params["gamma"])
        h_cells = {m: ((h - lift).astype(np.float32), r2.astype(np.float32), n.astype(np.float32))
                   for m, (h, r2, n) in run["local"].items()}
        quantity = {m: [np.asarray(a, dtype=np.float32) for a in run["quantity"][m]] for m in computed}
        if run["oscillation"] is not None:
            quantity["oscillation"] = [np.asarray(a, dtype=np.float32) for a in run["oscillation"]]
        mods = [np.asarray(a, dtype=np.float32) for a in run["coefficients"]]
        valid = {m: list(run["valid"][m]) for m in computed + ("coefficients",)}
        if "oscillation" in quantity:
            valid["oscillation"] = [a & b for a, b in zip(valid["leaders"], valid["wse"])]
        method = params["method"] if params["method"] in computed else first
        if method != params["method"]:
            warnings.append(f"{_METHOD_LABEL[params['method']]} not computed: the h-map shows "
                            f"{_METHOD_LABEL[method]}; tick its box and Run")
        h_map, r2_map, levels_map = self._paint(h_cells[method], j_min, vals.shape, run["pad"])
        used = levels_map[np.isfinite(levels_map)]
        record = {
            "method": self.name, "wavelet": params["wavelet"],
            "levels": {"j_min": j_min, "J": J,
                       "used": {"min": int(used.min()), "max": int(used.max())} if used.size else None},
            "grid": {"cell": 2 ** J, "phase": [int(v) for v in run["phase"]], "pad": [int(v) for v in run["pad"]]},
            "edge": {"asked": params["edge"], "used": edge, "border_cells": e,
                     "block": list(block) if block else None, "origin": list(origin)},
            "seam": bool(run["seam"]),
            "gamma": float(params["gamma"]), "p": float(params["p"]), "dither": bool(params["dither"]),
            "wse": {"rule": params["wse_rule"], "beta": float(params["wse_beta"]),
                    "schedule": [[list(pair) for pair in lev] for lev in run["wse_schedule"]],
                    "truncated_levels": truncated,
                    "decimation": run["samples"]["sets"].get("wse", {}).get("decimation", []),
                    "normalization": run["samples"]["sets"].get("wse", {}).get("normalization", "dense fixed window")},
            "computed": list(computed),
            "border_cells": run["border_cells"],
            "registration": [{"level": j, "band": band, "shift": list(v[:2]) if band != "detail" else [v[0]],
                              "residual_px": list(v[2:]) if band != "detail" else [v[1]]}
                             for (j, band), v in run["registration"].items()],
            "valid_cells": run["valid_cells"], "zero_cells": run["zero_cells"],
            "admissibility": adm, "warnings": warnings,
        }
        samples = leaders.sample_sets(quantity, mods, valid, run["scales"], run["data_shape"],
                                      wse_schedule=run["wse_schedule"] if params["wse_rule"] == "dumeur" else None,
                                      region=run["work_region"])
        spun_maps = None
        if int(params["spin"]) > 1:
            samples, spun_maps, phases = self._spin(vals, params, kw, run, samples, h_cells)
            h_map, r2_map, levels_map = spun_maps[method]
            used = levels_map[np.isfinite(levels_map)]
            record["levels"]["used"] = {"min": int(used.min()), "max": int(used.max())} if used.size else None
            record["spin"] = {"grids": len(phases), "phases": [[int(v) for v in ph] for ph in phases]}
        # The method's set as one structure-function table in the partition schema: the
        # Partition functions window opens on a leaders result like the CWT leaders'.
        hd = leaders.structure_table(samples, method)
        return {
            "h_map": h_map, "r2_map": r2_map, "levels_map": levels_map, "chains": [], "extrema": [],
            "scales": run["scales"], "params": dict(params),
            "samples": samples, "hd_std": hd, "hd_cmax": hd, "hd_kind": "structure",
            "hd_source": f"dyadic {method}",
            "_h_cells": h_cells, "_quantity": quantity, "_valid": valid, "_admissibility": adm,
            "_border_cells": run["border_cells"], "_valid_cells": run["valid_cells"],
            "_dyadic_origin": tuple(int(v) for v in run["phase"]), "_pad": tuple(int(v) for v in run["pad"]),
            "_frame": getattr(field, "frame", None), "_shape": tuple(vals.shape),
            "record": record, "warnings": warnings,
            **({"_spun_maps": spun_maps} if spun_maps is not None else {}),
        }

    def _spin(self, vals, params, kw, run, samples, h_cells):
        """The leaders on s × s phases of the dyadic grid (cycle spinning): the phase steps by
        2^J / s + 1 pixels per axis, so every level's cells shift, the finest included. Every
        phase is a dyadic grid of its own, so the formalism holds on each: the grids' samples are
        pooled (one grid's cell counts and σ's, :func:`leaders.pool_sample_sets`) and each
        method's h-map and R² are averaged pixel by pixel, the levels map keeping the fewest
        levels any grid used there. Returns the pooled samples, the maps per method and the
        phases, the first being ``run``'s own."""
        import warnings as _warnings

        s, cell = int(params["spin"]), 2 ** run["levels"]
        step = cell // s + 1
        base = tuple(int(v) for v in run["phase"])
        phases = [((base[0] + a * step) % cell, (base[1] + b * step) % cell) for a in range(s) for b in range(s)]
        shape = np.shape(vals)
        schedule = run["wse_schedule"] if params["wse_rule"] == "dumeur" else None
        grids = [samples]
        maps = {m: [self._paint(h_cells[m], run["j_min"], shape, run["pad"])] for m in h_cells}
        for phase in phases[1:]:
            r = leaders.run_leaders(vals, **kw, anchor=phase)
            quantity = {m: [np.asarray(a, dtype=np.float32) for a in r["quantity"][m]] for m in r["quantity"]}
            mods = [np.asarray(a, dtype=np.float32) for a in r["coefficients"]]
            valid = {m: list(r["valid"][m]) for m in tuple(r["quantity"]) + ("coefficients",)}
            grids.append(leaders.sample_sets(quantity, mods, valid, r["scales"], r["data_shape"],
                                             wse_schedule=r["wse_schedule"] if schedule is not None else None,
                                             region=r["work_region"]))
            for m in maps:
                h, r2, n = r["local"][m]
                cells = ((np.asarray(h) - float(params["gamma"])).astype(np.float32),
                         np.asarray(r2, dtype=np.float32), np.asarray(n, dtype=np.float32))
                maps[m].append(self._paint(cells, r["j_min"], shape, r["pad"]))
        with np.errstate(all="ignore"), _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)          # a pixel no grid covers stays NaN
            averaged = {m: tuple(f(np.stack([g[i] for g in stack]), axis=0).astype(np.float32)
                                 for i, f in enumerate((np.nanmean, np.nanmean, np.nanmin)))
                        for m, stack in maps.items()}
        return leaders.pool_sample_sets(grids), averaged, phases

    @staticmethod
    def _paint(cells, j_min: int, shape, pad=None) -> tuple:
        """The h-map, its R² and the levels fitted per cell, painted over the cells; the levels
        map is NaN where the h-map is."""
        h, r2, n = cells
        h_map = leaders.paint(h, j_min, shape, pad).astype(np.float32)
        levels = np.where(np.isfinite(h_map), leaders.paint(n, j_min, shape, pad), np.nan).astype(np.float32)
        return h_map, leaders.paint(r2, j_min, shape, pad).astype(np.float32), levels

    @staticmethod
    def _painted(cells, level: int, result: dict) -> np.ndarray:
        """``cells`` of ``level`` painted over the ROI's own pixels: an ROI result's cells were
        computed on its processing window, ``margin`` px wider on every side, so the window is
        painted and the margin cut; a whole-field result's window is the field."""
        h, w = (int(v) for v in result["_shape"])
        m = int((result.get("_roi") or {}).get("margin") or 0)
        pad = result.get("_pad")
        return leaders.paint(cells, level, (h + 2 * m, w + 2 * m), pad)[m:m + h, m:m + w].astype(np.float32)

    def view(self, result: dict, params: dict) -> dict:
        """The h-map of ``method``: the cached result itself for the method it was computed
        with, else a view built once per method and kept with the result, so the shell sees the
        same object for the same choice (the 3-D scene rebuilds on a new one)."""
        if "_h_cells" not in result:
            return result
        method = params.get("method", result["params"].get("method"))
        if method == result["params"].get("method") or method not in result["_h_cells"]:
            return result
        views = result.setdefault("_views", {})
        if method not in views:
            if "_spun_maps" in result:
                h_map, r2_map, levels_map = result["_spun_maps"][method]
            else:
                j_min = int(result["record"]["levels"]["j_min"])
                h_cells, r2_cells, n_cells = result["_h_cells"][method]
                h_map = self._painted(h_cells, j_min, result)
                r2_map = self._painted(r2_cells, j_min, result)
                levels_map = np.where(np.isfinite(h_map), self._painted(n_cells, j_min, result),
                                      np.nan).astype(np.float32)
            # The method's own tables and fitted levels: the Partition functions window and the
            # microcanonical histogram read the method shown.
            hd = leaders.structure_table(result["samples"], method)
            used = levels_map[np.isfinite(levels_map)]
            levels = {**result["record"]["levels"],
                      "used": {"min": int(used.min()), "max": int(used.max())} if used.size else None}
            views[method] = {**result, "h_map": h_map, "r2_map": r2_map, "levels_map": levels_map,
                             "hd_std": hd, "hd_cmax": hd, "hd_source": f"dyadic {method}",
                             "record": {**result["record"], "levels": levels},
                             "params": {**result["params"], "method": method}}
        return views[method]

    def compute_output(self, name: str, values, result: dict, params: dict, *, fetch,
                       progress=None, cancel=None, level=None) -> dict:
        """One quantity at the level shown on its own decimated grid: log2 of the leader,
        p-leader or (θ, ω)-leader, or the oscillation ratio, NaN on the cells the border or
        non-finite pixels exclude, with the placement :func:`~dynamix.engine.resolve.output_raster`
        repeats them by over the layer's pixels (the level, the grid's offset, the ROI's crop of
        the window)."""
        if name not in _OUTPUT_OF:
            raise ValueError(f"{self.name}: no lazy output named {name!r}")
        reason = self.output_refusal(name, params)
        if reason is not None:
            raise ValueError(f"{self.name}: {name} is not computed: {reason}")
        key = _OUTPUT_OF[name]
        J = len(result["_quantity"][key])
        idx = int(np.clip(0 if level is None else int(level), 0, J - 1))
        cells = np.asarray(result["_quantity"][key][idx], dtype=np.float64)
        valid = result["_valid"][key][idx]
        if key != "oscillation":
            with np.errstate(divide="ignore", invalid="ignore"):
                cells = np.where(cells > 0, np.log2(np.where(cells > 0, cells, 1.0)), np.nan)
        cells = np.where(valid, cells, np.nan)
        h, w = (int(v) for v in result["_shape"])
        m = int((result.get("_roi") or {}).get("margin") or 0)
        pad = tuple(int(v) for v in (result.get("_pad") or (0, 0)))
        return {"cells": np.asarray(cells, dtype=np.float32),
                "paint": {"level": idx + 1, "pad": pad, "crop": (m, m, h, w)},
                "diag": {"level": idx, "scale_px": 2.0 ** (idx + 1), "valid_cells": int(np.sum(valid))}}

    # ------------------------------------------------------------------------------- reading

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key as _k

        return _k(self.name, source_id, keyed_params(self, params))

    def reading(self, result: dict, params: dict) -> str:
        """The fitted range, the two regularity verdicts and which methods they admit; the
        frame when η lifted the coefficients. No exponent: the fitting tools read those."""
        if "_admissibility" not in result:
            return "no leaders — run the transform"
        adm, p = result["_admissibility"], float(result["params"]["p"])
        lev = result["record"]["levels"]
        # The verdicts are on the lifted coefficients: with η the lifted values stand beside them.
        lifted = (lambda key: f" (lifted {adm[key]['integrated']:.2f})") if adm["gamma"] else (lambda key: "")
        parts = [f"{2 ** lev['j_min']}–{2 ** lev['J']} px", f"h_min {adm['h_min']['original']:.2f}{lifted('h_min')}",
                 f"η({p:g}) {adm['eta']['original']:.2f}{lifted('eta')}"]
        bad = [(label, adm[m]["suggested_gamma"])
               for m, label in (("leaders", "leaders"), ("p-leaders", f"p = {p:g}")) if not adm[m]["admissible"]]
        if not bad:
            parts.append(f"leaders, p = {p:g} and WSE admissible")
        elif len(bad) == 1:
            parts.append(f"{bad[0][0]} inadmissible, a lift η ≥ {bad[0][1]:g} would clear it")
        else:
            parts.append(f"{bad[0][0]} and {bad[1][0]} inadmissible, a lift η ≥ {max(g for _, g in bad):g} would clear them")
        if adm["gamma"]:
            parts.append(f"lift η = {adm['gamma']:g}, original frame")
        return " · ".join(parts)
