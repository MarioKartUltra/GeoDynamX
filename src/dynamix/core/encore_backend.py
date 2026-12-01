# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""encore as a backend for the n-point statistics: the isotropic NPCF multipoles of a phase.

encore (Philcox, Slepian, Warner and Eisenstein; Philcox et al. 2021, MNRAS 509:2457) estimates the
isotropic N-point correlation functions of a weighted catalog in O(N²) by expanding each primary
particle's neighbour field in spherical harmonics and contracting the multipoles, for N = 2 … 6,
with the disconnected 4PCF terms, in a periodic or a survey (non-periodic) geometry. The author's
fork at :data:`DEFAULT_ROOT` adds a Metal backend. This module turns a label field's phase into
encore's catalog (pixel centres, unit weights, a slab of 10⁻³ px in z since the code's grid needs
a z extent), runs the chosen build from its own directory (it writes ``output/<name>_<N>pcf.txt``
there), and reads the multipoles back. The basis is encore's own, the 3-D isotropic one: on a
planar catalog every separation lies in the plane, so the 2PCF is the plain pair count, the 3PCF
multipoles are the Legendre coefficients of the opening angle, and the higher orders are the 3-D
basis functions evaluated on in-plane configurations. The radial binning and the maximum ℓ are
compile-time in encore (the file headers report them). The non-periodic run gives raw DD counts;
with a random catalog of the same size over the valid pixels the 2PCF is normalised as DD/RR − 1,
and the higher orders stay raw DD multipoles, the edge correction being encore's own D−R workflow,
not run here.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

__all__ = ["DEFAULT_ROOT", "ORDERS", "available", "bin_centres", "find_encore", "npcf", "parse", "run", "write_catalog"]

DEFAULT_ROOT = Path.home() / "projects" / "encore"
ORDERS = (2, 3, 4, 5, 6)
_SLAB = 1e-3                              # the z extent a planar catalog is given, in pixels

#: Rows of ℓ labels before the coefficients in an N-point file (encore's own layout).
_PREFIX = {3: 1, 4: 3, 5: 5, 6: 7}


def find_encore(root=None) -> dict:
    """The fork's binaries under ``root`` (``GDX_ENCORE_DIR``, else :data:`DEFAULT_ROOT`): a dict
    ``{"root", "cpu", "periodic_cpu", "metal", "periodic_metal"}`` with the paths that exist."""
    root = Path(root or os.environ.get("GDX_ENCORE_DIR") or DEFAULT_ROOT).expanduser()
    names = {"cpu": "build-metal/encore-cpu", "periodic_cpu": "build-metal/periodic/encore-cpu",
             "metal": "build-metal/encore-metal", "periodic_metal": "build-metal/periodic/encore-metal"}
    found = {k: root / v for k, v in names.items() if (root / v).is_file()}
    return {"root": root, **found}


def available(root=None) -> bool:
    return "cpu" in find_encore(root)


def write_catalog(labels, mask, phase: int, n_points: int, seed: int, folder, *, randoms: bool = True) -> dict:
    """The phase's pixel centres as ``x y z w`` (columns, rows, a slab in z, unit weights), at most
    ``n_points`` of them drawn without replacement, and, when ``randoms``, as many uniform draws over
    the valid pixels for the RR counts; returns the paths and the counts."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    lab = np.asarray(labels, dtype=np.float64)
    valid = np.asarray(mask, bool) & np.isfinite(lab)
    ys, xs = np.nonzero(valid & (lab == int(phase)))
    n = int(min(int(n_points), ys.size))
    if n < 2:
        raise ValueError(f"encore: phase {phase} has {ys.size} pixels, too few for a catalog")
    pick = rng.choice(ys.size, size=n, replace=False)
    data = np.column_stack([xs[pick] + 0.5, ys[pick] + 0.5, rng.uniform(0.0, _SLAB, n), np.ones(n)])
    out = {"data": folder / "data.txt", "n": n, "phase_pixels": int(ys.size), "rand": None}
    np.savetxt(out["data"], data, fmt="%.1f %.1f %.6f %.1f")
    if randoms:
        vy, vx = np.nonzero(valid)
        rp = rng.choice(vy.size, size=n, replace=vy.size < n)
        rand = np.column_stack([vx[rp] + 0.5, vy[rp] + 0.5, rng.uniform(0.0, _SLAB, n), np.ones(n)])
        out["rand"] = folder / "rand.txt"
        np.savetxt(out["rand"], rand, fmt="%.1f %.1f %.6f %.1f")
    return out


def run(binary, catalog, *, outstr: str, rmin: float, rmax: float, nside: int, orders, root,
        box: "float | None" = None, metal: "str | None" = None, timeout: float = 3600.0) -> dict:
    """One encore run from ``root`` (its coupling matrices, shaders and ``output/`` live there):
    returns the output paths per order, the elapsed seconds and the command."""
    root = Path(root)
    (root / "output").mkdir(exist_ok=True)
    cmd = [str(binary), "-in", str(catalog), "-outstr", outstr, "-rmin", f"{float(rmin):g}", "-rmax", f"{float(rmax):g}",
           "-nside", str(int(nside)), "-pcf", ",".join(str(int(o)) for o in orders)]
    if box is not None:
        cmd += ["-box", f"{float(box):g}"]
    if metal:
        cmd += ["-metal", "-float" if metal == "float" else "-mixed"]
    t = time.time()
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout)
    elapsed = time.time() - t
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout)[-600:]
        raise RuntimeError(f"encore exited {proc.returncode}: {tail}")
    files = {int(o): root / "output" / f"{outstr}_{int(o)}pcf.txt" for o in orders}
    missing = [o for o, p in files.items() if not p.is_file()]
    if missing:
        raise RuntimeError(f"encore wrote no output for the orders {missing} (built without them?)")
    return {"files": files, "elapsed": elapsed, "command": cmd}


def parse(path, order: int) -> dict:
    """An encore output file: the header's bins and radii, the radial-bin rows, the ℓ labels and
    the coefficients. Order 2: ``bins`` (the bin radii row) and ``counts``. Order N ≥ 3: ``bin_rows``
    ((N − 1) rows of radial bin indices, one column per bin combination), ``ell`` (the ℓ labels per
    coefficient row) and ``values`` (rows × combinations)."""
    text = Path(path).read_text(encoding="utf-8")
    header = {}
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("#").strip()
            if ":" in body:
                k, v = body.split(":", 1)
                header[k.strip().lower()] = v.strip()
            elif "=" in body:
                k, v = body.split("=", 1)
                header[k.strip().lower()] = v.strip()
            continue
        rows.append(np.array(s.split(), dtype=np.float64))
    out = {"order": int(order), "header": header,
           "nbin": int(header.get("bins", 0) or 0),
           "rmin": float(header.get("minimum radius", "nan").split()[0]),
           "rmax": float(header.get("maximum radius", "nan").split()[0]),
           "ell_max": int(header.get("order", -1))}
    if order == 2:
        out["bins"] = rows[0]
        out["counts"] = rows[1]
        return out
    n_bin_rows = order - 1
    out["bin_rows"] = np.vstack(rows[:n_bin_rows]).astype(int)
    pre = _PREFIX[order]
    coeff = np.vstack(rows[n_bin_rows:]) if len(rows) > n_bin_rows else np.zeros((0, pre))
    out["ell"] = coeff[:, :pre].astype(int)
    out["values"] = coeff[:, pre:]
    return out


def bin_centres(parsed: dict) -> np.ndarray:
    """The radial bin centres of a parsed file: encore bins linearly from its minimum to its maximum
    radius into ``nbin`` bins."""
    n = int(parsed["nbin"])
    edges = np.linspace(parsed["rmin"], parsed["rmax"], n + 1)
    return 0.5 * (edges[1:] + edges[:-1])


def _torus_pairs(n: int, parsed: dict, box: float) -> np.ndarray:
    """The ordered pairs a uniform catalog of ``n`` points on a square torus of side ``box`` puts in
    each radial shell: n (n − 1) times the shell's area over the box's area."""
    edges = np.linspace(parsed["rmin"], parsed["rmax"], int(parsed["nbin"]) + 1)
    shell = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    return float(n) * (n - 1.0) * shell / float(box) ** 2


def npcf(labels, mask, phase: int, *, orders=(2, 3), boundary: str = "aperiodic", n_points: int = 100_000,
         seed: int = 0, rmin: float = 2.0, rmax: float = 62.0, nside: int = 32, precision: str = "cpu",
         randoms: bool = True, root=None, keep_files: bool = False) -> dict:
    """The phase's isotropic NPCF multipoles through encore: ``{"available": False, "reason"}`` when
    the binaries are not there; else the parsed multipoles per order under ``estimators`` (the
    periodic build with the field's side as the box, the non-periodic build, or both), the 2PCF
    ``xi0`` = DD/RR − 1 where a random catalog ran, the catalog counts, timings and command lines."""
    found = find_encore(root)
    if "cpu" not in found:
        return {"available": False, "reason": f"no encore build under {found['root']} (build-metal/encore-cpu)"}
    orders = tuple(sorted({int(o) for o in orders if int(o) in ORDERS}))
    if not orders:
        raise ValueError("encore: choose orders among 2, 3, 4, 5, 6")
    lab = np.asarray(labels, dtype=np.float64)
    ny, nx = lab.shape
    wants = [boundary] if boundary in ("periodic", "aperiodic") else ["aperiodic", "periodic"]
    warnings = []
    folder = Path(tempfile.mkdtemp(prefix="gdx-encore-"))
    cat = write_catalog(lab, mask, phase, n_points, seed, folder, randoms=randoms)
    out = {"available": True, "root": str(found["root"]), "phase": int(phase), "n_points": cat["n"],
           "phase_pixels": cat["phase_pixels"], "orders": orders, "rmin": float(rmin), "rmax": float(rmax),
           "nside": int(nside), "precision": precision, "estimators": {}, "timings": {}, "commands": [],
           "warnings": warnings, "catalog_dir": str(folder) if keep_files else None}
    metal = {"cpu": None, "metal_float": "float", "metal_mixed": "mixed"}.get(precision, None)
    for est in wants:
        key = "periodic_metal" if (est == "periodic" and metal) else "periodic_cpu" if est == "periodic" \
            else "metal" if metal else "cpu"
        if key not in found:
            fallback = "periodic_cpu" if est == "periodic" else "cpu"
            if fallback not in found:
                warnings.append(f"encore: no {est} build under {found['root']}")
                continue
            warnings.append(f"encore: no Metal build for the {est} estimator; the CPU build ran")
            key, metal_here = fallback, None
        else:
            metal_here = metal
        box = None
        if est == "periodic":
            if ny != nx:
                warnings.append(f"encore periodic: the field is {nx} × {ny}, the periodic box is cubic; "
                                f"the box takes the longer side and the shorter axis wraps with a gap")
            box = float(max(ny, nx))
        tag = f"gdx_{abs(hash((str(folder), est))) % 10**8:08d}"
        try:
            runs = {"data": run(found[key], cat["data"], outstr=f"{tag}_d", rmin=rmin, rmax=rmax, nside=nside,
                                orders=orders, root=found["root"], box=box, metal=metal_here)}
            if cat["rand"] is not None and est == "aperiodic" and 2 in orders:
                runs["rand"] = run(found[key], cat["rand"], outstr=f"{tag}_r", rmin=rmin, rmax=rmax, nside=nside,
                                   orders=(2,), root=found["root"], box=None, metal=metal_here)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            warnings.append(f"encore {est}: {exc}")
            continue
        parsed = {o: parse(p, o) for o, p in runs["data"]["files"].items()}
        entry = {"binary": str(found[key]), "box": box, "orders": {}}
        for o, d in parsed.items():
            entry["orders"][o] = d
        if "rand" in runs:
            rr = parse(runs["rand"]["files"][2], 2)
            dd = parsed[2]["counts"]
            with np.errstate(divide="ignore", invalid="ignore"):
                entry["xi0"] = np.where(rr["counts"] > 0, dd / rr["counts"] - 1.0, np.nan)
            entry["edge_correction"] = "2PCF normalised by a random catalog of the valid pixels (DD/RR − 1); " \
                                       "the higher orders are raw DD multipoles"
        elif est == "periodic" and 2 in parsed:
            with np.errstate(divide="ignore", invalid="ignore"):
                entry["xi0"] = parsed[2]["counts"] / _torus_pairs(cat["n"], parsed[2], box) - 1.0
            entry["edge_correction"] = "none needed: the field is a torus; the 2PCF is DD over the torus's own pair count"
        else:
            entry["edge_correction"] = "none: raw DD multipoles"
        entry["r"] = bin_centres(parsed[2]) if 2 in parsed else None
        out["estimators"][est] = entry
        out["timings"][est] = {k: r["elapsed"] for k, r in runs.items()}
        out["commands"] += [" ".join(r["command"]) for r in runs.values()]
        for p in list(runs["data"]["files"].values()) + (list(runs["rand"]["files"].values()) if "rand" in runs else []):
            if not keep_files:
                try:
                    Path(p).unlink()
                except OSError:
                    pass
    if not keep_files:
        for p in (cat["data"], cat["rand"]):
            if p is not None:
                try:
                    Path(p).unlink()
                except OSError:
                    pass
        try:
            folder.rmdir()
        except OSError:
            pass
    if not out["estimators"]:
        out["available"] = False
        out["reason"] = "; ".join(warnings) or "encore ran nothing"
    return out
