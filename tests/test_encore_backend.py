# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""encore as the n-point tool's backend: the catalog written from a phase, the output files parsed,
the result assembled from a stand-in runner; and, where the fork's binaries exist on this machine,
the real 2PCF against the grid's S₂ in both estimators."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dynamix.core import encore_backend as E
from dynamix.core import npoint

_2PCF = """## Bins: 6
## Minimum Radius = 2.00e+00
## Maximum Radius = 6.20e+01
## Format: Row 1 = radial bin, Row 2 = DD counts
0 1 2 3 4 5
10 20 30 40 50 60
"""

_3PCF = """## Order: 2
## Bins: 6
## Minimum Radius = 2.00e+00
## Maximum Radius = 6.20e+01
## Format: Row 1 = radial bin 1, Row 2 = radial bin 2, Rows 3+ = zeta_l
0 0 1
1 2 2
0 1.0 2.0 3.0
1 0.5 0.6 0.7
2 0.1 0.2 0.3
"""


def _labels(n=96, seed=0):
    return npoint.boolean_model((n, n), 8.0, 0.0028, seed)


def test_the_catalog_holds_the_phase_s_pixel_centres_in_a_thin_slab(tmp_path):
    labels = _labels()
    cat = E.write_catalog(labels, np.isfinite(labels), 1, 500, 0, tmp_path, randoms=True)
    data = np.loadtxt(cat["data"])
    assert data.shape == (500, 4) and cat["n"] == 500 and cat["phase_pixels"] == int((labels == 1).sum())
    assert np.all(data[:, 3] == 1.0) and data[:, 2].max() <= 1e-3 and np.all(data[:, 0] % 1 == 0.5)
    rows, cols = (data[:, 1] - 0.5).astype(int), (data[:, 0] - 0.5).astype(int)
    assert np.all(labels[rows, cols] == 1)                                   # every point is in the phase
    rand = np.loadtxt(cat["rand"])
    assert rand.shape == (500, 4)
    with pytest.raises(ValueError, match="too few"):
        E.write_catalog(np.zeros((4, 4)), np.ones((4, 4), bool), 1, 10, 0, tmp_path)


def test_parse_reads_encore_s_headers_bins_and_multipoles(tmp_path):
    p2 = tmp_path / "x_2pcf.txt"; p2.write_text(_2PCF, encoding="utf-8")
    p3 = tmp_path / "x_3pcf.txt"; p3.write_text(_3PCF, encoding="utf-8")
    d2 = E.parse(p2, 2)
    assert d2["nbin"] == 6 and d2["rmin"] == 2.0 and d2["rmax"] == 62.0
    np.testing.assert_array_equal(d2["counts"], [10, 20, 30, 40, 50, 60])
    np.testing.assert_allclose(E.bin_centres(d2), [7, 17, 27, 37, 47, 57])
    d3 = E.parse(p3, 3)
    assert d3["ell_max"] == 2 and d3["bin_rows"].shape == (2, 3)
    np.testing.assert_array_equal(d3["ell"].ravel(), [0, 1, 2])
    assert d3["values"].shape == (3, 3) and d3["values"][1, 2] == 0.7


def test_npcf_assembles_the_result_from_the_runner(monkeypatch, tmp_path):
    """A stand-in runner writes files in encore's layout: the result carries both estimators, the
    2PCF normalised by the randoms (aperiodic) and by the torus's pairs (periodic), and the commands."""
    root = tmp_path / "encore"
    for rel in ("build-metal/encore-cpu", "build-metal/periodic/encore-cpu"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True); (root / rel).write_text("", encoding="utf-8")
    calls = []

    def fake_run(binary, catalog, *, outstr, rmin, rmax, nside, orders, root, box=None, metal=None, timeout=3600.0):
        calls.append((Path(binary).name, Path(catalog).name, box, tuple(orders)))
        out = Path(root) / "output"; out.mkdir(exist_ok=True)
        files = {}
        for o in orders:
            p = out / f"{outstr}_{o}pcf.txt"
            p.write_text(_2PCF if o == 2 else _3PCF, encoding="utf-8")
            files[o] = p
        return {"files": files, "elapsed": 0.01, "command": [str(binary), "-in", str(catalog)]}

    monkeypatch.setattr(E, "run", fake_run)
    labels = _labels()
    res = E.npcf(labels, np.isfinite(labels), 1, orders=(2, 3), boundary="both", n_points=400, root=root, nside=8)
    assert res["available"] and set(res["estimators"]) == {"aperiodic", "periodic"}
    ap, per = res["estimators"]["aperiodic"], res["estimators"]["periodic"]
    np.testing.assert_allclose(ap["xi0"], np.zeros(6))                     # DD == RR in the stand-in: ξ₀ = 0
    assert per["box"] == 96.0 and np.isfinite(per["xi0"]).all() and "torus" in per["edge_correction"]
    assert ap["orders"][3]["values"].shape == (3, 3) and len(res["commands"]) == 3
    assert [c[0] for c in calls] == ["encore-cpu", "encore-cpu", "encore-cpu"]
    assert calls[0][3] == (2, 3) and calls[1][3] == (2,) and calls[2][2] == 96.0
    assert E.npcf(labels, np.isfinite(labels), 1, root=tmp_path / "nowhere")["available"] is False


def test_orders_without_the_pair_function_run_and_leave_no_files(monkeypatch, tmp_path):
    """Without order 2 there is no pair count to normalise: no random catalog runs, no ξ₀ is
    read, and the catalogs are removed as after any run."""
    root = tmp_path / "encore"
    for rel in ("build-metal/encore-cpu", "build-metal/periodic/encore-cpu"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True); (root / rel).write_text("", encoding="utf-8")
    calls, catalogs = [], []

    def fake_run(binary, catalog, *, outstr, rmin, rmax, nside, orders, root, box=None, metal=None, timeout=3600.0):
        calls.append(tuple(orders))
        catalogs.append(Path(catalog))
        out = Path(root) / "output"; out.mkdir(exist_ok=True)
        files = {}
        for o in orders:
            files[o] = out / f"{outstr}_{o}pcf.txt"
            files[o].write_text(_3PCF, encoding="utf-8")
        return {"files": files, "elapsed": 0.01, "command": [str(binary), "-in", str(catalog)]}

    monkeypatch.setattr(E, "run", fake_run)
    labels = _labels()
    res = E.npcf(labels, np.isfinite(labels), 1, orders=(3,), boundary="both", n_points=400, root=root, nside=8)
    assert res["available"] and calls == [(3,), (3,)]
    for entry in res["estimators"].values():
        assert set(entry["orders"]) == {3} and "xi0" not in entry and entry["r"] is None
        assert entry["edge_correction"] == "none: raw DD multipoles"
    assert not any(c.exists() for c in catalogs) and not catalogs[0].parent.exists()


@pytest.mark.skipif(not E.available(), reason="the encore fork's binaries are not on this machine")
def test_the_real_encore_2pcf_matches_the_grid_s2_in_both_estimators():
    """On a 256² periodic Boolean model: ξ₀ from encore (DD/RR − 1 aperiodic; DD over the torus's own
    pairs periodic) against S₂/φ² − 1 of the grid estimator, the grid's S₂ averaged over each bin with
    the pairs' own weight (2πr). The tolerance is the pair noise of 20 000 points, 0.03; the first bin
    spans 2–12 px where S₂ falls steeply and the lattice rings are coarse, so it gets 0.06."""
    labels = npoint.boolean_model((256, 256), 8.0, 0.0028, 1)
    mask = np.isfinite(labels)
    res = E.npcf(labels, mask, 1, orders=(2, 3), boundary="both", n_points=20_000, rmin=2, rmax=62, nside=16)
    assert res["available"], res.get("reason")
    phi = float((labels == 1).mean())
    s2 = npoint.radial_cuts(npoint.s2_lag_map(labels == 1, mask, periodic=True), 64)
    r_ring, iso = np.asarray(s2["r_ring"]), np.asarray(s2["iso"])
    edges = np.linspace(2, 62, 7)
    # a bin's pair count weights each lag by the pairs it holds, 2πr of them: the grid's S₂ is averaged the same way
    xi_grid = np.array([np.sum((iso * r_ring)[(r_ring >= lo) & (r_ring < hi)]) / np.sum(r_ring[(r_ring >= lo) & (r_ring < hi)])
                        for lo, hi in zip(edges[:-1], edges[1:])]) / phi ** 2 - 1
    for est in ("aperiodic", "periodic"):
        xi = np.asarray(res["estimators"][est]["xi0"], float)
        assert xi.shape == (6,) and np.isfinite(xi).all()
        np.testing.assert_allclose(xi[1:], xi_grid[1:], atol=0.03)
        assert abs(xi[0] - xi_grid[0]) < 0.06                                  # the steep first bin, 2–12 px
    assert res["estimators"]["periodic"]["orders"][3]["values"].shape[0] == 3   # ℓ = 0, 1, 2 at the build's ORDER 2
