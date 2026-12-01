# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Yeong and Torquato's annealing against its numpy oracles and a Boolean target, the Gaussian
level-cut construction and the phase-randomized surrogate (Torquato §12.6, §8.2)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from dynamix.core import npoint, reconstruction as rc  # noqa: E402

N, A, R = 96, 6, 20


@pytest.fixture(scope="module")
def target():
    img = npoint.boolean_model((N, N), A, -np.log(0.6) / (np.pi * A ** 2), seed=2) == 1
    return img, rc.targets(img, R, R)


def energy(img, t, weight):
    s2, lin = rc.directional_s2(img, R), rc.directional_lineal(img, R)
    e = sum(np.sum((s2[k][1:] - t["s2"][1:]) ** 2) for k in "xy")
    return e + weight * sum(np.sum((lin[k] - t["lineal"]) ** 2) for k in "xy")


def test_oracles_on_a_hand_image():
    img = np.array([[1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]], bool)
    s2 = rc.directional_s2(img, 2)
    assert s2["x"] == pytest.approx([7 / 12, 6 / 12, 6 / 12]) and s2["y"][1] == pytest.approx(3 / 12)
    lin = rc.directional_lineal(img, 2)
    assert lin["x"] == pytest.approx([7 / 12, 6 / 12, 5 / 12])       # the run of three wraps; the full row counts every start


def test_anneal_reaches_the_two_point_target_and_keeps_the_fraction(target):
    img, t = target
    out = rc.anneal(t["s2"], t["phi"], (N, N), sweeps=30, seed=1)
    got = rc.directional_s2(out["image"], R)
    assert out["image"].sum() == img.sum()
    assert max(np.abs(got["x"] - t["s2"]).max(), np.abs(got["y"] - t["s2"]).max()) < 2e-3
    assert out["energy"] == pytest.approx(sum(np.sum((got[k][1:] - t["s2"][1:]) ** 2) for k in "xy"), rel=1e-6, abs=1e-12)
    assert out["trace"][0] > 100 * out["energy"]


def test_incremental_counters_match_the_oracles_with_the_lineal_term(target):
    img, t = target
    out = rc.anneal(t["s2"], t["phi"], (N, N), target_lineal=t["lineal"], sweeps=20, seed=3)
    assert out["energy"] == pytest.approx(energy(out["image"], t, 1.0), rel=1e-6, abs=1e-12)


def test_lineal_term_brings_the_held_out_lineal_path_closer(target):
    img, t = target
    plain = rc.anneal(t["s2"], t["phi"], (N, N), sweeps=30, seed=1)["image"]
    both = rc.anneal(t["s2"], t["phi"], (N, N), target_lineal=t["lineal"], sweeps=30, seed=1)["image"]

    def miss(x):
        lin = rc.directional_lineal(x, R)
        return np.abs(0.5 * (lin["x"] + lin["y"]) - t["lineal"]).max()

    assert miss(both) < 0.5 * miss(plain)


def test_anneal_continues_from_a_start_image(target):
    img, t = target
    out = rc.anneal(t["s2"], t["phi"], (N, N), sweeps=2, seed=0, start=img, temperature=1e-15)
    s2 = rc.directional_s2(img, R)                       # the target is the axes' mean, so the image itself has an energy
    own = sum(np.sum((s2[k][1:] - t["s2"][1:]) ** 2) for k in "xy")
    assert out["energy"] <= own + 1e-12 and out["image"].sum() == img.sum()     # cold: only downhill from the start
    assert rc.anneal(t["s2"], t["phi"], (N, N), sweeps=2, seed=0, start=img)["energy"] > 1e-3   # hot: it melts


def test_gaussian_level_cut_has_the_fraction_and_nearly_the_two_point_function(target):
    img, t = target
    iso = npoint.radial_cuts(npoint.s2_lag_map(img, np.ones((N, N), bool), periodic=True), R)["iso"]
    out = rc.gaussian_level_cut(iso, t["phi"], (256, 256), seed=0)
    assert out["image"].mean() == pytest.approx(t["phi"], abs=1e-4) and out["clipped"] < 0.05
    got = npoint.radial_cuts(npoint.s2_lag_map(out["image"], np.ones((256, 256), bool), periodic=True), R)["iso"]
    assert np.abs(got - iso).max() < 0.04


def test_phase_randomized_field_keeps_the_spectrum_and_the_mean():
    f = np.random.default_rng(0).standard_normal((64, 48)).cumsum(0)
    s = rc.phase_randomized(f, seed=1)
    assert np.abs(np.fft.rfft2(s)) == pytest.approx(np.abs(np.fft.rfft2(f)), rel=1e-6, abs=1e-6)
    assert s.mean() == pytest.approx(f.mean()) and not np.allclose(s, f)


def _energy_of(img, goal, weight=1.0):
    s2 = rc.directional_s2(img, len(goal["s2"]) - 1)
    lin = rc.directional_lineal(img, len(goal["lineal"]) - 1)
    e = sum(np.sum((s2[k][1:] - goal["s2"][1:]) ** 2) for k in "xy")
    return float(e + weight * sum(np.sum((lin[k] - goal["lineal"]) ** 2) for k in "xy"))


def test_a_line_wholly_in_the_phase_counts_a_segment_from_every_pixel():
    """On the torus a row or a column of ones holds a segment of every length from each of its
    pixels: the tracked lineal path counts it so at the start and where a swap makes or breaks it."""
    rng = np.random.default_rng(0)
    goal = rc.targets(rng.random((24, 24)) < 0.55, 6, 6)
    start = (rng.random((24, 24)) < 0.55).astype(np.int8)
    start[5, :] = 1
    start[:, 9] = 1
    e0, _ = rc.kernels()["anneal"](start.copy(), goal["s2"], goal["lineal"], 1.0, 0, 1.0, 1.0, 10, 0, np.zeros(4))
    assert e0 == pytest.approx(_energy_of(start, goal), rel=1e-9)
    # every swap taken at a high temperature: full lines of a dense phase break and close again
    dense = rng.random((16, 16)) < 0.93
    goal = rc.targets(dense, 6, 6)
    for seed in range(4):
        out = rc.anneal(goal["s2"], goal["phi"], (16, 16), target_lineal=goal["lineal"], sweeps=20.0,
                        temperature=1e30, seed=seed)
        assert out["acceptance"] == 1.0
        assert out["energy"] == pytest.approx(_energy_of(out["image"], goal), rel=1e-9)


@pytest.mark.parametrize("phi", [0.001, 0.999])
def test_anneal_refuses_a_canvas_that_holds_one_phase_only(phi):
    goal = rc.targets(np.random.default_rng(1).random((32, 32)) < 0.5, 4)
    with pytest.raises(ValueError, match="both phases"):
        rc.anneal(goal["s2"], phi, (16, 16))
    with pytest.raises(ValueError, match="both phases"):
        rc.anneal(goal["s2"], 0.5, (16, 16), start=np.full((16, 16), phi > 0.5))
