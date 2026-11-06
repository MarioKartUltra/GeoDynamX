# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The grand-canonical formalism on the cylinder (spec 30 §3.10–§3.11): the two-parameter partition
function on sample sets that carry the supremum's scale, its (q, μ) Legendre transform, the slices
and the projection, against closed forms on synthetic sets."""
import numpy as np
import pytest

from dynamix.core import grand_canonical as gc

Q = np.arange(-3.0, 3.01, 0.5)
MU = np.arange(-4.0, 4.01, 0.5)
SCALES = 2.0 ** np.arange(2, 8)


def _binomial_set(sup_power=1.0, seed=0, n=4096):
    """Per scale a: leaders drawn as a^h with h from a two-valued law (a binomial cascade's τ(q) =
    −log2(w1^q + w2^q) − 1 in 1-D, read here as the slope of the weighted sum), each sample's
    supremum at a^sup_power (1: a cusp-like set; 2: a chirp-like one, β = 1)."""
    rng = np.random.default_rng(seed)
    w1, w2 = 0.3, 0.7
    mods, sups = [], []
    for a in SCALES:
        pick = rng.uniform(size=n) < 0.5
        h = np.where(pick, -np.log2(w1), -np.log2(w2))
        mods.append(a ** -h * 2.0)                        # |T| ∝ a^{-h}... the sign is immaterial here
        sups.append(np.full(n, a ** sup_power / SCALES[0] ** (sup_power - 1)))
    return mods, sups


def test_the_group_sums_agree_with_their_numpy_twin_and_handle_empty_groups():
    rng = np.random.default_rng(1)
    ell = rng.lognormal(0.0, 1.0, 500)
    grp = rng.integers(0, 4, 500)
    grp[grp == 2] = -1                                     # group 2 empty, some samples left out
    w = rng.uniform(0.5, 1.5, 500)
    a = gc.group_log_sums(ell, grp, Q, 4, weights=w)
    b = gc.group_log_sums(ell, grp, Q, 4, weights=w, numpy_twin=True)
    assert np.allclose(a, b, equal_nan=True) and np.isneginf(a[:, 2]).all()
    direct = np.log(np.sum(w[grp == 3] * ell[grp == 3] ** 2.5))
    assert a[Q.tolist().index(2.5), 3] == pytest.approx(direct, rel=1e-9)


def test_a_cusp_like_set_puts_its_spectrum_at_beta_zero_and_the_projection_is_the_canonical_one():
    """With a* = a the partition function is a^μ Z(q): τ(q, μ) = τ(q) + μ, D(h, 0) = D(h) exactly on
    the grid, every other β lower; max_β D(h, β) equals the μ = 0 column's Legendre transform."""
    mods, sups = _binomial_set(1.0)
    Z = gc.log2_partition(mods, sups, SCALES, Q, MU)
    t = gc.tau_table(Z, SCALES, 2.0, 7.0)
    tau = t["tau"]
    assert np.isfinite(tau).all() and np.allclose(tau - tau[:, [MU.tolist().index(0.0)]], MU[None, :], atol=1e-9)
    h = np.linspace(0.0, 2.5, 51)
    beta = np.array([-0.5, 0.0, 0.5, 1.0])
    L = gc.legendre_2d(tau, Q, MU, h, beta)
    canonical = np.nanmin(Q[:, None] * h[None, :] - tau[:, [MU.tolist().index(0.0)]], axis=0)
    assert np.allclose(L["D"][:, 1], canonical)
    assert (L["D"][:, 0] < L["D"][:, 1] - 1e-9).all() and (L["D"][:, 2] < L["D"][:, 1] - 1e-9).all()
    assert np.allclose(gc.projection(L["D"]), canonical)
    # τ linear in μ: every μ ties at β = 0, a value, not a bound; the q limits may still hold at the ends of h
    assert not L["mu_edge"][:, 1].any() and np.array_equal(L["edge"][:, 1], L["q_edge"][:, 1])
    assert L["mu_edge"][:, 0].all() and L["mu_edge"][:, 2].all()   # off β = 0 the profile falls into a μ limit


def test_a_chirp_like_set_moves_its_mass_to_beta_one():
    """a* = a²/128 on a four-voice ladder, so that a* sits on the ladder and under a over the window
    (β = 1): τ(q, μ) = τ(q) + 2μ + const there, D(h, 1) is the canonical D(h) and D(h, 0) sits below it."""
    rng = np.random.default_rng(2)
    scales = 2.0 ** np.arange(2.0, 7.01, 0.25)
    mods, sups = [], []
    for a in scales:
        pick = rng.uniform(size=4096) < 0.5
        h = np.where(pick, -np.log2(0.3), -np.log2(0.7))
        mods.append(a ** -h * 2.0)
        sups.append(np.full(4096, a * a / 128.0))
    Z = gc.log2_partition(mods, sups, scales, Q, MU)
    tau = gc.tau_table(Z, scales, 5.5, 7.0)["tau"]                   # where a²/128 ≥ 4, the ladder's foot
    k0 = MU.tolist().index(0.0)
    assert np.allclose(tau - tau[:, [k0]], 2.0 * MU[None, :], atol=1e-6)
    h = np.linspace(0.0, 2.5, 51)
    L = gc.legendre_2d(tau, Q, MU, h, np.array([0.0, 1.0]))
    canonical = np.nanmin(Q[:, None] * h[None, :] - tau[:, [k0]], axis=0)
    assert np.allclose(L["D"][:, 1], canonical) and (L["D"][:, 0] < canonical - 1e-9).all()


def test_a_slice_is_the_legendre_transform_of_its_own_tau_beta():
    rng = np.random.default_rng(3)
    tau = -np.log2(0.3 ** Q + 0.7 ** Q)[:, None] + 1.3 * MU[None, :] - 0.05 * MU[None, :] ** 2 + 0.01 * rng.standard_normal((Q.size, MU.size))
    h = np.linspace(-0.5, 2.5, 61)
    beta = np.array([0.0, 0.3, 1.0])
    L = gc.legendre_2d(tau, Q, MU, h, beta)
    for b, bb in enumerate(beta):
        assert np.allclose(gc.slice_spectrum(tau, Q, MU, bb, h), L["D"][:, b])
        c = gc.slice_curves(tau, Q, MU, bb)
        assert np.allclose(c["D"], Q * c["h"] - c["tau"], equal_nan=True)
        assert np.allclose(c["tau"], np.max(tau - MU[None, :] * (1.0 + bb), axis=1))


def test_the_tau_table_fits_only_the_window_and_reports_its_r2():
    Z = np.stack([np.stack([2.0 * np.log2(SCALES) + 0.3 * m for m in MU]) for _q in Q])      # exact slope 2
    t = gc.tau_table(Z, SCALES, 3.0, 6.0)
    assert np.allclose(t["tau"], 2.0) and np.allclose(t["r2"], 1.0) and t["used"].sum() == 4
    assert np.isnan(gc.tau_table(Z, SCALES, 9.0, 10.0)["tau"]).all()
