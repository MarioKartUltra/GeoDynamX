# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The directional moment tables held to their plain twin, which takes the logarithm of the
sample afresh for every order: the same tables, bit for bit."""
from __future__ import annotations

import numpy as np

from conftest import fbm2d
from dynamix.core import directional as dr


def _reference_pair_tables(coef: dict, p) -> tuple:
    tables, mean_abs = {}, {}
    for pair, m in coef["mods"].items():
        sample = m[coef["valid"][pair]]
        if not sample.size:
            tables[pair], mean_abs[pair] = np.full(p.size, np.nan), np.nan
            continue
        mean_abs[pair] = float(sample.mean())
        positive = sample[sample > 0]
        vals = []
        for order in p:
            if not positive.size:
                vals.append(-np.inf)
                continue
            z = order * np.log(positive)
            top = z.max()
            vals.append((top + np.log(np.exp(z - top).sum()) - np.log(sample.size)) / np.log(2))
        tables[pair] = np.array(vals)
    return tables, mean_abs


P = np.r_[np.arange(-3.0, 0.0, 0.5), 0.0, np.arange(0.25, 6.0 + 1e-9, 0.25)]


def _same(coef, p):
    got, ref = dr._pair_tables(coef, p), _reference_pair_tables(coef, p)
    for g, r in zip(got, ref):
        assert list(g) == list(r)
    for pair in ref[0]:
        a, b = got[0][pair], ref[0][pair]
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True), pair
        assert np.array_equal(got[1][pair], ref[1][pair], equal_nan=True)
        assert type(got[1][pair]) is type(ref[1][pair])
    return got


def test_an_fbm_field_reads_the_reference_tables():
    f = fbm2d(256, 0.4, seed=3)
    for edge, complete in (("mirror", True), ("periodic", False)):
        tables, _ = _same(dr.coefficients(f, "sym4", 5, edge=edge, complete=complete), P)
        assert sum(np.isfinite(t).all() for t in tables.values()) > 5


def test_a_field_with_holes_reads_the_reference_tables():
    f = fbm2d(128, 0.6, seed=4)
    f[30:60, 40:90] = np.nan
    _same(dr.coefficients(f, "sym4", 4, complete=True), P)


def test_edge_cases_read_the_reference_tables():
    coef = {"mods": {(1, 1): np.array([[0.0, 2.0], [0.5, np.inf]]),
                     (1, 2): np.zeros((2, 2)),                         # no positive coefficient
                     (2, 1): np.ones((2, 2)),                          # nothing valid
                     (2, 2): np.array([[3.0, 1e-300], [1e300, 0.0]]),
                     (3, 3): np.array([[4.0]])},                       # one cell
            "valid": {(1, 1): np.array([[True, True], [True, False]]),
                      (1, 2): np.ones((2, 2), bool), (2, 1): np.zeros((2, 2), bool),
                      (2, 2): np.ones((2, 2), bool), (3, 3): np.ones((1, 1), bool)}}
    for p in (P, P[:1], np.array([]), np.array([0.0]), np.array([-200.0, 200.0])):
        with np.errstate(all="ignore"):
            _same(coef, p)
    _same({"mods": {}, "valid": {}}, P)
