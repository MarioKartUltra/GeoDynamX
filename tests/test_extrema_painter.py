# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The one painter of the maxima: a single colour or a ramp over a number each maximum carries,
the negative colour under a single colour, a group's colour over either."""
import numpy as np

from dynamix.geo.extrema_draw import line_values_on_maxima, maxima_rgb, ramp_rgb

GREY = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)      # table entry k is (k, k, k)


def _ext():
    """Two chains at one scale: three maxima on chain 0, two on chain 1, one isolated."""
    return {"x": np.array([10, 11, 12, 20, 21, 30]), "y": np.array([5, 5, 5, 8, 8, 20]),
            "mod": np.array([1.0, 3.0, 2.0, 5.0, 4.0, 9.0]),
            "line_id": np.array([0, 0, 0, 1, 1, -1])}


def _lines():
    """Maxima lines through (11, 5) and (12, 5) on chain 0 and through (20, 8) on chain 1."""
    return [{"x": np.array([11]), "y": np.array([5]), "mod": np.array([3.0])},
            {"x": np.array([12]), "y": np.array([5]), "mod": np.array([2.0])},
            {"x": np.array([20]), "y": np.array([8]), "mod": np.array([5.0])}]


def test_a_single_colour_paints_every_maximum_and_the_negative_ones_in_theirs():
    ext = {**_ext(), "sign": np.array([1, -1, 1, 1, 1, -1])}
    rgb = maxima_rgb(ext, [], 0, colour=(0, 255, 0), negative=(0, 0, 255))
    assert rgb.dtype == np.uint8 and rgb.shape == (6, 3)
    assert [tuple(c) for c in rgb] == [(0, 255, 0), (0, 0, 255), (0, 255, 0), (0, 255, 0), (0, 255, 0),
                                       (0, 0, 255)]


def test_a_ramp_runs_between_its_limits_and_clips_outside():
    rgb, finite = ramp_rgb(np.array([0.0, 2.0, 4.0, 9.0, np.nan]), GREY, limits=(2.0, 4.0))
    assert finite.tolist() == [True, True, True, True, False]
    assert rgb[:4, 0].tolist() == [0, 0, 255, 255]
    rgb, _ = ramp_rgb(np.array([2.0, 3.0, 4.0]), GREY, limits=(2.0, 4.0))
    assert rgb[1, 0] in (127, 128)


def test_a_ramp_without_limits_spans_the_2nd_to_98th_percentile():
    scalars = np.arange(101.0)
    rgb, _ = ramp_rgb(scalars, GREY)
    assert rgb[2, 0] == 0 and rgb[98, 0] == 255 and rgb[0, 0] == 0 and rgb[100, 0] == 255
    assert 126 <= rgb[50, 0] <= 129


def test_a_ramp_colours_what_has_a_value_and_leaves_the_single_colour_elsewhere():
    scalars = np.array([1.0, 3.0, 2.0, np.nan, np.nan, 9.0])
    rgb = maxima_rgb(_ext(), [], 0, colour=(0, 255, 0), lut=GREY, scalars=scalars, limits=(1.0, 9.0))
    assert tuple(rgb[3]) == tuple(rgb[4]) == (0, 255, 0)
    assert rgb[0, 0] == 0 and rgb[5, 0] == 255 and rgb[0, 0] < rgb[2, 0] < rgb[1, 0]


def test_a_group_paints_over_a_ramp_and_over_a_single_colour():
    lines = _lines()
    lines[2] = {**lines[2], "tags": ["group:edge"], "group_color": (220, 60, 60)}
    for kw in ({}, {"lut": GREY, "scalars": _ext()["mod"]}):
        rgb = maxima_rgb(_ext(), lines, 0, colour=(0, 255, 0), **kw)
        assert tuple(rgb[3]) == tuple(rgb[4]) == (220, 60, 60)          # the whole chain of the line
        assert tuple(rgb[0]) != (220, 60, 60)


def test_only_the_shown_maxima_are_painted():
    shown = _ext()["line_id"] != -1
    rgb = maxima_rgb(_ext(), [], 0, colour=(0, 255, 0), lut=GREY, scalars=_ext()["mod"],
                     limits=(1.0, 5.0), shown=shown)
    assert rgb.shape == (5, 3) and rgb[3, 0] == 255 and rgb[0, 0] == 0


def test_a_chain_takes_the_value_of_its_strongest_line():
    """A line's number (its exponent, its weight) reaches every maximum of the chain the line
    passes through at the scale; of two lines on one chain the one with the larger modulus
    there gives it; a chain no line passes through, and an isolated maximum, have none."""
    lines = _lines()[:2]                                   # both on chain 0, moduli 3 and 2
    got = line_values_on_maxima(lines, np.array([0.7, 0.2]), 0, _ext())
    assert got[:3].tolist() == [0.7, 0.7, 0.7]
    assert np.isnan(got[3:]).all()
    lines = _lines()
    got = line_values_on_maxima(lines, np.array([np.nan, 0.2, -0.4]), 0, _ext())
    assert np.isnan(got[:3]).all() and got[3:5].tolist() == [-0.4, -0.4]   # a line without a value gives none


def test_a_line_that_has_ended_gives_nothing_at_a_coarser_scale():
    got = line_values_on_maxima(_lines(), np.array([0.7, 0.2, 0.1]), 1, _ext())
    assert np.isnan(got).all()
