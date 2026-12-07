# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The one painter of the maxima: a single colour or a ramp over a number each maximum carries,
the negative colour under a single colour, a group's colour over either."""
import numpy as np
import pytest

from dynamix.geo.extrema_draw import (EXTREMA_BY, line_values_on_maxima, maxima_rgb, maxima_scalars,
                                      ramp_rgb)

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


def test_the_ramps_own_limits_are_those_of_every_maximum_whatever_is_shown():
    shown = _ext()["line_id"] != -1                                  # the isolated modulus 9 hidden
    rgb = maxima_rgb(_ext(), [], 0, colour=(0, 255, 0), lut=GREY, scalars=_ext()["mod"], shown=shown)
    everything = maxima_rgb(_ext(), [], 0, colour=(0, 255, 0), lut=GREY, scalars=_ext()["mod"])
    assert rgb.tolist() == everything[:5].tolist() and rgb[3, 0] < 255


def test_a_negative_maximum_without_a_number_keeps_the_negative_colour_under_a_ramp():
    ext = {**_ext(), "sign": np.array([1, -1, 1, 1, 1, 1])}
    scalars = np.array([1.0, np.nan, 2.0, 3.0, 4.0, 5.0])
    rgb = maxima_rgb(ext, [], 0, colour=(0, 255, 0), negative=(0, 0, 255), lut=GREY, scalars=scalars)
    assert tuple(rgb[1]) == (0, 0, 255) and rgb[0, 0] == rgb[0, 1] == rgb[0, 2]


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


def _result(lines=None):
    return {"extrema": [_ext(), _ext()], "chains": _lines() if lines is None else lines}


def test_the_modulus_is_read_as_its_log2_and_the_sign_as_it_is():
    ext = {**_ext(), "mod": np.array([1.0, 4.0, 0.0, 8.0, 2.0, 0.5]), "sign": np.array([1, -1, 1, 1, -1, 1])}
    got = maxima_scalars({"extrema": [ext], "chains": []}, ext, 0, "modulus")
    assert got[[0, 1, 3, 4, 5]].tolist() == [0.0, 2.0, 3.0, 1.0, -1.0] and np.isnan(got[2])
    assert maxima_scalars({"extrema": [ext]}, ext, 0, "sign").tolist() == [1, -1, 1, 1, -1, 1]
    assert np.isnan(maxima_scalars(_result(), _ext(), 0, "sign")).all()          # no Sign knob, no number


def test_h_is_the_exponent_of_the_chains_line():
    """Each line's own least-squares slope of log2 M on log2 a, on every maximum of its chain."""
    a = np.log2(np.array([1.0, 2.0, 4.0]))
    lines = [{"x": np.array([11, 11, 11]), "y": np.array([5, 5, 5]), "mod": 2.0 ** (0.5 * a),
              "log2_scales": a, "log2_mod": 0.5 * a},
             {"x": np.array([20, 20, 20]), "y": np.array([8, 8, 8]), "mod": 2.0 ** (-0.25 * a),
              "log2_scales": a, "log2_mod": -0.25 * a}]
    got = maxima_scalars(_result(lines), _ext(), 0, "h")
    assert got[:3] == pytest.approx([0.5] * 3) and got[3:5] == pytest.approx([-0.25] * 2) and np.isnan(got[5])


def test_a_weight_or_a_score_is_the_number_handed_per_line():
    for by in ("weight", "score"):
        got = maxima_scalars(_result(), _ext(), 0, by, line_values=np.array([0.1, 0.9, 0.3]))
        assert got[:3].tolist() == [0.1] * 3 and got[3:5].tolist() == [0.3] * 2    # the stronger line of chain 0
        assert np.isnan(maxima_scalars(_result(), _ext(), 0, by)).all()
        assert np.isnan(maxima_scalars(_result(), _ext(), 0, by, line_values=np.zeros(7))).all()   # another result's


def test_a_reduced_results_lines_are_read_at_its_level():
    lines = [{"x": np.array([30, 11]), "y": np.array([20, 5]), "mod": np.array([1.0, 1.0])}]
    reduced = {"extrema": [_ext()], "_scale_idx": 1, "chains": lines}
    got = maxima_scalars(reduced, _ext(), 0, "score", line_values=np.array([0.4]))
    assert got[:3].tolist() == [0.4] * 3 and np.isnan(got[3:]).all()


def test_the_choices_of_by():
    assert EXTREMA_BY == ("modulus", "h", "sign", "weight", "score")
    with pytest.raises(ValueError, match="by"):
        maxima_scalars(_result(), _ext(), 0, "colour")

