# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The spectrum registry (``dynamix.model.spectra``, spec 48 §3.2): live rows replaced in place on
publish and kept stale when their layer lands anew, pinned rows as snapshots with the identity
rule, Replace keeping what it superseded, tool states per layer, and the project file's rows."""
from __future__ import annotations

import json

import numpy as np

from dynamix.model.spectra import (
    PartitionFunctions,
    Spectrum,
    SpectrumRegistry,
    ToolState,
    tangent_at,
)


def _identity(layer="L1", window=(1.0, 5.0), **settings):
    return {"tool": {"recipe": "k1", "layer_id": layer, "layer": "A"}, "scale_window": window,
            "fit_mode": "naive", "table": "std", "settings": {"eta": 0.0, **settings}}


def _spectrum(kind="canonical", layer="L1", window=(1.0, 5.0), name="canonical · A", producer=None, **settings):
    h = np.linspace(0.2, 0.8, 7)
    return Spectrum(name=name, full_name=name, kind=kind, h=h, D=2.0 - 4.0 * (h - 0.5) ** 2,
                    identity=_identity(layer, window, **settings),
                    producer=producer or {"window": "construction", "tool": "k1", "table": "std"}, colour="#123456")


def test_publish_updates_the_producers_live_row_in_place_and_lists_it_unseen():
    reg = SpectrumRegistry()
    k1 = reg.publish(_spectrum())
    row = reg.get(k1)
    assert row.state == "live" and row.visible is False and len(reg) == 1
    reg.set_visible(k1, True)
    reg.rename(k1, "mine")
    k2 = reg.publish(_spectrum(window=(2.0, 6.0)))
    assert k2 == k1 and len(reg) == 1
    row = reg.get(k1)
    assert row.scale_window == (2.0, 6.0) and row.visible is True and row.name == "mine" and row.previous is None
    other = reg.publish(_spectrum(kind="histogram", name="hist", producer={"window": "microcanonical"}))
    assert other != k1 and len(reg) == 2
    assert [e.key for e in reg.entries("live")] == [k1, other] and reg.entries("pinned") == []


def test_pin_snapshots_and_identical_pins_update_in_place_while_a_new_window_pins_anew():
    reg = SpectrumRegistry()
    live = reg.publish(_spectrum())
    p1 = reg.pin(live)
    assert p1 != live and reg.get(p1).state == "pinned" and reg.get(p1).visible is True
    assert reg.get(p1).colour == "#123456" and len(reg) == 2
    reg.rename(p1, "first pin")
    p1_again = reg.pin(live)                      # the same fit: the pinned row updated in place
    assert p1_again == p1 and len(reg) == 2 and reg.get(p1).name == "first pin"
    reg.publish(_spectrum(window=(2.0, 6.0)))     # the producer moved its window
    p2 = reg.pin(live)
    assert p2 != p1 and len(reg) == 3
    assert reg.get(p1).scale_window == (1.0, 5.0) and reg.get(p2).scale_window == (2.0, 6.0)
    reg.publish(_spectrum(window=(3.0, 7.0)))     # the live row moves on, the pins do not
    assert reg.get(p1).scale_window == (1.0, 5.0) and reg.get(p2).scale_window == (2.0, 6.0)


def test_replace_updates_the_latest_pin_and_keeps_what_it_superseded():
    reg = SpectrumRegistry()
    live = reg.publish(_spectrum())
    p1 = reg.pin(live)
    reg.rename(p1, "named")
    latest = reg.latest_of("canonical", {"window": "construction", "tool": "k1", "table": "std"})
    assert latest == p1
    new = _spectrum(window=(2.0, 6.0), eta=0.5)
    key = reg.replace(latest, new)
    assert key == p1 and len(reg) == 2
    row = reg.get(p1)
    assert row.name == "named" and row.scale_window == (2.0, 6.0) and row.state == "pinned"
    assert row.previous["scale_window"] == [1.0, 5.0] and row.previous["settings"] == {"eta": 0.0}
    assert sorted(row.previous["changed"]) == ["scale_window", "settings"]
    assert json.loads(json.dumps(row.record()))["previous"]["changed"] == ["scale_window", "settings"]
    # a replace that lands on another pin's fit keeps the earlier row and drops the later one
    p_other = reg.add(_spectrum(window=(4.0, 8.0)))
    assert len(reg) == 3
    reg.replace(p_other, _spectrum(window=(2.0, 6.0), eta=0.5))
    assert len(reg) == 2 and reg.get(p1).scale_window == (2.0, 6.0)


def test_relanding_marks_live_rows_stale_keeps_them_and_the_refit_records_the_change():
    reg = SpectrumRegistry()
    live = reg.publish(_spectrum())
    pin = reg.pin(live)
    other_layer = reg.publish(_spectrum(layer="L2", producer={"window": "construction", "tool": "k1"}))
    assert reg.mark_stale("L1") == [live]
    assert reg.get(live).stale is True and reg.get(pin).stale is False and reg.get(other_layer).stale is False
    assert len(reg) == 3                          # kept, not dropped
    refit = reg.publish(_spectrum(eta=0.25))
    assert refit == live and reg.get(live).stale is False
    assert reg.get(live).previous["changed"] == ["settings"] and reg.get(live).previous["settings"] == {"eta": 0.0}
    again = reg.publish(_spectrum(eta=0.25))
    assert again == live and reg.get(live).previous is None   # a plain refit records nothing


def test_display_state_symbology_type_and_one_tangent():
    reg = SpectrumRegistry()
    k = reg.add(_spectrum())
    reg.set_symbology(k, {"marker": "d", "line": "none"})
    reg.set_type(k, "measure")
    reg.set_colour(k, "#000000")
    reg.set_show_errors(k, False)
    row = reg.get(k)
    assert row.symbology.marker == "d" and row.symbology.line == "none" and row.type == "measure"
    assert row.colour == "#000000" and row.show_errors is False
    reg.set_tangent(k, tangent_at(row, 1.0))
    assert row.tangent["q_c"] == 1.0 and row.show_tangent is True
    reg.set_tangent(k, tangent_at(row, 2.0))      # one tangent: the second replaces the first
    assert row.tangent["q_c"] == 2.0
    reg.set_tangent(k, None)
    assert row.tangent is None and row.show_tangent is False
    k2 = reg.add(_spectrum(kind="histogram", name="hist"))
    reg.move(k2, -1)
    assert [e.key for e in reg.entries()] == [k2, k]
    reg.remove(k2)
    assert [e.key for e in reg.entries()] == [k]


def test_tool_state_is_kept_per_layer_and_tool_and_goes_stale_with_the_layer():
    reg = SpectrumRegistry()
    pf = PartitionFunctions(kind="wtmm", q=[0.0, 1.0], log2_a=[1.0, 2.0, 3.0], tables={"Z": np.ones((2, 3))})
    reg.set_tool_state(ToolState("generalized", "L1", settings={"q max": 5}, partition_functions=pf,
                                 spectrum=_spectrum(), geometry=b"geom"))
    reg.set_tool_state(ToolState("generalized", "L2", settings={"q max": 3}))
    st = reg.tool_state("L1", "generalized")
    assert st.settings == {"q max": 5} and st.partition_functions is pf and st.geometry == b"geom"
    assert reg.tool_state("L1", "structure_functions") is None
    reg.mark_stale("L1")
    assert reg.tool_state("L1", "generalized").stale is True and reg.tool_state("L2", "generalized").stale is False
    reg.forget_tool_states("L1")
    assert reg.tool_state("L1", "generalized") is None and reg.tool_state("L2", "generalized") is not None


def test_pinned_rows_round_trip_through_the_project_file_and_removed_rows_are_absent():
    reg = SpectrumRegistry()
    live = reg.publish(_spectrum())
    p1 = reg.pin(live)
    reg.rename(p1, "kept")
    p2 = reg.add(_spectrum(window=(2.0, 6.0), name="dropped"))
    reg.remove(p2)
    rows = json.loads(json.dumps(reg.saved()))
    assert [r["name"] for r in rows] == ["kept"]           # the live row and the removed row are absent
    other = SpectrumRegistry()
    keys = other.load_saved(rows)
    back = other.get(keys[0])
    assert back.state == "pinned" and back.name == "kept" and back.renamed and back.same_fit_as(reg.get(p1))
    assert np.allclose(back.D, reg.get(p1).D) and back.colour == "#123456"
    assert other.latest_of("canonical", {"window": "construction", "tool": "k1", "table": "std"}) == keys[0]


def test_a_saved_row_with_a_legacy_set_name_loads_under_the_current_one():
    """The sample sets were renamed after the literature (chains along an edge, maxima lines across
    scales): a project saved before carries the old names in a row's table and settings, mapped at load."""
    from dynamix.model.samples import CHAINS_SUP, LEGACY_SET_NAMES, set_name
    from dynamix.model.spectra import Spectrum

    assert set_name("WTMMM (chains w/sup)") == CHAINS_SUP and set_name("leaders") == "leaders" and set_name(None) is None
    row = Spectrum(name="x", full_name="x", kind="canonical", h=[0.1, 0.2], D=[1.0, 1.5],
                   identity={"tool": {}, "table": "WTMMM (chains w/sup)", "settings": {"set": "WTMMM (chains; no sup)"}},
                   producer={"window": "w", "tool": {}, "table": "WTMM (complete h-chains) (experimental)"})
    saved = row.saved()
    assert saved["identity_full"]["table"] == "WTMMM (chains w/sup)"            # kept as given
    again = Spectrum.from_saved(saved)
    assert again.identity["table"] == CHAINS_SUP
    assert again.identity["settings"]["set"] == LEGACY_SET_NAMES["WTMMM (chains; no sup)"]
    assert again.producer["table"] == LEGACY_SET_NAMES["WTMM (complete h-chains) (experimental)"]
