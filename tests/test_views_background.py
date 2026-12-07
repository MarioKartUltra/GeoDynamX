# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""One background behind the data on every view: Settings ▸ Background… colours the Raster
canvas, the Map and the Vector scene at once and is kept for the next start; a theme pick sets
it to the theme's surround."""
import pytest


@pytest.fixture
def window(qtbot, clean_registry):
    from dynamix.shell.main_window import MainWindow

    w = MainWindow()
    qtbot.addWidget(w)
    return w


def _ground(widget) -> str:
    return widget.backgroundBrush().color().name()


def test_the_settings_menu_picks_one_background_for_every_view(window, monkeypatch):
    from dynamix.shell.settings import load_settings
    from dynamix.shell.theme import current

    assert _ground(window.canvas) == current().surround             # nothing kept: the theme's
    action = window._background_action
    assert action.text() == "Background…"
    monkeypatch.setattr(window, "_pick_background", lambda initial: None)      # cancelled
    action.trigger()
    assert _ground(window.canvas) == current().surround
    assert "background" not in load_settings().view_options
    seen = []
    monkeypatch.setattr(window, "_pick_background", lambda initial: seen.append(initial) or "#ffffff")
    action.trigger()
    assert seen == [current().surround]                             # the picker opens on the colour in place
    assert _ground(window.canvas) == "#ffffff"
    assert load_settings().view_options["background"] == "#ffffff"
    window._ensure_map_view()                                       # a view built afterwards wears it
    assert _ground(window.map_view.plot) == "#ffffff"
    window._set_views_background("#202830")
    assert _ground(window.canvas) == _ground(window.map_view.plot) == "#202830"


def test_the_background_is_kept_for_the_next_start_and_a_theme_pick_replaces_it(qtbot, window):
    from dynamix.shell.main_window import MainWindow
    from dynamix.shell.settings import load_settings
    from dynamix.shell.theme import Theme, bundled_themes

    window._set_views_background("#ffffff")
    again = MainWindow()
    qtbot.addWidget(again)
    assert _ground(again.canvas) == "#ffffff"
    again._ensure_map_view()
    assert _ground(again.map_view.plot) == "#ffffff"
    grey = Theme.from_json(bundled_themes()["mid_grey"])
    again._dress_views(grey)
    assert _ground(again.canvas) == _ground(again.map_view.plot) == grey.surround
    assert load_settings().view_options["background"] == grey.surround


def test_a_figures_record_names_the_background(window):
    assert window._views_background() is None
    window._set_views_background("#ffffff")
    assert window._views_background() == "#ffffff"
