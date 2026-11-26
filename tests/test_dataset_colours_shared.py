# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""A dataset's picture has one set of colours in every view: the dataset's own layer's. The Map and the
Vector view draw the dataset with them; the Raster view does too while the dataset's picture is what an
analysis layer shows, and an edit made there is the dataset's. A product's colours stay its layer's."""
from __future__ import annotations

import pytest

from dynamix.shell.main_window import _display_style_of
from tests.test_roi_shell_flow import plain_window, registered_builtins  # noqa: F401


@pytest.fixture
def analysed(plain_window, qtbot):
    """The dataset's own layer and an analysis layer over it that puts no raster up (chains alone)."""
    win = plain_window
    dataset = win.layer
    win.add_device("wtmm2d")
    qtbot.waitUntil(lambda: win._thread is None and win.layer is not dataset, timeout=60000)
    assert win.layer.parent_id == dataset.layer_id and win._holder_raster_ref is None
    return win, dataset, win.layer


def test_a_colormap_set_under_an_analysis_layer_is_the_datasets(analysed):
    win, dataset, analysis = analysed
    win._on_display_style_changed("colormap", "magma")
    win._on_display_style_changed("stretch", "percent")
    assert dataset.tags["ui.colormap"] == "magma" and "ui.colormap" not in analysis.tags
    assert win.canvas._colormap == "magma" and win.right_panel.cmap_combo.currentText() == "magma"
    assert win._row_content(f"src:{dataset.source_id}").style["colormap"] == "magma"      # the Map's row
    assert win._row_content(f"src:{dataset.source_id}").style["stretch"] == "percent"


def test_the_datasets_colours_follow_it_from_layer_to_layer(analysed, qtbot):
    win, dataset, analysis = analysed
    win.layer_list.select_layer(dataset.layer_id)
    win._on_display_style_changed("colormap", "cividis")
    win.layer_list.select_layer(analysis.layer_id)
    assert win.layer is analysis and win.canvas._colormap == "cividis"
    assert win.right_panel.cmap_combo.currentText() == "cividis"


def test_what_belongs_to_the_overlays_stays_the_analysis_layers(analysed):
    win, dataset, analysis = analysed
    win._on_display_style_changed("line_width", 3.0)
    win._on_display_style_changed("color_extrema", "#ff0000")
    assert "ui.line_width" in analysis.tags and "ui.line_width" not in dataset.tags
    assert analysis.tags["ui.color_extrema"] == "#ff0000" and "ui.color_extrema" not in dataset.tags


def test_a_products_colours_are_its_own_layers(plain_window, qtbot):
    win = plain_window
    dataset = win.layer
    win._on_display_style_changed("colormap", "cividis")
    win.add_device("holder_measure")
    qtbot.waitUntil(lambda: win._thread is None and win._holder_raster_ref is not None, timeout=60000)
    product = win.layer
    assert product.parent_id == dataset.layer_id
    assert win.canvas._colormap == _display_style_of(product)["colormap"]       # its own, the default
    win._on_display_style_changed("colormap", "plasma")
    assert product.tags["ui.colormap"] == "plasma" and dataset.tags["ui.colormap"] == "cividis"
    assert win.canvas._colormap == "plasma"
    assert win._row_content(f"src:{dataset.source_id}").style["colormap"] == "cividis"
    assert win._row_content(f"prod:{product.layer_id}").style["colormap"] == "plasma"
    win.layer_list.select_layer(dataset.layer_id)
    assert win.canvas._colormap == "cividis"
