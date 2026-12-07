# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""RightPanel: the third work-split slot -- the selected dataset's controls, sectioned.

A ``QScrollArea``, not a fixed column: DESIGN.md's per-selection controls accumulate over the
life of this branch -- Display now, the arrangement's mask and group palette later (Tasks 4/5/9)
-- and a fixed layout would eventually run out of room on a laptop screen. ``add_section`` is the
one way anything lands here; the "Display" section uses it, and every later section is added through the identical call, so this module never needs to know what a mask row or a
group palette IS.

**Dependency injection, not an import.** The three Display knobs are built from
``MainWindow._DISPLAY_PARAMS``, but ``main_window.py`` is what constructs a ``RightPanel`` --
importing it back from here would be circular. The same precedent already governs
``DeviceBrowser.set_presets`` (``main_window.py``'s own comment on that call): the params come in
as data through the constructor, and this module stays ignorant of where they came from.

**Wheel discipline.** A ``DragValue`` (or a future slider/combo a later task's section adds) can
eat a wheel event meant for the panel's own scrollbar -- the exact bug EQSelect's
``_PanelWheelFilter`` (``app_window.py:1085-1103``) exists to prevent. ``_WheelRedirect`` below is
DynamiX's own version of the same idea: one instance per panel, installed on the viewport and on
every widget any section ever adds (current or future), so a wheel over ANY control scrolls the
panel instead of nudging a value -- the only way to adjust a knob from in here stays drag, click,
arrow keys or typing, exactly as EQSelect's own docstring states it.
"""
from __future__ import annotations

import json

import numpy as np
from dynamix.core.stretch import BAND_MODES, CENTER_MODES, STRETCHES
from PySide6 import QtCore, QtGui, QtWidgets

from dynamix.shell.canvas import ARROW_COLOR, EXTREMA_COLOR, HCHAIN_COLOR, HCHAIN_NEG_COLOR, VTRAIL_COLOR
from dynamix.shell.knob_widgets import make_control
from dynamix.shell.knobs import control_spec

__all__ = ["RightPanel"]

#: Minimum width: narrow enough that the splitter's widening gesture still means
#: something, wide enough that a DragValue's mono reading never clips. No maximum is ever set --
#: the splitter boundary, not this panel, is what makes it wider.
_MIN_WIDTH = 200

#: The colormap combo's 20 entries -- sequential, diverging, cyclic
#: and terrain families, ported from EQSelect's own dropdown (``app_window.py:186-191``'s
#: ``_CMAPS``) rather than imported: this widget sits outside the ``dynamix/core`` verbatim-copy
#: contract, so it is DynamiX's own code, the same LIST of names.
_CMAPS = (
    "binary_r", "viridis", "plasma", "inferno", "magma", "cividis", "turbo",
    "coolwarm", "RdBu", "Spectral", "seismic", "bwr",
    "gist_earth", "terrain", "ocean", "cubehelix",
    "viridis_r", "plasma_r", "jet", "twilight", "hsv",
)


def _hex(rgb: tuple[int, int, int]) -> str:
    """``(r, g, b)`` -> a lowercase ``"#rrggbb"`` string -- swatch faces start at the canvas's OWN
    defaults (``canvas.py``'s ``HCHAIN_COLOR``/etc.), the same derivation ``main_window.py``'s own
    ``_hex`` performs off the identical constants, so a re-tint of the canvas module moves both
    for free with no second literal to drift out of sync."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)


#: key (matches ``_display_style_of``'s dict and ``ui.<name>`` tag), button label, canvas default.
_SWATCH_SPECS = (
    ("color_hchain", "chains", HCHAIN_COLOR),
    ("color_hchain_neg", "chains (−)", HCHAIN_NEG_COLOR),
    ("color_vtrail", "maxima lines", VTRAIL_COLOR),
    ("color_extrema", "Maxima", EXTREMA_COLOR),
    ("color_arrows", "Arrows", ARROW_COLOR),
)

#: What each swatch colours, in WTMM terms.
_SWATCH_TIPS = {
    "color_hchain": "chains: the modulus maxima (WTMM) at the current scale, connected along "
                    "each edge",
    "color_hchain_neg": "chains (−): the maxima whose scalar transform (the smoother's own, "
                        "operator none) is negative there, when the WTMM's Sign knob marks them; "
                        "the positive ones keep the chains and Maxima colours",
    "color_vtrail": "maxima lines: the maxima of the modulus along the chains (WTMMM), followed "
                    "from scale to scale",
    "color_extrema": "Maxima: the modulus-maxima pixels at the current scale; the isolated ones "
                     "(on no chain) show with Isolated maxima",
    "color_arrows": "Arrows: the gradient arrows along each maximum's argument at the current scale "
                    "(the Gradient arrows choice below)",
}


def _cmap_pixmap(name: str, w: int = 72, h: int = 14) -> QtGui.QPixmap:
    """A ``w``x``h`` horizontal gradient ``QPixmap`` sampled ONCE from matplotlib's colormap
    table for ``name`` -- EQSelect's ``_cmap_pixmap`` (``app_window.py:244-251``), ported. The
    matplotlib import is lazy and lives HERE, the one place this module ever touches it: shell-only,
    and matplotlib is already a dependency of the pyvista-backed viz stack, but no shell module
    imports it at top level."""
    from dynamix.shell.ramps import ramp_colormap

    user = ramp_colormap(name)
    if user is not None:
        rgb = np.asarray(user.getLookupTable(nPts=w, alpha=False), dtype=np.uint8)
    else:
        import matplotlib
        rgb = (matplotlib.colormaps[name](np.linspace(0.0, 1.0, w))[:, :3] * 255).astype(np.uint8)
    row = np.ascontiguousarray(np.repeat(rgb[None, :, :], h, axis=0))     # (h, w, 3), contiguous
    qimg = QtGui.QImage(row.tobytes(), w, h, 3 * w, QtGui.QImage.Format_RGB888)  # QImage copies
    return QtGui.QPixmap.fromImage(qimg)


def _all_cmap_names() -> tuple:
    """The user's own ramps and a separator when there are any, then the curated set (EQSelect's
    own dropdown, unchanged defaults), a separator,
    then EVERY other matplotlib colormap -- reversed (``_r``) variants excluded from the long
    tail to halve the list; any ``_r`` name still works when typed into a project file,
    and the curated set keeps its own ``viridis_r``/``plasma_r`` entries."""
    import matplotlib
    rest = sorted(n for n in matplotlib.colormaps
                  if n not in _CMAPS and not n.endswith("_r"))
    from dynamix.shell.ramps import ramp_names

    mine = tuple(ramp_names())
    return mine + ((None,) if mine else ()) + _CMAPS + (None,) + tuple(rest)


def _make_cmap_combo(names=None) -> QtWidgets.QComboBox:
    """A ``QComboBox`` whose entries each carry a gradient icon beside the colormap's name --
    built with ``currentTextChanged`` left UNCONNECTED: the caller wires it only after every item
    has been added, since connecting first would fire once per ``addItem`` as the box's first
    entry seeds ``currentIndex``."""
    combo = QtWidgets.QComboBox()
    combo.setIconSize(QtCore.QSize(72, 14))
    for name in (_all_cmap_names() if names is None else names):
        if name is None:
            combo.insertSeparator(combo.count())
            continue
        combo.addItem(QtGui.QIcon(_cmap_pixmap(name)), name)
    combo.setMaxVisibleItems(24)              # the long tail scrolls; typing jumps by name
    return combo


class _WheelRedirect(QtCore.QObject):
    """A wheel event over any watched widget scrolls ``scroll_area`` instead of reaching that
    widget -- EQSelect's ``_PanelWheelFilter`` (see module docstring), ported. One instance per
    panel, installed on the viewport and on every control ``add_section`` ever adds. The scroll
    area is its Qt parent, read back from there: an attribute of its own would make a reference
    cycle with the panel that keeps it."""

    def __init__(self, scroll_area: QtWidgets.QScrollArea):
        super().__init__(scroll_area)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QtCore.QEvent.Wheel:
            # A popup (an open combo's list) scrolls itself: the filter reaches it because it is
            # a descendant of a protected control, never because the panel should move.
            window = obj.window() if isinstance(obj, QtWidgets.QWidget) else None
            if window is not None and (window.windowFlags() & QtCore.Qt.WindowType_Mask) == QtCore.Qt.Popup:
                return False
            bar = self.parent().verticalScrollBar()
            bar.setValue(bar.value() - event.angleDelta().y())
            return True                              # consumed: never reaches the control
        return super().eventFilter(obj, event)


class RightPanel(QtWidgets.QScrollArea):
    """The selected dataset's controls, sectioned. ``styleChanged`` carries a Display-knob edit
    out to whoever owns the layer (``MainWindow._on_display_style_changed``, unchanged);
    ``set_style_values`` is the reverse, silent sync a layer switch uses."""

    #: A Display knob moved -- (param name, new value). ``MainWindow`` connects this straight to
    #: its existing ``_on_display_style_changed``, replacing the per-control lambda that used to
    #: do the same job when the three knobs lived in the left panel.
    styleChanged = QtCore.Signal(str, object)
    #: "3-D surface…" clicked -- main_window opens the SurfaceDialog (it owns the layer list;
    #: the resulting choice comes back through the ordinary styleChanged tag-filing path).
    surfaceDialogRequested = QtCore.Signal()
    #: "Slice…" clicked -- main_window opens the LevelsDialog over the DISPLAYED raster's
    #: values (only it knows whether that is the field or a holder_map h-map right now).
    levelsDialogRequested = QtCore.Signal()
    #: "Extrema…" clicked: the main window opens the one control of the layer's maxima.
    extremaWindowRequested = QtCore.Signal()
    #: "Edit ramp…": open the colour-ramp editor on the layer's colormap.
    rampEditorRequested = QtCore.Signal()
    #: "Reconstruct…" clicked -- main_window opens the BandDialog over the result's h-map
    #: (analysis, not display; it needs a holder/band result to exist).
    bandDialogRequested = QtCore.Signal()

    def __init__(self, display_params, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setMinimumWidth(_MIN_WIDTH)               # no setMaximumWidth -- see module docstring

        content = QtWidgets.QWidget()
        self._column = QtWidgets.QVBoxLayout(content)
        self._column.setContentsMargins(6, 6, 6, 6)
        self._column.addStretch(1)          # sections insert above this -- keeps them top-packed
        self.setWidget(content)

        self._wheel_filter = _WheelRedirect(self)
        self.viewport().installEventFilter(self._wheel_filter)

        #: name -> control widget. Same registry name and shape MainWindow has always exposed as
        #: ``self._display_controls`` -- built here now, aliased back onto the window unchanged
        #: (``main_window.py``'s ``__init__``: ``self._display_controls =
        #: self.right_panel._display_controls``).
        self._display_controls: dict[str, QtWidgets.QWidget] = {}
        #: What the window may show or hide by relevance: section frames by TITLE, Display
        #: rows by key -- see :meth:`apply_relevance`.
        self._sections: dict = {}
        self._headings: dict[str, QtWidgets.QLabel] = {}     # retitled by set_section_title
        self._relevant_items: dict = {}
        self._build_display_section(display_params)

    # -- sections ----------------------------------------------------------------------------
    def add_section(self, title: str, widget: QtWidgets.QWidget, *, view_scoped: bool = False,
                    first: bool = False) -> QtWidgets.QFrame:
        """Append a titled section holding ``widget`` (``first``: at the top of the column).

        ``view_scoped`` only ever adds a divider line above the section, visually setting it apart
        from a section like Display that reads as always live -- it does NOT hide, disable, or
        otherwise gate the section's applicability to the active center-stack view; there is no
        visibility-gating consumer of this flag anywhere (confirmed by grep; see
        ``main_window.py``'s own "Groups" section, whose comment records this exact correction).
        Callers choose it purely as a labeling/grouping cue for whichever sections they consider
        conceptually tied to the arrangement view (the mask section, e.g.).
        """
        frame = QtWidgets.QFrame()
        frame.setProperty("view_scoped", view_scoped)
        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(4, 6, 4, 6)
        if view_scoped:
            divider = QtWidgets.QFrame()
            divider.setFrameShape(QtWidgets.QFrame.HLine)
            layout.addWidget(divider)
        heading = QtWidgets.QLabel(title)
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        layout.addWidget(heading)
        layout.addWidget(widget)
        self._headings[title] = heading                 # retitled by set_section_title
        self.protect_from_wheel(frame)
        index = 0 if first else self._column.count() - 1     # top, or before the trailing stretch
        self._column.insertWidget(index, frame)
        self._sections[title] = frame
        return frame

    def set_section_title(self, key: str, text: str) -> None:
        """Retitle the section added under ``key`` (the Device section names the step it shows);
        an unknown key raises KeyError."""
        self._headings[key].setText(text)

    def apply_relevance(self, relevance: dict) -> None:
        """Show only what applies: ``relevance`` maps a section TITLE or a Display-row key
        (``knob:<param>``, ``colormap``, ``colorbar``, ``stretch``, ``center_mode``,
        ``reconstruct``, ``swatches``, ``swatch:<key>``, ``trails``, ``arrows``, ``hillshade``,
        ``surface``, ``depth``) to visible. Names it does not mention keep their current state."""
        for key, visible in relevance.items():
            widget = self._sections.get(key) or self._relevant_items.get(key)
            if widget is not None:
                widget.setVisible(bool(visible))

    def protect_from_wheel(self, widget: QtWidgets.QWidget) -> None:
        """Install the wheel filter on ``widget`` and every current descendant -- a section built
        elsewhere (``main_window.py``, a future task's own module) hands in a widget this panel
        has never seen before, so the filter cannot rely on having been installed at construction
        time the way the viewport's own is."""
        widget.installEventFilter(self._wheel_filter)
        for child in widget.findChildren(QtWidgets.QWidget):
            child.installEventFilter(self._wheel_filter)

    # -- Display section (relocated from the left panel, plumbing unchanged) ---------

    def _build_display_section(self, display_params) -> None:
        """The Display knobs, built exactly as they were in the left panel's old
        ``display_row`` -- same ``make_control(control_spec(p), p.default)`` call, same
        mini-label-over-control column, same registry dict. Only the parent (a section frame
        here, a bare ``QFrame`` there) and the outward wiring (``styleChanged`` instead of a
        direct ``_on_display_style_changed`` lambda) changed.

        Three more rows follow these three knobs, in this
        SAME section (``add_section`` only ever takes one widget, so everything below is packed
        into one ``container`` first): the colormap combo, the three color swatches, and the
        trails checkbox. All four groups ride the identical ``styleChanged`` signal into
        ``MainWindow._on_display_style_changed`` -- no second data path.
        """
        container = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(container)
        column.setContentsMargins(0, 0, 0, 0)

        row = QtWidgets.QFrame()
        row_layout = QtWidgets.QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        for p in display_params:
            knob_widget = QtWidgets.QWidget()
            knob_column = QtWidgets.QVBoxLayout(knob_widget)
            knob_column.setContentsMargins(0, 0, 0, 0)
            self._relevant_items[f"knob:{p.name}"] = knob_widget
            mini = QtWidgets.QLabel(p.label or p.name)
            mini.setProperty("muted", "true")
            knob_column.addWidget(mini)
            control = make_control(control_spec(p), p.default)
            control.valueChanged.connect(
                lambda value, name=p.name: self.styleChanged.emit(name, value))
            knob_column.addWidget(control)
            self._display_controls[p.name] = control
            row_layout.addWidget(knob_widget)
        column.addWidget(row)

        for key, widget in (("colormap", self._build_cmap_row()),
                            ("stretch", self._build_stretch_row()),
                            ("swatches", self._build_swatch_row())):
            self._relevant_items[key] = widget
            column.addWidget(widget)
            if key == "colormap":
                # The colour bar of the raster on the canvas, in the figure and its export.
                self.colorbar_check = QtWidgets.QCheckBox("Colour bar")
                self.colorbar_check.setToolTip(
                    "A colour bar for this layer's raster on the canvas and in its exports: the "
                    "ramp, the stretch, the slice or Bands and the centre as painted, titled with "
                    "the quantity and units (right-click it for side, size and title)")
                self.colorbar_check.toggled.connect(
                    lambda checked: self.styleChanged.emit("colorbar", checked))
                column.addWidget(self.colorbar_check)
                self._relevant_items["colorbar"] = self.colorbar_check
        self._relevant_items["reconstruct"] = self.band_button
        self._relevant_items["extrema"] = self.extrema_button
        for key, button in self._swatch_buttons.items():
            self._relevant_items[f"swatch:{key}"] = button
        self.trails_check = QtWidgets.QCheckBox("Show maxima lines")
        self.trails_check.setToolTip("maxima lines on the Raster tab and the Map; the same switch as "
                                     "the layer's maxima lines row in the Layers panel")
        self.trails_check.toggled.connect(
            lambda checked: self.styleChanged.emit("show_trails", checked))
        column.addWidget(self.trails_check)
        self._relevant_items["trails"] = self.trails_check
        # The microcanonical tools' ladder of wavelets over the raster (the wavelet cascade).
        self.cascade_check = QtWidgets.QCheckBox("Wavelet cascade")
        self.cascade_check.toggled.connect(
            lambda checked: self.styleChanged.emit("wavelet_cascade", checked))
        column.addWidget(self.cascade_check)
        self._relevant_items["wavelet_cascade"] = self.cascade_check
        # The isolated maxima (no chain): off by default, they clutter the picture.
        self.isolated_check = QtWidgets.QCheckBox("Isolated maxima")
        self.isolated_check.toggled.connect(
            lambda checked: self.styleChanged.emit("show_isolated", checked))
        column.addWidget(self.isolated_check)
        self._relevant_items["isolated"] = self.isolated_check
        # Gradient arrows along each maximum's argument, at the current scale.
        arrows_row = QtWidgets.QWidget()
        arrows_lay = QtWidgets.QHBoxLayout(arrows_row)
        arrows_lay.setContentsMargins(0, 0, 0, 0)
        arrows_lay.addWidget(QtWidgets.QLabel("Gradient arrows"))
        self.arrows_combo = QtWidgets.QComboBox()
        for mode, label in (("off", "off"), ("wtmmm", "on WTMMM"), ("all", "on all maxima")):
            self.arrows_combo.addItem(label, mode)
        self.arrows_combo.currentIndexChanged.connect(
            lambda _i: self.styleChanged.emit("arrows", self.arrows_combo.currentData()))
        arrows_lay.addWidget(self.arrows_combo, 1)
        column.addWidget(arrows_row)
        self._relevant_items["arrows"] = arrows_row
        # Hillshade: the raster shaded by the Sun az / Sun alt / Vert. exag. knobs
        # above, on the canvas and on the drape. Same styleChanged path as everything here.
        self.hillshade_check = QtWidgets.QCheckBox("Hillshade")
        self.hillshade_check.toggled.connect(
            lambda checked: self.styleChanged.emit("hillshade", checked))
        column.addWidget(self.hillshade_check)
        self._relevant_items["hillshade"] = self.hillshade_check
        # 3-D surface: in the Vector/Globe views the raster stands up with z = a chosen
        # HEIGHT SOURCE -- this layer's own values, or another loaded raster's (the drape
        # case: an h(x) layer standing on a DEM). The whole choice (off / same / other+which)
        # lives in a dialog main_window owns (it knows the layer list; this panel deliberately
        # does not), opened from this button; the button label mirrors the current state via
        # set_style_values.
        self.surface_button = QtWidgets.QPushButton("3-D surface…")
        self.surface_button.clicked.connect(self.surfaceDialogRequested.emit)
        column.addWidget(self.surface_button)
        self._relevant_items["surface"] = self.surface_button
        self.depth_check = QtWidgets.QCheckBox("Depth positive (flip sign)")
        self.depth_check.toggled.connect(
            lambda checked: self.styleChanged.emit("depth_positive", checked))
        column.addWidget(self.depth_check)
        self._relevant_items["depth"] = self.depth_check

        self.add_section("Display", container)

    def _build_cmap_row(self) -> QtWidgets.QWidget:
        """The colormap combo, mini-labelled like the three knobs above it. Built with all 20
        entries in place before ``currentTextChanged`` is connected (see ``_make_cmap_combo``'s
        own docstring), so populating it never itself proposes an edit."""
        row = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        mini = QtWidgets.QLabel("Colormap")
        mini.setProperty("muted", "true")
        layout.addWidget(mini)
        self.cmap_combo = _make_cmap_combo()
        self.cmap_combo.currentTextChanged.connect(
            lambda name: self.styleChanged.emit("colormap", name))
        cmap_row = QtWidgets.QHBoxLayout()
        cmap_row.addWidget(self.cmap_combo, 1)
        self.ramp_button = QtWidgets.QPushButton("Edit ramp…")
        self.ramp_button.setToolTip("Make or change a colour ramp of your own, starting from this "
                                    "colormap; your ramps head the list in every project")
        self.ramp_button.clicked.connect(self.rampEditorRequested.emit)
        cmap_row.addWidget(self.ramp_button)
        layout.addLayout(cmap_row)
        return row

    def refresh_colormaps(self) -> None:
        """Rebuild the colormap list (the user's ramps changed), keeping the current entry."""
        current = self.cmap_combo.currentText()
        fresh = _make_cmap_combo()
        self.cmap_combo.blockSignals(True)
        self.cmap_combo.clear()
        for i in range(fresh.count()):
            if not fresh.itemText(i):
                self.cmap_combo.insertSeparator(self.cmap_combo.count())
            else:
                self.cmap_combo.addItem(fresh.itemIcon(i), fresh.itemText(i))
        self.cmap_combo.setCurrentText(current)
        self.cmap_combo.blockSignals(False)
        fresh.deleteLater()

    def _build_stretch_row(self) -> QtWidgets.QWidget:
        """Stretch: which contrast stretch colours the raster (``core.stretch``);
        the Clip % knob above feeds the ``percent`` mode. Same styleChanged path as the colormap."""
        row = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        mini = QtWidgets.QLabel("Stretch")
        mini.setProperty("muted", "true")
        layout.addWidget(mini)
        self.stretch_combo = QtWidgets.QComboBox()
        for name in STRETCHES:
            self.stretch_combo.addItem(name)
        self.levels_edit = QtWidgets.QLineEdit()
        self.levels_edit.setPlaceholderText("levels: 5  or  -0.5, 0, 0.8")
        self.levels_edit.setToolTip(
            "Density slice (ENVI): a class count (quantile slices) or comma-separated data-unit "
            "breaks — e.g. h boundaries. Replaces the stretch while set; empty = off.")
        self.levels_edit.editingFinished.connect(
            lambda: self.styleChanged.emit("levels", self.levels_edit.text().strip()))
        self.stretch_combo.currentTextChanged.connect(
            lambda name: self.styleChanged.emit("stretch", name))
        layout.addWidget(self.stretch_combo)
        # A diverging ramp's centre mode and value, under the stretch whose limits the centre
        # splits: the Centre knob is built with the other display knobs and laid out in this row.
        centre_row = QtWidgets.QHBoxLayout()
        self.center_mode_combo = QtWidgets.QComboBox()
        for name in CENTER_MODES:
            self.center_mode_combo.addItem(name)
        self.center_mode_combo.setToolTip(
            "Diverging ramp: where its middle colour goes. none: the stretch's limits as for any "
            "ramp; value: on the centre value, each side reaching its own limit; symmetric: on "
            "the centre value, limits centre ± the larger departure; auto: value when the data "
            "lie on both sides of the centre, none otherwise")
        self.center_mode_combo.currentTextChanged.connect(
            lambda name: self.styleChanged.emit("center_mode", name))
        centre_row.addWidget(self.center_mode_combo)
        centre = self._relevant_items.get("knob:center")
        if centre is not None:
            centre.setToolTip("Diverging ramp: the data value its middle colour marks")
            centre_row.addWidget(centre, 1)
        layout.addLayout(centre_row)
        self._relevant_items["center_mode"] = self.center_mode_combo
        self.bands_combo = QtWidgets.QComboBox()
        for name in BAND_MODES:
            self.bands_combo.addItem(name)
        self.bands_combo.setToolTip(
            "Bands: colour by level sets, every Δ data units — alternate flips black/white with "
            "binary_r, wave rises and falls, cycle steps through K colours. Off = the stretch.")
        self.bands_combo.currentTextChanged.connect(
            lambda name: self.styleChanged.emit("bands", name))
        layout.addWidget(self.bands_combo)
        levels_row = QtWidgets.QHBoxLayout()
        levels_row.addWidget(self.levels_edit, 1)
        self.slice_button = QtWidgets.QPushButton("Slice…")
        self.slice_button.setToolTip("Edit class bounds and colors on a histogram of the "
                                     "displayed values (ENVI density slice — display only)")
        self.slice_button.clicked.connect(self.levelsDialogRequested.emit)
        levels_row.addWidget(self.slice_button)
        self.extrema_button = QtWidgets.QPushButton("Extrema…")
        self.extrema_button.setToolTip("How this layer's maxima are drawn on every view: a single colour or a "
                                       "ramp, the arrows, the isolated maxima, the maxima lines")
        self.extrema_button.clicked.connect(self.extremaWindowRequested.emit)
        levels_row.addWidget(self.extrema_button)
        self.band_button = QtWidgets.QPushButton("Reconstruct…")
        self.band_button.setToolTip("Pick an h band on the exponent histogram and reconstruct "
                                    "from it (band_recon — analysis, separate from coloring)")
        self.band_button.clicked.connect(self.bandDialogRequested.emit)
        levels_row.addWidget(self.band_button)
        layout.addLayout(levels_row)
        return row

    def _build_swatch_row(self) -> QtWidgets.QWidget:
        """The three color swatches -- a plain ``QPushButton`` per key, its face colored via
        stylesheet, its text carrying the label (no separate mini-label column: the design's "labels H chains / V trails / Extrema" names the BUTTON text, not a widget above it)."""
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self._swatch_buttons: dict[str, QtWidgets.QPushButton] = {}
        #: The color a swatch would open ``QColorDialog`` on next -- kept alongside the button's
        #: own stylesheet (rather than parsed back out of it) so ``_on_swatch_clicked`` never has
        #: to reverse-parse CSS.
        self._swatch_colors: dict[str, str] = {}
        for key, label, default_rgb in _SWATCH_SPECS:
            default_hex = _hex(default_rgb)
            button = QtWidgets.QPushButton(label)
            button.setToolTip(_SWATCH_TIPS[key])
            button.setStyleSheet(f"background-color: {default_hex}")
            button.clicked.connect(lambda checked=False, k=key: self._on_swatch_clicked(k))
            self._swatch_buttons[key] = button
            self._swatch_colors[key] = default_hex
            layout.addWidget(button)
        return row

    def _pick_color(self, initial: str) -> str | None:
        """Wraps ``QColorDialog.getColor`` -- the ONE seam through which a swatch click ever
        reaches the real (blocking, platform-native) dialog. Tests monkeypatch this method
        directly rather than drive the dialog itself; nothing else in this class opens it."""
        color = QtWidgets.QColorDialog.getColor(QtGui.QColor(initial), self)
        return color.name() if color.isValid() else None

    def _on_swatch_clicked(self, key: str) -> None:
        chosen = self._pick_color(self._swatch_colors[key])
        if chosen is None:                      # dialog cancelled -- nothing changes, nothing emits
            return
        self._swatch_colors[key] = chosen
        self._swatch_buttons[key].setStyleSheet(f"background-color: {chosen}")
        self.styleChanged.emit(key, chosen)

    # -- sync ----------------------------------------------------------------------------------
    def set_style_values(self, style: dict) -> None:
        """Non-emitting: show ``style`` on every Display control without proposing an edit -- the
        ``_sync_display_controls`` hook a layer switch uses. Safe by ``DragValue.set_value``'s
        own guard-against-feedback-loop contract (``knob_widgets.py``): it updates the display
        only, never calling back into ``valueChanged``. The combo and checkbox extend the same
        contract by hand (``blockSignals`` around the programmatic set); the swatches need no
        such guard -- ``setStyleSheet`` emits nothing Qt-side to begin with."""
        for name, control in self._display_controls.items():
            if name in style:               # a partial style (tests, older callers) leaves a knob as is
                control.set_value(style[name])
        self.cmap_combo.blockSignals(True)
        self.cmap_combo.setCurrentText(style["colormap"])
        self.cmap_combo.blockSignals(False)
        for key, button in self._swatch_buttons.items():
            hex_value = style.get(key)
            if hex_value is None:                 # a style without this swatch's key leaves its colour
                continue
            button.setStyleSheet(f"background-color: {hex_value}")
            self._swatch_colors[key] = hex_value
        self.trails_check.blockSignals(True)
        self.trails_check.setChecked(style["show_trails"])
        self.trails_check.blockSignals(False)
        self.cascade_check.blockSignals(True)
        self.cascade_check.setChecked(style.get("wavelet_cascade", True))
        self.cascade_check.blockSignals(False)
        self.isolated_check.blockSignals(True)
        self.isolated_check.setChecked(style.get("show_isolated", False))
        self.isolated_check.blockSignals(False)
        self.arrows_combo.blockSignals(True)
        self.arrows_combo.setCurrentIndex(max(self.arrows_combo.findData(
            style.get("arrows", "off")), 0))
        self.arrows_combo.blockSignals(False)
        self.hillshade_check.blockSignals(True)
        self.hillshade_check.setChecked(bool(style.get("hillshade", False)))
        self.hillshade_check.blockSignals(False)
        self.stretch_combo.blockSignals(True)
        self.stretch_combo.setCurrentText(style.get("stretch", "linear"))
        self.stretch_combo.blockSignals(False)
        self.center_mode_combo.blockSignals(True)
        self.center_mode_combo.setCurrentText(style.get("center_mode", "auto"))
        self.center_mode_combo.blockSignals(False)
        self.colorbar_check.blockSignals(True)
        self.colorbar_check.setChecked(bool(style.get("colorbar", False)))
        self.colorbar_check.blockSignals(False)
        self.bands_combo.blockSignals(True)
        self.bands_combo.setCurrentText(style.get("bands", "off"))
        self.bands_combo.blockSignals(False)
        self.levels_edit.blockSignals(True)
        self.levels_edit.setText(style.get("levels", ""))
        self.levels_edit.blockSignals(False)
        self.depth_check.blockSignals(True)
        self.depth_check.setChecked(bool(style.get("depth_positive", False)))
        self.depth_check.blockSignals(False)
        # The surface button mirrors state in its label (a button has no checked state to sync;
        # the "other" arm shows the source generically -- only main_window knows layer names).
        if not style.get("surface", False):
            label = "3-D surface: off…"
        elif style.get("surface_source", "same") == "same":
            label = "3-D surface: same dataset…"
        else:
            label = "3-D surface: other dataset…"
        self.surface_button.setText(label)


def _applies(param, values: dict) -> bool:
    """Whether ``param``'s ``active_when`` holds for ``values`` (always, without one)."""
    cond = getattr(param, "active_when", None)
    if cond is None:
        return True
    conds = (cond,) if isinstance(cond[0], str) else cond     # one pair, or several
    return all(values.get(other) in allowed for other, allowed in conds)


class LevelTable(QtWidgets.QWidget):
    """Which maxima each level of the M–Z transform gives the reconstruction: per level a state
    (all, own, near, coder, predict, open; ``core.mz_lastwave.select``) and the level it borrows
    from, the §IX preset, and a reading of the level on show. It edits the ``recon_levels`` JSON
    and emits the whole text on every change (the per-level filter settings it carries pass
    through untouched); :meth:`set_levels` shows one without emitting."""

    levelsChanged = QtCore.Signal(str)
    STATES = ("all", "own", "near", "coder", "predict", "open")
    _BORROWS = ("near", "coder", "predict")

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._grid = QtWidgets.QGridLayout()
        self._grid.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self._grid)
        self.preset_button = QtWidgets.QPushButton("§IX preset")
        self.preset_button.setToolTip(
            "Mallat & Zhong's coding mode: level 2 keeps its own selection, levels 1 and 3 take "
            "its positions with their own values (coder), coarser levels keep all their maxima; "
            "the paper codes with J = 3")
        self.preset_button.clicked.connect(self._on_preset)
        outer.addWidget(self.preset_button)
        self.reading = QtWidgets.QLabel("")
        self.reading.setProperty("reading", "true")
        self.reading.setProperty("muted", "true")
        self.reading.setWordWrap(True)
        outer.addWidget(self.reading)
        self.rows: list = []
        self._data: dict = {}
        self._loading = False

    def set_levels(self, J: int, text: str, shown: int | None = None, reading: str = "") -> None:
        """Show levels 1..``J`` of the ``recon_levels`` ``text`` (the level on show, ``shown``,
        in bold), non-emitting."""
        self._loading = True
        try:
            try:
                self._data = json.loads(text) if text else {}
            except ValueError:
                self._data = {}
            if len(self.rows) != J:
                self._build(J)
            levels = self._data.get("levels", {})
            default = 2 if J >= 2 else 1
            for l, (label, state, source) in enumerate(self.rows, 1):
                entry = levels.get(str(l), {})
                name = entry.get("state", "own")
                state.setCurrentIndex(self.STATES.index(name if name in self.STATES else "own"))
                source.setCurrentIndex(min(max(int(entry.get("source", default)), 1), J) - 1)
                source.setEnabled(state.currentData() in self._BORROWS)
                font = label.font()
                font.setBold(l == shown)
                label.setFont(font)
            self.reading.setText(reading)
        finally:
            self._loading = False

    def _build(self, J: int) -> None:
        for label, state, source in self.rows:
            for w in (label, state, source):
                self._grid.removeWidget(w)
                w.setParent(None)
                w.deleteLater()
        self.rows = []
        for l in range(1, J + 1):
            label = QtWidgets.QLabel(f"{2 ** l} px")
            state = QtWidgets.QComboBox()
            for name in self.STATES:
                state.addItem(name, name)
            source = QtWidgets.QComboBox()
            for s in range(1, J + 1):
                source.addItem(f"from {2 ** s} px", s)
            state.currentIndexChanged.connect(self._emit)
            source.currentIndexChanged.connect(self._emit)
            self._grid.addWidget(label, l - 1, 0)
            self._grid.addWidget(state, l - 1, 1)
            self._grid.addWidget(source, l - 1, 2)
            self.rows.append((label, state, source))

    def _emit(self, *_args) -> None:
        if self._loading:
            return
        levels = {}
        for l, (_label, state, source) in enumerate(self.rows, 1):
            levels[str(l)] = {"state": state.currentData(), "source": source.currentData()}
            source.setEnabled(state.currentData() in self._BORROWS)
        self._data = {**self._data, "levels": levels}
        self.levelsChanged.emit(json.dumps(self._data, sort_keys=True, separators=(",", ":")))

    def _on_preset(self) -> None:
        self._loading = True
        try:
            for l, (_label, state, source) in enumerate(self.rows, 1):
                name = "own" if l == 2 else "coder" if l in (1, 3) else "all"
                state.setCurrentIndex(self.STATES.index(name))
                source.setCurrentIndex(min(2, len(self.rows)) - 1)
        finally:
            self._loading = False
        self._emit()


class ReconstructionPanel(QtWidgets.QWidget):
    """The Reconstruction section: a step's ``section="reconstruction"`` knobs, **Run**, **Stop**
    and a reading of what the recon row draws.

    :meth:`set_params` draws the knobs (rebuilt only when the set of params changes) and shows
    their values without emitting; a knob whose ``active_when`` does not hold is hidden, since it
    does not apply. A knob edit leaves as ``paramChanged``; the window writes it through the
    step's own box, so this widget holds no param state of its own."""

    paramChanged = QtCore.Signal(str, object)
    levelsChanged = QtCore.Signal(str)
    runRequested = QtCore.Signal()
    stopRequested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._knobs = QtWidgets.QGridLayout()
        self._knobs.setContentsMargins(0, 0, 0, 0)
        self._knobs.setHorizontalSpacing(10)
        outer.addLayout(self._knobs)
        self.levels = LevelTable(self)
        self.levels.levelsChanged.connect(self.levelsChanged.emit)
        outer.addWidget(self.levels)
        self.controls: dict[str, QtWidgets.QWidget] = {}
        self._cells: dict[str, QtWidgets.QWidget] = {}
        self._names: tuple = ()
        buttons = QtWidgets.QHBoxLayout()
        self.run_button = QtWidgets.QPushButton("Run")
        self.run_button.clicked.connect(self.runRequested.emit)
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.setToolTip("stop the compute in flight; a stopped reconstruction "
                                    "caches nothing and the preview stays")
        self.stop_button.clicked.connect(self.stopRequested.emit)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        outer.addLayout(buttons)
        self.readout = QtWidgets.QLabel("")
        self.readout.setProperty("reading", "true")
        self.readout.setProperty("muted", "true")
        outer.addWidget(self.readout)

    def set_params(self, params, values: dict) -> bool:
        """Show ``params`` (``Param`` declarations, in order) at ``values`` (the step's full
        param dict), non-emitting. Returns True when the knobs were rebuilt (a new set of
        params), so the caller can protect the new widgets from the wheel."""
        names = tuple(p.name for p in params)
        rebuilt = names != self._names
        if rebuilt:
            self._build(params, values)
        shown = []
        for p in params:
            self.controls[p.name].set_value(values[p.name])
            self._knobs.removeWidget(self._cells[p.name])
            if _applies(p, values):
                shown.append(p.name)
            else:
                self._cells[p.name].setVisible(False)
        for i, name in enumerate(shown):              # two per row, no gaps where one hides
            self._knobs.addWidget(self._cells[name], i // 2, i % 2)
            self._cells[name].setVisible(True)
        return rebuilt

    def _build(self, params, values: dict) -> None:
        for cell in self._cells.values():
            self._knobs.removeWidget(cell)
            cell.setParent(None)
            cell.deleteLater()
        self.controls, self._cells = {}, {}
        for p in params:
            cell = QtWidgets.QWidget(self)
            column = QtWidgets.QVBoxLayout(cell)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(0)
            mini = QtWidgets.QLabel(p.label or p.name)
            mini.setProperty("muted", "true")
            column.addWidget(mini)
            control = make_control(control_spec(p), values[p.name])
            control.valueChanged.connect(
                lambda value, name=p.name: self.paramChanged.emit(name, value))
            column.addWidget(control)
            self.controls[p.name] = control
            self._cells[p.name] = cell
        self._names = tuple(p.name for p in params)

    def visible_knobs(self) -> tuple:
        """The names of the knobs that apply (not hidden), in declaration order."""
        return tuple(n for n in self._names if not self._cells[n].isHidden())

    def set_run(self, enabled: bool, tooltip: str) -> None:
        self.run_button.setEnabled(enabled)
        self.run_button.setToolTip(tooltip)

    def set_reading(self, text: str) -> None:
        self.readout.setText(text)


class DevicePanel(QtWidgets.QWidget):
    """The inspector's Device section: the knobs it is handed, basic ones open, advanced ones
    under a collapsed toggle, or open when there is no basic one to fold them under (the window
    hands it a step's knobs the strip does not show). Built the way ReconstructionPanel builds
    knobs; an edit leaves as ``paramChanged`` and the window writes it through the step's own
    path, so this widget holds no param state of its own."""
    paramChanged = QtCore.Signal(str, object)
    applyRequested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._basic = QtWidgets.QGridLayout()
        self._basic.setContentsMargins(0, 0, 0, 0)
        self._basic.setHorizontalSpacing(10)
        outer.addLayout(self._basic)
        self.advanced_button = QtWidgets.QToolButton()
        self.advanced_button.setText("Advanced")
        self.advanced_button.setCheckable(True)
        self.advanced_button.setArrowType(QtCore.Qt.RightArrow)
        self.advanced_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.advanced_button.toggled.connect(self._toggle_advanced)
        outer.addWidget(self.advanced_button)
        self._advanced_host = QtWidgets.QWidget()
        self._advanced = QtWidgets.QGridLayout(self._advanced_host)
        self._advanced.setContentsMargins(0, 0, 0, 0)
        self._advanced.setHorizontalSpacing(10)
        self._advanced_host.setVisible(False)
        outer.addWidget(self._advanced_host)
        self.work_label = QtWidgets.QLabel("")
        self.work_label.setWordWrap(True)
        self.work_label.setProperty("reading", "true")
        outer.addWidget(self.work_label)
        self.apply_button = QtWidgets.QPushButton("Apply analysis changes")
        self.apply_button.clicked.connect(self.applyRequested.emit)
        outer.addWidget(self.apply_button)
        self.controls: dict[str, QtWidgets.QWidget] = {}
        self._cells: dict[str, QtWidgets.QWidget] = {}
        self._names: tuple = ()
        self._schema = {}
        self._values = {}
        self.set_actions({})
        self.set_pending(False)

    def set_actions(self, actions: dict) -> None:
        """Explain downstream work without making a computing parameter view-only."""
        self.work_label.setVisible(bool(actions))
        self.apply_button.setVisible(bool(actions))
        self.work_label.setText(" · ".join(dict.fromkeys(actions.values())) +
                                ". Cached upstream stages are reused when available; "
                                "other pending edits are applied together." if actions else "")
        for name, control in self.controls.items():
            control.setToolTip(actions.get(name, "Recompute analysis"))

    def set_pending(self, pending: bool) -> None:
        self.apply_button.setEnabled(pending)

    def _toggle_advanced(self, checked: bool) -> None:
        self._advanced_host.setVisible(checked)
        self.advanced_button.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)

    def set_device(self, params, values: dict) -> bool:
        """Show ``params`` at ``values``, non-emitting. Returns True when the knobs were rebuilt
        (a new set of params), so the caller can protect the new widgets from the wheel."""
        self._schema = {p.name: p for p in params}
        self._values = dict(values)
        names = tuple(p.name for p in params)
        # A superseded (hidden) knob is drawn only while a recipe holds it, so which of them are
        # drawn is part of what the panel shows.
        held = tuple(p.name for p in params if getattr(p, "level", "basic") == "hidden"
                     and values.get(p.name, p.default) != p.default)
        rebuilt = (names, held) != (self._names, getattr(self, "_held", ()))
        if rebuilt:
            self._build(params, values)
            self._held = held
        self.set_values(values)
        return rebuilt

    def set_values(self, values: dict) -> None:
        self._values.update(values)
        for name, control in self.controls.items():
            if name in values:
                control.set_value(values[name])
            control.setEnabled(_applies(self._schema[name], self._values))

    def _build(self, params, values: dict) -> None:
        for cell in self._cells.values():
            cell.setParent(None)
            cell.deleteLater()
        self.controls, self._cells = {}, {}
        counts = {"basic": 0, "advanced": 0}
        for p in params:
            hidden = getattr(p, "level", "basic") == "hidden"
            if hidden and values.get(p.name, p.default) == p.default:
                continue                      # a superseded setting no recipe here holds
            cell = QtWidgets.QWidget(self)
            column = QtWidgets.QVBoxLayout(cell)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(0)
            mini = QtWidgets.QLabel((p.label or p.name) + (" (superseded)" if hidden else ""))
            mini.setProperty("muted", "true")
            column.addWidget(mini)
            control = make_control(control_spec(p), values[p.name])
            control.valueChanged.connect(
                lambda value, name=p.name: self.paramChanged.emit(name, value))
            column.addWidget(control)
            level = "basic" if getattr(p, "level", "basic") == "basic" else "advanced"
            grid = self._advanced if level == "advanced" else self._basic
            i = counts[level]
            grid.addWidget(cell, i // 2, i % 2)
            cell.show()                      # a cell added to a shown panel appears at once
            counts[level] += 1
            self.controls[p.name], self._cells[p.name] = control, cell
        folded = counts["basic"] > 0 and counts["advanced"] > 0
        self.advanced_button.setVisible(folded)
        self._advanced_host.setVisible(self.advanced_button.isChecked() or not folded)
        self._names = tuple(p.name for p in params)


class CompositePanel(QtWidgets.QWidget):
    """The multiband composite mixer: one row per band with its channel assignment (R/G/B)
    and DAW-style Solo / Mute buttons. Emits ``compositeChanged`` with the canvas's
    ``set_composite`` spec; :meth:`set_bands` rebuilds silently from stored state. A channel
    feeds from at most one band -- assigning it steals it from whichever band held it."""

    compositeChanged = QtCore.Signal(dict)
    _CHANNELS = ("—", "R", "G", "B")
    #: The composite's OWN stretch (not the Display section's): one type for every channel,
    #: each channel computed from its own band. (mode, label, value it uses)
    _STRETCH_MODES = (("linear", "linear (min–max)", None),
                      ("percent", "percent clip", "pct"),
                      ("stddev", "std-dev", "k"),
                      ("log", "log", None),
                      ("histogram", "histogram equalize", None),
                      ("bipolar", "bipolar (about 0)", "pct"))

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Stretch"))
        self.stretch_combo = QtWidgets.QComboBox()
        for mode, label, _v in self._STRETCH_MODES:
            self.stretch_combo.addItem(label, mode)
        self.stretch_value = QtWidgets.QDoubleSpinBox()
        self.stretch_value.setDecimals(1)
        self.stretch_value.setSingleStep(0.5)
        row.addWidget(self.stretch_combo, 1)
        row.addWidget(self.stretch_value)
        outer.addLayout(row)
        self._grid = QtWidgets.QGridLayout()
        outer.addLayout(self._grid)
        self._rows: list = []
        self._loading = False
        self._pct, self._k = 2.0, 2.0
        self._range = None                   # explicit linear limits, when the spec fixes them
        self.stretch_combo.currentIndexChanged.connect(self._on_stretch_mode)
        self.stretch_value.valueChanged.connect(self._on_stretch_value)
        self._sync_value_box()

    def _value_kind(self) -> "str | None":
        mode = self.stretch_combo.currentData()
        return next(v for m, _l, v in self._STRETCH_MODES if m == mode)

    def _sync_value_box(self) -> None:
        """The one value box shows the percent (percent clip, bipolar) or k (std-dev) the
        current type uses, and hides for the types that use none."""
        kind = self._value_kind()
        self.stretch_value.blockSignals(True)
        if kind == "pct":
            self.stretch_value.setRange(0.0, 49.9)
            self.stretch_value.setSuffix(" %")
            self.stretch_value.setValue(self._pct)
        elif kind == "k":
            self.stretch_value.setRange(0.1, 10.0)
            self.stretch_value.setSuffix(" σ")
            self.stretch_value.setValue(self._k)
        self.stretch_value.blockSignals(False)
        self.stretch_value.setVisible(kind is not None)

    def _on_stretch_mode(self, *_a) -> None:
        self._sync_value_box()
        self._emit()

    def _on_stretch_value(self, value: float) -> None:
        if self._value_kind() == "k":
            self._k = float(value)
        else:
            self._pct = float(value)
        self._emit()

    def set_bands(self, names, spec: dict) -> None:
        """One row per band, seeded from ``spec`` (non-emitting)."""
        self._loading = True
        self._pct = float(spec.get("stretch_pct", 2.0) if spec.get("stretch_pct") is not None
                          else 2.0)
        self._k = float(spec.get("stretch_k", 2.0) if spec.get("stretch_k") is not None
                        else 2.0)
        rng = spec.get("range")
        self._range = [float(rng[0]), float(rng[1])] if isinstance(rng, (list, tuple)) and len(rng) == 2 else None
        mode_idx = self.stretch_combo.findData(spec.get("stretch") or "percent")
        self.stretch_combo.blockSignals(True)
        self.stretch_combo.setCurrentIndex(max(mode_idx, 0))
        self.stretch_combo.blockSignals(False)
        self._sync_value_box()
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._rows = []
        chan_of = {}
        for c in ("r", "g", "b"):
            b = spec.get(c)
            if isinstance(b, int):
                chan_of.setdefault(b, c.upper())
        solo = set(spec.get("solo") or ())
        mute = set(spec.get("mute") or ())
        for i, name in enumerate(names):
            label = QtWidgets.QLabel(str(name))
            combo = QtWidgets.QComboBox()
            combo.addItems(self._CHANNELS)
            combo.setCurrentText(chan_of.get(i, "—"))
            combo.currentTextChanged.connect(
                lambda text, row=i: self._on_channel_changed(row, text))
            s_btn = QtWidgets.QToolButton()
            s_btn.setText("S")
            s_btn.setCheckable(True)
            s_btn.setChecked(i in solo)
            s_btn.setToolTip("Solo — show only this band (grayscale when it is the only one)")
            m_btn = QtWidgets.QToolButton()
            m_btn.setText("M")
            m_btn.setCheckable(True)
            m_btn.setChecked(i in mute)
            m_btn.setToolTip("Mute — silence this band's channel in the composite")
            s_btn.toggled.connect(self._emit)
            m_btn.toggled.connect(self._emit)
            self._grid.addWidget(label, i, 0)
            self._grid.addWidget(combo, i, 1)
            self._grid.addWidget(s_btn, i, 2)
            self._grid.addWidget(m_btn, i, 3)
            self._rows.append((combo, s_btn, m_btn))
        self._loading = False

    def _on_channel_changed(self, row: int, text: str) -> None:
        if self._loading:
            return
        if text != "—":                       # a channel feeds from at most one band
            self._loading = True
            for i, (combo, _s, _m) in enumerate(self._rows):
                if i != row and combo.currentText() == text:
                    combo.setCurrentText("—")
            self._loading = False
        self._emit()

    def spec(self) -> dict:
        out = {"r": None, "g": None, "b": None, "solo": [], "mute": [],
               "stretch": self.stretch_combo.currentData(), "stretch_pct": self._pct,
               "stretch_k": self._k}
        if self._range is not None and out["stretch"] == "linear":
            out["range"] = list(self._range)
        for i, (combo, s_btn, m_btn) in enumerate(self._rows):
            text = combo.currentText()
            if text != "—":
                out[text.lower()] = i
            if s_btn.isChecked():
                out["solo"].append(i)
            if m_btn.isChecked():
                out["mute"].append(i)
        return out

    def _emit(self, *_a) -> None:
        if not self._loading:
            self.compositeChanged.emit(self.spec())
