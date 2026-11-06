# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Spectra: the one window that compares spectra (spec 48 §3.3–3.4).

A tool window per main window over the session's spectrum registry. On the left the row list, a
table view over the registry (shown, colour, name, kind, table, scale window, bars, tangent,
state) with a detail pane for the selected row's provenance; on the right the panels: D(h) and
τ(q) by default, h(q), c(q) and the Rényi D_q from the Panels menu. Nothing arrives by itself:
a live row is listed greyed and drawn only once ticked or pinned. Each shown row draws in its
symbology, its bars where it has them and they are on, its one tangent dashed across the view
with its label, and the legend reads the registry. Point classes: an estimate draws the marker
filled, an upper bound the same marker open, a value still falling at γ max open with a centre
dot. A measure-type row reads α and f(α) and its h(q) panel shows α(q); the D_q panel shows the
Rényi dimensions from the direct curves (:func:`~dynamix.model.spectra.renyi_dq`)."""
from __future__ import annotations

import contextlib

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from dynamix.core import spectra
from dynamix.model.spectra import Symbology, renyi_dq, tangent_at
from dynamix.shell.plot_zoom import zoom_plot
from dynamix.shell.theme import current
from dynamix.shell.window_fit import (
    TOOL_WINDOW,
    fit_to_screen,
    remember_geometry,
    show_while_inactive,
)

__all__ = ["SpectraRowsModel", "SpectraWindow", "SymbologyDialog", "PANELS"]

#: The panels, in their order: the two drawn by default and the three the Panels menu adds.
PANELS = ("D(h)", "tau", "h", "c", "Dq")
DEFAULT_PANELS = ("D(h)", "tau")
_KIND_LABELS = {"canonical": "canonical", "histogram": "histogram", "boxcount": "box-counting",
                "generalized": "generalized", "large_deviations": "large deviations", "cumulant": "cumulants",
                "structure_functions": "structure functions", "dwt_leaders": "DWT leaders",
                "cwt_leaders": "CWT leaders", "grand_canonical": "grand-canonical"}
_MARKER_LABELS = (("o", "circle"), ("s", "square"), ("t", "triangle"), ("d", "diamond"), ("x", "cross"),
                  ("none", "none"))
_LINE_LABELS = (("none", "none"), ("solid", "solid"), ("dashed", "dashed"), ("dotted", "dotted"))
_PEN_STYLES = {"solid": QtCore.Qt.PenStyle.SolidLine, "dashed": QtCore.Qt.PenStyle.DashLine,
               "dotted": QtCore.Qt.PenStyle.DotLine}


def _window_text(window) -> str:
    if not window:
        return ""
    lo, hi = window
    return f"{float(lo):g}–{float(hi):g}"


class _DragText(pg.TextItem):
    """A label the user can drag; ``on_moved(x, y)`` hears where it was put (view coordinates)."""

    def __init__(self, text: str, *, color, anchor, on_moved) -> None:
        super().__init__(text, color=color, anchor=anchor)
        self._on_moved = on_moved
        self._grab = None

    def mouseDragEvent(self, ev) -> None:                              # noqa: N802 (pyqtgraph's name)
        vb = self.getViewBox()
        if ev.button() != QtCore.Qt.MouseButton.LeftButton or vb is None:
            ev.ignore()
            return
        ev.accept()
        here = vb.mapSceneToView(ev.scenePos())
        if ev.isStart():
            self._grab = here - self.pos()
        if self._grab is not None:
            self.setPos(here - self._grab)
        if ev.isFinish():
            self._grab = None
            self._on_moved(float(self.pos().x()), float(self.pos().y()))


class _RowsView(QtWidgets.QTableView):
    """The row list: a row dragged onto another takes its place (the drawing order follows)."""

    def __init__(self, on_move, parent=None) -> None:
        super().__init__(parent)
        self._on_move = on_move
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(QtCore.Qt.DropAction.MoveAction)

    def dropEvent(self, event) -> None:                                 # noqa: N802 (Qt's name)
        target = self.indexAt(event.position().toPoint()).row()
        if target < 0:
            target = self.model().rowCount() - 1
        self._on_move(target)
        event.setDropAction(QtCore.Qt.DropAction.IgnoreAction)
        event.accept()


def tangent_label(tangent: dict, origin: str) -> str:
    """What a tangent's label says: the kink's q_c and its intercept, or the chosen q with its
    point of contact, or the supporting line."""
    q = tangent["q_c"]
    if origin == "kink":
        return f"q_crit = {q:g}: −τ(q_c) = {tangent['intercept']:.3g}"
    if origin == "supporting":
        return f"supporting line, q = {q:g}: h = {tangent['h_c']:.3g}, D = {tangent['D_c']:.3g}"
    return f"q = {q:g}: h = {tangent['h_c']:.3g}, D = {tangent['D_c']:.3g}"


class SpectraRowsModel(QtCore.QAbstractTableModel):
    """The registry's rows as a table: a reset on every board change, the selection restored by
    key by the view. Checks and the name edit write to the board."""

    SHOWN, COLOUR, NAME, KIND, TABLE, WINDOW, BARS, TANGENT, STATE = range(9)
    HEADERS = ("shown", "", "name", "kind", "table", "window", "bars", "tangent", "state")

    def __init__(self, board, parent=None) -> None:
        super().__init__(parent)
        self.board = board
        self._rows: list = []
        self.refresh()

    def refresh(self) -> None:
        self.beginResetModel()
        self._rows = list(self.board.entries()) if self.board is not None else []
        self.endResetModel()

    def rowCount(self, parent=QtCore.QModelIndex()) -> int:            # noqa: N802 (Qt's name)
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QtCore.QModelIndex()) -> int:         # noqa: N802 (Qt's name)
        return 0 if parent.isValid() else len(self.HEADERS)

    def entry(self, row: int):
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def key_at(self, row: int) -> "str | None":
        entry = self.entry(row)
        return None if entry is None else entry.key

    def row_of(self, key: str) -> int:
        return next((i for i, e in enumerate(self._rows) if e.key == key), -1)

    def supportedDropActions(self):                                    # noqa: N802 (Qt's name)
        return QtCore.Qt.DropAction.MoveAction

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):   # noqa: N802
        if orientation == QtCore.Qt.Orientation.Horizontal and role == QtCore.Qt.ItemDataRole.DisplayRole:
            return self.HEADERS[section]
        return None

    @staticmethod
    def _state_text(entry) -> str:
        if entry.state == "pinned":
            return "pinned"
        return "stale" if entry.stale else "live"

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        entry = self.entry(index.row())
        if entry is None:
            return None
        col = index.column()
        if role == QtCore.Qt.ItemDataRole.DisplayRole or role == QtCore.Qt.ItemDataRole.EditRole:
            if col == self.NAME:
                return entry.name
            if col == self.KIND:
                label = _KIND_LABELS.get(entry.kind, entry.kind)
                return f"{label} · {entry.type}" if entry.type == "measure" else label
            if col == self.TABLE:
                return str(entry.table or "")
            if col == self.WINDOW:
                return _window_text(entry.scale_window)
            if col == self.STATE:
                return self._state_text(entry)
            return None
        if role == QtCore.Qt.ItemDataRole.CheckStateRole:
            if col == self.SHOWN:
                return QtCore.Qt.CheckState.Checked if entry.visible else QtCore.Qt.CheckState.Unchecked
            if col == self.BARS:
                on = entry.has_errors and entry.show_errors
                return QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked
            if col == self.TANGENT:
                on = entry.tangent is not None and entry.show_tangent
                return QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked
            return None
        if role == QtCore.Qt.ItemDataRole.BackgroundRole and col == self.COLOUR:
            return QtGui.QColor(entry.colour) if entry.colour else None
        if role == QtCore.Qt.ItemDataRole.ForegroundRole and entry.state == "live":
            return QtGui.QColor(current().ink_muted)
        if role == QtCore.Qt.ItemDataRole.ToolTipRole:
            return entry.tooltip()
        return None

    def flags(self, index):
        entry = self.entry(index.row())
        base = (QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
                | QtCore.Qt.ItemFlag.ItemIsDragEnabled | QtCore.Qt.ItemFlag.ItemIsDropEnabled)
        if entry is None:
            return base
        col = index.column()
        if col == self.NAME:
            return base | QtCore.Qt.ItemFlag.ItemIsEditable
        if col == self.SHOWN:
            return base | QtCore.Qt.ItemFlag.ItemIsUserCheckable
        if col == self.BARS and entry.has_errors:
            return base | QtCore.Qt.ItemFlag.ItemIsUserCheckable
        if col == self.TANGENT and entry.tangent is not None:
            return base | QtCore.Qt.ItemFlag.ItemIsUserCheckable
        return base

    def setData(self, index, value, role=QtCore.Qt.ItemDataRole.EditRole) -> bool:    # noqa: N802
        entry = self.entry(index.row())
        if entry is None:
            return False
        col = index.column()
        if role == QtCore.Qt.ItemDataRole.CheckStateRole:
            on = QtCore.Qt.CheckState(value) == QtCore.Qt.CheckState.Checked
            if col == self.SHOWN:
                self.board.set_visible(entry.key, on)
            elif col == self.BARS:
                self.board.set_show_errors(entry.key, on)
            elif col == self.TANGENT:
                self.board.set_show_tangent(entry.key, on)
            else:
                return False
            return True
        if role == QtCore.Qt.ItemDataRole.EditRole and col == self.NAME:
            self.board.rename(entry.key, str(value))
            return True
        return False


class SymbologyDialog(QtWidgets.QDialog):
    """A row's symbology: colour, marker, marker size, line, line width, bars, tangent."""

    def __init__(self, board, key: str, parent=None) -> None:
        super().__init__(parent)
        self.board, self.key = board, key
        entry = board.get(key)
        self.setWindowTitle(f"Symbology of {entry.name}")
        form = QtWidgets.QFormLayout(self)
        self._colour = QtGui.QColor(entry.colour) if entry.colour else QtGui.QColor(current().ink)
        self.colour_button = QtWidgets.QPushButton()
        self.colour_button.clicked.connect(self._pick_colour)
        self._show_colour()
        form.addRow("colour", self.colour_button)
        self.marker = QtWidgets.QComboBox()
        for code, label in _MARKER_LABELS:
            self.marker.addItem(label, code)
        self.marker.setCurrentIndex(max(0, [c for c, _l in _MARKER_LABELS].index(entry.symbology.marker)))
        form.addRow("marker", self.marker)
        self.marker_size = QtWidgets.QDoubleSpinBox()
        self.marker_size.setRange(1.0, 20.0)
        self.marker_size.setValue(entry.symbology.marker_size)
        form.addRow("marker size", self.marker_size)
        self.line = QtWidgets.QComboBox()
        for code, label in _LINE_LABELS:
            self.line.addItem(label, code)
        self.line.setCurrentIndex(max(0, [c for c, _l in _LINE_LABELS].index(entry.symbology.line)))
        form.addRow("line", self.line)
        self.line_width = QtWidgets.QDoubleSpinBox()
        self.line_width.setRange(0.5, 6.0)
        self.line_width.setSingleStep(0.2)
        self.line_width.setValue(entry.symbology.line_width)
        form.addRow("line width", self.line_width)
        self.bars = QtWidgets.QCheckBox()
        self.bars.setEnabled(entry.has_errors)
        self.bars.setChecked(entry.has_errors and entry.show_errors)
        form.addRow("bars", self.bars)
        self.tangent = QtWidgets.QCheckBox()
        self.tangent.setEnabled(entry.tangent is not None)
        self.tangent.setChecked(entry.tangent is not None and entry.show_tangent)
        form.addRow("tangent", self.tangent)
        self.tangent_line = QtWidgets.QComboBox()
        for code in Symbology.TANGENT_LINES:
            self.tangent_line.addItem(code, code)
        self.tangent_line.setCurrentIndex(max(0, list(Symbology.TANGENT_LINES).index(entry.symbology.tangent_line)))
        form.addRow("tangent line", self.tangent_line)
        self.tangent_width = QtWidgets.QDoubleSpinBox()
        self.tangent_width.setRange(0.5, 6.0)
        self.tangent_width.setSingleStep(0.2)
        self.tangent_width.setValue(entry.symbology.tangent_width)
        form.addRow("tangent width", self.tangent_width)
        self.tangent_label = QtWidgets.QComboBox()
        for code, label in (("off", "off"), ("value", "the intercept's value"), ("full", "the full statement")):
            self.tangent_label.addItem(label, code)
        self.tangent_label.setCurrentIndex(max(0, list(Symbology.LABELS).index(entry.symbology.tangent_label)))
        self.tangent_label.setToolTip("The label at the tangent's intercept with h = 0; drag it on the plot to move it")
        form.addRow("tangent label", self.tangent_label)
        self.reset_label = QtWidgets.QCheckBox("back to the intercept")
        self.reset_label.setEnabled(entry.symbology.tangent_label_pos is not None)
        form.addRow("label position", self.reset_label)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                             | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _show_colour(self) -> None:
        self.colour_button.setText(self._colour.name())
        self.colour_button.setStyleSheet(f"background-color: {self._colour.name()};")

    def _pick_colour(self) -> None:
        colour = QtWidgets.QColorDialog.getColor(self._colour, self, "Colour")
        if colour.isValid():
            self._colour = colour
            self._show_colour()

    def values(self) -> dict:
        old = self.board.get(self.key).symbology
        pos = None if self.reset_label.isChecked() else old.tangent_label_pos
        return {"colour": self._colour.name(),
                "symbology": Symbology(marker=self.marker.currentData(), marker_size=self.marker_size.value(),
                                       line=self.line.currentData(), line_width=self.line_width.value(),
                                       tangent_line=self.tangent_line.currentData(),
                                       tangent_width=self.tangent_width.value(),
                                       tangent_label=self.tangent_label.currentData(), tangent_label_pos=pos),
                "bars": self.bars.isChecked(), "tangent": self.tangent.isChecked()}

    def accept(self) -> None:
        v = self.values()
        self.board.set_colour(self.key, v["colour"])
        self.board.set_symbology(self.key, v["symbology"])
        self.board.set_show_errors(self.key, v["bars"])
        self.board.set_show_tangent(self.key, v["tangent"])
        super().accept()


class SpectraWindow(QtWidgets.QDialog):
    """The Spectra window over ``board`` (the main window's :class:`SpectraBoardModel`)."""

    def __init__(self, board, parent=None) -> None:
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        self.setModal(False)
        self.setWindowTitle("Spectra")
        self.board = board
        self._connected = False
        self._items: list = []                 # (plot, item) drawn for the rows
        self._tangents: list = []              # (line, label item, tangent) across the D(h) view
        self._drawn: tuple = ()
        self._export_rows: "set | None" = None  # while an export renders: the rows it chose
        self._build_ui()
        remember_geometry(self, "spectra_window")
        if not self.geometry().isValid() or self.width() < 400:
            fit_to_screen(self, 1180, 640)

    # -- the window ------------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        bar = QtWidgets.QHBoxLayout()
        self.panels_button = QtWidgets.QToolButton()
        self.panels_button.setText("Panels")
        self.panels_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.panels_menu = QtWidgets.QMenu(self.panels_button)
        self.panels_button.setMenu(self.panels_menu)
        self.panel_actions: dict = {}
        for name, label in (("tau", "τ(q)"), ("h", "h(q) / α(q)"), ("c", "c(q)"), ("Dq", "D_q (Rényi)")):
            action = self.panels_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(name in DEFAULT_PANELS)
            action.toggled.connect(lambda _on, n=name: self._panels_changed())
            self.panel_actions[name] = action
        bar.addWidget(self.panels_button)
        self.pin_button = QtWidgets.QPushButton("Pin")
        self.pin_button.setToolTip("A snapshot of the selected live row, drawn; a pin identical to a pinned row "
                                   "updates it in place")
        self.pin_button.clicked.connect(lambda _c=False: self._pin_selected())
        bar.addWidget(self.pin_button)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.setToolTip("Remove the selected rows (Delete); a live row goes too, and its tool "
                                      "publishes a fresh one on its next Compute")
        self.remove_button.clicked.connect(lambda _c=False: self._remove_selected())
        bar.addWidget(self.remove_button)
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.setToolTip("The panels as a PNG, with a record naming every row drawn")
        self.export_button.clicked.connect(lambda _c=False: self._export_figure())
        bar.addWidget(self.export_button)
        self.paper_check = QtWidgets.QCheckBox("Paper background")
        self.paper_check.setToolTip("White panels with dark axes, as the directional figures draw them")
        self.paper_check.toggled.connect(lambda _on: self._apply_paper())
        bar.addWidget(self.paper_check)
        self.float_check = QtWidgets.QCheckBox("Float list")
        self.float_check.setToolTip("The row list as a window of its own, kept in front; off puts it back beside the panels")
        self.float_check.toggled.connect(self.set_list_floating)
        bar.addWidget(self.float_check)
        bar.addStretch(1)
        self.note = QtWidgets.QLabel("Live rows are listed; tick one to draw it, or pin it to keep it.")
        self.note.setStyleSheet(f"color: {current().ink_muted};")
        bar.addWidget(self.note)
        layout.addLayout(bar)

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        layout.addWidget(self.splitter, 1)
        # The row list and the detail pane.
        left = QtWidgets.QWidget()
        left_lay = QtWidgets.QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 0, 0)
        self.model = SpectraRowsModel(self.board, self)
        self.table = _RowsView(self._drop_selected_at)
        self.table.setModel(self.model)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
                                   | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(SpectraRowsModel.NAME, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)
        self.table.clicked.connect(self._on_clicked)
        self.table.installEventFilter(self)
        self.setFocusProxy(self.table)
        left_lay.addWidget(self.table, 1)
        # The selected row's provenance, a few lines under the list.
        self.detail = QtWidgets.QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(150)
        self.detail.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.detail.setStyleSheet(f"color: {current().ink_muted}; background: transparent;")
        left_lay.addWidget(self.detail)
        left.setMinimumWidth(360)
        self.left = left
        self.splitter.addWidget(left)
        # The panels: two rows of splitters, D(h) and τ(q) above, h(q), c(q) and D_q below.
        self.rows_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.top_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.bottom_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.plots: dict = {}
        self._reference_lines: list = []
        for name in PANELS:
            plot = zoom_plot()
            plot.showGrid(x=True, y=True, alpha=0.1)
            self.plots[name] = plot
            # Reference lines: h = 0 and D = 0 on every panel, D = 2 (the plane) on D(h) and D_q.
            levels = ((90, 0.0, False), (0, 0.0, False)) + (((0, 2.0, True),) if name in ("D(h)", "Dq") else ())
            for angle, pos, dashed in levels:
                line = pg.InfiniteLine(angle=angle, pos=pos, movable=False)
                plot.addItem(line, ignoreBounds=True)
                self._reference_lines.append((line, dashed))
            (self.top_splitter if name in ("D(h)", "tau") else self.bottom_splitter).addWidget(plot)
        self.rows_splitter.addWidget(self.top_splitter)
        self.rows_splitter.addWidget(self.bottom_splitter)
        self.splitter.addWidget(self.rows_splitter)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([420, 760])
        self.legend = self.plots["D(h)"].addLegend(offset=(10, 10))
        self.plots["D(h)"].getViewBox().sigXRangeChanged.connect(lambda *_a: self._update_tangents())
        self._label_panels(types=set())
        self._panels_changed()
        self._apply_paper()
        selection = self.table.selectionModel()
        selection.selectionChanged.connect(lambda *_a: self._show_detail())

    def _panels_changed(self) -> None:
        for name, plot in self.plots.items():
            on = name == "D(h)" or self.panel_actions[name].isChecked()
            plot.setVisible(on)
        self.bottom_splitter.setVisible(any(self.panel_actions[n].isChecked() for n in ("h", "c", "Dq")))

    def shown_panels(self) -> tuple:
        """The panels up now, in their order."""
        return tuple(n for n in PANELS if n == "D(h)" or self.panel_actions[n].isChecked())

    @property
    def paper(self) -> bool:
        return bool(self.paper_check.isChecked())

    def _apply_paper(self) -> None:
        """Paper background on or off: the panels' ground and inks swap, as the directional
        figures do it; the rows keep their colours."""
        theme = current()
        ground, ink = (theme.ink, theme.ground) if self.paper else (theme.ground, theme.ink)
        muted = theme.border if self.paper else theme.ink_muted
        for plot in self.plots.values():
            plot.setBackground(ground)
            for side in ("bottom", "left"):
                axis = plot.getAxis(side)
                axis.setTextPen(pg.mkPen(ink))
                axis.setPen(pg.mkPen(ink))
        for line, dashed in self._reference_lines:
            line.setPen(pg.mkPen(muted, width=0.8, style=QtCore.Qt.PenStyle.DashLine if dashed else
                                 QtCore.Qt.PenStyle.SolidLine))
        self.legend.setLabelTextColor(ink)
        self._draw()

    def set_list_floating(self, on: bool) -> None:
        """The row list as a tool window of its own, or back beside the panels."""
        if on and not self.left.isWindow():
            self.left.setParent(self, TOOL_WINDOW | QtCore.Qt.WindowType.WindowStaysOnTopHint)
            self.left.setWindowTitle("Spectra list")
            self.left.resize(max(self.left.width(), 420), max(self.left.height(), 360))
            self.left.show()
        elif not on and self.left.isWindow():
            self.left.setParent(self.splitter)
            self.splitter.insertWidget(0, self.left)
            self.left.show()
        if self.float_check.isChecked() != bool(on):
            self.float_check.blockSignals(True)
            self.float_check.setChecked(bool(on))
            self.float_check.blockSignals(False)

    def _drop_selected_at(self, target: int) -> None:
        """The selected rows dropped at row ``target`` of the list."""
        keys = self.selected_keys()
        if keys:
            self.move_rows(keys, target)

    def move_rows(self, keys, target: int) -> None:
        """Rows ``keys`` to row ``target`` of the list, keeping their order; the drawing order is
        the list's, the top row in front."""
        for i, key in enumerate(keys):
            row = self.model.row_of(key)
            if row >= 0:
                self.board.move(key, (target + i) - row)

    def _label_panels(self, types: set) -> None:
        measure, function = "measure" in types, "function" in types or not types
        x = "h · α" if measure and function else ("α" if measure else "h")
        y = "D(h) · f(α)" if measure and function else ("f(α)" if measure else "D(h)")
        self.plots["D(h)"].setLabel("bottom", x)
        self.plots["D(h)"].setLabel("left", y)
        self.plots["tau"].setLabel("bottom", "q")
        self.plots["tau"].setLabel("left", "τ(q)")
        self.plots["h"].setLabel("bottom", "q")
        self.plots["h"].setLabel("left", "h(q) · α(q)" if measure and function else ("α(q)" if measure else "h(q)"))
        self.plots["c"].setLabel("bottom", "q")
        self.plots["c"].setLabel("left", "c(q)")
        self.plots["Dq"].setLabel("bottom", "q")
        self.plots["Dq"].setLabel("left", "D_q")

    # -- the board -------------------------------------------------------------------------

    def attach(self) -> None:
        if self.board is not None and not self._connected:
            self.board.boardChanged.connect(self._refresh)
            self._connected = True
        self._refresh()

    def detach(self) -> None:
        if self._connected:
            self.board.boardChanged.disconnect(self._refresh)
            self._connected = False

    def showEvent(self, event) -> None:                               # noqa: N802 (Qt's name)
        self.attach()
        super().showEvent(event)

    def hideEvent(self, event) -> None:                               # noqa: N802 (Qt's name)
        self.detach()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:                              # noqa: N802 (Qt's name)
        super().closeEvent(event)
        if event.isAccepted():
            self.detach()

    def _refresh(self) -> None:
        keys = self.selected_keys()
        self.model.refresh()
        self.select_keys(keys)
        self._draw()
        self._show_detail()

    def selected_keys(self) -> list:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [k for k in (self.model.key_at(r) for r in rows) if k is not None]

    def select_keys(self, keys) -> None:
        selection = self.table.selectionModel()
        selection.clearSelection()
        for key in keys:
            row = self.model.row_of(key)
            if row >= 0:
                selection.select(self.model.index(row, 0),
                                 QtCore.QItemSelectionModel.SelectionFlag.Select
                                 | QtCore.QItemSelectionModel.SelectionFlag.Rows)

    def current_key(self) -> "str | None":
        keys = self.selected_keys()
        if keys:
            return keys[-1]
        row = self.table.currentIndex().row()
        return self.model.key_at(row) if row >= 0 else None

    # -- drawing ---------------------------------------------------------------------------

    def _clear(self) -> None:
        for plot, item in self._items:
            plot.removeItem(item)
        self._items, self._tangents = [], []
        self.legend.clear()

    def _add(self, plot_name: str, item, outside: bool = False, z: float = 0.0) -> None:
        plot = self.plots[plot_name]
        item.setZValue(z)
        plot.addItem(item, ignoreBounds=outside)
        self._items.append((plot, item))

    def _draw(self) -> None:
        self._clear()
        drawn = []
        bounds_drawn = False
        entries = self.board.entries()
        for i, entry in enumerate(entries):
            if not entry.visible or (self._export_rows is not None and entry.key not in self._export_rows):
                continue
            drawn.append(entry)
            bounds_drawn |= self._draw_row(entry, z=float(len(entries) - i))   # the top row in front
        self._drawn = tuple(drawn)
        if bounds_drawn:
            note = pg.PlotDataItem(pen=None)
            self._add("D(h)", note, outside=True)
            self.legend.addItem(note, "open: upper bound · open with dot: still falling at γ max")
        self._label_panels({e.type for e in drawn})
        self._update_tangents()

    def _draw_row(self, entry, z: float = 0.0) -> bool:
        """``entry`` on every panel up at depth ``z`` (higher in front); returns whether it drew a
        bound."""
        self._z = z
        colour = pg.mkColor(entry.colour or current().ink)
        sym = entry.symbology
        pen = (None if sym.line == "none"
               else pg.mkPen(colour, width=sym.line_width, style=_PEN_STYLES[sym.line]))
        finite = np.isfinite(entry.h) & np.isfinite(entry.D)
        est = finite & (entry.point_class == "estimate")
        bound = finite & ~est
        legend_item = None
        if pen is not None and finite.sum() >= 2:
            line = pg.PlotDataItem(entry.h, entry.D, pen=pen, connect="finite")
            self._add("D(h)", line, z=z)
            legend_item = line
        marker = None if sym.marker == "none" else sym.marker
        if marker is not None and est.any():
            dots = pg.ScatterPlotItem(entry.h[est], entry.D[est], symbol=marker, size=sym.marker_size,
                                      pen=None, brush=colour)
            self._add("D(h)", dots, z=z)
            legend_item = legend_item or dots
        if bound.any():
            open_marker = marker or "o"
            rings = pg.ScatterPlotItem(entry.h[bound], entry.D[bound], symbol=open_marker,
                                       size=max(sym.marker_size, 5.0), pen=pg.mkPen(colour, width=1.2), brush=None)
            self._add("D(h)", rings, z=z)
            legend_item = legend_item or rings
            falling = finite & (entry.point_class == "unconverged")
            if falling.any():
                core = pg.ScatterPlotItem(entry.h[falling], entry.D[falling], symbol="o", size=2.0, pen=None,
                                          brush=colour)
                self._add("D(h)", core, z=z)
        if entry.show_errors and entry.has_errors and est.any():
            bars = {"x": entry.h[est], "y": entry.D[est]}
            for key, err in (("height", entry.dD), ("width", entry.dh)):
                if err is not None:
                    bars[key] = np.where(np.isfinite(err[est]), 2.0 * err[est], 0.0)
            self._add("D(h)", pg.ErrorBarItem(pen=pg.mkPen(colour), beam=0.0, **bars), z=z)
        if entry.show_tangent and entry.tangent is not None:
            line = pg.PlotDataItem(pen=pg.mkPen(colour, width=sym.tangent_width, style=_PEN_STYLES[sym.tangent_line]))
            self._add("D(h)", line, outside=True, z=z)
            if sym.tangent_label != "off":
                t = entry.tangent
                text = (f"{t['intercept']:.3g}" if sym.tangent_label == "value"
                        else tangent_label(t, entry.tangent_origin))
                label = _DragText(text, color=colour, anchor=(0, 1),
                                  on_moved=lambda x, y, key=entry.key: self._on_label_moved(key, x, y))
                x, y = sym.tangent_label_pos if sym.tangent_label_pos is not None else (0.0, t["intercept"])
                label.setPos(float(x), float(y))
                self._add("D(h)", label, outside=True, z=z + 0.5)
            self._tangents.append((line, entry.tangent))
        if legend_item is not None:
            self.legend.addItem(legend_item, entry.name)
        self._draw_curves(entry, colour, pen, marker, sym)
        return bool(bound.any())

    def _draw_curves(self, entry, colour, pen, marker, sym) -> None:
        curve_pen = pen or pg.mkPen(colour, width=1.0)
        for panel, curve in (("tau", "tau"), ("h", "h"), ("c", "c")):
            if not self.plots[panel].isVisible() or curve not in entry.curves:
                continue
            c = entry.curves[curve]
            if not np.isfinite(c["values"]).any():       # nothing to draw; an all-NaN scatter warns
                continue
            item = pg.PlotDataItem(c["q"], c["values"], pen=curve_pen, connect="finite",
                                   symbol=marker, symbolSize=3, symbolPen=None, symbolBrush=colour)
            self._add(panel, item, z=self._z)
        if self.plots["Dq"].isVisible() and entry.type == "measure":
            r = renyi_dq(entry)
            if r is not None and np.isfinite(r["D_q"]).any():
                style = QtCore.Qt.PenStyle.DotLine if r["interpolated"] else curve_pen.style()
                item = pg.PlotDataItem(r["q"], r["D_q"], pen=pg.mkPen(colour, width=curve_pen.widthF(), style=style),
                                       connect="finite", symbol=marker, symbolSize=3, symbolPen=None,
                                       symbolBrush=colour)
                self._add("Dq", item, z=self._z)

    def _update_tangents(self) -> None:
        x = np.asarray(self.plots["D(h)"].getViewBox().viewRange()[0], dtype=np.float64)
        for line, tangent in self._tangents:
            line.setData(x, tangent["intercept"] + tangent["slope"] * x)

    def _on_label_moved(self, key: str, x: float, y: float) -> None:
        """A tangent label dragged: its place is kept on the row's symbology."""
        try:
            entry = self.board.get(key)
        except KeyError:
            return
        sym = Symbology(**{**entry.symbology.as_dict(), "tangent_label_pos": [x, y]})
        self.board.set_symbology(key, sym)

    def drawn_spectra(self) -> list:
        """What the panels draw, in legend order, as a figure record lists it."""
        return [entry.record() for entry in self._drawn]

    @property
    def _glw(self) -> QtWidgets.QWidget:
        """The widget Export figure… renders: the panels, as the main window's exporter expects."""
        return self.rows_splitter

    _PANEL_LABELS = {"D(h)": "D(h)", "tau": "τ(q)", "h": "h(q) / α(q)", "c": "c(q)", "Dq": "D_q (Rényi)"}

    def export_choices(self) -> tuple:
        """What Export figure… offers (spec 48 §3.6): the panels, the shown ones ticked, and the
        rows, the drawn ones ticked; each ``(key, label, on)``."""
        shown = set(self.shown_panels())
        panels = [(name, self._PANEL_LABELS[name], name in shown) for name in PANELS]
        rows = [(e.key, e.name, bool(e.visible)) for e in self.board.entries()]
        return panels, rows

    @contextlib.contextmanager
    def export_selection(self, panels, rows):
        """The panels and rows an export chose, up for the render and put back after: D(h) stays
        whatever was chosen, the other panels follow the choice, and only the chosen rows draw."""
        before = {name: action.isChecked() for name, action in self.panel_actions.items()}
        for name, action in self.panel_actions.items():
            action.setChecked(name in panels)
        self._export_rows = set(rows)
        self._draw()
        QtWidgets.QApplication.processEvents()
        try:
            yield
        finally:
            self._export_rows = None
            for name, action in self.panel_actions.items():
                action.setChecked(before[name])
            self._draw()

    def figure_record(self) -> dict:
        """What an exported figure records: the D(h) range on show, the panels up and every row
        drawn with its identity, point classes, symbology and tangent."""
        from dynamix.shell.spectra_board import dh_view_range

        return {"window": "spectra", "range": dh_view_range(self.plots["D(h)"]), "panels": list(self.shown_panels()),
                "spectra": self.drawn_spectra()}

    # -- the list's actions ----------------------------------------------------------------

    def _show_detail(self) -> None:
        key = self.current_key()
        if key is None:
            self.detail.setPlainText("")
            return
        e = self.board.get(key)
        classes = {c: int((e.point_class == c).sum()) for c in ("estimate", "upper_bound", "unconverged")}
        classes_text = ", ".join(f"{n} {c}" for c, n in classes.items() if n)
        parts = [e.full_name, f"{_KIND_LABELS.get(e.kind, e.kind)} · {e.type} · {self.model._state_text(e)}"]
        if e.table or e.scale_window:
            parts.append(f"table {e.table or '–'} · log2 a {_window_text(e.scale_window) or '–'}"
                         f"{' · ' + str(e.fit_mode) if e.fit_mode else ''}")
        if e.settings:
            parts.append("settings " + ", ".join(f"{k} = {v}" for k, v in e.settings.items()))
        if e.has_errors:
            parts.append(f"bars ±1σ{': ' + e.err_kind if e.err_kind else ''}"
                         f"{' (' + e.err_method + ')' if e.err_method else ''}")
        parts.append(f"points: {classes_text}")
        if e.tangent is not None:
            parts.append("tangent " + tangent_label(e.tangent, e.tangent_origin))
        if e.previous:
            parts.append("replaced a fit that differed in " + ", ".join(e.previous.get("changed") or []))
        self.detail.setPlainText("\n".join(parts))

    def _on_clicked(self, index) -> None:
        if index.column() != SpectraRowsModel.COLOUR:
            return
        entry = self.model.entry(index.row())
        if entry is None:
            return
        colour = QtWidgets.QColorDialog.getColor(QtGui.QColor(entry.colour), self, f"Colour of {entry.name}")
        if colour.isValid():
            self.board.set_colour(entry.key, colour.name())

    def rename_key(self, key: str) -> None:
        row = self.model.row_of(key)
        if row >= 0:
            index = self.model.index(row, SpectraRowsModel.NAME)
            self.table.setCurrentIndex(index)
            self.table.edit(index)

    def _pin_selected(self) -> None:
        for key in self.selected_keys():
            if self.board.get(key).state == "live":
                self.board.pin(key)

    def _remove_selected(self) -> None:
        for key in self.selected_keys():
            self.remove_key(key)

    def remove_key(self, key: str) -> None:
        """The row goes, pinned or live, since a removed spectrum stays gone; a producer whose live
        row went publishes a fresh one on its next Compute."""
        self.board.remove(key)

    def set_tangent_at_kink(self, key: str) -> bool:
        """The phase-transition tangent of the row's own τ(q), h(q) and D(q); False without a kink."""
        entry = self.board.get(key)
        c = entry.curves
        if not all(k in c for k in ("tau", "h", "D")):
            return False
        got = spectra.phase_transition_tangent(c["tau"]["q"], c["tau"]["values"], c["h"]["values"],
                                               c["D"]["values"])
        if got is None:
            return False
        self.board.set_tangent(key, {"q_c": got["q_c"], "h_c": got["h_c"], "D_c": got["D_c"],
                                     "slope": got["q_c"], "intercept": got["intercept"], "origin": "kink"})
        return True

    def set_tangent_at(self, key: str, q: float) -> None:
        """The tangent of slope ``q``: exact on a row with curves, the supporting line on points."""
        self.board.set_tangent(key, tangent_at(self.board.get(key), float(q)))

    def set_curves_at(self, key: str, gamma: float, delta: float) -> None:
        """A generalized row's curves of q at the (γ, δ) of its tables nearest the pair."""
        self.board.set_curves_at(key, gamma, delta)

    def _ask_curves_at(self, key: str) -> None:
        entry = self.board.get(key)
        t = entry.tables
        at = (entry.identity.get("settings") or {}).get("curves_at") or {}
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Curves at γ, δ")
        form = QtWidgets.QFormLayout(dialog)
        combos = {}
        for label, grid, current in (("γ", t["gamma"], at.get("gamma")), ("δ", t["delta"], at.get("delta"))):
            combo = QtWidgets.QComboBox()
            combo.addItems([f"{float(x):g}" for x in grid])
            if current is not None:
                combo.setCurrentIndex(int(np.argmin(np.abs(np.asarray(grid, dtype=np.float64) - float(current)))))
            form.addRow(label, combo)
            combos[label] = combo
        combos["γ"].setToolTip("Touchette and Beck's ensemble parameter the τ(q), h(q) and c(q) panels are read at; "
                               "γ max is where a converged value has stopped falling, γ = 0 the Legendre curves")
        combos["δ"].setToolTip("Leonarduzzi's shift the curves are read at; the default is the δ most converged "
                               "minima took")
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                             | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.set_curves_at(key, float(t["gamma"][combos["γ"].currentIndex()]),
                               float(t["delta"][combos["δ"].currentIndex()]))

    def _ask_tangent_q(self, key: str) -> None:
        q, ok = QtWidgets.QInputDialog.getDouble(self, "Tangent", "q of the tangent (q = 1 reads D₁ = h₁):",
                                                 1.0, -50.0, 50.0, 2)
        if ok:
            try:
                self.set_tangent_at(key, q)
            except ValueError as exc:
                QtWidgets.QMessageBox.information(self, "Tangent", str(exc))

    def row_menu(self, key: str) -> QtWidgets.QMenu:
        """The row's context menu: Pin (a live row), Rename…, Spectrum type, Tangent, Symbology…,
        Remove, Move up, Move down."""
        entry = self.board.get(key)
        menu = QtWidgets.QMenu(self)
        if entry.state == "live":
            menu.addAction("Pin", lambda: self.board.pin(key))
        menu.addAction("Rename…", lambda: self.rename_key(key))
        kind = menu.addMenu("Spectrum type")
        for type_ in ("function", "measure"):
            action = kind.addAction(type_, lambda t=type_: self.board.set_type(key, t))
            action.setCheckable(True)
            action.setChecked(entry.type == type_)
        tangent = menu.addMenu("Tangent")
        off = tangent.addAction("off", lambda: self.board.set_tangent(key, None))
        off.setCheckable(True)
        off.setChecked(entry.tangent is None)
        kink = tangent.addAction("at the kink", lambda: self.set_tangent_at_kink(key))
        kink.setEnabled(all(k in entry.curves for k in ("tau", "h", "D")))
        tangent.addAction("at q…", lambda: self._ask_tangent_q(key))
        if entry.tables is not None:
            menu.addAction("Curves at γ, δ…", lambda: self._ask_curves_at(key))
        menu.addAction("Symbology…", lambda: SymbologyDialog(self.board, key, self).exec())
        menu.addAction("Remove", lambda: self.remove_key(key))
        menu.addAction("Move up", lambda: self.board.move(key, -1))
        menu.addAction("Move down", lambda: self.board.move(key, 1))
        return menu

    def _context_menu(self, pos) -> None:
        index = self.table.indexAt(pos)
        key = self.model.key_at(index.row()) if index.isValid() else None
        if key is None:
            return
        menu = self.row_menu(key)
        menu.exec(self.table.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def eventFilter(self, watched, event) -> bool:                    # noqa: N802 (Qt's name)
        # R renames the current row, Delete or Backspace removes it; while a name is edited
        # the editor has the keys.
        if (watched is self.table and event.type() == QtCore.QEvent.Type.KeyPress
                and not event.modifiers()
                and self.table.state() != QtWidgets.QAbstractItemView.State.EditingState):
            key = self.current_key()
            if key is not None and event.key() == QtCore.Qt.Key.Key_R:
                self.rename_key(key)
                return True
            if key is not None and event.key() in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
                self._remove_selected()
                return True
        return super().eventFilter(watched, event)

    def _export_figure(self) -> None:
        from dynamix.shell.spectra_board import ancestor_with

        main = ancestor_with(self.parentWidget(), "_export_comparison_figure")
        if main is not None:
            main._export_comparison_figure(self, "spectra")
