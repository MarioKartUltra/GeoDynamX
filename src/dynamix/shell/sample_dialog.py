# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""PlaceInSampleDialog: "Place in sample…" on a dataset row -- which sample the dataset joins
and which member it is placed relative to.

- **Sample**: one of the project's samples, or a new one with its name.
- **Relative to**: a member of that sample (for a new sample, a dataset in no sample, which
  joins it too), the member acquired nearest in time first; or none, and the dataset joins the
  sample on its own.
- **Method**: from the microscope headers (the stage positions of one session).

The shell does the placing and states a refusal's reason; this only asks.
"""
from __future__ import annotations

from PySide6 import QtWidgets

__all__ = ["PlaceInSampleDialog"]

_NEW = "__new__"


class PlaceInSampleDialog(QtWidgets.QDialog):
    """Pick the sample, the anchor and the method for one dataset.

    ``samples``: ``[(sample_id, name)]``; ``anchors``: for each sample id, and for ``None`` (a
    new sample), the ``[(source_id, label)]`` it may be placed relative to; ``nearest``: for the
    same keys, the anchor acquired nearest in time, preselected; ``current``: the sample shown
    first (``None``: a new one)."""

    def __init__(self, *, dataset: str, samples: list, anchors: dict, nearest: dict,
                 current=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Place in sample")
        self._anchors, self._nearest = anchors, nearest
        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        form.addRow("Dataset", QtWidgets.QLabel(dataset))
        self._sample = QtWidgets.QComboBox()
        for sample_id, name in samples:
            self._sample.addItem(name or sample_id, sample_id)
        self._sample.addItem("New sample", _NEW)
        form.addRow("Sample", self._sample)
        self._name = QtWidgets.QLineEdit()
        self._name.setPlaceholderText("Name of the new sample")
        form.addRow("Name", self._name)
        self._anchor = QtWidgets.QComboBox()
        self._anchor.setToolTip("The member this dataset is placed relative to; the member "
                                "acquired nearest in time comes first. None: the dataset joins "
                                "the sample on its own.")
        form.addRow("Relative to", self._anchor)
        method = QtWidgets.QLabel("From header")
        method.setToolTip("The stage positions the two microscope headers record, for two "
                          "images of one session: one instrument and date, the same stage "
                          "rotation and tilt, no scan rotation or image shift. The uncertainty "
                          "grows with the minutes between the two acquisitions.")
        form.addRow("Method", method)
        layout.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Place")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._sample.currentIndexChanged.connect(lambda _i: self._refresh())
        self.set_sample(current)
        self.resize(380, self.sizeHint().height())

    def set_sample(self, sample_id) -> None:
        """Show ``sample_id`` (``None``: a new sample) with its anchors."""
        self._sample.setCurrentIndex(self._sample.findData(_NEW if sample_id is None
                                                           else sample_id))
        self._refresh()

    def _key(self):
        data = self._sample.currentData()
        return None if data == _NEW else data

    def _refresh(self) -> None:
        key = self._key()
        self._name.setEnabled(key is None)
        self._anchor.blockSignals(True)
        self._anchor.clear()
        self._anchor.addItem("None", None)
        for source_id, label in self._anchors.get(key, []):
            self._anchor.addItem(label, source_id)
        nearest = self._nearest.get(key)
        self._anchor.setCurrentIndex(max(0, self._anchor.findData(nearest))
                                     if nearest is not None else 0)
        self._anchor.blockSignals(False)

    def choices(self) -> dict:
        """``{"sample": sample id or None for a new one, "name": the new sample's name,
        "anchor": source id or None}``."""
        key = self._key()
        return {"sample": key, "name": self._name.text().strip() if key is None else "",
                "anchor": self._anchor.currentData()}
