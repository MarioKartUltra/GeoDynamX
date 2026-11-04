# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The D(h) comparison board of spec 45, now the spectrum registry of spec 48 under its old names.

:class:`SentSpectrum` is :class:`~dynamix.model.spectra.Spectrum` and :class:`SpectraBoard` is
:class:`~dynamix.model.spectra.SpectrumRegistry`; every caller of the board keeps working while the
pipeline moves over. ``add`` is a pin (append, or update in place the pinned row an identical fit
matches), ``replace`` swaps a producer's latest pin for a new fit and keeps what it superseded,
``latest_of`` finds that pin."""
from __future__ import annotations

from dynamix.model.spectra import KINDS, TANGENT_KEYS, Spectrum, SpectrumRegistry, plain

__all__ = ["KINDS", "SentSpectrum", "SpectraBoard", "TANGENT_KEYS", "plain"]


class SentSpectrum(Spectrum):
    """A spectrum under the name spec 45 gave it."""


class SpectraBoard(SpectrumRegistry):
    """The registry under the name spec 45 gave it."""
