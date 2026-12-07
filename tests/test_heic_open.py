# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""A HEIC photograph opens as a JPEG does: its three channels as a band stack in the shell, a
luminance field for the scalar pipeline. The fixture is a 64 x 48 gradient encoded at full
quality, so the decoded bytes sit within a grey level or two of the formula below."""
import sys
from pathlib import Path

import numpy as np
import pytest

from dynamix.core.rasterfield import RasterField

FIXTURE = Path(__file__).parent / "fixtures" / "gradient_64x48.heic"


def _gradient() -> np.ndarray:
    y, x = np.mgrid[0:48, 0:64]
    return np.stack([40 + 3 * x, 30 + 4 * y, np.full_like(x, 90)], axis=-1).astype(np.float64)


def test_a_heic_keeps_its_three_channels():
    field = RasterField.from_file(FIXTURE, components=True)
    assert field.values.shape == (48, 64, 3)
    assert np.abs(field.values - _gradient()).max() <= 3.0


def test_a_heic_is_a_luminance_field_by_default():
    field = RasterField.from_file(FIXTURE)
    want = _gradient() @ np.array([0.299, 0.587, 0.114])
    assert field.values.shape == (48, 64)
    assert np.abs(field.values - want).max() <= 3.0


@pytest.mark.parametrize("suffix", [".heic", ".HEIC", ".heif"])
def test_the_shell_opens_a_heic_as_a_stack_of_bytes(tmp_path, suffix):
    from dynamix.shell.opening import open_field

    path = tmp_path / f"photo{suffix}"
    path.write_bytes(FIXTURE.read_bytes())
    field = open_field(str(path))
    assert field.values.shape == (48, 64, 3)
    assert field.provenance["bands"] == ["R", "G", "B"]
    assert field.provenance["dtype"] == "uint8"


def test_without_the_decoder_the_refusal_names_the_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "pi_heif", None)       # an import of it now raises
    with pytest.raises(ValueError, match="pi-heif"):
        RasterField.from_file(FIXTURE)
