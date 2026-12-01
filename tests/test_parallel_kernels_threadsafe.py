# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The numba ``parallel=True`` kernels entered from several threads at once: the partition tables'
accumulation, the CWT leaders' disc kernels and the M–Z (LastWave) kernels. numba's ``workqueue``
threading layer ends the process when two threads are inside parallel regions together, so each
case runs in a child process, which compiles the kernels on one thread and then enters them from
two or three threads for a few dozen calls; the process must finish, and every output must equal
the one computed alone."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("numba")

ROOT = pathlib.Path(__file__).resolve().parents[1]

_CHILD = r'''
import sys
import threading

import numpy as np

ITERATIONS = 30


def partition():
    from dynamix.core.partition_tables import build_hd_from_chains

    rng = np.random.default_rng(1)
    chains = [{"mod": rng.lognormal(size=n)} for n in rng.integers(2, 25, 800)]
    scales = 2.0 ** np.linspace(0.0, 4.0, 24)

    def run():
        tables = build_hd_from_chains(chains, scales)
        return [t[key] for t in tables for key in sorted(t) if key.endswith("_qa")]
    return run


def leaders():
    from dynamix.core.cwt_leaders import disc_argmax, disc_boxsum, disc_dilate

    src = np.random.default_rng(2).standard_normal((128, 128)).astype(np.float32)
    src[40:44, 60:70] = np.nan

    def run():
        return [disc_dilate(src, 7.5), *disc_argmax(src, 7.5), *disc_boxsum(src, 7.5)]
    return run


def mz():
    from dynamix.core.mz_lastwave import analyze, e2recons

    field = np.random.default_rng(3).standard_normal((64, 64)).cumsum(0).cumsum(1)

    def run():
        t, ex = analyze(field, 3)
        image = e2recons(field, ex, t.S_full[3], 3, k=2, clip=True)[0]
        return [*t.Wx_full[1:], *t.Wy_full[1:], *ex.mask[1:], image]
    return run


names = sys.argv[1:]
runs = {name: globals()[name]() for name in set(names)}
alone = {name: run() for name, run in runs.items()}           # compiles each family on this thread
import numba
print("threading layer:", numba.threading_layer(), flush=True)
barrier = threading.Barrier(len(names))
differ, errors = [], []


def work(name):
    barrier.wait()
    try:
        for _ in range(ITERATIONS):
            got = runs[name]()
            if len(got) != len(alone[name]) or not all(
                    np.array_equal(a, b, equal_nan=True) for a, b in zip(got, alone[name])):
                differ.append(name)
    except Exception as exc:
        errors.append(f"{name}: {exc!r}")


threads = [threading.Thread(target=work, args=(name,)) for name in names]
for t in threads:
    t.start()
for t in threads:
    t.join()
if errors:
    sys.exit("\n".join(errors))
print(f"finished: {len(differ)} calls differ from the single-thread outputs", flush=True)
'''

FAMILIES = ("partition", "leaders", "mz")
CASES = [(f,) * 3 for f in FAMILIES] + [("partition", "leaders"), ("partition", "mz"),
                                        ("leaders", "mz")]


@pytest.fixture(scope="module")
def child_env(tmp_path_factory):
    """The child's environment: this checkout's sources, and a numba cache and settings file of its
    own, shared by the cases so the kernels compile once."""
    scratch = tmp_path_factory.mktemp("parallel_kernels")
    env = dict(os.environ)
    env.update(PYTHONPATH=str(ROOT / "src"), PYTHONNOUSERSITE="1",
               NUMBA_CACHE_DIR=str(scratch / "numba_cache"),
               DYNAMIX_SETTINGS_PATH=str(scratch / "settings.json"))
    return env


def _run(names, env):
    proc = subprocess.run([sys.executable, "-c", _CHILD, *names], env=env, cwd=str(ROOT),
                          capture_output=True, text=True, timeout=600)
    lines = proc.stdout.splitlines()
    report = (f"return code {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return proc.returncode, (lines[-1] if lines else ""), report


@pytest.mark.parametrize("names", CASES, ids="+".join)
def test_threads_entering_parallel_kernels_together_leave_the_process_running(names, child_env):
    code, last, report = _run(names, child_env)
    assert code == 0, report
    assert last.startswith("finished:"), report


@pytest.mark.parametrize("family", FAMILIES)
def test_outputs_computed_under_two_threads_equal_the_outputs_computed_alone(family, child_env):
    code, last, report = _run((family, family), child_env)
    assert code == 0, report
    assert last == "finished: 0 calls differ from the single-thread outputs", report
