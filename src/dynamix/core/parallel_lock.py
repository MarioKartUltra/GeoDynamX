# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The process-wide lock held around every call from Python into a numba ``parallel=True`` kernel.

numba's ``workqueue`` threading layer, the one present without TBB or OpenMP, is not threadsafe: it
ends the process when two threads are inside parallel regions at the same time. Each Python entry
into a parallel kernel holds :data:`PARALLEL_LOCK` for the kernel call alone, so parallel regions
run one at a time whichever threads start them, and a second thread waits its turn. The lock is
reentrant, so an entry that holds it may reach another entry on the same thread. A kernel called
from inside another compiled kernel runs within its caller's hold and takes no lock of its own.
"""
from __future__ import annotations

import threading

#: Held by every Python call into a ``parallel=True`` kernel for the duration of the call.
PARALLEL_LOCK = threading.RLock()
