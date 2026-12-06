# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Full garbage collections of a rank's data plane, out of the way of serving.

The control plane runs in Rust (``ts-host``); the rank's interpreter runs
the data plane, and startup leaves millions of long-lived Python objects
there: imported modules, the model's modules and parameters, captured graphs,
kernel and compile caches. A full (generation 2) collection walks all of
them, which takes hundreds of milliseconds while holding the GIL, so the
forward thread stops launching and the control thread's completion queries
wait. CPython starts one whenever enough objects have survived the young
generations -- on each rank at its own moment. Every round waits on the whole
parallel group, so each rank's pause stalls every rank.

``freeze_startup_heap`` runs once, at the end of startup. It moves the startup
objects into the permanent generation (``gc.freeze``), which no collection
walks, and raises the generation-2 threshold far enough that CPython does not
start full collections by itself while the data plane runs its own.
``GcHooks`` runs one on the forward thread every ``FULL_COLLECTION_INTERVAL``
forwarded rounds. That count is the same on every rank, so all ranks collect
in the same round, and each collection walks only the objects serving keeps
alive. The young generations keep their automatic collections.

Opt-in, the young generations can be collected the same way
(``TOKENSPEED_GC_YOUNG_INTERVAL=N``, default off): ``GcHooks`` then collects
generations 0 and 1 every N forwarded rounds, in the same round on every
rank, and ``freeze_startup_heap`` raises the generation-0 threshold so far
(``TOKENSPEED_GC_GEN0_THRESHOLD``, by default ``_ALIGNED_GEN0_THRESHOLD``
with the interval on) that CPython rarely starts one by itself. An automatic
young collection runs on whichever thread allocates past the threshold, at a
moment of its own on each rank; under attention-DP or expert parallelism the
other ranks wait for that rank's late launch. ``TOKENSPEED_GC_GEN0_THRESHOLD``
alone raises the threshold and leaves the collections automatic.
"""

from __future__ import annotations

import gc
import logging

from tokenspeed.runtime.utils.env import envs

__all__ = [
    "FULL_COLLECTION_INTERVAL",
    "GcHooks",
    "freeze_startup_heap",
    "serving_gen0_threshold",
    "serving_young_interval",
]

logger = logging.getLogger(__name__)

# Forwarded rounds between two full collections: about 15 s of decoding at a
# 15 ms step; longer on an EPD encode rank, whose vision-tower batches take
# longer. With the startup objects frozen, one collection walks only what
# serving keeps alive in Python: each admitted request's sampling parameters,
# stop criteria and multimodal inputs. Its tokens live in the Rust control
# plane, so the walk does not grow with the requests' lengths.
FULL_COLLECTION_INTERVAL = 1024

# The generation-2 threshold while serving: how many generation-1 collections
# CPython lets pass before it starts a full collection (10 by default). The
# interval above resets that count long before it gets here; this bound only
# matters for a process that keeps allocating without forwarding.
_SERVING_GEN2_THRESHOLD = 10_000

# The generation-0 threshold while serving with aligned young collections
# (TOKENSPEED_GC_YOUNG_INTERVAL > 0) unless TOKENSPEED_GC_GEN0_THRESHOLD names
# one: a backstop, not a schedule. CPython counts tracked container
# allocations less deallocations (700 by default); the aligned collections
# reset that count every N rounds, so it is reached only by a process that
# keeps allocating without forwarding.
_ALIGNED_GEN0_THRESHOLD = 100_000


def serving_young_interval() -> int:
    """Forwarded rounds between aligned young collections; 0 is off."""
    interval = envs.TOKENSPEED_GC_YOUNG_INTERVAL.get()
    if interval < 0:
        raise ValueError(
            f"TOKENSPEED_GC_YOUNG_INTERVAL must be 0 (off) or positive, got {interval}"
        )
    return interval


def serving_gen0_threshold() -> int:
    """The generation-0 threshold to serve with; 0 keeps CPython's."""
    threshold = envs.TOKENSPEED_GC_GEN0_THRESHOLD.get()
    if threshold < 0:
        raise ValueError(
            f"TOKENSPEED_GC_GEN0_THRESHOLD must be 0 (CPython's) or positive, "
            f"got {threshold}"
        )
    if threshold == 0 and serving_young_interval() > 0:
        return _ALIGNED_GEN0_THRESHOLD
    return threshold


def freeze_startup_heap() -> None:
    """End startup for the garbage collector; call once, before serving.

    Collects first, so that no startup garbage is frozen, then freezes what
    is left and leaves full collections to ``GcHooks``; with
    ``TOKENSPEED_GC_YOUNG_INTERVAL`` or ``TOKENSPEED_GC_GEN0_THRESHOLD`` set,
    also raises the generation-0 threshold (see the module docstring).
    """
    gc.collect()
    gc.freeze()
    threshold0, threshold1, _ = gc.get_threshold()
    gen0 = serving_gen0_threshold()
    if gen0:
        threshold0 = gen0
    gc.set_threshold(threshold0, threshold1, _SERVING_GEN2_THRESHOLD)
    young = serving_young_interval()
    logger.info(
        f"Froze {gc.get_freeze_count():d} startup objects out of garbage "
        "collection; full collections now run between rounds"
        + (f", young ones every {young:d} rounds" if young else "")
        + (f" (generation-0 threshold {threshold0:d})" if gen0 else "")
    )


class GcHooks:
    """Runs a full garbage collection every N forwarded rounds, and opt-in a
    young one (generations 0 and 1) every M.

    Self-contained: it depends only on its intervals (M from
    ``TOKENSPEED_GC_YOUNG_INTERVAL`` unless given; 0 is off). The data plane calls
    ``note_round`` on the forward thread with a flag that is the same on
    every rank, so every rank collects in the same round: a language-model
    rank after it launches each round's forward (a real or a DP-idle one, as
    the expert rebalance counts), an EPD encode rank after each vision-tower
    batch, which every rank of its group forms alike.
    """

    def __init__(
        self,
        *,
        full_collection_interval: int,
        young_collection_interval: int | None = None,
    ) -> None:
        if full_collection_interval < 1:
            raise ValueError(
                f"full_collection_interval must be positive, got "
                f"{full_collection_interval:d}"
            )
        if young_collection_interval is None:
            young_collection_interval = serving_young_interval()
        if young_collection_interval < 0:
            raise ValueError(
                f"young_collection_interval must be 0 (off) or positive, got "
                f"{young_collection_interval:d}"
            )
        self._full_collection_interval = full_collection_interval
        # 0: the young generations keep CPython's automatic collections.
        self._young_collection_interval = young_collection_interval
        self._forwarded_rounds = 0

    def note_round(self, *, forwarded: bool) -> None:
        """Count a round that forwarded; collect when the count is due.

        A full collection covers the young generations, so a round due for
        both runs only the full one.
        """
        if not forwarded:
            return
        self._forwarded_rounds += 1
        if self._forwarded_rounds % self._full_collection_interval == 0:
            gc.collect()
        elif (
            self._young_collection_interval
            and self._forwarded_rounds % self._young_collection_interval == 0
        ):
            gc.collect(1)
