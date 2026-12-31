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


"""Host submission and copy waits for the control loop's request events."""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import msgspec

from tokenspeed.runtime.execution.device_events import DeviceEvents

logger = logging.getLogger(__name__)


@dataclass
class ForwardEvent:
    index: int
    phase: str
    rows: int
    first_id: int | None
    wall_ns: int
    mono_ns: int
    submitted_ns: int | None = None
    sync_begin_ns: int | None = None
    sync_end_ns: int | None = None
    decode_ns: int | None = None
    prefill_ns: int | None = None
    decode: tuple[str, int] | None = None
    prefill: tuple[int | None, int | None] | None = None


current_forward: ContextVar[ForwardEvent | None] = ContextVar(
    "current_forward", default=None
)


class ForwardEvents:
    """One writer on the forward thread. The copy thread stamps only its own result."""

    def __init__(self, file: BinaryIO, rank: int):
        self.file = file
        self.rank = rank
        self.device: DeviceEvents | None = None
        self.index = 0
        self.seq = 0
        self.dropped = 0

    @classmethod
    def configured(
        cls, rank: int, peers: int = 1, *, role=None, dp_rank=None
    ) -> ForwardEvents | None:
        directory = os.environ.get("TOKENSPEED_REQUEST_EVENTS_DIR")
        if not directory:
            return None
        path = Path(directory) / f"forward-{rank}-{os.getpid()}.jsonl"
        try:
            events = cls(path.open("xb", buffering=65536), rank)
            events.device = DeviceEvents.configured(
                directory, rank, peers, role, dp_rank
            )
            return events
        except OSError:
            logger.exception("Cannot open forward events")
            return None

    def queue(self, event: str, starting: bool, ids: tuple[int, ...]) -> None:
        if self.device is not None:
            self.device.write(
                event,
                phase="startup" if starting else "serve",
                after_index=self.index,
                admissions=ids,
            )

    @contextmanager
    def launch(self, starting: bool, ids: tuple[int, ...], dp=None, *, execute_ns=None):
        self.index += 1
        event = ForwardEvent(
            self.index,
            "startup" if starting else "serve",
            len(ids),
            ids[0] if ids else None,
            time.time_ns(),
            time.monotonic_ns(),
        )
        token = current_forward.set(event)
        try:
            with (
                self.device.launch(event, dp, ids, execute_ns)
                if self.device
                else nullcontext()
            ):
                try:
                    yield event
                finally:
                    event.submitted_ns = time.monotonic_ns()
        finally:
            current_forward.reset(token)
        if not ids:
            self.write(event)

    def write(self, event: ForwardEvent | None) -> None:
        self.seq += 1
        record = dict(
            v=1,
            pid=os.getpid(),
            rank=self.rank,
            seq=self.seq,
            dropped=self.dropped,
            event="forward" if event else "close",
            forward=event,
            dispatched=self.index,
            mono_ns=time.monotonic_ns(),
            wall_ns=time.time_ns(),
        )
        try:
            self.file.write(msgspec.json.encode(record) + b"\n")
        except (OSError, TypeError, ValueError):
            self.dropped += 1
            if self.dropped == 1:
                logger.exception("Forward events incomplete")

    def close(self) -> None:
        if self.device is not None:
            self.device.close(self.index)
        self.write(None)
        try:
            self.file.close()
        except OSError:
            logger.exception("Cannot flush forward events")
