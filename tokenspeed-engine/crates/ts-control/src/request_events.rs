// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Optional, rank-local observations. The writer owns only CPU metadata.

use std::{
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
    sync::mpsc::{sync_channel, SyncSender},
    thread::{self, JoinHandle},
};

use rustix::time::{clock_gettime, ClockId};
use serde::Serialize;

use crate::{
    output::ForwardResult,
    request::{FinishReason, RequestState},
};

type Delivery = (
    Option<u64>,
    Option<String>,
    usize,
    i64,
    Option<&'static str>,
);

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub(crate) enum Event {
    Open {
        verify_width: Option<usize>,
    },
    Phase,
    Admit {
        rid: String,
        id: u64,
        prompt: i64,
        limit: i64,
        pending_abort: bool,
    },
    Abort {
        rid: String,
        id: Option<u64>,
        notify: bool,
    },
    Agreement {
        begin_ns: u64,
        returned_ns: u64,
        tokens: Vec<i64>,
        sizes: Vec<i64>,
        extends: Vec<i64>,
    },
    Dispatch {
        idle: bool,
        unresolved: Vec<(usize, String)>,
        // Admission, committed context, previously computed length, cache hits so far.
        rows: Vec<Option<(u64, i64, i64, i64)>>,
        input: Vec<i32>,
        prefix: Vec<i32>,
        replay: Vec<i32>,
        prompt: Vec<i32>,
    },
    Verify {
        begin_ns: u64,
        returned_ns: u64,
        lengths: Vec<i32>,
        flags: Option<Vec<i32>>,
    },
    // Live rows after output processing. Terminal rows have a Finish event.
    Commit {
        rows: Vec<Option<(usize, i64, i64)>>,
    },
    Finish {
        from_verify: bool,
        rid: String,
        id: u64,
        reason: Option<&'static str>,
        abort_code: Option<i32>,
        committed: usize,
        streamed: usize,
        verifies: i64,
        cached: i64,
        terminal: bool,
    },
    // The rid is needed only when the processor already released the request.
    Send {
        rows: Vec<Delivery>,
    },
    ReduceLoad {
        begin_ns: u64,
    },
    Load {
        begin_ns: u64,
        physical: Vec<Vec<i64>>,
        map: Vec<Vec<i32>>,
        logical: Vec<Vec<i64>>,
        by_kind: Vec<Vec<Vec<i64>>>,
    },
    Plan {
        map: Vec<Vec<i32>>,
    },
    Apply {
        begin_ns: u64,
        layers: Vec<usize>,
        map: Vec<Vec<i32>>,
    },
    Close,
}

#[derive(Serialize)]
struct Record {
    v: u8,
    pid: u32,
    rank: usize,
    dp: i64,
    phase: &'static str,
    seq: u64,
    dropped: u64,
    wall_ns: u64,
    mono_ns: u64,
    index: u64,
    #[serde(flatten)]
    event: Event,
}

fn ns(clock: ClockId) -> u64 {
    let t = clock_gettime(clock);
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

pub(crate) fn now() -> u64 {
    ns(ClockId::Monotonic)
}

pub(crate) struct Events {
    rank: usize,
    dp: i64,
    phase: &'static str,
    seq: u64,
    dropped: u64,
    pub(crate) index: u64,
    committing: Option<u64>,
    tx: SyncSender<Record>,
    writer: Option<JoinHandle<io::Result<()>>>,
}

impl Events {
    pub(crate) fn configured(rank: usize, dp: i64, width: Option<usize>) -> Option<Self> {
        let dir = std::env::var_os("TOKENSPEED_REQUEST_EVENTS_DIR").filter(|s| !s.is_empty())?;
        match Self::open(Path::new(&dir), rank, dp, width) {
            Ok(events) => Some(events),
            Err(error) => {
                tracing::warn!(%error, "cannot open request events");
                None
            }
        }
    }

    pub(crate) fn open(dir: &Path, rank: usize, dp: i64, width: Option<usize>) -> io::Result<Self> {
        let pid = std::process::id();
        let file = File::create_new(dir.join(format!("control-{rank}-{pid}.jsonl")))?;
        let (tx, rx) = sync_channel::<Record>(128);
        let writer = thread::Builder::new()
            .name("request-events".into())
            .spawn(move || {
                let mut out = BufWriter::with_capacity(65536, file);
                for record in rx {
                    serde_json::to_writer(&mut out, &record)?;
                    out.write_all(b"\n")?;
                    if matches!(record.event, Event::Close) {
                        break;
                    }
                }
                out.flush()
            })?;
        let mut events = Self {
            rank,
            dp,
            phase: "serve",
            seq: 0,
            dropped: 0,
            index: 0,
            committing: None,
            tx,
            writer: Some(writer),
        };
        events.emit(Event::Open {
            verify_width: width,
        });
        Ok(events)
    }

    pub(crate) fn phase(&mut self, phase: &'static str) {
        self.phase = phase;
        self.emit(Event::Phase);
    }

    fn record(&mut self, index: u64, event: Event) -> Record {
        self.seq += 1;
        Record {
            v: 1,
            pid: std::process::id(),
            rank: self.rank,
            dp: self.dp,
            phase: self.phase,
            seq: self.seq,
            dropped: self.dropped,
            wall_ns: ns(ClockId::Realtime),
            mono_ns: now(),
            index,
            event,
        }
    }

    pub(crate) fn emit(&mut self, event: Event) {
        self.at(self.index, event);
    }

    pub(crate) fn at(&mut self, index: u64, event: Event) {
        let record = self.record(index, event);
        if self.tx.try_send(record).is_err() {
            self.dropped += 1;
            if self.dropped == 1 {
                tracing::warn!("request events incomplete");
            }
        }
    }

    pub(crate) fn verify(
        &mut self,
        index: u64,
        begin_ns: u64,
        returned_ns: u64,
        result: &ForwardResult,
    ) {
        self.committing = Some(index);
        self.at(
            index,
            Event::Verify {
                begin_ns,
                returned_ns,
                lengths: result.output_lengths.clone(),
                flags: result.nan_flags.clone(),
            },
        );
    }

    pub(crate) fn commit(&mut self, index: u64, rows: Vec<Option<(usize, i64, i64)>>) {
        self.committing = None;
        self.at(index, Event::Commit { rows });
    }

    pub(crate) fn finish(&mut self, rid: &str, state: &RequestState, terminal: bool) {
        self.at(
            self.committing.unwrap_or(self.index),
            Event::Finish {
                from_verify: self.committing.is_some(),
                rid: rid.to_owned(),
                id: state.admission,
                reason: state.finished_reason.as_ref().map(FinishReason::wire_type),
                abort_code: match &state.finished_reason {
                    Some(FinishReason::Abort { err_type, .. }) => Some(*err_type as i32),
                    _ => None,
                },
                committed: state.output_ids.len(),
                streamed: state.send_token_offset,
                verifies: state.spec_verify_ct,
                cached: state.cached_tokens,
                terminal,
            },
        );
    }
}

impl Drop for Events {
    fn drop(&mut self) {
        // Only shutdown waits for the writer. The trailer accounts for tail drops.
        let close = self.record(self.index, Event::Close);
        let _ = self.tx.send(close);
        if !matches!(self.writer.take().unwrap().join(), Ok(Ok(()))) {
            tracing::warn!("request event writer failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_events_account_for_drops_even_at_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let mut events = Events::open(dir.path(), 0, 0, None).unwrap();
        let (tx, _rx) = sync_channel(0);
        let writer = std::mem::replace(&mut events.tx, tx);
        events.emit(Event::Phase);
        events.tx = writer;
        drop(events);
        let path = dir
            .path()
            .read_dir()
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let text = std::fs::read_to_string(path).unwrap();
        let records: Vec<serde_json::Value> = text
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1]["event"], "close");
        assert_eq!(records[1]["seq"], 3);
        assert_eq!(records[1]["dropped"], 1);
    }
}
