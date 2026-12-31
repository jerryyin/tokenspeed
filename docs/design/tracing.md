# OTLP trace export

TokenSpeed exports one OpenTelemetry Protocol (OTLP) span per request,
assembled when the request leaves the processor. The trace is what the
request stats already measure: when it was received, scheduled, prefilled,
first-tokened, and finished. It also records the request's tokens, cache hit,
and outcome. Nothing new is measured, and the serving loop gains no work it
did not already have — `--enable-log-request-stats` and tracing read the same
`RequestTimings`, and either one switches the stamps on.

<a id="the-rules-it-obeys"></a>
## Request lifecycle and export rules

- **Emission anchors to the request lifecycle, never the round.** The span
  is built at the same release points the finish log line is (the
  `OutputProcessor` release paths, including the in-place release in
  `stream`), from the state the processor already holds. There is no
  per-round trace work.
- **The loop never blocks.** The span crosses to the export thread over a
  bounded channel (`try_send`); a full channel drops the span and counts
  it — the metrics relay's drop policy. The export thread batches, and a
  POST that fails logs and drops its batch; traces never queue behind an
  unreachable collector.
- **Sampling happens before the record is built.** `--trace-sample-ratio`
  keeps that share of requests. The default value `0` keeps none, and
  TokenSpeed does not construct the publisher without an endpoint.
- **IDs derive from the request ID.** The trace ID is a 128-bit mix of the
  `rid`, so the same request resolves to the same trace ID across ranks,
  logs, and re-derivations. Span IDs mix the `rid` with a process counter so
  every span differs. There is no global tracing context to maintain.

<a id="the-export"></a>
## OTLP export format and attributes

TokenSpeed exports OTLP/HTTP with a JSON body — every OTLP/HTTP receiver
takes JSON, and the body encodes with `serde_json` and ships with `ureq`, so
the engine carries no opentelemetry dependency stack. Integers are strings,
and IDs are hexadecimal, as protobuf's JSON mapping writes 64-bit and bytes
fields.

A request that names a continual-prompting session
(`session_params.id` on the wire) carries it as the GenAI `session.id`
attribute — every request stays its own trace, and the tracing UI threads
one conversation's requests under the session. Requests that name no
session carry no attribute; conversation branches
(`session_params.rid`) linking to the request they continue is a later
refinement.

Attributes follow the GenAI semantic conventions exactly
(`gen_ai.system` and `gen_ai.request.model` on the resource;
`gen_ai.response.id`, `gen_ai.usage.input_tokens`, and
`gen_ai.usage.output_tokens`, and `gen_ai.response.finish_reasons` as an
array, on the span), so Langfuse, Datadog, and the Jaeger UIs read them
natively; TokenSpeed-specific facts (cached prompt tokens, preemption
count, and seconds) carry `tokenspeed.` prefixes. The span is a `SERVER`
span; an aborted or transfer-failed request carries the error status. The
lifecycle points ride as time-stamped events
(`tokenspeed.request.scheduled`, `tokenspeed.request.prefill_done`, and
`tokenspeed.request.first_token`) between the span's start (received) and
end (finished). On a decode role, `prefill_done` is the remote key-value
(KV) cache landing, and `first_token` is the first local decode output. The
span's time to first token (TTFT) therefore includes the wait for a decode
execution permit. The decode processing (`decode_process`) and time per
output token (TPOT, `tpot`) measurements start after it.

## What stays out

- **Context propagation.** The engine derives its own trace IDs; a request
  joining an upstream trace (W3C `traceparent` from the agent framework
  through the gateway) needs a metadata field on the wire request and is a
  separate change.
- **Stage spans.** One span per request, not per round or per stage; prefill
  and decode roles each trace their own request lifetimes, as they each
  measure their own queue wait.

## Response timing metadata

The native output wire returns a typed `request_timing` record once, on a
request's terminal output. Each record covers one local engine request.
Prefill and decode roles report separate lifetimes. The record is independent
of trace sampling, metrics, and request logging and adds no log records.
Intermediate outputs carry no timing record. Older wire producers decode with
no timing.

`RequestTiming` is a map on the wire and in native Python chunk dictionaries.
The Rust client exposes the typed record; the Python wire schema and
`WireDriver.Completion` use the corresponding `msgspec` types. The existing
output fields remain the source of the request ID, completion token count, and
finish reason.

The following table describes the fields in each `RequestTiming` record:

| Field | Meaning |
| --- | --- |
| `role`, `dp_rank`, `tp_rank` | Local engine role and host-configured data-parallel and attention tensor-parallel ranks; unknown ranks are null. |
| `clock` | Shared `host_id`, `process_instance_id`, `clock_sync`, and `clock_uncertainty_ns` for every boundary in this record. |
| `events.accepted` | Output-processor registration; null for requests rejected before registration. |
| `events.kv_ready` | First completed plain prefill output, or decode's agreed KV/bootstrap readiness; null on the prefill role or if readiness was never observed. |
| `events.finished` | Local output-processor completion, before transport and physical resource retirement. |
| `kv_output_tokens` | Committed output count at first readiness, or null without that boundary. |
| `e2e_latency_s` | Native backend latency: `max(finished_unix_seconds - created_time, 0)`, or null when the frontend supplied no positive `created_time`. |

Every boundary holds `ts_unix_ns` and `ts_mono_ns` as nanosecond decimal
strings. The monotonic value is null if the observation predates the process
clock origin. Subtract monotonic values only within the same process instance.
Wall-clock synchronization is `unknown` and its uncertainty is null unless
independently established; in particular, frontend `created_time` and engine
completion can use different hosts' clocks.

The transfer peer captures decode readiness after KV and the bootstrap token
have arrived and replica agreement completes, before publishing its completion
event. Retraction and later prefill commits preserve the first readiness
boundary and its token count. `complete_response` samples completion once,
constructs the terminal timing record, and passes that same completion time to
the finish logger. Logging never constructs or mutates the response.
Cancellation paths without a terminal response return no timing record.

Consumers can derive backend proxy TTFT as readiness minus registration and
decode-path duration as completion minus readiness. When the denominator is
positive and the required clocks and boundaries are available, consumers can
calculate proxy TPOT by dividing that duration by the containing output's
`completion_tokens - kv_output_tokens`. Missing measurements remain
unavailable. These are backend proxies; client receipt, GPU execution time,
and the existing native first-local-output TTFT/TPOT use different boundaries.

## Optional local request events

Set `TOKENSPEED_REQUEST_EVENTS_DIR` to a fresh, private, writable directory
before starting the host. An absent or empty variable disables collection.
Use matching Python and compiled engine revisions. The directory contains
request IDs, counts and rank metadata. It contains no prompts, sampled token
IDs, text, sampling parameters or scores. This local diagnostic is independent
of OTLP sampling.

Each host rank writes `control-RANK-PID.jsonl` and
`forward-RANK-PID.jsonl`. Read version `v=1` as newline-terminated JSON with
integer nanosecond clocks. Use `wall_ns` for wall-time anchors and `mono_ns`
for intervals on one Linux host. Within a file `seq` starts at one and counts
attempts. Check both files for a final `close`, zero `dropped`, consecutive
sequence numbers and complete lines. The control thread submits to a bounded
queue without waiting. The forward thread buffers its own records. File
creation failures, write errors, abrupt exit or an unfinished launch can leave
partial evidence. Reject incomplete joins, including a missing rank, mismatched
dispatch counts or a missing result. No event is required for progress.

- Scope `admit.id` to this launch and rank. It maps an admission to its wire
  `rid`. A later admission can reuse the string. An abort before registration
  has no ID. A rejected request can finish with ID zero.
- `index` counts model forwards from one, including idle participants and
  startup requests, excluding cache-only work. For attention DP, require the
  same `agreement` vectors on every rank at that index. Validate each local
  dispatch against its rank's token, batch and extend counts. The host
  collective is bracketed by `begin_ns` and `returned_ns`.
- Each `dispatch.rows` entry gives admission ID, prompt plus committed output
  length, processor computed length and cumulative cache hits before the
  commit. Missing states have a null row and a zero-based row and wire ID in
  `unresolved`. `input` gives row widths. The leading `len(prompt)` rows are
  prompt chunks with `prefix`, `replay` and full prompt lengths. `commit.rows`
  gives cumulative output, verify and cache counts for surviving requests.
- `verify` and `commit` follow the original in-flight index. Raw result
  `lengths` can include unused samples on partial prompts, padding, or results
  for retired requests. Check `flags` and the verify count. A `finish` with
  `from_verify` uses that same index. It records committed and prepared
  stream counts even for a silent cancellation. Other lifecycle, expert
  and send events carry the most recent dispatch index as a time marker.
- Each `send.rows` entry gives live ID or released wire ID, new output
  count, cumulative output count and optional finish reason. Match released
  rows in stream order to the corresponding finish and admission. This
  measures the handoff to the frontend, before transport. Startup uses a
  detached frontend. Receipt and external cancellation need client records.
- `load` contains the existing local expert window before rank reduction,
  including the slot map and optional step-kind split. `reduce_load` brackets
  the host sum. `plan` records selected placement and `apply` the layer rows
  issued to the data plane. A declined update can return empty counts and
  unchanged rows. Use the rebalance logs to identify skipped moves.
- Join the nested `forward.index` to the control index, checking rank, PID,
  phase, row count and first admission. Its clocks mark host launch,
  graph selection (decode variant and batch size or prefill buckets),
  submission and the existing copy wait. Null graph fields mean no such
  replay was observed. Idle ranks have no copy wait. Active records are
  written when the committed note reaches the forward thread, possibly after
  another launch. Compare the trailer's `dispatched` to the complete index
  set. These clocks cannot distinguish device computation from spin.

## Optional device events for request diagnostics

For a single Linux host with one data-parallel rank per GPU, set
`TOKENSPEED_REQUEST_EVENTS_DIR` as above and `TOKENSPEED_DEVICE_EVENTS` to
the served commit (40 lowercase hex digits) **before importing the runtime**.
Check that revision against the launcher. It labels the recording and does
not verify the installation. Leave the second variable unset for ordinary
request events. Use only for diagnostics. Stream events, host calls and file
writes can perturb scheduling. No extra tensor copies or device waits are
requested. The new files live under `device/device-RANK-PID.jsonl` so the
existing reader can still require exactly two root files per rank.

Each version 1 file contains the following newline-terminated records.

- `open` identifies the engine, revision and expected peer count. Each
  record has PID, native thread ID, rank, sequence number, cumulative drops
  and an `anchor` of monotonic, Unix, raw monotonic, monotonic nanoseconds,
  in read order. The outer samples bound uncertainty in the host clock
  mapping. Check for drift and clock steps between anchors.
- `submit` records each forward index, phase, local live requests, agreement
  (input rows, requests and extends by rank), query capacity for a decode
  replay, and `before` and `after` clock anchors around host submission.
  Join by launch, PID, rank and index to the control and forward files.
  Agreement return, dispatch, forward entry, device submission, completion
  thread wait and commit are separate boundaries. The control file owns
  the input widths, prompt chunks, cache history, replay, results and
  expert counts. A load snapshot covers a window of local physical routes
  before reduction. Check placement changes. Never assign a window's load
  to a single operation or assume the receiving rank's work from input size.
- `selection` labels full-width decode replays at capacities 96 and 120
  (`decode_96`, `decode_120`) and mixed groups with a 32768-input rank
  (`mixed_full`). The decode key requires six positions per live request
  and six per captured request. All peers participate, even a zero-row
  rank. Keep other capacities, widths, eager decodes, other prompts and
  startup as coverage. Reject missing peers and invalid work. Match the
  client's sending interval separately using the earliest control dispatch
  of the group, never time since server start. Keep both adjacent groups.
- `capture` describes a graph generation once, on first use. Its operations,
  stream handles and host timestamps describe **capture**, including any
  eager breaks. They are not replay timings. V4.1 target and DSpark layer,
  projection and feed-forward calls identify the input shape, strides and
  dtype. Projection metadata includes logical N and K and any supplied
  quantized layout. Draft blocks in a capture include padding. A replay's
  graph ID refers to this local generation. Use profiler graph/node
  correlation for internal activity, rejecting ambiguous matches.
- `result` gives the actual ranges for an index. Each invocation records
  fresh timing events on its stream outside graph capture. The host
  `record_start_ns` and `record_end_ns` pairs bracket marker submission,
  `begin_ns` and `return_ns` bracket the operation. These are monotonic
  nanoseconds. Use PID, thread, stream, host API intervals and profiler
  correlation IDs to locate kernels, copies and queue dependencies.
  `duration_ms` and `offset_ms` measure elapsed device time and start
  relative to that stream's first marker in this dispatch. Compare offsets
  only within that stream and dispatch. A successful poll bounds completion
  from above (`observed_ns`). If present, `last_pending_ns` is the start
  of the last poll that saw unfinished work, a lower bound on completion
  of the entire marker set. The completion thread observes the existing output
  fence. Idle participants have no such copy.
- The execution ranges cover input preparation, metadata, replay or eager
  execution and output staging where present. Split prefill records live
  and bucket rows on both sides of narrowing. Full mixed groups also
  bracket eager layer operations, stream branches and joins. A `peer` on a
  stream range is the other local stream handle. With draft overlap, the
  round graph can outlive the prefix wait on the execution stream. Capture
  streams need not correspond to the hardware queues used on replay.
- Require a single final `close`, consecutive sequences from one, zero
  drops, and exactly one submit and one successful result for each index
  through `dispatched`. Check the selection histogram, graph references,
  operation errors, identical peer agreements and all three files on every
  rank. Results can arrive out of order. The writer polls up to eight
  outstanding steps, with at most 1024 ranges per step. Overflow, marker
  failures and pending work at shutdown are losses. An absent trailer,
  truncated line, missing peer or missing successor leaves evidence incomplete.

Elapsed ranges can include gaps in host submission, dependency waits and
spin. Keep overlaps as unions of correlated device activity. Do not subtract
rank minima or classify fused exchange interiors without independent progress
measurements. Require matching tensor layouts, masks, cache views and actual
routed work for comparisons. Measure instrumentation effects with matched
inputs and verify outputs independently.

### Alternatives Considered

Timing events recorded inside a graph can be overwritten by a later replay.
Waiting before reuse changes overlap. Fresh events outside capture preserve
the dependencies and trade internal timing detail for safe replay identity.
Host timestamps alone cannot tell when the stream reached an operation.
