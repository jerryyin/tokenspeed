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

## Local prefix cache journal

The [opt-in journal](../configuration/observability.md#local-prefix-cache-journal) records Device index and allocator operations in scheduler order. Router KV events describe a prefix-closed view after reconciliation. They can hide a removal and a replacement in the same round, and cannot describe a rejected attempt.

Read newline-terminated space-separated rows as `sequence admission event integers`. Require a single version-1 `empty` at sequence 1, consecutive sequence numbers, complete group metadata and one last `close`. Reject malformed or missing records, unknown versions, absent ranks and ambiguous joins. A byte limit, failed write, missing numeric admission ID or tag failure invalidates the stream by withholding `close`. Teardown of the scheduler itself is outside the observation. Do not treat a missing suffix as an empty cache.

Join by launch and PID to the control file for the rank. Admission is the control `admit.id`, zero for work without an active request scope. It names the operation in progress, which can release another request's blocks. Pair successive `batch` groups with successive **non-idle** control dispatches, retaining their actual `index`. Require exact agreement on row count, number of prompt rows, zero-based positions, IDs, input lengths, prefixes and replay. Check all control and forward integrity rules above. A cache-only plan has no dispatch and an idle participant has no local batch. Never number dispatches by counting plans. Use the client join to distinguish warmup from profile, or cancellation from an ordinary finish.

### Journal records in version 1

Fields below follow the event name. Counts of prompt positions are in tokens. Booleans are 0 or 1. A tag is two unsigned decimal words of a 128-bit HMAC-SHA256 truncation over the native chained digest, with a fresh random key per scheduler kept only in memory. Compare both words only within this file. The key chain uses actual scheduler inputs after formatting. Equal lengths alone establish nothing, and tags carry a small collision risk.

| Event | Fields and meaning |
| --- | --- |
| `empty` | Version, PID, byte limit, usable Device parents, prefix page width, minimum recomputed tail setting, batch slots, resident slots, scheduled token budget, KV page limit, decode width, group count, long prefill cap, usable snapshot parents, snapshot slots. Initially no live blocks. |
| `group` | Zero-based ordinal, kind (0 full, 1 window, 2 state), block width, virtual pages including null, children per parent, shards, window, sink, replayable, checkpoint alignment, separate mapped pool. |
| `submit` | Prompt length, caller cache cap, initial probe bound. A cleared or missing cache entry does not change the submitted tags. |
| `page`, `end`, `ready`, `tail`, `diverge` | Boundary length and tag. All full submitted pages, final partial prompt, proposed publication (including generated pages), matching inspected tail, or requested prefix at a divergent tail encountered by the search. A proposal can fail. Only index operations change residency. |
| `plan` | Prefill allowed, apply watermark, prefill token cap, free request slots, empty parents. |
| `eligible` | Decision, submitted, prefilling, already scheduled, newcomers sealed, request and batch slots left, token and KV page budgets, active request cap, stopped. Only actual policy checks appear. |
| `allowed`, `offer` | Prefill permission, or candidate ordinal, quota, capped, yield, must complete. |
| `prefill`, `first` | Prefill attempt gives budget, KV page budget, decode reserve, yield, must complete, first chunk. First chunk gives budget, KV token limit, yield, must complete, free slots. |
| `estimate`, `lookup` | Submission estimate gives its bound. Admission or sizing lookup gives probe cap and effective inclusive bound after the caller cap and required prompt tail. |
| `walk`, `try`, `check` | Closed-group walk gives group, bound and covered block span. Candidate gives boundary. A group check gives ordinal and acceptance. Short circuits can skip groups. |
| `missing` | High and low inclusive boundaries and missing-group bit mask (bit i names group i). Descend by page width. Matching tails have a single boundary. These are read-only availability checks under the bound, including candidates skipped by the search. Replayable groups never constrain the mask. |
| `hit`, `chunk`, `fit` | Hit gives common, KV and closed KV reach. Chunk gives remaining budget, initial new work and replay. Each allocation plan gives success, shared and mapped shortfall flags, empty parents, computed frontier (−1 on first admission). Retries remain separate. |
| `admit`, `scheduled`, `reject` | First admission gives claimed hit, replay, new work and access epoch. Scheduled gives total input, incomplete and yielded. Rejection gives 1 unavailable, 2 capacity blocked or 3 stopped. |
| `batch`, `row` | Nonempty batch gives rows and prompt rows. Row gives position, input, restart (−1 on decode), replay, request pool slot. On first prefill, restart plus replay is the claimed hit. |
| `decode`, `result`, `finish`, `abort`, `settle` | Decode gives computed frontier and requested reserve. Result gives outstanding count before landing and token count. Finish and abort give outstanding count. Settlement gives publication permission. |
| `alloc`, `refs` | Fresh generation, group, parent and slot, initially one owner. Reference changes give generation and new strong count. Zero frees the slot. A published entry is pinned above one. Private blocks can have multiple owners too. |
| `publish` | Generation, group, within-page block offset, logical block index, access epoch, kind (0 chunk, 1 endpoint), tag. Index by group, tag and offset. |
| `reuse`, `touch`, `dedup`, `move` | A claimed generation, a generation with new effective epoch and kind, a duplicate and its canonical generation, or old and replacement generations for the same entry. |
| `victim` | Group, parent, slot, cause flags in order (admission, watermark, request reclaim, stranded suffix, restore, flush, tail cap, dead entry, compaction), demoted, superseded. |
| `evict`, `remove` | Victim generation and actual index deletion respectively. A deletion can also invalidate a pinned entry. Track allocation lifetime separately. |
| `clear`, `cleared`, `retract`, `restore` | Clear attempt includes lower tiers flag, then success. Retraction publication and restoration attempts are markers. Snapshot contents and transfers are outside this Device journal. |

For example, two groups with a missing mask of 2 at boundary 4 agree on the first group's availability. The second group prevents a joint hit there. Check whether an earlier request's tag at 4 matches, then locate its publication, any removal and any subsequent replacement **before** this probe. A later publication cannot explain this hit. The file does not observe routing, client rendering, GPU completion or which work would have run under a different schedule.

## Optional device events for request diagnostics

For a single Linux host with one data-parallel rank per GPU, set
`TOKENSPEED_REQUEST_EVENTS_DIR` as above and `TOKENSPEED_DEVICE_EVENTS` to
the served commit (40 lowercase hex digits) **before importing the runtime**.
Check that revision against the launcher. It labels the recording and does
not verify the installation. Leave the second variable unset for ordinary
request events. Use only for diagnostics. Stream events, host calls and file
writes can perturb scheduling. With capacity events off, no extra tensor
copies or device waits are requested. The new files live under
`device/device-RANK-PID.jsonl` so the existing reader can still require
exactly two root files per rank.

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

### Optional admission and acceptance records

Also set `TOKENSPEED_CAPACITY_EVENTS=1` before import on every rank to
extend the same device file. This needs both device-event settings above.
The default leaves graph contents, host transfers and all schemas unchanged.
Use a fresh process for each configuration. Check `open.capacity=true`,
`role` (the literal disaggregation mode, `"null"` for aggregate serving),
and `dp_rank`. For aggregate replay require one worker per rank, matching
control `dp`, global rank and peer position. Reject missing or conflicting
metadata, even when a file exists.

For each launch, PID and rank, use these observations in order:

1. Control `admit` is the local registration point. The rank already owns
   the request. The control thread has enqueued its data-plane admission,
   but has yet to submit the batch to the scheduler. Match the wire ID to
   one client attempt and use the numeric admission thereafter. Neither
   gateway arrival, the routing decision nor the order seen by the gateway
   is visible here.
2. Device `forward_admit` observes the forward thread entering the admission
   task before settling prior work. `forward_release` observes removal from
   its live map. Both carry ordered `admissions`, phase and `after_index`
   (the last local forward launched, zero before the first). Their anchors
   time the observer on that thread. Registration and execution of the
   admission task can race. Do not subtract their clocks for queue time.
3. For the first dispatch containing the admission in its leading prompt
   rows, local selection has already happened by `agreement.begin_ns`.
   Count intervening dispatch opportunities from the control sequence.
   Registration to that agreement bounds the wait from scheduler insertion
   to first selection from above. It includes other host work, and may
   include admission gates. Neither exact scheduler instant is sampled.
   Keep admissions that never run, pending aborts and partial prompts.
4. Separate agreement return, dispatch, `submit.execute_ns` (monotonic
   entry to Python plan execution), forward entry and submission. A
   standalone idle call has no plan entry. Require `submit.admissions` in
   exact dispatch row order, including an empty vector for idle. Require
   admission before use and release after last launch in forward-thread
   order. A result may arrive after release or a later launch.
5. Join `result.acceptance` to `submit`, control `verify` and `commit`
   by index, then by zero-based row and admission. Check `extends`,
   `prefill_outputs`, `decode_width` and every `post_stop` against the
   returned lengths. The first two counts distinguish prompt requests
   from the prefix with output storage. Only rows from `extends` onward
   are decode. Ignore graph padding, never a dispatched trailing row.
   Idle results carry no acceptance.
6. `pre_stop` is the width after verification, bootstrap restrictions and
   draft rewrites, immediately before device stop handling. It includes
   the target token. It does not expose a random number. `ended` is the
   device stop word, including a previously stopped row. For example,
   4 to 1 with a matching length finish loses three at the device. A
   later 3 to 0 with no new commit for that retired admission is discarded
   work. For a live return, compare the post-stop width to the output
   increment from `commit` or matching `finish.from_verify`. Check the
   verify increment, flags, abort and send separately. A null commit
   alone does not distinguish terminal work from a discard. Never charge
   a discarded row again as a terminal cut.

The optional copy into a fixed int32 buffer in the backed `runtime_states`
region runs inside each decode replay. Each live invocation first clears
its prefix to an invalid sentinel. Output staging copies that prefix to
fresh host storage without blocking, alongside the existing returned
widths and end flags. Only a successful poll including the output staging
end marker permits reading them. The same eight pending steps bound their
lifetime. Bad keys, missing staging or sampling, invalid widths, overflow
and pending tails report errors and drops. Reject a missing result, peer,
closure or unresolved row. Preserve the observed prefix without inventing
a terminal time. This option adds work and can change timing. Compare
clocks on the same host and separate client warmup, sending, grace and
cancellation from engine startup and unscored probes.

### Alternatives Considered

A Python read during capture would see no subsequent draws. Reading the
shared device buffer after a later launch risks attributing the next
request's width to the previous one. Each launch stages its own snapshot.

Timing events recorded inside a graph can be overwritten by a later replay.
Waiting before reuse changes overlap. Fresh events outside capture preserve
the dependencies and trade internal timing detail for safe replay identity.
Host timestamps alone cannot tell when the stream reached an operation.
