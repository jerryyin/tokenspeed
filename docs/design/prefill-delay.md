# Prefill delay: batching prefill work into rounds

A fused engine answers prefill and decode from one scheduling loop. Under
continuous traffic, a prompt that arrives while the engine decodes is admitted
on the very next round. That is the right default for a single replica, and
the wrong one for an attention-DP deployment:

* A round's forward costs the whole group `max` over its ranks: with
  attention DP every rank publishes its batch and joins the same collectives,
  so one rank extending a prompt lengthens the round for every rank.
* A rank whose batch carries prefill rows runs the extend path: eager, on the
  normal DeepEP legs (`use_deepep_low_latency` answers `all_decode_or_idle`
  for the group), and outside the decode CUDA graph. Every such round is a
  round the whole group does not spend decoding.
* A prefill that arrives alone is also a *small* prefill: it pays the fixed
  cost of an extend round (kernel launch, dispatch, graph switch) for one
  chunk instead of filling `max_scheduled_tokens`.

`--prefill-attempt-interval` and `--prefill-any-attempt-interval` add a gate:
the fused scheduler schedules no prefill work on most rounds and admits it in
**windows**, so several prompts (and several ranks' prompts) batch into the
same few rounds. The gate is the control-plane half of the mechanism; the
scheduler half is `Scheduler::PlanOptions::allow_prefill` and
`Scheduler::ProbePrefillGate`.

<a id="1-the-two-attempt-points"></a>
<a id="_1-the-two-attempt-points"></a>
## The two attempt points

The gate counts rounds since the last round that scheduled prefill work
(`rounds_since_prefill`). The following table shows when each attempt point
opens:

| Point | When | Opens when |
| --- | --- | --- |
| ANY | `rounds != 0 && rounds % any_interval == 0` | any rank wants prefill |
| ALL | `rounds % attempt_interval == 0` | every rank that would decode also wants prefill |

ANY wins when both fall on the same round. Every other round plans decode
only. A round that scheduled prefill resets the counter to 0, and round 0 is
an ALL point, so a burst drains in consecutive prefill rounds; it is the
scattered arrival that waits for a window.

`--prefill-single-round` makes a window one prefill round: round 0 is not an
ALL point while any rank has decode work, so a standing backlog does not
drain in consecutive prefill rounds and the next ALL point is
`attempt_interval` rounds later. Round 0 stays an ALL point when no rank
decodes, so an idle engine still admits at once; ANY points are unchanged.
The flag is off by default.

The two intervals are the whole policy:

* **ALL** is the throughput knob. Opening the gate costs the group a round on
  the extend path, so the ALL point opens it only when every rank that would
  otherwise decode has prefill work to put in that round: one rank's prefill
  never interrupts the others' decode alone.
* **ANY** is the latency bound. A rank whose prompt waits must not wait
  forever, so at least every `any_interval` rounds one rank's backlog is
  enough. It must be at least `attempt_interval`; otherwise the ALL points a
  burst relies on could never be reached twice in a row.

The gate applies to the fused role only. A prefill node (P role) is prefill
by construction, and a decode node's prompts are its peer's work; both ignore
`allow_prefill`, and `ServerArgs` refuses the intervals with a
disaggregated launch.

`ServerArgs.prefill_delay` returns `None` only when both intervals are unset
(and `--prefill-single-round` is off; the flag alone is refused).
An incomplete pair raises `ValueError` at the property as well as during
startup validation, including after programmatic configuration changes.

The gate also cannot be combined with `--prefill-decode-interval` (the local
policy for [fused prefill and decode scheduling](scheduler.md#33-fused--one-engine-everything-local)).
A local interval could close a rank's prefill after the group opens a window,
breaking alignment; the group gate could also hold a prompt whose local delay
budget is exhausted. `ServerArgs` refuses the combination. Leaving the gate
unset preserves the local interval's scheduling and per-request bound.

<a id="2-what-a-rank-votes-with"></a>
<a id="_2-what-a-rank-votes-with"></a>
## What a rank votes with

`Scheduler::ProbePrefillGate` answers two questions, read once per round:

* `wants_prefill`: a resident chunk is waiting, **or** a new prompt is
  waiting and the Device pool is at most `kPrefillWatermark` (0.9) full. A
  prompt still waiting on its storage read counts as new work: it holds no
  schedulable chunk or Device reservation yet.
* `has_decode_work`: the round would otherwise run a first decode or a
  decoding request.

A rank with no decode work protects nothing, so the ALL point does not treat
it as a blocker: `open = all(want || !decodes)`. A strict `all(want)` would
hold a prompt in an otherwise idle engine for a whole `any_interval`, and
would stall the first ranks of a batch whose peers already finished.

For new prompts the watermark also bounds what ANY can open: a rank above
0.9 with no resident chunk does not vote to open the group's gate. Its new
backlog waits for occupancy to fall to the watermark or below, so its wait
depends on the workload, not only `any_interval`. Resident chunks remain
eligible at high occupancy and can finish to release their reservations.

A pressured rank with decode work and no resident prefill publishes
`want=false, decodes=true`, blocking ALL for the whole group. Peers with
backlog may therefore wait for ANY even when their own pools have room. Under
skewed request routing, `any_interval` controls those peers' cadence too.

<a id="3-agreement-without-a-second-collective"></a>
<a id="_3-agreement-without-a-second-collective"></a>
## Agreement without a second collective

`probe_prefill_gate` is called in `EventLoop::dp_round`, and its two booleans
ride the per-round batch all-gather that already publishes `num_tokens`,
`batch_size`, and `num_extends`. Each rank therefore sees every rank's probe
before its next plan, and the counter is updated from the same gathered rows
(`any(num_extends > 0)` resets it; an all-idle round resets it too, so a
prompt arriving at an idle engine sees an ALL point). Both inputs to the
decision are rank-identical, so every rank opens its gate on the same round —
which is what makes the prefills of different ranks land in the same rounds.
No extra collective is added, and no rank can diverge into a vote the others
do not join.

The cost of reading the previous round's probes is one round of staleness:
a prompt admitted this round is first considered by the next round's vote.
The gate's intervals are tens of rounds, so that is noise; and an open gate
with nothing to schedule plans exactly as a closed one.

The vote is the group's *permission*, not an order to every rank. A rank
plans prefill only when the vote opens **and** its own `wants_prefill` is
true, read fresh from the scheduler at plan time rather than from the
gathered copy. Above the watermark a rank with only new prompts publishes
`want=false`, even if its peers open an ANY window. A resident chunk makes
the local vote true regardless of pressure, but the scheduler still checks
the watermark before admitting new prompts in that plan.

Without attention DP there is no group to agree with: the same gate runs on
the rank's own probe, and only its batching effect remains.

<a id="4-what-the-gate-does-not-hold"></a>
<a id="_4-what-the-gate-does-not-hold"></a>
## What the gate does not hold

`allow_prefill=false` skips `scheduleLocalPrefillWork` on the fused role:
resident chunks as well as fresh prompts. A chunk that kept extending every
round would keep the group off its decode path for exactly as long, which is
what batching is meant to avoid; the next open round resumes it. Retraction
restores (`scheduleReadmission`) still run: they are cache operations that
resume a suspended request and take no prefill tokens. Decode work, aborts,
cache-op acknowledgments, storage ticks, and weight updates are untouched.
With `enable_mixed_prefill_decode` the decode batch's
`pending_prefill_reserve` drops to 0 when the gate is closed, since no
prefill can ride beside it.

The same permission and watermark checks apply to capacity retraction:
an ineligible prefill neither triggers a retraction nor receives its grant.
Every prefill alternative in the blocker-redirect order is checked again,
so retrying admission cannot bypass the gate. Decode-driven retraction and
readmission restores keep their ordinary behavior. For more information, see
[capacity retraction and readmission](scheduler.md#2-retraction-when-admission-fails).

The gate only matters when the rank has a free batch slot: `max_batch_size`
is `--max-num-seqs` divided by the attention-DP size, and a full batch
already defers prefill silently (`PlanBuild::Full`). A deployment that wants
the gate to choose *when* to prefill, rather than have a full batch choose
for it, must leave slots free.

<a id="5-balanced-prompt-chunks"></a>
<a id="_5-balanced-prompt-chunks"></a>
## Balanced prompt chunks

An open round lasts as long as its busiest rank, and with the gate every
rank's prompt tokens land in the same rounds. `--prefill-chunk-balance
ALPHA[:KEEP]` (off by default) caps each rank's share of such a round:

* With the option, `dp_round` asks the probe for `prefill_tokens_ready` too:
  the prompt tokens the rank's next open round would compute without a cap,
  in the serial policy's order (resident chunks, then new prompts below the
  watermark less their cached prefix, one per free request slot), each at
  most the per-request cap, all within `max_scheduled_tokens` less the
  decode rows' tokens in mixed mode. It rides the same all-gather as an
  eighth column (0 without the option).
* In a round the gate opens while some rank would decode, every rank computes
  `cap = ceil(ALPHA x mean(ready))` from the gathered rows, so the cap is the
  same everywhere, and plans with `PlanOptions::prefill_token_cap = cap`.
  `PrefillContext::Budget()` then hands the policy at most the cap's tokens
  left: the round's prefill chunks together compute at most `cap` prompt
  tokens; decode tokens do not count. The scheduler raises the cap to the
  smallest chunk a round may cut (`MinPrefillChunkTokens`, a whole State
  checkpoint segment), so a capped rank always advances.
* The tokens the cap leaves stay resident or waiting, as behind a closed
  gate, and the next open round resumes them. The cap adds no prefill rounds.
* With KEEP, a rank's cap is never below the tokens the cap already held back
  KEEP open rounds (`ChunkCarry`), which bounds a token's extra wait to KEEP
  open rounds.
* No cap applies without attention DP (`ServerArgs` refuses the option),
  without the gate (refused), or in a round no rank would decode: such a
  round holds no decode back.

The cap only shortens the busiest ranks' chunks; it never moves work to
another rank. A rank that carries more than its share of the prompts (a
skewed router) therefore builds a backlog under it. The replay that sized the
setting is the toolkit's `batch_log.py itl-budget --hold-replay
LABEL=count/ALPHA[:KEEP]` (`QUEUE_REPLAY_RULE`).

<a id="6-a-window-held-in-time"></a>
<a id="_6-a-window-held-in-time"></a>
## A window held in time

The count points space windows in rounds, and a round's length follows its
load: light decode rounds come quickly and bring the next window early, full
ones late. The spacing in seconds therefore spreads, and each long interval
fills the next prompt-carrying round, which sets the tail of the time between
output tokens. `--prefill-hold-ms MS[@FLOOR]` (off by default) spaces the
windows in time instead:

* With the option, each rank publishes its own clock (microseconds since its
  loop started) as a ninth column of the per-round all-gather (0 without the
  option). Every rank reads the **first gathered rank's** clock, so the
  group's time is the same on every rank whatever each rank's own clock says
  (`HoldClock`). A gather that resets `rounds_since_prefill` (some rank
  scheduled prefill, or every rank was idle) sets the anchor; every gather
  sets the elapsed time since it.
* While some rank would decode, the window opens at round `q` since the last
  round that scheduled prefill when `q - 1 >= FLOOR` (`rounds_since_prefill
  >= FLOOR`; FLOOR is 1 when not given) and the group's time since that
  round, read at round `q - 1`'s gather, is at least MS. There one rank's
  backlog opens it (the ANY vote).
* The hold **replaces** the ALL and ANY points as the release; it still
  needs `--prefill-attempt-interval` and `--prefill-any-attempt-interval`,
  which turn the gate on (the probe, the gathered votes, the counter), but
  their values no longer time a window. The release takes the ANY vote
  because the served gate (`--prefill-attempt-interval 16
  --prefill-any-attempt-interval 16`) already takes it at every point (ANY
  wins when both fall on one round), and no ALL point opens a window early,
  since an early window is what brings back the spread the hold removes. MS
  0 is the count gate at FLOOR with that vote.
* The round after a prefill round is decided as the count gate decides it:
  with `--prefill-single-round` it is shut while any rank decodes; without
  it, it is the ALL point at which a window continues while every decoding
  rank still wants prefill. FLOOR >= 1 therefore keeps
  `--prefill-single-round`'s one round a window.
* A round in which no rank would decode opens as an idle engine's does: it
  holds no decode back.
* `--prefill-chunk-balance` caps the chunks of whatever round the hold
  opens, as it caps a count point's.
* `ServerArgs` refuses the option without the gate, without attention DP (one
  rank has no group time to agree on) and, through the gate, with
  disaggregation; the host refuses it when the control plane gathers no DP
  rows.

The decision reads only gathered values (`prefill_gate_open`), so every rank
opens the same rounds. The replay that sized it is the toolkit's
`batch_log.py itl-budget --hold-replay LABEL=MS[@FLOOR]` (`HOLD_REPLAY_RULE`),
whose `match` setting is the hold with the count gate's mean spacing.

## Experimental cost-based release

`--prefill-cost-hold` replaces count and clock timing on a fused, mixed FIFO engine with one coordinated worker per attention-DP rank. Both attempt intervals must be set to enable the gate. Their values do not time a release, so 1 and 1 suffice. Omit single-round, fixed hold and chunk balancing. Every worker must use the same configuration and compiled build. Without this option the gather keeps its nine columns.

The experiment appends eight values to the same gather. Each rank supplies the latest completed forward's prompt inputs (−1 for none), elapsed nanoseconds, whether prompt work exists, offered inputs, decode count, eligible queue length, remaining input budget and whether the rank is active. The next plan uses the decision from those ordered rows. A dummy contributes time without creating a completion. Global idle clears the wait and skips the next timing sample while retaining the fit.

The policy learns the extra time for a mixed step from its peak and total prompt inputs above the decode baseline. It compares avoidable decode delay with the waiting prompts' accumulated and projected delay, weighted by 0.16. A release follows at three seconds of charged wait. Periods with completed prompt work do not count toward that limit, and admission can still wait for slots or cache capacity.

A rank with no remaining decode work can proceed immediately. Otherwise a hold defers resident chunks and allows only fresh one-input hits at the front of the waiting queue, stopping at the first ordinary prompt. The scheduler rechecks the current hit including replay and still enforces its watermark. A one-input resident tail counts as prompt work.
