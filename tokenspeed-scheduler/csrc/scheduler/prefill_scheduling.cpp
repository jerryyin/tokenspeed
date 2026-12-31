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

#include "scheduler/scheduler.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include <spdlog/spdlog.h>

#include "fsm/forward_states.h"
#include "utils.h"

namespace tokenspeed {

Scheduler::PrefillContext::PrefillContext(Scheduler& scheduler, AdmissionFeedback& feedback, PlanBuild& build,
                                          std::span<Request* const> candidates, bool new_prompts_sealed,
                                          std::int32_t decode_reserve)
    : scheduler_{scheduler},
      feedback_{feedback},
      build_{build},
      candidates_{candidates},
      new_prompts_sealed_{new_prompts_sealed},
      decode_reserve_{decode_reserve} {}

std::span<Request* const> Scheduler::PrefillContext::Candidates() const {
    return candidates_;
}
const SchedulerConfig& Scheduler::PrefillContext::Config() const {
    return scheduler_.config_;
}

PrefillBudget Scheduler::PrefillContext::Budget() const {
    // Under --prefill-chunk-balance's cap the prefill work spends at most the
    // cap's tokens left, whatever the round's budget still holds; a spent
    // cap stops the round's prefill as a spent budget does. Without the cap
    // (0) this is the round's budget as before.
    std::int32_t tokens = build_.token_budget;
    bool cap_spent = false;
    if (build_.prefill_token_cap > 0) {
        const std::int32_t cap_left = std::max(build_.prefill_token_cap - build_.prefill_tokens, 0);
        tokens = std::min(tokens, cap_left);
        cap_spent = cap_left == 0;
    }
    return {.tokens = tokens,
            .kv_pages = build_.kv_page_budget,
            .request_slots = scheduler_.req_pool_allocator_.AvailableSlots(),
            .batch_slots = Config().max_batch_size - CheckedInt32(build_.operations.size()),
            .stopped = build_.Full(Config().max_batch_size) || scheduler_.lone_requests_.ActedInPlan() || cap_spent,
            .request_cap = build_.long_prefill_cap};
}

bool Scheduler::PrefillContext::Eligible(const Request& request) const {
    if (build_.options.cost_hold && !build_.options.allow_prefill && request.Is<fsm::Prefilling>()) return false;
    const bool eligible = !build_.Scheduled(request) &&
                          (request.Is<fsm::Prefilling>() ||
                           (request.Is<fsm::Submitted>() && !new_prompts_sealed_ && Budget().request_slots > 0));
    if (auto* journal = scheduler_.journal_.get()) {
        CacheJournal::Scope scope{journal, request.AdmissionId()};
        const auto budget = Budget();
        journal->Record("eligible", eligible, request.Is<fsm::Submitted>(), request.Is<fsm::Prefilling>(),
                        build_.Scheduled(request), new_prompts_sealed_, budget.request_slots, budget.batch_slots,
                        budget.tokens, budget.kv_pages, budget.request_cap, budget.stopped);
    }
    return eligible;
}

bool Scheduler::PrefillContext::containsCandidate(PrefillCandidate candidate) const {
    return candidate.request != nullptr && candidate.index < candidates_.size() &&
           candidates_[candidate.index] == candidate.request;
}

bool Scheduler::PrefillContext::PrefillAllowed(const Request& request) const {
    if (build_.options.cost_hold && !build_.options.allow_prefill) {
        return request.Is<fsm::Submitted>() && scheduler_.belowPrefillWatermark();
    }
    const bool allowed = scheduler_.prefillAllowed(request, build_);
    if (auto* journal = scheduler_.journal_.get()) {
        CacheJournal::Scope scope{journal, request.AdmissionId()};
        journal->Record("allowed", allowed);
    }
    return allowed;
}

std::int32_t Scheduler::PrefillContext::EstimateRemaining(Request& request) {
    if (request.Is<fsm::Prefilling>()) return request.UnscheduledPrefillSize();
    const auto match = scheduler_.matchPrefixAtAdmission(&request);
    if (match.waits_for_eviction_store) return std::numeric_limits<std::int32_t>::max();
    const auto hit = std::max(match.probe.device.num_common_tokens, match.probe.host.num_common_tokens);
    return CheckedInt32(std::int64_t{request.PrefillSize()} - hit + scheduler_.coordinator_.ReplayTokens(hit));
}

std::optional<std::int32_t> Scheduler::PrefillContext::WholePromptTokens(Request& request, Request* resident_holder) {
    bool has_state_group = false;
    for (std::int32_t i = 0; i < scheduler_.coordinator_.NumGroups(); ++i) {
        has_state_group = has_state_group || scheduler_.coordinator_.GroupIsState(static_cast<std::size_t>(i));
    }
    return scheduler_.wholePromptTokens(request, resident_holder, has_state_group);
}

PrefillAdmission Scheduler::PrefillContext::Admit(const PrefillAllocation& allocation) {
    if (!containsCandidate(allocation.candidate)) {
        throw std::invalid_argument("prefill allocation must name a round candidate");
    }
    if (allocation.max_tokens < 0 || allocation.max_tokens > build_.token_budget || allocation.yield_tokens < 0) {
        throw std::invalid_argument("prefill allocation must fit the remaining token budget");
    }
    if (allocation.capped && (build_.long_prefill_cap <= 0 || allocation.max_tokens != build_.long_prefill_cap ||
                              allocation.max_tokens >= build_.token_budget)) {
        throw std::invalid_argument("a capped prefill allocation must be the round's cap, below the budget left");
    }
    if (allocation.completion != PrefillCompletion::kAllowPartial &&
        allocation.completion != PrefillCompletion::kRequireComplete) {
        throw std::invalid_argument("unknown prefill completion constraint");
    }
    auto* journal = scheduler_.journal_.get();
    CacheJournal::Scope scope{journal, allocation.candidate.request->AdmissionId()};
    if (journal)
        journal->Record("offer", allocation.candidate.index, allocation.max_tokens, allocation.capped,
                        allocation.yield_tokens, allocation.completion == PrefillCompletion::kRequireComplete);
    const auto rejected = [journal](PrefillAdmissionStatus status) {
        if (journal) journal->Record("reject", static_cast<int>(status));
        return PrefillAdmission{status};
    };
    if (Budget().stopped) return rejected(PrefillAdmissionStatus::kStopped);
    Request& request = *allocation.candidate.request;
    if (!Eligible(request) || allocation.max_tokens == 0) return rejected(PrefillAdmissionStatus::kUnavailable);
    const bool first = request.Is<fsm::Submitted>();
    const bool must_complete = allocation.completion == PrefillCompletion::kRequireComplete;
    if (!first && must_complete) return rejected(PrefillAdmissionStatus::kUnavailable);
    // A failed resident owns the capacity priority. A retry of that same
    // request may still proceed without letting another request overtake it.
    if (blocked_resident_ && blocked_resident_ != &request) return rejected(PrefillAdmissionStatus::kStopped);
    if (serial_holder_ && !(Config().role == Role::kP && first && must_complete)) {
        return rejected(PrefillAdmissionStatus::kStopped);
    }
    if (!PrefillAllowed(request)) return rejected(PrefillAdmissionStatus::kStopped);
    // Check the current hit including replay, not the submission estimate.
    // Stop at the first ordinary prompt, even when a hit is waiting behind it.
    if (build_.options.cost_hold && !build_.options.allow_prefill && EstimateRemaining(request) > 1) {
        return rejected(PrefillAdmissionStatus::kStopped);
    }
    feedback_.admission_failed = false;
    feedback_.chunk_gave_way = false;
    auto operation = scheduler_.schedulePrefillCandidate(build_.plan, feedback_, &request, allocation.max_tokens,
                                                         decode_reserve_, build_.load_backs, build_.kv_page_budget,
                                                         allocation.yield_tokens, must_complete);
    if (!operation) {
        if (!feedback_.admission_failed) return rejected(PrefillAdmissionStatus::kUnavailable);
        if (!must_complete) spdlog::debug("[Scheduler] prefill {} blocked on capacity", request.Id());
        feedback_.NoteCapacityBlocked(&request);
        if (!first) blocked_resident_ = &request;
        return rejected(PrefillAdmissionStatus::kCapacityBlocked);
    }
    if (first) scheduler_.prefill_policy_->FirstAdmissionSucceeded(candidates_, request);
    if (!must_complete) {
        spdlog::debug("[Scheduler] prefill {} scheduled ({} tokens)", request.Id(), operation->input_length);
    }
    const PrefillAdmission result{.status = PrefillAdmissionStatus::kScheduled,
                                  .input_tokens = operation->input_length,
                                  .incomplete = request.Is<fsm::Prefilling>(),
                                  .chunk_gave_way = feedback_.chunk_gave_way};
    if (allocation.capped) {
        Scheduler::noteCappedPrefill(build_, allocation.max_tokens, result.input_tokens,
                                     result.incomplete ? request.UnscheduledPrefillSize() : 0);
    }
    if (journal) journal->Record("scheduled", result.input_tokens, result.incomplete, result.chunk_gave_way);
    scheduler_.pushOperation(build_, request, std::move(*operation));
    request.TrackScheduledForward();
    if (result.incomplete) {
        // The row joins the incomplete suffix. A chunk the cap ended keeps no
        // line (vLLM's long_prefill_token_threshold): the budget it leaves
        // goes on to the requests behind it. Any other incomplete chunk
        // holds the line, as without the cap.
        if (!incomplete_rows_begin_) incomplete_rows_begin_ = build_.operations.size() - 1;
        if (!allocation.capped) serial_holder_ = &request;
    } else if (incomplete_rows_begin_) {
        // P carry/fill admits the partial holder first, and a capped chunk
        // may precede a completing prompt; either way the complete prompt
        // executes before every incomplete row, preserving the output prefix
        // contract (docs/design/unified_path.md). With one incomplete row
        // this is the holder's rotation as before the cap.
        const auto first = build_.operations.begin() + static_cast<std::ptrdiff_t>(*incomplete_rows_begin_);
        std::rotate(first, build_.operations.end() - 1, build_.operations.end());
        ++*incomplete_rows_begin_;
    }
    return result;
}

}  // namespace tokenspeed
