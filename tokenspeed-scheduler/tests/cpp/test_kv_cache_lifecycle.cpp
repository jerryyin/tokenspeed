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

// End-to-end lifecycle tests for the two-level KV-cache FSM path.
// Config: two cache groups (full + sliding-window), no L2/L3.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <unistd.h>
#include <array>
#include <optional>
#include <set>

#include "integration_test_helper.h"

namespace tokenspeed::test {

class KvCacheLifecycleTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 32;
        cfg.host_allocator.total_pages = 32;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        CacheGroupConfig full_grp;
        full_grp.group_id = "full";
        full_grp.block_granularity = cfg.prefix_granularity;
        full_grp.total_pages = cfg.device_allocator.total_pages;
        full_grp.cache_blocks_per_lcm_block = 2;
        full_grp.attn_kind = AttnKind::kFull;

        CacheGroupConfig swa_grp;
        swa_grp.group_id = "swa";
        swa_grp.block_granularity = cfg.prefix_granularity;
        swa_grp.total_pages = cfg.device_allocator.total_pages;
        swa_grp.attn_kind = AttnKind::kSlidingWindow;
        swa_grp.sliding_window_tokens = 4;

        cfg.cache_groups = {full_grp, swa_grp};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(KvCacheLifecycleTestSuite, ConstructAndSubmitWaiting) {
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    EXPECT_EQ(scheduler_->DecodingSize(), 0u);
}

TEST_F(KvCacheLifecycleTestSuite, SingleRequestPrefillDecodeFinish) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    ExecutionPlan prefill_plan = PlanOnce();
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
    ASSERT_NE(prefill, nullptr);
    ASSERT_EQ(prefill->BlockTables().count("full"), 1u);
    ASSERT_EQ(prefill->BlockTables().count("swa"), 1u);
    EXPECT_EQ(prefill->BlockTables().at("full").size(), 1u);
    EXPECT_EQ(prefill->BlockTables().at("swa").size(), 1u);
    const auto full_prefill_row = prefill->BlockTables().at("full").at(0);
    ASSERT_GE(full_prefill_row.size(), 2u);
    EXPECT_NE(full_prefill_row[0], full_prefill_row[1])
        << "two child slots in one LCM block need distinct kernel page ids";
    ASSERT_EQ(prefill_plan.pages_to_zero.count("full"), 1u);
    ASSERT_EQ(prefill_plan.pages_to_zero.count("swa"), 1u);
    EXPECT_EQ(prefill_plan.pages_to_zero.at("full"), full_prefill_row);
    EXPECT_EQ(prefill_plan.pages_to_zero.at("swa"), prefill->BlockTables().at("swa").at(0));

    SendForwardDone("r1", {42});
    EXPECT_EQ(scheduler_->PrefillSize(), 1u);

    // Swa null hole first appears at decode step 1 (window=4 tokens = 2 pages).
    // last_plan must outlive the loop: the ForwardBatch is owned by its plan.
    std::optional<ExecutionPlan> last_plan;
    int tok = 43;
    for (int step = 0; step < 4; ++step) {
        last_plan = PlanOnce();
        ASSERT_NE(FindForwardBatch(*last_plan), nullptr);
        EXPECT_EQ(scheduler_->DecodingSize(), 1u);
        SendForwardDone("r1", {tok++});
    }
    const ForwardBatch* last_decode = FindForwardBatch(*last_plan);
    ASSERT_NE(last_decode, nullptr);

    const auto full_row = last_decode->BlockTables().at("full").at(0);
    for (std::int32_t id : full_row) {
        EXPECT_GT(id, 0) << "full row should keep history with no null/padding hole";
    }
    const auto swa_row = last_decode->BlockTables().at("swa").at(0);
    EXPECT_NE(std::find(swa_row.begin(), swa_row.end(), 0), swa_row.end())
        << "swa row should contain a null hole after the sliding window slides";

    SendFinish("r1");
    PlanOnce();
    EXPECT_EQ(scheduler_->DecodingSize(), 0u);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

// AvailableLcmBlocks() reports the shared BlockPool.
TEST_F(KvCacheLifecycleTestSuite, AvailableLcmBlocksReportsSharedPool) {
    const std::int32_t idle = scheduler_->AvailableLcmBlocks();
    // 32 total pages, block 0 is the never-allocated null placeholder.
    EXPECT_EQ(idle, 31);

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();
    EXPECT_LT(scheduler_->AvailableLcmBlocks(), idle)
        << "prefill draws from the shared pool and the bound accessor must see it";

    SendForwardDone("r1", {42});
    SendFinish("r1");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), idle);
}

// The per-step gauge splits the pool into empty, active and cache-only
// parents without asking who holds each child. Only prefix caching keeps a
// finished request's pages as cache-only parents, and the suite disables it.
TEST_F(KvCacheLifecycleTestSuite, EmptyAndActiveLcmBlocksPartitionThePool) {
    config_.disable_prefix_cache = false;
    scheduler_ = std::make_unique<Scheduler>(config_);

    const std::int32_t total = scheduler_->EmptyLcmBlocks();
    EXPECT_EQ(total, scheduler_->AvailableLcmBlocks());
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();
    EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->EmptyLcmBlocks() + scheduler_->ActiveLcmBlocks(), total)
        << "a live request's pages are active, not cache-only";

    SendForwardDone("r1", {42});
    SendFinish("r1");
    PlanOnce();
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), total) << "the finished request's pages are evictable";
    EXPECT_LT(scheduler_->EmptyLcmBlocks(), total) << "but they stay resident as cache-only parents";
}

// With prefix caching disabled no admission can hit a published page, in
// either tier: a running request's completed pages and its finish publish
// nothing, so its pages return straight to the free pool instead of staying
// resident as cache-only parents (SchedulerConfig::PublishesCompletedPages).
TEST_F(KvCacheLifecycleTestSuite, FinishedPagesReturnToThePoolWithoutPrefixCaching) {
    for (const bool host_cache : {false, true}) {
        SCOPED_TRACE(host_cache ? "with a Host cache" : "without a Host cache");
        config_.disable_l2_cache = !host_cache;
        scheduler_ = std::make_unique<Scheduler>(WithNoStoreHold(config_));
        const std::int32_t total = scheduler_->EmptyLcmBlocks();
        EXPECT_EQ(total, scheduler_->AvailableLcmBlocks());
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);

        // More than one page so a page actually completes mid-request.
        Submit(MakeRequestSpec("r1", /*num_pages=*/2));
        PlanOnce();
        SendForwardDone("r1", {42});
        EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
        EXPECT_EQ(scheduler_->EmptyLcmBlocks() + scheduler_->ActiveLcmBlocks(), total)
            << "a live request's pages are active; none are cache-only";

        int tok = 43;
        for (int step = 0; step < 4; ++step) {
            PlanOnce();
            EXPECT_EQ(scheduler_->EmptyLcmBlocks() + scheduler_->ActiveLcmBlocks(), total)
                << "still no cache-only parents mid-decode";
            SendForwardDone("r1", {tok++});
        }

        SendFinish("r1");
        PlanOnce();
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
        EXPECT_EQ(scheduler_->EmptyLcmBlocks(), total)
            << "with prefix caching disabled the finished request leaves no cache-only parents";
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), total);
    }
}

// One full-attention group with 8-token pages and no Host cache: a decode
// step needs a new block once every 8 tokens.
class DecodeInPlaceReserveTestSuite : public SchedulerTestSuite {
protected:
    static constexpr std::int32_t kPageTokens = 8;

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = kPageTokens;
        cfg.device_allocator.total_pages = 32;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = cfg.prefix_granularity,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// Without prefix caching a decode step publishes nothing, so one that needs no
// new block consumes its reserve in place: only a step whose block row grows
// runs an admission (SchedulerConfig::PublishesCompletedPages).
TEST_F(DecodeInPlaceReserveTestSuite, DecodeAdmitsOnlyWhenItOpensABlock) {
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    ExecutionPlan prefill_plan = PlanOnce();
    const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
    ASSERT_NE(prefill, nullptr);
    std::size_t row_blocks = prefill->BlockTables().at("full_attention").at(0).size();
    SendForwardDone("r1", {42});

    const std::uint64_t admissions_before = SchedulerTestAccess::DecodeAdmissions(*scheduler_);
    constexpr std::int32_t kSteps = 2 * kPageTokens;
    std::uint64_t steps_opening_a_block = 0;
    int tok = 43;
    for (std::int32_t step = 0; step < kSteps; ++step) {
        ExecutionPlan plan = PlanOnce();
        const ForwardBatch* decode = FindForwardBatch(plan);
        ASSERT_NE(decode, nullptr);
        const std::size_t blocks = decode->BlockTables().at("full_attention").at(0).size();
        if (blocks > row_blocks) {
            ++steps_opening_a_block;
        }
        row_blocks = blocks;
        SendForwardDone("r1", {tok++});
    }
    ASSERT_GT(steps_opening_a_block, 0u);
    ASSERT_LT(steps_opening_a_block, static_cast<std::uint64_t>(kSteps));
    EXPECT_EQ(SchedulerTestAccess::DecodeAdmissions(*scheduler_) - admissions_before, steps_opening_a_block)
        << "a decode step that opens no block consumes its reserve in place";
}

TEST_F(KvCacheLifecycleTestSuite, TwoRequestsBatchBlockTables) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/3, /*start=*/101));
    ExecutionPlan prefill_plan = PlanOnce();
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);

    const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
    ASSERT_NE(prefill, nullptr);
    ASSERT_EQ(prefill->request_ids.size(), 2u);

    ASSERT_EQ(prefill->BlockTables().count("full"), 1u);
    ASSERT_EQ(prefill->BlockTables().count("swa"), 1u);
    const auto full = prefill->BlockTables().at("full");
    const auto swa = prefill->BlockTables().at("swa");
    ASSERT_EQ(full.size(), 2u);
    ASSERT_EQ(swa.size(), 2u);

    EXPECT_EQ(full.at(0).size(), full.at(1).size());
    EXPECT_EQ(swa.at(0).size(), swa.at(1).size());
    const bool any_pad = std::any_of(full.at(0).begin(), full.at(0).end(), [](std::int32_t id) { return id == -1; }) ||
                         std::any_of(full.at(1).begin(), full.at(1).end(), [](std::int32_t id) { return id == -1; });
    EXPECT_TRUE(any_pad) << "unequal prompt lengths should force -1 padding in one full row";

    // Two requests must not be handed the same physical page within a group.
    std::set<std::int32_t> full_pages;
    CollectDisjointRealPages(full, full_pages, "full");
    std::set<std::int32_t> swa_pages;
    CollectDisjointRealPages(swa, swa_pages, "swa");

    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    SendFinish("r1");
    SendFinish("r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->DecodingSize(), 0u);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

// KimiFourGroupSuite (integration_test_helper.h) is shared with the
// four-group scenario tests in test_cache_kvcache_scenarios.cpp.

TEST_F(KimiFourGroupSuite, FourTablesUseDisjointGlobalPages) {
    const std::int32_t before = scheduler_->AvailableLcmBlocks();
    ASSERT_EQ(before, 32u);
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->BlockTables().size(), GroupIds().size());

    std::set<std::int32_t> all_real;
    std::size_t fresh_positive_entries = 0;
    for (const auto& group_id : GroupIds()) {
        ASSERT_EQ(op->BlockTables().count(group_id), 1u) << group_id;
        ASSERT_EQ(op->BlockTables().at(group_id).size(), 1u) << group_id;
        std::set<std::int32_t> group_real;
        const std::size_t group_entries =
            CollectDisjointRealPages(op->BlockTables().at(group_id), group_real, group_id);
        EXPECT_GT(group_entries, 0u) << group_id;
        fresh_positive_entries += group_entries;
        for (std::int32_t page_id : group_real) {
            EXPECT_TRUE(all_real.insert(page_id).second) << "physical page " << page_id << " reused across groups";
        }
        ASSERT_EQ(plan.pages_to_zero.count(group_id), 1u) << group_id;
        EXPECT_EQ(
            std::set<std::int32_t>(plan.pages_to_zero.at(group_id).begin(), plan.pages_to_zero.at(group_id).end()),
            group_real)
            << "every freshly-owned physical page must be sanitized in its cache group";
    }
    EXPECT_EQ(all_real.size(), fresh_positive_entries);

    AbortRequest("r1");
    DrainForwardResults("r1");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), before);
}

TEST_F(KimiFourGroupSuite, FinishAndAbortRestoreAllUsablePages) {
    const std::int32_t before = scheduler_->AvailableLcmBlocks();
    ASSERT_EQ(before, 32u);

    Submit(MakeRequestSpec("finished", /*num_pages=*/2));
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("finished", {42});
    SendFinish("finished");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), before);

    Submit(MakeRequestSpec("aborted", /*num_pages=*/2, /*start=*/101));
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    AbortRequest("aborted");
    DrainForwardResults("aborted");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), before);
}

class InPlaceSwaReclaimTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 4;
        cfg.device_allocator.total_pages = 16;
        cfg.host_allocator.total_pages = 16;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        CacheGroupConfig full_grp;
        full_grp.group_id = "full";
        full_grp.block_granularity = 4;
        full_grp.cache_blocks_per_lcm_block = 1;
        full_grp.total_pages = cfg.device_allocator.total_pages;
        full_grp.attn_kind = AttnKind::kFull;

        CacheGroupConfig swa_grp;
        swa_grp.group_id = "swa";
        swa_grp.block_granularity = 2;
        swa_grp.cache_blocks_per_lcm_block = 2;
        swa_grp.total_pages = cfg.device_allocator.total_pages * 2;
        swa_grp.attn_kind = AttnKind::kSlidingWindow;
        swa_grp.sliding_window_tokens = 4;

        cfg.cache_groups = {full_grp, swa_grp};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(InPlaceSwaReclaimTestSuite, SlidingWindowReclaimsInPlaceWithoutAdmission) {
    Submit(MakeRequestSpec("r1", /*num_pages=*/1));  // 4 tokens [0..3]
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("r1", {42});

    // Step 0 crosses the 4-token boundary (4 -> 5), opening LCM block 1.
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("r1", {43});
    const std::uint64_t admissions_after_open = SchedulerTestAccess::DecodeAdmissions(*scheduler_);

    // Step 1 advances within LCM block 1 (5 -> 6): swa block 0 ([0..2)) expires
    // because the live window is [2..6), but no group opens a block. Reclaim
    // must happen in place without calling Admit().
    const ExecutionPlan in_place_plan = PlanOnce();
    const ForwardBatch* decode = FindForwardBatch(in_place_plan);
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(SchedulerTestAccess::DecodeAdmissions(*scheduler_), admissions_after_open);
    const auto swa_row = decode->BlockTables().at("swa").at(0);
    ASSERT_GE(swa_row.size(), 3u);
    EXPECT_EQ(swa_row.at(0), 0) << "expired SWA block 0 must be reclaimed in place";
    EXPECT_GT(swa_row.at(1), 0);
    EXPECT_GT(swa_row.at(2), 0);

    SendForwardDone("r1", {44});
    SendFinish("r1");
    PlanOnce();
}

class ReplayablePrefillBoundaryTestSuite : public SchedulerTestSuite {
protected:
    std::int32_t ChunkBudget() const { return 64; }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 4;
        cfg.device_allocator.total_pages = 16;
        cfg.host_allocator.total_pages = 16;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = ChunkBudget();
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        CacheGroupConfig full_grp;
        full_grp.group_id = "full";
        full_grp.block_granularity = 4;
        full_grp.total_pages = cfg.device_allocator.total_pages;
        full_grp.attn_kind = AttnKind::kFull;

        CacheGroupConfig tail_grp;
        tail_grp.group_id = "tail";
        tail_grp.block_granularity = 2;
        tail_grp.cache_blocks_per_lcm_block = 2;
        tail_grp.total_pages = cfg.device_allocator.total_pages * 2;
        tail_grp.attn_kind = AttnKind::kSlidingWindow;
        tail_grp.sliding_window_tokens = 2;
        tail_grp.replayable = true;

        cfg.cache_groups = {full_grp, tail_grp};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(ReplayablePrefillBoundaryTestSuite, PrefillReplayableWindowAllocatesSuffixOnly) {
    const std::int32_t idle = scheduler_->AvailableLcmBlocks();
    Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(10, 1)});
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    const auto tail_row = batch->BlockTables().at("tail").at(0);
    // Prompt 10 tokens with window=2 retains [9, 10) plus 1 decode reserve token -> blocks [4, 5].
    ASSERT_GE(tail_row.size(), 6u);
    for (std::size_t slot = 0; slot < 4; ++slot) {
        EXPECT_EQ(tail_row.at(slot), 0) << "interior replayable slot " << slot;
    }
    EXPECT_GT(tail_row.at(4), 0);
    EXPECT_GT(tail_row.at(5), 0);

    SendForwardDone("r1", {42});
    SendFinish("r1");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), idle);
}

TEST_F(ReplayablePrefillBoundaryTestSuite, MultiChunkPreservesBoundaryAndSkipsDeadPrepayBesideAnotherHolder) {
    SchedulerConfig chunked = MakeConfig();
    chunked.max_scheduled_tokens = 6;
    Scheduler sched{WithHostPackingFromDevice(chunked)};
    const Scheduler::PlanOptions plan_options{.allow_prefill = true, .apply_prefill_watermark = false};

    // Admit r0 first so another request holds pages when r1's first chunk arrives
    // (exercising the others_hold_pages path in ReservePrefillDemands).
    sched.SubmitRequests({RequestSpec{.request_id = "r0", .tokens = MakeTokens(6, 50)}});
    ASSERT_NE(FindForwardBatch(sched.NextExecutionPlan(plan_options)), nullptr);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r0", .tokens = {100}}));

    sched.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = MakeTokens(12, 1)}});
    const ExecutionPlan chunk1 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b1 = FindForwardBatch(chunk1);
    ASSERT_NE(b1, nullptr);
    ASSERT_EQ(b1->request_ids.size(), 1u);
    ASSERT_EQ(b1->request_ids[0], "r1");
    const auto row1 = b1->BlockTables().at("tail").at(0);
    // Chunk 1 ends at token 6 (window=2, grain=2 -> block 2 only). No dead
    // prepay block is allocated at slot 3 despite r0 holding pages.
    ASSERT_EQ(row1.size(), 3u);
    EXPECT_EQ(row1.at(0), 0);
    EXPECT_EQ(row1.at(1), 0);
    EXPECT_GT(row1.at(2), 0);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {}}));

    const ExecutionPlan chunk2 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b2 = FindForwardBatch(chunk2);
    ASSERT_NE(b2, nullptr);
    ASSERT_EQ(b2->request_ids.size(), 1u);
    ASSERT_EQ(b2->request_ids[0], "r1");
    const auto row2 = b2->BlockTables().at("tail").at(0);
    ASSERT_EQ(row2.size(), 7u);
    EXPECT_EQ(row2.at(2), row1.at(2));  // prior boundary block stays readable at chunk 2 start
    EXPECT_EQ(row2.at(3), 0);
    EXPECT_EQ(row2.at(4), 0);
    EXPECT_GT(row2.at(5), 0);
    EXPECT_GT(row2.at(6), 0);
}

TEST_F(ReplayablePrefillBoundaryTestSuite, ChunkTwoSparseSuffixCapacityRetractsAndRestoresWithNullHolesIntact) {
    // 7 usable LCM blocks (total_pages = 8 minus page 0 sentinel):
    // - r0 (5 prompt + 3 max_new): 2 full LCM + 1 tail LCM (slot 2; 1 free tail child slot left);
    //   one in-place decode spends slot 2's spare token so r0's next decode needs tail slot 3
    //   while token 5 keeps slot 2 live.
    // - r1 chunk 1 (6/12 prompt + 2 max_new): 4 full LCM + 1 tail block (slot 2, takes that free child slot)
    // Pool is then full (0 empty LCM blocks, 0 free tail slots) with both residents
    // covered by ReserveCoversGeneration(kRetractionSafeSteps). On the next round:
    // - r1 chunk 2 fails on tail's SparseSuffix (needs 2 tail blocks, full needs 0),
    // - r0 decode fails on tail slot 3 (token 5 keeps slot 2 live),
    // triggering empty-round retraction of mid-prefill r1 and verifying snapshot/restore
    // preserves r1's sparse null-hole table shape through chunk 2 and completion.
    SchedulerConfig cfg = MakeConfig();
    cfg.device_allocator.total_pages = 8;
    cfg.host_allocator.total_pages = 8;
    cfg.cache_groups[0].total_pages = cfg.device_allocator.total_pages;
    cfg.cache_groups[1].total_pages = cfg.device_allocator.total_pages * 2;
    cfg.max_scheduled_tokens = 6;
    SetTestSnapshotPool(cfg);
    Scheduler sched{WithHostPackingFromDevice(cfg)};
    const std::int32_t idle = sched.AvailableLcmBlocks();
    ASSERT_EQ(idle, 7);
    const Scheduler::PlanOptions plan_options{.allow_prefill = true, .apply_prefill_watermark = false};

    sched.SubmitRequests({RequestSpec{.request_id = "r0", .tokens = MakeTokens(5, 50), .max_new_tokens = 3}});
    const ExecutionPlan p0 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b0 = FindForwardBatch(p0);
    ASSERT_NE(b0, nullptr);
    ASSERT_EQ(b0->request_ids, std::vector<std::string>{"r0"});
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r0", .tokens = {100}}));

    // Spend slot 2's spare token in-place so r0's next decode requires a fresh tail block.
    const ExecutionPlan p0_d1 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b0_d1 = FindForwardBatch(p0_d1);
    ASSERT_NE(b0_d1, nullptr);
    ASSERT_EQ(b0_d1->request_ids, std::vector<std::string>{"r0"});
    ASSERT_EQ(b0_d1->NumExtends(), 0u);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r0", .tokens = {101}}));

    sched.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = MakeTokens(12, 1), .max_new_tokens = 2}});
    const ExecutionPlan chunk1 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b1 = FindForwardBatch(chunk1);
    ASSERT_NE(b1, nullptr);
    ASSERT_EQ(b1->request_ids, std::vector<std::string>{"r1"});
    const auto row1 = b1->BlockTables().at("tail").at(0);
    ASSERT_EQ(row1.size(), 3u);
    EXPECT_EQ(row1.at(0), 0);
    EXPECT_EQ(row1.at(1), 0);
    const std::int32_t chunk1_boundary_page = row1.at(2);
    ASSERT_GT(chunk1_boundary_page, 0);
    ASSERT_EQ(sched.AvailableLcmBlocks(), 0);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {}}));

    // Empty-round retraction: r1 chunk 2 and r0 decode both block on tail capacity;
    // r1 is retracted mid-prefill and r0 immediately decodes on the freed tail slot.
    const ExecutionPlan retract_plan = sched.NextExecutionPlan(plan_options);
    ASSERT_TRUE(retract_plan.aborts.empty());
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_plan);
    ASSERT_NE(store, nullptr);
    ASSERT_EQ(store->request_ids, std::vector<std::string>{"r1"});
    std::vector<std::int32_t> stored_tail_pages;
    for (std::size_t idx = 0; idx < store->group_ids.at(0).size(); ++idx) {
        if (store->group_ids.at(0).at(idx) == 1u) {
            stored_tail_pages.push_back(store->src_pages.at(0).at(idx));
        }
    }
    EXPECT_EQ(stored_tail_pages, std::vector<std::int32_t>{chunk1_boundary_page});

    const ForwardBatch* b0_decode = FindForwardBatch(retract_plan);
    ASSERT_NE(b0_decode, nullptr);
    ASSERT_EQ(b0_decode->request_ids, std::vector<std::string>{"r0"});
    ASSERT_EQ(b0_decode->NumExtends(), 0u);

    // Land r1's snapshot store and finish r0 so the pool is free for r1's restore.
    for (std::uint32_t op_id : store->op_ids) {
        sched.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = op_id}));
    }
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r0", .tokens = {101}}));
    sched.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r0"}));

    const ExecutionPlan restore_plan = sched.NextExecutionPlan(plan_options);
    ASSERT_TRUE(restore_plan.aborts.empty());
    const SnapshotRestoreBatch* restore = FindRestore(restore_plan);
    ASSERT_NE(restore, nullptr);
    ASSERT_EQ(restore->request_ids, std::vector<std::string>{"r1"});
    std::vector<std::int32_t> restored_tail_pages;
    for (std::size_t idx = 0; idx < restore->group_ids.at(0).size(); ++idx) {
        if (restore->group_ids.at(0).at(idx) == 1u) {
            restored_tail_pages.push_back(restore->dst_pages.at(0).at(idx));
        }
    }
    ASSERT_EQ(restored_tail_pages.size(), 1u);
    const std::int32_t restored_boundary_page = restored_tail_pages.front();
    ASSERT_GT(restored_boundary_page, 0);

    for (std::uint32_t op_id : restore->op_ids) {
        sched.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = op_id}));
    }

    // Resumed chunk 2 keeps leading null holes [0, 1], reads the restored boundary
    // block at slot 2, leaves interior holes [3, 4], and allocates suffix [5, 6].
    const ExecutionPlan chunk2 = sched.NextExecutionPlan(plan_options);
    ASSERT_TRUE(chunk2.aborts.empty());
    const ForwardBatch* b2 = FindForwardBatch(chunk2);
    ASSERT_NE(b2, nullptr);
    ASSERT_EQ(b2->request_ids, std::vector<std::string>{"r1"});
    ASSERT_EQ(b2->NumExtends(), 1u);
    EXPECT_EQ(b2->extend_prefix_lens.at(0), 6);
    EXPECT_EQ(b2->input_lengths.at(0), 6);
    EXPECT_TRUE(b2->CompletesPrompt(0));
    const auto row2 = b2->BlockTables().at("tail").at(0);
    ASSERT_EQ(row2.size(), 7u);
    EXPECT_EQ(row2.at(0), 0);
    EXPECT_EQ(row2.at(1), 0);
    EXPECT_EQ(row2.at(2), restored_boundary_page);
    EXPECT_EQ(row2.at(3), 0);
    EXPECT_EQ(row2.at(4), 0);
    EXPECT_GT(row2.at(5), 0);
    EXPECT_GT(row2.at(6), 0);

    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {200}}));
    const ExecutionPlan decode_plan = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b1_decode = FindForwardBatch(decode_plan);
    ASSERT_NE(b1_decode, nullptr);
    ASSERT_EQ(b1_decode->request_ids, std::vector<std::string>{"r1"});
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {201}}));
    sched.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r1"}));
    sched.NextExecutionPlan(plan_options);
    EXPECT_EQ(sched.AvailableLcmBlocks(), idle);
}

TEST_F(ReplayablePrefillBoundaryTestSuite, PrefixHitPreservesReplayableSparseSuffix) {
    SchedulerConfig cfg = MakeConfig();
    cfg.disable_prefix_cache = false;
    cfg.max_scheduled_tokens = 64;
    Scheduler sched{WithHostPackingFromDevice(cfg)};
    const std::int32_t idle = sched.AvailableLcmBlocks();
    const Scheduler::PlanOptions plan_options{.allow_prefill = true, .apply_prefill_watermark = false};

    // Seed the prefix cache with a 12-token prompt so full pages [0, 4), [4, 8), [8, 12) publish.
    const std::vector<std::int32_t> prompt1 = MakeTokens(12, 100);
    sched.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = prompt1}});
    const ExecutionPlan p1 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b1 = FindForwardBatch(p1);
    ASSERT_NE(b1, nullptr);
    const auto r1_full = b1->BlockTables().at("full").at(0);
    ASSERT_GE(r1_full.size(), 3u);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {900}}));
    // First decode publishes the completed prefix pages.
    ASSERT_NE(FindForwardBatch(sched.NextExecutionPlan(plan_options)), nullptr);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {901}}));
    sched.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r1"}));
    sched.NextExecutionPlan(plan_options);

    // Follow-up shares the 8-token prefix [0, 8) + 4 new tokens, exercising the
    // prefix-hit path through CacheStore::ReplayedDemands with SparseSuffix.
    std::vector<std::int32_t> prompt2(prompt1.begin(), prompt1.begin() + 8);
    const std::vector<std::int32_t> suffix2 = MakeTokens(4, 500);
    prompt2.insert(prompt2.end(), suffix2.begin(), suffix2.end());
    sched.SubmitRequests({RequestSpec{.request_id = "r2", .tokens = prompt2}});
    const ExecutionPlan p2 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b2 = FindForwardBatch(p2);
    ASSERT_NE(b2, nullptr);

    // Confirm prefix hit actually occurred on the full-history group.
    const auto r2_full = b2->BlockTables().at("full").at(0);
    ASSERT_GE(r2_full.size(), 3u);
    EXPECT_EQ(r2_full.at(0), r1_full.at(0));
    EXPECT_EQ(r2_full.at(1), r1_full.at(1));
    EXPECT_GT(b2->extend_prefix_lens.at(0), 0);

    // Prompt2 has 12 tokens with window=2, grain=2 -> retains [11, 12) + 1 decode reserve -> blocks [5, 6].
    // Interior blocks [0, 5) must remain null holes even after ReplayedDemands.
    const auto r2_tail = b2->BlockTables().at("tail").at(0);
    ASSERT_GE(r2_tail.size(), 7u);
    for (std::size_t slot = 0; slot < 5; ++slot) {
        EXPECT_EQ(r2_tail.at(slot), 0) << "prefix-hit replayable interior slot " << slot;
    }
    EXPECT_GT(r2_tail.at(5), 0);
    EXPECT_GT(r2_tail.at(6), 0);

    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {902}}));
    sched.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r2"}));
    sched.NextExecutionPlan(plan_options);
    EXPECT_TRUE(sched.ClearCache());
    EXPECT_EQ(sched.AvailableLcmBlocks(), idle);
}

namespace {

// The first journal line holding `first` precedes the first holding `second` by sequence number, and both exist.
// EXPECT_LT on two raw find()s also passes when the later event is missing, since npos is the largest position
// (r8-observer of run 20261230T144710Z-f9355b889c found eight such comparisons).
::testing::AssertionResult Before(const std::string& data, const std::string& first, const std::string& second) {
    const auto sequence = [&data](const std::string& needle) -> std::optional<std::uint64_t> {
        const auto at = data.find(needle);
        if (at == std::string::npos) {
            return std::nullopt;
        }
        const auto start = data.rfind('\n', at);
        std::istringstream line(data.substr(start == std::string::npos ? 0 : start + 1));
        std::uint64_t value;
        if (!(line >> value)) {
            return std::nullopt;
        }
        return value;
    };
    const auto a = sequence(first);
    const auto b = sequence(second);
    if (!a) {
        return ::testing::AssertionFailure() << "no journal line holds '" << first << "'";
    }
    if (!b) {
        return ::testing::AssertionFailure() << "no journal line holds '" << second << "'";
    }
    if (*a >= *b) {
        return ::testing::AssertionFailure()
               << "'" << first << "' (sequence " << *a << ") is not before '" << second << "' (sequence " << *b << ")";
    }
    return ::testing::AssertionSuccess();
}

TEST(CacheJournalOrder, AMissingOrReversedEventFails) {
    const std::string data = "1 11 decode 0\n2 11 publish 0\n3 22 lookup 4\n";
    EXPECT_TRUE(Before(data, " 11 decode ", " 11 publish "));
    EXPECT_TRUE(Before(data, " 11 publish ", " 22 lookup "));
    EXPECT_FALSE(Before(data, " 11 publish ", " 11 decode "));
    EXPECT_FALSE(Before(data, " 11 decode ", " 11 evict "));
    EXPECT_FALSE(Before(data, " 11 evict ", " 11 decode "));
}

class CacheJournalTest : public ReplayablePrefillBoundaryTestSuite {
protected:
    static constexpr Scheduler::PlanOptions options{.allow_prefill = true, .apply_prefill_watermark = false};

    void SetUp() override {
        auto name = (std::filesystem::temp_directory_path() / "cache-journal-XXXXXX").string();
        ASSERT_NE(mkdtemp(name.data()), nullptr);
        directory = name;
        file = directory / ("cache-" + std::to_string(getpid()) + ".log");
        for (const auto* key : {"TOKENSPEED_CACHE_JOURNAL_DIR", "TOKENSPEED_CACHE_JOURNAL_MAX_BYTES",
                                "TOKENSPEED_PREFIX_CACHE_DIAGNOSTICS"}) {
            if (const auto* value = std::getenv(key)) saved.emplace(key, value);
            unsetenv(key);
        }
        config_ = WithHostPackingFromDevice(MakeConfig());
        config_.disable_prefix_cache = false;
    }

    void TearDown() override {
        scheduler_.reset();
        unsetenv("TOKENSPEED_CACHE_JOURNAL_DIR");
        unsetenv("TOKENSPEED_CACHE_JOURNAL_MAX_BYTES");
        for (const auto& [key, value] : saved) setenv(key.c_str(), value.c_str(), 1);
        if (!directory.empty()) std::filesystem::remove_all(directory);
    }

    void Enable() { ASSERT_EQ(setenv("TOKENSPEED_CACHE_JOURNAL_DIR", directory.c_str(), 1), 0); }

    std::string Read() {
        std::ifstream stream(file);
        return {std::istreambuf_iterator<char>{stream}, {}};
    }

    static bool Complete(const std::string& data) {
        if (data.empty() || data.back() != '\n') return false;
        std::istringstream lines(data);
        std::size_t expected = 1;
        std::string line;
        bool closed = false;
        while (std::getline(lines, line)) {
            std::istringstream fields(line);
            std::uint64_t sequence, id;
            std::string kind;
            if (closed || !(fields >> sequence >> id >> kind) || sequence != expected++) return false;
            if (sequence == 1 && (id != 0 || kind != "empty")) return false;
            closed = kind == "close" && id == 0;
        }
        return closed;
    }

    static std::vector<std::string> Fields(const std::string& data, std::uint64_t id, const std::string& event) {
        std::vector<std::string> rows;
        std::istringstream lines(data);
        std::string line;
        while (std::getline(lines, line)) {
            std::istringstream fields(line);
            std::uint64_t sequence, admission;
            std::string kind;
            if (fields >> sequence >> admission >> kind && admission == id && kind == event) {
                std::string rest;
                std::getline(fields >> std::ws, rest);
                rows.push_back(rest);
            }
        }
        return rows;
    }

    // Model the control projection of the independently observed forwards.
    // Idle dispatches advance the control index without consuming a batch.
    static bool Joins(const std::string& data, const std::vector<ForwardBatch>& batches,
                      std::span<const std::uint64_t> dispatch_ids) {
        if (!Complete(data)) return false;
        std::istringstream lines(data);
        std::string line;
        std::size_t batch = 0, index = 0;
        while (std::getline(lines, line)) {
            std::istringstream fields(line);
            std::size_t seq, rows, extends;
            std::uint64_t id;
            std::string event;
            if (!(fields >> seq >> id >> event) || event == "row") return false;
            if (event != "batch") continue;
            while (index < dispatch_ids.size() && dispatch_ids[index] == 0) ++index;
            if (batch == batches.size() || index == dispatch_ids.size() || !(fields >> rows >> extends)) return false;
            const auto& expected = batches[batch++];
            if (rows != expected.request_ids.size() || extends != expected.NumExtends()) return false;
            for (std::size_t i = 0; i < rows; ++i) {
                if (!std::getline(lines, line)) return false;
                std::istringstream row(line);
                std::size_t pos;
                int input, prefix, replay;
                if (!(row >> seq >> id >> event >> pos >> input >> prefix >> replay) || event != "row" ||
                    id != dispatch_ids[index] || pos != i || input != expected.input_lengths[i] ||
                    prefix != (i < extends ? expected.extend_prefix_lens[i] : -1) ||
                    replay != (i < extends ? expected.extend_replay_lens[i] : 0))
                    return false;
            }
            ++index;
        }
        return batch == batches.size() && index == dispatch_ids.size();
    }

    std::filesystem::path directory, file;
    std::map<std::string, std::string> saved;
};

TEST_F(CacheJournalTest, ReplayAndRowsMatchUnobservedBatchesAcrossDecodeAndCancellation) {
    const auto prompt = MakeTokens(12, 500000);
    const auto run = [&] {
        Scheduler scheduler(config_);
        std::vector<ForwardBatch> batches;
        const auto step = [&] {
            const auto plan = scheduler.NextExecutionPlan(options);
            if (const auto* batch = FindForwardBatch(plan); batch && !batch->empty()) batches.push_back(*batch);
        };
        step();
        scheduler.SubmitRequests({{.request_id = "private-wire", .admission_id = 11, .tokens = prompt}});
        step();
        scheduler.Advance(
            ExecutionEvent{}.With(forward::ExtendResult{.request_id = "private-wire", .tokens = {700001}}));
        step();
        scheduler.Advance(
            ExecutionEvent{}.With(forward::ExtendResult{.request_id = "private-wire", .tokens = {700002}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "private-wire"}));
        step();
        scheduler.SubmitRequests(
            {{.request_id = "private-wire", .admission_id = 22, .tokens = prompt, .max_cached_prefix_tokens = 4}});
        step();
        scheduler.Advance(ExecutionEvent{}.With(forward::Abort{.request_id = "private-wire"}));
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "private-wire", .tokens = {}}));
        return batches;
    };
    const auto off = run();
    EXPECT_FALSE(std::filesystem::exists(file));
    Enable();
    const auto on = run();
    ASSERT_EQ(off, on);
    ASSERT_EQ(on.size(), 3u);
    EXPECT_EQ(on.back().extend_prefix_lens, std::vector<std::int32_t>{2});
    EXPECT_EQ(on.back().extend_replay_lens, std::vector<std::int32_t>{2});
    const auto data = Read();
    ASSERT_TRUE(Complete(data));
    EXPECT_EQ(data.find("private-wire"), std::string::npos);
    EXPECT_EQ(data.find(HashPrefixPage(std::span(prompt).first(4), ContentHash{}).ToString()), std::string::npos);
    EXPECT_EQ(Fields(data, 0, "batch").size(), on.size());
    EXPECT_TRUE(Joins(data, off, std::array<std::uint64_t, 5>{0, 11, 11, 0, 22}));
    EXPECT_FALSE(Joins(data, off, std::array<std::uint64_t, 5>{0, 11, 22, 0, 11}));
    EXPECT_FALSE(Joins(data, off, std::array<std::uint64_t, 2>{11, 22}));
    EXPECT_EQ(Fields(data, 11, "page"), Fields(data, 22, "page"));
    EXPECT_EQ(Fields(data, 11, "page").size(), 3u);
    const auto pages = Fields(data, 11, "page");
    const auto publications = Fields(data, 11, "publish");
    ASSERT_GE(publications.size(), 3u);
    for (const auto& page : pages) {
        const auto tag = page.substr(page.find(' '));
        EXPECT_TRUE(std::ranges::any_of(publications, [&](const auto& row) { return row.ends_with(tag); }));
    }
    EXPECT_EQ(Fields(data, 11, "row").size(), 2u);
    EXPECT_EQ(Fields(data, 22, "row"),
              std::vector<std::string>{"0 10 2 2 " + std::to_string(on.back().request_pool_indices[0])});
    EXPECT_EQ(Fields(data, 22, "lookup"), std::vector<std::string>{"2147483647 4"});
    EXPECT_FALSE(Fields(data, 22, "reuse").empty());
    EXPECT_FALSE(Fields(data, 22, "touch").empty());
    EXPECT_FALSE(Fields(data, 22, "abort").empty());
    EXPECT_TRUE(Before(data, " 11 decode ", " 11 publish "));
    EXPECT_TRUE(Before(data, " 11 publish ", " 22 lookup "));
}

TEST_F(CacheJournalTest, SameIdentityBeforeAndAfterEvictionAndDifferentIdentityAtSameLength) {
    Enable();
    auto cfg = MakeConfig();
    cfg.disable_prefix_cache = false;
    cfg.cache_groups[1] = cfg.cache_groups[0];
    cfg.cache_groups[1].group_id = "other";
    cfg.cache_groups[1].cache_blocks_per_lcm_block = 2;
    cfg.cache_groups[1].total_pages *= 2;
    const auto prompt = MakeTokens(8);
    const auto hash = HashPrefixPage(std::span(prompt).first(4), ContentHash{});
    {
        Scheduler scheduler{WithHostPackingFromDevice(cfg)};
        auto& pool = SchedulerTestAccess::Pool(scheduler);
        auto& coordinator = SchedulerTestAccess::Coordinator(scheduler);
        const auto submit = [&](std::uint64_t id, const auto& tokens) {
            scheduler.SubmitRequests({{.request_id = std::to_string(id), .admission_id = id, .tokens = tokens}});
        };
        submit(1, prompt);
        for (std::uint32_t i : {0u, 1u}) {
            auto block = pool.AcquireBlock(i);
            coordinator.GroupPrefixIndex(i).Register(pool, block, {.group_id = i, .content_hash = hash}, 1, 0,
                                                     CacheBoundaryKind::kChunk, nullptr, nullptr);
        }
        submit(2, prompt);
        auto& other = coordinator.GroupPrefixIndex(1);
        // Keep the parent bound to group 1 so its vacated slot can be reused.
        auto sibling = pool.AcquireBlock(1);
        ASSERT_TRUE(sibling);
        const CacheKey key{.group_id = 1, .content_hash = hash};
        auto pin = other.Find(pool, key);
        ASSERT_TRUE(pin);
        const auto location = pin->Location();
        EXPECT_EQ(other.NumPinnedEntries(pool), 1);
        EXPECT_FALSE(other.Evict(pool, location));
        pin.reset();
        EXPECT_EQ(other.NumPinnedEntries(pool), 0);
        ASSERT_EQ(other.Evict(pool, location), key);
        ASSERT_TRUE(coordinator.GroupPrefixIndex(0).Contains(pool, {.content_hash = hash}));
        ASSERT_FALSE(other.Contains(pool, key));
        submit(3, prompt);
        submit(4, MakeTokens(8, 200));
        auto replacement = pool.AcquireBlockAt(1, location);
        ASSERT_TRUE(replacement);
    }
    const auto data = Read();
    ASSERT_TRUE(Complete(data));
    ASSERT_EQ(Fields(data, 1, "page").size(), 2u);
    EXPECT_EQ(Fields(data, 1, "page"), Fields(data, 2, "page"));
    EXPECT_EQ(Fields(data, 2, "page"), Fields(data, 3, "page"));
    EXPECT_NE(Fields(data, 3, "page"), Fields(data, 4, "page"));
    EXPECT_EQ(Fields(data, 1, "missing"), std::vector<std::string>{"4 4 3"});
    EXPECT_EQ(Fields(data, 2, "missing"), std::vector<std::string>{"4 4 0"});
    EXPECT_EQ(Fields(data, 3, "missing"), std::vector<std::string>{"4 4 2"});
    EXPECT_EQ(Fields(data, 4, "missing"), std::vector<std::string>{"4 4 3"});
    EXPECT_EQ(Fields(data, 2, "hit"), std::vector<std::string>{"4 4 4"});
    EXPECT_EQ(Fields(data, 3, "hit"), std::vector<std::string>{"0 0 0"});
    EXPECT_TRUE(Before(data, " 1 hit ", " 0 publish "));
    EXPECT_TRUE(Before(data, " 0 publish ", " 2 hit "));
    EXPECT_TRUE(Before(data, " 2 hit ", " 0 evict "));
    EXPECT_TRUE(Before(data, " 0 remove ", " 3 hit "));
    EXPECT_TRUE(Before(data, " 0 refs 2 0\n", " 0 alloc 4 "));
    const auto allocations = Fields(data, 0, "alloc");
    ASSERT_EQ(allocations.size(), 4u);
    EXPECT_EQ(allocations[1].substr(2), allocations[3].substr(2));
    EXPECT_NE(allocations[1], allocations[3]);
    EXPECT_NE(data.find(" 0 refs 2 2\n"), std::string::npos);
    EXPECT_NE(data.find(" 0 refs 2 1\n"), std::string::npos);
}

TEST_F(CacheJournalTest, ReplayBudgetRejectsLookupBeforeRetry) {
    Enable();
    config_.max_scheduled_tokens = 12;
    const auto prompt = MakeTokens(8, 250);
    {
        Scheduler scheduler(config_);
        scheduler.SubmitRequests({{.request_id = "seed", .admission_id = 1, .tokens = prompt}});
        scheduler.NextExecutionPlan(options);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "seed", .tokens = {301}}));
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "seed"}));
        scheduler.SubmitRequests({{.request_id = "first", .admission_id = 2, .tokens = MakeTokens(10)},
                                  {.request_id = "again", .admission_id = 3, .tokens = prompt}});
        const auto partial = scheduler.NextExecutionPlan(options);
        const auto* batch = FindForwardBatch(partial);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{"first"});
        EXPECT_EQ(scheduler.WaitingSize(), 1u);
        scheduler.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "first", .tokens = {302}}));
        const auto retry = scheduler.NextExecutionPlan(options);
        batch = FindForwardBatch(retry);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->request_ids.front(), "again");
        EXPECT_EQ(batch->extend_prefix_lens.front() + batch->extend_replay_lens.front(), 4);
    }
    const auto data = Read();
    ASSERT_TRUE(Complete(data));
    EXPECT_EQ(Fields(data, 3, "lookup").size(), 2u);
    EXPECT_EQ(Fields(data, 3, "reject"), std::vector<std::string>{"1"});
    EXPECT_NE(data.find(" 3 chunk 2 0 2\n"), std::string::npos);
    EXPECT_TRUE(Before(data, " 3 reject ", " 3 admit "));
    EXPECT_EQ(Fields(data, 3, "row").size(), 1u);
}

TEST_F(CacheJournalTest, GeneratedPageAndPartialTailUseTheSubmittedChain) {
    Enable();
    const auto tokens = MakeTokens(10, 350);
    {
        Scheduler scheduler(config_);
        scheduler.SubmitRequests({{.request_id = "seed", .admission_id = 1, .tokens = MakeTokens(7, 350)}});
        for (int i = 7; i < 10; ++i) {
            scheduler.NextExecutionPlan(options);
            scheduler.Advance(
                ExecutionEvent{}.With(forward::ExtendResult{.request_id = "seed", .tokens = {tokens[i]}}));
        }
        scheduler.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "seed"}));
        scheduler.SubmitRequests({{.request_id = "next", .admission_id = 2, .tokens = tokens}});
        const auto plan = scheduler.NextExecutionPlan(options);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->NumExtends(), 1u);
        EXPECT_GE(batch->extend_prefix_lens[0] + batch->extend_replay_lens[0], 8);
        auto divergent = tokens;
        divergent[8] += 1;
        scheduler.SubmitRequests({{.request_id = "different-tail", .admission_id = 3, .tokens = divergent}});
    }
    const auto data = Read();
    ASSERT_TRUE(Complete(data));
    const auto ready = Fields(data, 1, "ready");
    const auto next = Fields(data, 2, "page");
    ASSERT_EQ(next.size(), 2u);
    EXPECT_NE(std::ranges::find(ready, next.back()), ready.end());
    const auto end = Fields(data, 1, "end");
    ASSERT_EQ(end.size(), 1u);
    EXPECT_TRUE(end.front().starts_with("7 "));
    EXPECT_EQ(next, Fields(data, 3, "page"));
    EXPECT_NE(Fields(data, 2, "end"), Fields(data, 3, "end"));
    const auto tails = Fields(data, 2, "tail");
    ASSERT_FALSE(tails.empty());
    EXPECT_TRUE(tails.front().starts_with("9 "));
    EXPECT_NE(std::ranges::find(ready, tails.front()), ready.end());
    const auto divergent = Fields(data, 3, "diverge");
    ASSERT_FALSE(divergent.empty());
    EXPECT_TRUE(divergent.front().starts_with("9 "));
    EXPECT_NE(divergent.front(), tails.front());
}

TEST_F(CacheJournalTest, RejectsRawDiagnosticsInvalidLimitsAndOverwritingAnExistingStream) {
    Enable();
    ASSERT_EQ(setenv("TOKENSPEED_PREFIX_CACHE_DIAGNOSTICS", "1", 1), 0);
    EXPECT_THROW(CacheJournal::Open(config_), std::invalid_argument);
    unsetenv("TOKENSPEED_PREFIX_CACHE_DIAGNOSTICS");
    ASSERT_EQ(setenv("TOKENSPEED_CACHE_JOURNAL_MAX_BYTES", "-1", 1), 0);
    EXPECT_THROW(CacheJournal::Open(config_), std::invalid_argument);
    unsetenv("TOKENSPEED_CACHE_JOURNAL_MAX_BYTES");
    EXPECT_FALSE(std::filesystem::exists(file));
    { Scheduler scheduler(config_); }
    const auto original = Read();
    ASSERT_TRUE(Complete(original));
    EXPECT_THROW(CacheJournal::Open(config_), std::runtime_error);
    EXPECT_EQ(original, Read());
}

TEST_F(CacheJournalTest, WithholdsCloseOnLossAndChangesTagsAcrossLaunches) {
    Enable();
    const auto capture = [&] {
        {
            Scheduler scheduler(config_);
            scheduler.SubmitRequests({{.request_id = "same", .admission_id = 9, .tokens = MakeTokens(12)}});
        }
        auto data = Read();
        std::filesystem::remove(file);
        return data;
    };
    const auto first = capture();
    const auto second = capture();
    ASSERT_TRUE(Complete(first));
    ASSERT_TRUE(Complete(second));
    EXPECT_NE(Fields(first, 9, "page"), Fields(second, 9, "page"));
    EXPECT_FALSE(Complete(first.substr(first.find('\n') + 1)));
    EXPECT_FALSE(Complete(first.substr(0, first.size() - 1)));
    EXPECT_FALSE(Complete(first + first));
    const auto middle = first.find('\n') + 1;
    EXPECT_FALSE(Complete(first.substr(0, middle) + first.substr(first.find('\n', middle) + 1)));
    {
        Scheduler scheduler(config_);
        scheduler.SubmitRequests({{.request_id = "unkeyed", .tokens = MakeTokens(12)}});
    }
    EXPECT_FALSE(Complete(Read()));
    std::filesystem::remove(file);
    ASSERT_EQ(setenv("TOKENSPEED_CACHE_JOURNAL_MAX_BYTES", "128", 1), 0);
    const auto cut = capture();
    EXPECT_GT(cut.size(), 0u);
    EXPECT_LE(cut.size(), 128u);
    EXPECT_FALSE(Complete(cut));
}

}  // namespace
}  // namespace tokenspeed::test
