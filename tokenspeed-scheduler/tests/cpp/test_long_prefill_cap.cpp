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

// The per-request prompt-token cap (SchedulerConfig::long_prefill_token_threshold,
// vLLM's long_prefill_token_threshold): the makeup of one round on the smallest
// queues where the cap matters. The budget is 64 tokens throughout.

#include "integration_test_helper.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kBudget = 64;

class LongPrefillCapTest : public SchedulerTestSuite, public ::testing::WithParamInterface<Role> {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.role = GetParam();
        config.prefix_granularity = 4;
        config.max_scheduled_tokens = kBudget;
        config.long_prefill_token_threshold = cap_;
        config.enable_mixed_prefill_decode = mixed_;
        config.max_batch_size = 32;
        config.max_resident_requests = config.max_batch_size;
        config.device_allocator.total_pages = 2049;
        config.host_allocator.total_pages = 4097;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.cache_groups.front().block_granularity = 4;
        config.cache_groups.front().total_pages = 2049;
        config.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
        SetTestSnapshotPool(config);
        return config;
    }

    void Rebuild(std::int32_t cap, bool mixed = false) {
        cap_ = cap;
        mixed_ = mixed;
        config_ = WithHostPackingFromDevice(MakeConfig());
        scheduler_ = std::make_unique<Scheduler>(config_);
    }

    void Start(const std::vector<RequestSpec>& requests) {
        Submit(requests);
        if (GetParam() == Role::kP) {
            for (const auto& request : requests) {
                ExecutionEvent event;
                event.With(pd::BootstrappedEvent{request.request_id});
                scheduler_->Advance(std::move(event));
            }
        }
    }

    static RequestSpec Prompt(const std::string& id, std::int32_t tokens, std::int32_t start) {
        return RequestSpec{.request_id = id, .tokens = MakeTokens(tokens, start), .max_new_tokens = 64};
    }

    // Lands every row of the batch: a completing prefill or a decode produces
    // one token, an intermediate chunk none.
    void Land(const ForwardBatch& batch) {
        for (std::size_t row = 0; row < batch.request_ids.size(); ++row) {
            const bool produces = row >= batch.NumExtends() || batch.CompletesPrompt(row);
            SendForwardDone(batch.request_ids[row],
                            produces ? std::vector<std::int32_t>{42} : std::vector<std::int32_t>{});
        }
    }

    // The round's prefill rows, in batch order.
    static std::vector<std::string> PrefillIds(const ForwardBatch& batch) {
        return {batch.request_ids.begin(), batch.request_ids.begin() + static_cast<std::ptrdiff_t>(batch.NumExtends())};
    }
    static std::vector<std::int32_t> PrefillInputs(const ForwardBatch& batch) {
        return {batch.input_lengths.begin(),
                batch.input_lengths.begin() + static_cast<std::ptrdiff_t>(batch.NumExtends())};
    }

    std::int32_t cap_{16};
    bool mixed_{false};
};

INSTANTIATE_TEST_SUITE_P(LocalRoles, LongPrefillCapTest, ::testing::Values(Role::kFused, Role::kP));

// One live request has nobody to starve: no cap, the whole budget.
TEST_P(LongPrefillCapTest, ALoneLongPromptTakesTheWholeBudget) {
    Start({Prompt("a", 100, 1)});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(PrefillIds(*batch), (std::vector<std::string>{"a"}));
    EXPECT_EQ(PrefillInputs(*batch), (std::vector<std::int32_t>{kBudget}));
    EXPECT_EQ(batch->capped_prefills, 0);
}

// Budget 4N, five long prompts: four chunks of N; the fifth waits.
TEST_P(LongPrefillCapTest, FiveLongPromptsRunFourChunksOfTheCap) {
    Start({Prompt("a", 100, 1), Prompt("b", 100, 1001), Prompt("c", 100, 2001), Prompt("d", 100, 3001),
           Prompt("e", 100, 4001)});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(PrefillIds(*batch), (std::vector<std::string>{"a", "b", "c", "d"}));
    EXPECT_EQ(PrefillInputs(*batch), (std::vector<std::int32_t>{16, 16, 16, 16}));
    // The fourth chunk meets the budget's end as well as the cap: the budget
    // alone would have cut it there, so the cap shortened three.
    EXPECT_EQ(batch->capped_prefills, 3);
    EXPECT_TRUE(CompletingPrefillsFormAPrefix(*batch));
}

// The budget a capped chunk leaves goes on in order; a prompt that fits
// completes beside it and its row moves ahead of the incomplete ones.
TEST_P(LongPrefillCapTest, ACappedChunkLeavesItsBudgetToThePromptsBehindIt) {
    Start({Prompt("long", 100, 1), Prompt("short", 8, 1001), Prompt("long2", 100, 2001)});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(PrefillIds(*batch), (std::vector<std::string>{"short", "long", "long2"}));
    EXPECT_EQ(PrefillInputs(*batch), (std::vector<std::int32_t>{8, 16, 16}));
    EXPECT_EQ(batch->capped_prefills, 2);
    EXPECT_TRUE(CompletingPrefillsFormAPrefix(*batch));
}

// With less budget left than the cap, the budget cuts the chunk, not the cap:
// it is not counted, and it holds the line as without the cap.
TEST_P(LongPrefillCapTest, TheLastChunkIsCutByTheBudgetNotTheCap) {
    Rebuild(24);
    Start({Prompt("a", 100, 1), Prompt("b", 100, 1001), Prompt("c", 100, 2001), Prompt("d", 4, 3001)});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(PrefillIds(*batch), (std::vector<std::string>{"a", "b", "c"}));
    EXPECT_EQ(PrefillInputs(*batch), (std::vector<std::int32_t>{24, 24, 16}));
    EXPECT_EQ(batch->capped_prefills, 2);
}

// A running prompt's chunk is capped as well as a new admission.
TEST_P(LongPrefillCapTest, ARunningChunkIsCappedLikeANewAdmission) {
    Start({Prompt("a", 200, 1)});
    auto plan = PlanOnce();
    const auto* first = FindForwardBatch(plan);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(PrefillInputs(*first), (std::vector<std::int32_t>{kBudget}));  // alone: uncapped
    Land(*first);
    Start({Prompt("b", 100, 1001)});
    plan = PlanOnce();
    const auto* second = FindForwardBatch(plan);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(PrefillIds(*second), (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(second->extend_prefix_lens, (std::vector<std::int32_t>{kBudget, 0}));
    EXPECT_EQ(PrefillInputs(*second), (std::vector<std::int32_t>{16, 16}));
    EXPECT_EQ(second->capped_prefills, 2);
}

// The cap counts the tokens a chunk computes: a prefix-cache hit is not
// counted (vLLM caps num_new_tokens after its hit).
TEST_P(LongPrefillCapTest, APrefixHitIsNotCountedAgainstTheCap) {
    const RequestSpec seed{.request_id = "seed", .tokens = MakeTokens(kBudget), .max_new_tokens = 1};
    Start({seed});
    for (int round = 0; round < 4 && scheduler_->RequestTokenSize("seed") != -1; ++round) {
        auto plan = PlanOnce();
        if (const auto* batch = FindForwardBatch(plan)) {
            Land(*batch);
            if (GetParam() == Role::kFused) SendFinish("seed");
        }
        if (plan.remote_decode) {
            for (const auto& id : plan.remote_decode->request_ids) {
                ExecutionEvent event;
                event.With(pd::SucceededEvent{id});
                scheduler_->Advance(std::move(event));
            }
        }
        AckWriteBacks(plan);
    }
    ASSERT_EQ(scheduler_->RequestTokenSize("seed"), -1);
    Start({Prompt("hot", 104, 1), Prompt("cold", 100, 1001)});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(PrefillIds(*batch), (std::vector<std::string>{"hot", "cold"}));
    EXPECT_EQ(batch->extend_prefix_lens, (std::vector<std::int32_t>{kBudget, 0}));
    EXPECT_EQ(PrefillInputs(*batch), (std::vector<std::int32_t>{16, 16}));
    EXPECT_EQ(batch->capped_prefills, 2);
}

// With the cap off a long prompt holds the line and takes the budget, as
// before the cap existed; a cap equal to the budget never binds.
TEST_P(LongPrefillCapTest, ZeroOrAFullBudgetCapIsTodaysRound) {
    for (const std::int32_t cap : {0, kBudget}) {
        Rebuild(cap);
        Start({Prompt("a", 100, 1), Prompt("short", 8, 1001), Prompt("b", 100, 2001)});
        const auto plan = PlanOnce();
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(PrefillIds(*batch), (std::vector<std::string>{"a"})) << "cap " << cap;
        EXPECT_EQ(PrefillInputs(*batch), (std::vector<std::int32_t>{kBudget})) << "cap " << cap;
        EXPECT_EQ(batch->capped_prefills, 0) << "cap " << cap;
    }
}

class FusedLongPrefillCapTest : public LongPrefillCapTest {};
INSTANTIATE_TEST_SUITE_P(Fused, FusedLongPrefillCapTest, ::testing::Values(Role::kFused));

// vLLM counts its running queue, decoding requests included: a decode-only
// request makes a lone prompt capped; once it finishes, the prompt is alone.
TEST_P(FusedLongPrefillCapTest, ADecodingRequestCountsAsLive) {
    for (const bool mixed : {false, true}) {
        Rebuild(16, mixed);
        Start({Prompt("decoder", 8, 5001)});
        auto plan = PlanOnce();
        const auto* prompt = FindForwardBatch(plan);
        ASSERT_NE(prompt, nullptr);
        ASSERT_TRUE(prompt->CompletesPrompt(0));
        Land(*prompt);
        Start({Prompt("long", 200, 1)});
        plan = PlanOnce();
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(PrefillIds(*batch), (std::vector<std::string>{"long"})) << "mixed " << mixed;
        EXPECT_EQ(PrefillInputs(*batch), (std::vector<std::int32_t>{16})) << "mixed " << mixed;
        EXPECT_EQ(batch->capped_prefills, 1) << "mixed " << mixed;
        // Mixed mode runs the decode beside the capped chunk; otherwise the
        // prefill round runs alone.
        EXPECT_EQ(batch->request_ids.size(), mixed ? 2u : 1u) << "mixed " << mixed;
        Land(*batch);
        SendFinish("decoder");
        plan = PlanOnce();
        const auto* alone = FindForwardBatch(plan);
        ASSERT_NE(alone, nullptr);
        EXPECT_EQ(PrefillIds(*alone), (std::vector<std::string>{"long"})) << "mixed " << mixed;
        EXPECT_EQ(PrefillInputs(*alone), (std::vector<std::int32_t>{kBudget})) << "mixed " << mixed;
        EXPECT_EQ(alone->capped_prefills, 0) << "mixed " << mixed;
    }
}

// Mixed mode: the decodes take their budget first; the prefills share the
// rest, each at most the cap.
TEST_P(FusedLongPrefillCapTest, MixedDecodesTakeTheirBudgetAndThePrefillsShareTheRest) {
    Rebuild(16, /*mixed=*/true);
    Start({Prompt("decoder", 8, 5001)});
    auto plan = PlanOnce();
    const auto* prompt = FindForwardBatch(plan);
    ASSERT_NE(prompt, nullptr);
    Land(*prompt);
    Start({Prompt("a", 100, 1), Prompt("b", 100, 1001), Prompt("c", 100, 2001), Prompt("d", 100, 3001),
           Prompt("e", 100, 4001)});
    plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    // 64 - 1 decode token = 63: three chunks of 16, then 15 left: the fourth
    // chunk is cut by the budget, not the cap, and holds the line.
    EXPECT_EQ(PrefillIds(*batch), (std::vector<std::string>{"a", "b", "c", "d"}));
    EXPECT_EQ(PrefillInputs(*batch), (std::vector<std::int32_t>{16, 16, 16, 15}));
    EXPECT_EQ(batch->request_ids.back(), "decoder");
    EXPECT_EQ(batch->capped_prefills, 3);
}

TEST(LongPrefillCapConfig, ValidationRefusesWhatCannotRun) {
    auto valid = [] {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 4;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = 8;
        cfg.device_allocator.total_pages = 64;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = 4,
            .total_pages = 64,
            .attn_kind = AttnKind::kFull,
        });
        return cfg;
    };
    for (const std::int32_t cap : {0, 1, 16, 64}) {
        auto cfg = valid();
        cfg.long_prefill_token_threshold = cap;
        EXPECT_NO_THROW(cfg.ValidateCapacityInputs()) << cap;
    }
    for (const std::int32_t cap : {-1, 65}) {
        auto cfg = valid();
        cfg.long_prefill_token_threshold = cap;
        EXPECT_THROW(cfg.ValidateCapacityInputs(), std::invalid_argument) << cap;
    }
    {
        // The D role computes no prompt.
        auto cfg = valid();
        cfg.role = Role::kD;
        cfg.long_prefill_token_threshold = 16;
        EXPECT_THROW(cfg.ValidateCapacityInputs(), std::invalid_argument);
    }
    {
        // A replayable window of 8 and pages of 4: a chunk needs 8 + 8.
        auto cfg = valid();
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "replayable",
            .block_granularity = 4,
            .total_pages = 64,
            .attn_kind = AttnKind::kSlidingWindow,
            .sliding_window_tokens = 8,
            .replayable = true,
        });
        cfg.long_prefill_token_threshold = 15;
        EXPECT_THROW(cfg.ValidateCapacityInputs(), std::invalid_argument);
        cfg.long_prefill_token_threshold = 16;
        EXPECT_NO_THROW(cfg.ValidateCapacityInputs());
    }
}

// DeepSeek V4.1 Flash at DEP8 as main serves it: --chunked-prefill-size 32768
// (max_scheduled_tokens) with the final configuration's
// --long-prefill-token-threshold 8192. main's cache recipe
// (kv_cache/recipes/deepseek_v41.py; test_deepseek_v41_cache.py pins these
// numbers) declares four groups of block granularity 64, 128, 64 and 2 under a
// 256-token prefix page: v41.swa a replayable 128-token window,
// v41.compressor_tail_r2 a replayable 2-token window, the two global groups
// full history, and no State group. The cap's floor is then
// 128 + max(128, 256) = 384 tokens and no checkpoint segment applies.
TEST(LongPrefillCapConfig, DeepSeekV41FlashGroupsTakeTheFinalConfigurationsCap) {
    auto dep8 = [](std::int32_t cap) {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 256;
        cfg.max_scheduled_tokens = 32768;
        cfg.max_batch_size = 160;
        cfg.max_resident_requests = 160;
        cfg.device_allocator.total_pages = 4096;
        const auto group = [](const char* id, std::int32_t granularity, AttnKind kind,
                              std::optional<std::int32_t> window) {
            return CacheGroupConfig{
                .group_id = id,
                .block_granularity = granularity,
                .total_pages = 4096,
                .attn_kind = kind,
                .sliding_window_tokens = window,
                .replayable = window.has_value(),
            };
        };
        cfg.cache_groups = {
            group("v41.swa", 64, AttnKind::kSlidingWindow, 128),
            group("v41.global_r2", 128, AttnKind::kFull, std::nullopt),
            group("v41.global_r1", 64, AttnKind::kFull, std::nullopt),
            group("v41.compressor_tail_r2", 2, AttnKind::kSlidingWindow, 2),
        };
        cfg.long_prefill_token_threshold = cap;
        return cfg;
    };
    for (const std::int32_t cap : {0, 384, 8192, 32768}) {
        EXPECT_NO_THROW(dep8(cap).ValidateCapacityInputs()) << cap;
    }
    for (const std::int32_t cap : {383, 32769}) {
        EXPECT_THROW(dep8(cap).ValidateCapacityInputs(), std::invalid_argument) << cap;
    }
}

}  // namespace
}  // namespace tokenspeed::test
