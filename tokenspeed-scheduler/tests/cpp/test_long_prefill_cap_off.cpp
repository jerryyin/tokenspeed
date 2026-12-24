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

// The per-request prompt-token cap switched off: every round of a closed-loop
// request mix, as the scheduler makes it with
// SchedulerConfig::long_prefill_token_threshold at its default (0). The file
// uses no API of the cap except through CapIfPresent, so the same file builds
// on a scheduler without the cap: the expected rounds below were recorded
// there, on main 2e9b2d7692e0a29f1fa0c9587dd2e4ee28d45231, and this test holds
// every later scheduler to them. A round is written
//   P[id:prefix+input,...] D[id,...]
// for its extend rows (the prefix already computed, then the tokens this
// chunk computes) and its decode rows, in batch order; "-" is a round with no
// forward.

#include "integration_test_helper.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace tokenspeed::test {
namespace {

// Sets the cap where the scheduler has one; elsewhere a no-op, so that a
// scheduler without it builds this file unchanged.
template <typename Config>
void CapIfPresent(Config& config, std::int32_t cap) {
    if constexpr (requires { config.long_prefill_token_threshold; }) {
        config.long_prefill_token_threshold = cap;
    }
}

struct Arrival {
    std::int32_t round;
    std::string id;
    std::int32_t prompt_tokens;
    std::int32_t token_start;  // equal starts share a prefix
    std::int32_t output_tokens;
};

// Eleven requests over the first 12 rounds: prompts shorter than a page,
// within the 64-token budget and several budgets long; two share a prefix
// with an earlier one, so a later admission hits the cache.
const std::vector<Arrival>& Mix() {
    static const std::vector<Arrival> mix = {
        {0, "a", 100, 1, 4},   {0, "b", 8, 1001, 6},  {0, "c", 40, 2001, 3},  {1, "d", 130, 3001, 5},
        {2, "e", 12, 4001, 2}, {3, "f", 64, 5001, 4}, {5, "g", 200, 6001, 3}, {6, "h", 104, 1, 2},
        {8, "i", 20, 7001, 6}, {9, "j", 70, 8001, 2}, {12, "k", 44, 2001, 3},
    };
    return mix;
}

struct Variant {
    const char* name;
    bool mixed;
    bool short_prefill_first;
    std::int32_t prefill_decode_interval;
};

class LongPrefillCapOffTest : public SchedulerTestSuite, public ::testing::WithParamInterface<Variant> {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.role = Role::kFused;
        config.prefix_granularity = 4;
        config.max_scheduled_tokens = 64;
        config.enable_mixed_prefill_decode = GetParam().mixed;
        if (GetParam().short_prefill_first) {
            config.prefill_scheduling_policy = PrefillSchedulingPolicyKind::kShortPrefillFirst;
        }
        config.prefill_decode_interval = GetParam().prefill_decode_interval;
        config.max_batch_size = 32;
        config.max_resident_requests = config.max_batch_size;
        config.device_allocator.total_pages = 2049;
        config.host_allocator.total_pages = 4097;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.cache_groups.front().block_granularity = 4;
        config.cache_groups.front().total_pages = 2049;
        config.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
        SetTestSnapshotPool(config);
        if (explicit_zero_) CapIfPresent(config, 0);
        return config;
    }

    void Rebuild(bool explicit_zero) {
        explicit_zero_ = explicit_zero;
        config_ = WithHostPackingFromDevice(MakeConfig());
        scheduler_ = std::make_unique<Scheduler>(config_);
    }

    // Runs the mix to its end (at most 200 rounds) and returns every round.
    std::vector<std::string> Rounds() {
        std::map<std::string, std::int32_t> left;  // output tokens still to produce
        std::vector<std::string> rounds;
        for (std::int32_t round = 0; round < 200; ++round) {
            for (const Arrival& arrival : Mix()) {
                if (arrival.round != round) continue;
                Submit(RequestSpec{.request_id = arrival.id,
                                   .tokens = MakeTokens(arrival.prompt_tokens, arrival.token_start),
                                   .max_new_tokens = arrival.output_tokens});
                left[arrival.id] = arrival.output_tokens;
            }
            const bool arrivals_ahead = round < Mix().back().round;
            if (left.empty() && !arrivals_ahead) break;
            const auto plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            std::ostringstream line;
            std::vector<std::string> finished;
            if (batch == nullptr) {
                line << "-";
            } else {
                line << "P[";
                for (std::size_t row = 0; row < batch->NumExtends(); ++row) {
                    line << (row ? "," : "") << batch->request_ids[row] << ":" << batch->extend_prefix_lens[row] << "+"
                         << batch->input_lengths[row];
                }
                line << "] D[";
                for (std::size_t row = batch->NumExtends(); row < batch->request_ids.size(); ++row) {
                    line << (row > batch->NumExtends() ? "," : "") << batch->request_ids[row];
                }
                line << "]";
                for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                    const std::string& id = batch->request_ids[row];
                    const bool produces = row >= batch->NumExtends() || batch->CompletesPrompt(row);
                    SendForwardDone(id, produces ? std::vector<std::int32_t>{42} : std::vector<std::int32_t>{});
                    if (produces && --left[id] == 0) finished.push_back(id);
                }
            }
            for (const std::string& id : finished) {
                SendFinish(id);
                left.erase(id);
            }
            AckWriteBacks(plan);
            rounds.push_back(line.str());
        }
        EXPECT_TRUE(left.empty()) << "the mix did not finish in 200 rounds";
        return rounds;
    }

    bool explicit_zero_{false};
};

std::string Joined(const std::vector<std::string>& rounds) {
    std::ostringstream out;
    for (std::size_t i = 0; i < rounds.size(); ++i) out << "  R" << i << " " << rounds[i] << "\n";
    return out.str();
}

// main's rounds, per variant (recorded on 2e9b2d7692e0a29f1fa0c9587dd2e4ee28d45231).
const std::map<std::string, std::vector<std::string>>& Expected() {
    // One round a line.
    // clang-format off
    static const std::map<std::string, std::vector<std::string>> expected = {
        {"fifo",
         {"P[a:0+64] D[]",
          "P[a:64+36,b:0+8,c:0+20] D[]",
          "P[c:20+20,d:0+44] D[]",
          "P[d:44+64] D[]",
          "P[d:108+22,e:0+12,f:0+30] D[]",
          "P[f:30+34,g:0+30] D[]",
          "P[g:30+64] D[]",
          "P[g:94+64] D[]",
          "P[g:158+42,h:64+22] D[]",
          "P[h:86+18,i:0+20,j:0+26] D[]",
          "P[j:26+44] D[]",
          "P[] D[a,b,c,d,e,f,g,h,i,j]",
          "P[k:40+4] D[]",
          "P[] D[a,b,c,d,f,g,i,k]",
          "P[] D[a,b,d,f,i,k]",
          "P[] D[b,d,i]",
          "P[] D[b,i]"}},
        {"fifo_mixed",
         {"P[a:0+64] D[]",
          "P[a:64+36,b:0+8,c:0+20] D[]",
          "P[c:20+20,d:0+42] D[a,b]",
          "P[d:42+61] D[a,b,c]",
          "P[d:103+27,e:0+12,f:0+22] D[a,b,c]",
          "P[f:22+42,g:0+19] D[b,d,e]",
          "P[g:19+61] D[b,d,f]",
          "P[g:80+62] D[d,f]",
          "P[g:142+58,h:100+4] D[d,f]",
          "P[i:0+20,j:0+42] D[g,h]",
          "P[j:42+28] D[g,i]",
          "P[] D[i,j]",
          "P[k:40+4] D[i]",
          "P[] D[i,k]",
          "P[] D[i,k]"}},
        {"short_first_mixed",
         {"P[b:0+8,c:0+40,a:0+16] D[]",
          "P[a:16+62] D[b,c]",
          "P[a:78+22,e:0+12,d:0+28] D[b,c]",
          "P[d:28+61] D[a,b,e]",
          "P[d:89+41,f:0+21] D[a,b]",
          "P[f:21+43,g:0+18] D[a,b,d]",
          "P[g:18+62] D[d,f]",
          "P[g:80+62] D[d,f]",
          "P[g:142+58,h:100+4] D[d,f]",
          "P[i:0+20,j:0+42] D[g,h]",
          "P[j:42+28] D[g,i]",
          "P[] D[i,j]",
          "P[k:40+4] D[i]",
          "P[] D[i,k]",
          "P[] D[i,k]"}},
        {"fifo_decode_interval",
         {"P[a:0+64] D[]",
          "P[a:64+36,b:0+8,c:0+20] D[]",
          "P[] D[a,b]",
          "P[] D[a,b]",
          "P[c:20+20,d:0+44] D[]",
          "P[d:44+64] D[]",
          "P[d:108+22,e:0+12,f:0+30] D[]",
          "P[] D[a,b,c,d,e]",
          "P[f:30+34,g:0+30] D[]",
          "P[] D[b,c,d,f]",
          "P[g:30+64] D[]",
          "P[g:94+64] D[]",
          "P[g:158+42,h:100+4,i:0+18] D[]",
          "P[] D[b,d,f,g,h]",
          "P[i:18+2,j:0+62] D[]",
          "P[j:62+8,k:40+4] D[]",
          "P[] D[d,f,g,i,j,k]",
          "P[] D[i,k]",
          "P[] D[i]",
          "P[] D[i]",
          "P[] D[i]"}},
    };
    // clang-format on
    return expected;
}

TEST_P(LongPrefillCapOffTest, EveryRoundIsMainsWithTheCapUnsetOrZero) {
    for (const bool explicit_zero : {false, true}) {
        Rebuild(explicit_zero);
        const auto rounds = Rounds();
        // TS_CAP_OFF_PRINT=1 prints the rounds (how the table was recorded).
        if (std::getenv("TS_CAP_OFF_PRINT") != nullptr && !explicit_zero) {
            std::cout << "ROUNDS " << GetParam().name << "\n" << Joined(rounds);
        }
        const auto found = Expected().find(GetParam().name);
        ASSERT_NE(found, Expected().end()) << GetParam().name;
        EXPECT_EQ(rounds, found->second) << GetParam().name << " explicit zero " << explicit_zero << ":\n"
                                         << Joined(rounds);
    }
}

INSTANTIATE_TEST_SUITE_P(Variants, LongPrefillCapOffTest,
                         ::testing::Values(Variant{"fifo", false, false, 0}, Variant{"fifo_mixed", true, false, 0},
                                           Variant{"short_first_mixed", true, true, 0},
                                           Variant{"fifo_decode_interval", false, false, 2}),
                         [](const ::testing::TestParamInfo<Variant>& info) { return std::string(info.param.name); });

}  // namespace
}  // namespace tokenspeed::test
