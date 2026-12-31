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

#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <memory>
#include <string_view>
#include <utility>

namespace tokenspeed {

class ContentHash;
struct SchedulerConfig;
struct CacheKey;
struct CheckpointPublication;

// Single scheduler thread. Keep only a private tag key and a bounded file,
// never a dictionary of prompts. A failed stream cannot earn a close record.
class CacheJournal {
public:
    static std::unique_ptr<CacheJournal> Open(const SchedulerConfig& config);
    ~CacheJournal();
    CacheJournal(const CacheJournal&) = delete;
    CacheJournal& operator=(const CacheJournal&) = delete;

    class Scope {
    public:
        Scope(CacheJournal* journal, std::uint64_t admission) noexcept
            : journal_{journal}, prior_{journal ? std::exchange(journal->admission_, admission) : 0} {}
        ~Scope() {
            if (journal_) journal_->admission_ = prior_;
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        CacheJournal* journal_;
        std::uint64_t prior_;
    };

    bool Active() const noexcept { return !failed_; }
    void Fail() noexcept { failed_ = true; }

    template <typename... Values>
    void Record(std::string_view event, Values... values) noexcept {
        if (failed_) return;
        char row[512];
        char* next = row;
        const auto append = [&](auto value) {
            if (failed_ || next == std::end(row)) return Fail();
            const auto result = std::to_chars(next, std::end(row) - 1, +value);
            if (result.ec != std::errc{}) return Fail();
            next = result.ptr;
            *next++ = ' ';
        };
        append(++sequence_);
        append(admission_);
        if (failed_ || event.size() >= static_cast<std::size_t>(std::end(row) - next)) return Fail();
        next += event.copy(next, event.size());
        *next++ = ' ';
        (append(values), ...);
        if (failed_) return;
        next[-1] = '\n';
        const auto size = static_cast<std::size_t>(next - row);
        if (size > remaining_ || std::fwrite(row, 1, size, file_) != size) return Fail();
        remaining_ -= size;
    }

    void Boundary(std::string_view event, std::size_t tokens, const ContentHash& hash) noexcept;
    void Publication(const CheckpointPublication& completed, std::int32_t granularity) noexcept;
    void Publish(const CacheKey& key, std::uint64_t generation, std::uint64_t epoch, std::int32_t logical,
                 int kind) noexcept;

private:
    CacheJournal() = default;
    std::array<std::uint64_t, 2> tag(const ContentHash& hash) noexcept;

    std::FILE* file_{nullptr};
    std::uint64_t remaining_{0};
    std::uint64_t admission_{0};
    std::uint64_t sequence_{0};
    std::array<unsigned char, 32> key_{};
    bool failed_{false};
};

}  // namespace tokenspeed
