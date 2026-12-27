// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <map>

#include "common/common_types.h"

namespace Core::Memory {

class ReadTraps {
public:
    u64 Generation() const {
        return generation.load(std::memory_order_acquire);
    }

    bool Empty() const {
        return count.load(std::memory_order_relaxed) == 0;
    }

    size_t Size() const {
        return count.load(std::memory_order_relaxed);
    }

    u64 NewGeneration() {
        return generation.fetch_add(1, std::memory_order_release) + 1;
    }

    void Arm(u64 page, u64 page_generation) {
        count.fetch_add(1, std::memory_order_relaxed);
        if (!pages.insert_or_assign(page, page_generation).second) {
            count.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    bool Armed(u64 page_begin, u64 page_end) const {
        const auto it = pages.lower_bound(page_begin);
        return it != pages.end() && it->first < page_end;
    }

    template <typename Func>
    void ForEach(u64 page_begin, u64 page_end, Func&& func) const {
        for (auto it = pages.lower_bound(page_begin); it != pages.end() && it->first < page_end;
             ++it) {
            func(it->first);
        }
    }

    template <typename Func>
    void Disarm(u64 page_begin, u64 page_end, u64 flushed_generation, Func&& func) {
        auto it = pages.lower_bound(page_begin);
        while (it != pages.end() && it->first < page_end) {
            if (it->second > flushed_generation) {
                ++it;
                continue;
            }
            func(it->first);
            it = pages.erase(it);
            count.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    void Drop(u64 page_begin, u64 page_end) {
        Disarm(page_begin, page_end, ~0ULL, [](u64) {});
        NewGeneration();
    }

    void Clear() {
        pages.clear();
        count.store(0, std::memory_order_relaxed);
        NewGeneration();
    }

private:
    std::map<u64, u64> pages;
    std::atomic<size_t> count{};
    std::atomic<u64> generation{};
};

}
