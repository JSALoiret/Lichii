// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"

namespace VideoCommon {

/// Where the split's front sleeps until the ring reaches a position. One thread sleeps, any wakes.
///
/// Sleep stores what it waits for and that it waits, then looks at the progress. A waker stores
/// progress, then looks whether the front waits and for what. All seq_cst, so either the sleeper
/// sees the progress or the waker sees the sleeper, with this sleep's target or a later one's.
class FrontSleep {
public:
    /// How far before its target the front is woken, in ring words: from then on every step wakes
    /// it, so that a core in a deep sleep state is up when it matters.
    static constexpr u64 Lead = 128;

    struct For {
        u64 target;
        bool idle;      ///< ...and until the back is quiet
        bool on_engine; ///< the back's position rather than GPURender's
    };

    /// `over(For)`: whether the wait is over.
    template <typename Over>
    void Sleep(For wait, Over&& over) {
        target.store(Pack(wait), std::memory_order_seq_cst);
        waiting.store(true, std::memory_order_seq_cst);
        const u32 seen = wake.load(std::memory_order_seq_cst);
        if (!over(wait)) {
            wake.wait(seen, std::memory_order_seq_cst);
        }
        waiting.store(false, std::memory_order_relaxed);
    }

    /// After storing progress. `due(For)`: whether a front that waits for it should look again. It
    /// must be true for all progress that ends the wait. Returns whether it woke the front.
    template <typename Due>
    bool Notify(Due&& due) {
        if (!waiting.load(std::memory_order_seq_cst)) {
            return false;
        }
        if (!due(Unpack(target.load(std::memory_order_seq_cst)))) {
            return false;
        }
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_one();
        return true;
    }

    /// The back ended: whatever the front waits for.
    void WakeAll() {
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_all();
    }

    /// Before any thread uses it.
    void Reset() {
        waiting.store(false, std::memory_order_relaxed);
    }

    /// Whether the front sleeps or is about to (tests).
    [[nodiscard]] bool Waiting() const {
        return waiting.load(std::memory_order_seq_cst);
    }

private:
    [[nodiscard]] static constexpr u64 Pack(const For& wait) {
        return wait.target << 2 | (wait.idle ? 2 : 0) | (wait.on_engine ? 1 : 0);
    }
    [[nodiscard]] static constexpr For Unpack(u64 packed) {
        return {packed >> 2, (packed & 2) != 0, (packed & 1) != 0};
    }

    std::atomic<bool> waiting{};
    std::atomic<u32> wake{};
    /// One word, so that a waker never pairs one sleep's target with another's flags.
    std::atomic<u64> target{};
};

} // namespace VideoCommon
