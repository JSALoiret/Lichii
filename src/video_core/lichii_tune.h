// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <source_location>

#include "common/common_types.h"

/// Submission settings the debug server's `tune` changes while a game runs, so one scene can be
/// timed with and without each in the same launch. The defaults keep the usual behaviour.
namespace VideoCommon::LichiiTune {

/// Fences batched within this many microseconds (EDEN_NX2_FENCE_FLUSH_US); -1: not set here.
inline std::atomic<s64> fence_us{-1};
/// Draws per submission (EDEN_NX2_FLUSH_DRAWS); 0: not set here.
inline std::atomic<u32> draws{0};
/// Submit early when the GPU is idle.
inline std::atomic<bool> idle_gpu{true};

/// LICHII_ORDER_TRACE=<file>: what the guest sends around its dispatches (measurements only).
inline std::FILE* const order_trace = [] {
    const char* const path = std::getenv("LICHII_ORDER_TRACE");
    return path != nullptr ? std::fopen(path, "wb") : nullptr;
}();

/// LICHII_DISPATCH_ORDER=1: a dispatch waits for the ones before it only when the guest ordered
/// them, by a wait for idle, a semaphore or a completion marker, as the console does.
struct DispatchOrder {
    static bool EnvIs2() {
        const char* const value = std::getenv("LICHII_DISPATCH_ORDER");
        return value != nullptr && *value == '2';
    }
    static inline const bool enabled = [] {
        const char* const value = std::getenv("LICHII_DISPATCH_ORDER");
        return value != nullptr && (*value == '1' || *value == '2');
    }();
    /// 2: not safe, forgets the host commands in between, to tell the most this brings.
    static inline const bool guest_only = EnvIs2();
    /// Set by every host command that is not a guest dispatch: whatever Lichii records in between
    /// keeps the barrier of the next one.
    static inline std::atomic<bool> other_work{true};
    /// The guest ordered its work since the last dispatch it sent (GPU thread).
    static inline std::atomic<bool> guest_sync{true};

    static void NoteWork(std::source_location where = std::source_location::current()) noexcept {
        if (enabled) {
            if (order_trace != nullptr) [[unlikely]] {
                std::fprintf(order_trace, "O %s\n", where.function_name());
            }
            other_work.store(true, std::memory_order_relaxed);
        }
    }
    static void NoteDispatch() noexcept {
        other_work.store(false, std::memory_order_relaxed);
    }
    static void NoteSync() noexcept {
        if (enabled) {
            guest_sync.store(true, std::memory_order_relaxed);
        }
    }
    [[nodiscard]] static bool TakeSync() noexcept {
        return !enabled || guest_sync.exchange(false, std::memory_order_relaxed);
    }
};

inline s64 EnvInt(const char* name, s64 fallback) {
    const char* const value = std::getenv(name);
    return value != nullptr && *value != '\0' ? std::atoll(value) : fallback;
}

/// A fence-flagged payload report lands as the back runs it: its value is known when it is sent,
/// so only counter reports wait for the host GPU (LICHII_PAYLOAD_NOW).
inline std::atomic<bool> payload_now{EnvInt("LICHII_PAYLOAD_NOW", 0) != 0};
/// A waiting acquire drains the split at most once in this many microseconds (LICHII_VALVE_US).
inline std::atomic<s64> valve_us{EnvInt("LICHII_VALVE_US", 1000)};

/// The GPU thread waits in hardware for suspended channels this long before it sleeps in the OS
/// (LICHII_FRONT_POLL_US).
inline std::atomic<s64> front_poll_us{EnvInt("LICHII_FRONT_POLL_US", 500)};
/// A submission is made early once the last one is this old and the host GPU is idle
/// (LICHII_IDLE_US).
inline std::atomic<s64> idle_us{EnvInt("LICHII_IDLE_US", 100)};

/// A task/mesh draw whose group count the host GPU wrote takes it from host GPU memory: the front
/// does not wait for it (LICHII_MESH_INDIRECT).
inline std::atomic<bool> mesh_indirect{EnvInt("LICHII_MESH_INDIRECT", 0) != 0};

/// Checks mesh_indirect: the front waits as without it, then has the draw take its count from host
/// GPU memory all the same, and the counts the draws used are compared with the ones it read
/// (LICHII_MESH_CHECK). Slow.
inline std::atomic<bool> mesh_check{EnvInt("LICHII_MESH_CHECK", 0) != 0};

/// Runs the load of "Force maximum clocks" (TurboMode) when that setting is on.
inline std::atomic<bool> turbo{true};

/// Measurements only, none is safe to play with: each takes a cost of the host GPU away to tell
/// how much the frame rate gains at most. The variables are for a replay, which has no debug server.
/// 1: no barrier before a dispatch (LICHII_NO_DISPATCH_BARRIER). 2: none between dispatches that
/// follow one another, 3: only those; both with LICHII_BARRIER_EXACT=1, which notes the sites.
inline std::atomic<u32> no_dispatch_barrier{
    static_cast<u32>(EnvInt("LICHII_NO_DISPATCH_BARRIER", 0))};
/// Query results copied without waiting for them (LICHII_NO_QUERY_WAIT).
inline std::atomic<bool> no_query_wait{EnvInt("LICHII_NO_QUERY_WAIT", 0) != 0};
/// Occlusion counts filled in instead of copied from the queries: 1 with zeros, 2 with nonzero
/// values, so the cost of the copies can be told from the draws they decide. 3 copies them all in
/// one unwaited call, 4 copies only the newest one, waited for (LICHII_FILL_QUERIES).
inline std::atomic<u32> fill_queries{static_cast<u32>(EnvInt("LICHII_FILL_QUERIES", 0))};
/// Every scissor is 8x8: hardly any pixel (LICHII_NO_PIXELS).
inline std::atomic<bool> no_pixels{EnvInt("LICHII_NO_PIXELS", 0) != 0};
/// Mesh draws are left out (LICHII_NO_MESH).
inline std::atomic<bool> no_mesh{EnvInt("LICHII_NO_MESH", 0) != 0};

/// Keeps the host GPU time of every frame (RendererBase::TakeFrameTimes). Set before the renderer
/// starts: a replay's --bench does.
inline std::atomic<bool> time_frames{false};

/// Merging of consecutive barriers (LICHII_MERGE_BARRIERS), in vulkan_device.cpp.
void SetMergeBarriers(bool on);
[[nodiscard]] bool MergeBarriers();

} // namespace VideoCommon::LichiiTune
