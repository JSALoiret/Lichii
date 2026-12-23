// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>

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

inline s64 EnvInt(const char* name, s64 fallback) {
    const char* const value = std::getenv(name);
    return value != nullptr && *value != '\0' ? std::atoll(value) : fallback;
}

/// A fence-flagged payload report lands as the back runs it: its value is known when it is sent,
/// so only counter reports wait for the host GPU (LICHII_PAYLOAD_NOW).
inline std::atomic<bool> payload_now{EnvInt("LICHII_PAYLOAD_NOW", 0) != 0};
/// A waiting acquire drains the split at most once in this many microseconds (LICHII_VALVE_US).
inline std::atomic<s64> valve_us{EnvInt("LICHII_VALVE_US", 1000)};

/// Runs the load of "Force maximum clocks" (TurboMode) when that setting is on.
inline std::atomic<bool> turbo{true};

/// Merging of consecutive barriers (LICHII_MERGE_BARRIERS), in vulkan_device.cpp.
void SetMergeBarriers(bool on);
[[nodiscard]] bool MergeBarriers();

} // namespace VideoCommon::LichiiTune
