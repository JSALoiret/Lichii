// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// What a guest frame cost the host GPU, on its own clock.
struct GpuFrameTime {
    /// Time the host GPU spent on the frame's submissions, without the gaps between them.
    double busy_ms{};
    /// From the previous frame's end to this one's.
    double interval_ms{};
    u32 submissions{};
};

/// Splits the host GPU's time between frames. `submissions` holds the start and the end of each, in
/// submission order, in ticks since the first one started: where they overlap, the time counts
/// once, for the earlier one. `frame_ends` holds, for each frame, how many submissions were made by
/// its end.
[[nodiscard]] inline std::vector<GpuFrameTime> SplitFrameTimes(
    std::span<const std::pair<u64, u64>> submissions, std::span<const u32> frame_ends,
    double ms_per_tick) {
    std::vector<GpuFrameTime> frames;
    frames.reserve(frame_ends.size());
    u64 counted_to = 0;
    size_t next = 0;
    for (const u32 frame_end : frame_ends) {
        const u64 previous_end = counted_to;
        const size_t first = next;
        u64 busy = 0;
        for (; next < frame_end && next < submissions.size(); ++next) {
            const auto [start, end] = submissions[next];
            const u64 from = std::max(start, counted_to);
            if (end > from) {
                busy += end - from;
                counted_to = end;
            }
        }
        frames.push_back({static_cast<double>(busy) * ms_per_tick,
                          static_cast<double>(counted_to - previous_end) * ms_per_tick,
                          static_cast<u32>(next - first)});
    }
    return frames;
}

} // namespace VideoCommon
