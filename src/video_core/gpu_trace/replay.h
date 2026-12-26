// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <functional>
#include <string>

#include "common/common_types.h"

namespace Core {
class System;
}

namespace VideoCommon::GpuTrace {

struct ReplayOptions {
    std::filesystem::path trace;
    /// Gets frame-NNNN.png per present and frames.json.
    std::filesystem::path out;
    /// Stop after this many presents, 0 for all.
    u32 max_frames = 0;
    /// Records a new trace of this replay from present record_from on, for record_presents
    /// presents (0: to the end). A replay of it must give the same frames.
    std::filesystem::path record;
    u32 record_from = 0;
    u32 record_presents = 0;
    /// Times the host GPU instead of writing PNG files: nothing waits for it between two presents,
    /// and frames.json holds what each cost it.
    bool bench = false;
    /// Presents left out of the averages: the first ones also fill the caches.
    u32 bench_first = 0;

    /// Tests: called once the System is up, before the snapshot's memory is loaded.
    std::function<void(Core::System&)> on_system_up;
    /// Tests: the null renderer instead of Vulkan, so no device is needed.
    bool null_renderer = false;
};

/// Replays a GPU trace without a window: restores the snapshot, feeds the recorded records
/// through the GPU in order and captures every present. `system` must not be initialized; the
/// replay initializes it from the trace and shuts it down. See docs/nx2/gpu-trace.md.
[[nodiscard]] bool Replay(Core::System& system, const ReplayOptions& options, std::string& error);

} // namespace VideoCommon::GpuTrace
