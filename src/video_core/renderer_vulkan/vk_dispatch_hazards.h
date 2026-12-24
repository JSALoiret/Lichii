// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// LICHII_DISPATCH_HAZARDS=1 (with LICHII_BARRIER_EXACT=1, which notes the barrier sites): between
/// dispatches that follow one another, waits only where one touches what an earlier one wrote, or
/// writes what an earlier one read. LICHII_DISPATCH_HAZARDS=2 counts without leaving any out.
/// 3: not safe, takes a range bound without a known size for 64 KiB, to tell what knowing the
/// sizes would bring at most.
struct DispatchUses {
    static inline const bool guess = [] {
        const char* const value = std::getenv("LICHII_DISPATCH_HAZARDS");
        return value && std::atoi(value) == 3;
    }();
    struct Range {
        u64 buffer;
        u64 begin;
        u64 end;
        bool written;
    };
    struct Picture {
        VkImage image;
        bool written;
    };
    boost::container::small_vector<Range, 24> ranges;
    boost::container::small_vector<Picture, 12> pictures;
    /// Reaches memory its descriptors don't tell
    bool unknown{};

    void AddRange(u64 buffer, u64 offset, u64 size, bool written) {
        if (buffer == 0 || size == 0) {
            return;
        }
        if (guess && size >= 0x700000) {
            size = 0x10000;
        }
        ranges.push_back({buffer, offset, size == VK_WHOLE_SIZE ? ~u64{0} : offset + size, written});
    }
};

class DispatchHazards {
public:
    static inline const int mode = [] {
        const char* const value = std::getenv("LICHII_DISPATCH_HAZARDS");
        return value ? std::atoi(value) : 0;
    }();

    static DispatchHazards& Get() {
        static thread_local DispatchHazards instance;
        return instance;
    }

    /// Before a dispatch, on either side of its Bind.
    void Barrier(vk::CommandBuffer cmdbuf) {
        if (bound) {
            Resolve(cmdbuf, *std::exchange(bound, {}));
        } else {
            pending = true;
        }
    }

    /// Before a dispatch whose accesses can't all be told.
    void FullBarrier(vk::CommandBuffer cmdbuf) {
        pending = false;
        ++counts[Forced];
        EmitDispatchBarrier(cmdbuf);
        Restart();
        if (bound) {
            Keep(*std::exchange(bound, {}));
        } else {
            // Its Bind follows.
            forced = true;
        }
    }

    /// The dispatch announced to FullBarrier was replaced by other work.
    void Forget() {
        forced = false;
        open = false;
    }

    void Bind(vk::CommandBuffer cmdbuf, const std::shared_ptr<const DispatchUses>& uses) {
        if (std::exchange(forced, false)) {
            Keep(*uses);
        } else if (std::exchange(pending, false)) {
            Resolve(cmdbuf, *uses);
        } else {
            bound = uses;
        }
    }

    static void EmitDispatchBarrier(vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                               VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, READ_BARRIER);
    }

private:
    enum Outcome { Skipped, First, Unknown, Buffers, Pictures, Forced, NumOutcomes };

    Outcome Judge(const DispatchUses& uses) {
        if (!open || std::string_view{vk::BarrierTune::where.function_name()}.find(
                         "EmitDispatchBarrier") == std::string_view::npos) {
            return First;
        }
        if (uses.unknown || since.unknown) {
            return Unknown;
        }
        for (const auto& use : uses.ranges) {
            for (const auto& old : since.ranges) {
                if ((use.written || old.written) && use.buffer == old.buffer &&
                    use.begin < old.end && old.begin < use.end) {
                    // Every overlap, by the sizes and the kind: 1 read after write, 2 write after
                    // read, 3 both written
                    const u32 kind = (old.written ? 1 : 0) | (use.written ? 2 : 0);
                    ++sizes[{old.end - old.begin, use.end - use.begin,
                             std::min(use.end, old.end) - std::max(use.begin, old.begin), kind}];
                    return Buffers;
                }
            }
        }
        for (const auto& use : uses.pictures) {
            for (const auto& old : since.pictures) {
                if ((use.written || old.written) && use.image == old.image) {
                    return Pictures;
                }
            }
        }
        return Skipped;
    }

    void Restart() {
        since.ranges.clear();
        since.pictures.clear();
        since.unknown = false;
        open = true;
    }

    void Keep(const DispatchUses& uses) {
        since.ranges.insert(since.ranges.end(), uses.ranges.begin(), uses.ranges.end());
        since.pictures.insert(since.pictures.end(), uses.pictures.begin(), uses.pictures.end());
        since.unknown |= uses.unknown;
    }

    void Resolve(vk::CommandBuffer cmdbuf, const DispatchUses& uses) {
        const Outcome outcome = Judge(uses);
        ++counts[outcome];
        if (outcome != Skipped) {
            EmitDispatchBarrier(cmdbuf);
            Restart();
        } else if (mode == 2) {
            EmitDispatchBarrier(cmdbuf);
        }
        Keep(uses);
        if (const auto now = std::chrono::steady_clock::now(); now > next_log) {
            next_log = now + std::chrono::seconds{2};
            LOG_INFO(Render_Vulkan,
                     "Dispatch hazards: {} skipped, {} first, {} unknown, {} buffers, {} images, "
                     "{} forced",
                     counts[Skipped], counts[First], counts[Unknown], counts[Buffers],
                     counts[Pictures], counts[Forced]);
            std::ranges::fill(counts, 0);
            std::vector<std::pair<u32, std::array<u64, 4>>> top;
            for (const auto& [key, count] : sizes) {
                top.emplace_back(count, key);
            }
            std::ranges::sort(top, std::greater{});
            for (size_t i = 0; i < std::min<size_t>(top.size(), 14); ++i) {
                const auto& [count, key] = top[i];
                LOG_INFO(Render_Vulkan, "Hazard x{}: before {} now {} overlap {} kind {}", count,
                         key[0], key[1], key[2], key[3]);
            }
            sizes.clear();
        }
    }

    /// Everything the dispatches since the last barrier touch
    DispatchUses since;
    std::shared_ptr<const DispatchUses> bound;
    bool pending{};
    bool forced{};
    bool open{};
    u32 counts[NumOutcomes]{};
    std::map<std::array<u64, 4>, u32> sizes;
    std::chrono::steady_clock::time_point next_log{};
};

} // namespace Vulkan
