// SPDX-FileCopyrightText: Copyright 2026 Fritchii, Lichii-arc
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/engines/maxwell_3d.h"

/// LICHII_OCCL_FLAG (port of Fritchii's occlusion flags, a2797c7e15 + 4343da0461; read at boot,
/// default 0). Occlusion test draws that show "samples passed" without a host query: a draw
/// that counts samples, writes no colour and whose pixel program can change nothing (no
/// discard, depth or sample mask write, store, atomic, alpha test or dual source) is drawn with
/// a flag pipeline: the same key with a host pixel program that, with early fragment tests,
/// stores 4096 into the 64-bit slot of the open query (vulkan_occl_flag.frag).
/// 0 off. 1 on: a query window whose counted draws are all flag draws runs no host query; its
/// slots take their values from the flag area. Only for Ocarina of Time, whose occlusion tests
/// ask "any sample" (a flag slot reports 4096, not the count).
/// 2 verify: the host queries stay and decide; each report whose counted draws were all flag
/// draws compares "the query counted samples" with "a flag was stored" (must agree).
namespace VideoCommon::OcclFlag {

enum Value : int { Off = 0, On = 1, Verify = 2 };

[[nodiscard]] inline int Mode() noexcept {
    static const int mode = [] {
        const char* value = std::getenv("LICHII_OCCL_FLAG");
        if (value == nullptr) {
            return 0;
        }
        const int parsed = std::atoi(value);
        return parsed == On || parsed == Verify ? parsed : 0;
    }();
    return mode;
}

/// Read at device creation: whether to keep the buffer device address feature.
[[nodiscard]] inline bool WantedAtBoot() noexcept {
    return Mode() != Off;
}

/// Why a counted draw has no flag pipeline (census, logged with the flag lines).
enum class Census : u8 {
    Unknown,
    Flag,
    NotReady,
    ColourOn,
    RegsRefused,
    OffNotLean,
    Failed,
    Count,
};
inline constexpr const char* CensusNames[] = {"unknown",          "flag",
                                              "not ready",        "colour on",
                                              "alpha test/cover", "pixel program not lean",
                                              "failed"};
inline thread_local Census t_census{};

/// Whether a draw of this census class keeps its window's host query.
[[nodiscard]] inline bool Blocks(Census c) noexcept {
    return c != Census::Flag && c != Census::NotReady;
}

/// Why a pipeline's pixel program must stay for a draw that writes no colour.
enum class PipelineClass : u8 {
    Lean,        ///< the pixel program can change nothing: a flag variant may draw
    NoPixel,     ///< no pixel program
    Discards,    ///< demote / discard
    DepthOrMask, ///< writes depth or the sample mask
    Stores,      ///< storage, image or global writes, atomics
    Mesh,        ///< task/mesh or emulated mesh pipeline
    KeyState,    ///< the key's alpha test is not Always, or dual source blending
};

/// The draw's register facts the flag depends on.
struct RegsVerdict {
    bool counting{};
    bool colour_off{};
    bool refused{}; ///< alpha to coverage or a live alpha test
};

/// Colour off: no colour target with a format takes a write, read both ways the code maps slots
/// (slot i with mask i, and the render target rt_control.Map(i)).
[[nodiscard]] inline RegsVerdict ClassifyRegs(const Tegra::Engines::Maxwell3D::Regs& regs) noexcept {
    using Regs = Tegra::Engines::Maxwell3D::Regs;
    constexpr u32 Targets = Regs::NumRenderTargets;
    RegsVerdict verdict{};
    verdict.counting = regs.zpass_pixel_count_enable != 0;
    const auto mask_of = [&regs](u32 index) {
        return regs.color_mask[regs.color_mask_common ? 0 : index].raw & 0x1111U;
    };
    bool writes = false;
    for (u32 index = 0; index < Targets && !writes; ++index) {
        writes = regs.rt[index].format != Tegra::RenderTargetFormat::NONE && mask_of(index) != 0;
    }
    const u32 count = (std::min)(static_cast<u32>(regs.rt_control.count), Targets);
    for (u32 slot = 0; slot < count && !writes; ++slot) {
        const u32 target = regs.rt_control.Map(slot);
        writes = target < Targets && regs.rt[target].format != Tegra::RenderTargetFormat::NONE &&
                 mask_of(slot) != 0;
    }
    verdict.colour_off = !writes;
    const bool alpha_test = regs.alpha_test_enabled != 0 &&
                            regs.alpha_test_func != Regs::ComparisonOp::Always_GL &&
                            regs.alpha_test_func != Regs::ComparisonOp::Always_D3D;
    verdict.refused = alpha_test || regs.anti_alias_alpha_control.alpha_to_coverage != 0;
    return verdict;
}

struct Stats {
    std::atomic<u64> census[static_cast<size_t>(Census::Count)]{};
    std::atomic<u64> qslot_injectable{};
    std::atomic<u64> qslot_blocked{};
    std::atomic<u64> qslot_empty{};
    std::atomic<u64> flag_draws{};
    std::atomic<u64> other_counted{};
    std::atomic<u64> not_lean{};
    std::atomic<u64> refused_regs{};
    std::atomic<u64> not_ready{};
    std::atomic<u64> made{};
    std::atomic<u64> failed{};
    std::atomic<u64> no_slot{};
    std::atomic<u64> compared{};
    std::atomic<u64> agree{};
    std::atomic<u64> q0_f1{};
    std::atomic<u64> q1_f0{};
    std::atomic<u64> mixed{};
    std::atomic<u64> no_flag{};
    std::atomic<u64> reused{};
    std::atomic<u64> flag_slots{};
    std::atomic<u64> query_slots{};
    std::atomic<u64> disagree_total{};
    std::atomic<u64> colour_lean_pipelines{};
    std::atomic<s64> window_start{};
};
inline Stats g_stats;

inline void Add(std::atomic<u64>& counter, u64 amount = 1) noexcept {
    counter.fetch_add(amount, std::memory_order_relaxed);
}

inline void MaybeLog() {
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 start = g_stats.window_start.load(std::memory_order_relaxed);
    if (start == 0) {
        g_stats.window_start.compare_exchange_strong(start, now, std::memory_order_relaxed);
        return;
    }
    if (now - start < 10'000'000'000LL ||
        !g_stats.window_start.compare_exchange_strong(start, now, std::memory_order_relaxed)) {
        return;
    }
    const double s = static_cast<double>(now - start) / 1e9;
    const auto take = [s](std::atomic<u64>& c) {
        return static_cast<double>(c.exchange(0, std::memory_order_relaxed)) / s;
    };
    auto& g = g_stats;
    const double flag_draws = take(g.flag_draws), other = take(g.other_counted),
                 not_lean = take(g.not_lean), refused = take(g.refused_regs),
                 not_ready = take(g.not_ready), made = take(g.made), failed = take(g.failed),
                 no_slot = take(g.no_slot), compared = take(g.compared), agree = take(g.agree),
                 q0_f1 = take(g.q0_f1), q1_f0 = take(g.q1_f0), mixed = take(g.mixed),
                 no_flag = take(g.no_flag), reused = take(g.reused),
                 flag_slots = take(g.flag_slots), query_slots = take(g.query_slots);
    LOG_INFO(Render_Vulkan,
             "LICHII_OCCL_FLAG={} per second: counted draws {:.0f} with a flag pipeline, {:.0f} "
             "without (not lean {:.0f}, colour on or alpha {:.0f}, not ready {:.0f}); flag "
             "pipelines made {:.0f}, failed {:.0f}; flag draws with no open query {:.0f}; reports "
             "compared {:.0f}: agree {:.0f}, query 0 flag 1 {:.0f}, query 1 flag 0 {:.0f} (must "
             "be 0; {} since boot); mixed {:.0f}, no flag {:.0f}, bank reused {:.0f}; slots: "
             "{:.0f} flag (no host query), {:.0f} with a host query",
             Mode(), flag_draws, other, not_lean, refused, not_ready, made, failed, no_slot,
             compared, agree, q0_f1, q1_f0, g.disagree_total.load(std::memory_order_relaxed),
             mixed, no_flag, reused, flag_slots, query_slots);
    std::string census;
    for (size_t i = 0; i < static_cast<size_t>(Census::Count); ++i) {
        census += fmt::format("{}{} {:.0f}", i == 0 ? "" : ", ", CensusNames[i], take(g.census[i]));
    }
    g.colour_lean_pipelines.store(0, std::memory_order_relaxed);
    LOG_INFO(Render_Vulkan,
             "LICHII_OCCL_FLAG census per second: counted draws by class: {}; query slots "
             "closed: {:.0f} all flag, {:.0f} blocked, {:.0f} no draw marked",
             census, take(g.qslot_injectable), take(g.qslot_blocked), take(g.qslot_empty));
}

} // namespace VideoCommon::OcclFlag
