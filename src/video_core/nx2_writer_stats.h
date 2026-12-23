// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

// LICHII_WRITER_STATS=1: every 10 s, which GPU work the split's front waited for before it read a
// command list. A writer whose destination the front can't tell makes every later list wait for
// it; this names the shader and the reason. Everything here runs on the front.

namespace VideoCommon::Nx2WriterStats {

enum class Why : u32 {
    None,
    Placed,       ///< Its destination is known and overlaps the list
    Evicted,      ///< Its destination was known, but the table of placed writers was full
    Other,        ///< Not a compute launch the front values (other engines, methods past the end)
    Unvalued,     ///< The front's QMD view could not value the launch
    ColdShader,   ///< No write schema for the shader yet
    GlobalStore,  ///< The shader stores through addresses it computes
    ImageBuffer,  ///< It writes an image buffer
    Descriptors,  ///< Too many or arrayed storage buffers, or null slots
    NullPointer,  ///< A pointer the pipeline took as null is not, or can't be read
    ConstantRead, ///< A constant buffer holding a descriptor is still being written
    Count,
};

inline constexpr const char* why_names[]{
    "none",         "placed",       "evicted",     "other work",  "launch not valued",
    "cold shader",  "global store", "image buffer", "descriptors", "null pointer",
    "constants not readable yet",
};
static_assert(std::size(why_names) == static_cast<size_t>(Why::Count));

struct Tag {
    Why why{Why::None};
    u64 code{}; ///< The shader's address, or the list's for a placed writer
    auto operator<=>(const Tag&) const = default;
};

/// Why the launch being valued could not be placed (set by the engine, read when it notes it).
inline Tag pending{};

[[nodiscard]] inline bool Enabled() {
    static const bool enabled = std::getenv("LICHII_WRITER_STATS") != nullptr;
    return enabled;
}

struct Entry {
    u64 noted{};
    u64 waits{};
    u64 ns{};
    u64 longest_ns{};
};

inline std::map<Tag, Entry> entries;

/// Times the shader cache removed shaders (any thread).
inline std::atomic<u64> removals{};

inline void Note(const Tag& tag) {
    if (Enabled()) {
        ++entries[tag].noted;
    }
}

inline void Waited(const Tag& tag, std::chrono::steady_clock::duration duration) {
    const auto ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
    auto& entry = entries[tag];
    ++entry.waits;
    entry.ns += ns;
    entry.longest_ns = (std::max)(entry.longest_ns, ns);
}

inline void MaybeReport() {
    if (!Enabled()) {
        return;
    }
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - last).count();
    if (seconds < 10.0) {
        return;
    }
    last = now;
    std::vector<std::pair<Tag, Entry>> rows{entries.begin(), entries.end()};
    entries.clear();
    std::ranges::sort(rows, [](const auto& a, const auto& b) {
        return a.second.ns != b.second.ns ? a.second.ns > b.second.ns
                                          : a.second.noted > b.second.noted;
    });
    std::string line;
    for (size_t i = 0; i < (std::min<size_t>)(rows.size(), 14); ++i) {
        const auto& [tag, entry] = rows[i];
        line += fmt::format(" | {} {:#x}: {:.1f} ms/s in {:.1f} waits/s, longest {:.2f} ms, "
                            "noted {:.0f}/s",
                            why_names[static_cast<size_t>(tag.why)], tag.code,
                            static_cast<double>(entry.ns) / 1e6 / seconds,
                            static_cast<double>(entry.waits) / seconds,
                            static_cast<double>(entry.longest_ns) / 1e6,
                            static_cast<double>(entry.noted) / seconds);
    }
    LOG_INFO(HW_GPU, "List waits by writer over {:.1f} s, shaders removed {} times:{}", seconds,
             removals.exchange(0, std::memory_order_relaxed), line);
}

} // namespace VideoCommon::Nx2WriterStats
