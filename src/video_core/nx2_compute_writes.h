// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <span>
#include <utility>

#include "common/common_types.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_writer_stats.h"

namespace VideoCommon::Nx2ComputeWrites {

static constexpr size_t MaxWrittenSsbos = 64;
static constexpr size_t MaxNullPointerSlots = 64;
static constexpr size_t TableSets = 2048;
static constexpr size_t TableWays = 2;

struct WrittenSsboSlot {
    u8 cbuf_index{};
    u16 cbuf_offset{};
    u32 indirect_offset{~0U};
    bool bindless_cbuf{}; ///< The word is a constant buffer descriptor: address and size
    Shader::StorageWriteExtent write_extent{};
};

struct NullPointerSlot {
    u8 cbuf_index{};
    u16 cbuf_offset{};
};

struct Schema {
    u64 address_space{};
    u64 code_addr{};
    u64 generation{};
    u64 device_addr{}; ///< Where the shader's code is, to forget it with the shader
    bool placeable{};
    Nx2WriterStats::Why why{}; ///< Why it isn't placeable
    u8 count{};
    u8 null_count{};
    std::array<WrittenSsboSlot, MaxWrittenSsbos> slots{};
    std::array<NullPointerSlot, MaxNullPointerSlots> null_slots{};
};

struct Slot {
    std::atomic<u32> seq{0};
    Schema data{};
};

struct Table {
    std::atomic<u64> generation{1};
    std::atomic<u64> epoch{1};      ///< Moves with every removal: pipelines publish again
    std::mutex write_mutex;         ///< Between Publish and the invalidations, never lookups
    std::array<std::array<Slot, TableWays>, TableSets> sets{};
};

[[nodiscard]] inline Table& GetTable() {
    static Table table;
    return table;
}

[[nodiscard]] inline u64 Generation() noexcept {
    return GetTable().generation.load(std::memory_order_acquire);
}

[[nodiscard]] inline u64 Epoch() noexcept {
    return GetTable().epoch.load(std::memory_order_acquire);
}

inline void InvalidateAll() noexcept {
    std::scoped_lock lock{GetTable().write_mutex};
    GetTable().generation.fetch_add(1, std::memory_order_release);
    GetTable().epoch.fetch_add(1, std::memory_order_release);
}

/// LICHII_KEEP_WRITES=1: removing a shader forgets that shader's writes, not every shader's. The
/// front then keeps placing the launches of the others instead of waiting for all of them.
[[nodiscard]] inline bool KeepOthers() noexcept {
    static const bool keep = [] {
        const char* const value = std::getenv("LICHII_KEEP_WRITES");
        return value != nullptr && value[0] == '1';
    }();
    return keep;
}

/// LICHII_PLACE_GLOBAL_STORES=1: place the shaders that store through addresses they compute. The
/// recompiler routes such a store to one of the storage buffers it marks written, and drops it when
/// none holds the address (EmitContext::DefineGlobalMemoryFunctions), so those buffers are all it
/// writes, as they are for the buffer cache.
[[nodiscard]] inline bool PlaceGlobalStores() noexcept {
    static const bool place = [] {
        const char* const value = std::getenv("LICHII_PLACE_GLOBAL_STORES");
        return value != nullptr && (value[0] == '1' || value[0] == '2');
    }();
    return place;
}

/// LICHII_PLACE_GLOBAL_STORES=2, to measure only: a buffer whose pointer can't be read yet is taken
/// as not overlapping any list. Not safe to play with.
[[nodiscard]] inline bool IgnoreUnreadPointers() noexcept {
    static const bool ignore = [] {
        const char* const value = std::getenv("LICHII_PLACE_GLOBAL_STORES");
        return value != nullptr && value[0] == '2';
    }();
    return ignore;
}

/// Forgets the shaders whose code starts in one of the ranges (device addresses).
inline void Invalidate(std::span<const std::pair<u64, u64>> ranges) noexcept {
    Table& table = GetTable();
    std::scoped_lock lock{table.write_mutex};
    table.epoch.fetch_add(1, std::memory_order_release);
    for (auto& set : table.sets) {
        for (Slot& slot : set) {
            if (slot.data.generation == 0 ||
                std::ranges::none_of(ranges, [&](const auto& range) {
                    return slot.data.device_addr >= range.first &&
                           slot.data.device_addr < range.second;
                })) {
                continue;
            }
            const u32 seq = slot.seq.load(std::memory_order_relaxed);
            slot.seq.store(seq + 1, std::memory_order_release);
            slot.data = {};
            slot.seq.store(seq + 2, std::memory_order_release);
        }
    }
}

[[nodiscard]] inline size_t SetIndex(u64 address_space, u64 code_addr) noexcept {
    const u64 h = (code_addr ^ (address_space * 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
    return static_cast<size_t>((h >> 32) & (TableSets - 1));
}

/// epoch: Epoch() before the caller found the pipeline. If a shader went away since, nothing is
/// published: the caller sees the newer epoch at its next launch and publishes then.
inline void Publish(u64 epoch, u64 address_space, u64 code_addr, u64 device_addr,
                    const Shader::Info& info,
                    std::span<const std::pair<u32, u32>> null_pointer_slots) noexcept {
    std::scoped_lock lock{GetTable().write_mutex};
    if (Epoch() != epoch) {
        return;
    }
    Schema schema{};
    schema.device_addr = device_addr;
    schema.address_space = address_space;
    schema.code_addr = code_addr;
    schema.generation = Generation();
    const bool global_store = info.stores_global_memory && !PlaceGlobalStores();
    bool ok = null_pointer_slots.size() <= MaxNullPointerSlots && !global_store &&
              std::ranges::none_of(info.image_buffer_descriptors,
                                   &Shader::ImageBufferDescriptor::is_written);
    if (ok) {
        for (const auto& [cbuf_index, cbuf_offset] : null_pointer_slots) {
            if (cbuf_index >= 8 || cbuf_offset > 0xffffU) {
                // Past what a launch binds: PipelineCache::StaleNullPointerSlot skips it too
                continue;
            }
            schema.null_slots[schema.null_count++] = NullPointerSlot{
                .cbuf_index = static_cast<u8>(cbuf_index),
                .cbuf_offset = static_cast<u16>(cbuf_offset),
            };
        }
    }
    if (ok) {
        for (const auto& desc : info.storage_buffers_descriptors) {
            if (!desc.is_written) {
                continue;
            }
            if (desc.count != 1 || desc.cbuf_index >= 8 || schema.count >= MaxWrittenSsbos) {
                ok = false;
                break;
            }
            schema.slots[schema.count++] = WrittenSsboSlot{
                .cbuf_index = static_cast<u8>(desc.cbuf_index),
                .cbuf_offset = static_cast<u16>(desc.cbuf_offset),
                .indirect_offset = desc.indirect_offset,
                .bindless_cbuf = desc.is_bindless_cbuf,
                .write_extent = desc.write_extent,
            };
        }
    }
    schema.placeable = ok;
    if (!ok) {
        using Why = Nx2WriterStats::Why;
        schema.why = global_store ? Why::GlobalStore
                     : std::ranges::any_of(info.image_buffer_descriptors,
                                           &Shader::ImageBufferDescriptor::is_written)
                         ? Why::ImageBuffer
                         : Why::Descriptors;
        if (Nx2WriterStats::Enabled()) {
            std::string buffers;
            for (const auto& desc : info.storage_buffers_descriptors) {
                buffers += fmt::format(" c{}[{:#x}]{}{}{}{}", desc.cbuf_index, desc.cbuf_offset,
                                       desc.count != 1 ? fmt::format("x{}", desc.count) : "",
                                       desc.is_written ? "w" : "",
                                       desc.is_bindless_cbuf ? "b" : "",
                                       desc.indirect_offset != ~0U
                                           ? fmt::format("+{:#x}", desc.indirect_offset)
                                           : "");
            }
            for (const auto& [cbuf_index, cbuf_offset] : null_pointer_slots) {
                buffers += fmt::format(" null c{}[{:#x}]", cbuf_index, cbuf_offset);
            }
            LOG_INFO(HW_GPU, "Shader {:#x} can't be placed ({}), {} null slots:{}", code_addr,
                     Nx2WriterStats::why_names[static_cast<size_t>(schema.why)],
                     null_pointer_slots.size(), buffers);
        }
    }

    auto& set = GetTable().sets[SetIndex(address_space, code_addr)];
    size_t target = 0;
    for (size_t w = 0; w < TableWays; ++w) {
        const Schema& cur = set[w].data;
        if (cur.generation != schema.generation ||
            (cur.address_space == address_space && cur.code_addr == code_addr)) {
            target = w;
            break;
        }
        target = (w + 1) % TableWays;
    }
    Slot& slot = set[target];
    const u32 seq = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(seq + 1, std::memory_order_release);
    slot.data = schema;
    slot.seq.store(seq + 2, std::memory_order_release);
}

/// Fills only what a launch needs (not the addresses and generation).
[[nodiscard]] inline bool Lookup(u64 address_space, u64 code_addr, Schema& out) noexcept {
    const u64 gen = Generation();
    const auto& set = GetTable().sets[SetIndex(address_space, code_addr)];
    for (size_t w = 0; w < TableWays; ++w) {
        const Slot& slot = set[w];
        const u32 seq0 = slot.seq.load(std::memory_order_acquire);
        if ((seq0 & 1U) != 0) {
            continue;
        }
        const Schema& data = slot.data;
        if (data.generation != gen || data.address_space != address_space ||
            data.code_addr != code_addr) {
            continue;
        }
        // Only the used slots: a schema holds up to 64 of each and most shaders a few
        out.placeable = data.placeable;
        out.why = data.why;
        out.count = data.count;
        out.null_count = data.null_count;
        std::copy_n(data.slots.begin(), (std::min<size_t>)(out.count, MaxWrittenSsbos),
                    out.slots.begin());
        std::copy_n(data.null_slots.begin(),
                    (std::min<size_t>)(out.null_count, MaxNullPointerSlots),
                    out.null_slots.begin());
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) == seq0) {
            return true;
        }
    }
    return false;
}

} // namespace VideoCommon::Nx2ComputeWrites
