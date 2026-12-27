// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/page_table.h"
#include "common/scope_exit.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/device_memory.h"
#include "core/file_sys/program_metadata.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "core/memory/page_tracker.h"
#include "core/memory/page_tracker_state.h"
#include "tests/core/system_test_context.h"

namespace {

using Core::Memory::PageClaim;
using Core::Memory::PageTrackerState;
using Runs = std::vector<std::pair<u64, u64>>;

class FakeSink final : public Core::Memory::PageClaimSink {
public:
    void ApplyClaim(u64 page_begin, u64 page_end, PageClaim claim) override {
        ++applies;
        for (u64 page = page_begin; page != page_end; ++page) {
            claims[page] = claim;
        }
    }
    bool DeviceCached(u64 page) const override {
        return device.contains(page);
    }
    bool Cached(u64 page) const {
        const auto it = claims.find(page);
        return it != claims.end() && it->second.Cached();
    }

    std::map<u64, PageClaim> claims;
    std::set<u64> device;
    size_t applies{};
};

Runs Collect(PageTrackerState& state, u64 id, u64 begin = 0, u64 end = ~u64{0} >> 12) {
    Runs runs;
    state.CollectDirty(id, begin, end, runs);
    return runs;
}

}

TEST_CASE("PageTracker: armed pages trap the first write, then run free until collected",
          "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 id = state.Register(100, 108, true);
    REQUIRE(id != 0);
    for (u64 page = 100; page != 108; ++page) {
        CHECK(sink.claims[page] == PageClaim{.write = true});
    }
    CHECK(Collect(state, id).empty());
    CHECK_FALSE(state.AnyDirty(id, 100, 108));

    CHECK_FALSE(state.OnWrite(103, 104));
    CHECK_FALSE(sink.Cached(103));
    CHECK(state.AnyDirty(id, 100, 108));
    CHECK(state.AnyDirty(id, 103, 104));
    CHECK_FALSE(state.AnyDirty(id, 104, 108));
    const size_t applies = sink.applies;
    CHECK_FALSE(state.OnWrite(103, 104));
    CHECK(sink.applies == applies);

    state.OnWrite(104, 106);
    state.OnWrite(107, 108);
    CHECK(Collect(state, id) == Runs{{103, 106}, {107, 108}});
    for (u64 page = 100; page != 108; ++page) {
        CHECK(sink.Cached(page));
    }
    CHECK(Collect(state, id).empty());
}

TEST_CASE("PageTracker: overlap queries keep owner order as registrations change",
          "[core][page_tracker]") {
    struct Range {
        u64 begin;
        u64 end;
        u64 owner;
    };
    FakeSink sink;
    PageTrackerState state{sink};
    std::vector<Range> ranges;
    std::vector<PageTrackerState::AccessHit> hits;
    const auto add = [&](u64 begin, u64 end) {
        const auto owner = state.Register(begin, end, false);
        REQUIRE(owner != 0);
        state.ArmAccess(owner, begin, end);
        ranges.push_back({begin, end, owner});
    };
    const auto check = [&](u64 begin, u64 end) {
        std::vector<Range> expected;
        for (const auto& range : ranges) {
            if (range.begin < end && range.end > begin) {
                expected.push_back(range);
            }
        }
        std::sort(expected.begin(), expected.end(), [](const Range& a, const Range& b) {
            return std::pair{a.begin, a.owner} > std::pair{b.begin, b.owner};
        });
        hits.clear();
        state.CollectAccessHits(begin, end, hits);
        REQUIRE(hits.size() == expected.size());
        for (size_t i = 0; i < hits.size(); ++i) {
            CHECK(hits[i].owner == expected[i].owner);
            CHECK(hits[i].page_begin == (std::max)(begin, expected[i].begin));
            CHECK(hits[i].page_end == (std::min)(end, expected[i].end));
        }
    };

    add(1, 2048);
    for (u64 page = 32; page < 1024; page += 16) {
        add(page, page + 1);
    }
    for (size_t i = 0; i < 20; ++i) {
        add(256, 258);
    }
    check(255, 256);
    check(256, 257);
    check(258, 259);
    check(2032, 2048);
    check(2048, 2049);
    state.Unregister(ranges.front().owner);
    ranges.erase(ranges.begin());
    check(2032, 2048);
    check(256, 257);

    std::mt19937 rng{20261206};
    for (size_t step = 0; step < 256; ++step) {
        if (step % 3 != 0) {
            const u64 begin = (rng() % 160) * 8;
            add(begin, begin + 1 + rng() % 24);
        } else {
            const size_t index = rng() % ranges.size();
            state.Unregister(ranges[index].owner);
            ranges.erase(ranges.begin() + index);
        }
        const u64 query = rng() % 1280;
        check(query, query + 1 + rng() % 96);
    }
}

TEST_CASE("PageTracker: pending owner mask follows writes, remaps and removal",
          "[core][page_tracker][mirror-prefetch]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 left = state.Register(100, 102, true);
    const u64 right = state.Register(100, 103, true);
    const u64 other = state.Register(200, 201, false);
    auto group = std::make_shared<std::atomic<u64>>(0);
    auto separate = std::make_shared<std::atomic<u64>>(0);
    REQUIRE(state.WatchWriteMask(left, group, 1));
    REQUIRE(state.WatchWriteMask(right, group, 2));
    REQUIRE(state.WatchWriteMask(other, separate, 1));
    CHECK_FALSE(state.WatchWriteMask(left, separate, 1));
    CHECK_FALSE(state.WatchWriteMask(left, group, 2));
    CHECK_FALSE(state.WatchWriteMask(left, group, 3));

    state.OnWrite(100, 101);
    CHECK(group->exchange(0) == 3);
    CHECK(separate->load() == 0);
    state.OnWrite(100, 101);
    CHECK(group->load() == 0);
    CHECK(Collect(state, left) == Runs{{100, 101}});
    CHECK(Collect(state, right) == Runs{{100, 101}});
    state.OnRemap(100, 101, false);
    CHECK(group->exchange(0) == 3);
    CHECK(state.WriteEpoch(left)->load() == 2);
    CHECK(state.WriteEpoch(right)->load() == 2);

    state.OnWrite(200, 201);
    CHECK(separate->load() == 0);
    state.Arm(other, 200, 201);
    state.OnWrite(200, 201);
    CHECK(separate->load() == 1);

    state.Unregister(left);
    state.OnRemap(101, 102, true);
    CHECK(group->load() == 2);
    const std::weak_ptr removed_group{group};
    group.reset();
    CHECK_FALSE(removed_group.expired());
    state.Unregister(right);
    CHECK(removed_group.expired());
    CHECK_FALSE(state.WatchWriteMask(right, separate, 1));
}

TEST_CASE("PageTracker: PeekDirty and CollectDirtyAndDisarm avoid Protection changes",
          "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 id = state.Register(10, 18, false);
    const std::shared_ptr<const std::atomic<u64>> epoch = state.WriteEpoch(id);
    REQUIRE(id != 0);
    REQUIRE(epoch != nullptr);

    state.Arm(id, 12, 16);
    const size_t after_arm_applies = sink.applies;
    state.OnWrite(13, 15);
    const size_t after_write_applies = sink.applies;
    const u64 after_write_epoch = epoch->load();

    Runs peek;
    state.PeekDirty(id, 10, 18, peek);
    CHECK(peek == Runs{{13, 15}});
    CHECK(state.AnyDirty(id, 13, 15));
    CHECK(sink.applies == after_write_applies);
    Runs peek2;
    state.PeekDirty(id, 10, 18, peek2);
    CHECK(peek2 == Runs{{13, 15}});

    Runs disarmed_runs;
    state.CollectDirtyAndDisarm(id, 10, 18, disarmed_runs);
    CHECK(disarmed_runs == Runs{{13, 15}});
    CHECK_FALSE(state.AnyDirty(id, 10, 18));
    CHECK(sink.applies == after_write_applies);

    state.OnWrite(13, 15);
    CHECK(epoch->load() == after_write_epoch);
    CHECK_FALSE(state.AnyDirty(id, 13, 15));
    state.OnWrite(12, 13);
    CHECK(epoch->load() == after_write_epoch + 1);

    state.Arm(id, 13, 15);
    CHECK(sink.applies > after_arm_applies);
    state.OnWrite(14, 15);
    peek.clear();
    state.PeekDirty(id, 10, 18, peek);
    CHECK(peek == Runs{{12, 13}, {14, 15}});
}

TEST_CASE("PageTracker: a collect of a sub-range leaves the rest dirty", "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 id = state.Register(0, 200, true);
    state.OnWrite(10, 11);
    state.OnWrite(63, 66);
    state.OnWrite(150, 151);
    CHECK(Collect(state, id, 60, 140) == Runs{{63, 66}});
    CHECK(state.AnyDirty(id, 0, 60));
    CHECK(state.AnyDirty(id, 140, 200));
    CHECK_FALSE(state.AnyDirty(id, 60, 140));
    CHECK(Collect(state, id) == Runs{{10, 11}, {150, 151}});
}

TEST_CASE("PageTracker: the write epoch grows with each page that turns dirty, nothing else",
          "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 id = state.Register(0, 64, false);
    const std::shared_ptr<const std::atomic<u64>> epoch = state.WriteEpoch(id);
    REQUIRE(epoch != nullptr);
    CHECK(state.WriteEpoch(id + 100) == nullptr);
    const u64 start = epoch->load();

    state.OnWrite(0, 4);
    CHECK(epoch->load() == start);
    state.Arm(id, 0, 16);
    CHECK(epoch->load() == start);

    state.OnWrite(3, 4);
    const u64 after_write = epoch->load();
    CHECK(after_write != start);
    state.OnWrite(3, 4);
    CHECK(epoch->load() == after_write);

    const u64 before_collect = epoch->load();
    CHECK(Collect(state, id) == Runs{{3, 4}});
    CHECK(epoch->load() == before_collect);
    CHECK_FALSE(state.AnyDirty(id, 0, 64));

    const u64 other = state.Register(32, 40, true);
    state.OnWrite(35, 36);
    CHECK(epoch->load() == before_collect);
    CHECK(state.WriteEpoch(other)->load() != 0);
    state.OnWrite(5, 6);
    CHECK(epoch->load() != before_collect);

    Collect(state, id);
    const u64 settled = epoch->load();
    state.OnRemap(0, 4, true);
    CHECK(epoch->load() != settled);
    CHECK(state.AnyDirty(id, 0, 4));
}

TEST_CASE("PageTracker: unarmed pages neither trap nor count until armed",
          "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 id = state.Register(0, 16, false);
    CHECK(sink.claims.empty());
    CHECK_FALSE(state.OnWrite(2, 3));
    CHECK(Collect(state, id).empty());

    state.Arm(id, 4, 8);
    CHECK(sink.claims[4] == PageClaim{.write = true});
    CHECK_FALSE(sink.Cached(2));
    state.OnWrite(0, 16);
    CHECK(Collect(state, id) == Runs{{4, 8}});

    state.OnWrite(5, 6);
    state.Arm(id, 5, 6);
    CHECK(Collect(state, id).empty());
    CHECK(sink.Cached(5));
}

TEST_CASE("PageTracker: the device memory manager's caching survives the tracker",
          "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    sink.device.insert(3);
    const u64 id = state.Register(0, 8, true);
    CHECK(sink.claims[3] == PageClaim{.device = true, .write = true});

    CHECK(state.OnWrite(3, 4));
    CHECK(sink.claims[3] == PageClaim{.device = true});
    CHECK_FALSE(state.OnWrite(4, 5));

    state.SetDeviceCached(5, 6, true);
    state.SetDeviceCached(5, 6, false);
    CHECK(sink.claims[5] == PageClaim{.write = true});

    const size_t applies = sink.applies;
    state.SetDeviceCached(100, 200, true);
    CHECK(sink.applies == applies + 1);
    CHECK(sink.claims[150] == PageClaim{.device = true});

    state.SetDeviceCached(6, 12, true);
    CHECK(sink.claims[6] == PageClaim{.device = true, .write = true});
    CHECK(sink.claims[10] == PageClaim{.device = true});

    state.Unregister(id);
    CHECK(state.Empty());
    CHECK(sink.claims[3] == PageClaim{.device = true});
    CHECK(sink.claims[6] == PageClaim{.device = true});
    CHECK_FALSE(sink.Cached(0));
    CHECK_FALSE(sink.Cached(4));
}

TEST_CASE("PageTracker: overlapping owners collect independently", "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 a = state.Register(0, 10, true);
    const u64 b = state.Register(5, 15, true);
    state.OnWrite(7, 8);
    CHECK_FALSE(sink.Cached(7));
    CHECK(Collect(state, a) == Runs{{7, 8}});
    CHECK(sink.Cached(7));
    state.OnWrite(7, 8);
    CHECK(Collect(state, b) == Runs{{7, 8}});
    CHECK(Collect(state, a) == Runs{{7, 8}});
    state.Unregister(a);
    CHECK(sink.Cached(7));
    CHECK_FALSE(sink.Cached(2));
    state.Unregister(b);
    CHECK_FALSE(sink.Cached(7));
}

TEST_CASE("PageTracker: owner IDs survive insertions and retire with their claims",
          "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 tracked = state.Register(1000, 1010, true);
    const u64 overlapping = state.Register(1005, 1015, false);
    const auto epoch = state.WriteEpoch(tracked);
    REQUIRE(epoch);
    state.ArmAccess(tracked, 1007, 1008);
    std::vector<PageTrackerState::AccessHit> in_flight;
    state.CollectAccessHits(1007, 1008, in_flight);
    REQUIRE(in_flight.size() == 1);

    std::array<u64, 512> other_ids{};
    for (size_t i = 0; i < other_ids.size(); ++i) {
        const u64 page = i % 2 == 0 ? i : 2000 + i;
        other_ids[i] = state.Register(page, page + 1, false);
    }
    state.OnWrite(1006, 1007);
    CHECK(state.WriteEpoch(tracked) == epoch);
    CHECK(state.AnyDirty(tracked, 1006, 1007));
    CHECK_FALSE(state.AnyDirty(overlapping, 1006, 1007));
    CHECK(Collect(state, tracked) == Runs{{1006, 1007}});
    state.Unregister(tracked);
    CHECK_FALSE(state.WriteEpoch(tracked));
    CHECK_FALSE(state.AnyDirty(tracked, 1006, 1007));

    const u64 replacement = state.Register(1000, 1010, true);
    REQUIRE(replacement != tracked);
    state.ArmAccess(replacement, 1007, 1008);
    state.FinishAccess(in_flight);
    CHECK(state.AccessArmed(1007));
    state.DisarmAccess(replacement, 1007, 1008);
    state.Unregister(overlapping);
    state.Unregister(replacement);
    CHECK_FALSE(sink.Cached(1007));
    for (const u64 id : other_ids) {
        state.Unregister(id);
    }
    CHECK(state.Empty());
    CHECK_FALSE(state.HasAccessTraps());
}

TEST_CASE("PageTracker: access traps call back once and survive a re-arm during the callback",
          "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 id = state.Register(0, 8, false);
    std::vector<std::pair<u64, u64>> calls;
    state.SetAccessCallback(id, [&](u64 va, u64 size) { calls.emplace_back(va, size); });
    CHECK_FALSE(state.HasAccessTraps());
    state.ArmAccess(id, 2, 5);
    CHECK(state.HasAccessTraps());
    CHECK(sink.claims[2] == PageClaim{.access = true});
    CHECK(state.AccessArmed(4));
    CHECK_FALSE(state.AccessArmed(5));

    std::vector<PageTrackerState::AccessHit> hits;
    CHECK_FALSE(state.CollectAccessHits(3, 6, hits));
    REQUIRE(hits.size() == 1);
    CHECK(hits[0].page_begin == 3);
    CHECK(hits[0].page_end == 5);
    REQUIRE(hits[0].callback);
    (*hits[0].callback)(hits[0].page_begin << 12, (hits[0].page_end - hits[0].page_begin) << 12);
    state.ArmAccess(id, 4, 5);
    state.FinishAccess(hits);
    CHECK(calls == std::vector<std::pair<u64, u64>>{{3 << 12, 2 << 12}});
    CHECK_FALSE(state.AccessArmed(3));
    CHECK_FALSE(sink.Cached(3));
    CHECK(state.AccessArmed(4));
    CHECK(state.AccessArmed(2));

    state.DisarmAccess(id, 0, 8);
    CHECK_FALSE(state.HasAccessTraps());
    CHECK_FALSE(sink.Cached(2));
    CHECK_FALSE(sink.Cached(4));

    state.ArmAccess(id, 0, 8);
    state.Unregister(id);
    CHECK_FALSE(state.HasAccessTraps());
    CHECK(calls.size() == 1);
}

TEST_CASE("PageTracker: access traps and device claims share an overlap", "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 a = state.Register(1, 4, true);
    const u64 b = state.Register(3, 5, true);
    state.ArmAccess(a, 2, 4);
    state.SetDeviceCached(3, 4, true);
    std::vector<PageTrackerState::AccessHit> hits;
    CHECK_FALSE(state.CollectAccessHits(2, 3, hits));
    REQUIRE(hits.size() == 1);
    CHECK(hits.front().owner == a);
    hits.clear();
    CHECK(state.CollectAccessHits(3, 4, hits));
    REQUIRE(hits.size() == 1);
    CHECK(hits.front().owner == a);
    hits.clear();
    CHECK_FALSE(state.CollectAccessHits(4, 5, hits));
    CHECK(state.CollectAccessHits(5, 6, hits));
    CHECK(hits.empty());
    state.Unregister(a);
    CHECK(state.CollectAccessHits(3, 4, hits));
    CHECK(hits.empty());
    state.Unregister(b);
}

TEST_CASE("PageTracker: repeated reads respect changing claims", "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    std::vector<PageTrackerState::AccessHit> hits;
    const u64 a = state.Register(0, 2, true);
    CHECK_FALSE(state.CanSkipAccess(0));
    CHECK_FALSE(state.CollectAccessHits(0, 1, hits));
    CHECK(state.CanSkipAccess(0));
    CHECK_FALSE(state.CanSkipAccess(512));
    CHECK_FALSE(state.CanSkipAccess(1));

    const u64 b = state.Register(0, 1, false);
    state.ArmAccess(b, 0, 1);
    CHECK_FALSE(state.CanSkipAccess(0));
    CHECK_FALSE(state.CollectAccessHits(0, 1, hits));
    REQUIRE(hits.size() == 1);
    CHECK_FALSE(state.CanSkipAccess(0));
    state.FinishAccess(hits);
    hits.clear();
    CHECK_FALSE(state.CollectAccessHits(0, 1, hits));
    CHECK(state.CanSkipAccess(0));

    state.SetDeviceCached(0, 4, true);
    CHECK_FALSE(state.CanSkipAccess(0));
    CHECK(state.CollectAccessHits(0, 1, hits));
    CHECK_FALSE(state.CanSkipAccess(0));
    state.SetDeviceCached(0, 4, false);
    CHECK_FALSE(state.CollectAccessHits(0, 1, hits));
    CHECK(state.CanSkipAccess(0));
    state.OnRemap(0, 1, false);
    CHECK_FALSE(state.CanSkipAccess(0));
    state.OnRemap(0, 1, true);

    state.Unregister(b);
    CHECK_FALSE(state.CollectAccessHits(0, 1, hits));
    CHECK(state.CanSkipAccess(0));
    state.Unregister(a);
    CHECK_FALSE(state.CanSkipAccess(0));
    CHECK(state.CollectAccessHits(0, 1, hits));
    CHECK_FALSE(state.CanSkipAccess(0));
}

TEST_CASE("PageTracker: a guest remap makes tracked pages dirty", "[core][page_tracker]") {
    FakeSink sink;
    PageTrackerState state{sink};
    const u64 id = state.Register(0, 8, true);
    state.SetDeviceCached(1, 2, true);
    state.OnRemap(0, 4, false);
    state.OnRemap(0, 4, true);
    CHECK(Collect(state, id) == Runs{{0, 4}});
    CHECK(sink.claims[1] == PageClaim{.write = true});
    CHECK(state.NeedsDevicePath(8, 9));
    CHECK_FALSE(state.NeedsDevicePath(0, 8));
}

namespace {

constexpr u64 RIG_BASE = 0x40000000;

template <typename Body>
void WithProcessMemory(size_t pages, Body&& body, bool enable_tracker = true) {
    ScopedSystemTestContext environment;
    Core::System system;
    system.Initialize();
    Kernel::KProcess process{system.Kernel()};
    SCOPE_EXIT { system.Kernel().UnregisterKernelObject(&process); };
    auto& table = process.GetPageTable().GetImpl();
    table.Resize(32, Core::Memory::LICHII_PAGEBITS);
    auto& memory = process.GetMemory();
    memory.SetCurrentPageTable(process);
    if (enable_tracker) {
        memory.EnablePageTracker();
    }
    const size_t bytes = pages * Core::Memory::LICHII_PAGESIZE;
    memory.MapMemoryRegion(table, RIG_BASE, bytes, Core::DramMemoryMap::Base + 0x30000,
                           Common::MemoryPermission::ReadWrite, false);
    SCOPE_EXIT { memory.UnmapRegion(table, RIG_BASE, bytes, false); };
    body(memory, table, memory.GetPointerSilent(RIG_BASE));
}

Common::PageType TypeOf(const Common::PageTable& table, u64 va) {
    return table.entries[va >> Core::Memory::LICHII_PAGEBITS].Type();
}

constexpr u64 PAGE = Core::Memory::LICHII_PAGESIZE;

}

TEST_CASE("PageTracker: PeekDirty and CollectDirtyAndDisarm with process memory",
          "[core][page_tracker]") {
    WithProcessMemory(4, [](Core::Memory::Memory& memory, Common::PageTable&, u8*) {
        auto& tracker = memory.PageTracker();
        const u64 tid = tracker.Register(RIG_BASE, 4 * PAGE, true);
        SCOPE_EXIT {
            tracker.Unregister(tid);
        };
        memory.Write32(RIG_BASE + PAGE, 0x1234);
        Runs runs;
        tracker.PeekDirty(tid, RIG_BASE, 4 * PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE + PAGE, RIG_BASE + 2 * PAGE}});
        runs.clear();
        tracker.CollectDirtyAndDisarm(tid, RIG_BASE, 4 * PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE + PAGE, RIG_BASE + 2 * PAGE}});
        memory.Write32(RIG_BASE + PAGE, 0x5678);
        runs.clear();
        tracker.PeekDirty(tid, RIG_BASE, 4 * PAGE, runs);
        CHECK(runs.empty());
    });
}

TEST_CASE("PageTracker: off unless enabled, and then memory behaves as without it",
          "[core][page_tracker]") {
    WithProcessMemory(
        2,
        [](Core::Memory::Memory& memory, Common::PageTable& table, u8* host) {
            auto& tracker = memory.PageTracker();
            CHECK(tracker.Register(RIG_BASE, 2 * PAGE) == 0);
            CHECK(TypeOf(table, RIG_BASE) == Common::PageType::Memory);
            memory.Write32(RIG_BASE, 7);
            REQUIRE(memory.WriteBlockUnsafe(RIG_BASE + PAGE, "abcd", 4));
            memory.NotifyHostWrite(RIG_BASE, 2 * PAGE);
            CHECK(host[0] == 7);
            CHECK(std::memcmp(host + PAGE, "abcd", 4) == 0);
            CHECK(TypeOf(table, RIG_BASE) == Common::PageType::Memory);
            CHECK(TypeOf(table, RIG_BASE + PAGE) == Common::PageType::Memory);
        },
        false);
}

TEST_CASE("PageTracker: guest writes through Memory are tracked, raw host writes are not",
          "[core][page_tracker]") {
    WithProcessMemory(8, [](Core::Memory::Memory& memory, Common::PageTable& table, u8* host) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE, 8 * PAGE);
        REQUIRE(id != 0);
        SCOPE_EXIT {
            tracker.Unregister(id);
        };
        CHECK(TypeOf(table, RIG_BASE) == Common::PageType::RasterizerCachedMemory);
        Runs runs;

        std::memset(host + 2 * PAGE, 0x11, 16);
        REQUIRE(memory.WriteBlockUntracked(RIG_BASE + 3 * PAGE, "abcd", 4));
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs.empty());

        memory.Write32(RIG_BASE + PAGE + 12, 0xdeadbeef);
        CHECK(host[PAGE + 12] == 0xef);
        CHECK(TypeOf(table, RIG_BASE + PAGE) == Common::PageType::Memory);
        CHECK(TypeOf(table, RIG_BASE) == Common::PageType::RasterizerCachedMemory);
        REQUIRE(memory.WriteBlock(RIG_BASE + 4 * PAGE - 2, "wxyz", 4));
        REQUIRE(memory.ZeroBlock(RIG_BASE + 6 * PAGE, 8));
        CHECK(tracker.AnyDirty(id, RIG_BASE + PAGE, 1));
        CHECK_FALSE(tracker.AnyDirty(id, RIG_BASE + 2 * PAGE, PAGE));
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE + PAGE, RIG_BASE + 2 * PAGE},
                           {RIG_BASE + 3 * PAGE, RIG_BASE + 5 * PAGE},
                           {RIG_BASE + 6 * PAGE, RIG_BASE + 7 * PAGE}});
        CHECK(TypeOf(table, RIG_BASE + PAGE) == Common::PageType::RasterizerCachedMemory);

        runs.clear();
        CHECK(memory.WriteExclusive32(RIG_BASE + 7 * PAGE, 5, 0));
        REQUIRE(memory.StoreDataCache(RIG_BASE + 5 * PAGE, 64).IsSuccess());
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE + 5 * PAGE, RIG_BASE + 6 * PAGE},
                           {RIG_BASE + 7 * PAGE, RIG_BASE + 8 * PAGE}});

        runs.clear();
        CHECK(memory.Read32(RIG_BASE + PAGE + 12) == 0xdeadbeef);
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs.empty());
    });
}

TEST_CASE("PageTracker: a host writer's WriteBlockUnsafe and NotifyHostWrite are seen",
          "[core][page_tracker]") {
    WithProcessMemory(9, [](Core::Memory::Memory& memory, Common::PageTable& table, u8* host) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE, 8 * PAGE);
        REQUIRE(id != 0);
        SCOPE_EXIT {
            tracker.Unregister(id);
        };
        Runs runs;

        REQUIRE(memory.WriteBlockUnsafe(RIG_BASE + 2 * PAGE + 8, "abcd", 4));
        CHECK(std::memcmp(host + 2 * PAGE + 8, "abcd", 4) == 0);
        CHECK(TypeOf(table, RIG_BASE + 2 * PAGE) == Common::PageType::Memory);
        REQUIRE(memory.WriteBlockUnsafe(RIG_BASE + 5 * PAGE - 2, "wxyz", 4));
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE + 2 * PAGE, RIG_BASE + 3 * PAGE},
                           {RIG_BASE + 4 * PAGE, RIG_BASE + 6 * PAGE}});

        runs.clear();
        REQUIRE(memory.WriteBlockUntracked(RIG_BASE + 3 * PAGE, "abcd", 4));
        CHECK(std::memcmp(host + 3 * PAGE, "abcd", 4) == 0);
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs.empty());

        std::memset(host + 6 * PAGE + 100, 0x77, PAGE);
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs.empty());
        memory.NotifyHostWrite(RIG_BASE + 6 * PAGE + 100, PAGE);
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE + 6 * PAGE, RIG_BASE + 8 * PAGE}});

        runs.clear();
        memory.NotifyHostWrite(RIG_BASE, 0);
        memory.NotifyHostWrite(RIG_BASE + 8 * PAGE, PAGE);
        CHECK(TypeOf(table, RIG_BASE + 8 * PAGE) == Common::PageType::Memory);
        tracker.CollectDirty(id, RIG_BASE, 8 * PAGE, runs);
        CHECK(runs.empty());
    });
}

TEST_CASE("PageTracker: a host service's write lands after the access trap's write-back, the HLE's "
          "own write-back does not call it",
          "[core][page_tracker]") {
    WithProcessMemory(2, [](Core::Memory::Memory& memory, Common::PageTable&, u8* host) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE, 2 * PAGE, false);
        SCOPE_EXIT {
            tracker.Unregister(id);
        };
        int calls = 0;
        tracker.SetAccessCallback(id, [&](u64, u64) {
            ++calls;
            std::memcpy(host, "wxyz", 4);
        });

        tracker.ArmAccessTrap(id, RIG_BASE, PAGE);
        REQUIRE(memory.WriteBlockUntracked(RIG_BASE, "abcd", 4));
        CHECK(calls == 0);
        CHECK(std::memcmp(host, "abcd", 4) == 0);
        REQUIRE(memory.WriteBlockUnsafe(RIG_BASE, "efgh", 4));
        CHECK(calls == 1);
        CHECK(std::memcmp(host, "efgh", 4) == 0);
    });
}

TEST_CASE("PageTracker: unregistering restores the plain page types", "[core][page_tracker]") {
    WithProcessMemory(4, [](Core::Memory::Memory& memory, Common::PageTable& table, u8* host) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE + 1, 2 * PAGE);
        CHECK(TypeOf(table, RIG_BASE + 2 * PAGE) == Common::PageType::RasterizerCachedMemory);
        CHECK(TypeOf(table, RIG_BASE + 3 * PAGE) == Common::PageType::Memory);
        tracker.Unregister(id);
        for (u64 page = 0; page < 4; ++page) {
            CHECK(TypeOf(table, RIG_BASE + page * PAGE) == Common::PageType::Memory);
        }
        memory.Write32(RIG_BASE, 7);
        CHECK(host[0] == 7);
        CHECK(tracker.Register(0, 0) == 0);
    });
}

TEST_CASE("PageTracker: kernel copies resolve a pending write-back before storing guest bytes",
          "[core][page_tracker]") {
    ScopedSystemTestContext environment;
    Core::System system;
    REQUIRE(system.Initialize());
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    REQUIRE(kernel.Initialize().IsSuccess());
    SCOPE_EXIT {
        system.CoreTiming().ClearPendingEvents();
        kernel.Shutdown();
        kernel.SetCurrentEmuThread(nullptr);
        kernel.UnregisterKernelObject(&bootstrap);
    };
    auto* process = Kernel::KProcess::Create(kernel);
    REQUIRE(process);
    REQUIRE(process->LoadFromMetadata(kernel, FileSys::ProgramMetadata::GetDefault(), PAGE, {}, 0)
                .IsSuccess());
    Kernel::KProcess::Register(kernel, process);
    SCOPE_EXIT { process->Close(kernel); };
    auto& table = process->GetPageTable();
    Kernel::KProcessAddress heap{};
    REQUIRE(table.SetMaxHeapSize(PAGE).IsSuccess());
    REQUIRE(table.SetHeapSize(&heap, PAGE).IsSuccess());
    auto& memory = process->GetMemory();
    memory.EnablePageTracker();
    auto& tracker = memory.PageTracker();
    const u64 address = GetInteger(heap);
    const u64 id = tracker.Register(address, PAGE);
    REQUIRE(id != 0);
    SCOPE_EXIT { tracker.Unregister(id); };
    int calls = 0;
    tracker.SetAccessCallback(id, [&](u64, u64) {
        ++calls;
        REQUIRE(memory.WriteBlockUntracked(address, "abcdefgh", 8));
    });
    tracker.ArmAccessTrap(id, address, PAGE);
    char data[] = "1234";
    REQUIRE(table.CopyMemoryFromKernelToLinear(
                     heap, 4, Kernel::KMemoryState::None, Kernel::KMemoryState::None,
                     Kernel::KMemoryPermission::UserReadWrite, Kernel::KMemoryAttribute::None,
                     Kernel::KMemoryAttribute::None, data)
                .IsSuccess());
    CHECK(calls == 1);
    CHECK(tracker.AnyDirty(id, address, PAGE));
    char result[8]{};
    REQUIRE(memory.ReadBlock(address, result, sizeof(result)));
    CHECK(std::memcmp(result, "1234efgh", sizeof(result)) == 0);
    CHECK(calls == 1);
}

TEST_CASE("PageTracker: an access trap calls back before the guest's read or write lands",
          "[core][page_tracker]") {
    WithProcessMemory(4, [](Core::Memory::Memory& memory, Common::PageTable& table, u8* host) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE, 4 * PAGE, false);
        SCOPE_EXIT {
            tracker.Unregister(id);
        };
        std::vector<std::pair<u64, u64>> calls;
        tracker.SetAccessCallback(id, [&](u64 va, u64 size) {
            calls.emplace_back(va, size);
            const u32 gpu_value = 0x600d;
            std::memcpy(host + (va - RIG_BASE), &gpu_value, sizeof(gpu_value));
            std::memcpy(host + (va - RIG_BASE) + 4, &gpu_value, sizeof(gpu_value));
        });
        tracker.ArmAccessTrap(id, RIG_BASE, 2 * PAGE);
        CHECK(TypeOf(table, RIG_BASE) == Common::PageType::RasterizerCachedMemory);
        CHECK(TypeOf(table, RIG_BASE + 2 * PAGE) == Common::PageType::Memory);

        CHECK(memory.Read32(RIG_BASE) == 0x600d);
        CHECK(calls == std::vector<std::pair<u64, u64>>{{RIG_BASE, PAGE}});
        CHECK(memory.Read32(RIG_BASE) == 0x600d);
        CHECK(calls.size() == 1);
        CHECK(TypeOf(table, RIG_BASE) == Common::PageType::Memory);

        memory.Write32(RIG_BASE + PAGE, 0xc0de);
        REQUIRE(calls.size() == 2);
        CHECK(calls[1] == std::pair<u64, u64>{RIG_BASE + PAGE, PAGE});
        CHECK(memory.Read32(RIG_BASE + PAGE) == 0xc0de);
        CHECK(memory.Read32(RIG_BASE + PAGE + 4) == 0x600d);

        tracker.ArmAccessTrap(id, RIG_BASE + 3 * PAGE, PAGE);
        u32 value{};
        REQUIRE(memory.ReadBlock(RIG_BASE + 3 * PAGE + 4, &value, sizeof(value)));
        CHECK(value == 0x600d);
        CHECK(calls.size() == 3);
    });
}

TEST_CASE("PageTracker: a retrying store runs access callbacks before publishing writes",
          "[core][page_tracker]") {
    WithProcessMemory(2, [](Core::Memory::Memory& memory, Common::PageTable& table, u8*) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE, 2 * PAGE);
        SCOPE_EXIT {
            tracker.Unregister(id);
        };
        u32 calls = 0;
        tracker.SetAccessCallback(id, [&](u64 va, u64 size) {
            CHECK(va == RIG_BASE + PAGE);
            CHECK(size == PAGE);
            CHECK_FALSE(tracker.AnyDirty(id, RIG_BASE, 2 * PAGE));
            ++calls;
        });
        tracker.ArmAccessTrap(id, RIG_BASE + PAGE, PAGE);
        REQUIRE(memory.InvalidateNCE(RIG_BASE, 2 * PAGE));
        CHECK(calls == 1);
        CHECK(TypeOf(table, RIG_BASE) == Common::PageType::Memory);
        CHECK(TypeOf(table, RIG_BASE + PAGE) == Common::PageType::Memory);
        Runs runs;
        tracker.CollectDirty(id, RIG_BASE, 2 * PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE, RIG_BASE + 2 * PAGE}});
        REQUIRE(memory.InvalidateNCE(RIG_BASE, sizeof(u32)));
        CHECK(calls == 1);
        CHECK(tracker.AnyDirty(id, RIG_BASE, PAGE));
        CHECK_FALSE(tracker.AnyDirty(id, RIG_BASE + PAGE, PAGE));
    });
}

TEST_CASE("PageTracker: write tracking and access traps on one page", "[core][page_tracker]") {
    WithProcessMemory(1, [](Core::Memory::Memory& memory, Common::PageTable& table, u8*) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE, PAGE);
        SCOPE_EXIT {
            tracker.Unregister(id);
        };
        int calls = 0;
        tracker.SetAccessCallback(id, [&](u64, u64) { ++calls; });
        tracker.ArmAccessTrap(id, RIG_BASE, PAGE);
        CHECK(memory.Read32(RIG_BASE) == 0);
        CHECK(calls == 1);
        CHECK(TypeOf(table, RIG_BASE) == Common::PageType::RasterizerCachedMemory);
        memory.Write32(RIG_BASE, 1);
        CHECK(TypeOf(table, RIG_BASE) == Common::PageType::Memory);
        Runs runs;
        tracker.CollectDirty(id, RIG_BASE, PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE, RIG_BASE + PAGE}});
    });
}

TEST_CASE("PageTracker: concurrent guest writers lose no write between collects",
          "[core][page_tracker]") {
    constexpr size_t pages = 64;
    constexpr size_t writers = 4;
    constexpr int rounds = 200;
    WithProcessMemory(pages, [&](Core::Memory::Memory& memory, Common::PageTable&, u8* host) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE, pages * PAGE);
        SCOPE_EXIT {
            tracker.Unregister(id);
        };
        std::vector<u8> mirror(host, host + pages * PAGE);
        std::barrier sync{static_cast<std::ptrdiff_t>(writers + 1)};
        std::vector<std::jthread> threads;
        for (size_t w = 0; w < writers; ++w) {
            threads.emplace_back([&, w] {
                u32 state = static_cast<u32>(w * 7919 + 1);
                for (int round = 0; round < rounds; ++round) {
                    sync.arrive_and_wait();
                    for (int i = 0; i < 32; ++i) {
                        state = state * 1664525u + 1013904223u;
                        const u64 page = (state >> 8) % pages;
                        const u64 word = (state >> 20) % (PAGE / 4 / writers) * writers + w;
                        memory.Write32(RIG_BASE + page * PAGE + word * 4,
                                       static_cast<u32>(round + 1));
                    }
                    sync.arrive_and_wait();
                }
            });
        }
        bool equal = true;
        Runs runs;
        for (int round = 0; round < rounds; ++round) {
            sync.arrive_and_wait();
            sync.arrive_and_wait();
            runs.clear();
            tracker.CollectDirty(id, RIG_BASE, pages * PAGE, runs);
            for (const auto& [begin, end] : runs) {
                std::memcpy(mirror.data() + (begin - RIG_BASE), host + (begin - RIG_BASE),
                            end - begin);
            }
            equal = equal && std::memcmp(mirror.data(), host, mirror.size()) == 0;
        }
        threads.clear();
        CHECK(equal);
    });
}

TEST_CASE("PageTracker: collects racing guest writers stay consistent", "[core][page_tracker]") {
    constexpr size_t pages = 32;
    WithProcessMemory(pages, [&](Core::Memory::Memory& memory, Common::PageTable& table, u8*) {
        auto& tracker = memory.PageTracker();
        const u64 id = tracker.Register(RIG_BASE, pages * PAGE);
        SCOPE_EXIT {
            tracker.Unregister(id);
        };
        std::atomic<bool> stop{false};
        std::vector<std::jthread> threads;
        for (u32 w = 0; w < 3; ++w) {
            threads.emplace_back([&, w] {
                u32 i = w;
                while (!stop.load(std::memory_order_relaxed)) {
                    memory.Write32(RIG_BASE + (i % pages) * PAGE + w * 4, i);
                    i += 3;
                }
            });
        }
        Runs runs;
        for (int i = 0; i < 2000; ++i) {
            runs.clear();
            tracker.CollectDirty(id, RIG_BASE, pages * PAGE, runs);
            CHECK(std::is_sorted(runs.begin(), runs.end()));
        }
        stop = true;
        threads.clear();
        runs.clear();
        tracker.CollectDirty(id, RIG_BASE, pages * PAGE, runs);
        for (u64 page = 0; page < pages; ++page) {
            CHECK(TypeOf(table, RIG_BASE + page * PAGE) == Common::PageType::RasterizerCachedMemory);
        }
        memory.Write32(RIG_BASE + 5 * PAGE, 1);
        runs.clear();
        tracker.CollectDirty(id, RIG_BASE, pages * PAGE, runs);
        CHECK(runs == Runs{{RIG_BASE + 5 * PAGE, RIG_BASE + 6 * PAGE}});
    });
}
