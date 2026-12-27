// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#ifdef __linux__
#include <fstream>
#include <string>
#ifdef LICHII_ENABLE_VTX_HLE
#include <barrier>
#include <fcntl.h>
#include <sys/uio.h>
#include "common/scope_exit.h"
#endif
#endif

#include <catch2/catch_test_macros.hpp>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#include "common/host_memory_windows.h"
#else
#include <unistd.h>
#endif

#include "common/host_memory.h"
#include "common/literals.h"
#include "common/thread.h"

using Common::HostMemory;
using namespace Common::Literals;

static constexpr size_t VIRTUAL_SIZE = 1ULL << 39;
static constexpr size_t BACKING_SIZE = 4_GiB;
static constexpr auto PERMS = Common::MemoryPermission::ReadWrite;
static constexpr auto HEAP = false;

#if defined(LICHII_ENABLE_VTX_HLE) && defined(__linux__)
TEST_CASE("HostMemory: pinned host ranges are not punched", "[common][page_tracker]") {
    HostMemory mem(1_MiB, 64_MiB);
    auto* const base = mem.BackingBasePointer();
    REQUIRE(base);
    REQUIRE_FALSE(mem.PinHostRange(base, 0));
    REQUIRE_FALSE(mem.PinHostRange(base + 1_MiB - 1, 2));
    REQUIRE(mem.PinHostRange(base + 64_KiB - 1, 2));
    REQUIRE(mem.PinHostRange(base, 4096));
    mem.UnpinHostRange(base, 4096);

    int fds[2];
    REQUIRE(pipe(fds) == 0);
    SCOPE_EXIT {
        close(fds[0]);
        close(fds[1]);
    };
    // The pipe holds the original physical page just as an external host import would.
    base[0] = 0x42;
    iovec iov{.iov_base = base, .iov_len = 1};
    REQUIRE(vmsplice(fds[1], &iov, 1, 0) == 1);
    mem.MarkDirty(0, 64_KiB);
    mem.ClearBackingRegion(0, 64_KiB, 0);
    REQUIRE(base[0] == 0);
    u8 observed{};
    REQUIRE(read(fds[0], &observed, 1) == 1);
    CHECK(observed == 0);
    mem.UnpinHostRange(base + 64_KiB - 1, 2);

    constexpr int rounds = 64;
    std::barrier gate{2};
    std::jthread clearer([&] {
        for (int i = 0; i < rounds; ++i) {
            mem.MarkDirty(0, 64_KiB);
            gate.arrive_and_wait();
            mem.ClearBackingRegion(0, 64_KiB, 0);
            gate.arrive_and_wait();
        }
    });
    bool coherent = true;
    for (int i = 0; i < rounds; ++i) {
        gate.arrive_and_wait();
        const bool pinned = mem.PinHostRange(base, 4096);
        const auto bytes = vmsplice(fds[1], &iov, 1, 0);
        gate.arrive_and_wait();
        base[0] = static_cast<u8>(i + 1);
        coherent &= bytes == 1 && read(fds[0], &observed, 1) == 1 && observed == base[0] && pinned;
        if (pinned) {
            mem.UnpinHostRange(base, 4096);
        }
    }
    CHECK(coherent);
}
#endif

static bool MapsSingleGuestPages() {
#ifdef _WIN32
    return true;
#else
    return sysconf(_SC_PAGESIZE) == 0x1000;
#endif
}

TEST_CASE("HostMemory: Initialize and deinitialize", "[common]") {
    {
        HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
        REQUIRE(mem.BackingBasePointer() != nullptr);
    }
    {
        HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
        REQUIRE(mem.BackingBasePointer() != nullptr);
    }
}

TEST_CASE("HostMemory: Simple map", "[common]") {
    if (!MapsSingleGuestPages()) {
        SKIP("Host pages larger than 4 KiB only map whole host pages");
    }
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x5000, 0x8000, 0x1000, PERMS, HEAP);

    volatile u8* const data = mem.VirtualBasePointer() + 0x5000;
    data[0] = 50;
    REQUIRE(data[0] == 50);
}

#ifdef _WIN32
TEST_CASE("HostMemory: WarmBacking leaves a view alone that maps another page than expected",
          "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    // Views 0x5000 and 0x6000 map backing pages 8 and 9.
    mem.Map(0x5000, 0x8000, 0x2000, PERMS, HEAP);
    volatile u8* const data = mem.VirtualBasePointer() + 0x5000;
    data[0] = 1;
    data[0x1000] = 2;
    std::vector<u64> known(BACKING_SIZE / 0x1000 / 64 + 1);
    const auto is_known = [&](size_t page) { return ((known[page / 64] >> (page % 64)) & 1) != 0; };

    // The caller meant other backing pages: nothing is asked about or read.
    const size_t stale[2]{0x20, 0x21};
    auto stats = mem.WarmBacking(0x5000, 0x2000, known, stale);
    CHECK(stats.other == 2);
    CHECK(stats.asked == 0);
    CHECK(stats.touched == 0);
    CHECK(!is_known(8));
    CHECK(!is_known(9));

    // Only the second page is still the one the caller meant.
    const size_t half[2]{0x20, 9};
    stats = mem.WarmBacking(0x5000, 0x2000, known, half);
    CHECK(stats.other == 1);
    CHECK(stats.asked == 1);
    CHECK(stats.resident + stats.touched == 1);
    CHECK(!is_known(8));
    CHECK(is_known(9));

    // Without expected pages, and with the right ones, every page is taken.
    const size_t right[2]{8, 9};
    stats = mem.WarmBacking(0x5000, 0x2000, known, right);
    CHECK(stats.other == 0);
    CHECK(stats.asked == 2);
    CHECK(stats.resident + stats.touched == 2);
    CHECK(is_known(8));
    stats = mem.WarmBacking(0x5000, 0x2000, known);
    CHECK(stats.other == 0);
    CHECK(stats.asked == 2);
}

// Whether the page is in the working set through this address.
static bool IsResident(const void* address) {
    PSAPI_WORKING_SET_EX_INFORMATION info{};
    info.VirtualAddress = const_cast<void*>(address);
    REQUIRE(QueryWorkingSetEx(GetCurrentProcess(), &info, sizeof(info)));
    return info.VirtualAttributes.Valid != 0;
}

// Whether the page is locked in the working set.
static bool IsLocked(const void* address) {
    PSAPI_WORKING_SET_EX_INFORMATION info{};
    info.VirtualAddress = const_cast<void*>(address);
    REQUIRE(QueryWorkingSetEx(GetCurrentProcess(), &info, sizeof(info)));
    return info.VirtualAttributes.Valid != 0 && info.VirtualAttributes.Locked != 0;
}

TEST_CASE("HostMemory: WarmBacking brings pages in and leaves none locked", "[common]") {
    constexpr size_t Page = 0x1000;
    constexpr size_t Pages = 40; // More than WarmBacking locks in one call
    constexpr size_t ViewOffset = 0x40000;
    constexpr size_t BackingOffset = 0x600000;
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(ViewOffset, BackingOffset, Pages * Page, PERMS, HEAP);
    u8* const view = mem.VirtualBasePointer() + ViewOffset;
    u8* const backing = mem.BackingBasePointer() + BackingOffset;
    for (size_t page = 0; page < Pages; ++page) {
        view[page * Page] = static_cast<u8>(page + 1);
    }
    for (size_t page = 0; page < Pages; ++page) {
        REQUIRE(!IsResident(backing + page * Page));
    }
    std::vector<u64> known(BACKING_SIZE / Page / 64 + 1);

    auto stats = mem.WarmBacking(ViewOffset, Pages * Page, known);
    CHECK(stats.asked == Pages);
    CHECK(stats.resident == 0);
    CHECK(stats.touched == Pages);
    CHECK(stats.raced == 0);
    CHECK(stats.refused == 0);
    for (size_t page = 0; page < Pages; ++page) {
        CHECK(IsResident(backing + page * Page));
    }
    // Unlocking a page that is not locked fails and takes it out of the working set; one left
    // locked would unlock and stay.
    for (size_t page = 0; page < Pages; ++page) {
        SetLastError(ERROR_SUCCESS);
        const bool unlocked = VirtualUnlock(backing + page * Page, Page) != 0;
        const DWORD error = GetLastError();
        CHECK(!unlocked);
        CHECK(error == ERROR_NOT_LOCKED);
        CHECK(!IsResident(backing + page * Page));
    }

    // Two pages in the middle are no longer the ones the caller meant: the pages around them
    // come in, in runs that end and begin at them, and they stay out.
    std::vector<size_t> expected(Pages);
    for (size_t page = 0; page < Pages; ++page) {
        expected[page] = BackingOffset / Page + page;
    }
    expected[20] = 0;
    expected[21] = 0;
    stats = mem.WarmBacking(ViewOffset, Pages * Page, known, expected);
    CHECK(stats.other == 2);
    CHECK(stats.asked == Pages - 2);
    CHECK(stats.touched == Pages - 2);
    CHECK(stats.refused == 0);
    for (size_t page = 0; page < Pages; ++page) {
        CHECK(IsResident(backing + page * Page) == (page != 20 && page != 21));
    }
    for (size_t page = 0; page < Pages; ++page) {
        const u8 value = backing[page * Page];
        CHECK(value == static_cast<u8>(page + 1));
    }
}

TEST_CASE("HostMemory: WarmBacking leaves out what a cold hint took out", "[common]") {
    constexpr size_t Page = 0x1000;
    constexpr size_t Pages = 8;
    constexpr size_t ViewOffset = 0x200000;
    constexpr size_t BackingOffset = 0x700000;
    constexpr size_t OtherViewOffset = 0x210000;
    constexpr size_t OtherBackingOffset = 0x800000;
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(ViewOffset, BackingOffset, Pages * Page, PERMS, HEAP);
    volatile u8* const view = mem.VirtualBasePointer() + ViewOffset;
    const u8* const backing = mem.BackingBasePointer() + BackingOffset;
    std::vector<u64> known(BACKING_SIZE / Page / 64 + 1);
    const auto use_pages = [view] {
        for (size_t page = 0; page < Pages; ++page) {
            view[page * Page] = static_cast<u8>(page + 1);
        }
    };

    use_pages();
    mem.HintCold(BackingOffset, Pages * Page, ViewOffset);
    for (size_t page = 0; page < Pages; ++page) {
        REQUIRE(!IsResident(mem.VirtualBasePointer() + ViewOffset + page * Page));
    }
    auto stats = mem.WarmBacking(ViewOffset, Pages * Page, known);
    CHECK(stats.asked == Pages);
    CHECK(stats.resident == 0);
    CHECK(stats.touched == 0);
    for (size_t page = 0; page < Pages; ++page) {
        CHECK(!IsResident(backing + page * Page));
    }
    // The guest uses one page again.
    view[Page] = 2;
    stats = mem.WarmBacking(ViewOffset, Pages * Page, known);
    CHECK(stats.touched >= 1);
    CHECK(IsResident(backing + Page));

    // Cold hints, guest writes and map calls for a neighbouring view, all while pages are
    // warmed: no call waits for another for ever, and no page is refused. The other threads stay
    // at most two rounds ahead of the warming passes: left to run freely they take their locks
    // again before a waiting pass gets them, and a pass then takes tens of milliseconds.
    u64 refused = 0;
    {
        std::atomic<bool> done{false};
        std::atomic<int> passed{0};
        const auto pace = [&](int& rounds) {
            ++rounds;
            while (!done.load(std::memory_order_relaxed) &&
                   rounds - passed.load(std::memory_order_relaxed) > 2) {
                std::this_thread::yield();
            }
        };
        std::jthread guest([&] {
            for (int rounds = 0; !done.load(std::memory_order_relaxed); pace(rounds)) {
                use_pages();
            }
        });
        std::jthread cold([&] {
            for (int rounds = 0; !done.load(std::memory_order_relaxed); pace(rounds)) {
                mem.HintCold(BackingOffset, Pages * Page, ViewOffset);
                // This hint can run before, during or after the neighbouring view is replaced.
                mem.HintCold(OtherBackingOffset + Pages * Page, Pages * Page, OtherViewOffset);
            }
        });
        std::jthread mapper([&] {
            for (int rounds = 0; !done.load(std::memory_order_relaxed); pace(rounds)) {
                const size_t offset = OtherBackingOffset + (rounds % 2 == 0 ? 0 : Pages * Page);
                mem.Map(OtherViewOffset, offset, Pages * Page, PERMS, HEAP);
                mem.VirtualBasePointer()[OtherViewOffset] = 1;
                mem.Protect(OtherViewOffset, 2 * Page, Common::MemoryPermission::Read);
                mem.Unmap(OtherViewOffset + 2 * Page, 2 * Page, HEAP);
                mem.Unmap(OtherViewOffset, Pages * Page, HEAP);
            }
        });
        for (int pass = 0; pass < 400; ++pass) {
            const auto part = mem.WarmBacking(
                ViewOffset, OtherViewOffset + Pages * Page - ViewOffset, known);
            refused += part.refused;
            passed.store(pass + 1, std::memory_order_relaxed);
        }
        done = true;
    }
    CHECK(refused == 0);

    use_pages();
    mem.HintCold(BackingOffset, Pages * Page, ViewOffset);
    stats = mem.WarmBacking(ViewOffset, Pages * Page, known);
    CHECK(stats.touched == 0);
    for (size_t page = 0; page < Pages; ++page) {
        CHECK(!IsResident(backing + page * Page));
    }
    for (size_t page = 0; page < Pages; ++page) {
        const u8 value = view[page * Page];
        CHECK(value == static_cast<u8>(page + 1));
    }
}

TEST_CASE("HostMemory: HintCold takes out pages that lie in more than one view", "[common]") {
    constexpr size_t Page = 0x1000;
    constexpr size_t Pages = 4;
    constexpr size_t ViewOffset = 0x280000;
    constexpr size_t BackingOffset = 0x880000;
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    // Two views next to each other over backing pages next to each other: one range for a hint,
    // but not one the host unlocks in one call.
    mem.Map(ViewOffset, BackingOffset, 2 * Page, PERMS, HEAP);
    mem.Map(ViewOffset + 2 * Page, BackingOffset + 2 * Page, 2 * Page, PERMS, HEAP);
    volatile u8* const view = mem.VirtualBasePointer() + ViewOffset;
    const u8* const view_pages = mem.VirtualBasePointer() + ViewOffset;
    const u8* const backing = mem.BackingBasePointer() + BackingOffset;
    std::vector<u64> known(BACKING_SIZE / Page / 64 + 1);

    for (size_t page = 0; page < Pages; ++page) {
        view[page * Page] = static_cast<u8>(page + 1);
    }
    auto stats = mem.WarmBacking(ViewOffset, Pages * Page, known);
    CHECK(stats.touched == Pages);
    mem.HintCold(BackingOffset, Pages * Page, ViewOffset);
    for (size_t page = 0; page < Pages; ++page) {
        CHECK(!IsResident(view_pages + page * Page));
        CHECK(!IsResident(backing + page * Page));
    }
    stats = mem.WarmBacking(ViewOffset, Pages * Page, known);
    CHECK(stats.asked == Pages);
    CHECK(stats.touched == 0);

    // The same with a page in the middle that is not mapped any more.
    mem.Unmap(ViewOffset + Page, Page, HEAP);
    for (size_t page = 0; page < Pages; ++page) {
        if (page != 1) {
            view[page * Page] = static_cast<u8>(page + 1);
        }
    }
    mem.HintCold(BackingOffset, Pages * Page, ViewOffset);
    for (size_t page = 0; page < Pages; ++page) {
        if (page != 1) {
            CHECK(!IsResident(view_pages + page * Page));
        }
        CHECK(!IsResident(backing + page * Page));
    }
    stats = mem.WarmBacking(ViewOffset, Pages * Page, known);
    CHECK(stats.touched == 0);
    for (size_t page = 0; page < Pages; ++page) {
        if (page != 1) {
            const u8 value = view[page * Page];
            CHECK(value == static_cast<u8>(page + 1));
        }
    }

    // The hint was queued before the hole was filled with a different backing page. Neither
    // the whole range nor a hint for that page alone may take the replacement view out.
    constexpr size_t Replacement = 0x980000;
    mem.Map(ViewOffset + Page, Replacement, Page, PERMS, HEAP);
    view[Page] = 42;
    REQUIRE(IsResident(view_pages + Page));
    mem.HintCold(BackingOffset, Pages * Page, ViewOffset);
    CHECK(!IsResident(view_pages));
    CHECK(IsResident(view_pages + Page));
    CHECK(!IsResident(view_pages + 2 * Page));
    CHECK(!IsResident(view_pages + 3 * Page));
    mem.HintCold(BackingOffset + Page, Page, ViewOffset + Page);
    CHECK(IsResident(view_pages + Page));
    mem.HintCold(Replacement, Page, ViewOffset + Page);
    CHECK(!IsResident(view_pages + Page));
    CHECK(view[Page] == 42);
}

TEST_CASE("HostMemory: A failed working set query after a partial lock", "[common]") {
    constexpr size_t Page = 0x1000;
    HostMemory mem(1_MiB, 1_MiB);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    u8* const backing = mem.BackingBasePointer();
    for (const bool fail_single : {false, true}) {
        // Refuse a run after locking just its first page. A reader brought in the second.
        backing[Page] = 42;
        REQUIRE(IsResident(backing + Page));
        bool locked = false;
        const auto refuse = [&](void* address, size_t length) {
            if (length > Page) {
                locked = VirtualLock(address, Page) != 0;
                SetLastError(ERROR_WORKING_SET_QUOTA);
                return false;
            }
            return VirtualLock(address, length) != 0;
        };
        size_t queries = 0;
        const auto query = [&](HANDLE process, PSAPI_WORKING_SET_EX_INFORMATION* info,
                               DWORD bytes) -> BOOL {
            ++queries;
            if (fail_single || bytes > sizeof(*info)) {
                info->VirtualAddress = nullptr;
                SetLastError(ERROR_BAD_LENGTH);
                return FALSE;
            }
            return K32QueryWorkingSetEx(process, info, bytes);
        };
        const bool result =
            Common::HostMemoryDetail::MakeResident(backing, 2 * Page, Page, refuse, query);
        const DWORD error = GetLastError();
        REQUIRE(locked);
        CHECK(!result);
        CHECK(error == ERROR_WORKING_SET_QUOTA);
        CHECK(queries == 3);
        CHECK(!IsLocked(backing));
        CHECK(!IsLocked(backing + Page));
        CHECK(IsResident(backing));
        CHECK(IsResident(backing + Page));
        CHECK(backing[Page] == 42);
    }

    // Both queries fail and the fallback lock is refused. The reader's page must stay.
    backing[Page] = 42;
    REQUIRE(IsResident(backing + Page));
    const auto refuse_all = [&](void*, size_t) {
        SetLastError(ERROR_WORKING_SET_QUOTA);
        return false;
    };
    const auto fail_query = [&](HANDLE, PSAPI_WORKING_SET_EX_INFORMATION* info, DWORD) -> BOOL {
        info->VirtualAddress = nullptr;
        SetLastError(ERROR_BAD_LENGTH);
        return FALSE;
    };
    const bool refused =
        Common::HostMemoryDetail::MakeResident(backing, 2 * Page, Page, refuse_all, fail_query);
    const DWORD error = GetLastError();
    CHECK(!refused);
    CHECK(error == ERROR_WORKING_SET_QUOTA);
    CHECK(!IsLocked(backing));
    CHECK(!IsLocked(backing + Page));
    CHECK(IsResident(backing + Page));
    CHECK(backing[Page] == 42);
}

TEST_CASE("HostMemory: WarmBacking leaves nothing locked and takes nothing out when the host "
          "refuses to lock",
          "[common]") {
    constexpr size_t Page = 0x1000;
    constexpr size_t Pages = 48;
    constexpr size_t ResidentBegin = 32; // Pages 32 to 39 are resident through the backing before
    constexpr size_t ResidentEnd = 40;
    constexpr size_t ViewOffset = 0x300000;
    constexpr size_t BackingOffset = 0x900000;
    constexpr size_t ProbeOffset = 0xa00000; // Backing no view maps
    constexpr size_t ProbePages = 16;        // As many as WarmBacking locks in one call at first
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(ViewOffset, BackingOffset, Pages * Page, PERMS, HEAP);
    u8* const view = mem.VirtualBasePointer() + ViewOffset;
    u8* const backing = mem.BackingBasePointer() + BackingOffset;
    u8* const probe = mem.BackingBasePointer() + ProbeOffset;

    // What WarmBacking and the checks below rest on: the host reports a locked page as locked,
    // and a page stays resident when it is unlocked.
    probe[0] = 1;
    REQUIRE(VirtualLock(probe, Page) != 0);
    const bool reported_locked = IsLocked(probe);
    REQUIRE(VirtualUnlock(probe, Page) != 0);
    REQUIRE(reported_locked);
    REQUIRE(!IsLocked(probe));
    REQUIRE(IsResident(probe));

    // A process may hold fewer pages locked than its minimum working set: with the smallest one
    // the host takes, 20 pages, it should refuse 16 at once. Put back when this block ends.
    struct WorkingSetLimits {
        SIZE_T minimum{};
        SIZE_T maximum{};
        DWORD flags{};
        bool changed{};
        ~WorkingSetLimits() {
            if (changed) {
                SetProcessWorkingSetSizeEx(GetCurrentProcess(), minimum, maximum, flags);
            }
        }
    };
    SIZE_T minimum_before{};
    Common::HostMemory::WarmStats stats{};
    DWORD refusal{};
    size_t left_locked = 0;
    const char* skip_reason = nullptr;
    // Asked about before the limits are put back: putting them back can take pages out.
    bool locked_after[Pages]{};
    bool resident_after[Pages]{};
    std::vector<u64> known(BACKING_SIZE / Page / 64 + 1);
    {
        WorkingSetLimits limits;
        REQUIRE(GetProcessWorkingSetSizeEx(GetCurrentProcess(), &limits.minimum, &limits.maximum,
                                           &limits.flags) != 0);
        minimum_before = limits.minimum;
        if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), 20 * Page, limits.maximum,
                                        limits.flags)) {
            SKIP("The minimum working set could not be made smaller");
        }
        limits.changed = true;

        // On pages of their own, so that the pages asked about below are as they were.
        u8* const refused = probe + ProbePages * Page;
        if (VirtualLock(refused, ProbePages * Page)) {
            VirtualUnlock(refused, ProbePages * Page);
            // Not SKIP here: the check below that the minimum is back must still run.
            skip_reason = "The host locks 16 pages even with the smallest minimum working set";
        } else {
            refusal = GetLastError();
            // The host does not say whether a refused call locked a part of its range.
            for (size_t page = 0; page < ProbePages; ++page) {
                if (IsLocked(refused + page * Page)) {
                    ++left_locked;
                    VirtualUnlock(refused + page * Page, Page);
                }
            }

            // Set up only now: making the minimum working set smaller takes pages out of it.
            // Every view page resident, and of the backing pages exactly 32 to 39: a read can
            // bring in pages next to the one read, so the others are taken out again.
            for (size_t page = 0; page < Pages; ++page) {
                view[page * Page] = static_cast<u8>(page + 1);
            }
            for (size_t page = ResidentBegin; page < ResidentEnd; ++page) {
                const u8 value = backing[page * Page];
                REQUIRE(value == static_cast<u8>(page + 1));
            }
            VirtualUnlock(backing, ResidentBegin * Page);
            VirtualUnlock(backing + ResidentEnd * Page, (Pages - ResidentEnd) * Page);
            for (size_t page = 0; page < Pages; ++page) {
                REQUIRE(IsResident(view + page * Page));
                REQUIRE(IsResident(backing + page * Page) ==
                        (page >= ResidentBegin && page < ResidentEnd));
            }

            stats = mem.WarmBacking(ViewOffset, Pages * Page, known);
            for (size_t page = 0; page < Pages; ++page) {
                locked_after[page] = IsLocked(backing + page * Page);
                resident_after[page] = IsResident(backing + page * Page);
            }
        }
    }
    SIZE_T minimum_after{};
    SIZE_T maximum_after{};
    DWORD flags_after{};
    REQUIRE(GetProcessWorkingSetSizeEx(GetCurrentProcess(), &minimum_after, &maximum_after,
                                       &flags_after) != 0);
    CHECK(minimum_after == minimum_before);
    if (skip_reason != nullptr) {
        SKIP(skip_reason);
    }
    // tests -s shows it.
    SUCCEED("A call for 16 pages was refused with error "
            << refusal << " and left " << left_locked << " of them locked");

    const size_t wanted = Pages - (ResidentEnd - ResidentBegin);
    CHECK(stats.asked == Pages);
    CHECK(stats.resident == ResidentEnd - ResidentBegin);
    CHECK(stats.touched + stats.refused == wanted);
    size_t brought_in = 0;
    for (size_t page = 0; page < Pages; ++page) {
        CHECK(!locked_after[page]);
        if (page >= ResidentBegin && page < ResidentEnd) {
            CHECK(resident_after[page]);
        } else if (resident_after[page]) {
            ++brought_in;
        }
    }
    CHECK(brought_in >= stats.touched);
    CHECK(brought_in <= wanted);
    for (size_t page = 0; page < Pages; ++page) {
        const u8 value = backing[page * Page];
        CHECK(value == static_cast<u8>(page + 1));
    }
}

// What WarmBacking takes to bring a page in, in chunks of 256 pages as its caller asks: first
// pages next to each other, then pages on their own. tests "[.warm_backing_benchmark]" runs it.
TEST_CASE("HostMemory: WarmBacking cost per page", "[.warm_backing_benchmark]") {
    constexpr size_t Page = 0x1000;
    constexpr size_t Pages = 16384;
    constexpr size_t ChunkPages = 256;
    constexpr size_t ViewOffset = 0x100000000;
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    // View page n maps backing page n.
    mem.Map(ViewOffset, 0, Pages * Page, PERMS, HEAP);
    u8* const view = mem.VirtualBasePointer() + ViewOffset;
    for (size_t page = 0; page < Pages; ++page) {
        view[page * Page] = 1;
    }
    std::vector<u64> known(BACKING_SIZE / Page / 64 + 1);
    std::vector<size_t> expected(Pages);
    for (size_t page = 0; page < Pages; ++page) {
        expected[page] = page;
    }
    const auto measure = [&](const char* name) {
        u64 brought_in = 0;
        const auto start = std::chrono::steady_clock::now();
        for (size_t page = 0; page < Pages; page += ChunkPages) {
            brought_in += mem.WarmBacking(ViewOffset + page * Page, ChunkPages * Page, known,
                                          std::span<const size_t>{expected}.subspan(page,
                                                                                    ChunkPages))
                              .touched;
        }
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                .count();
        std::printf("%s: %llu pages brought in, %.3f us a page\n", name,
                    static_cast<unsigned long long>(brought_in),
                    brought_in != 0 ? us / static_cast<double>(brought_in) : 0.0);
        return brought_in;
    };
    CHECK(measure("pages next to each other") == Pages);

    // Out again through the backing only, and every second page is not the one meant.
    mem.HintCold(0, Pages * Page, std::nullopt);
    for (size_t page = 1; page < Pages; page += 2) {
        expected[page] = Pages;
    }
    CHECK(measure("pages on their own") == Pages / 2);
}
#endif

TEST_CASE("HostMemory: Aligned contiguous map", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x40000, 0x80000, 0x10000, PERMS, HEAP);

    volatile u8* const data = mem.VirtualBasePointer() + 0x40000;
    data[0] = 1;
    data[0x5fff] = 2;
    data[0xffff] = 3;
    REQUIRE(mem.BackingBasePointer()[0x80000] == 1);
    REQUIRE(mem.BackingBasePointer()[0x85fff] == 2);
    REQUIRE(mem.BackingBasePointer()[0x8ffff] == 3);
}

TEST_CASE("HostMemory: Simple mirror map", "[common]") {
    if (!MapsSingleGuestPages()) {
        SKIP("Host pages larger than 4 KiB only map whole host pages");
    }
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x5000, 0x3000, 0x2000, PERMS, HEAP);
    mem.Map(0x8000, 0x4000, 0x1000, PERMS, HEAP);

    volatile u8* const mirror_a = mem.VirtualBasePointer() + 0x5000;
    volatile u8* const mirror_b = mem.VirtualBasePointer() + 0x8000;
    mirror_b[0] = 76;
    REQUIRE(mirror_a[0x1000] == 76);
}

TEST_CASE("HostMemory: Simple unmap", "[common]") {
    if (!MapsSingleGuestPages()) {
        SKIP("Host pages larger than 4 KiB only map whole host pages");
    }
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x5000, 0x3000, 0x2000, PERMS, HEAP);

    volatile u8* const data = mem.VirtualBasePointer() + 0x5000;
    data[75] = 50;
    REQUIRE(data[75] == 50);

    mem.Unmap(0x5000, 0x2000, HEAP);
}

TEST_CASE("HostMemory: Simple unmap and remap", "[common]") {
    if (!MapsSingleGuestPages()) {
        SKIP("Host pages larger than 4 KiB only map whole host pages");
    }
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x5000, 0x3000, 0x2000, PERMS, HEAP);

    volatile u8* const data = mem.VirtualBasePointer() + 0x5000;
    data[0] = 50;
    REQUIRE(data[0] == 50);

    mem.Unmap(0x5000, 0x2000, HEAP);

    mem.Map(0x5000, 0x3000, 0x2000, PERMS, HEAP);
    REQUIRE(data[0] == 50);

    mem.Map(0x7000, 0x2000, 0x5000, PERMS, HEAP);
    REQUIRE(data[0x3000] == 50);
}

TEST_CASE("HostMemory: Nieche allocation", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x0000, 0, 0x20000, PERMS, HEAP);
    mem.Unmap(0x0000, 0x4000, HEAP);
    mem.Map(0x1000, 0, 0x2000, PERMS, HEAP);
    mem.Map(0x3000, 0, 0x1000, PERMS, HEAP);
    mem.Map(0, 0, 0x1000, PERMS, HEAP);
}

TEST_CASE("HostMemory: Full unmap", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x8000, 0, 0x4000, PERMS, HEAP);
    mem.Unmap(0x8000, 0x4000, HEAP);
    mem.Map(0x6000, 0, 0x16000, PERMS, HEAP);
}

TEST_CASE("HostMemory: Right out of bounds unmap", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x0000, 0, 0x4000, PERMS, HEAP);
    mem.Unmap(0x2000, 0x4000, HEAP);
    mem.Map(0x2000, 0x80000, 0x4000, PERMS, HEAP);
}

TEST_CASE("HostMemory: Left out of bounds unmap", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);

    mem.Map(0x8000, 0, 0x4000, PERMS, HEAP);
    mem.Unmap(0x6000, 0x4000, HEAP);
    mem.Map(0x8000, 0, 0x2000, PERMS, HEAP);
}

TEST_CASE("HostMemory: Multiple placeholder unmap", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x0000, 0, 0x4000, PERMS, HEAP);
    mem.Map(0x4000, 0, 0x1b000, PERMS, HEAP);
    mem.Unmap(0x3000, 0x1c000, HEAP);
    mem.Map(0x3000, 0, 0x20000, PERMS, HEAP);
}

TEST_CASE("HostMemory: Unmap between placeholders", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x0000, 0, 0x4000, PERMS, HEAP);
    mem.Map(0x4000, 0, 0x4000, PERMS, HEAP);
    mem.Unmap(0x2000, 0x4000, HEAP);
    mem.Map(0x2000, 0, 0x4000, PERMS, HEAP);
}

TEST_CASE("HostMemory: Unmap to origin", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x4000, 0, 0x4000, PERMS, HEAP);
    mem.Map(0x8000, 0, 0x4000, PERMS, HEAP);
    mem.Unmap(0x4000, 0x4000, HEAP);
    mem.Map(0, 0, 0x4000, PERMS, HEAP);
    mem.Map(0x4000, 0, 0x4000, PERMS, HEAP);
}

TEST_CASE("HostMemory: Unmap to right", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x4000, 0, 0x4000, PERMS, HEAP);
    mem.Map(0x8000, 0, 0x4000, PERMS, HEAP);
    mem.Unmap(0x8000, 0x4000, HEAP);
    mem.Map(0x8000, 0, 0x4000, PERMS, HEAP);
}

TEST_CASE("HostMemory: Partial right unmap check bindings", "[common]") {
    if (!MapsSingleGuestPages()) {
        SKIP("Host pages larger than 4 KiB only map whole host pages");
    }
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x4000, 0x10000, 0x4000, PERMS, HEAP);

    volatile u8* const ptr = mem.VirtualBasePointer() + 0x4000;
    ptr[0x1000] = 17;

    mem.Unmap(0x6000, 0x2000, HEAP);

    REQUIRE(ptr[0x1000] == 17);
}

TEST_CASE("HostMemory: Partial left unmap check bindings", "[common]") {
    if (!MapsSingleGuestPages()) {
        SKIP("Host pages larger than 4 KiB only map whole host pages");
    }
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x4000, 0x10000, 0x4000, PERMS, HEAP);

    volatile u8* const ptr = mem.VirtualBasePointer() + 0x4000;
    ptr[0x3000] = 19;
    ptr[0x3fff] = 12;

    mem.Unmap(0x4000, 0x2000, HEAP);

    REQUIRE(ptr[0x3000] == 19);
    REQUIRE(ptr[0x3fff] == 12);
}

TEST_CASE("HostMemory: Partial middle unmap check bindings", "[common]") {
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x4000, 0x10000, 0x4000, PERMS, HEAP);

    volatile u8* const ptr = mem.VirtualBasePointer() + 0x4000;
    ptr[0x0000] = 19;
    ptr[0x3fff] = 12;

    mem.Unmap(0x1000, 0x2000, HEAP);

    REQUIRE(ptr[0x0000] == 19);
    REQUIRE(ptr[0x3fff] == 12);
}

TEST_CASE("HostMemory: Partial sparse middle unmap and check bindings", "[common]") {
    if (!MapsSingleGuestPages()) {
        SKIP("Host pages larger than 4 KiB only map whole host pages");
    }
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x4000, 0x10000, 0x2000, PERMS, HEAP);
    mem.Map(0x6000, 0x20000, 0x2000, PERMS, HEAP);

    volatile u8* const ptr = mem.VirtualBasePointer() + 0x4000;
    ptr[0x0000] = 19;
    ptr[0x3fff] = 12;

    mem.Unmap(0x5000, 0x2000, HEAP);

    REQUIRE(ptr[0x0000] == 19);
    REQUIRE(ptr[0x3fff] == 12);
}

#if defined(_WIN32) || defined(__linux__)
TEST_CASE("HostMemory: Partial unmap preserves the protections of both kept pieces",
          "[common][host_memory]") {
    if (!MapsSingleGuestPages()) {
        SKIP("Host pages larger than 4 KiB only map whole host pages");
    }
    constexpr size_t Page = 0x1000;
    constexpr size_t VirtualOffset = 0x80000;
    constexpr size_t BackingOffset = 0x20000;
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.VirtualBasePointer() != nullptr);
    mem.Map(VirtualOffset, BackingOffset, 6 * Page, PERMS, HEAP);
    u8* const view = mem.VirtualBasePointer() + VirtualOffset;
    const auto protection = [view](size_t page) {
        const u8* const address = view + page * Page;
#ifdef _WIN32
        MEMORY_BASIC_INFORMATION info{};
        REQUIRE(VirtualQuery(address, &info, sizeof(info)) == sizeof(info));
        switch (info.Protect) {
        case PAGE_READWRITE:
            return PERMS;
        case PAGE_READONLY:
            return Common::MemoryPermission::Read;
        case PAGE_NOACCESS:
            return Common::MemoryPermission{};
        }
#else
        const auto pointer = reinterpret_cast<uintptr_t>(address);
        std::ifstream maps{"/proc/self/maps"};
        std::string line;
        while (std::getline(maps, line)) {
            unsigned long long begin{}, end{};
            char perms[5]{};
            if (std::sscanf(line.c_str(), "%llx-%llx %4s", &begin, &end, perms) == 3 &&
                begin <= pointer && pointer < end) {
                auto permission = Common::MemoryPermission{};
                if (perms[0] == 'r') {
                    permission |= Common::MemoryPermission::Read;
                }
                if (perms[1] == 'w') {
                    permission |= Common::MemoryPermission::Write;
                }
                return permission;
            }
        }
#endif
        FAIL("Could not determine the protection of kept page " << page);
        return Common::MemoryPermission{};
    };

    view[5 * Page] = 0x15;
    mem.Protect(VirtualOffset, Page, Common::MemoryPermission::Read);
    mem.Protect(VirtualOffset + 4 * Page, Page, Common::MemoryPermission{});
    mem.Protect(VirtualOffset + 5 * Page, Page, Common::MemoryPermission::Read);
    REQUIRE(protection(0) == Common::MemoryPermission::Read);
    REQUIRE(protection(4) == Common::MemoryPermission{});

    mem.Unmap(VirtualOffset + 2 * Page, 2 * Page, HEAP);

    REQUIRE(protection(0) == Common::MemoryPermission::Read);
    REQUIRE(protection(1) == PERMS);
    REQUIRE(protection(4) == Common::MemoryPermission{});
    REQUIRE(protection(5) == Common::MemoryPermission::Read);
    REQUIRE(view[5 * Page] == 0x15);

    mem.Protect(VirtualOffset + 4 * Page, 2 * Page, PERMS);
    REQUIRE(protection(4) == PERMS);
    REQUIRE(protection(5) == PERMS);
    view[4 * Page] = 0x24;
    REQUIRE(mem.BackingBasePointer()[BackingOffset + 4 * Page] == 0x24);
}
#endif

#ifdef _WIN32
TEST_CASE("HostMemory: Trim zero pages keeps contents", "[common]") {
    constexpr size_t Page = 0x1000;
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    mem.Map(0x10000, 0x100000, 2 * Page, PERMS, HEAP);
    // Two views next to each other: one run that VirtualUnlock can't take as a whole.
    mem.Map(0x12000, 0x200000, Page, PERMS, HEAP);
    mem.Map(0x13000, 0x300000, Page, PERMS, HEAP);
    u8* const view = mem.VirtualBasePointer() + 0x10000;
    u8* const backing = mem.BackingBasePointer();
    std::memset(view, 0, Page);
    std::memset(view + Page, 0x5a, Page);
    std::memset(view + 2 * Page, 0, 2 * Page);
    // No view maps it: commit it (Windows reserves guest memory).
    REQUIRE(mem.CommitBacking(0x400000, Page));
    std::memset(backing + 0x400000, 0, Page);

    const auto resident = [](const void* address) {
        PSAPI_WORKING_SET_EX_INFORMATION info{};
        info.VirtualAddress = const_cast<void*>(address);
        REQUIRE(QueryWorkingSetEx(GetCurrentProcess(), &info, sizeof(info)));
        return info.VirtualAttributes.Valid != 0;
    };
    REQUIRE(resident(view));
    REQUIRE(!resident(backing + 0x100000 + Page));

    const auto [looked_at, trimmed] = mem.TrimZeroPages();
    REQUIRE(looked_at >= 5 * Page);
    REQUIRE(trimmed >= 4 * Page);
    REQUIRE(!resident(view));
    REQUIRE(!resident(view + 2 * Page));
    REQUIRE(!resident(view + 3 * Page));
    REQUIRE(!resident(backing + 0x400000));
    REQUIRE(resident(view + Page));
    REQUIRE(!resident(backing + 0x100000 + Page));

    const auto all = [](const u8* page, u8 value) {
        return std::all_of(page, page + Page, [value](u8 byte) { return byte == value; });
    };
    REQUIRE(all(view, 0));
    REQUIRE(all(view + Page, 0x5a));
    REQUIRE(all(view + 2 * Page, 0));
    REQUIRE(all(view + 3 * Page, 0));
    REQUIRE(all(backing + 0x400000, 0));
}

// Latency of protect calls that take the placeholder lock (across two views) while a zero-page
// pass runs at the ZeroTrim thread's low priority and every core is busy, as on a loaded PC.
// tests "[.zero_trim_lock_benchmark]" runs it.
TEST_CASE("HostMemory: Protect latency during a zero-page pass", "[.zero_trim_lock_benchmark]") {
    constexpr size_t Page = 0x1000;
    constexpr size_t ViewSize = 1_MiB;
    constexpr size_t Views = 256;
    constexpr size_t Base = 0x100000000;
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    for (size_t i = 0; i < Views; ++i) {
        mem.Map(Base + i * ViewSize, i * ViewSize, ViewSize, PERMS, HEAP);
    }
    u8* const view = mem.VirtualBasePointer() + Base;
    for (size_t offset = 0; offset < Views * ViewSize; offset += Page) {
        view[offset] = 1;
    }

    std::atomic<bool> done{false};
    std::vector<std::jthread> spinners;
    for (unsigned i = 0; i < std::max(1U, std::thread::hardware_concurrency()); ++i) {
        spinners.emplace_back([&] {
            const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds{20};
            while (!done.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < stop) {
            }
        });
    }
    std::vector<double> latencies;
    std::jthread protector([&] {
        Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
        while (!done.load(std::memory_order_relaxed)) {
            const auto start = std::chrono::steady_clock::now();
            mem.Protect(Base + ViewSize - Page, 2 * Page, PERMS);
            latencies.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                    .count());
            std::this_thread::sleep_for(std::chrono::microseconds{200});
        }
    });
    double pass_ms = 0;
    std::jthread trimmer([&] {
        Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
        for (int pass = 0; pass < 4; ++pass) {
            const auto start = std::chrono::steady_clock::now();
            static_cast<void>(mem.TrimZeroPages());
            pass_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                 start)
                           .count();
        }
    });
    trimmer.join();
    done = true;
    protector.join();
    spinners.clear();

    REQUIRE(!latencies.empty());
    std::ranges::sort(latencies);
    std::printf("zero-page pass over %zu MiB of views: %.1f ms a pass; %zu locked protects, us p50 "
                "%.1f p99 %.1f max %.1f\n",
                Views * ViewSize >> 20, pass_ms / 4, latencies.size(),
                latencies[latencies.size() / 2], latencies[latencies.size() * 99 / 100],
                latencies.back());
    for (size_t offset = 0; offset < Views * ViewSize; offset += Page) {
        REQUIRE(view[offset] == 1);
    }
}

TEST_CASE("HostMemory: Protect within a view, across views and over a gap", "[common]") {
    constexpr size_t Page = 0x1000;
    HostMemory mem(BACKING_SIZE, VIRTUAL_SIZE);
    REQUIRE(mem.BackingBasePointer() != nullptr);
    // Two views next to each other, then a gap, then a third view.
    mem.Map(0x20000, 0x100000, 2 * Page, PERMS, HEAP);
    mem.Map(0x22000, 0x200000, 2 * Page, PERMS, HEAP);
    mem.Map(0x26000, 0x300000, Page, PERMS, HEAP);
    u8* const base = mem.VirtualBasePointer();
    const auto protection = [base](size_t offset) {
        MEMORY_BASIC_INFORMATION info{};
        REQUIRE(VirtualQuery(base + offset, &info, sizeof(info)) == sizeof(info));
        return info.Protect;
    };

    // Inside one view.
    mem.Protect(0x20000, Page, Common::MemoryPermission::Read);
    REQUIRE(protection(0x20000) == PAGE_READONLY);
    REQUIRE(protection(0x21000) == PAGE_READWRITE);

    // Across two views: VirtualProtect refuses the range whole, each view is protected.
    mem.Protect(0x21000, 2 * Page, Common::MemoryPermission{});
    REQUIRE(protection(0x21000) == PAGE_NOACCESS);
    REQUIRE(protection(0x22000) == PAGE_NOACCESS);
    REQUIRE(protection(0x23000) == PAGE_READWRITE);

    // Over the unmapped gap: the mapped pages around it are protected.
    mem.Protect(0x23000, 4 * Page, Common::MemoryPermission::Read);
    REQUIRE(protection(0x23000) == PAGE_READONLY);
    REQUIRE(protection(0x26000) == PAGE_READONLY);

    // Back to read-write across all of it.
    mem.Protect(0x20000, 7 * Page, PERMS);
    for (size_t offset : {0x20000, 0x21000, 0x22000, 0x23000, 0x26000}) {
        REQUIRE(protection(offset) == PAGE_READWRITE);
    }
    base[0x22000] = 7;
    REQUIRE(mem.BackingBasePointer()[0x200000] == 7);
}
#endif
