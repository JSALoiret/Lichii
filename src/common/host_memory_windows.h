// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <windows.h>
#include <psapi.h>

namespace Common::HostMemoryDetail {

/// Locking makes pages resident without reading them. Unlocking a locked page leaves it there.
template <typename Lock, typename Query>
[[nodiscard]] bool MakeResident(void* address, size_t length, size_t page_size, Lock lock,
                                Query query) {
    if (lock(address, length)) {
        return VirtualUnlock(address, length) != 0;
    }
    const DWORD error = GetLastError();
    // A refused call for one page locked nothing. For more pages the host does not say whether
    // it locked some before it gave up. Leave unlocked pages alone: a reader may have brought
    // one in meanwhile.
    constexpr size_t MaxPages = 16;
    std::array<PSAPI_WORKING_SET_EX_INFORMATION, MaxPages> info;
    auto* const begin = static_cast<std::byte*>(address);
    const size_t pages = length / page_size;
    for (size_t first = 0; pages > 1 && first < pages; first += MaxPages) {
        const size_t count = (std::min)(MaxPages, pages - first);
        for (size_t i = 0; i < count; ++i) {
            info[i].VirtualAddress = begin + (first + i) * page_size;
        }
        const bool queried = query(GetCurrentProcess(), info.data(),
                                   static_cast<DWORD>(count * sizeof(info[0]))) != 0;
        for (size_t i = 0; i < count; ++i) {
            if (!queried) {
                // A failed query need not have left the addresses intact.
                info[i].VirtualAddress = begin + (first + i) * page_size;
                if (!query(GetCurrentProcess(), &info[i], static_cast<DWORD>(sizeof(info[i])))) {
                    // Still unknown. Lock then unlock so a partial lock is released and a
                    // reader's page stays resident. If this lock fails, the page was not
                    // locked: unlocking it would evict a reader.
                    void* const page = begin + (first + i) * page_size;
                    if (lock(page, page_size)) {
                        VirtualUnlock(page, page_size);
                    }
                    continue;
                }
            }
            if (info[i].VirtualAttributes.Valid && info[i].VirtualAttributes.Locked) {
                VirtualUnlock(info[i].VirtualAddress, page_size);
            }
        }
    }
    SetLastError(error);
    return false;
}

} // namespace Common::HostMemoryDetail
