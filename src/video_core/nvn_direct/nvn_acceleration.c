// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <stdint.h>
#include <string.h>

#include "dm.h"
#include "nvn_direct_front.h"

static void* guest_word(uint64_t address) {
    if (!address || (address & 7)) {
        return NULL;
    }
    const uint64_t host = nvn_direct_host_of(address);
    return host != address ? nvn_direct_guest_backing(host) : NULL;
}

static uint64_t load_word(uint64_t base, uint64_t offset) {
    uint64_t value = 0;
    if (base && base <= UINT64_MAX - offset) {
        const void* source = guest_word(base + offset);
        if (source) {
            memcpy(&value, source, sizeof(value));
        }
    }
    return value;
}

static void store_size(uint64_t address, uint64_t size) {
    void* destination = guest_word(address);
    if (destination) {
        dm_guest_write_prepare((void*)(uintptr_t)nvn_direct_host_of(address), sizeof(size));
        memcpy(destination, &size, sizeof(size));
    }
}

void nvn_direct_acceleration_sizes(uint64_t info, uint64_t size_out, uint64_t scratch_out,
                                   uint64_t update_out) {
    const uint64_t geometries = load_word(info, 0x08);
    const uint64_t count = load_word(info, 0x10);
    const uint32_t type = (uint32_t)load_word(geometries, 0);
    uint64_t size = 0x100000;
    uint64_t scratch = 0x100000;
    if (count == 1 && type == 3) {
        const uint64_t reported = load_word(geometries, 0x10);
        const uint64_t instances = reported < (1u << 24) ? reported : (1u << 24);
        size = 0x1000 + instances * 0x130;
        scratch = instances * 0x70;
    }
    store_size(size_out, size);
    store_size(scratch_out, scratch);
    store_size(update_out, 0);
}
