// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include "common/common_types.h"
#include "core/hle/service/nvnflinger/parcel.h"

namespace {

// Builds a 64-byte parcel with the given header fields; the caller fills the payload.
std::vector<u8> MakeParcel(u32 data_offset) {
    std::vector<u8> bytes(64, 0);
    const Service::android::ParcelHeader header{
        .data_size = 48, .data_offset = data_offset, .objects_size = 0, .objects_offset = 0};
    std::memcpy(bytes.data(), &header, sizeof(header));
    return bytes;
}

} // Anonymous namespace

TEST_CASE("InputParcel rejects a data offset past the end of the buffer", "[core][nvnflinger]") {
    // The parcel header is guest-supplied. A data_offset beyond the buffer must
    // not become the read cursor: every later read fails cleanly instead of
    // reading past the parcel (soft asserts only log by default).
    auto bytes = MakeParcel(128);
    Service::android::InputParcel parcel{std::span<const u8>(bytes)};

    u32 value = 0xdeadbeef;
    parcel.Read(value);
    CHECK(value == 0);
}

TEST_CASE("InputParcel rejects an interface token longer than the buffer", "[core][nvnflinger]") {
    // The token length is guest-controlled u32: an unbounded loop over it reads
    // past the parcel and reserves a huge string.
    auto bytes = MakeParcel(16);
    const u32 unknown = 0, length = 0x40000000;
    std::memcpy(bytes.data() + 16, &unknown, sizeof(unknown));
    std::memcpy(bytes.data() + 20, &length, sizeof(length));
    Service::android::InputParcel parcel{std::span<const u8>(bytes)};

    u32 value = 0xdeadbeef;
    parcel.Read(value);
    CHECK(value == 0);
}

TEST_CASE("InputParcel rejects a buffer shorter than the header", "[core][nvnflinger]") {
    std::vector<u8> bytes(8, 0x42);
    Service::android::InputParcel parcel{std::span<const u8>(bytes)};

    u32 value = 0xdeadbeef;
    parcel.Read(value);
    CHECK(value == 0);
}

TEST_CASE("InputParcel rejects a truncated tail read", "[core][nvnflinger]") {
    auto bytes = MakeParcel(16);
    const u32 unknown = 0, length = 0;
    std::memcpy(bytes.data() + 16, &unknown, sizeof(unknown));
    std::memcpy(bytes.data() + 20, &length, sizeof(length));
    Service::android::InputParcel parcel{std::span<const u8>(bytes.data(), 22)};
    u32 value = 0xdeadbeef;
    parcel.Read(value);
    CHECK(value == 0);
}

TEST_CASE("InputParcel rejects a flattened size mismatch", "[core][nvnflinger]") {
    auto bytes = MakeParcel(16);
    const u64 bad_size = 0x7fffffff; // != sizeof(u32)
    std::memcpy(bytes.data() + 16, &bad_size, sizeof(bad_size));
    Service::android::InputParcel parcel{std::span<const u8>(bytes)};

    CHECK(parcel.ReadFlattened<u32>() == 0);
}

TEST_CASE("InputParcel still parses a well-formed parcel", "[core][nvnflinger]") {
    auto bytes = MakeParcel(16);
    const u32 unknown = 0, length = 2;
    std::memcpy(bytes.data() + 16, &unknown, sizeof(unknown));
    std::memcpy(bytes.data() + 20, &length, sizeof(length));
    const char16_t token[3] = {u'a', u'b', 0};
    std::memcpy(bytes.data() + 24, token, sizeof(token));
    const u32 payload = 0x12345678;
    std::memcpy(bytes.data() + 32, &payload, sizeof(payload));

    Service::android::InputParcel parcel{std::span<const u8>(bytes)};
    u32 value = 0;
    parcel.Read(value);
    CHECK(value == 0x12345678);
}
