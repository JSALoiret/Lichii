// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace {
VkImageMemoryBarrier ImageBarrier(u64 image, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.image = (VkImage)image;
    return barrier;
}
} // namespace

TEST_CASE("Barrier batch: stages and accesses are the union", "[video_core][barrier_batch]") {
    Vulkan::vk::BarrierBatch batch;
    const VkImageMemoryBarrier pass_end =
        ImageBarrier(1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    VkMemoryBarrier idle{};
    idle.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    idle.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    REQUIRE(batch.Add(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, {}, {}, pass_end));
    REQUIRE(batch.Add(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                      idle, {}, {}));
    REQUIRE(batch.count == 2);
    REQUIRE(batch.num_images == 0);
    REQUIRE(batch.src_stages == (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
    REQUIRE(batch.dst_stages ==
            (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT));
    REQUIRE(batch.src_access ==
            (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT));
    REQUIRE(batch.dst_access == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT));
}

TEST_CASE("Barrier batch: two transitions of an image stay apart", "[video_core][barrier_batch]") {
    Vulkan::vk::BarrierBatch batch;
    const auto first = ImageBarrier(1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    const auto other = ImageBarrier(2, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    const auto second =
        ImageBarrier(1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    const auto stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    REQUIRE(batch.Add(stage, stage, {}, {}, first));
    REQUIRE(batch.Add(stage, stage, {}, {}, other));
    REQUIRE_FALSE(batch.Add(stage, stage, {}, {}, second));
    REQUIRE(batch.count == 2);
    REQUIRE(batch.num_images == 2);
}
