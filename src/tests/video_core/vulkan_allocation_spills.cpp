// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "common/literals.h"
#include "common/memory_numbers.h"
#include "common/scope_exit.h"
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

TEST_CASE("Vulkan counts only device-local requests placed on host memory",
          "[vulkan_allocation_spills]") {
    using namespace Common::Literals;
    using Vulkan::AllocationKind;
    Vulkan::AllocationSpills spills;
    CHECK_FALSE(Vulkan::CountSpill(spills, AllocationKind::PoolBuffer, true,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1_MiB));
    CHECK_FALSE(Vulkan::CountSpill(spills, AllocationKind::PoolBuffer, true,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                   1_MiB));
    CHECK_FALSE(Vulkan::CountSpill(spills, AllocationKind::Staging, false,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 1_MiB));
    CHECK_FALSE(Vulkan::CountSpill(spills, AllocationKind::Count, true, 0, 1_MiB));
    CHECK(Vulkan::CountSpill(spills, AllocationKind::StorageImage, true,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             3_MiB));
    CHECK(Vulkan::CountSpill(spills, AllocationKind::StorageImage, true, 0, 4_GiB));
    const auto index = [](AllocationKind kind) { return static_cast<size_t>(kind); };
    CHECK(spills.count[index(AllocationKind::StorageImage)].load() == 2);
    CHECK(spills.bytes[index(AllocationKind::StorageImage)].load() == 4_GiB + 3_MiB);
    CHECK(spills.count[index(AllocationKind::PoolBuffer)].load() == 0);
    CHECK(spills.count[index(AllocationKind::Staging)].load() == 0);
    CHECK(std::string_view{Vulkan::AllocationKindName(AllocationKind::Shadow)} == "shadows");
}

TEST_CASE("Vulkan keeps secondary allocations out of the device's pools",
          "[vulkan_allocation_spills]") {
    using namespace Common::Literals;
    using Vulkan::AllocationKind;
    using Vulkan::MemoryUsage;
    VideoCore::Tests::VulkanTestDevice test;
    const auto& device = *test.device;
    const VmaAllocator secondary = device.CreateThreadSafeAllocator();
    SCOPE_EXIT { vmaDestroyAllocator(secondary); };
    REQUIRE(secondary != device.GetAllocator());
    const auto allocations = [](VmaAllocator vma) {
        VmaTotalStatistics stats{};
        vmaCalculateStatistics(vma, &stats);
        return stats.total.statistics.allocationCount;
    };
    const auto original = allocations(device.GetAllocator());
    Vulkan::AllocationSpills spills;
    Vulkan::MemoryAllocator allocator{device, secondary};
    VkBufferCreateInfo buffer_ci{};
    buffer_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_ci.size = 64_KiB;
    buffer_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkImageCreateInfo image_ci{};
    image_ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_ci.imageType = VK_IMAGE_TYPE_2D;
    image_ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    image_ci.extent = {32, 32, 1};
    image_ci.mipLevels = 1;
    image_ci.arrayLayers = 1;
    image_ci.samples = VK_SAMPLE_COUNT_1_BIT;
    image_ci.usage = VK_IMAGE_USAGE_STORAGE_BIT;
    for (bool strict : {false, true}) {
        allocator.TrackSpills(&spills, strict);
        const auto plain = allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
        const auto tagged = allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal,
                                                   AllocationKind::PoolBuffer);
        const auto image = allocator.CreateImage(image_ci, false, AllocationKind::StorageImage);
        CHECK(allocations(secondary) == 3);
        CHECK(allocations(device.GetAllocator()) == original);
    }
    CHECK(allocations(secondary) == 0);
}
