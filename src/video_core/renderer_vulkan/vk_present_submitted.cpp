// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

void PresentManager::EnablePresentThread() {
    if (!use_present_thread) {
        StartPresentThread();
    }
}

Frame* PresentManager::TryGetRenderFrame() {
    std::unique_lock lock{free_mutex, std::try_to_lock};
    if (!lock) {
        return nullptr;
    }
    for (auto it = free_queue.begin(); it != free_queue.end(); ++it) {
        Frame* frame = *it;
        const VkResult status = frame->present_done.GetStatus();
        if (status == VK_NOT_READY) {
            continue;
        }
        if (status == VK_ERROR_DEVICE_LOST) {
            device.ReportLoss();
        }
        vk::Check(status);
        frame->ResetForRender();
        free_queue.erase(it);
        return frame;
    }
    return nullptr;
}

void PresentManager::PresentSubmitted(Frame* frame) {
    if (use_present_thread) {
        std::scoped_lock lock{queue_mutex};
        present_queue.push_back(frame);
        frame_cv.notify_one();
    } else {
        CopyToSwapchain(frame);
        RecycleFrame(frame);
    }
}

void PresentManager::ReturnFrame(Frame* frame) {
    // Acquisition reset present_done. Signal it without waiting on the unused render_ready.
    const VkSubmitInfo submit_info{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
    {
        std::scoped_lock submit_lock{scheduler.submit_mutex};
        vk::Check(device.GetGraphicsQueue().Submit(submit_info, *frame->present_done));
    }
    RecycleFrame(frame);
}

void PresentManager::RecycleFrame(Frame* frame) {
    std::scoped_lock lock{free_mutex};
    free_queue.push_back(frame);
    free_cv.notify_one();
}

void PresentManager::DrainForResize() {
    WaitPresent();
    std::scoped_lock submit_lock{scheduler.submit_mutex};
    vk::Check(device.GetLogical().WaitIdle());
}

void PresentManager::RecreateFrame(Frame* frame, u32 width, u32 height, VkFormat frame_image_format,
                                   VkFormat image_view_format, VkRenderPass rd, bool storage,
                                   MemoryAllocator* allocator) {
    frame->framebuffer = {};
    frame->storage_view = {};
    frame->image_view = {};
    CreateFrame(frame, width, height, frame_image_format, image_view_format, rd, storage,
                allocator ? *allocator : memory_allocator);
}

} // namespace Vulkan
