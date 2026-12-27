// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_surface.h"

namespace {

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    HeadlessWindow() {
        window_info.type = Core::Frontend::WindowSystemType::Headless;
        UpdateCurrentFramebufferLayout(64, 64);
    }

    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<Core::Frontend::GraphicsContext>();
    }

    bool IsShown() const override {
        return true;
    }
};

VKAPI_ATTR VkResult VKAPI_CALL FailReset(VkDevice, u32, const VkFence*) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL FailSubmit(VkQueue, u32, const VkSubmitInfo*, VkFence) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}

struct CopySubmission {
    static inline PFN_vkQueueSubmit submit;
    static inline std::thread::id thread;
    static inline VkSemaphore waited;
    static inline VkFence signalled;

    static VKAPI_ATTR VkResult VKAPI_CALL Observe(VkQueue queue, u32 count,
                                                  const VkSubmitInfo* infos, VkFence fence) {
        if (count == 1 && infos->waitSemaphoreCount == 2) {
            thread = std::this_thread::get_id();
            waited = infos->pWaitSemaphores[1];
            signalled = fence;
        }
        return submit(queue, count, infos, fence);
    }
};

} // Anonymous namespace

TEST_CASE("Externally submitted frames retire on the presentation fence",
          "[video_core][present_submitted]") {
    using namespace Vulkan;
    HeadlessWindow window;
    auto library = OpenLibrary();
    if (!library) {
        SKIP("No Vulkan library");
    }
    vk::InstanceDispatch dispatch;
    vk::Instance instance;
    vk::SurfaceKHR surface;
    std::optional<Device> device;
    try {
        instance = CreateInstance(*library, dispatch, VK_API_VERSION_1_1);
        surface = CreateSurface(instance, window.GetWindowInfo());
        for (const auto physical : instance.EnumeratePhysicalDevices()) {
            try {
                device.emplace(*instance, vk::PhysicalDevice(physical, dispatch), *surface,
                               dispatch);
                break;
            } catch (const vk::Exception&) {
                continue;
            }
        }
    } catch (const vk::Exception&) {
        SKIP("No headless Vulkan surface");
    }
    if (!device) {
        SKIP("No Vulkan presentation device");
    }

    const bool async = Settings::values.async_presentation.GetValue();
    const bool generate = Settings::values.frame_gen.GetValue();
    SCOPE_EXIT {
        Settings::values.async_presentation.SetValue(async);
        Settings::values.frame_gen.SetValue(generate);
    };
    Settings::values.async_presentation.SetValue(false);
    Settings::values.frame_gen.SetValue(false);
    MemoryAllocator allocator{*device};
    StateTracker tracker;
    Scheduler scheduler{*device, tracker};
    Swapchain swapchain{*surface, *device, scheduler, 64, 64};
    PresentManager presenter{instance, window, *device, allocator, scheduler, swapchain, surface};
    const size_t capacity = presenter.FreeFrames();
    auto& dld = const_cast<vk::DeviceDispatch&>(device->GetDispatchLoader());
    REQUIRE(capacity > 0);
    REQUIRE_FALSE(presenter.UsesPresentThread());

    SECTION("An acquisition or submission failure cannot lose or prematurely reuse a frame") {
        {
            const auto reset = dld.vkResetFences;
            SCOPE_EXIT {
                dld.vkResetFences = reset;
            };
            dld.vkResetFences = FailReset;
            REQUIRE_THROWS_AS(presenter.TryGetRenderFrame(), vk::Exception);
        }
        REQUIRE(presenter.FreeFrames() == capacity);
        Frame* frame = presenter.TryGetRenderFrame();
        REQUIRE(frame != nullptr);
        REQUIRE(frame->present_done.GetStatus() == VK_NOT_READY);
        {
            const auto submit = dld.vkQueueSubmit;
            SCOPE_EXIT {
                dld.vkQueueSubmit = submit;
            };
            dld.vkQueueSubmit = FailSubmit;
            REQUIRE_THROWS_AS(presenter.ReturnFrame(frame), vk::Exception);
        }
        REQUIRE(presenter.FreeFrames() == capacity - 1);
        presenter.ReturnFrame(frame);
        REQUIRE(frame->present_done.Wait(2'000'000'000) == VK_SUCCESS);
        REQUIRE(presenter.FreeFrames() == capacity);
    }

    SECTION("A pending fence does not hide a later ready frame") {
        std::vector<Frame*> held;
        for (size_t i = 0; i < capacity; ++i) {
            auto* frame = presenter.TryGetRenderFrame();
            REQUIRE(frame != nullptr);
            held.push_back(frame);
        }
        REQUIRE(presenter.TryGetRenderFrame() == nullptr);
        for (auto* frame : held) {
            frame->present_spacing = std::chrono::seconds{1};
            frame->game_frame_presents = 3;
            presenter.ReturnFrame(frame);
        }
        presenter.DrainForResize();
        held.front()->present_done.Reset();
        for (size_t i = 1; i < capacity; ++i) {
            Frame* frame = presenter.TryGetRenderFrame();
            REQUIRE(frame == held[i]);
            CHECK(frame->present_spacing.count() == 0);
            CHECK(frame->game_frame_presents == 1);
            CHECK(frame->present_done.GetStatus() == VK_NOT_READY);
        }
        CHECK(presenter.TryGetRenderFrame() == nullptr);
        CHECK(presenter.FreeFrames() == 1);
    }

    SECTION("Both inline and threaded handoffs consume the producer's semaphore") {
        const auto format = presenter.FrameFormat();
        const auto pass = CreateWrappedRenderPass(*device, format, VK_IMAGE_LAYOUT_UNDEFINED);
        for (const bool threaded : {false, true}) {
            if (threaded) {
                presenter.EnablePresentThread();
                presenter.EnablePresentThread();
            }
            REQUIRE(presenter.UsesPresentThread() == threaded);
            auto* frame = presenter.TryGetRenderFrame();
            REQUIRE(frame != nullptr);
            presenter.RecreateFrame(frame, 64, 64, format, format, *pass, false,
                                    threaded ? &allocator : nullptr);
            scheduler.Record([&](vk::CommandBuffer cmd) {
                BeginRenderPass(cmd, *pass, *frame->framebuffer, {64, 64});
                cmd.EndRenderPass();
            });
            scheduler.Finish(*frame->render_ready);
            CopySubmission::submit = dld.vkQueueSubmit;
            CopySubmission::thread = {};
            SCOPE_EXIT {
                dld.vkQueueSubmit = CopySubmission::submit;
            };
            dld.vkQueueSubmit = CopySubmission::Observe;
            presenter.PresentSubmitted(frame);
            presenter.DrainForResize();
            CHECK(CopySubmission::thread != std::thread::id{});
            CHECK((CopySubmission::thread != std::this_thread::get_id()) == threaded);
            CHECK(CopySubmission::waited == *frame->render_ready);
            CHECK(CopySubmission::signalled == *frame->present_done);
            CHECK(frame->present_done.GetStatus() == VK_SUCCESS);
            CHECK(presenter.FreeFrames() == capacity);
        }
    }
}
