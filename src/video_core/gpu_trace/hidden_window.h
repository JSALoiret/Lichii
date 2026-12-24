// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef _WIN32

#include <thread>

#include "common/common_types.h"

namespace VideoCommon::GpuTrace {

/// A window that is never shown, for a replay on Windows: its drivers have no
/// VK_EXT_headless_surface. It lives on a thread of its own that answers its messages, since a
/// driver sends some while it makes a swapchain.
class HiddenWindow {
public:
    HiddenWindow(u32 width, u32 height);
    ~HiddenWindow();

    HiddenWindow(const HiddenWindow&) = delete;
    HiddenWindow& operator=(const HiddenWindow&) = delete;

    /// The HWND, nullptr when the window could not be made.
    [[nodiscard]] void* Handle() const {
        return handle;
    }

private:
    void* handle{};
    std::jthread thread;
};

} // namespace VideoCommon::GpuTrace

#endif
