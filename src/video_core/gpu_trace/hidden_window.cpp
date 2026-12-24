// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#ifdef _WIN32

#include <future>
#include <utility>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "common/logging.h"
#include "video_core/gpu_trace/hidden_window.h"

namespace VideoCommon::GpuTrace {
namespace {
constexpr wchar_t CLASS_NAME[] = L"LichiiGpuReplay";

LRESULT CALLBACK WindowProcedure(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    if (message == WM_DESTROY) {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, wparam, lparam);
}

HWND MakeWindow(u32 width, u32 height) {
    const HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSEXW window_class{};
    window_class.cbSize = sizeof(window_class);
    window_class.lpfnWndProc = WindowProcedure;
    window_class.hInstance = instance;
    window_class.lpszClassName = CLASS_NAME;
    if (RegisterClassExW(&window_class) == 0 && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        return nullptr;
    }
    // Real pixels, whatever the scale of the desktop.
    SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    return CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, CLASS_NAME, L"Lichii GPU replay",
                           WS_POPUP, 0, 0, static_cast<int>(width), static_cast<int>(height),
                           nullptr, nullptr, instance, nullptr);
}
} // Anonymous namespace

HiddenWindow::HiddenWindow(u32 width, u32 height) {
    std::promise<void*> made;
    auto future = made.get_future();
    thread = std::jthread([made = std::move(made), width, height]() mutable {
        const HWND window = MakeWindow(width, height);
        if (window == nullptr) {
            LOG_ERROR(HW_GPU, "GPU trace: no window to replay to (error {})", GetLastError());
        }
        made.set_value(window);
        MSG message;
        while (window != nullptr && GetMessageW(&message, nullptr, 0, 0) > 0) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    });
    handle = future.get();
}

HiddenWindow::~HiddenWindow() {
    if (handle != nullptr) {
        // Its thread destroys it, then ends.
        PostMessageW(static_cast<HWND>(handle), WM_CLOSE, 0, 0);
    }
}

} // namespace VideoCommon::GpuTrace

#endif
