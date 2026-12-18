// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <version>
#if __cpp_lib_chrono >= 201907L
#include <chrono>
#include <exception>
#include <stdexcept>
#endif
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <compare>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <functional>
#include <string_view>
#include <type_traits>
#include <fmt/core.h>

#include "common/settings_enums.h"
#include "common/assert.h"
#include "common/fs/fs_util.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/nextendo.h"
#include "common/settings.h"
#include "common/time_zone.h"

#if defined(__linux__ ) && defined(ARCHITECTURE_arm64)
#include <unistd.h>
#endif

namespace Settings {

// Clang 14 and earlier have errors when explicitly instantiating these classes
#ifndef CANNOT_EXPLICITLY_INSTANTIATE
#define SETTING(TYPE, RANGED) template class Setting<TYPE, RANGED>
#define SWITCHABLE(TYPE, RANGED) template class SwitchableSetting<TYPE, RANGED>

SETTING(AppletMode, false);
SETTING(AudioEngine, false);
SETTING(bool, false);
SETTING(int, false);
SETTING(std::string, false);
SETTING(u16, false);
SWITCHABLE(AnisotropyMode, true);
SWITCHABLE(AntiAliasing, false);
SWITCHABLE(OcarinaRenderScale, false);
SWITCHABLE(OcarinaRenderInput, false);
SWITCHABLE(OcarinaUpscaleOutput, false);
SWITCHABLE(OcarinaUpscaler, false);
SWITCHABLE(OotAntiAliasing, false);
SWITCHABLE(NvidiaDlssQuality, false);
SWITCHABLE(NvidiaDlssPreset, false);
SWITCHABLE(XessQuality, false);
SWITCHABLE(HdrMode, false);
SWITCHABLE(HdrSwapchain, false);
SWITCHABLE(AspectRatio, true);
SWITCHABLE(AstcDecodeMode, true);
SWITCHABLE(AstcRecompression, true);
SWITCHABLE(AudioMode, true);
SWITCHABLE(CpuBackend, true);
SWITCHABLE(CpuAccuracy, true);
SWITCHABLE(FullscreenMode, true);
SWITCHABLE(GpuAccuracy, true);
SWITCHABLE(Language, true);
SWITCHABLE(MemoryLayout, true);
SWITCHABLE(NvdecEmulation, false);
SWITCHABLE(Region, true);
SWITCHABLE(RendererBackend, true);
SWITCHABLE(ScalingFilter, false);
SWITCHABLE(FrameGenType, false);
SWITCHABLE(SpirvOptimizeMode, true);
SWITCHABLE(TimeZone, true);
SETTING(VSyncMode, true);
SWITCHABLE(bool, false);
SWITCHABLE(int, false);
SWITCHABLE(int, true);
SWITCHABLE(s64, false);
SWITCHABLE(u16, true);
SWITCHABLE(u32, false);
SWITCHABLE(u8, false);
SWITCHABLE(u8, true);

// Used in UISettings
// TODO see if we can move this to uisettings.cpp
SWITCHABLE(ConfirmStop, true);

#undef SETTING
#undef SWITCHABLE
#endif

Values values;

namespace {
std::atomic<u32> nvidia_dlss_runtime_options{};
std::atomic<u32> applied_ocarina_render_scale{};
}

void RefreshNvidiaDlssRuntimeSettings() {
    nvidia_dlss_runtime_options.store(
        static_cast<u32>(values.nvidia_dlss_quality.GetValue()) |
            (static_cast<u32>(values.nvidia_dlss_preset.GetValue()) << 8),
        std::memory_order_relaxed);
}

std::optional<NvidiaDlssQuality> OcarinaDlssRenderScale() {
    const auto quality = values.nvidia_dlss_quality.GetValue();
    if (!values.nvidia_dlss.GetValue() || !IsDockedMode() ||
        (quality != NvidiaDlssQuality::Balanced && quality != NvidiaDlssQuality::Performance &&
         quality != NvidiaDlssQuality::UltraPerformance)) {
        return std::nullopt;
    }
    return quality;
}

void SetAppliedOcarinaRenderScale(std::optional<OcarinaRenderScale> scale) {
    applied_ocarina_render_scale.store(scale ? static_cast<u32>(*scale) + 1 : 0,
                                       std::memory_order_relaxed);
}

std::optional<OcarinaRenderScale> AppliedOcarinaRenderScale() {
    const u32 value = applied_ocarina_render_scale.load(std::memory_order_relaxed);
    if (value == 0) {
        return std::nullopt;
    }
    return static_cast<OcarinaRenderScale>(value - 1);
}

OcarinaResolution OcarinaRenderInputResolution() {
    switch (values.ocarina_render_input.GetValue()) {
    case OcarinaRenderInput::P540:
        return {960, 540};
    case OcarinaRenderInput::P720:
        return {1280, 720};
    case OcarinaRenderInput::P900:
        return {1600, 900};
    case OcarinaRenderInput::P1080:
        return {1920, 1080};
    case OcarinaRenderInput::P1440:
        return {2560, 1440};
    case OcarinaRenderInput::Custom: {
        return OcarinaCustomRenderInputResolution(
            values.ocarina_custom_input_width.GetValue());
    }
    case OcarinaRenderInput::Legacy:
    default:
        return OcarinaRenderScaleInputResolution(
            AppliedOcarinaRenderScale().value_or(OcarinaRenderScale::Scale100));
    }
}

OcarinaResolution OcarinaRenderScaleInputResolution(OcarinaRenderScale scale) {
    const bool docked = IsDockedMode();
    switch (scale) {
    case OcarinaRenderScale::Scale87:
        return docked ? OcarinaResolution{2230, 1254} : OcarinaResolution{1673, 941};
    case OcarinaRenderScale::Scale75:
        return docked ? OcarinaResolution{1920, 1080} : OcarinaResolution{1440, 810};
    case OcarinaRenderScale::Scale625:
        return docked ? OcarinaResolution{1600, 900} : OcarinaResolution{1200, 675};
    case OcarinaRenderScale::Scale50:
        return docked ? OcarinaResolution{1280, 720} : OcarinaResolution{960, 540};
    case OcarinaRenderScale::Scale375:
        return docked ? OcarinaResolution{960, 540} : OcarinaResolution{720, 405};
    case OcarinaRenderScale::ScaleCustom:
        return OcarinaCustomRenderInputResolution(values.ocarina_custom_input_width.GetValue());
    case OcarinaRenderScale::Scale100:
    case OcarinaRenderScale::Automatic:
    default:
        return docked ? OcarinaResolution{2560, 1440} : OcarinaResolution{1920, 1080};
    }
}

OcarinaResolution OcarinaCustomRenderInputResolution(u32 width) {
    width = std::clamp(width, 640U, 3840U);
    const f32 scale = std::clamp(static_cast<f32>(width) / 2560.0f, 0.25f, 1.0f);
    const u32 effective_scale_bits = (std::bit_cast<u32>(scale) >> 16) << 16;
    const f32 effective_scale = std::bit_cast<f32>(effective_scale_bits);
    return {static_cast<u32>(std::lround(2560.0f * effective_scale)),
            static_cast<u32>(std::lround(1440.0f * effective_scale))};
}

OcarinaResolution OcarinaUpscaleOutputResolution(u32 window_width, u32 window_height) {
    switch (values.ocarina_upscale_output.GetValue()) {
    case OcarinaUpscaleOutput::P1080:
        return {1920, 1080};
    case OcarinaUpscaleOutput::P1440:
        return {2560, 1440};
    case OcarinaUpscaleOutput::P2160:
        return {3840, 2160};
    case OcarinaUpscaleOutput::Custom:
        return {std::clamp(values.ocarina_custom_output_width.GetValue(), 960U, 7680U),
                std::clamp(values.ocarina_custom_output_height.GetValue(), 540U, 4320U)};
    case OcarinaUpscaleOutput::MatchWindow:
    case OcarinaUpscaleOutput::Legacy:
    default:
        return {window_width, window_height};
    }
}

NvidiaDlssRuntimeSettings GetNvidiaDlssRuntimeSettings() {
    const u32 options = nvidia_dlss_runtime_options.load(std::memory_order_relaxed);
    return {static_cast<NvidiaDlssQuality>(options & 0xff),
            static_cast<NvidiaDlssPreset>((options >> 8) & 0xff)};
}

std::string GetTimeZoneString(TimeZone time_zone) {
    const auto time_zone_index = static_cast<std::size_t>(time_zone);
    ASSERT(time_zone_index < Common::TimeZone::GetTimeZoneStrings().size());

    std::string location_name;
    if (time_zone_index == 0) { // Auto
#if __cpp_lib_chrono >= 201907L && !defined(MINGW)
        // Disabled for MinGW -- tzdb always returns Etc/UTC
        try {
            const struct std::chrono::tzdb& time_zone_data = std::chrono::get_tzdb();
            const std::chrono::time_zone* current_zone = time_zone_data.current_zone();
            std::string_view current_zone_name = current_zone->name();
            location_name = current_zone_name;
        } catch (std::runtime_error& runtime_error) {
            // VCRUNTIME will throw a runtime_error if the operating system's selected time zone
            // cannot be found
            location_name = Common::TimeZone::FindSystemTimeZone();
            LOG_WARNING(Common,
                        "Error occurred when trying to determine system time zone:\n{}\nFalling "
                        "back to hour offset \"{}\"",
                        runtime_error.what(), location_name);
        }
#else
        location_name = Common::TimeZone::FindSystemTimeZone();
#endif
    } else {
        location_name = Common::TimeZone::GetTimeZoneStrings()[time_zone_index];
    }
    return location_name;
}

void LogSettings() {
    std::deque<std::string> settings_list;
    for (auto& [category, settings] : values.linkage.by_category) {
        for (const auto& setting : settings) {
            // Hide the token secret, for security reasons.
            if (setting->Id() != values.eden_token.Id()) {
                auto const is_default = setting->ToString() == setting->DefaultToString();
                auto const name = fmt::format(
                    "{:c}{:c} {}.{}",
                    is_default ? '-' : 'M',
                    setting->UsingGlobal() ? '-' : 'C', TranslateCategory(category),
                    setting->GetLabel());
                if (is_default)
                    settings_list.push_back(fmt::format("{}: {}", name, setting->Canonicalize()));
                else
                    settings_list.push_front(fmt::format("{}: {}", name, setting->Canonicalize()));
            }
        }
    }
    LOG_INFO(Config, "Eden Configuration:");
    for (auto const& e : settings_list)
        LOG_INFO(Config, "{}", e);
#define LOG_PATH(NAME) \
    LOG_INFO(Config, #NAME ": {}", Common::FS::PathToUTF8String(Common::FS::GetEdenPath(Common::FS::EdenPath::NAME)))
    LOG_PATH(CacheDir);
    LOG_PATH(ConfigDir);
    LOG_PATH(LoadDir);
    LOG_PATH(NANDDir);
    LOG_PATH(SaveDir);
    LOG_PATH(SDMCDir);
#undef LOG_PATH
}

bool GetDebugKnobAt(u8 i) {
    return (values.debug_knobs.GetValue() & (1 << (i & 0xF))) != 0;
}

void UpdateGPUAccuracy() {
    values.current_gpu_accuracy = values.gpu_accuracy.GetValue();
}

bool IsGPULevelHigh() {
    return values.current_gpu_accuracy == GpuAccuracy::High;
}

bool IsDMALevelDefault() {
    return values.dma_accuracy.GetValue() == DmaAccuracy::Default;
}

bool IsDMALevelSafe() {
    return values.dma_accuracy.GetValue() == DmaAccuracy::Safe;
}

bool IsGPUFenceBehaviorDefault() {
    return values.gpu_fence_behavior.GetValue() == GpuFenceBehavior::Default;
}

bool IsGPUFenceBehaviorBalanced() {
    return values.gpu_fence_behavior.GetValue() == GpuFenceBehavior::Balanced;
}

bool IsGPUFenceBehaviorAccurate() {
    return values.gpu_fence_behavior.GetValue() == GpuFenceBehavior::Accurate;
}

bool IsFastmemEnabled() {
    if (values.cpu_accuracy.GetValue() == Settings::CpuAccuracy::Debugging)
        return bool(values.cpuopt_fastmem);
    else if (values.cpu_accuracy.GetValue() == CpuAccuracy::Unsafe)
        return bool(values.cpuopt_unsafe_host_mmu);
#if defined(__linux__) && defined(ARCHITECTURE_arm64)
    // Only 4kb systems support host MMU right now
    // TODO: Support this
    return getpagesize() == 4096;
#elif !defined(__APPLE__) && !defined(__ANDROID__) && !defined(_WIN32) && !defined(__linux__) && !defined(__FreeBSD__)
    return false;
#else
    return true;
#endif
}

static bool is_nce_enabled = false;

void SetNceEnabled(bool enabled) {
    is_nce_enabled = enabled;
}

bool IsNceEnabled() {
    return is_nce_enabled;
}

static std::optional<u16> gdbstub_launch_port;

void SetGdbStubLaunchPort(u16 port) {
    gdbstub_launch_port = port;
}

bool IsGdbStubEnabled() {
    return gdbstub_launch_port.has_value() || values.use_gdbstub.GetValue();
}

u16 GdbStubPort() {
    return gdbstub_launch_port.value_or(values.gdbstub_port.GetValue());
}

static u64 current_program_id = 0;

void SetCurrentProgramID(u64 program_id) {
    current_program_id = program_id;
}

u64 GetCurrentProgramID() {
    return current_program_id;
}

static bool current_program_is_switch2 = false;

void SetCurrentProgramIsSwitch2(bool is_switch2) {
    current_program_is_switch2 = is_switch2;
}

bool ReactiveFlushing() {
    return values.use_reactive_flushing.GetValue() || values.force_reactive_flushing;
}

bool SkipCpuInnerInvalidation() {
    return values.skip_cpu_inner_invalidation.GetValue() && !values.keep_cpu_inner_invalidation;
}

bool CurrentProgramIsSwitch2() {
    return current_program_is_switch2;
}

static std::optional<AstcRecompression> astc_recompression_override;

AstcRecompression GetAstcRecompression() {
    return astc_recompression_override.value_or(values.astc_recompression.GetValue());
}

void SetAstcRecompressionOverride(std::optional<AstcRecompression> recompression) {
    astc_recompression_override = recompression;
}

bool IsDockedMode() {
    return values.use_docked_mode.GetValue() == Settings::ConsoleMode::Docked;
}

float Volume() {
    if (values.audio_muted) {
        return 0.0f;
    }
    return values.volume.GetValue() / static_cast<f32>(values.volume.GetDefault());
}

const char* TranslateCategory(Category category) {
    switch (category) {
    case Category::Android:
        return "Android";
    case Category::Audio:
        return "Audio";
    case Category::Core:
        return "Core";
    case Category::Cpu:
    case Category::CpuDebug:
    case Category::CpuUnsafe:
        return "Cpu";
    case Category::Overlay:
        return "Overlay";
    case Category::Renderer:
    case Category::RendererAdvanced:
    case Category::RendererHacks:
    case Category::RendererDebug:
    case Category::RendererExtensions:
        return "Renderer";
    case Category::System:
    case Category::SystemAudio:
        return "System";
    case Category::DataStorage:
        return "Data Storage";
    case Category::Debugging:
    case Category::DebuggingGraphics:
        return "Debugging";
    case Category::GpuDriver:
        return "GpuDriver";
    case Category::LibraryApplet:
        return "LibraryApplet";
    case Category::Miscellaneous:
        return "Miscellaneous";
    case Category::Network:
        return "Network";
    case Category::WebService:
        return "WebService";
    case Category::AddOns:
        return "DisabledAddOns";
    case Category::Controls:
        return "Controls";
    case Category::Ui:
    case Category::UiGeneral:
        return "UI";
    case Category::UiAudio:
        return "UiAudio";
    case Category::UiLayout:
        return "UILayout";
    case Category::UiGameList:
        return "UIGameList";
    case Category::Screenshots:
        return "Screenshots";
    case Category::Shortcuts:
        return "Shortcuts";
    case Category::Multiplayer:
        return "Multiplayer";
    case Category::Services:
        return "Services";
    case Category::Paths:
        return "Paths";
    case Category::MaxEnum:
        break;
    }
    return "Miscellaneous";
}

void TranslateResolutionInfo(ResolutionSetup setup, ResolutionScalingInfo& info) {
    info.downscale = false;
    switch (setup) {
    case ResolutionSetup::Res1_4X:
        info.up_scale = 1;
        info.down_shift = 2;
        info.downscale = true;
        break;
    case ResolutionSetup::Res1_2X:
        info.up_scale = 1;
        info.down_shift = 1;
        info.downscale = true;
        break;
    case ResolutionSetup::Res3_4X:
        info.up_scale = 3;
        info.down_shift = 2;
        info.downscale = true;
        break;
    case ResolutionSetup::Res1X:
        info.up_scale = 1;
        info.down_shift = 0;
        break;
    case ResolutionSetup::Res3_2X:
        info.up_scale = 3;
        info.down_shift = 1;
        break;
    case ResolutionSetup::Res5_4X:
        info.up_scale = 5;
        info.down_shift = 2;
        break;
    case ResolutionSetup::Res2X:
        info.up_scale = 2;
        info.down_shift = 0;
        break;
    case ResolutionSetup::Res3X:
        info.up_scale = 3;
        info.down_shift = 0;
        break;
    case ResolutionSetup::Res4X:
        info.up_scale = 4;
        info.down_shift = 0;
        break;
    case ResolutionSetup::Res5X:
        info.up_scale = 5;
        info.down_shift = 0;
        break;
    case ResolutionSetup::Res6X:
        info.up_scale = 6;
        info.down_shift = 0;
        break;
    case ResolutionSetup::Res7X:
        info.up_scale = 7;
        info.down_shift = 0;
        break;
    case ResolutionSetup::Res8X:
        info.up_scale = 8;
        info.down_shift = 0;
        break;
    default:
        UNREACHABLE();
    }
    info.up_factor = static_cast<f32>(info.up_scale) / (1U << info.down_shift);
    info.down_factor = static_cast<f32>(1U << info.down_shift) / info.up_scale;
    info.active = info.up_scale != 1 || info.down_shift != 0;
}

bool ResolutionScaleLockedTo1X(u64 program_id) {
    switch (program_id) {
    case 0x01003BC0000A0000ULL:
    case 0x0100F8F0000A2000ULL:
    case 0x01003C700009C000ULL:
    case 0x0100C2500FC20000ULL:
        return true;
    default:
        return false;
    }
}

void Values::UpdateRescalingInfo(u64 program_id) {
    const auto setup =
        ResolutionScaleLockedTo1X(program_id) ? ResolutionSetup::Res1X : resolution_setup.GetValue();
    TranslateResolutionInfo(setup, resolution_info);
}

u32 FrameGenMultiplier() {
    return std::clamp(values.frame_gen_multiplier.GetValue(), MIN_FRAME_GEN_MULTIPLIER,
                      MAX_FRAME_GEN_MULTIPLIER);
}

size_t FrameGenGenerations() {
    if (!values.frame_gen.GetValue()) {
        return 0;
    }
    return FrameGenMultiplier() - 1;
}

size_t FrameGenMaxGenerations() {
    if (!values.frame_gen.GetValue()) {
        return 0;
    }
    if (values.frame_gen_target_rate.GetValue() != 0) {
        return MAX_FRAME_GEN_MULTIPLIER - 1;
    }
    return FrameGenMultiplier() - 1;
}

void RestoreGlobalState(bool is_powered_on) {
    // If a game is running, DO NOT restore the global settings state
    if (is_powered_on) {
        return;
    }

    for (const auto& reset : values.linkage.restore_functions) {
        reset();
    }

    // Reset per-game flags
    values.use_squashed_iterated_blend = false;
}

static bool configuring_global = true;

bool IsConfiguringGlobal() {
    return configuring_global;
}

void SetConfiguringGlobal(bool is_global) {
    configuring_global = is_global;
}

bool OnlineSpeedLocked() {
    return Common::Nextendo::GameSpeedLocked();
}

bool SpeedLimitEnabled() {
    return OnlineSpeedLocked() || values.use_speed_limit.GetValue();
}

u16 SpeedLimit() {
    if (OnlineSpeedLocked()) {
        return 100;
    }
    switch (SpeedMode(values.current_speed_mode)) {
    case SpeedMode::Standard:
        return values.speed_limit.GetValue();
    case SpeedMode::Turbo:
        return values.turbo_speed_limit.GetValue();
    case SpeedMode::Slow:
        return values.slow_speed_limit.GetValue();
    default:
        UNIMPLEMENTED();
    }

    return 100;
}

void SetSpeedLimitEnabled(bool enabled) {
    if (!OnlineSpeedLocked()) {
        values.use_speed_limit.SetValue(enabled);
    }
}

void SetSpeedMode(const SpeedMode& mode) {
    if (OnlineSpeedLocked()) {
        return;
    }
    values.current_speed_mode.SetValue(mode);

    switch (mode) {
    case SpeedMode::Turbo:
    case SpeedMode::Slow:
        values.use_speed_limit.SetValue(true);
        break;
    case SpeedMode::Standard:
    default:
        break;
    }
}

void ToggleStandardMode() {
    SetSpeedLimitEnabled(!SpeedLimitEnabled());
    SetSpeedMode(SpeedMode::Standard);
}

void ToggleTurboMode() {
    if (values.current_speed_mode.GetValue() != SpeedMode::Turbo)
        SetSpeedMode(SpeedMode::Turbo);
    else
        SetSpeedMode(SpeedMode::Standard);
}

void ToggleSlowMode() {
    if (values.current_speed_mode.GetValue() != SpeedMode::Slow)
        SetSpeedMode(SpeedMode::Slow);
    else
        SetSpeedMode(SpeedMode::Standard);
}

CpuClock GuestCpuClock() {
    // Switch 2 titles turn counter ticks into time with a fixed frequency, so a scaled counter
    // runs their game time fast (Ocarina of Time: Link moves about 1.7x fast on Boost, #317).
    if (Common::Nextendo::GameOnlineSupported() || CurrentProgramIsSwitch2()) {
        return CpuClock::Normal;
    }
    return values.cpu_clock.GetValue();
}

bool SyncCoreSpeedEnabled() {
    return !Common::Nextendo::GameOnlineSupported() && values.sync_core_speed.GetValue();
}

FramePacingMode HostFramePacingMode() {
    return OnlineSpeedLocked() ? FramePacingMode::Target_Auto : values.frame_pacing_mode.GetValue();
}

u32 HostFrameRateCap(bool switch_2) {
    switch (HostFramePacingMode()) {
    case FramePacingMode::Target_30:
        return 30;
    case FramePacingMode::Target_60:
        return 60;
    case FramePacingMode::Target_90:
        return 90;
    case FramePacingMode::Target_120:
        return 120;
    case FramePacingMode::Target_Auto:
        break;
    }
    return switch_2 || OnlineSpeedLocked() ? 0 : values.fps_limit.GetValue();
}

bool IsOpenGL() {
    const auto backend = Settings::values.renderer_backend.GetValue();
    switch (backend) {
    case RendererBackend::OpenGL_GLSL:
    case RendererBackend::OpenGL_GLASM:
    case RendererBackend::OpenGL_SPIRV:
        return true;
    default:
        return false;
    }
}

} // namespace Settings
