// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <vector>

#include "common/assert.h"
#include "common/logging.h"
#include "fmt/format.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/exception.h"
#include "video_core/nx2_refused_shaders.h"

namespace Vulkan {

/// Ocarina programs that hang NVIDIA's Linux driver when their accesses are routed differently (#619)
[[nodiscard]] constexpr bool HangsOnRoutes(u64 shader_hash) noexcept {
    return shader_hash == 0xf98012dc9a4465ffULL || shader_hash == 0xe78efceda31f97a8ULL;
}

/// Keeps the programs of HangsOnRoutes off the storage buffer array, before their info is copied
inline void KeepKnownRouting(Shader::IR::Program& program, u64 shader_hash) {
    if (HangsOnRoutes(shader_hash)) {
        program.info.storage_buffer_array = false;
    }
}

/// The stages whose accesses with one possible buffer go straight to it on NVIDIA. Searching every
/// bound buffer at each access took its driver 9 to 13 s per Ocarina tree pipeline, against 2 s,
/// and up to 4.5 s per vertex and fragment pipeline, against 1 s.
[[nodiscard]] constexpr bool RoutesSingleCandidates(Shader::Stage stage) noexcept {
    return stage == Shader::Stage::Compute || stage == Shader::Stage::Task ||
           stage == Shader::Stage::Mesh || stage == Shader::Stage::VertexB ||
           stage == Shader::Stage::Fragment;
}

inline std::vector<u32> EmitPipelineShader(const Shader::Profile& profile,
                                           const Shader::RuntimeInfo& runtime_info,
                                           Shader::IR::Program& program,
                                           Shader::Backend::Bindings& binding, u64 shader_hash,
                                           std::span<const u32> reference = {},
                                           bool* used_reference = nullptr) {
    Shader::Profile routed_profile;
    const Shader::Profile* used{&profile};
    if (profile.select_global_memory_buffer && RoutesSingleCandidates(program.stage) &&
        !HangsOnRoutes(shader_hash)) {
        routed_profile = profile;
        routed_profile.route_single_candidates = true;
        used = &routed_profile;
    }
    std::vector<u32> code;
    try {
        code = Shader::Backend::SPIRV::EmitSPIRV(*used, runtime_info, program, binding);
    } catch (const Shader::Exception& exception) {
        VideoCore::Nx2RefusedShaders::Get().Note(
            {.shader_hash = shader_hash, .stage = program.stage}, exception.what());
        throw;
    }
    // LICHII_SPV_DUMP=<existing dir>: every emitted module, to read offline
    if (static const char* const directory = std::getenv("LICHII_SPV_DUMP"); directory) {
        const auto path = fmt::format("{}/{:016x}-{}.spv", directory, shader_hash,
                                      static_cast<u32>(program.stage));
        if (std::FILE* const file = std::fopen(path.c_str(), "wb")) {
            std::fwrite(code.data(), sizeof(u32), code.size(), file);
            std::fclose(file);
        }
    }
    const bool replaced{!reference.empty() && !std::ranges::equal(code, reference)};
    if (used_reference) {
        *used_reference = replaced;
    }
    if (replaced) {
        LOG_ERROR(Render_Vulkan,
                  "Nx2Perf async_pipelines: shader {:016x} worker SPIR-V differs; "
                  "using GPU-thread SPIR-V",
                  shader_hash);
        code.assign(reference.begin(), reference.end());
    }
    return code;
}

/// A compute program's SPIR-V, as EmitPipelineShader emits a graphics stage's
inline std::vector<u32> EmitComputeShader(const Shader::Profile& profile,
                                          Shader::IR::Program& program, u64 shader_hash,
                                          std::span<const u32> reference = {},
                                          bool* used_reference = nullptr) {
    Shader::Backend::Bindings binding;
    return EmitPipelineShader(profile, {}, program, binding, shader_hash, reference,
                              used_reference);
}

/// The SPIR-V of a compute program whose pipeline copied the program's info before emitting it
/// (shader cache v2's deferred emission), and, in `uses_cooperative_matrix`, whether that SPIR-V
/// uses cooperative matrices (which need full subgroups). That is the program's after this
/// emission, or, when a `reference` (Nx2Perf::Verify) replaces a differing emission,
/// `reference_info`'s: the program's info as the reference emission left it. The pipeline's own
/// info is not written: the render thread reads it while the emission runs.
inline std::vector<u32> EmitDeferredComputeShader(const Shader::Profile& profile,
                                                  Shader::IR::Program& program, u64 shader_hash,
                                                  bool& uses_cooperative_matrix,
                                                  std::span<const u32> reference = {},
                                                  const Shader::Info* reference_info = nullptr) {
    // A reference that may replace the emission comes with the results it goes with.
    ASSERT(reference.empty() || reference_info != nullptr);
    bool used_reference{};
    std::vector<u32> code{
        EmitComputeShader(profile, program, shader_hash, reference, &used_reference)};
    uses_cooperative_matrix =
        (used_reference && reference_info ? *reference_info : program.info).uses_cooperative_matrix;
    return code;
}

} // namespace Vulkan
