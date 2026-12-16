// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <cstring>
#include <new>
#include "video_core/host_shaders/vulkan_nvn_direct_reset_vert_spv.h"
#include "video_core/native_indirect_reset.h"
#include "video_core/nvn_direct/nvn_direct.h"

namespace Vulkan {

inline bool TranslateIndirectReset(const nvn_direct_shader_source& source,
                                   nvn_direct_shader& shader) {
    constexpr size_t header_size = 0x80;
    constexpr auto& program = VideoCommon::NativeIndirectReset::Program;
    if (source.nvn_stage != 0 || source.code_size < header_size + sizeof(program) ||
        std::memcmp(source.code + header_size, program.data(), sizeof(program)) != 0) {
        return false;
    }
    constexpr nvn_direct_shader_desc descriptors[]{
        {.kind = NVN_DIRECT_DESC_STORAGE,
         .vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .binding = 0,
         .count = 1,
         .cbuf_offset = 0x110,
         .indirect_offset = ~0U},
        {.kind = NVN_DIRECT_DESC_RESET_MAP,
         .vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .binding = 1,
         .count = 1,
         .is_written = 1},
    };
    constexpr auto& code = VULKAN_NVN_DIRECT_RESET_VERT_SPV;
    shader.spirv = static_cast<u32*>(std::malloc(sizeof(code)));
    shader.descs = static_cast<nvn_direct_shader_desc*>(std::malloc(sizeof(descriptors)));
    if (!shader.spirv || !shader.descs) {
        throw std::bad_alloc{};
    }
    std::memcpy(shader.spirv, code, sizeof(code));
    std::memcpy(shader.descs, descriptors, sizeof(descriptors));
    shader.spirv_words = std::size(code);
    shader.desc_count = std::size(descriptors);
    return true;
}

} // namespace Vulkan
