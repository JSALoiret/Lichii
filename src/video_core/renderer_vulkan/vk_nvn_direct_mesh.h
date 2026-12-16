// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <bit>

#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/attribute.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nvn_direct/nvn_direct.h"

namespace Vulkan {

inline u32 DirectMeshOutputs(const Shader::MeshInfo& mesh, bool supports_layer,
                             nvn_direct_shader& shader) {
    using namespace Shader::IR;
    for (const u32 line : mesh.vertex_lines) {
        const Attribute attribute{line};
        if (IsGeneric(attribute)) {
            shader.mesh_generics |= 1U << GenericAttributeIndex(attribute);
        }
    }
    bool writes_id{};
    for (const u32 line : mesh.primitive_lines) {
        const Attribute attribute{line};
        if (IsGeneric(attribute)) {
            shader.per_primitive_outputs |= 1U << GenericAttributeIndex(attribute);
        } else if (attribute == Attribute::PrimitiveId) {
            writes_id = true;
        } else if (attribute != Attribute::Layer || !supports_layer) {
            throw Shader::RuntimeError("Unsupported Direct mesh per-primitive output {}", line);
        }
    }
    if (shader.mesh_generics & shader.per_primitive_outputs) {
        throw Shader::RuntimeError("Direct mesh generic written per vertex and per primitive");
    }
    if (!writes_id) {
        return ~0U;
    }
    const u32 used = shader.mesh_generics | shader.per_primitive_outputs;
    if (used == ~0U) {
        throw Shader::RuntimeError("No free Direct mesh location for PrimitiveId");
    }
    const u32 location = std::countr_one(used);
    shader.primitive_id_slot = location + 1;
    return location;
}

} // namespace Vulkan
