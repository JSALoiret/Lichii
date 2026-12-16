// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <bit>
#include <vector>
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "nvn_mesh.h"
#include "video_core/renderer_vulkan/vk_nvn_direct_mesh.h"
#include "video_core/renderer_vulkan/vk_nvn_direct_reset.h"

extern "C" void prepare_reset_program(uint8_t* code) {
    const auto& program = VideoCommon::NativeIndirectReset::Program;
    std::memcpy(code + 0x80, program.data(), sizeof(program));
}

extern "C" int emit_reset(const nvn_direct_shader_source* source, nvn_direct_shader* shader) {
    return Vulkan::TranslateIndirectReset(*source, *shader);
}

static constexpr Shader::IR::Attribute PrimitiveLines[]{
    Shader::IR::Attribute::Generic0X, Shader::IR::Attribute::Generic1X,
    Shader::IR::Attribute::Generic3X, Shader::IR::Attribute::Generic3Y};

extern "C" void emit_primitive_pixel(nvn_direct_shader* shader,
                                     const nvn_direct_shader_source* source) {
    using namespace Shader;
    ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::Program program;
    program.stage = Stage::Fragment;
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    program.syntax_list = {{{.block = &block}, IR::AbstractSyntaxNode::Type::Block},
                           {{}, IR::AbstractSyntaxNode::Type::Return}};
    program.info.stores_frag_color[0] = true;
    IR::IREmitter ir{block};
    ir.Prologue();
    for (u32 i = 0; i < 4; ++i) {
        if (i == 0 && source->primitive_id_slot) {
            program.info.loads.Set(IR::Attribute::PrimitiveId, true);
            const auto id = ir.GetAttributeU32(IR::Attribute::PrimitiveId);
            const auto red = ir.Select(ir.IEqual(id, ir.Imm32(17)), ir.Imm32(1.f), ir.Imm32(0.f));
            ir.SetFragColor(0, i, IR::F32{red});
            continue;
        }
        program.info.loads.Set(PrimitiveLines[i], true);
        ir.SetFragColor(0, i, ir.GetAttribute(PrimitiveLines[i]));
    }
    ir.Epilogue();
    Profile profile;
    profile.supported_spirv = 0x00010500;
    RuntimeInfo runtime;
    runtime.previous_stage_stores.mask.set();
    runtime.per_primitive_generics = source->per_primitive_inputs;
    runtime.per_primitive_flat = source->mesh_emulation != 0;
    if (source->primitive_id_slot) {
        runtime.primitive_id_location = source->primitive_id_slot - 1;
    }
    Backend::Bindings bindings;
    static std::vector<u32> variants[2];
    auto& code = variants[source->primitive_id_slot != 0];
    if (code.empty()) {
        code = Backend::SPIRV::EmitSPIRV(profile, runtime, program, bindings);
    }
    shader->spirv = code.data();
    shader->spirv_words = code.size();
    shader->input_mask = 0xb;
    shader->output_mask = 1;
}

extern "C" void emit_task(nvn_direct_shader* shader, uint32_t first_binding, int indirect,
                          int volume) {
    using namespace Shader;
    ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::Program program;
    program.stage = Stage::Task;
    program.workgroup_size = {1, 1, 1};
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    program.syntax_list = {{{.block = &block}, IR::AbstractSyntaxNode::Type::Block},
                           {{}, IR::AbstractSyntaxNode::Type::Return}};
    program.mesh.payload_words = 32;
    program.info.is_task = true;
    program.info.uses_workgroup_id = true;
    program.info.uses_local_invocation_id = true;
    IR::IREmitter ir{block};
    ir.Prologue();
    const auto group = ir.WorkgroupIdX();
    auto active = ir.IEqual(group, ir.Imm32(9));
    if (volume) {
        program.info.constant_buffer_descriptors = {{0, 1}};
        program.info.used_constant_buffer_types = IR::Type::U32;
        const auto x = ir.GetCbuf(ir.Imm32(0), ir.Imm32(0x8e0));
        active = ir.LogicalAnd(active, ir.IEqual(x, ir.Imm32(2)));
    }
    ir.IsbeWriteAttribute(ir.Imm32(4), IR::U32{ir.Select(active, ir.Imm32(2), ir.Imm32(0))});
    ir.IsbeWriteAttribute(ir.Imm32(8), group);
    ir.Epilogue();
    Profile profile;
    profile.supported_spirv = 0x00010500;
    profile.unified_descriptor_binding = true;
    RuntimeInfo runtime;
    runtime.mesh_as_compute = true;
    runtime.mesh_base_from_output = indirect != 0;
    runtime.mesh_output_binding = first_binding + NVN_DIRECT_MESH_OUTPUT_SLOT;
    runtime.mesh_task_payload_binding = first_binding + NVN_DIRECT_TASK_PAYLOAD_SLOT;
    runtime.mesh_task_payload_stride = program.mesh.payload_words;
    Backend::Bindings bindings;
    bindings.unified = first_binding;
    static std::vector<u32> variants[2][2];
    auto& code = variants[indirect][volume];
    if (code.empty()) {
        code = Backend::SPIRV::EmitSPIRV(profile, runtime, program, bindings);
    }
    static auto dist = Backend::SPIRV::EmitMeshEmulationDistribution(
        profile, Backend::SPIRV::MeshDistribution::DedicatedOutputIndirect);
    static nvn_direct_shader_desc buffers[]{
        {.kind = NVN_DIRECT_DESC_CBUF, .vk_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .binding = static_cast<u16>(first_binding), .count = 1},
        {.kind = NVN_DIRECT_DESC_TASK_PAYLOAD, .vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .binding = static_cast<u16>(runtime.mesh_task_payload_binding), .count = 1, .is_written = 1},
        {.kind = NVN_DIRECT_DESC_TASK_INPUT, .vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .binding = static_cast<u16>(runtime.mesh_output_binding), .count = 1}};
    shader->spirv = code.data();
    shader->spirv_words = code.size();
    shader->descs = buffers + !volume;
    shader->desc_count = (indirect ? 2 : 1) + volume;
    shader->local[0] = shader->local[1] = shader->local[2] = 1;
    shader->task_distribution = dist.data();
    shader->task_distribution_words = dist.size();
    shader->task_payload_words = program.mesh.payload_words;
}

extern "C" void emit_triangle(nvn_direct_shader* shader, int indirect, int primitive, int task,
                              int volume) {
    using namespace Shader;
    namespace SPIRV = Shader::Backend::SPIRV;
    ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::Program program;
    program.stage = Stage::Mesh;
    program.workgroup_size = {1, 1, 1};
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    program.syntax_list = {{{.block = &block}, IR::AbstractSyntaxNode::Type::Block},
                           {{}, IR::AbstractSyntaxNode::Type::Return}};
    program.mesh.max_vertices = primitive ? 128 : 3;
    program.mesh.max_primitives = primitive ? 64 : 1;
    program.mesh.topology = 4;
    program.mesh.payload_words = task ? 32 : 0;
    for (const auto attribute : {IR::Attribute::PositionX, IR::Attribute::PositionY,
                                 IR::Attribute::PositionZ, IR::Attribute::PositionW,
                                 IR::Attribute::Generic0X, IR::Attribute::Generic0Y,
                                 IR::Attribute::Generic0Z, IR::Attribute::Generic0W}) {
        if (!primitive || !IR::IsGeneric(attribute)) {
            program.mesh.vertex_lines.push_back(static_cast<u32>(attribute));
        }
    }
    if (primitive) {
        for (const auto attribute : PrimitiveLines) {
            program.mesh.primitive_lines.push_back(static_cast<u32>(attribute));
        }
        if (primitive == 2) {
            program.mesh.primitive_lines.push_back(static_cast<u32>(IR::Attribute::PrimitiveId));
            program.mesh.primitive_lines.push_back(static_cast<u32>(IR::Attribute::Layer));
        }
    }
    program.info.is_mesh = true;
    program.info.uses_workgroup_id = true;
    program.info.uses_local_invocation_id = true;
    IR::IREmitter ir{block};
    ir.Prologue();
    const auto group = ir.IsbeRead(ir.Imm32(task ? 8 : 0));
    for (u32 vertex = 0; vertex < 3; ++vertex) {
        const float values[]{vertex == 1 ? 3.f : -1.f, vertex == 2 ? 3.f : -1.f, 0.5f, 1.f,
                             0.f, 1.f, 0.f, 1.f};
        for (u32 line = 0; line < program.mesh.vertex_lines.size(); ++line) {
            ir.IsbeWriteAttribute(ir.Imm32((32 * line + vertex) * 4),
                                  ir.Imm32(std::bit_cast<u32>(values[line])));
        }
        ir.IsbeWriteMapU8(ir.Imm32(4 + vertex), ir.Imm32(vertex));
    }
    if (primitive) {
        for (u32 line = 0; line < 4; ++line) {
            ir.IsbeWriteAttribute(ir.Imm32((128 * 4 + 32 * line) * 4),
                                  ir.Imm32(std::bit_cast<u32>(line >= 2 ? 1.f : 0.f)));
        }
        if (primitive == 2) {
            ir.IsbeWriteAttribute(ir.Imm32((128 * 4 + 32 * 4) * 4), ir.Imm32(17));
            ir.IsbeWriteAttribute(ir.Imm32((128 * 4 + 32 * 5) * 4), ir.Imm32(1));
        }
    }
    auto visible = ir.IEqual(group, ir.Imm32(task ? 9 : volume ? 11 : 7));
    if (volume) {
        program.info.constant_buffer_descriptors = {{0, 1}};
        program.info.used_constant_buffer_types = IR::Type::U32;
        const auto draw = ir.GetCbuf(ir.Imm32(0), ir.Imm32(0x648));
        for (u32 axis = 0; axis < 3; ++axis) {
            const auto dim = ir.GetCbuf(ir.Imm32(0), ir.Imm32(0x8e0 + axis * 4));
            const auto expected = ir.Select(ir.IEqual(draw, ir.Imm32(1)),
                                            ir.Imm32(axis == 2 ? 3 : 2),
                                            ir.Imm32(axis == 1 ? 3 : 2));
            visible = ir.LogicalAnd(visible, ir.IEqual(dim, IR::U32{expected}));
        }
    }
    if (task) {
        visible = ir.LogicalAnd(visible, ir.IEqual(ir.WorkgroupIdX(), ir.Imm32(1)));
    }
    ir.IsbeWriteMapU32(ir.Imm32(3), IR::U32{ir.Select(visible, ir.Imm32(1), ir.Imm32(0))});
    ir.Epilogue();
    Profile profile;
    profile.supported_spirv = 0x00010500;
    profile.unified_descriptor_binding = true;
    RuntimeInfo runtime;
    runtime.mesh_as_compute = true;
    runtime.mesh_base_from_output = indirect && !task;
    runtime.mesh_output_binding = NVN_DIRECT_MESH_OUTPUT_SLOT;
    if (task) {
        runtime.mesh_task_payload_binding = NVN_DIRECT_TASK_PAYLOAD_SLOT;
        runtime.mesh_task_offsets_binding = NVN_DIRECT_TASK_OFFSETS_SLOT;
        runtime.mesh_task_args_binding = NVN_DIRECT_TASK_ARGS_SLOT;
        runtime.mesh_task_payload_stride = program.mesh.payload_words;
    }
    Backend::Bindings bindings;
    const u32 id = Vulkan::DirectMeshOutputs(program.mesh, primitive == 2, *shader);
    static std::vector<u32> variants[3][2][2][2], vertices[3][2];
    auto& compute = variants[primitive][indirect][task][volume];
    if (compute.empty()) {
        compute = SPIRV::EmitSPIRV(profile, runtime, program, bindings);
    }
    auto& vertex = vertices[primitive][task];
    if (vertex.empty()) {
        vertex = SPIRV::EmitMeshEmulationVertex(profile, program.mesh,
                                                runtime.mesh_output_binding,
                                                runtime.mesh_task_args_binding, false, 1.0f, id);
    }
    static nvn_direct_shader_desc output[]{
        {.kind = NVN_DIRECT_DESC_CBUF, .vk_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .binding = 0, .count = 1},
        {.kind = NVN_DIRECT_DESC_MESH_OUTPUT, .vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .binding = NVN_DIRECT_MESH_OUTPUT_SLOT, .count = 1, .is_written = 1},
        {.kind = NVN_DIRECT_DESC_TASK_PAYLOAD, .vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .binding = NVN_DIRECT_TASK_PAYLOAD_SLOT, .count = 1},
        {.kind = NVN_DIRECT_DESC_TASK_OFFSETS, .vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .binding = NVN_DIRECT_TASK_OFFSETS_SLOT, .count = 1},
        {.kind = NVN_DIRECT_DESC_TASK_ARGS, .vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .binding = NVN_DIRECT_TASK_ARGS_SLOT, .count = 1}};
    shader->spirv = compute.data();
    shader->spirv_words = compute.size();
    shader->mesh_vertex = vertex.data();
    shader->mesh_vertex_words = vertex.size();
    shader->mesh_block_words = SPIRV::MeshEmulationBlockWords(program.mesh);
    shader->mesh_group_vertices = program.mesh.max_primitives * 3;
    shader->mesh_topology = 2;
    shader->local[0] = shader->local[1] = shader->local[2] = 1;
    shader->descs = output + !volume;
    shader->desc_count = (task ? 4 : 1) + volume;
}
