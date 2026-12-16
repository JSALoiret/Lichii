// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <spirv/unified1/spirv.hpp11>

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"

namespace {
using namespace Shader;

std::vector<u32> EmitLoop(bool with_break, bool direct) {
    using Node = IR::AbstractSyntaxNode::Type;
    ObjectPool<IR::Inst> pool;
    IR::Block entry{pool}, header{pool}, body{pool}, next{pool}, merge{pool};
    entry.AddBranch(&header);
    header.AddBranch(&body);
    if (with_break) {
        body.AddBranch(&merge);
    }
    body.AddBranch(&next);
    next.AddBranch(&header);
    next.AddBranch(&merge);

    IR::IREmitter start{entry};
    entry.AppendNewInst(IR::Opcode::LoadStorage32, {start.Imm32(0), start.Imm32(0)});
    const IR::U32 limit{&entry.back()};
    entry.AppendNewInst(IR::Opcode::LoadStorage32, {start.Imm32(0), start.Imm32(4)});
    const IR::U32 stop{&entry.back()};
    header.AppendNewInst(IR::Opcode::Phi, {});
    IR::Inst& index = header.back();
    index.SetFlags(IR::Type::U32);
    IR::IREmitter step{next};
    const auto incremented = step.IAdd(IR::U32{&index}, step.Imm32(1));
    const auto repeat = step.ConditionRef(step.ILessThan(incremented, limit, false));
    index.AddPhiOperand(&entry, start.Imm32(0));
    index.AddPhiOperand(&next, incremented);
    IR::Program program;
    program.stage = Stage::Compute;
    program.workgroup_size = {1, 1, 1};
    program.info.storage_buffers_descriptors = {{0, 0, 1, true}};
    program.info.used_storage_buffer_types = IR::Type::U32;
    program.blocks = {&entry, &header, &body, &next, &merge};
    program.post_order_blocks = {&merge, &next, &body, &header, &entry};
    program.syntax_list = {
        {{.block = &entry}, Node::Block},
        {{.block = &header}, Node::Block},
        {{.loop{&body, &next, &merge}}, Node::Loop},
        {{.block = &body}, Node::Block},
    };
    IR::U32 result{incremented};
    if (with_break) {
        IR::IREmitter ir{body};
        const auto leave = ir.ConditionRef(ir.IEqual(IR::U32{&index}, stop));
        program.syntax_list.push_back({{.break_node{leave, &merge, &next}}, Node::Break});
        merge.AppendNewInst(IR::Opcode::Phi, {});
        auto& value = merge.back();
        value.SetFlags(IR::Type::U32);
        value.AddPhiOperand(&body, IR::U32{&index});
        value.AddPhiOperand(&next, incremented);
        result = IR::U32{&value};
    }
    merge.AppendNewInst(IR::Opcode::WriteStorage32, {start.Imm32(0), start.Imm32(8), result});
    program.syntax_list.insert(program.syntax_list.end(), {
        {{.block = &next}, Node::Block},
        {{.repeat{repeat, &header, &merge}}, Node::Repeat},
        {{.block = &merge}, Node::Block},
        {{}, Node::Return},
    });
    Profile profile{};
    profile.supported_spirv = 0x00010500;
    RuntimeInfo runtime{};
    if (direct) {
        runtime.loop_guard_binding = 1;
    }
    Backend::Bindings bindings;
    return Backend::SPIRV::EmitSPIRV(profile, runtime, program, bindings);
}
} // namespace

TEST_CASE("Direct loop diagnostics run at the merge, not on the back edge",
          "[video_core][spirv][loop_guard]") {
    for (const bool with_break : {false, true}) {
        for (const bool direct : {false, true}) {
            CAPTURE(with_break, direct);
            const auto code = EmitLoop(with_break, direct);
            u32 merge{}, next{}, block{}, back_stores{}, merge_stores{}, merge_phis{};
            u32 body{}, requested{}, guard{}, false_id{};
            for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
                const auto op = static_cast<spv::Op>(code[i] & 0xffff);
                if (op == spv::Op::OpConstantFalse) {
                    false_id = code[i + 2];
                } else if (op == spv::Op::OpLabel) {
                    block = code[i + 1];
                } else if (op == spv::Op::OpLoopMerge) {
                    merge = code[i + 1];
                    next = code[i + 2];
                } else if (op == spv::Op::OpBranchConditional && code[i + 2] == merge) {
                    body = block;
                } else if (op == spv::Op::OpULessThan && block == next) {
                    requested = code[i + 2];
                } else if (op == spv::Op::OpStore && block != 0) {
                    back_stores += block == next;
                    merge_stores += block == merge;
                } else if (op == spv::Op::OpPhi && block == merge) {
                    REQUIRE(merge_stores == 0);
                    ++merge_phis;
                    if (merge_phis == 2) {
                        REQUIRE(code[i + 3] == false_id);
                        REQUIRE(code[i + 4] == body);
                        REQUIRE(code[i + 5] == requested);
                        REQUIRE(code[i + 6] == next);
                        guard = code[i + 2];
                    }
                } else if (op == spv::Op::OpSelect && block == merge) {
                    REQUIRE(code[i + 3] == (with_break ? guard : requested));
                }
            }
            REQUIRE(requested != 0);
            REQUIRE(back_stores == 1);
            REQUIRE(merge_stores == (direct ? 2 : 1));
            REQUIRE(merge_phis == (with_break ? (direct ? 2 : 1) : 0));
        }
    }
}
