// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <unordered_set>
#include <vector>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"

// Guest programs predicate single instructions (@P0 FMUL), and the control flow analysis gives each
// of them a block of its own: a pixel program with no jump becomes hundreds of one instruction
// branches. The host compiler keeps many of them as real jumps, moves values around them, and can't
// optimize across them. This pass moves a short body without side effects in front of its
// selection and turns the phis of the merge block into selects, as the guest wrote it.

namespace Shader::Optimization {
namespace {
using Type = IR::AbstractSyntaxNode::Type;

/// The cost of running an instruction for invocations that would have skipped it, or a negative
/// number when it has to stay in its branch.
int SpeculationCost(const IR::Inst& inst) {
    // Dead code elimination has to keep it, but it only names the condition of a selection
    if (inst.GetOpcode() == IR::Opcode::ConditionRef) {
        return 0;
    }
    if (inst.MayHaveSideEffects()) {
        return -1;
    }
    switch (inst.GetOpcode()) {
    case IR::Opcode::Identity:
    case IR::Opcode::Void:
    case IR::Opcode::UndefU1:
    case IR::Opcode::UndefU8:
    case IR::Opcode::UndefU16:
    case IR::Opcode::UndefU32:
    case IR::Opcode::UndefU64:
    case IR::Opcode::BitCastU16F16:
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastU64F64:
    case IR::Opcode::BitCastF16U16:
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::BitCastF64U64:
    case IR::Opcode::PackUint2x32:
    case IR::Opcode::UnpackUint2x32:
    case IR::Opcode::CompositeConstructU32x2:
    case IR::Opcode::CompositeConstructU32x3:
    case IR::Opcode::CompositeConstructU32x4:
    case IR::Opcode::CompositeExtractU32x2:
    case IR::Opcode::CompositeExtractU32x3:
    case IR::Opcode::CompositeExtractU32x4:
    case IR::Opcode::CompositeConstructF16x2:
    case IR::Opcode::CompositeConstructF16x3:
    case IR::Opcode::CompositeConstructF16x4:
    case IR::Opcode::CompositeExtractF16x2:
    case IR::Opcode::CompositeExtractF16x3:
    case IR::Opcode::CompositeExtractF16x4:
    case IR::Opcode::CompositeConstructF32x2:
    case IR::Opcode::CompositeConstructF32x3:
    case IR::Opcode::CompositeConstructF32x4:
    case IR::Opcode::CompositeExtractF32x2:
    case IR::Opcode::CompositeExtractF32x3:
    case IR::Opcode::CompositeExtractF32x4:
    case IR::Opcode::GetZeroFromOp:
    case IR::Opcode::GetSignFromOp:
    case IR::Opcode::GetCarryFromOp:
    case IR::Opcode::GetOverflowFromOp:
        return 0;
    case IR::Opcode::GetCbufU8:
    case IR::Opcode::GetCbufS8:
    case IR::Opcode::GetCbufU16:
    case IR::Opcode::GetCbufS16:
    case IR::Opcode::GetCbufU32:
    case IR::Opcode::GetCbufF32:
    case IR::Opcode::GetCbufU32x2:
        // A constant buffer picked at run time goes through a switch over every buffer
        return inst.Arg(0).IsImmediate() ? 1 : -1;
    case IR::Opcode::SelectU1:
    case IR::Opcode::SelectU8:
    case IR::Opcode::SelectU16:
    case IR::Opcode::SelectU32:
    case IR::Opcode::SelectF16:
    case IR::Opcode::SelectF32:
    case IR::Opcode::PackFloat2x16:
    case IR::Opcode::UnpackFloat2x16:
    case IR::Opcode::PackHalf2x16:
    case IR::Opcode::UnpackHalf2x16:
    case IR::Opcode::FPAbs16:
    case IR::Opcode::FPAbs32:
    case IR::Opcode::FPAdd16:
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPFma16:
    case IR::Opcode::FPFma32:
    case IR::Opcode::FPMax32:
    case IR::Opcode::FPMin32:
    case IR::Opcode::FPMul16:
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPNeg16:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPSaturate16:
    case IR::Opcode::FPSaturate32:
    case IR::Opcode::FPClamp16:
    case IR::Opcode::FPClamp32:
    case IR::Opcode::FPRoundEven16:
    case IR::Opcode::FPRoundEven32:
    case IR::Opcode::FPFloor16:
    case IR::Opcode::FPFloor32:
    case IR::Opcode::FPCeil16:
    case IR::Opcode::FPCeil32:
    case IR::Opcode::FPTrunc16:
    case IR::Opcode::FPTrunc32:
    case IR::Opcode::FPOrdEqual16:
    case IR::Opcode::FPOrdEqual32:
    case IR::Opcode::FPUnordEqual16:
    case IR::Opcode::FPUnordEqual32:
    case IR::Opcode::FPOrdNotEqual16:
    case IR::Opcode::FPOrdNotEqual32:
    case IR::Opcode::FPUnordNotEqual16:
    case IR::Opcode::FPUnordNotEqual32:
    case IR::Opcode::FPOrdLessThan16:
    case IR::Opcode::FPOrdLessThan32:
    case IR::Opcode::FPUnordLessThan16:
    case IR::Opcode::FPUnordLessThan32:
    case IR::Opcode::FPOrdGreaterThan16:
    case IR::Opcode::FPOrdGreaterThan32:
    case IR::Opcode::FPUnordGreaterThan16:
    case IR::Opcode::FPUnordGreaterThan32:
    case IR::Opcode::FPOrdLessThanEqual16:
    case IR::Opcode::FPOrdLessThanEqual32:
    case IR::Opcode::FPUnordLessThanEqual16:
    case IR::Opcode::FPUnordLessThanEqual32:
    case IR::Opcode::FPOrdGreaterThanEqual16:
    case IR::Opcode::FPOrdGreaterThanEqual32:
    case IR::Opcode::FPUnordGreaterThanEqual16:
    case IR::Opcode::FPUnordGreaterThanEqual32:
    case IR::Opcode::FPIsNan16:
    case IR::Opcode::FPIsNan32:
    case IR::Opcode::IAdd32:
    case IR::Opcode::ISub32:
    case IR::Opcode::INeg32:
    case IR::Opcode::IAbs32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftRightLogical32:
    case IR::Opcode::ShiftRightArithmetic32:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::BitFieldInsert:
    case IR::Opcode::BitFieldSExtract:
    case IR::Opcode::BitFieldUExtract:
    case IR::Opcode::BitReverse32:
    case IR::Opcode::BitCount32:
    case IR::Opcode::BitwiseNot32:
    case IR::Opcode::FindSMsb32:
    case IR::Opcode::FindUMsb32:
    case IR::Opcode::SMin32:
    case IR::Opcode::UMin32:
    case IR::Opcode::SMax32:
    case IR::Opcode::UMax32:
    case IR::Opcode::SClamp32:
    case IR::Opcode::UClamp32:
    case IR::Opcode::SLessThan:
    case IR::Opcode::ULessThan:
    case IR::Opcode::IEqual:
    case IR::Opcode::SLessThanEqual:
    case IR::Opcode::ULessThanEqual:
    case IR::Opcode::SGreaterThan:
    case IR::Opcode::UGreaterThan:
    case IR::Opcode::INotEqual:
    case IR::Opcode::SGreaterThanEqual:
    case IR::Opcode::UGreaterThanEqual:
    case IR::Opcode::LogicalOr:
    case IR::Opcode::LogicalAnd:
    case IR::Opcode::LogicalXor:
    case IR::Opcode::LogicalNot:
    case IR::Opcode::ConvertS32F32:
    case IR::Opcode::ConvertU32F32:
    case IR::Opcode::ConvertF16F32:
    case IR::Opcode::ConvertF32F16:
    case IR::Opcode::ConvertF32S32:
    case IR::Opcode::ConvertF32U32:
    case IR::Opcode::ConvertU64U32:
    case IR::Opcode::ConvertU32U64:
        return 1;
    case IR::Opcode::SelectU64:
    case IR::Opcode::IAdd64:
    case IR::Opcode::ISub64:
    case IR::Opcode::IMul32:
        return 3;
    case IR::Opcode::ShiftLeftLogical64:
    case IR::Opcode::ShiftRightLogical64:
    case IR::Opcode::FPRecip32:
    case IR::Opcode::FPRecipSqrt32:
    case IR::Opcode::FPSqrt:
    case IR::Opcode::FPSin:
    case IR::Opcode::FPCos:
    case IR::Opcode::FPExp2:
    case IR::Opcode::FPLog2:
        return 4;
    default:
        return -1;
    }
}

IR::Opcode SelectOpcode(IR::Type type) {
    switch (type) {
    case IR::Type::U1:
        return IR::Opcode::SelectU1;
    case IR::Type::U8:
        return IR::Opcode::SelectU8;
    case IR::Type::U16:
        return IR::Opcode::SelectU16;
    case IR::Type::U32:
        return IR::Opcode::SelectU32;
    case IR::Type::U64:
        return IR::Opcode::SelectU64;
    case IR::Type::F16:
        return IR::Opcode::SelectF16;
    case IR::Type::F32:
        return IR::Opcode::SelectF32;
    case IR::Type::F64:
        return IR::Opcode::SelectF64;
    default:
        return IR::Opcode::Void;
    }
}

/// Whether `body`, run when a selection at the end of `head` takes it, and `merge` are the two
/// blocks of an if without an else, short enough and free of side effects.
bool IsConvertible(IR::Block& head, IR::Block& body, IR::Block& merge, int max_cost) {
    const auto is_pair{[](std::span<IR::Block* const> blocks, IR::Block* a, IR::Block* b) {
        return blocks.size() == 2 && ((blocks[0] == a && blocks[1] == b) ||
                                      (blocks[0] == b && blocks[1] == a));
    }};
    if (!is_pair(head.ImmSuccessors(), &body, &merge) ||
        !is_pair(merge.ImmPredecessors(), &head, &body) || body.ImmPredecessors().size() != 1 ||
        body.ImmSuccessors().size() != 1) {
        return false;
    }
    int cost{};
    for (const IR::Inst& inst : body.Instructions()) {
        const int inst_cost{SpeculationCost(inst)};
        if (inst_cost < 0) {
            return false;
        }
        cost += inst_cost;
        if (cost > max_cost) {
            return false;
        }
    }
    for (const IR::Inst& inst : merge.Instructions()) {
        if (inst.GetOpcode() != IR::Opcode::Phi) {
            continue;
        }
        if (inst.NumArgs() != 2 || SelectOpcode(inst.Type()) == IR::Opcode::Void) {
            return false;
        }
        const bool ordered{inst.PhiBlock(0) == &head && inst.PhiBlock(1) == &body};
        const bool swapped{inst.PhiBlock(0) == &body && inst.PhiBlock(1) == &head};
        if (!ordered && !swapped) {
            return false;
        }
    }
    return true;
}
} // Anonymous namespace

void IfConversionPass(IR::Program& program, int max_cost) {
    // Blocks loops and breaks name have to keep existing
    std::unordered_set<const IR::Block*> named;
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case Type::Loop:
            named.insert({node.data.loop.body, node.data.loop.continue_block, node.data.loop.merge});
            break;
        case Type::Repeat:
            named.insert({node.data.repeat.loop_header, node.data.repeat.merge});
            break;
        case Type::Break:
            named.insert({node.data.break_node.merge, node.data.break_node.skip});
            break;
        default:
            break;
        }
    }
    std::unordered_set<const IR::Block*> removed;
    IR::AbstractSyntaxList nodes;
    nodes.reserve(program.syntax_list.size());
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        // Inner selections come first in the list, so a body is a single block again by the time
        // the block after its own EndIf is reached.
        const size_t size{nodes.size()};
        if (node.type != Type::Block || size < 4 || nodes[size - 1].type != Type::EndIf ||
            nodes[size - 2].type != Type::Block || nodes[size - 3].type != Type::If ||
            nodes[size - 4].type != Type::Block || named.contains(node.data.block)) {
            nodes.push_back(node);
            continue;
        }
        IR::Block& head{*nodes[size - 4].data.block};
        IR::Block& body{*nodes[size - 2].data.block};
        IR::Block& merge{*node.data.block};
        const IR::Value cond{nodes[size - 3].data.if_node.cond};
        if (named.contains(&body) || !IsConvertible(head, body, merge, max_cost)) {
            nodes.push_back(node);
            continue;
        }
        for (IR::Inst& inst : merge.Instructions()) {
            if (inst.GetOpcode() != IR::Opcode::Phi) {
                continue;
            }
            const size_t body_index{inst.PhiBlock(0) == &body ? size_t{0} : size_t{1}};
            const IR::Value taken{inst.Arg(body_index)};
            const IR::Value skipped{inst.Arg(1 - body_index)};
            const IR::Opcode opcode{SelectOpcode(inst.Type())};
            inst.Invalidate();
            inst.ReplaceOpcode(opcode);
            inst.SetFlags(u32{0});
            inst.SetArg(0, cond);
            inst.SetArg(1, taken);
            inst.SetArg(2, skipped);
        }
        head.AbsorbSelection(body, merge);
        removed.insert(&body);
        removed.insert(&merge);
        nodes.resize(size - 3);
    }
    if (removed.empty()) {
        return;
    }
    program.syntax_list = std::move(nodes);
    const auto is_removed{[&](const IR::Block* block) { return removed.contains(block); }};
    std::erase_if(program.blocks, is_removed);
    std::erase_if(program.post_order_blocks, is_removed);
}

} // namespace Shader::Optimization
