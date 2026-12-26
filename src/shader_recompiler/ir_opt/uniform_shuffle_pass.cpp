// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Guest compilers move a register to a uniform one by reading the first active lane, also when
// every lane holds the same value (a constant buffer word, the Z of an 8x8x8 workgroup). NVIDIA
// does this for free. A host has to run the whole program 32 lanes wide for it, whatever width
// suits the program: on Arc GPUs that doubles its instructions and spills its registers.
// A shuffle of a value that is the same in every lane is that value.

#include <array>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {
namespace {
constexpr int MAX_DEPTH = 24;

/// Operations whose result only depends on their arguments
bool IsPure(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::Identity:
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::CompositeConstructU32x2:
    case IR::Opcode::CompositeConstructU32x3:
    case IR::Opcode::CompositeConstructU32x4:
    case IR::Opcode::CompositeExtractU32x2:
    case IR::Opcode::CompositeExtractU32x3:
    case IR::Opcode::CompositeExtractU32x4:
    case IR::Opcode::SelectU32:
    case IR::Opcode::SelectF32:
    case IR::Opcode::FPAbs32:
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPFma32:
    case IR::Opcode::FPMax32:
    case IR::Opcode::FPMin32:
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPSaturate32:
    case IR::Opcode::FPClamp32:
    case IR::Opcode::FPRoundEven32:
    case IR::Opcode::FPFloor32:
    case IR::Opcode::FPCeil32:
    case IR::Opcode::FPTrunc32:
    case IR::Opcode::FPOrdEqual32:
    case IR::Opcode::FPUnordEqual32:
    case IR::Opcode::FPOrdNotEqual32:
    case IR::Opcode::FPUnordNotEqual32:
    case IR::Opcode::FPOrdLessThan32:
    case IR::Opcode::FPUnordLessThan32:
    case IR::Opcode::FPOrdGreaterThan32:
    case IR::Opcode::FPUnordGreaterThan32:
    case IR::Opcode::FPOrdLessThanEqual32:
    case IR::Opcode::FPUnordLessThanEqual32:
    case IR::Opcode::FPOrdGreaterThanEqual32:
    case IR::Opcode::FPUnordGreaterThanEqual32:
    case IR::Opcode::FPIsNan32:
    case IR::Opcode::IAdd32:
    case IR::Opcode::ISub32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::BitwiseNot32:
    case IR::Opcode::BitFieldInsert:
    case IR::Opcode::BitFieldSExtract:
    case IR::Opcode::BitFieldUExtract:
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
    case IR::Opcode::ConvertF32S32:
    case IR::Opcode::ConvertF32U32:
        return true;
    default:
        return false;
    }
}

class Uniformity {
public:
    explicit Uniformity(const IR::Program& program)
        : compute{program.stage == Stage::Compute}, workgroup_size{program.workgroup_size} {}

    /// The value is the same in the 32 lanes of a guest warp, active or not
    [[nodiscard]] bool IsUniform(const IR::Value& argument, int depth = MAX_DEPTH) const {
        const IR::Value value{argument.Resolve()};
        if (value.IsImmediate()) {
            return true;
        }
        if (depth == 0) {
            return false;
        }
        const IR::Inst& inst{*value.InstRecursive()};
        switch (inst.GetOpcode()) {
        case IR::Opcode::WorkgroupId:
            return compute;
        case IR::Opcode::CompositeExtractU32x3: {
            const IR::Value vector{inst.Arg(0).Resolve()};
            const IR::Value index{inst.Arg(1).Resolve()};
            if (compute && !vector.IsImmediate() && index.IsImmediate() && index.U32() < 3 &&
                vector.InstRecursive()->GetOpcode() == IR::Opcode::LocalInvocationId) {
                return SharedByWarp(index.U32());
            }
            break;
        }
        case IR::Opcode::GetCbufU32:
        case IR::Opcode::GetCbufF32:
        case IR::Opcode::GetCbufU32x2:
            break;
        default:
            if (!IsPure(inst.GetOpcode())) {
                return false;
            }
            break;
        }
        for (size_t arg = 0; arg < inst.NumArgs(); ++arg) {
            if (!IsUniform(inst.Arg(arg), depth - 1)) {
                return false;
            }
        }
        return true;
    }

private:
    /// A guest warp takes 32 invocations in a row, X first: they share a component of the local ID
    /// when the ones before it fill whole warps, whichever lanes the host groups.
    [[nodiscard]] bool SharedByWarp(u32 component) const {
        if (workgroup_size[component] == 1) {
            return true;
        }
        u32 before{1};
        for (u32 index = 0; index < component; ++index) {
            before *= workgroup_size[index];
        }
        return before % 32 == 0;
    }

    bool compute;
    std::array<u32, 3> workgroup_size;
};
} // Anonymous namespace

void UniformShufflePass(IR::Program& program) {
    const Uniformity uniformity{program};
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::ShuffleIndex:
            case IR::Opcode::ShuffleUp:
            case IR::Opcode::ShuffleDown:
            case IR::Opcode::ShuffleButterfly:
                // Whether the lane read from exists still depends on the lane.
                if (!inst.GetAssociatedPseudoOperation(IR::Opcode::GetInBoundsFromOp) &&
                    uniformity.IsUniform(inst.Arg(0))) {
                    inst.ReplaceUsesWith(IR::Value{inst.Arg(0)});
                }
                break;
            default:
                break;
            }
        }
    }
}

} // namespace Shader::Optimization
