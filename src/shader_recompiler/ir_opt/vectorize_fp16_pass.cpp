// SPDX-License-Identifier: GPL-2.0-or-later

// Maxwell's HADD2, HMUL2 and HFMA2 work on two fp16 halves packed in one register. The translator
// splits them into two scalar fp16 operations and packs the results back. This pass puts the two
// halves back together as one f16vec2 operation, so hosts with packed fp16 math run one
// instruction per Maxwell instruction, and the unpack / repack between chained instructions goes
// away.
//
// A pair (x0, x1) becomes one vector value when:
//  - x0 and x1 are the two components of the same vector (CompositeExtract 0 and 1), or
//  - x0 and x1 are the same fp16 operation with the same flags, and their operands pair up too.
// Other operands are joined with CompositeConstruct. Results are memoized, so a vector operation
// is created once even when several packed results use it.

#include <array>
#include <cstdlib>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {
namespace {
struct Position {
    IR::Block* block;
    size_t index;
};

std::optional<IR::Opcode> VectorOpcode(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::FPAbs16:
        return IR::Opcode::FPAbs16x2;
    case IR::Opcode::FPAdd16:
        return IR::Opcode::FPAdd16x2;
    case IR::Opcode::FPFma16:
        return IR::Opcode::FPFma16x2;
    case IR::Opcode::FPMul16:
        return IR::Opcode::FPMul16x2;
    case IR::Opcode::FPNeg16:
        return IR::Opcode::FPNeg16x2;
    case IR::Opcode::FPSaturate16:
        return IR::Opcode::FPSaturate16x2;
    default:
        return std::nullopt;
    }
}

bool IsArithmetic(IR::Opcode op) {
    return op == IR::Opcode::FPAdd16 || op == IR::Opcode::FPMul16 || op == IR::Opcode::FPFma16;
}

class Vectorizer {
public:
    explicit Vectorizer(IR::Program& program) {
        for (IR::Block* const block : program.blocks) {
            size_t index{};
            for (IR::Inst& inst : block->Instructions()) {
                positions.emplace(&inst, Position{block, index++});
            }
        }
    }

    /// Returns the vector holding (x0, x1), creating it if needed.
    std::optional<IR::Value> Pair(IR::Inst* x0, IR::Inst* x1) {
        const auto key{std::make_pair(x0, x1)};
        if (const auto it{memo.find(key)}; it != memo.end()) {
            return it->second;
        }
        std::optional<IR::Value> result{Build(x0, x1)};
        if (result) {
            memo.emplace(key, *result);
        }
        return result;
    }

    size_t created{};

private:
    static IR::Inst* AsInst(const IR::Value& value) {
        const IR::Value resolved{value.Resolve()};
        return resolved.IsImmediate() ? nullptr : resolved.InstRecursive();
    }

    // The point right after the later of x0 and x1, both in the same block.
    std::optional<IR::Block::iterator> InsertionPoint(IR::Inst* x0, IR::Inst* x1,
                                                      IR::Block*& block) const {
        const auto p0{positions.find(x0)};
        const auto p1{positions.find(x1)};
        if (p0 == positions.end() || p1 == positions.end() ||
            p0->second.block != p1->second.block) {
            return std::nullopt;
        }
        block = p0->second.block;
        IR::Inst* const later{p0->second.index >= p1->second.index ? x0 : x1};
        auto it{std::next(IR::Block::InstructionList::s_iterator_to(*later))};
        while (it != block->Instructions().end() && it->GetOpcode() == IR::Opcode::Phi) {
            ++it;
        }
        return it;
    }

    std::optional<IR::Value> Build(IR::Inst* x0, IR::Inst* x1) {
        // Both halves of one vector, in order
        if (x0->GetOpcode() == IR::Opcode::CompositeExtractF16x2 &&
            x1->GetOpcode() == IR::Opcode::CompositeExtractF16x2) {
            const IR::Value i0{x0->Arg(1)};
            const IR::Value i1{x1->Arg(1)};
            const IR::Value v0{x0->Arg(0).Resolve()};
            const IR::Value v1{x1->Arg(0).Resolve()};
            if (i0.IsImmediate() && i1.IsImmediate() && i0.U32() == 0 && i1.U32() == 1 &&
                v0 == v1) {
                return v0;
            }
        }
        IR::Block* block{};
        const std::optional<IR::Block::iterator> where{InsertionPoint(x0, x1, block)};
        if (!where) {
            return std::nullopt;
        }
        const IR::Opcode op{x0->GetOpcode()};
        const std::optional<IR::Opcode> vector_op{VectorOpcode(op)};
        if (x0 != x1 && vector_op && x1->GetOpcode() == op &&
            x0->Flags<u32>() == x1->Flags<u32>()) {
            std::array<IR::Value, 3> args{};
            const size_t num_args{x0->NumArgs()};
            bool ok{true};
            for (size_t i = 0; i < num_args && ok; ++i) {
                IR::Inst* const a0{AsInst(x0->Arg(i))};
                IR::Inst* const a1{AsInst(x1->Arg(i))};
                std::optional<IR::Value> arg;
                if (a0 && a1) {
                    arg = Pair(a0, a1);
                }
                ok = arg.has_value();
                if (ok) {
                    args[i] = *arg;
                }
            }
            if (ok) {
                // The operands may have been created after the insertion point computed above,
                // but they are inserted right after their own sources, which come before x0/x1.
                const u32 flags{x0->Flags<u32>()};
                IR::Block::iterator it;
                switch (num_args) {
                case 1:
                    it = block->PrependNewInst(*where, *vector_op, {args[0]}, flags);
                    break;
                case 2:
                    it = block->PrependNewInst(*where, *vector_op, {args[0], args[1]}, flags);
                    break;
                default:
                    it = block->PrependNewInst(*where, *vector_op, {args[0], args[1], args[2]},
                                               flags);
                    break;
                }
                ++created;
                return IR::Value{&*it};
            }
        }
        if (x0->GetOpcode() == IR::Opcode::Phi || x1->GetOpcode() == IR::Opcode::Phi) {
            return std::nullopt;
        }
        // Leaf: join the two halves
        const auto it{block->PrependNewInst(*where, IR::Opcode::CompositeConstructF16x2,
                                            {IR::Value{x0}, IR::Value{x1}})};
        return IR::Value{&*it};
    }

    std::unordered_map<IR::Inst*, Position> positions;
    std::map<std::pair<IR::Inst*, IR::Inst*>, IR::Value> memo;
};
} // Anonymous namespace

bool VectorizeFp16Enabled() {
    static const bool enabled{[] {
        const char* const value{std::getenv("LICHII_F16X2")};
        return value != nullptr && value[0] == '1';
    }()};
    return enabled;
}

void VectorizeFp16Pass(IR::Program& program) {
    Vectorizer vectorizer{program};
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            // Packed results of HADD2 / HMUL2 / HFMA2 (Merge H1_H0)
            if (inst.GetOpcode() != IR::Opcode::CompositeConstructF16x2) {
                continue;
            }
            const IR::Value h0{inst.Arg(0).Resolve()};
            const IR::Value h1{inst.Arg(1).Resolve()};
            if (h0.IsImmediate() || h1.IsImmediate()) {
                continue;
            }
            IR::Inst* const x0{h0.InstRecursive()};
            IR::Inst* const x1{h1.InstRecursive()};
            if (x0 == x1 || x0->GetOpcode() != x1->GetOpcode()) {
                continue;
            }
            // Only worth it when real math is paired (possibly under abs / neg / saturate)
            IR::Inst* math{x0};
            while (math->GetOpcode() == IR::Opcode::FPSaturate16 ||
                   math->GetOpcode() == IR::Opcode::FPNeg16 ||
                   math->GetOpcode() == IR::Opcode::FPAbs16) {
                const IR::Value arg{math->Arg(0).Resolve()};
                if (arg.IsImmediate()) {
                    break;
                }
                math = arg.InstRecursive();
            }
            if (!IsArithmetic(math->GetOpcode())) {
                continue;
            }
            const std::optional<IR::Value> vector{vectorizer.Pair(x0, x1)};
            if (vector && vector->InstRecursive()->GetOpcode() != IR::Opcode::CompositeConstructF16x2) {
                inst.ReplaceUsesWith(*vector);
            }
        }
    }
}

} // namespace Shader::Optimization
