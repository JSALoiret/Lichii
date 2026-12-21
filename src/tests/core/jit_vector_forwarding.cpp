// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include <catch2/catch_test_macros.hpp>

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#include "dynarmic/frontend/A64/a64_ir_emitter.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/opt_passes.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

TEST_CASE("A64 forwards a D write to a Q read only with a known zero upper half",
          "[jit_vector_forwarding]") {
    using namespace Dynarmic;
    using A64::Vec;
    const A64::LocationDescriptor location{0x1000, {}};
    IR::Block block{location};
    A64::IREmitter ir{block, location};

    bool expect_reload = true;
    SECTION("Explicitly cleared upper half") {
        ir.SetD(Vec::V0, ir.VectorZeroUpper(ir.GetQ(Vec::V1)));
        expect_reload = false;
    }
    SECTION("The D store itself must clear a possibly dirty upper half") {
        ir.SetD(Vec::V0, ir.GetQ(Vec::V1));
    }
    SECTION("A D read does not clear the original register") {
        ir.SetQ(Vec::V2, ir.GetD(Vec::V0));
    }
    ir.SetQ(Vec::V3, ir.GetQ(Vec::V0));
    ir.SetTerm(IR::Term::ReturnToDispatch{});
    Optimization::Optimize(block, A64::UserConfig{}, {});

    const bool reload = std::any_of(block.instructions.begin(), block.instructions.end(),
                                    [](const IR::Inst& inst) {
                                        return inst.GetOpcode() == IR::Opcode::A64GetQ &&
                                               inst.GetArg(0).GetA64VecRef() == Vec::V0;
                                    });
    CHECK(reload == expect_reload);

    if (!expect_reload) {
        const auto stored_value = [&](IR::Opcode opcode, Vec reg) -> const IR::Inst* {
            for (const auto& inst : block.instructions) {
                if (inst.GetOpcode() == opcode && inst.GetArg(0).GetA64VecRef() == reg) {
                    const auto value = inst.GetArg(1);
                    return value.IsImmediate() ? nullptr : value.GetInstRecursive();
                }
            }
            return nullptr;
        };
        const auto* cleared = stored_value(IR::Opcode::A64SetD, Vec::V0);
        REQUIRE(cleared != nullptr);
        CHECK(cleared->GetOpcode() == IR::Opcode::VectorZeroUpper);
        CHECK(stored_value(IR::Opcode::A64SetQ, Vec::V3) == cleared);
    }
}
