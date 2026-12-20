// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Vector floating-point arithmetic (FADD, FSUB, FMUL, FDIV) on A64: verify NaN propagation
// priority (SNaN over QNaN, first operand over second), generated default NaNs, mixed lower and
// upper lanes, 64-bit (2S) upper-lane zeroing, signed zeros across rounding modes, flush-to-zero,
// FPSR.IOC status behavior, register aliasing, source preservation, Default-NaN / Unsafe_InaccurateNaN
// fallbacks, and live-register preservation across the inline NaN fixup path.

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/interface/optimization_flags.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace {

using namespace Dynarmic;
using Vector = A64::Vector;

constexpr u64 CodeStart = 0x1000;
constexpr u32 Svc0 = 0xD4000001U;
constexpr u32 BlPlus8 = 0x94000002U;
constexpr u32 RetX30 = 0xD65F03C0U;

constexpr u32 FpsrIoc = 0x01U;
constexpr u32 FpcrFz = 1U << 24;
constexpr u32 FpcrDn = 1U << 25;

enum class VecFpOp : size_t {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
};

constexpr std::array<u32, 4> VecFpBaseOps{
    0x0E20D400U, // FADD (vector): 0 Q 001110 0 z 1 mmmmm 110101 nnnnn ddddd
    0x0EA0D400U, // FSUB (vector): 0 Q 001110 1 z 1 mmmmm 110101 nnnnn ddddd
    0x2E20DC00U, // FMUL (vector): 0 Q 101110 0 z 1 mmmmm 110111 nnnnn ddddd
    0x2E20FC00U, // FDIV (vector): 0 Q 101110 0 z 1 mmmmm 111111 nnnnn ddddd
};

constexpr u32 EncodeVecFp(VecFpOp op, bool q, bool sz, u32 vd, u32 vn, u32 vm) {
    return VecFpBaseOps[static_cast<size_t>(op)] | (u32{q} << 30) | (u32{sz} << 22) | (vm << 16) |
           (vn << 5) | vd;
}

constexpr u32 EncodeLdrQ(u32 vt, u32 xn) {
    // LDR Qt, [Xn, #0]: 00 111101 1 1 imm12=0 nnnnn ttttt
    return 0x3DC00000U | (xn << 5) | vt;
}

constexpr u32 EncodeAdd2D(u32 vd, u32 vn, u32 vm) {
    // ADD Vd.2D, Vn.2D, Vm.2D: 0 Q=1 001110 zz=11 1 mmmmm 100001 nnnnn ddddd
    return 0x4EE08400U | (vm << 16) | (vn << 5) | vd;
}

constexpr Vector Pack4S(u32 l0, u32 l1, u32 l2, u32 l3) {
    return {
        static_cast<u64>(l0) | (static_cast<u64>(l1) << 32),
        static_cast<u64>(l2) | (static_cast<u64>(l3) << 32),
    };
}

constexpr bool IsNaN32(u32 v) {
    return (v & 0x7F800000U) == 0x7F800000U && (v & 0x007FFFFFU) != 0;
}

constexpr bool IsNaN64(u64 v) {
    return (v & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
           (v & 0x000FFFFFFFFFFFFFULL) != 0;
}

constexpr u32 F32PosZero = 0x00000000U;
constexpr u32 F32NegZero = 0x80000000U;
constexpr u32 F32One = 0x3F800000U;
constexpr u32 F32Two = 0x40000000U;
constexpr u32 F32Four = 0x40800000U;
constexpr u32 F32Six = 0x40C00000U;
constexpr u32 F32Eight = 0x41000000U;
constexpr u32 F32Half = 0x3F000000U;
constexpr u32 F32NegTwo = 0xC0000000U;
constexpr u32 F32Denorm = 0x00000001U;
constexpr u32 F32PosInf = 0x7F800000U;
constexpr u32 F32NegInf = 0xFF800000U;
constexpr u32 F32DefNaN = 0x7FC00000U;
constexpr u32 F32NegIndefQNaN = 0xFFC00000U;
constexpr u32 F32PosQNaN1 = 0x7FC00042U;
constexpr u32 F32NegQNaN2 = 0xFFC00124U;
constexpr u32 F32PosSNaN1 = 0x7F800011U;
constexpr u32 F32PosSNaN1Quiet = 0x7FC00011U;
constexpr u32 F32NegSNaN2 = 0xFF800099U;
constexpr u32 F32NegSNaN2Quiet = 0xFFC00099U;

constexpr u64 F64PosZero = 0x0000000000000000ULL;
constexpr u64 F64NegZero = 0x8000000000000000ULL;
constexpr u64 F64One = 0x3FF0000000000000ULL;
constexpr u64 F64Two = 0x4000000000000000ULL;
constexpr u64 F64Four = 0x4010000000000000ULL;
constexpr u64 F64Six = 0x4018000000000000ULL;
constexpr u64 F64Eight = 0x4020000000000000ULL;
constexpr u64 F64Half = 0x3FE0000000000000ULL;
constexpr u64 F64NegTwo = 0xC000000000000000ULL;
constexpr u64 F64Denorm = 0x0000000000000001ULL;
constexpr u64 F64PosInf = 0x7FF0000000000000ULL;
constexpr u64 F64NegInf = 0xFFF0000000000000ULL;
constexpr u64 F64DefNaN = 0x7FF8000000000000ULL;
constexpr u64 F64NegIndefQNaN = 0xFFF8000000000000ULL;
constexpr u64 F64PosQNaN1 = 0x7FF8000000000042ULL;
constexpr u64 F64NegQNaN2 = 0xFFF8000000000124ULL;
constexpr u64 F64PosSNaN1 = 0x7FF0000000000011ULL;
constexpr u64 F64PosSNaN1Quiet = 0x7FF8000000000011ULL;
constexpr u64 F64NegSNaN2 = 0xFFF0000000000099ULL;
constexpr u64 F64NegSNaN2Quiet = 0xFFF8000000000099ULL;

struct OpFixtures32 {
    VecFpOp op;
    u32 finite_2_op_4;
    u32 gen_a1;
    u32 gen_b1;
    u32 gen_a2;
    u32 gen_b2;
    u32 negzero_a;
    u32 negzero_b;
    u32 poszero_a;
    u32 poszero_b;
};

constexpr std::array<OpFixtures32, 4> Ops32{{
    {VecFpOp::Add, F32Six, F32PosInf, F32NegInf, F32NegInf, F32PosInf, F32NegZero, F32NegZero,
     F32PosZero, F32NegZero},
    {VecFpOp::Sub, F32NegTwo, F32PosInf, F32PosInf, F32NegInf, F32NegInf, F32NegZero, F32PosZero,
     F32PosZero, F32PosZero},
    {VecFpOp::Mul, F32Eight, F32PosZero, F32PosInf, F32NegInf, F32NegZero, F32NegZero, F32One,
     F32PosZero, F32One},
    {VecFpOp::Div, F32Half, F32PosZero, F32PosZero, F32NegInf, F32PosInf, F32NegZero, F32One,
     F32PosZero, F32One},
}};

struct OpFixtures64 {
    VecFpOp op;
    u64 finite_2_op_4;
    u64 gen_a1;
    u64 gen_b1;
    u64 gen_a2;
    u64 gen_b2;
    u64 negzero_a;
    u64 negzero_b;
};

constexpr std::array<OpFixtures64, 4> Ops64{{
    {VecFpOp::Add, F64Six, F64PosInf, F64NegInf, F64NegInf, F64PosInf, F64NegZero, F64NegZero},
    {VecFpOp::Sub, F64NegTwo, F64PosInf, F64PosInf, F64NegInf, F64NegInf, F64NegZero, F64PosZero},
    {VecFpOp::Mul, F64Eight, F64PosZero, F64PosInf, F64NegInf, F64NegZero, F64NegZero, F64One},
    {VecFpOp::Div, F64Half, F64PosZero, F64PosZero, F64NegInf, F64PosInf, F64NegZero, F64One},
}};

class VecFpEnv final : public A64::UserCallbacks {
public:
    A64::Jit* jit = nullptr;
    std::vector<u32> code;
    Vector mem128_value{};

    std::optional<std::uint32_t> MemoryReadCode(u64 vaddr) override {
        if (vaddr < CodeStart || (vaddr - CodeStart) % 4 != 0) {
            return Svc0;
        }
        const size_t idx = static_cast<size_t>((vaddr - CodeStart) / 4);
        return idx < code.size() ? code[idx] : Svc0;
    }

    u64 MemoryRead(u64, size_t) override { return 0; }
    Vector MemoryRead128(u64) override { return mem128_value; }
    void MemoryWrite(u64, u64, size_t) override {}
    void MemoryWrite128(u64, Vector) override {}
    void CallSVC(std::uint32_t) override { jit->HaltExecution(); }
    void ExceptionRaised(u64, A64::Exception) override {}
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return 0; }
    u64 GetCNTPCT() override { return 0; }
};

std::array<Vector, 32> MakeSentinelVectors() {
    std::array<Vector, 32> vecs{};
    for (size_t i = 0; i < vecs.size(); ++i) {
        vecs[i] = {0x5A5A5A5A00000000ULL | i, 0xA5A5A5A500000000ULL | i};
    }
    return vecs;
}

void EnableLichiiCodegenOptions(A64::UserConfig& cfg) {
    cfg.spill_to_free_gpr = true;
    cfg.scratch_copy_to_free_reg = true;
    cfg.omit_block_frame = true;
    cfg.far_code = true;
    cfg.reuse_host_flags = true;
    cfg.host_call_return = true;
}

struct RunResult {
    std::array<Vector, 32> vecs;
    u32 fpsr;
};

RunResult RunProgram(const std::vector<u32>& code, const std::array<Vector, 32>& initial_vecs,
                     u32 fpcr, bool codegen_options = false, bool inaccurate_nan = false,
                     Vector mem128_value = {}, u64 x0 = 0) {
    VecFpEnv env;
    env.code = code;
    env.mem128_value = mem128_value;
    ExclusiveMonitor monitor{1};
    A64::UserConfig cfg{};
    cfg.callbacks = &env;
    cfg.global_monitor = &monitor;
    cfg.enable_cycle_counting = false;
    if (codegen_options) {
        EnableLichiiCodegenOptions(cfg);
    }
    if (inaccurate_nan) {
        cfg.unsafe_optimizations = true;
        cfg.optimizations |= OptimizationFlag::Unsafe_InaccurateNaN;
    }
    A64::Jit jit{cfg};
    env.jit = &jit;
    jit.SetVectors(initial_vecs);
    jit.SetRegister(0, x0);
    jit.SetFpcr(fpcr);
    jit.SetFpsr(0);
    jit.SetPC(CodeStart);
    jit.Run();
    return {jit.GetVectors(), jit.GetFpsr()};
}

void CheckPreservedExcept(const std::array<Vector, 32>& before,
                          const std::array<Vector, 32>& after, u32 written_reg) {
    for (size_t i = 0; i < before.size(); ++i) {
        if (i == written_reg) {
            continue;
        }
        INFO("register V" << i);
        CHECK(after[i] == before[i]);
    }
}

} // Anonymous namespace

TEST_CASE("JIT: A64 vector FP 4S arithmetic NaN fixup, mixed upper lanes and source preservation",
          "[jit][fp][vector_arith]") {
    for (const bool codegen_options : {false, true}) {
        for (const auto& fx : Ops32) {
            const std::vector<u32> code{EncodeVecFp(fx.op, true, false, 0, 1, 2), Svc0};
            INFO("op=" << static_cast<size_t>(fx.op) << " codegen_options=" << codegen_options);

            // Case 1: Mixed lower/upper lanes — QNaN+SNaN -> quiet(b), SNaN+QNaN -> quiet(a),
            // QNaN+QNaN -> a (upper lane 2), finite+finite -> exact (upper lane 3).
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = Pack4S(F32PosQNaN1, F32PosSNaN1, F32NegQNaN2, F32Two);
                vecs[2] = Pack4S(F32NegSNaN2, F32NegQNaN2, F32PosQNaN1, F32Four);
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] ==
                      Pack4S(F32NegSNaN2Quiet, F32PosSNaN1Quiet, F32NegQNaN2, fx.finite_2_op_4));
                CHECK((res.fpsr & FpsrIoc) != 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }

            // Case 2: Signed zeros in lower lanes, generated NaN and negative QNaN+SNaN in upper
            // lanes (lanes 2 and 3).
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = Pack4S(fx.negzero_a, fx.poszero_a, fx.gen_a1, F32NegQNaN2);
                vecs[2] = Pack4S(fx.negzero_b, fx.poszero_b, fx.gen_b1, F32NegSNaN2);
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] ==
                      Pack4S(F32NegZero, F32PosZero, F32DefNaN, F32NegSNaN2Quiet));
                CHECK((res.fpsr & FpsrIoc) != 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }

            // Case 3: Input -QNaN with zero payload (0xFFC00000, same bits as x86 indefinite) must
            // NOT be sign-flipped to +DefaultNaN; SNaN+SNaN keeps first; upper lane generates
            // +DefaultNaN.
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = Pack4S(F32NegIndefQNaN, F32One, F32PosSNaN1, fx.gen_a2);
                vecs[2] = Pack4S(F32One, F32NegIndefQNaN, F32NegSNaN2, fx.gen_b2);
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] ==
                      Pack4S(F32NegIndefQNaN, F32NegIndefQNaN, F32PosSNaN1Quiet, F32DefNaN));
                CHECK((res.fpsr & FpsrIoc) != 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }

            // Case 4: Pure QNaN propagation with no SNaN or invalid op must NOT raise FPSR.IOC.
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = Pack4S(F32PosQNaN1, F32One, F32NegIndefQNaN, F32Two);
                vecs[2] = Pack4S(F32One, F32NegQNaN2, F32PosQNaN1, F32Four);
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] ==
                      Pack4S(F32PosQNaN1, F32NegQNaN2, F32NegIndefQNaN, fx.finite_2_op_4));
                CHECK((res.fpsr & FpsrIoc) == 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }
        }
    }
}

TEST_CASE("JIT: A64 vector FP 2D arithmetic NaN fixup, upper lane and source preservation",
          "[jit][fp][vector_arith]") {
    for (const bool codegen_options : {false, true}) {
        for (const auto& fx : Ops64) {
            const std::vector<u32> code{EncodeVecFp(fx.op, true, true, 0, 1, 2), Svc0};
            INFO("op=" << static_cast<size_t>(fx.op) << " codegen_options=" << codegen_options);

            // QNaN+SNaN in lane 0, finite in upper lane 1.
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = {F64PosQNaN1, F64Two};
                vecs[2] = {F64NegSNaN2, F64Four};
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] == Vector{F64NegSNaN2Quiet, fx.finite_2_op_4});
                CHECK((res.fpsr & FpsrIoc) != 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }

            // Signed zero in lane 0, QNaN+SNaN in upper lane 1.
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = {fx.negzero_a, F64NegQNaN2};
                vecs[2] = {fx.negzero_b, F64PosSNaN1};
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] == Vector{F64NegZero, F64PosSNaN1Quiet});
                CHECK((res.fpsr & FpsrIoc) != 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }

            // Generated NaN in upper lane 1, input -QNaN (0xFFF8000000000000) in lane 0.
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = {F64NegIndefQNaN, fx.gen_a1};
                vecs[2] = {F64One, fx.gen_b1};
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] == Vector{F64NegIndefQNaN, F64DefNaN});
                CHECK((res.fpsr & FpsrIoc) != 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }

            // SNaN+SNaN in lane 0 (first wins), generated NaN in upper lane 1.
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = {F64PosSNaN1, fx.gen_a2};
                vecs[2] = {F64NegSNaN2, fx.gen_b2};
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] == Vector{F64PosSNaN1Quiet, F64DefNaN});
                CHECK((res.fpsr & FpsrIoc) != 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }

            // Pure QNaN propagation in upper lane 1 does not raise FPSR.IOC.
            {
                auto vecs = MakeSentinelVectors();
                vecs[1] = {F64Two, F64NegIndefQNaN};
                vecs[2] = {F64Four, F64PosQNaN1};
                const auto res = RunProgram(code, vecs, 0, codegen_options);
                CHECK(res.vecs[0] == Vector{fx.finite_2_op_4, F64NegIndefQNaN});
                CHECK((res.fpsr & FpsrIoc) == 0);
                CheckPreservedExcept(vecs, res.vecs, 0);
            }
        }
    }
}

TEST_CASE("JIT: A64 vector FP 2S arithmetic zeroes upper 64 bits and preserves sources",
          "[jit][fp][vector_arith]") {
    for (const auto& fx : Ops32) {
        const std::vector<u32> code{EncodeVecFp(fx.op, false, false, 0, 1, 2), Svc0};
        auto vecs = MakeSentinelVectors();
        // Upper 64 bits of sources contain distinct NaNs that must remain intact in V1/V2
        // while V0's upper 64 bits are cleared to zero.
        vecs[1] = Pack4S(F32PosQNaN1, fx.gen_a1, F32NegSNaN2, F32PosQNaN1);
        vecs[2] = Pack4S(F32NegSNaN2, fx.gen_b1, F32PosSNaN1, F32NegQNaN2);
        const auto res = RunProgram(code, vecs, 0);
        INFO("op=" << static_cast<size_t>(fx.op));
        CHECK(res.vecs[0] == Pack4S(F32NegSNaN2Quiet, F32DefNaN, 0, 0));
        CheckPreservedExcept(vecs, res.vecs, 0);
    }
}

TEST_CASE("JIT: A64 vector FP arithmetic handles operand aliasing and rounding/FZ/fallback modes",
          "[jit][fp][vector_arith]") {
    // Aliasing: Vd == Vn, Vd == Vm, Vn == Vm, Vd == Vn == Vm.
    for (const auto& fx : Ops32) {
        const Vector a = Pack4S(F32PosQNaN1, fx.gen_a1, F32NegZero, F32Two);
        const Vector b = Pack4S(F32NegSNaN2, fx.gen_b1, F32PosSNaN1, F32Four);
        const Vector expected =
            Pack4S(F32NegSNaN2Quiet, F32DefNaN, F32PosSNaN1Quiet, fx.finite_2_op_4);

        // V1 = V1 op V2 (Vd == Vn)
        {
            auto vecs = MakeSentinelVectors();
            vecs[1] = a;
            vecs[2] = b;
            const auto res = RunProgram({EncodeVecFp(fx.op, true, false, 1, 1, 2), Svc0}, vecs, 0);
            CHECK(res.vecs[1] == expected);
            CheckPreservedExcept(vecs, res.vecs, 1);
        }

        // V2 = V1 op V2 (Vd == Vm)
        {
            auto vecs = MakeSentinelVectors();
            vecs[1] = a;
            vecs[2] = b;
            const auto res = RunProgram({EncodeVecFp(fx.op, true, false, 2, 1, 2), Svc0}, vecs, 0);
            CHECK(res.vecs[2] == expected);
            CheckPreservedExcept(vecs, res.vecs, 2);
        }
    }

    // Vn == Vm (FADD/FSUB/FDIV self-operand with SNaN, QNaN, +Inf, +0.0) and Vd == Vn == Vm.
    {
        auto vecs = MakeSentinelVectors();
        vecs[1] = Pack4S(F32PosSNaN1, F32NegIndefQNaN, F32PosInf, F32PosZero);

        // FSUB V0.4S, V1.4S, V1.4S: SNaN->quiet, -QNaN->-QNaN, Inf-Inf->+DefNaN, 0-0->+0.0
        const auto sub_res =
            RunProgram({EncodeVecFp(VecFpOp::Sub, true, false, 0, 1, 1), Svc0}, vecs, 0);
        CHECK(sub_res.vecs[0] == Pack4S(F32PosSNaN1Quiet, F32NegIndefQNaN, F32DefNaN, F32PosZero));
        CheckPreservedExcept(vecs, sub_res.vecs, 0);

        // FDIV V1.4S, V1.4S, V1.4S: SNaN->quiet, -QNaN->-QNaN, Inf/Inf->+DefNaN, 0/0->+DefNaN
        const auto div_res =
            RunProgram({EncodeVecFp(VecFpOp::Div, true, false, 1, 1, 1), Svc0}, vecs, 0);
        CHECK(div_res.vecs[1] == Pack4S(F32PosSNaN1Quiet, F32NegIndefQNaN, F32DefNaN, F32DefNaN));
        CheckPreservedExcept(vecs, div_res.vecs, 1);
    }

    // Signed zero across all 4 rounding modes while another lane enters the NaN fixup path.
    for (u32 rmode = 0; rmode < 4; ++rmode) {
        const u32 expected_zero = rmode == 2 ? F32NegZero : F32PosZero; // RM gives -0.0
        auto vecs = MakeSentinelVectors();
        vecs[1] = Pack4S(F32PosZero, F32NegZero, F32PosQNaN1, F32PosInf);
        vecs[2] = Pack4S(F32NegZero, F32NegZero, F32NegSNaN2, F32NegInf);
        const auto res = RunProgram({EncodeVecFp(VecFpOp::Add, true, false, 0, 1, 2), Svc0}, vecs,
                                    rmode << 22);
        INFO("rmode=" << rmode);
        CHECK(res.vecs[0] == Pack4S(expected_zero, F32NegZero, F32NegSNaN2Quiet, F32DefNaN));
        CheckPreservedExcept(vecs, res.vecs, 0);
    }

    // FPCR.FZ = 1 (DAZ/FTZ): denormal * +Inf and +0.0 / denormal generate ARM +DefaultNaN.
    {
        auto vecs = MakeSentinelVectors();
        vecs[1] = Pack4S(F32Denorm, F32PosZero, F32PosQNaN1, F32Two);
        vecs[2] = Pack4S(F32PosInf, F32PosInf, F32NegSNaN2, F32Four);
        const auto mul_res =
            RunProgram({EncodeVecFp(VecFpOp::Mul, true, false, 0, 1, 2), Svc0}, vecs, FpcrFz);
        CHECK(mul_res.vecs[0] == Pack4S(F32DefNaN, F32DefNaN, F32NegSNaN2Quiet, F32Eight));

        vecs[1] = {F64PosZero, F64Denorm};
        vecs[2] = {F64Denorm, F64Denorm};
        const auto div_res =
            RunProgram({EncodeVecFp(VecFpOp::Div, true, true, 0, 1, 2), Svc0}, vecs, FpcrFz);
        CHECK(div_res.vecs[0] == Vector{F64DefNaN, F64DefNaN});
    }

    // FPCR.DN = 1 fallback: every NaN result becomes +DefaultNaN, finite/signed-zero untouched.
    {
        auto vecs = MakeSentinelVectors();
        vecs[1] = Pack4S(F32PosQNaN1, F32NegSNaN2, F32PosInf, F32NegZero);
        vecs[2] = Pack4S(F32NegSNaN2, F32One, F32NegInf, F32NegZero);
        const auto res =
            RunProgram({EncodeVecFp(VecFpOp::Add, true, false, 0, 1, 2), Svc0}, vecs, FpcrDn);
        CHECK(res.vecs[0] == Pack4S(F32DefNaN, F32DefNaN, F32DefNaN, F32NegZero));
        CheckPreservedExcept(vecs, res.vecs, 0);
    }

    // Unsafe_InaccurateNaN fallback: finite lanes remain exact, NaN lanes produce NaNs, sources
    // stay intact.
    {
        auto vecs = MakeSentinelVectors();
        vecs[1] = Pack4S(F32PosQNaN1, F32PosInf, F32NegZero, F32Two);
        vecs[2] = Pack4S(F32NegSNaN2, F32NegInf, F32NegZero, F32Four);
        const auto res =
            RunProgram({EncodeVecFp(VecFpOp::Add, true, false, 0, 1, 2), Svc0}, vecs, 0, false,
                       true);
        CHECK(IsNaN32(static_cast<u32>(res.vecs[0][0])));
        CHECK(IsNaN32(static_cast<u32>(res.vecs[0][0] >> 32)));
        CHECK(static_cast<u32>(res.vecs[0][1]) == F32NegZero);
        CHECK(static_cast<u32>(res.vecs[0][1] >> 32) == F32Six);
        CheckPreservedExcept(vecs, res.vecs, 0);

        vecs[1] = {F64PosQNaN1, F64Two};
        vecs[2] = {F64NegSNaN2, F64Four};
        const auto res64 =
            RunProgram({EncodeVecFp(VecFpOp::Add, true, true, 0, 1, 2), Svc0}, vecs, 0, false,
                       true);
        CHECK(IsNaN64(res64.vecs[0][0]));
        CHECK(res64.vecs[0][1] == F64Six);
        CheckPreservedExcept(vecs, res64.vecs, 0);
    }
}

TEST_CASE("JIT: A64 vector FP inline NaN fixup preserves live 128-bit load and guest call stack",
          "[jit][fp][vector_arith]") {
    // Without fastmem/page_table, LDR Q5, [X0] uses the MemoryRead128 callback and defines V5 in
    // xmm1 on x64. Executing a NaN-triggering FADD.4S inside a BL/RET frame with host_call_return
    // enabled exercises stack spill/restore of xmm1/xmm2 and unaligned-safe vmovups handling.
    const std::vector<u32> code{
        BlPlus8,
        Svc0,
        EncodeLdrQ(5, 0),                    // LDR Q5, [X0]
        EncodeVecFp(VecFpOp::Add, true, false, 0, 1, 2), // FADD V0.4S, V1.4S, V2.4S
        EncodeAdd2D(6, 5, 5),                // ADD V6.2D, V5.2D, V5.2D
        RetX30,
    };
    const Vector loaded{0x1111222233334444ULL, 0x0102030405060708ULL};
    const Vector doubled{0x2222444466668888ULL, 0x020406080A0C0E10ULL};

    for (const bool codegen_options : {false, true}) {
        auto vecs = MakeSentinelVectors();
        vecs[1] = Pack4S(F32PosQNaN1, F32PosInf, F32NegIndefQNaN, F32Two);
        vecs[2] = Pack4S(F32NegSNaN2, F32NegInf, F32One, F32Four);
        const auto res = RunProgram(code, vecs, 0, codegen_options, false, loaded, 0x2000);
        INFO("codegen_options=" << codegen_options);
        CHECK(res.vecs[0] == Pack4S(F32NegSNaN2Quiet, F32DefNaN, F32NegIndefQNaN, F32Six));
        CHECK(res.vecs[5] == loaded);
        CHECK(res.vecs[6] == doubled);
        CHECK(res.vecs[1] == vecs[1]);
        CHECK(res.vecs[2] == vecs[2]);
    }
}
