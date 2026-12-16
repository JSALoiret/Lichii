#include <stdexcept>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace {
namespace IR = Shader::IR;

class RectEnvironment final : public Shader::Environment {
public:
    bool rectangle{true};

    u64 ReadInstruction(u32) override { throw std::logic_error("Unexpected instruction read"); }
    u32 ReadCbufValue(u32 index, u32 offset) override {
        REQUIRE(index == 0);
        REQUIRE((offset == 0 || offset == 4));
        return offset;
    }
    Shader::TextureType ReadTextureType(u32 handle) override {
        return rectangle && handle == 4 ? Shader::TextureType::Color2DRect
                                        : Shader::TextureType::Color2D;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32) override { return false; }
    u32 ReadViewportTransformState() override { return 1; }
    u32 TextureBoundBuffer() const override { return 0; }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {1, 1, 1}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}
};
}

TEST_CASE("A pool query without a typed handle use cannot assume 2D", "[shader][pool_query]") {
    Shader::ObjectPool<IR::Inst> pool{256};
    IR::Block block{pool};
    IR::Program program;
    program.stage = Shader::Stage::Compute;
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    RectEnvironment env;
    IR::IREmitter ir{block};
    const auto query = ir.ImageQueryDimension(ir.LocalInvocationIdX(), ir.Imm32(0), ir.Imm1(false));
    static_cast<void>(ir.CompositeExtract(query, 2));
    Shader::HostTranslateInfo host;
    host.support_pool_textures = true;
    host.ApplyDescriptorLimitPolicy();
    REQUIRE_THROWS_AS(Shader::Optimization::TexturePass(env, program, host),
                      Shader::NotImplementedException);
}

TEST_CASE("A pool query can recompute its typed fetch handle", "[shader][pool_query]") {
    using enum Shader::TextureType;
    for (const auto& [type, same] : {std::pair{Color2D, true}, std::pair{ColorArray2D, true},
                                     std::pair{Color2D, false}}) {
        CAPTURE(type, same);
        Shader::ObjectPool<IR::Inst> pool{256};
        IR::Block block{pool};
        IR::Program program;
        program.stage = Shader::Stage::Compute;
        program.blocks = {&block};
        program.post_order_blocks = {&block};
        RectEnvironment env;
        IR::IREmitter ir{block};
        IR::TextureInstInfo flags{};
        flags.type.Assign(type);
        const auto index = ir.IAdd(ir.LocalInvocationIdX(), ir.Imm32(256));
        const auto coords = type == Color2D
                                ? ir.CompositeConstruct(ir.Imm32(1), ir.Imm32(2))
                                : ir.CompositeConstruct(ir.Imm32(1), ir.Imm32(2), ir.Imm32(3));
        static_cast<void>(ir.ImageFetch(index, coords, {}, ir.Imm32(0), {}, flags));
        const auto other = ir.IAdd(ir.LocalInvocationIdX(), ir.Imm32(same ? 256 : 257));
        const auto query = ir.ImageQueryDimension(other, ir.Imm32(0), ir.Imm1(false));
        static_cast<void>(ir.CompositeExtract(query, 2));
        Shader::HostTranslateInfo host;
        host.support_pool_textures = true;
        host.ApplyDescriptorLimitPolicy();
        if (same) {
            Shader::Optimization::TexturePass(env, program, host);
            REQUIRE(query.Inst()->Flags<IR::TextureInstInfo>().type == type);
        } else {
            REQUIRE_THROWS_AS(Shader::Optimization::TexturePass(env, program, host),
                              Shader::NotImplementedException);
        }
    }
}

TEST_CASE("Rectangle size queries use the sampled descriptor", "[shader][upstream_rect]") {
    for (const bool rectangle : {false, true}) {
        CAPTURE(rectangle);
        Shader::ObjectPool<IR::Inst> pool{256};
        IR::Block block{pool};
        IR::Program program;
        program.stage = Shader::Stage::Fragment;
        program.blocks = {&block};
        program.post_order_blocks = {&block};
        RectEnvironment env;
        env.rectangle = rectangle;
        IR::IREmitter ir{block};
        IR::TextureInstInfo flags{};
        flags.type.Assign(Shader::TextureType::Color2D);
        const auto coords{ir.CompositeConstruct(ir.Imm32(320.0f), ir.Imm32(180.0f))};
        static_cast<void>(ir.ImageSampleImplicitLod(ir.GetCbuf(ir.Imm32(0), ir.Imm32(0)),
                                                   coords, ir.Imm32(0.0f), {}, {}, flags));
        const auto sample{ir.ImageSampleImplicitLod(ir.GetCbuf(ir.Imm32(0), ir.Imm32(4)),
                                                   coords, ir.Imm32(0.0f), {}, {}, flags)};
        Shader::HostTranslateInfo host;
        host.ApplyDescriptorLimitPolicy();
        Shader::Optimization::TexturePass(env, program, host);
        REQUIRE(program.info.texture_descriptors.size() == 2);
        REQUIRE(sample.Inst()->Flags<IR::TextureInstInfo>().descriptor_index == 1);
        size_t queries{};
        for (const IR::Inst& inst : block.Instructions()) {
            if (inst.GetOpcode() != IR::Opcode::ImageQueryDimensions) {
                continue;
            }
            ++queries;
            CHECK(inst.Flags<IR::TextureInstInfo>().descriptor_index == 1);
            CHECK(inst.Arg(0).U32() == 0);
        }
        CHECK(queries == (rectangle ? 1U : 0U));
        CHECK((sample.Inst()->Arg(1) == coords) == !rectangle);
    }
}
