// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvn_hostseg.h"
#include "nvn_mesh.h"
#include "nvn_mesh_frag.h"

#define CHECK(expression)                                                                          \
    do {                                                                                           \
        if (!(expression)) {                                                                       \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expression);                       \
            exit(EXIT_FAILURE);                                                                    \
        }                                                                                          \
    } while (0)

enum { ArenaSize = 4 << 20 };

int vka_host_tick_done(uint64_t tick);
unsigned vka_rc_stage_keys(int stage, uint64_t** out);
uint64_t vka_fence_next(void);
void vka_fence_cpu(uint64_t fence, void* ops, int n, void (*run)(void*, int));
void vka_draw_stats(uint64_t* draws, uint64_t* skipped, uint64_t* dispatches, uint64_t* pipelines);

static _Atomic unsigned profiled_draws;

void dm_log(const char* file, int line, const char* func, const char* fmt, ...);
void dm_log(const char* file, int line, const char* func, const char* fmt, ...) {
    if (!strstr(fmt, "gpu prof: step")) {
        return;
    }
    char text[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(text, sizeof(text), fmt, args);
    va_end(args);
    if (strstr(text, " first vp=")) {
        CHECK(strstr(text, " sc=13x15 "));
        ++profiled_draws;
    }
}

static int tick_done(void* context, uint64_t tick) {
    CHECK(tick == 42);
    return *(int*)context;
}

static uint64_t translation_stamp(void) {
    uint64_t* keys;
    vka_rc_stage_keys(5, &keys);
    free(keys);
    const char* directory = getenv("DM_TEMP");
    CHECK(directory != NULL);
    char path[1024];
    snprintf(path, sizeof(path), "%s/vk_recompiled.bin", directory);
    FILE* file = fopen(path, "rb");
    CHECK(file != NULL);
    uint32_t magic;
    uint64_t stamp;
    CHECK(fread(&magic, sizeof(magic), 1, file) == 1);
    CHECK(fread(&stamp, sizeof(stamp), 1, file) == 1);
    fclose(file);
    return stamp;
}

static void* map_view(void* context, uint64_t address, uint64_t size, uint64_t* unmapped) {
    CHECK(address < ArenaSize && size <= ArenaSize - address);
    *unmapped = 0;
    return (uint8_t*)context + address;
}

static void unmap_view(void* context, void* view, uint64_t size) {}

static void* backing(void* context, uint64_t address) {
    return address < ArenaSize ? (uint8_t*)context + address : NULL;
}

static uint64_t call(const char* name, const uint64_t args[8]) {
    for (int i = 0; i < nvn_direct_name_count(); ++i) {
        if (strcmp(name, nvn_direct_name(i)) == 0) {
            CHECK(nvn_direct_implemented(i));
            uint64_t result = 0;
            return nvn_direct_call(i, args, (uint64_t[8]){0}, 0xf000, 0, &result);
        }
    }
    fprintf(stderr, "Missing NVN entry point: %s\n", name);
    exit(EXIT_FAILURE);
}

#define NVN(name, ...) call("nvn" #name, (uint64_t[8]){__VA_ARGS__})

static int translate(void* context, const nvn_direct_shader_source* source,
                     nvn_direct_shader* shader) {
    *shader = (nvn_direct_shader){0};
    if (source->nvn_stage == 0) {
        return emit_reset(source, shader);
    }
    shader->ssbo_align = 16;
    if (source->nvn_stage == 6) {
        CHECK(source->mesh_emulation && source->first_binding == 64);
        emit_task(shader, source->first_binding, source->mesh_emulation == NVN_DIRECT_MESH_INDIRECT,
                  source->code[2] != 0);
        return 1;
    }
    if (source->nvn_stage == 7) {
        CHECK(source->mesh_emulation && !source->first_binding);
        CHECK(source->code[1] <= 2);
        emit_triangle(shader, source->mesh_emulation == NVN_DIRECT_MESH_INDIRECT,
                      source->code[1], source->task_payload_words == 32, source->code[2] != 0);
        return 1;
    }
    if (source->nvn_stage == 1) {
        if (source->per_primitive_inputs) {
            CHECK(source->per_primitive_inputs == 0xb && source->mesh_emulation);
            emit_primitive_pixel(shader, source);
            return 1;
        }
        shader->spirv = (uint32_t*)mesh_frag;
        shader->spirv_words = sizeof(mesh_frag) / sizeof(uint32_t);
        shader->input_mask = 1;
        shader->output_mask = 1;
        return 1;
    }
    return 0;
}

static void free_shader(void* context, nvn_direct_shader* shader) {
    if (shader->desc_count == 2 && shader->descs[1].kind == NVN_DIRECT_DESC_RESET_MAP) {
        free(shader->spirv);
        free(shader->descs);
    }
}

static void profile_indexed_draw(uint8_t* arena, uint64_t commands, uint64_t pool, uint64_t queue,
                                 uint64_t storage) {
    enum { Handle = 0x8000 };
    const uint64_t indices = storage + 0x80000;
    const uint64_t args = indices + 32;
    const uint16_t elements[] = {1, 2, 3, 4, 5};
    const uint32_t indirect[] = {5, 1, 0, 0, 0};
    memcpy(arena + indices, elements, sizeof(elements));
    memcpy(arena + args, indirect, sizeof(indirect));
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 0x40000);
    NVN(CommandBufferBeginRecording, commands);
    NVN(CommandBufferSetScissor, commands, 0, 0, 7, 9);
    NVN(CommandBufferDrawElementsIndirect, commands, NVN_DRAW_PRIMITIVE_POINTS,
        NVN_INDEX_TYPE_UNSIGNED_BYTE, indices, args);
    NVN(CommandBufferSetScissor, commands, 0, 0, 13, 15);
    NVN(CommandBufferDrawElementsIndirect, commands, NVN_DRAW_PRIMITIVE_POINTS,
        NVN_INDEX_TYPE_UNSIGNED_SHORT, indices, args);
    const uint64_t handle = NVN(CommandBufferEndRecording, commands);
    CHECK(handle != 0);
    memcpy(arena + Handle, &handle, sizeof(handle));
    uint64_t draws, skipped, draws_after, skipped_after;
    vka_draw_stats(&draws, &skipped, NULL, NULL);
    profiled_draws = 0;
    for (unsigned frame = 1; frame <= 2; ++frame) {
        mtl_set_frame(frame);
        NVN(QueueSubmitCommands, queue, 1, Handle);
        NVN(QueueFinish, queue);
    }
    vka_draw_stats(&draws_after, &skipped_after, NULL, NULL);
    CHECK(skipped_after - skipped == 2);
    CHECK(draws_after - draws == 2);
    CHECK(profiled_draws == 1);
}

static void reset_draw(uint8_t* arena, uint64_t device, uint64_t pool, uint64_t queue,
                       uint64_t commands, uint64_t storage) {
    enum { Program = 0x9000, Data = 0xa000, Control = 0xb000, Handle = 0x8000 };
    const uint64_t code = storage + 0x60000;
    const uint64_t list = storage + 0x70000;
    const uint64_t record = storage + 0x78004;
    prepare_reset_program(arena + code);
    nvn_direct_shader_source source = {.code = arena + code, .code_size = 512};
    nvn_direct_shader shader = {0};
    arena[code + 0x80] ^= 1;
    CHECK(!emit_reset(&source, &shader));
    arena[code + 0x80] ^= 1;
    uint32_t* ctrl = (uint32_t*)(arena + Control);
    memset(ctrl, 0, 256);
    ctrl[0] = 0x98761234;
    ctrl[1] = 0xc9;
    ctrl[0x38 / 4] = 512;
    ctrl[0x44 / 4] = 512;
    memcpy(arena + Data, (uint64_t[]){code, Control}, 16);
    CHECK(NVN(ProgramInitialize, Program, device));
    CHECK(NVN(ProgramSetShaders, Program, 1, Data));
    const uint64_t tail = storage + 0x100000 - 4;
    memcpy(arena + list, (uint64_t[]){record + 32, 0, tail, record + 1, record}, 40);
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 0x40000);
    NVN(CommandBufferBeginRecording, commands);
    NVN(CommandBufferClearBuffer, commands, record - 4, 64, 0xabababab);
    NVN(CommandBufferClearBuffer, commands, tail, 4, 0xabababab);
    NVN(CommandBufferClearBuffer, commands, list + 8, 4, record + 64);
    NVN(CommandBufferSetRenderTargets, commands, 0, 0, 0, 0, 0);
    NVN(CommandBufferSetViewport, commands, 0, 0, 16, 16);
    NVN(CommandBufferSetScissor, commands, 0, 0, 16, 16);
    NVN(CommandBufferBindProgram, commands, Program, 1);
    NVN(CommandBufferBindStorageBuffer, commands, 0, 0, list, 40);
    NVN(CommandBufferDrawArrays, commands, NVN_DRAW_PRIMITIVE_POINTS, 1, 5);
    const uint64_t handle = NVN(CommandBufferEndRecording, commands);
    memcpy(arena + Handle, &handle, sizeof(handle));
    NVN(QueueSubmitCommands, queue, 1, Handle);
    NVN(QueueFinish, queue);
    const uint32_t expected[] = {0, 1, 0, 0, 0};
    CHECK(memcmp(arena + record, expected, sizeof(expected)) == 0);
    CHECK(memcmp(arena + record + 64, expected, sizeof(expected)) == 0);
    CHECK(arena[record - 1] == 0xab && arena[record + 20] == 0xab);
    CHECK(arena[record + 32] == 0xab && arena[tail] == 0xab);

    const uint64_t attributes = 0xc000;
    memset(arena + attributes, 0, 32 * sizeof(NVNvertexAttribState));
    NVN(VertexAttribStateSetFormat, attributes + 31 * sizeof(NVNvertexAttribState),
        NVN_FORMAT_R32UI, 0);
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 0x40000);
    NVN(CommandBufferBeginRecording, commands);
    NVN(CommandBufferClearBuffer, commands, record, 20, 0xabababab);
    NVN(CommandBufferBindVertexAttribState, commands, 32, attributes);
    NVN(CommandBufferDrawArrays, commands, NVN_DRAW_PRIMITIVE_POINTS, 1, 5);
    const uint64_t repeat = NVN(CommandBufferEndRecording, commands);
    memcpy(arena + Handle, &repeat, sizeof(repeat));
    uint64_t before, after;
    mtl_create_stats(NULL, &before);
    NVN(QueueSubmitCommands, queue, 1, Handle);
    NVN(QueueFinish, queue);
    mtl_create_stats(NULL, &after);
    CHECK(memcmp(arena + record, expected, sizeof(expected)) == 0);
    CHECK(after == before);
    profile_indexed_draw(arena, commands, pool, queue, storage);
    NVN(ProgramFinalize, Program);
}

static void reuse_command_memory(uint8_t* arena, uint64_t device, uint64_t pool,
                                 uint64_t commands, uint64_t storage) {
    enum { Builder = 0x50000, OtherQueue = 0x51000, Handle = 0x8000 };
    memset(arena + storage, 0, 0x40000);
    NVN(QueueBuilderSetDefaults, Builder);
    NVN(QueueBuilderSetDevice, Builder, device);
    CHECK(NVN(QueueInitialize, OtherQueue, Builder));
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 0x40000);
    NVN(CommandBufferBeginRecording, commands);
    NVN(CommandBufferSetRenderTargets, commands, 0, 0, 0, 0, 0);
    const uint64_t handle = NVN(CommandBufferEndRecording, commands);
    memcpy(arena + Handle, &handle, sizeof(handle));
    NVN(QueueSubmitCommands, OtherQueue, 1, Handle);
    NVN(QueueFinish, OtherQueue);
    NVN(QueueFinalize, OtherQueue);
}

static void mesh_draw(uint8_t* arena, uint64_t device, uint64_t pool, uint64_t queue,
                      uint64_t commands, uint64_t storage, int primitive, int task, int volume) {
    enum {
        Program = 0x9000, Data = 0xa000, Control = 0xb000, Builder = 0xc000, Target = 0xd000,
        Targets = 0xe000, Region = 0xe100, Color = 0xe200, Pixels = 0x40000, Handle = 0x8000,
    };
    NVN(TextureBuilderSetDefaults, Builder);
    NVN(TextureBuilderSetDevice, Builder, device);
    const int layered = primitive == 2;
    NVN(TextureBuilderSetTarget, Builder,
        layered ? NVN_TEXTURE_TARGET_2D_ARRAY : NVN_TEXTURE_TARGET_2D);
    NVN(TextureBuilderSetFormat, Builder, NVN_FORMAT_RGBA8);
    NVN(TextureBuilderSetSize2D, Builder, 16, 16);
    if (layered) {
        NVN(TextureBuilderSetDepth, Builder, 2);
    }
    NVN(TextureBuilderSetStorage, Builder, pool, 0xa0000);
    CHECK(NVN(TextureInitialize, Target, Builder));
    *(uint64_t*)(arena + Targets) = Target;
    CHECK(NVN(ProgramInitialize, Program, device));
    for (int i = 0; i < 2 + task; i++) {
        const int base = Control + i * 256;
        uint32_t* ctrl = (uint32_t*)(arena + base);
        memset(ctrl, 0, 256);
        ctrl[0] = 0x98761234;
        ctrl[1] = 0xc9;
        ctrl[0x44 / 4] = 256;
        arena[base + 0x56] = i == 2 ? 6 : i ? 1 : 7;
        uint64_t* input = (uint64_t*)(arena + Data + i * 16);
        input[0] = storage + 0x50000 + i * 256;
        input[1] = base;
        arena[input[0]] = arena[base + 0x56];
        arena[input[0] + 1] = i ? 0 : primitive;
        arena[input[0] + 2] = i == 1 ? 0 : volume;
    }
    CHECK(NVN(ProgramSetShaders, Program, 2 + task, Data));
    memcpy(arena + Color, (float[4]){1, 0, 0, 1}, 4 * sizeof(float));
    *(NVNcopyRegion*)(arena + Region) = (NVNcopyRegion){0, 0, 0, 16, 16, layered ? 2 : 1};
    const struct {
        int indirect;
        uint32_t first, count, pixel;
    } draws[] = {
        {0, 6, 1, 0xff0000ff},
        {0, 6, 2, 0xff00ff00},
        {1, 6, 2, 0xff00ff00},
        {1, 6, 1, 0xff0000ff},
        {1, 7, 0, 0xff0000ff},
        {1, 0, UINT32_MAX, 0xff0000ff},
        {1, UINT32_MAX, 9, 0xff0000ff},
        {1, 0, 8, 0xff00ff00},
        {1, 7, 1, 0xff00ff00},
    };
    const struct {
        int indirect;
        uint32_t x, y, z, pixel;
    } volumes[] = {
        {0, 2, 3, 2, 0xff00ff00}, {0, 3, 2, 2, 0xff0000ff}, {0, 2, 3, 0, 0xff0000ff},
        {1, 2, 3, 2, 0xff00ff00}, {1, 3, 2, 2, 0xff0000ff}, {1, 0, 3, 2, 0xff0000ff},
        {1, 65536, 65536, 2, 0xff0000ff},
    };
    const size_t n =
        volume ? sizeof(volumes) / sizeof(volumes[0]) : sizeof(draws) / sizeof(draws[0]);
    for (size_t i = 0; i < n; ++i) {
        NVN(CommandBufferAddCommandMemory, commands, pool, 0, 0x40000);
        NVN(CommandBufferBeginRecording, commands);
        NVN(CommandBufferSetRenderTargets, commands, 1, Targets, 0, 0, 0);
        NVN(CommandBufferSetViewport, commands, 0, 0, 16, 16);
        NVN(CommandBufferSetScissor, commands, 0, 0, 16, 16);
        NVN(CommandBufferClearColor, commands, 0, Color, 0xf);
        NVN(CommandBufferBindProgram, commands, Program, task ? 0xc2 : 0x82);
        NVN(CommandBufferDrawMeshTasks, commands, 7, 0);
        if (volume && volumes[i].indirect) {
            const uint64_t args = storage + 0x90004;
            NVN(CommandBufferClearBuffer, commands, args, 4, volumes[i].x);
            NVN(CommandBufferClearBuffer, commands, args + 4, 4, volumes[i].y);
            NVN(CommandBufferClearBuffer, commands, args + 8, 4, volumes[i].z);
            NVN(CommandBufferDrawMeshTasks3DIndirect, commands, args);
        } else if (volume) {
            NVN(CommandBufferDrawMeshTasks3D, commands, volumes[i].x, volumes[i].y, volumes[i].z);
        } else if (draws[i].indirect) {
            const uint64_t args = storage + 0x90004;
            NVN(CommandBufferClearBuffer, commands, args, 4, draws[i].count);
            const uint32_t first =
                task && draws[i].first != UINT32_MAX ? draws[i].first + 2 : draws[i].first;
            NVN(CommandBufferClearBuffer, commands, args + 4, 4, first);
            NVN(CommandBufferDrawMeshTasksIndirect, commands, args);
        } else if (task) {
            NVN(CommandBufferDrawMeshTasks, commands, 8, 1);
            NVN(CommandBufferDrawMeshTasks, commands, 8, draws[i].count);
        } else {
            NVN(CommandBufferDrawMeshTasks, commands, draws[i].first, draws[i].count);
        }
        const uint64_t handle = NVN(CommandBufferEndRecording, commands);
        memcpy(arena + Handle, &handle, sizeof(handle));
        NVN(QueueSubmitCommands, queue, 1, Handle);
        NVN(QueueFinish, queue);
        memset(arena + Pixels, 0, (layered ? 2 : 1) * 16 * 16 * 4);
        NVN(TextureReadTexels, Target, 0, Region, Pixels);
        if (layered) {
            CHECK(((uint32_t*)(arena + Pixels))[8 * 16 + 8] == 0xff0000ff);
            CHECK(((uint32_t*)(arena + Pixels))[16 * 16 + 8 * 16 + 8] ==
                  (draws[i].pixel == 0xff00ff00 ? 0xffff00ff : 0xff0000ff));
            continue;
        }
        const uint32_t expected = volume ? volumes[i].pixel
                                  : primitive && draws[i].pixel == 0xff00ff00 ? 0xffff0000
                                                                             : draws[i].pixel;
        CHECK(((uint32_t*)(arena + Pixels))[8 * 16 + 8] == expected);
    }
    if (!primitive) {
        reuse_command_memory(arena, device, pool, commands, storage);
        const uint64_t args = storage + 0x90004, count = args + 64;
        const struct {
            int counted;
            uint32_t count, stride, pixel;
        } cases[] = {
            {1, 0, 16, 0xff0000ff}, {1, 1, 16, 0xff0000ff}, {1, 2, 16, 0xff00ff00},
            {1, UINT32_MAX, 16, 0xff00ff00}, {0, 2, 16, 0xff00ff00}, {0, 2, 4, 0xff0000ff},
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            const uint64_t second = args + cases[i].stride;
            NVN(CommandBufferAddCommandMemory, commands, pool, 0, 0x40000);
            NVN(CommandBufferBeginRecording, commands);
            NVN(CommandBufferClearBuffer, commands, args, 32, 0);
            NVN(CommandBufferClearBuffer, commands, second, 4, volume ? 2 : 1);
            NVN(CommandBufferClearBuffer, commands, second + 4, 4, volume ? 2 : task ? 9 : 7);
            if (volume) {
                NVN(CommandBufferClearBuffer, commands, second + 8, 4, 3);
            }
            NVN(CommandBufferClearBuffer, commands, count, 4, cases[i].count);
            NVN(CommandBufferClearColor, commands, 0, Color, 0xf);
            if (volume && cases[i].counted) {
                NVN(CommandBufferMultiDrawMeshTasks3DIndirectCount, commands, args, count, 2,
                    cases[i].stride);
            } else if (volume) {
                NVN(CommandBufferMultiDrawMeshTasks3DIndirect, commands, args, 2, cases[i].stride);
            } else if (cases[i].counted) {
                NVN(CommandBufferMultiDrawMeshTasksIndirectCount, commands, args, count, 2,
                    cases[i].stride);
            } else {
                NVN(CommandBufferMultiDrawMeshTasksIndirect, commands, args, 2, cases[i].stride);
            }
            const uint64_t handle = NVN(CommandBufferEndRecording, commands);
            memcpy(arena + Handle, &handle, sizeof(handle));
            NVN(QueueSubmitCommands, queue, 1, Handle);
            NVN(QueueFinish, queue);
            NVN(TextureReadTexels, Target, 0, Region, Pixels);
            CHECK(((uint32_t*)(arena + Pixels))[8 * 16 + 8] == cases[i].pixel);
        }
    }
    NVN(ProgramFinalize, Program);
    NVN(TextureFinalize, Target);
}

static void acceleration_sizes(uint8_t* arena) {
    enum { Info = 0x9000, Geometry = 0xa000, Sizes = 0xb000 };
    uint64_t* info = (uint64_t*)(arena + Info);
    uint64_t* geometry = (uint64_t*)(arena + Geometry);
    uint64_t* sizes = (uint64_t*)(arena + Sizes);
    info[1] = Geometry;
    info[2] = 1;
    geometry[0] = 3;
    geometry[2] = 4096;
    sizes[0] = sizes[1] = sizes[2] = 0x100000001ULL;
    NVN(DeviceCalculateAccelerationStructureMemoryRequirements, 0, Info, Sizes, Sizes + 8,
        Sizes + 16);
    CHECK(sizes[0] == 0x131000 && sizes[1] == 0x70000 && sizes[2] == 0);
    info[2] = 2;
    NVN(DeviceCalculateAccelerationStructureMemoryRequirements, 0, Info, Sizes, Sizes + 8, 0);
    CHECK(sizes[0] == 0x100000 && sizes[1] == 0x100000);
    info[2] = 1;
    geometry[2] = UINT64_MAX;
    NVN(DeviceCalculateAccelerationStructureMemoryRequirements, 0, Info, 0, Sizes + 8, 0);
    CHECK(sizes[0] == 0x100000 && sizes[1] == 0x70000000);
}

static void linear_write(uint8_t* arena, uint64_t device, uint64_t pool, uint64_t storage,
                         int flags, unsigned stride) {
    enum { Builder = 0x9000, Texture = 0xa000, Region = 0xb000, Source = 0xc000, Offset = 0x60000 };
    NVN(TextureBuilderSetDefaults, Builder);
    NVN(TextureBuilderSetDevice, Builder, device);
    NVN(TextureBuilderSetFlags, Builder, flags);
    NVN(TextureBuilderSetTarget, Builder, NVN_TEXTURE_TARGET_2D);
    NVN(TextureBuilderSetFormat, Builder, NVN_FORMAT_RGBA8);
    NVN(TextureBuilderSetSize2D, Builder, 4, 3);
    NVN(TextureBuilderSetStride, Builder, stride);
    NVN(TextureBuilderSetStorage, Builder, pool, Offset);
    CHECK(NVN(TextureInitialize, Texture, Builder));
    const size_t pitch = stride ? stride : 32;
    uint8_t* dst = arena + storage + Offset;
    memset(dst, 0x77, 3 * pitch);
    for (int i = 0; i < 48; i++) arena[Source + i] = (uint8_t)i;
    NVNcopyRegion* region = (NVNcopyRegion*)(arena + Region);
    *region = (NVNcopyRegion){0, 0, 0, 4, 3, 1};
    NVN(TextureWriteTexels, Texture, 0, Region, Source);
    for (int y = 0; y < 3; y++) {
        CHECK(memcmp(dst + y * pitch, arena + Source + 16 * y, 16) == 0);
        CHECK(dst[y * pitch + 16] == 0x77);
    }
    *region = (NVNcopyRegion){1, 1, 0, 2, 2, 1};
    NVN(TextureWriteTexelsStrided, Texture, 0, Region, Source, 12, 0);
    CHECK(memcmp(dst + pitch + 4, arena + Source, 8) == 0);
    CHECK(memcmp(dst + 2 * pitch + 4, arena + Source + 12, 8) == 0);
    CHECK(dst[pitch + 3] == 19 && dst[2 * pitch + 12] == 44);
    NVN(TextureFinalize, Texture);
}

static void overflow_record(uint8_t* arena, uint64_t commands, uint64_t pool, uint64_t queue,
                            uint64_t storage, uint64_t output) {
    enum { Handle = 0x8000 };
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 32);
    NVN(CommandBufferSetMemoryCallback, commands, 0x1234);
    NVN(CommandBufferSetCommandMemoryCallbackEnabled, commands, 0);
    CHECK(((const cmd_t*)(arena + commands))->callback_disabled);
    NVN(CommandBufferSetCommandMemoryCallbackEnabled, commands, 0x101);
    CHECK(!((const cmd_t*)(arena + commands))->callback_disabled);
    NVN(CommandBufferSetCommandMemoryCallbackEnabled, commands, 0x100);
    NVN(CommandBufferBeginRecording, commands);
    NVN(CommandBufferSetViewport, commands, 0, 0, 16, 16);
    NVN(CommandBufferClearBuffer, commands, output, 4, 0x55555555);
    const uint64_t handle = NVN(CommandBufferEndRecording, commands);
    nvn_direct_guest_call callback;
    CHECK(!nvn_direct_guest_call_take(&callback));
    CHECK(handle == storage);
    const uint8_t* segment = ((const cmd_t*)(arena + commands))->seg;
    CHECK(nvn_hostseg_busy(segment) == 1);
    NVN(CommandBufferAddCommandMemory, commands, pool, 32, 32);
    CHECK(nvn_hostseg_busy(segment) == 1);
    memcpy(arena + Handle, &handle, sizeof(handle));
    NVN(QueueSubmitCommands, queue, 1, Handle);
    NVN(QueueFinish, queue);
    CHECK(arena[output] == 0x55);
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 32);
    CHECK(nvn_hostseg_busy(segment) == 0);
}

static void acquire_wait(uint8_t* arena, uint64_t queue) {
    enum { Sync = 0xd000 };
    queue_t* q = (queue_t*)(arena + queue);
    sync_t* sync = (sync_t*)(arena + Sync);
    const uint64_t first = vka_fence_next();
    const uint64_t second = vka_fence_next();
    *sync = (sync_t){.fenced = 2, .fence = second};
    CHECK(NVN(QueueWaitSync, queue, Sync));
    CHECK(q->nwait == 2 && q->wait_fence[0] == first && q->wait_fence[1] == second);
    CHECK(NVN(QueueWaitSync, queue, Sync) && q->nwait == 2);
    vka_fence_cpu(first, NULL, 0, NULL);
    vka_fence_cpu(second, NULL, 0, NULL);
}

static void short_tail_record(uint8_t* arena, uint64_t commands, uint64_t pool, uint64_t queue,
                              uint64_t storage, uint64_t output) {
    enum { Handle = 0x8000 };
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 32);
    NVN(CommandBufferSetMemoryCallback, commands, 0);
    NVN(CommandBufferBeginRecording, commands);
    NVN(CommandBufferBarrier, commands, 0);
    CHECK(NVN(CommandBufferEndRecording, commands) == storage);
    CHECK(NVN(CommandBufferGetCommandMemoryFree, commands) == 8);
    NVN(CommandBufferBeginRecording, commands);
    NVN(CommandBufferClearBuffer, commands, output, 4, 0x77777777);
    const uint64_t handle = NVN(CommandBufferEndRecording, commands);
    const uint8_t* segment = ((const cmd_t*)(arena + commands))->seg;
    CHECK(nvn_hostseg_busy(segment) == 1);
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 24);
    CHECK(nvn_hostseg_busy(segment) == 1);
    memcpy(arena + Handle, &handle, sizeof(handle));
    NVN(QueueSubmitCommands, queue, 1, Handle);
    NVN(QueueFinish, queue);
    CHECK(arena[output] == 0x77);
    NVN(CommandBufferAddCommandMemory, commands, pool, 0, 32);
    CHECK(nvn_hostseg_busy(segment) == 0);
}

static void clear_buffer(uint8_t* arena, uint32_t value, int layer_output) {
    enum {
        DeviceBuilder = 0x1000,
        Device = 0x2000,
        QueueBuilder = 0x3000,
        Queue = 0x4000,
        PoolBuilder = 0x5000,
        Pool = 0x6000,
        Commands = 0x7000,
        Handles = 0x8000,
        Control = 0x10000,
        Storage = 0x100000,
        Output = Storage + 0x80000,
        Bytes = 4096,
    };
    NVN(DeviceBuilderSetDefaults, DeviceBuilder);
    NVN(DeviceBuilderSetFlags, DeviceBuilder, 0);
    CHECK(NVN(DeviceInitialize, Device, DeviceBuilder));
    NVN(QueueBuilderSetDefaults, QueueBuilder);
    NVN(QueueBuilderSetDevice, QueueBuilder, Device);
    CHECK(NVN(QueueInitialize, Queue, QueueBuilder));
    NVN(MemoryPoolBuilderSetDefaults, PoolBuilder);
    NVN(MemoryPoolBuilderSetDevice, PoolBuilder, Device);
    NVN(MemoryPoolBuilderSetStorage, PoolBuilder, Storage, 0x100000);
    NVN(MemoryPoolBuilderSetFlags, PoolBuilder, 0x24);
    CHECK(NVN(MemoryPoolInitialize, Pool, PoolBuilder));
    CHECK(NVN(MemoryPoolGetBufferAddress, Pool) == Storage);
    CHECK(NVN(CommandBufferInitialize, Commands, Device));
    NVN(CommandBufferAddCommandMemory, Commands, Pool, 0, 0x40000);
    NVN(CommandBufferAddControlMemory, Commands, Control, 0x20000);
    NVN(CommandBufferBeginRecording, Commands);
    NVN(CommandBufferClearBuffer, Commands, Output, Bytes, value);
    const uint64_t handle = NVN(CommandBufferEndRecording, Commands);
    CHECK(handle != 0);
    memcpy(arena + Handles, &handle, sizeof(handle));
    CHECK(arena[Output] == 0);
    NVN(QueueSubmitCommands, Queue, 1, Handles);
    NVN(QueueFinish, Queue);
    for (size_t i = 0; i < Bytes; i += sizeof(value)) {
        CHECK(memcmp(arena + Output + i, &value, sizeof(value)) == 0);
    }
    CHECK(arena[Output - 1] == 0 && arena[Output + Bytes] == 0);
    linear_write(arena, Device, Pool, Storage, NVN_TEXTURE_FLAGS_LINEAR, 0);
    linear_write(arena, Device, Pool, Storage, NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET, 128);
    overflow_record(arena, Commands, Pool, Queue, Storage, Output);
    short_tail_record(arena, Commands, Pool, Queue, Storage, Output);
    mesh_draw(arena, Device, Pool, Queue, Commands, Storage, 0, 0, 0);
    mesh_draw(arena, Device, Pool, Queue, Commands, Storage, 1, 0, 0);
    if (layer_output) {
        mesh_draw(arena, Device, Pool, Queue, Commands, Storage, 2, 0, 0);
    }
    mesh_draw(arena, Device, Pool, Queue, Commands, Storage, 0, 1, 0);
    mesh_draw(arena, Device, Pool, Queue, Commands, Storage, 0, 0, 1);
    mesh_draw(arena, Device, Pool, Queue, Commands, Storage, 0, 1, 1);
    reset_draw(arena, Device, Pool, Queue, Commands, Storage);
    acquire_wait(arena, Queue);
    NVN(CommandBufferFinalize, Commands);
    NVN(QueueFinalize, Queue);
    NVN(MemoryPoolFinalize, Pool);
    NVN(DeviceFinalize, Device);
}

static uint64_t boot(uint8_t* arena, uint32_t value, uint32_t host_import, int disable_loop_checks) {
    const VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo instance_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance;
    CHECK(vkCreateInstance(&instance_info, NULL, &instance) == VK_SUCCESS);
    VkPhysicalDevice physical;
    uint32_t count = 1;
    CHECK(vkEnumeratePhysicalDevices(instance, &count, &physical) == VK_SUCCESS);
    const float priority = 1.0f;
    const VkDeviceQueueCreateInfo queue_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkPhysicalDeviceVulkan13Features features13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features features12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &features13,
    };
    VkPhysicalDeviceFeatures2 features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &features12,
    };
    vkGetPhysicalDeviceFeatures2(physical, &features);
    const char* extensions[3] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    uint32_t extension_count = host_import;
    int layer_output = 0;
    if (host_import) {
        uint32_t n;
        CHECK(vkEnumerateDeviceExtensionProperties(physical, NULL, &n, NULL) == VK_SUCCESS);
        VkExtensionProperties* available = calloc(n, sizeof(*available));
        CHECK(available && vkEnumerateDeviceExtensionProperties(physical, NULL, &n, available) == VK_SUCCESS);
        for (uint32_t i = 0; i < n; ++i) {
            if (disable_loop_checks &&
                !strcmp(available[i].extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
                extensions[extension_count++] = VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME;
            }
            if (!strcmp(available[i].extensionName, VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME)) {
                extensions[extension_count++] = VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME;
                layer_output = 1;
            }
        }
        free(available);
    }
    const VkDeviceCreateInfo device_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &features,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_info,
        .enabledExtensionCount = extension_count,
        .ppEnabledExtensionNames = extensions,
    };
    VkDevice device;
    CHECK(vkCreateDevice(physical, &device_info, NULL, &device) == VK_SUCCESS);
    int completion = -1;
    nvn_direct_device replay = {
        .get_instance_proc_addr = vkGetInstanceProcAddr,
        .instance = instance,
        .physical = physical,
        .device = device,
        .queue_count = 1,
        .extensions = extensions,
        .extension_count = extension_count,
        .disable_shader_loop_safety_checks = disable_loop_checks,
        .scale_up = 1,
        .tick_done = tick_done,
        .tick_context = &completion,
        .shader_translate = translate,
        .shader_free = free_shader,
    };
    vkGetDeviceQueue(device, 0, 0, replay.queues);
    memset(arena, 0, ArenaSize);
    const nvn_direct_memory memory = {
        .map_view = map_view,
        .unmap_view = unmap_view,
        .backing = backing,
        .context = arena,
        .backing_fd = -1,
        .backing_base = arena,
    };
    CHECK(nvn_direct_adopt_device(&replay) == (int)host_import);
    uint64_t stamp = 0;
    if (host_import) {
        CHECK(vka_host_tick_done(42) == -1);
        completion = 0;
        CHECK(vka_host_tick_done(42) == 0);
        completion = 1;
        CHECK(vka_host_tick_done(42) == 1);
        stamp = translation_stamp();
        nvn_direct_init(arena, ArenaSize, &memory, 1, 20);
        acceleration_sizes(arena);
        clear_buffer(arena, value, layer_output);
        nvn_direct_stop();
        nvn_direct_park();
        CHECK(vkDeviceWaitIdle(device) == VK_SUCCESS);
        nvn_direct_destroy();
    }
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    if (host_import) {
        CHECK(nvn_direct_reset());
    }
    return stamp;
}

int main(void) {
    CHECK(setenv("DM_VK_GPUPROF", "120", 1) == 0);
    CHECK(setenv("DM_VK_GPUPROF_LIST", "1", 1) == 0);
    uint8_t* arena = aligned_alloc(65536, ArenaSize);
    CHECK(arena != NULL);
    const uint64_t guarded = boot(arena, 0xa5b6c7d1, 1, 0);
    CHECK(boot(arena, 0xa5b6c7d2, 1, 1) != guarded);
    CHECK(boot(arena, 0xa5b6c7d3, 1, 0) == guarded);
    boot(arena, 0, 0, 0);
    free(arena);
    return 0;
}
