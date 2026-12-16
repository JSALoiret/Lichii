// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "video_core/nvn_direct/nvn_direct.h"

#ifdef __cplusplus
extern "C" {
#endif

void emit_triangle(nvn_direct_shader* shader, int indirect, int primitive, int task, int volume);
void emit_task(nvn_direct_shader* shader, uint32_t first_binding, int indirect, int volume);
void emit_primitive_pixel(nvn_direct_shader* shader, const nvn_direct_shader_source* source);
void prepare_reset_program(uint8_t* code);
int emit_reset(const nvn_direct_shader_source* source, nvn_direct_shader* shader);

#ifdef __cplusplus
}
#endif
