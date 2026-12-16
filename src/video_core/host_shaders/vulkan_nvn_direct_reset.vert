// SPDX-License-Identifier: GPL-3.0-or-later

#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(std430, binding = 0) readonly buffer Pointers {
    uint64_t records[];
};
layout(std430, binding = 1) readonly buffer AddressMap {
    u64vec4 segments[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer Record {
    uint index_count;
    uint instance_count;
    uint first_index;
    uint vertex_offset;
    uint first_instance;
};

void main() {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 1.0;
    if (uint(gl_VertexIndex) >= records.length() || segments.length() == 0) {
        return;
    }
    uint64_t address = records[gl_VertexIndex];
    if (address == 0 || (address & 3ul) != 0) {
        return;
    }
    uint lo = 0;
    uint hi = segments.length();
    while (lo + 1 < hi) {
        uint mid = (lo + hi) / 2;
        if (segments[mid].x <= address) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    u64vec4 segment = segments[lo];
    if (address < segment.x || address >= segment.y || segment.y - address < 20) {
        return;
    }
    Record record = Record(address + segment.z);
    record.index_count = 0;
    record.instance_count = 1;
    record.first_index = 0;
    record.vertex_offset = 0;
    record.first_instance = 0;
}
