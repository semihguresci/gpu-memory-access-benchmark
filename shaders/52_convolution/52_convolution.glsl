layout(local_size_x = 16, local_size_y = 16) in;
layout(push_constant) uniform Dimensions {
    ivec2 size;
} pc;
layout(std430, binding = 0) readonly buffer Source { float values[]; } src;
layout(std430, binding = 3) writeonly buffer Filtered { float values[]; } dst;

const float kernel[9] = float[9](
    3.0/16.0, -2.0/16.0,  5.0/16.0,
    1.0/16.0,  8.0/16.0,  4.0/16.0,
   -3.0/16.0,  6.0/16.0, -6.0/16.0
);

float load_clamped(ivec2 coord) {
    ivec2 pixel = clamp(coord, ivec2(0), pc.size - 1);
    return src.values[pixel.y * pc.size.x + pixel.x];
}

#if STAGED_SIDE > 0
shared float tile[STAGED_SIDE][STAGED_SIDE];
const int halo = (STAGED_SIDE - 16) / 2;
#endif

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
#if STAGED_SIDE > 0
    // The full halo covers 324 pixels. The first 68 lanes load a second
    // entry. Even groups on a partial edge load a complete, clamped tile.
    ivec2 origin = ivec2(gl_WorkGroupID.xy) * 16 - halo;
    for (int i = int(gl_LocalInvocationIndex); i < STAGED_SIDE * STAGED_SIDE; i += 256) {
        ivec2 cell = ivec2(i % STAGED_SIDE, i / STAGED_SIDE);
        tile[cell.y][cell.x] = load_clamped(origin + cell);
    }
    barrier();
#endif
    if (any(greaterThanEqual(pixel, pc.size))) {
        return;
    }

    float sum = 0.0;
    for (int k = 0; k < 9; ++k) {
        ivec2 offset = ivec2(k % 3, k / 3) - 1;
        ivec2 coord = pixel - offset;
#if STAGED_SIDE == 0
        float value = load_clamped(coord);
#else
        ivec2 cell = coord - origin;
#if STAGED_SIDE == 16
        bool inside = all(greaterThanEqual(cell, ivec2(0))) && all(lessThan(cell, ivec2(16)));
        float value = inside ? tile[cell.y][cell.x] : load_clamped(coord);
#else
        float value = tile[cell.y][cell.x];
#endif
#endif
        sum = fma(kernel[k], value, sum);
    }
    dst.values[pixel.y * pc.size.x + pixel.x] = sum;
}
