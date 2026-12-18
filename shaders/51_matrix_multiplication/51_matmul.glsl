// One lane computes one output. K is a multiple of 16 for every shape.
layout(local_size_x = 16, local_size_y = 16) in;
layout(push_constant) uniform Dimensions {
    uint rows;
    uint columns;
    uint depth;
} pc;
layout(std430, binding = 0) readonly buffer Left { float values[]; } a;
layout(std430, binding = 1) readonly buffer Right { float values[]; } b;
layout(std430, binding = 3) writeonly buffer Product { float values[]; } result;

#ifdef TILE_A
shared float tile_a[16][16];
#endif
#ifdef TILE_B
shared float tile_b[16][16];
#endif

void main() {
    uint x = gl_LocalInvocationID.x;
    uint y = gl_LocalInvocationID.y;
    uint column = gl_GlobalInvocationID.x;
    uint row = gl_GlobalInvocationID.y;
    bool valid = row < pc.rows && column < pc.columns;
    float sum = 0.0;
    for (uint base = 0; base < pc.depth; base += 16) {
        // Even lanes without an output may hold a value needed by a neighbor.
#ifdef TILE_A
        if (row < pc.rows) {
            tile_a[y][x] = a.values[row * pc.depth + base + x];
        }
#endif
#ifdef TILE_B
        if (column < pc.columns) {
            tile_b[y][x] = b.values[(base + y) * pc.columns + column];
        }
#endif
#if defined(TILE_A) || defined(TILE_B)
        barrier();
#endif
        if (valid) {
            for (uint i = 0; i < 16; ++i) {
#ifdef TILE_A
                float left = tile_a[y][i];
#else
                float left = a.values[row * pc.depth + base + i];
#endif
#ifdef TILE_B
                float right = tile_b[i][x];
#else
                float right = b.values[(base + i) * pc.columns + column];
#endif
                sum = fma(left, right, sum);
            }
        }
#if defined(TILE_A) || defined(TILE_B)
        // Finish reading before the next tile overwrites shared storage.
        if (base + 16 < pc.depth) {
            barrier();
        }
#endif
    }
    if (valid) {
        result.values[row * pc.columns + column] = sum;
    }
}
