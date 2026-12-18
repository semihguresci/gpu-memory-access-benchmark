layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer X { ELEMENT values[]; } x;
layout(std430, binding = 1) readonly buffer Y { ELEMENT values[]; } y;
layout(std430, binding = 3) writeonly buffer Output { ELEMENT values[]; } result;
layout(push_constant) uniform Params {
    uint invocations;
    uint steps;
} pc;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.invocations) {
        return;
    }

    // One step is SAXPY. Further steps consume the previous value in registers.
    ELEMENT v = x.values[i];
    ELEMENT bias = y.values[i];
    for (uint step = 0; step < pc.steps; ++step) {
        v = fma(ELEMENT(0.5), v, bias);
    }
    result.values[i] = v;
}
