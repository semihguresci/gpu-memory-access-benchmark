layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer X { ELEMENT values[]; } x;
layout(std430, binding = 1) readonly buffer Y { ELEMENT values[]; } y;
layout(std430, binding = 3) writeonly buffer Sum { ELEMENT values[]; } result;
layout(push_constant) uniform Params { uint invocations; } pc;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.invocations) {
        result.values[i] = x.values[i] + y.values[i];
    }
}
