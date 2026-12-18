layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Input { vec2 pairs[]; } inputs;
#if PACKED_WEIGHTS
layout(std430, binding = 1) readonly buffer Weights { uint pairs[]; } weights;
#else
layout(std430, binding = 1) readonly buffer Weights { vec2 pairs[]; } weights;
#endif
layout(std430, binding = 2) buffer Hidden { float values[]; } hidden;
layout(std430, binding = 3) writeonly buffer Output { float values[]; } logits;
layout(push_constant) uniform Params {
    uint count;
    uint output_layer;
    uint fuse_relu;
} pc;

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= pc.count) {
        return;
    }

    // Both layers take 32 input features per sample. Weights are stored
    // by neuron, first the 32 hidden neurons and then the 16 output neurons.
    bool last = pc.output_layer != 0u;
    uint width = last ? 16u : 32u;
    uint neuron = (last ? 32u : 0u) + id % width;
    uint feature_base = (id / width) * 16u;
    float sum = 0.0;
    for (uint pair = 0u; pair < 16u; ++pair) {
        uint index = feature_base + pair;
        vec2 features;
        if (last) {
            features = vec2(hidden.values[2u * index], hidden.values[2u * index + 1u]);
        } else {
            features = inputs.pairs[index];
        }
#if PACKED_WEIGHTS
        vec2 w = unpackHalf2x16(weights.pairs[neuron * 16u + pair]);
#else
        vec2 w = weights.pairs[neuron * 16u + pair];
#endif
        sum += dot(features, w);
    }
    if (last) {
        logits.values[id] = sum;
    } else {
        hidden.values[id] = pc.fuse_relu != 0u ? max(sum, 0.0) : sum;
    }
}
