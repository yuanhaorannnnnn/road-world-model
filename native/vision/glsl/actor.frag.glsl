#version 450 core
layout(location = 0) in vec3 direction;
layout(location = 1) flat in float key;
layout(location = 0) out vec4 data;
void main() {
    // Octahedral world normal, opaque actor slot & material, optical metres.
    vec3 n = direction / max(dot(abs(direction), vec3(1)), 1e-12);
    vec2 p = (n.z >= 0.0)
                 ? n.xy
                 : (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(n.xy, vec2(0)));
    data = vec4(p, key, 1.0 / gl_FragCoord.w);
}
