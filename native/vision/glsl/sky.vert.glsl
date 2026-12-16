#version 450 core
layout(location = 0) uniform mat3 camera;
layout(location = 4) uniform vec4 pinhole;
layout(location = 0) out vec3 ray;
void main() {
    vec2 ndc = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1.;
    ray = transpose(camera) * vec3((ndc - pinhole.zw) / pinhole.xy, 1.);
    gl_Position = vec4(ndc, 0., 1.);
}
