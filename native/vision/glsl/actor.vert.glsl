#version 450 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in float material;

layout(location = 0) uniform mat3 camera;
layout(location = 3) uniform vec3 eye;
layout(location = 4) uniform vec4 pinhole;
layout(location = 5) uniform mat4 model;
layout(location = 9) uniform int slot;
layout(location = 0) out vec3 direction;
layout(location = 1) flat out float key;

void main() {
    vec3 world = mat3(model) * position + (model[3].xyz - eye);
    vec3 p = camera * world;
    gl_Position = vec4(pinhole.xy * p.xy + pinhole.zw * p.z, 0.08, p.z);
    direction = mat3(model) * normal;
    key = material + float(slot * 8);
}
