#version 450 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 uv;
layout(location = 2) in vec3 color;
layout(location = 3) in vec3 normal;
layout(location = 4) in vec3 surface;

layout(location = 0) uniform mat3 camera;
layout(location = 3) uniform vec3 eye;
layout(location = 4) uniform vec4 pinhole;
layout(location = 5) uniform mat4 model;
layout(location = 12) uniform vec3 settings;

layout(location = 0) out vec3 globalPoint;
layout(location = 1) out vec2 st;
layout(location = 2) out vec3 base;
layout(location = 3) out vec3 up;
layout(location = 4) flat out vec3 material;

void main() {
    vec3 point = mat3(model) * position;
    vec3 local = point + (model[3].xyz - eye);
    vec3 p = camera * local;
    gl_Position = vec4(pinhole.xy * p.xy + pinhole.zw * p.z, 0.09, p.z);
    globalPoint = point + model[3].xyz;
    gl_ClipDistance[0] = globalPoint.z - settings.y - .005;
    st = uv;
    base = color;
    up = transpose(inverse(mat3(model))) * normal;
    material = surface;
}
