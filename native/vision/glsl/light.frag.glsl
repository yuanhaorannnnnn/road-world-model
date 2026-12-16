#version 450 core
layout(binding = 0) uniform sampler2D albedo;
layout(location = 0) in vec2 st;
layout(location = 1) flat in int mode;
void main() {
    if (mode == 2 || mode == 16 || mode == 14) discard;
    if (mode == 13 && texture(albedo, st).a < .47) discard;
}
