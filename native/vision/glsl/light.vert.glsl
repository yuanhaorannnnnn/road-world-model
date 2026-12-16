#version 450 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 uv;
layout(location = 4) in vec3 surface;
layout(location = 5) uniform mat4 model;
layout(location = 9) uniform vec3 sun;
layout(location = 10) uniform vec3 chart;
layout(location = 14) uniform float datum;
layout(location = 0) out vec2 st;
layout(location = 1) flat out int mode;
void main() {
    vec3 p = (model * vec4(position, 1.)).xyz;
    vec2 clip = (p.xy - sun.xy / sun.z * (p.z - datum) - chart.xy) * chart.z * 2.;
    st = uv;
    mode = int(surface.z);
    gl_Position = vec4(clip, (p.z + 512.) / 2048., 1.);
}
