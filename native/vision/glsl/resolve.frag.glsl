#version 450 core
layout(binding = 8) uniform sampler2DMS samples;
layout(location = 0) out vec4 outputPixel;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 centre = texelFetch(samples, p, 0);
    vec3 energy = centre.rgb * centre.rgb;
    for (int i = 1; i < 4; ++i) {
        vec3 c = texelFetch(samples, p, i).rgb;
        energy += c * c;
    }
    // Depth is a measurement at the centre ray. Never mix sky and road Z.
    outputPixel = vec4(sqrt(.25 * energy), centre.w);
}
