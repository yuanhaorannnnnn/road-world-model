#version 450 core
layout(binding = 4) uniform sampler2D dome;
layout(location = 11) uniform bool city;
layout(location = 0) in vec3 ray;
layout(location = 0) out vec4 outputPixel;
void main() {
    vec3 d = normalize(ray);
    float u = fract(.5 + atan(d.y, d.x) * .1591549431 + (city ? .588 : 0.));
    float t = asin(clamp(d.z, -1., 1.)) * .3183098862;
    vec2 st = vec2(u, city ? .5 - t : clamp(2. * t, .001, .999));
    vec3 radiance = textureLod(dome, st, 0.).rgb;
    if (city && d.z > 0.) {
        float altitude = sqrt(clamp(d.z, 0., 1.));
        vec3 diffuse = mix(vec3(.77, .84, .9), vec3(.23, .45, .73), altitude);
        float cloud = smoothstep(.74, .975, dot(radiance, vec3(.2126, .7152, .0722)));
        radiance = mix(diffuse, radiance, .2 + .72 * cloud);
    }
    outputPixel = vec4(radiance * 255., 0.);
}
