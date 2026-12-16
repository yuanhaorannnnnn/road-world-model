#version 450 core

// One metric, forward-lit surface pass for the imported district and
// generated landscapes. No texture in this pass supplies sensor depth.
layout(location = 3) uniform vec3 eye;
layout(location = 9) uniform vec3 sun;
layout(location = 10) uniform vec3 chart;
layout(location = 11) uniform bool city;
layout(location = 12) uniform vec3 settings;
layout(location = 13) uniform vec2 size;

layout(binding = 0) uniform sampler2D albedo;
layout(binding = 1) uniform sampler2D normalMap;
layout(binding = 2) uniform sampler2D roughMap;
layout(binding = 3) uniform sampler2D weather;
layout(binding = 4) uniform sampler2D dome;
layout(binding = 5) uniform sampler2D noiseField;
layout(binding = 6) uniform sampler2DShadow shadowMap;
layout(binding = 7) uniform sampler2D mirrorView;

layout(location = 0) in vec3 globalPoint;
layout(location = 1) in vec2 st;
layout(location = 2) in vec3 base;
layout(location = 3) in vec3 up;
layout(location = 4) flat in vec3 material;
layout(location = 0) out vec4 outputPixel;

float sat(float n) { return clamp(n, 0., 1.); }
float sq(float x) { return x * x; }
vec3 sky(vec3 d) {
    float u = fract(.5 + atan(d.y, d.x) * .1591549431 + (city ? .588 : 0.));
    float v = asin(clamp(d.z, -1., 1.)) * .3183098862;
    return textureLod(dome, vec2(u, city ? .5 - v : clamp(v * 2., .001, .999)), 1.).rgb;
}

float light(vec3 p, float slope) {
    vec2 coord = (p.xy - sun.xy / sun.z * p.z - chart.xy) * chart.z + .5;
    vec2 edge = abs(coord - .5);
    float coverage = 1. - smoothstep(.459, .498, max(edge.x, edge.y));
    if (coverage <= 0.) return 1.;
    vec3 t = vec3(coord, (p.z + 512. + mix(.045, .162, 1. - slope)) / 2048.);
    float sample0 = texture(shadowMap, t);
    const vec2 q = vec2(1.08, .45) / 3072.;
    float around = texture(shadowMap, t + vec3(q, 0)) + texture(shadowMap, t - vec3(q, 0)) +
                   texture(shadowMap, t + vec3(-q.y, q.x, 0)) +
                   texture(shadowMap, t + vec3(q.y, -q.x, 0));
    return mix(1., sample0 * .32 + around * .17, coverage);
}

// Tiled asphalt uses different spatial periods in the two surveys. The
// weathering mask is anchored in metres and does not move with the image.
float hashCell(ivec2 p) {
    uint h = uint(p.x) * 0x1f123bb5u + uint(p.y) * 0x05491333u;
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    return float((h ^ (h >> 16u)) & 0xffffu) / 65535.;
}
float variation(vec2 p) {
    ivec2 cell = ivec2(floor(p));
    vec2 w = fract(p);
    w = w * w * (3. - 2. * w);
    return mix(mix(hashCell(cell), hashCell(cell + ivec2(1, 0)), w.x),
               mix(hashCell(cell + ivec2(0, 1)), hashCell(cell + ivec2(1)), w.x), w.y);
}
vec3 paving(vec3 sampleColor, vec2 uv, vec2 pos) {
    vec2 alt = mat2(.817, .576, -.576, .817) * uv * (7.3 / 4.83);
    vec3 second = texture(weather, alt, .65).rgb;
    float luma = dot(second, vec3(.362, .488, .15));
    float pattern = .71 * variation(pos * .087) + .29 * variation(pos * .39);
    float blend = .154 + .712 * smoothstep(.26, .7362, pattern);
    vec3 tint = vec3(.36, .45, .52) * second + vec3(1.068, 1.057, .997) * luma;
    return (.845 + .174 * pattern + .127 * variation(pos * .76)) * mix(tint, sampleColor, blend);
}
vec3 asphalt(vec2 road) {
    float a = texture(noiseField, road * .29).g;
    float b = texture(noiseField, road * vec2(.094, .25)).r;
    float c = texture(noiseField, road * vec2(.022, .29)).b;
    float wear = abs(abs(mod(road.y + 1.78, 3.56) - 1.78) - .87);
    float level = 1. + .42 * (a - .5) + .19 * (b - .5) + .12 * (c - .5) - .07 * exp(-wear * wear / .082);
    vec2 blur = clamp(fwidth(road), vec2(.009), vec2(.165));
    float lane = sat((.086 - abs(abs(road.y) - 1.78)) / blur.y + .5) *
                 sat((1.58 - abs(mod(road.x, 7.) - 1.575)) / blur.x + .5);
    float line = sat((.092 - abs(abs(road.y) - settings.x + .33)) / blur.y + .5);
    float paint = max(lane, line) * sat(1.62 - .78 * b - .74 * c);
    float v = mix(96. * level, 196. + 39. * a + 13. * c, paint);
    v *= .74 + .26 * sat((settings.x - abs(road.y)) * 4.);
    v *= mix(.78, 1., smoothstep(.02, .06, mod(road.x, 18.)));
    return vec3(.956, 1., 1.042) * v / 255.;
}

vec3 lake(vec2 pos, vec3 ray, float lit) {
    float a = texture(noiseField, pos * vec2(.037, .139)).r - .5;
    float b = texture(noiseField, pos * vec2(.031, .39)).b - .5;
    float c = texture(noiseField, pos * vec2(.079, .873)).g - .5;
    vec2 slope = vec2(a + .52 * c, b + .74 * c);
    vec3 N = normalize(vec3(slope * vec2(.078, .155), 1.));
    float facing = sat(-dot(N, ray));
    vec3 reflected = reflect(ray, N);
    float f = .075 + .85 * pow(1. - facing, 4.);
    vec3 skyLight = sky(reflected);
    if (settings.z > 0.) {
        vec2 uv = gl_FragCoord.xy / size + slope * vec2(.018, .035);
        vec3 pixel = texture(mirrorView, clamp(uv, vec2(.001), vec2(.999))).rgb / 255.;
        skyLight = mix(skyLight, pixel, .87);
    }
    float glint = pow(sat(dot(sun, reflected)), 440.) * 3.;
    vec3 body = city ? vec3(.066, .222, .25) : vec3(.073, .382, .466);
    return mix(body * (1.03 + .22 * b), skyLight * vec3(.74, .87, .94), f) * (.72 + .28 * lit) +
           lit * vec3(1., .95, .84) * glint;
}

vec3 irradiance(vec3 rgb, vec3 n, vec3 view, float shadow, float rough, float metal) {
    float nl = sat(dot(n, sun)), nv = max(.006, dot(n, view));
    vec3 h = normalize(sun + view);
    float nh = sat(dot(n, h)), vh = sat(dot(view, h));
    float rr = clamp(rough, .12, .99);
    float a2 = sq(sq(rr));
    float D = a2 / (3.14159 * sq(nh * nh * (a2 - 1.) + 1.));
    float k = sq(rr + 1.) * .125;
    float vis = .25 / ((nl * (1. - k) + k) * (nv * (1. - k) + k));
    vec3 baseLinear = pow(max(rgb, vec3(0)), vec3(2.2));
    vec3 f0 = mix(vec3(.038), baseLinear, metal);
    vec3 F = f0 + (1. - f0) * pow(1. - vh, 5.);
    vec3 ambient = vec3(.39, .444, .525) * (.79 + .27 * n.z);
    vec3 key = vec3(1.05, .97, .866) * (shadow * nl);
    vec3 broad = baseLinear * (ambient + key * (1. - .65 * metal));
    vec3 shine = key * D * vis * F;
    if (rough < .45 || metal > .25) {
        vec3 env = sky(reflect(-view, n));
        broad +=
            pow(env, vec3(2.2)) * (f0 + .22 * pow(1. - sat(nv), 4.)) * (1. - rough) * (.25 + .55 * metal);
    }
    vec3 linear = broad + min(shine, vec3(2.0));
    // Compress only the brightest specular highlights.
    vec3 excess = max(linear - .74, vec3(0));
    linear = min(linear, vec3(.74)) + .26 * excess / (.26 + excess);
    return pow(max(linear, vec3(0)), vec3(1. / 2.2));
}

void main() {
    int kind = int(material.z + .5);
    vec3 p = globalPoint;
    vec3 ray = normalize(p - eye);
    vec3 n = up;
    if (dot(n, n) < .001) n = cross(dFdx(p), dFdy(p));
    n = normalize(n);
    if (dot(n, ray) > 0.) n = -n;
    vec3 rgb = base;
    float rough = material.x, metal = material.y;
    float lit = light(p, sat(dot(n, sun)));
    float z = 1. / gl_FragCoord.w;
    float span = length(p - eye);
    if (kind == 14) {
        vec3 captured = texture(albedo, st).rgb * base;
        float luma = dot(captured, vec3(.254, .658, .088));
        rgb = mix(vec3(luma), captured, .806) * vec3(.899, .90, .923);
    } else if (kind == 2 || kind == 16) {
        if (settings.z < 0.) discard;
        rgb = lake(p.xy, ray, lit);
    } else {
        if (kind == 1) {
            rgb = asphalt(st);
        } else if (kind == 3) {
            float fleck = texture(noiseField, p.xy * .006).r;
            rgb *= .69 + .5 * fleck +
                   .18 * texture(noiseField, p.xy * vec2(.053, .052) + vec2(.04 * p.z, 0)).b;
            rgb += vec3(.545, .482, .525) * sat((st.x + .065 * (fleck - .5) + .046 * n.z - .267) * 38.);
            n = normalize(n + vec3(0, 0, .46));
        } else if (kind == 4) {
            rgb *= .84 + .43 * texture(noiseField, vec2(p.x * .08, (p.y + p.z) * .1)).r;
        } else if (kind == 5) {
            vec2 cell = st / vec2(1.67, 3.8);
            float pane = fract(sin(dot(floor(cell), vec2(31.1, 218.37))) * 1231.31);
            vec3 reflected = reflect(ray, n);
            vec3 tint = sky(reflected);
            rgb =
                mix(rgb, tint, .44 * sat(7. * reflected.z)) * (.76 + .31 * pane + .19 * abs(dot(n, ray)));
            if (fract(cell.x) < .061 || fract(cell.y) < .093)
                rgb *= .54;
            else if (fract(cell.y) > .83)
                rgb *= 1.26;
            else if (pane > .948)
                rgb = vec3(1.43, 1.07, .64);
        } else if (kind == 7) {
            rgb *= .89 + .16 * texture(noiseField, p.xz * vec2(.14, .17) + p.y * vec2(.03, .21)).r;
            if (abs(mod(st.x + 2., 4.) - 2.) < .029) rgb *= .68;
        } else if (kind == 8) {
            rgb *= .85 + .37 * texture(noiseField, p.xy * vec2(.029, .027) + p.z * vec2(.03, .07)).b;
            rgb.g += .106 * sat((n.z - .4) * 2.);
        } else if (kind == 11 || kind == 17 || kind == 18) {
            vec3 sampleColor = texture(albedo, st).rgb;
            if (kind == 17) sampleColor = paving(texture(albedo, st, .7).rgb, st, p.xy);
            rgb *= sampleColor;
            vec3 micro = texture(normalMap, st).xyz * 2. - 1.;
            rough = clamp(.4 * rough + .6 * texture(roughMap, st).r, .12, 1.);
            n = normalize(n + vec3(micro.xy, 0.) * (kind == 17 ? .25 : .51));
        } else if (kind == 12 || kind == 13) {
            vec4 data = texture(albedo, st);
            if (kind == 13 && data.a < .47) discard;
            rgb *= data.rgb;
        } else if (kind == 15) {
            vec3 env = sky(reflect(ray, n));
            rgb = mix(rgb, env, .14 + .24 * pow(1. - sat(dot(n, -ray)), 3.));
        } else if (kind == 19) {
            float area = length(fwidth(p.xy));
            float fading = 1. / (1. + sq(area * 38.));
            rgb *= .821 + .202 * variation(p.xy * .58) + .138 * variation(p.xy * 5.1) +
                   .43 * fading * (variation(p.xy * 73.) - .5);
        }
        vec3 shaded = irradiance(rgb, n, -ray, lit, rough, metal);
        if (kind == 12) shaded = mix(shaded, rgb, .45);
        if (kind == 13 || kind == 4) shaded = mix(shaded, rgb * .85, .42);
        rgb = shaded;
    }
    float haze = city ? min(.806, 1. - exp(-max(0., span - 36.) * .00089)) : 1. - exp(-span * .00185);
    vec3 air = city ? vec3(.694, .757, .82)
                    : vec3(.702, .812, .882) + vec3(.141, .094, .047) * pow(sat(dot(ray, sun)), 7.);
    outputPixel = vec4(255. * clamp(mix(rgb, air, haze), 0., 1.), z);
}
