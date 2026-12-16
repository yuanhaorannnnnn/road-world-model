#include "vision.h"

namespace rw {
namespace {
constexpr int Block = 256;
__device__ inline unsigned char channel(float v) {
    return static_cast<unsigned char>(min(255.f, max(0.f, v + .5f)));
}
__device__ inline uchar3 color(float3 v) { return make_uchar3(channel(v.x), channel(v.y), channel(v.z)); }
__device__ inline float3 unit(float3 v) {
    float inv = rsqrtf(fmaxf(v.x * v.x + v.y * v.y + v.z * v.z, 1e-12f));
    return make_float3(v.x * inv, v.y * inv, v.z * inv);
}
__device__ inline float3 decode(float a, float b) {
    float c = 1.f - fabsf(a) - fabsf(b);
    if (c < 0) {
        float x = copysignf(1.f - fabsf(b), a);
        b = copysignf(1.f - fabsf(a), b);
        a = x;
    }
    return unit(make_float3(a, b, c));
}

__global__ void background(int n, Fields out, const float4 *p, bool colour_only) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 v = p[i];
    out.rgb[i] = color(make_float3(v.x, v.y, v.z));
    if (!colour_only) {
        out.depth[i] = v.w > 0 ? v.w : nanf("");
        out.alpha[i] = v.w > 0 ? 1.f : 0.f;
        out.tags[i] = make_uchar4(0, 0, 0, 0);
    }
}

// Low-frequency incident light estimated from the actual, unoccluded
// background. Do not stamp isolated high-contrast pixels onto body panels.
constexpr int SkyW = 72, SkyH = 40;
__global__ void prefilter(const uchar3 *source, int w, int h, float4 *map) {
    const int lane = threadIdx.x;
    int col = blockIdx.x, row = blockIdx.y;
    int u = ((col * 8 + (lane & 7)) * 2 + 1) * w / (16 * SkyW);
    float r = 0, g = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int v = ((row * 8 + (lane >> 3) + 4 * j) * 2 + 1) * h / (16 * SkyH);
        auto p = source[v * w + u];
        r += p.x * p.x;
        g += p.y * p.y;
        b += p.z * p.z;
    }
#pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
        r += __shfl_down_sync(0xffffffff, r, stride);
        g += __shfl_down_sync(0xffffffff, g, stride);
        b += __shfl_down_sync(0xffffffff, b, stride);
    }
    if (lane == 0) map[row * SkyW + col] = make_float4(sqrtf(r) / 8, sqrtf(g) / 8, sqrtf(b) / 8, 0);
}
__device__ float3 filtered(const float4 *map, float u, float v) {
    u = fminf(SkyW - 1.f, fmaxf(0.f, u * SkyW - .5f));
    v = fminf(SkyH - 1.f, fmaxf(0.f, v * SkyH - .5f));
    int x = int(u), y = int(v), x1 = min(x + 1, SkyW - 1), y1 = min(y + 1, SkyH - 1);
    float fx = u - x, fy = v - y;
    float4 a = map[y * SkyW + x], b = map[y * SkyW + x1], c = map[y1 * SkyW + x], d = map[y1 * SkyW + x1];
    return make_float3((a.x * (1 - fx) + b.x * fx) * (1 - fy) + (c.x * (1 - fx) + d.x * fx) * fy,
                       (a.y * (1 - fx) + b.y * fx) * (1 - fy) + (c.y * (1 - fx) + d.y * fx) * fy,
                       (a.z * (1 - fx) + b.z * fx) * (1 - fy) + (c.z * (1 - fx) + d.z * fx) * fy);
}
__device__ uchar3 shade_vehicle(float4 fragment, int x, int y, const Lens &l, const float4 *light_map,
                                const Actor &actor) {
    int kind = int(fragment.z) & 7;
    float3 n = decode(fragment.x, fragment.y);
    float px = (x + .5f - float(l.cx)) / float(l.fx);
    float py = (y + .5f - float(l.cy)) / float(l.fy);
    float3 v = unit(make_float3(-px, -py, -1.f));
    float3 eye;
    eye.x = l.pose[0] * v.x + l.pose[1] * v.y + l.pose[2] * v.z;
    eye.y = l.pose[4] * v.x + l.pose[5] * v.y + l.pose[6] * v.z;
    eye.z = l.pose[8] * v.x + l.pose[9] * v.y + l.pose[10] * v.z;
    float d = n.x * eye.x + n.y * eye.y + n.z * eye.z;
    float rx = 2 * d * n.x - eye.x, ry = 2 * d * n.y - eye.y, rz = 2 * d * n.z - eye.z;
    if (d < 0) n = make_float3(-n.x, -n.y, -n.z);
    float side = float(l.pose[0]) * rx + float(l.pose[4]) * ry + float(l.pose[8]) * rz;
    float3 light = filtered(light_map, .5f + side * .49f, .43f - rz * .52f);
    // The camera sees only a limited part of the upper hemisphere. Use a
    // neutral sky fill for reflected directions far outside the image.
    float air = fminf(1.f, fmaxf(0.f, (rz - .125f) * 2.35f));
    light.x += (176.f - light.x) * air;
    light.y += (194.f - light.y) * air;
    light.z += (216.f - light.z) * air;
    float diff = fmaxf(0, .14f * n.x - .38f * n.y + .91f * n.z);
    float shine = powf(fmaxf(0, .14f * rx - .38f * ry + .91f * rz), 60.f);
    float edge = fmaxf(0.f, 1.f - fabsf(d));
    float fresnel = edge * edge * edge * edge * edge;
    if (kind == 0) {
        float matte = .65f + .275f * diff + .08f * n.z;
        float bounce = .105f + .54f * fresnel + .12f * diff;
        return color(make_float3(actor.paint[0] * matte + light.x * bounce + 125 * shine,
                                 actor.paint[1] * matte + light.y * bounce + 125 * shine,
                                 actor.paint[2] * matte + light.z * bounce + 125 * shine));
    }
    if (kind == 1) {
        float bounce = .185f + .43f * fresnel;
        return color(make_float3(light.x * bounce + 3 + 85 * shine, light.y * bounce + 10 + 85 * shine,
                                 light.z * bounce + 17 + 85 * shine));
    }
    if (kind == 2) {
        float bounce = .085f + .22f * fresnel;
        return color(make_float3(light.x * bounce + 9 + 16 * diff, light.y * bounce + 10 + 16 * diff,
                                 light.z * bounce + 15 + 16 * diff));
    }
    if (kind == 3) return make_uchar3(199, 15, 21);
    if (kind == 4) return make_uchar3(255, 103, 72);
    if (kind == 5) return make_uchar3(14, 14, 19);
    if (kind == 6)
        return color(make_float3(45 + light.x * .86f, 45 + light.y * .86f, 45 + light.z * .86f));
    return make_uchar3(22, 24, 27);
}

__device__ uchar3 shadow(float x, float y, float z, uchar3 input, const Actor &a) {
    const float *r = a.rays;
    float height = (x * r[2] + y * r[5] + r[8]) * z + a.eye[2];
    float close = 1.f - fabsf(height - a.ground) / .24f;
    if (close <= 0) return input;
    float dx = ((x * r[0] + y * r[3] + r[6]) * z + a.eye[0] - .16f) / a.span_x;
    float dy = ((x * r[1] + y * r[4] + r[7]) * z + a.eye[1] - .18f) / a.span_y;
    float extent = dx * dx * dx * dx + dy * dy * dy * dy;
    float s = 1.f - .56f * close * fminf(1.f, fmaxf(0.f, (1.16f - extent) / .7f));
    return make_uchar3(__float2int_rn(input.x * s), __float2int_rn(input.y * s),
                       __float2int_rn(input.z * s));
}

__global__ void compose(Lens l, Fields base, Output out, const float4 *data, int count,
                        const Actor *actors, Visible *bounds, const float4 *light_map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= l.size()) return;
    int x = i % l.w, y = i / l.w;
    // Source 6 and 7 are context. Source 8 is colour-only transport. None
    // has authority to hide a dynamic actor, even if a visual estimate exists.
    float z = base.tags[i].x >= 6 ? nanf("") : base.depth[i];
    float4 p = data ? data[i] : make_float4(0, 0, 0, 0);
    int slot = (int)p.z >> 3;
    uchar3 pixel = base.rgb[i];
    int id = 0;
    if (p.w > 0 && (!isfinite(z) || p.w < z) && slot >= 0 && slot < count) {
        pixel = shade_vehicle(p, x, y, l, light_map, actors[slot]);
        z = p.w;
        id = actors[slot].id;
        Visible *v = bounds + slot;
        atomicAdd(&v->count, 1);
        atomicMin(&v->min_x, x);
        atomicMin(&v->min_y, y);
        atomicMax(&v->max_x, x + 1);
        atomicMax(&v->max_y, y + 1);
    } else if (isfinite(z) && z > .08f) {
        for (int j = 0; j < count; ++j) pixel = shadow(x + .5f, y + .5f, z, pixel, actors[j]);
    }
    out.rgb[i] = pixel;
    out.depth[i] = z;
    out.ids[i] = id;
}

__device__ inline void total(unsigned *dst, unsigned v) {
    for (int steps = 16; steps; steps >>= 1) v += __shfl_down_sync(0xffffffff, v, steps);
    if (!(threadIdx.x & 31) && v) atomicAdd(dst, v);
}
__global__ void measure(int n, Fields base, Counts *out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    bool valid = i < n;
    uchar4 info = valid ? base.tags[i] : make_uchar4(0, 0, 0, 0);
    bool seen = valid && isfinite(base.depth[i]);
    total(&out->finite, seen);
    total(&out->projected, info.x == 2 || info.x == 5 || info.x == 7);
    total(&out->sky, info.x == 3);
    total(&out->contact, info.x == 4 || info.x == 5);
    total(&out->context, info.x == 6 || info.x == 7);
    total(&out->parallax, info.x == 8);
    total(&out->filled, info.w > 0);
    total(&out->learned_missing, info.z > 0 && !seen);
    total(&out->weight, info.z);
}
} // namespace

Frame::Frame() {
    RW(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    RW(nvjpegCreateSimple(&codec));
    RW(nvjpegEncoderStateCreate(codec, &state, stream));
    RW(nvjpegEncoderParamsCreate(codec, &settings, stream));
    RW(nvjpegEncoderParamsSetQuality(settings, 88, stream));
    RW(nvjpegEncoderParamsSetSamplingFactors(settings, NVJPEG_CSS_420, stream));
}
Frame::~Frame() {
    cudaStreamSynchronize(stream);
    nvjpegEncoderParamsDestroy(settings);
    nvjpegEncoderStateDestroy(state);
    nvjpegDestroy(codec);
    cudaStreamDestroy(stream);
}
void Frame::start(const Lens &calibration) {
    lens = calibration;
    require(lens.h > 0 && lens.h <= 4096 && lens.w > 0 && lens.w <= 4096, "Invalid sensor size");
    int n = lens.size();
    base = {colors.resize(n), depths.resize(n), coverage.resize(n), tags.resize(n)};
    output = {composed.resize(n), visible.resize(n), ids.resize(n)};
    counters.resize(1);
    length = 0;
    bounds.clear();
    stats = {};
}
void Frame::geometry(const float4 *data, bool colour_only) {
    background<<<(lens.size() + Block - 1) / Block, Block, 0, stream>>>(lens.size(), base, data,
                                                                        colour_only);
    RW(cudaGetLastError());
}
void Frame::copy(const uchar3 *rgb, const float *depth, const float *alpha) {
    int n = lens.size();
    RW(cudaMemcpyAsync(base.rgb, rgb, n * sizeof(uchar3), cudaMemcpyHostToDevice, stream));
    RW(cudaMemcpyAsync(base.depth, depth, n * sizeof(float), cudaMemcpyHostToDevice, stream));
    RW(cudaMemcpyAsync(base.alpha, alpha, n * sizeof(float), cudaMemcpyHostToDevice, stream));
    RW(cudaMemsetAsync(base.tags, 0, n * sizeof(uchar4), stream));
    sync();
}
void Frame::count() {
    RW(cudaMemsetAsync(counters.get(), 0, sizeof(Counts), stream));
    measure<<<(lens.size() + Block - 1) / Block, Block, 0, stream>>>(lens.size(), base, counters.get());
    RW(cudaGetLastError());
    RW(cudaMemcpyAsync(&stats, counters.get(), sizeof(Counts), cudaMemcpyDeviceToHost, stream));
}
void Frame::composite(const float4 *surface, const std::vector<Actor> &actors) {
    int n = lens.size();
    bounds.assign(actors.size(), {0, lens.w, lens.h, 0, 0});
    rectangles.copy(bounds.data(), bounds.size(), stream);
    scene.copy(actors.data(), actors.size(), stream);
    if (!actors.empty()) {
        prefilter<<<dim3(SkyW, SkyH), 32, 0, stream>>>(base.rgb, lens.w, lens.h,
                                                       illumination.resize(SkyW * SkyH));
    }
    compose<<<(n + Block - 1) / Block, Block, 0, stream>>>(
        lens, base, output, surface, actors.size(), scene.get(), rectangles.get(), illumination.get());
    RW(cudaGetLastError());
    if (!bounds.empty())
        RW(cudaMemcpyAsync(bounds.data(), rectangles.get(), bounds.size() * sizeof(Visible),
                           cudaMemcpyDeviceToHost, stream));
}
void Frame::encode() {
    nvjpegImage_t image{};
    image.channel[0] = reinterpret_cast<unsigned char *>(output.rgb);
    image.pitch[0] = lens.w * 3;
    size_t reserve = static_cast<size_t>(lens.size()) * 4 + 65536;
    if (jpeg.size() < reserve) jpeg.resize(reserve);
    RW(nvjpegEncodeImage(codec, state, settings, &image, NVJPEG_INPUT_RGBI, lens.w, lens.h, stream));
    length = jpeg.size();
    RW(nvjpegEncodeRetrieveBitstream(codec, state, jpeg.data(), &length, stream));
    sync();
    require(length > 0 && length <= jpeg.size(), "Invalid compressed frame size");
}
} // namespace rw
