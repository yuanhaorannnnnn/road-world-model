// Image-space colour operations. Gaussian confidence never changes the
// geometric guide used for visible labels, LiDAR or physical support.
#include "vision.h"
#include <array>
#include <algorithm>

namespace rw {
namespace {
constexpr int Levels = 8;
struct Layer {
    float4 *pixels;
    int w, h;
};
__device__ bool textured(uint8_t s) { return s == 2 || s == 5 || s == 7; }
__device__ bool observed(uint8_t s) { return textured(s) || s == 3 || s == 8; }
__device__ int reflect(int v, int size) {
    if (size == 1) return 0;
    if (v < 0) v = -v;
    if (v >= size) v = 2 * size - 2 - v;
    return v;
}
__device__ unsigned char byte(float a) { return __float2int_rn(fminf(255, fmaxf(0, a))); }

__device__ float4 add(float4 a, float4 b, float w) {
    return make_float4(a.x + b.x * w, a.y + b.y * w, a.z + b.z * w, a.w + b.w * w);
}
__device__ float4 guide_value(Fields photo, int i) {
    if (!observed(photo.tags[i].x)) return make_float4(0, 0, 0, 0);
    uchar3 c = photo.rgb[i];
    return make_float4(c.x, c.y, c.z, 1.f);
}
__device__ float4 sample(const Layer &coarse, int x, int y, int w, int h) {
    float u = (x + .5f) * coarse.w / w - .5f, v = (y + .5f) * coarse.h / h - .5f;
    int a = __float2int_rd(u), b = __float2int_rd(v);
    u -= a;
    v -= b;
    int x0 = max(a, 0), y0 = max(b, 0), x1 = min(a + 1, coarse.w - 1), y1 = min(b + 1, coarse.h - 1);
    float4 result = make_float4(0, 0, 0, 0);
    result = add(result, coarse.pixels[y0 * coarse.w + x0], (1 - u) * (1 - v));
    result = add(result, coarse.pixels[y0 * coarse.w + x1], u * (1 - v));
    result = add(result, coarse.pixels[y1 * coarse.w + x0], (1 - u) * v);
    return add(result, coarse.pixels[y1 * coarse.w + x1], u * v);
}
__global__ void reduce(Fields photo, Layer prev, Layer next, bool last) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= next.w * next.h) return;
    int x = 2 * (i % next.w), y = 2 * (i / next.w);
    float4 acc = make_float4(0, 0, 0, 0);
    constexpr int factors[5] = {1, 4, 6, 4, 1};
#pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
        int row = reflect(y + dy, prev.h) * prev.w;
        float4 line = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int dx = -2; dx <= 2; ++dx) {
            int k = row + reflect(x + dx, prev.w);
            float4 p = prev.pixels ? prev.pixels[k] : guide_value(photo, k);
            line = add(line, p, factors[dx + 2]);
        }
        acc = add(acc, line, factors[dy + 2] * (1.f / 256));
    }
    if (last) {
        float inv = 1.f / fmaxf(acc.w, 1.e-6f);
        acc = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, 1);
    }
    next.pixels[i] = acc;
}
__global__ void restore(Layer coarse, Layer layer) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= layer.w * layer.h) return;
    float4 p = layer.pixels[i];
    layer.pixels[i] = add(p, sample(coarse, i % layer.w, i / layer.w, layer.w, layer.h), 1 - p.w);
}

// A 3x3 L2 chamfer ball has cost 0.955*max(dx,dy)+0.4143*min(dx,dy).
// In one row the nearest observation gives the longest vertical interval
// covering a given column. A second prefix/suffix maximum on transposed rows
// therefore decides membership in the ball without a per-hole radius scan.
template <bool Vertical, int Span>
__global__ void reach(int width, int rows, float limit, const uchar4 *tags, short *intervals) {
    constexpr int Group = 256;
    __shared__ int z[Group * Span], left[Group], right[Group];
    int t = threadIdx.x, start = t * Span, row = blockIdx.x;
    int a = -32768, b = -32768;
    for (int j = t; j < Group * Span; j += Group) {
        int k = row * width + j;
        int v = -8192;
        if (j < width) v = Vertical ? intervals[k] : (observed(tags[k].x) ? 0 : -8192);
        z[j] = v;
    }
    __syncthreads();
    for (int j = start; j < start + Span; ++j) {
        a = max(a, z[j] + j);
        b = max(b, z[j] - j);
    }
    left[t] = a;
    right[t] = b;
    __syncthreads();
    for (int step = 1; step < Group; step *= 2) {
        if (t >= step) a = max(a, left[t - step]);
        if (t + step < Group) b = max(b, right[t + step]);
        __syncthreads();
        left[t] = a;
        right[t] = b;
        __syncthreads();
    }
    a = t ? left[t - 1] : -32768;
    b = t + 1 < Group ? right[t + 1] : -32768;
    int forward[Span];
#pragma unroll
    for (int j = 0; j < Span; ++j) {
        int k = start + j;
        a = max(a, z[k] + k);
        forward[j] = a - k;
    }
#pragma unroll
    for (int j = Span - 1; j >= 0; --j) {
        int k = start + j;
        b = max(b, z[k] - k);
        int v = max(forward[j], b + k);
        if (Vertical)
            z[k] = (v >= 0);
        else {
            // Strictly below the supported search distance.
            int x = max(0, -v);
            float radius = fminf((limit - .955f * x) / .4143f, (limit - .4143f * x) / .955f);
            z[k] = radius <= 0 ? -8192 : __float2int_ru(radius) - 1;
        }
    }
    __syncthreads();
    for (int j = t; j < width; j += Group) intervals[row * width + j] = short(z[j]);
}

template <bool Vertical>
void expand(int w, int h, float threshold, const uchar4 *tags, short *intervals, cudaStream_t stream) {
    if (w <= 1024)
        reach<Vertical, 4><<<h, 256, 0, stream>>>(w, h, threshold, tags, intervals);
    else if (w <= 2048)
        reach<Vertical, 8><<<h, 256, 0, stream>>>(w, h, threshold, tags, intervals);
    else
        reach<Vertical, 16><<<h, 256, 0, stream>>>(w, h, threshold, tags, intervals);
}

__global__ void transpose(int w, int h, const short *src, short *dst) {
    __shared__ short tile[32][34];
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
    for (int t = 0; t < 32; t += 8)
        if (x < w && y + t < h) tile[threadIdx.y + t][threadIdx.x] = src[(y + t) * w + x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    for (int t = 0; t < 32; t += 8)
        if (x < h && y + t < w) dst[(y + t) * h + x] = tile[threadIdx.x][threadIdx.y + t];
}

struct Source {
    const float *pixels, *alpha, *z, *cube;
    int side, channels;
    float sky_threshold;
};
__device__ float3 sky(const Source &src, const Lens &lens, int x, int y) {
    float a = (x + .5f - float(lens.cx)) / float(lens.fx);
    float b = (y + .5f - float(lens.cy)) / float(lens.fy);
    float X = float(lens.pose[0]) * a + float(lens.pose[1]) * b + float(lens.pose[2]);
    float Y = float(lens.pose[4]) * a + float(lens.pose[5]) * b + float(lens.pose[6]);
    float Z = float(lens.pose[8]) * a + float(lens.pose[9]) * b + float(lens.pose[10]);
    float mx = fmaxf(fabsf(X), fmaxf(fabsf(Y), fabsf(Z)));
    int axis = fabsf(X) == mx ? 0 : (fabsf(Y) == mx ? 1 : 2);
    int face = 2 * axis + ((axis == 0 ? X : (axis == 1 ? Y : Z)) < 0);
    float s = axis == 0 ? (X > 0 ? -Z : Z) : (axis == 2 && Z < 0 ? -X : X);
    float t = axis == 1 ? (Y > 0 ? Z : -Z) : -Y;
    int w = src.side;
    float u = fminf(w - 1.f, fmaxf(0.f, (s / mx + 1) * w * .5f - .5f));
    float v = fminf(w - 1.f, fmaxf(0.f, (t / mx + 1) * w * .5f - .5f));
    int a0 = int(u), b0 = int(v), a1 = min(w - 1, a0 + 1), b1 = min(w - 1, b0 + 1);
    u -= a0;
    v -= b0;
    float out[3];
    for (int c = 0; c < 3; ++c) {
        auto p = src.cube + (6 * c + face) * w * w;
        out[c] = (p[b0 * w + a0] * (1 - u) + p[b0 * w + a1] * u) * (1 - v) +
                 (p[b1 * w + a0] * (1 - u) + p[b1 * w + a1] * u) * v;
    }
    return make_float3(out[0], out[1], out[2]);
}
__device__ int mix_value(int a, int b, float w) { return __float2int_rn(a + (b - a) * w); }
template <bool Guided>
__global__ void resolve(Lens l, Fields frame, Source field, Layer guide, const short *within) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= l.size()) return;
    int x = i % l.w, y = i / l.w;
    const float *p = field.pixels + i * field.channels;
    float a = fminf(1.f, fmaxf(0.f, field.alpha[i]));
    float3 color = make_float3(p[0], p[1], p[2]);
    if (field.side && (1.f - a) > field.sky_threshold) {
        float3 dome = sky(field, l, x, y);
        color.x += (1 - a) * dome.x;
        color.y += (1 - a) * dome.y;
        color.z += (1 - a) * dome.z;
    }
    uchar3 rgb = make_uchar3(byte(floorf(color.x * 255 + .5f)), byte(floorf(color.y * 255 + .5f)),
                             byte(floorf(color.z * 255 + .5f)));
    if (!Guided) {
        float d = field.z ? field.z[i] : p[3];
        frame.depth[i] = (a < .1f || d <= 0.f) ? nanf("") : d;
        frame.alpha[i] = a;
        frame.rgb[i] = rgb;
        frame.tags[i] = make_uchar4(0, 0, 0, 0);
        return;
    }
    uchar4 tag = frame.tags[i];
    float strength = .88f * a;
    if (tag.x == 0)
        strength = a * a;
    else if (textured(tag.x))
        strength *= .22f;
    else if (tag.x == 3)
        strength = .16f * (1 - a);
    else if (tag.x == 8)
        strength = .32f * a;
    tag.z = byte(255.f * strength);
    uchar3 photo = frame.rgb[i];
    if (!tag.x && tag.z < 252 && within[x * l.h + y]) {
        float4 fill = sample(guide, x, y, l.w, l.h);
        photo = make_uchar3(byte(fill.x), byte(fill.y), byte(fill.z));
        tag.w = 255 - tag.z;
    }
    float w = tag.z / 255.f;
    frame.rgb[i] = make_uchar3(mix_value(photo.x, rgb.x, w), mix_value(photo.y, rgb.y, w),
                               mix_value(photo.z, rgb.z, w));
    frame.tags[i] = tag;
}
} // namespace

void Frame::gaussian(const float *pixels, const float *alpha, const float *depth, const float *cube,
                     int side, bool learned, int channels, const double *sky_pose) {
    auto l = lens;
    // Raw checkpoints can live in a distinct, rigidly transformed frame.
    // Change the sky lookup only, never the world-frame actor projection.
    if (sky_pose) std::copy_n(sky_pose, 16, l.pose);
    int n = l.size();
    Source source{pixels, alpha, depth, cube, side, channels, sky_pose ? .001f : 0.f};
    if (!learned) {
        resolve<false><<<(n + 255) / 256, 256, 0, stream>>>(l, base, source, {}, nullptr);
    } else {
        auto *a = horizontal.resize(n), *b = vertical.resize(n);
        expand<false>(l.w, l.h, .12f * l.w, base.tags, a, stream);
        transpose<<<dim3((l.w + 31) / 32, (l.h + 31) / 32), dim3(32, 8), 0, stream>>>(l.w, l.h, a, b);
        expand<true>(l.h, l.w, 0, nullptr, b, stream);
        std::array<Layer, Levels + 1> layers{};
        layers[0] = {nullptr, l.w, l.h};
        int count = 0, size = 0;
        while (count < Levels && std::min(layers[count].w, layers[count].h) > 1) {
            auto old = layers[count];
            layers[++count] = {nullptr, (old.w + 1) / 2, (old.h + 1) / 2};
            size += layers[count].w * layers[count].h;
        }
        // Keep one level for one-pixel-high test cameras.
        if (!count) {
            layers[++count] = {nullptr, (l.w + 1) / 2, (l.h + 1) / 2};
            size = layers[1].w * layers[1].h;
        }
        float4 *p = pyramid.resize(size);
        for (int j = 1; j <= count; ++j) {
            auto &layer = layers[j];
            layer.pixels = p;
            int total = layer.w * layer.h;
            p += total;
            reduce<<<(total + 255) / 256, 256, 0, stream>>>(base, layers[j - 1], layer, j == count);
        }
        for (int j = count - 1; j >= 1; --j) {
            auto level = layers[j];
            restore<<<(level.w * level.h + 255) / 256, 256, 0, stream>>>(layers[j + 1], level);
        }
        resolve<true><<<(n + 255) / 256, 256, 0, stream>>>(l, base, source, layers[1], b);
    }
    RW(cudaGetLastError());
}
} // namespace rw
