#include "skin.h"
#if __has_include(<cub/device/device_radix_sort.cuh>)
#include <cub/device/device_radix_sort.cuh>
#else
#include <cccl/cub/device/device_radix_sort.cuh>
#endif

namespace rw {
namespace {
using U64 = unsigned long long;
constexpr int Tile = 16;
constexpr int Batch = 256;
constexpr int Capacity = 6000000;
constexpr double SumScale = 4294967296.;

struct Ellipse {
    double u, v, a, b, c, z, variance;
    int x0, y0, x1, y1;
    float4 color;
};

__device__ double product(const double *a, const float *m, const double *b) {
    double sum = 0;
    for (int col = 0; col < 3; ++col)
        sum += (a[0] * m[col] + a[1] * m[3 + col] + a[2] * m[6 + col]) * b[col];
    return sum;
}

__global__ void splats(const Lens lens, Visible crop, Skin view, const float *xyz, int n, Ellipse *out,
                       double *distance, unsigned *rank, U64 *total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto s = xyz + 16 * i;
    const double *m = view.camera;
    double local[3];
    for (int j = 0; j < 3; ++j)
        local[j] = s[0] * m[4 * j] + s[1] * m[4 * j + 1] + s[2] * m[4 * j + 2] + m[4 * j + 3];
    double z = local[2];
    rank[i] = i;
    distance[i] = z;
    out[i].x1 = 0;
    if (z <= .05) return;
    double u = local[0] * lens.fx / z + lens.cx, v = local[1] * lens.fy / z + lens.cy;
    double dx[3], dy[3];
    for (int j = 0; j < 3; ++j) {
        dx[j] = (lens.fx * m[j] + (lens.cx - u) * m[8 + j]) / z;
        dy[j] = (lens.fy * m[4 + j] + (lens.cy - v) * m[8 + j]) / z;
    }
    double a = product(dx, s + 3, dx) + .25, b = product(dx, s + 3, dy), c = product(dy, s + 3, dy) + .25;
    double determinant = a * c - b * b;
    double rx = 3 * sqrt(a), ry = 3 * sqrt(c);
    int left = __double2int_rd(fmax(double(crop.min_x), fmin(double(crop.max_x), u - rx)));
    int top = __double2int_rd(fmax(double(crop.min_y), fmin(double(crop.max_y), v - ry)));
    int right = __double2int_ru(fmax(double(crop.min_x), fmin(double(crop.max_x), u + rx)));
    int bottom = __double2int_ru(fmax(double(crop.min_y), fmin(double(crop.max_y), v + ry)));
    if (left >= right || top >= bottom || !(determinant > 0)) return;
    out[i] = {u,
              v,
              c / determinant,
              -b / determinant,
              a / determinant,
              z,
              product(m + 8, s + 3, m + 8),
              left,
              top,
              right,
              bottom,
              make_float4(s[12], s[13], s[14], s[15])};
    atomicAdd(total, U64(right - left) * U64(bottom - top));
    atomicAdd(total + 1,
              U64((right - 1) / Tile - left / Tile + 1) * U64((bottom - 1) / Tile - top / Tile + 1));
}

// Sorting (tile, depth rank) makes the front-to-back order independent of
// block scheduling. Equal depths keep source order in the stable first sort.
__global__ void covers(const Ellipse *points, const unsigned *order, int n, int columns, U64 *count,
                       unsigned *jobs) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const Ellipse &e = points[order[i]];
    if (!e.x1) return;
    int x0 = e.x0 / Tile, y0 = e.y0 / Tile, x1 = (e.x1 - 1) / Tile, y1 = (e.y1 - 1) / Tile;
    int offset = int(atomicAdd(count, U64((x1 - x0 + 1) * (y1 - y0 + 1))));
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) jobs[offset++] = (unsigned(y * columns + x) << 16) | unsigned(i);
}

__device__ int lower(const unsigned *jobs, int n, int tile) {
    int s = 0;
    while (s < n) {
        int k = (s + n) / 2;
        if (int(jobs[k] >> 16) < tile)
            s = k + 1;
        else
            n = k;
    }
    return s;
}
__device__ float4 texel(const SourcePlane &view, const uchar4 *atlas, const float2 *moments, double u,
                        double v, float2 &prior) {
    // The recorded colour estimator uses 1/32-pixel interpolation coordinates
    // with zeros outside the finite photographed vehicle crop.
    float4 result = make_float4(0, 0, 0, 0);
    prior = make_float2(0, 0);
    if (u < -1 || v < -1 || u > view.w || v > view.h) return result;
    int a = __float2int_rn(float(u) * 32.f), b = __float2int_rn(float(v) * 32.f);
    int x0 = a >> 5, y0 = b >> 5;
    float tx = float(a & 31) / 32, ty = float(b & 31) / 32;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            int ix = x0 + x, iy = y0 + y;
            if (ix < 0 || iy < 0 || ix >= view.w || iy >= view.h) continue;
            int k = view.offset + iy * view.w + ix;
            float w = (x ? tx : 1 - tx) * (y ? ty : 1 - ty);
            auto color = atlas[k];
            auto z = moments[k];
            result.x += color.x * w;
            result.y += color.y * w;
            result.z += color.z * w;
            result.w += color.w * w;
            prior.x += z.x * w;
            prior.y += z.y * w;
        }
    return make_float4(floorf(result.x + .5f) / 255.f, floorf(result.y + .5f) / 255.f,
                       floorf(result.z + .5f) / 255.f, floorf(result.w + .5f) / 255.f);
}

__device__ float4 refine(float4 rgba, double x, double y, double z, double var, const Skin &view,
                         const uchar4 *atlas, const float2 *moments, U64 *total) {
    double r = 0, g = 0, b = 0, mass = 0, peak = 0;
    for (int k = 0; k < view.samples; ++k) {
        const auto &source = view.source[k];
        const double *m = source.optical;
        double d = m[8] * x + m[9] * y + m[10] * z + m[11];
        if (d <= .05) continue;
        double u = (m[0] * x + m[1] * y + m[2] * z + m[3]) / d - .5;
        double v = (m[4] * x + m[5] * y + m[6] * z + m[7]) / d - .5;
        float2 prior;
        float4 photo = texel(source, atlas, moments, u, v, prior);
        double delta = d - prior.x;
        double reliability =
            photo.w * exp(-.5 * delta * delta / fmax(1e-5, var + prior.y)) * source.score;
        peak = fmax(peak, reliability);
        mass += reliability;
        r += photo.x * reliability;
        g += photo.y * reliability;
        b += photo.z * reliability;
    }
    atomicAdd(total + 4, 1ULL);
    atomicAdd(total + 5, __double2ull_rn(peak * SumScale));
    double s = rgba.w / fmax(mass, 1e-8);
    return make_float4(rgba.x + (r * s - rgba.x) * peak, rgba.y + (g * s - rgba.y) * peak,
                       rgba.z + (b * s - rgba.z) * peak, rgba.w);
}
__device__ unsigned char channel(int before, float value, double opacity, double bearing) {
    return min(255, max(0, __float2int_rn(float(before * (1 - opacity) + 255. * value * bearing))));
}

__global__ void resolve(Lens l, Output image, int id, Skin view, Visible crop, const Ellipse *points,
                        const unsigned *order, const unsigned *sorted, int count, int columns,
                        const uchar4 *atlas, const float2 *moments, U64 *total) {
    int col = crop.min_x / Tile + blockIdx.x, row = crop.min_y / Tile + blockIdx.y;
    int tile = row * columns + col, thread = threadIdx.x;
    int x = col * Tile + thread % Tile, y = row * Tile + thread / Tile;
    __shared__ int begin, end;
    if (!thread) {
        begin = lower(sorted, count, tile);
        end = lower(sorted, count, tile + 1);
    }
    __syncthreads();
    if (begin == end || x < crop.min_x || x >= crop.max_x || y < crop.min_y || y >= crop.max_y) return;
    int pixel = y * l.w + x;
    bool apply = image.ids[pixel] == id;
    if (!apply && !view.samples) return;
    float4 color = make_float4(0, 0, 0, 0);
    float depth = 0, second = 0;
    for (int j = begin; j < end; ++j) {
        const Ellipse &e = points[order[sorted[j] & 65535u]];
        if (x < e.x0 || x >= e.x1 || y < e.y0 || y >= e.y1) continue;
        double dx = x + .5 - e.u, dy = y + .5 - e.v;
        double q = e.a * dx * dx + 2 * e.b * dx * dy + e.c * dy * dy;
        if (q > 9) continue;
        float alpha = float(exp(-.5 * q)) * e.color.w;
        double w = (1. - color.w) * alpha;
        color.x += w * e.color.x;
        color.y += w * e.color.y;
        color.z += w * e.color.z;
        color.w += w;
        depth += w * e.z;
        second += w * (e.z * e.z + e.variance);
    }
    if (view.samples && color.w > .005f) {
        depth /= color.w;
        double variance = fmaxf(0.f, second / color.w - depth * depth);
        color = refine(color, (x + .5 - l.cx) / l.fx * depth, (y + .5 - l.cy) / l.fy * depth, depth,
                       variance, view, atlas, moments, total);
    }
    if (!apply || color.w <= 0) return;
    double a = fmin(1., color.w * view.bearing);
    auto old = image.rgb[pixel];
    image.rgb[pixel] =
        make_uchar3(channel(old.x, color.x, a, view.bearing), channel(old.y, color.y, a, view.bearing),
                    channel(old.z, color.z, a, view.bearing));
    atomicAdd(total + 3, __double2ull_rn(a * SumScale));
}
} // namespace

Object::Object(const float *source, int n, const uchar4 *atlas, const float2 *prior, int length) {
    require(n >= 1 && n <= 24000 && length >= 0 && length <= 32000000, "Invalid object data");
    count = n;
    texels = length;
    RW(cudaMemcpy(points.resize(n * 16), source, n * 16 * sizeof(float), cudaMemcpyHostToDevice));
    if (length) {
        RW(cudaMemcpy(colors.resize(length), atlas, length * sizeof(uchar4), cudaMemcpyHostToDevice));
        RW(cudaMemcpy(moments.resize(length), prior, length * sizeof(float2), cudaMemcpyHostToDevice));
    }
}

Appearance SkinRenderer::paint(Frame &frame, int slot, int actor, const Object &field, const Skin &view) {
    frame.sync();
    auto crop = frame.bounds.at(slot);
    Appearance result{crop.count, false, 0, 0};
    if (!crop.count || view.bearing <= 0.) return result;
    int n = field.count;
    auto stream = frame.stream;
    auto *points = reinterpret_cast<Ellipse *>(memory.resize(n * sizeof(Ellipse)));
    auto *d = distance.resize(n), *sd = sorted.resize(n);
    auto *r = index.resize(n), *sr = order.resize(n);
    auto *device = totals.resize(6);
    RW(cudaMemsetAsync(device, 0, 6 * sizeof(U64), stream));
    splats<<<(n + Batch - 1) / Batch, Batch, 0, stream>>>(frame.lens, crop, view, field.points.get(), n,
                                                          points, d, r, device);
    U64 values[6] = {};
    RW(cudaMemcpyAsync(values, device, 2 * sizeof(U64), cudaMemcpyDeviceToHost, stream));
    frame.sync();
    if (values[0] > Capacity) {
        result.skipped = true;
        return result;
    }
    if (!values[1]) return result;
    require(values[1] <= values[0], "Object tile budget mismatch");
    int size = int(values[1]);
    int columns = (frame.lens.w + Tile - 1) / Tile;
    auto *a = input.resize(size), *b = output.resize(size);
    size_t sa = 0, sb = 0;
    using Sort = cub::DeviceRadixSort;
    RW(Sort::SortPairs(nullptr, sa, d, sd, r, sr, n, 0, 64, stream));
    RW(Sort::SortKeys(nullptr, sb, a, b, size, 0, 32, stream));
    auto *tmp = workspace.resize(std::max(sa, sb));
    RW(Sort::SortPairs(tmp, sa, d, sd, r, sr, n, 0, 64, stream));
    covers<<<(n + Batch - 1) / Batch, Batch, 0, stream>>>(points, sr, n, columns, device + 2, a);
    RW(Sort::SortKeys(tmp, sb, a, b, size, 0, 32, stream));
    dim3 grid((crop.max_x - 1) / Tile - crop.min_x / Tile + 1,
              (crop.max_y - 1) / Tile - crop.min_y / Tile + 1);
    resolve<<<grid, Tile * Tile, 0, stream>>>(frame.lens, frame.output, actor, view, crop, points, sr, b,
                                              size, columns, field.colors.get(), field.moments.get(),
                                              device);
    RW(cudaGetLastError());
    RW(cudaMemcpyAsync(values, device, 6 * sizeof(U64), cudaMemcpyDeviceToHost, stream));
    frame.sync();
    require(values[2] == values[1], "Unaccounted object tiles");
    result.weight = double(values[3]) / (SumScale * crop.count);
    result.peak = values[4] ? double(values[5]) / (SumScale * values[4]) : 0.;
    return result;
}
} // namespace rw
