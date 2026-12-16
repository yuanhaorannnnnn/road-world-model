#include "vision.h"

#include <cmath>

namespace rw {
namespace {
constexpr int Block = 256;
__device__ double sample(const double *m, double x, double y, double inv) {
    return (m[0] * x + m[1] * y + m[2]) + m[3] * inv;
}

// Optical Z comes from the geometry passes, never from image transport.
__global__ void gather(Lens lens, Fields frame, const Selection input) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= lens.size()) return;
    double x = index % lens.w + .5, y = index / lens.w + .5;
    float z = frame.depth[index];
    bool finite = isfinite(z);
    double inv = finite ? 1.0 / double(z) : 0.;
    double r = 0, g = 0, b = 0, weight = 0;
    uchar4 tag = frame.tags[index];
    for (int j = 0; j < input.count; ++j) {
        if (j == input.base && weight > 0) break;
        const View &view = input.views[j];
        const double *m = view.forward;
        double d = sample(m + 8, x, y, inv);
        if (d < 1.e-6) continue;
        double u = sample(m, x, y, inv) / d, v = sample(m + 4, x, y, inv) / d;
        if (!(u >= 0 && v >= 0 && u < input.w && v < input.h)) continue;
        int address = int(v) * input.w + int(u);
        int layer = view.layers[address];
        if (layer != (finite ? 1 : 2)) continue;
        double w = view.weight;
        if (finite) {
            float src = view.depth[address];
            double delta = fabs(src - z * d);
            double tolerance = .24 + src * (2.0 / input.w);
            if (!isfinite(src) || delta > tolerance) continue;
            double ratio = delta / tolerance;
            w /= 1. + 4. * ratio * ratio;
        }
        tag.y |= 1 << j;
        uchar3 texel = view.rgb[address];
        r += w * texel.x;
        g += w * texel.y;
        b += w * texel.z;
        weight += w;
    }
    if (weight > 0) {
        frame.rgb[index] = make_uchar3(__double2int_rn(r / weight), __double2int_rn(g / weight),
                                       __double2int_rn(b / weight));
        tag.x = !finite ? 3 : (tag.x == 4 ? 5 : (tag.x == 6 ? 7 : 2));
        frame.tags[index] = tag;
    }
}

// Running independent floating-point atomics changes JPEG bytes between
// repetitions. A shared integer weight gives a deterministic convex combination.
// The bound is computed from the maximum possible number of contributing texels.
using Mass = unsigned long long;
__global__ void transport(Lens lens, Fields frame, const Selection input, Mass *sum, unsigned *mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= input.w * input.h) return;
    int j = blockIdx.y;
    const View &view = input.views[j];
    auto texel = view.planes[i];
    int encoded = texel.w & 127;
    if (!encoded || encoded > 64) return;
    double inv = input.inverse_z[encoded - 1], x = i % input.w + .5, y = i / input.w + .5;
    const double *m = view.backward;
    double d = sample(m + 8, x, y, inv);
    if (d <= 1.e-6) return;
    double u = sample(m, x, y, inv) / d, v = sample(m + 4, x, y, inv) / d;
    if (u < -2 || u > lens.w + 2 || v < -2 || v > lens.h + 2) return;
    double radius = fmax(1., fmin(2., view.scale / d));
    int y0 = max(0, __double2int_rd(v - radius + .5)), y1 = min(lens.h, __double2int_ru(v + radius - .5));
    int x0 = max(0, __double2int_rd(u - radius + .5)), x1 = min(lens.w, __double2int_ru(u + radius - .5));
    for (int row = y0; row < y1; ++row) {
        double dy = 1. - fabs(v - (row + .5)) / radius;
        if (dy <= 0) continue;
        for (int col = x0; col < x1; ++col) {
            int index = row * lens.w + col;
            if (frame.tags[index].x != 0) continue;
            double dx = 1. - fabs(u - (col + .5)) / radius;
            double strength = view.weight * dx * dy;
            if (strength <= 1e-12) continue;
            Mass q = __double2ull_rn(strength * input.fixed_scale);
            q = q ? q : 1;
            atomicAdd(sum + index * 4, q * texel.x);
            atomicAdd(sum + index * 4 + 1, q * texel.y);
            atomicAdd(sum + index * 4 + 2, q * texel.z);
            atomicAdd(sum + index * 4 + 3, q);
            atomicOr(mask + index, 1u << j);
        }
    }
}

__global__ void combine(int n, Fields out, const Mass *sum, const unsigned *mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !mask[i]) return;
    auto p = sum + i * 4;
    double w = double(p[3]);
    out.rgb[i] =
        make_uchar3(__double2int_rn(p[0] / w), __double2int_rn(p[1] / w), __double2int_rn(p[2] / w));
    out.tags[i] = make_uchar4(8, mask[i], 0, 0);
}
} // namespace

Donor::Donor(const uchar3 *pixels, const uint8_t *layers, const float *z, const uchar4 *extra, int w,
             int h)
    : w_(w), h_(h) {
    require(w > 0 && w <= 4096 && h > 0 && h <= 4096, "Invalid donor extent");
    int size = w * h;
    RW(cudaMemcpy(rgb.resize(size), pixels, size * sizeof(uchar3), cudaMemcpyHostToDevice));
    RW(cudaMemcpy(categories.resize(size), layers, size, cudaMemcpyHostToDevice));
    RW(cudaMemcpy(depth.resize(size), z, size * sizeof(float), cudaMemcpyHostToDevice));
    if (extra) RW(cudaMemcpy(planes.resize(size), extra, size * sizeof(uchar4), cudaMemcpyHostToDevice));
}
View Donor::select(int w, int h) const {
    require(w == w_ && h == h_, "Mismatched donor extent");
    View output{};
    output.rgb = rgb.get();
    output.layers = categories.get();
    output.depth = depth.get();
    output.planes = planes.get();
    return output;
}
void project(Frame &frame, const Selection &input, bool parallax) {
    if (!input.count) return;
    int n = frame.lens.size();
    int blocks = (n + Block - 1) / Block;
    auto stream = frame.stream;
    gather<<<blocks, Block, 0, stream>>>(frame.lens, frame.base, input);
    if (parallax) {
        auto sum = frame.transport.resize(4 * n);
        auto mask = frame.contributors.resize(n);
        RW(cudaMemsetAsync(sum, 0, 4 * n * sizeof(Mass), stream));
        RW(cudaMemsetAsync(mask, 0, n * sizeof(unsigned), stream));
        dim3 grid((input.w * input.h + Block - 1) / Block, input.count);
        transport<<<grid, Block, 0, stream>>>(frame.lens, frame.base, input, sum, mask);
        combine<<<blocks, Block, 0, stream>>>(n, frame.base, sum, mask);
    }
    RW(cudaGetLastError());
}
} // namespace rw
