// Calibration evidence is compared per pixel. GPU hardware rasterization
// snaps screen vertices to a subpixel grid and can change donor eligibility
// at a narrow road edge. Keep a double-precision analytical road pass here.
#include "rays.h"

namespace rw {
namespace {
constexpr double Near = .08;
__device__ double3 optical(const Lens &l, double3 p) {
    double x = p.x - l.pose[3], y = p.y - l.pose[7], z = p.z - l.pose[11];
    return make_double3(x * l.pose[0] + y * l.pose[4] + z * l.pose[8],
                        x * l.pose[1] + y * l.pose[5] + z * l.pose[9],
                        x * l.pose[2] + y * l.pose[6] + z * l.pose[10]);
}
struct Face {
    rays::Box box;
    double cx, cy, a, b, c, d, area, za, zb, zc;
};
__device__ void triangle(const Lens &l, double3 a, double3 b, double3 c, int at, Face *jobs,
                         rays::Queue queue) {
    double ax = a.x * l.fx / a.z + l.cx, ay = a.y * l.fy / a.z + l.cy;
    double bx = b.x * l.fx / b.z + l.cx, by = b.y * l.fy / b.z + l.cy;
    double cx = c.x * l.fx / c.z + l.cx, cy = c.y * l.fy / c.z + l.cy;
    int left = __double2int_rd(fmin(double(l.w), fmax(0., fmin(ax, fmin(bx, cx)))));
    int top = __double2int_rd(fmin(double(l.h), fmax(0., fmin(ay, fmin(by, cy)))));
    int right = __double2int_ru(fmin(double(l.w), fmax(0., fmax(ax, fmax(bx, cx)))));
    int bottom = __double2int_ru(fmin(double(l.h), fmax(0., fmax(ay, fmax(by, cy)))));
    double area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    int w = right - left, h = bottom - top;
    if (w <= 0 || h <= 0 || fabs(area) < 1e-9) return;
    jobs[at] = {{left, top, w, w * h}, cx, cy, by - cy, cx - bx, cy - ay, ax - cx, area, a.z, b.z, c.z};
    queue.push(at, w * h);
}

struct Faces {
    const Face *jobs;
    unsigned *out;
    int width;
    __device__ void hit(const Face &p, int col, int row) const {
        double x = col + .5 - p.cx, y = row + .5 - p.cy;
        double wa = (p.a * x + p.b * y) / p.area;
        double wb = (p.c * x + p.d * y) / p.area;
        double wc = 1. - wa - wb;
        if (fmin(wa, fmin(wb, wc)) < -1e-8) return;
        double inverse_z = wa / p.za + wb / p.zb + wc / p.zc;
        if (inverse_z > 0) atomicMin(out + row * width + col, __float_as_uint(float(1. / inverse_z)));
    }
};

__global__ void draw(Lens l, const double3 *p, const int3 *f, int n, Face *jobs, rays::Queue queue) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int3 ids = f[i];
    double3 points[3] = {optical(l, p[ids.x]), optical(l, p[ids.y]), optical(l, p[ids.z])};
    if (points[0].z >= Near && points[1].z >= Near && points[2].z >= Near) {
        triangle(l, points[0], points[1], points[2], i * 2, jobs, queue);
        return;
    }
    double3 clipped[4];
    int size = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        double3 a = points[(j + 2) % 3], b = points[j];
        if ((a.z >= Near) != (b.z >= Near)) {
            double t = (Near - a.z) / (b.z - a.z);
            clipped[size++] = make_double3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, Near);
        }
        if (b.z >= Near) clipped[size++] = b;
    }
    if (size >= 3) triangle(l, clipped[0], clipped[1], clipped[2], i * 2, jobs, queue);
    if (size == 4) triangle(l, clipped[0], clipped[2], clipped[3], i * 2 + 1, jobs, queue);
}

__global__ void combine(int n, Fields frame, const unsigned *raw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = __uint_as_float(raw[i]), d = frame.depth[i];
    if (isfinite(z) && (!isfinite(d) || z + .24f < d)) {
        frame.depth[i] = z;
        frame.rgb[i] = make_uchar3(90, 102, 115);
        frame.alpha[i] = 1.f;
        frame.tags[i].x = 4;
    }
}
} // namespace
Contact::Contact(const double3 *vertices, int n, const int3 *triangles, int m) : count(m) {
    require(n > 0 && m > 0, "Missing calibrated contact mesh");
    for (int i = 0; i < m; ++i) {
        const auto &tri = triangles[i];
        if (tri.x < 0 || tri.y < 0 || tri.z < 0 || tri.x >= n || tri.y >= n || tri.z >= n)
            throw std::runtime_error("Invalid contact triangle");
    }
    RW(cudaMemcpy(xyz.resize(n), vertices, n * sizeof(double3), cudaMemcpyHostToDevice));
    RW(cudaMemcpy(indices.resize(m), triangles, m * sizeof(int3), cudaMemcpyHostToDevice));
}
void Contact::project(Frame &frame) const {
    auto l = frame.lens;
    unsigned *raw = reinterpret_cast<unsigned *>(frame.hits.resize(l.size()));
    RW(cudaMemsetAsync(raw, 0xff, sizeof(unsigned) * l.size(), frame.stream));
    Face *jobs;
    auto queue = rays::reserve(frame, 2 * count, jobs);
    draw<<<(count + 127) / 128, 128, 0, frame.stream>>>(l, xyz.get(), indices.get(), count, jobs, queue);
    rays::dispatch(frame, queue, Faces{jobs, raw, l.w});
    combine<<<(l.size() + 255) / 256, 256, 0, frame.stream>>>(l.size(), frame.base, raw);
    RW(cudaGetLastError());
}
} // namespace rw
