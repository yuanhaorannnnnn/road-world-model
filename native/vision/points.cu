#include "rays.h"
#include <cmath>

namespace rw {
namespace {
using Key = unsigned long long;
constexpr int Block = 256;
constexpr double Near = 0.1;

__device__ double transform(const double *r, Quad p) { return r[0] * p.x + r[1] * p.y + r[2] * p.z; }

struct Disc {
    rays::Box box;
    double x, y, z, nx, ny, nz, plane, squared;
    unsigned id;
};

__global__ void directions(Lens l, double *rays) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < l.w) rays[i] = (i + .5 - l.cx) / l.fx;
    if (i < l.h) rays[l.w + i] = (i + .5 - l.cy) / l.fy;
}
__global__ void discs(Lens l, const Quad *position, const Quad *normal, int count, Disc *jobs,
                      rays::Queue queue) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    auto p = position[id], n = normal[id];
    double radius = p.w;
    double z = transform(l.view + 8, p) + l.view[11];
    if (z + radius <= Near) return;
    double x = transform(l.view, p) + l.view[3];
    double y = transform(l.view + 4, p) + l.view[7];
    double nz = transform(l.view + 8, n);
    double dz = radius * sqrt(fmax(0., 1. - nz * nz));
    if (z + dz <= Near) return;
    double low = fmax(z - dz, Near);
    double high = z + dz;
    double x0 = (.5 - l.cx) / l.fx, x1 = (l.w - .5 - l.cx) / l.fx;
    double y0 = (.5 - l.cy) / l.fy, y1 = (l.h - .5 - l.cy) / l.fy;
    if (x - radius > fmax(x1 * high, x1 * low) || x + radius < fmin(x0 * high, x0 * low) ||
        y - radius > fmax(y1 * high, y1 * low) || y + radius < fmin(y0 * high, y0 * low))
        return;
    double nx = transform(l.view, n);
    double ny = transform(l.view + 4, n);
    int left = 0, right = l.w, top = 0, bottom = l.h;
    if (z > Near) {
        double u = x / z, v = y / z;
        double du = nx - u * nz, dv = ny - v * nz;
        double ru = radius * sqrt(fmax(0., 1. + u * u - du * du)) / low;
        double rv = radius * sqrt(fmax(0., 1. + v * v - dv * dv)) / low;
        left = __double2int_rd(fmax(0., fmin(double(l.w), l.cx + l.fx * (u - ru))));
        right = __double2int_ru(fmax(0., fmin(double(l.w), l.cx + l.fx * (u + ru))));
        top = __double2int_rd(fmax(0., fmin(double(l.h), l.cy + l.fy * (v - rv))));
        bottom = __double2int_ru(fmax(0., fmin(double(l.h), l.cy + l.fy * (v + rv))));
    }
    int w = right - left, h = bottom - top;
    if (w <= 0 || h <= 0) return;
    double plane = x * nx + y * ny + z * nz;
    jobs[id] = {{left, top, w, w * h}, x, y, z, nx, ny, nz, plane, radius * radius, unsigned(id)};
    queue.push(id, w * h);
}

struct Discs {
    const Disc *jobs;
    const double *rays;
    int width;
    Key *keys;
    __device__ void hit(const Disc &p, int col, int row) const {
        int i = row * width + col;
        double dx = rays[col], dy = rays[width + row];
        double den = p.nx * dx + (p.ny * dy + p.nz);
        if (fabs(den) < 1e-12) return;
        double d = p.plane / den;
        if (!(d > Near)) return;
        double a = dx * d - p.x, b = dy * d - p.y, c = d - p.z;
        if (a * a + b * b + c * c > p.squared) return;
        unsigned id = p.id;
        // Legacy projection compares the unrounded candidate to a float Z
        // buffer. In a tie the last depth below rounded Z wins, otherwise
        // the first one does. Encode both cases in the lower half of the key.
        unsigned winner = d < double(float(d)) ? 0x7fffffffu - unsigned(id) : 0x80000000u + unsigned(id);
        Key pair = (static_cast<Key>(__float_as_uint(float(d))) << 32) | winner;
        atomicMin(keys + i, pair);
    }
};

__global__ void select_disc(int n, const Key *hits, const uchar3 *colors, Fields frame, bool context) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Key pair = hits[i];
    bool hit = pair != ~Key(0);
    if (context && (!hit || isfinite(frame.depth[i]))) return;
    unsigned key = unsigned(pair);
    unsigned id = key >= 0x80000000u ? key - 0x80000000u : 0x7fffffffu - key;
    frame.rgb[i] = hit ? colors[id] : make_uchar3(22, 31, 44);
    frame.depth[i] = hit ? __uint_as_float(unsigned(pair >> 32)) : nanf("");
    frame.alpha[i] = hit ? 1.f : 0.f;
    frame.tags[i] = make_uchar4(hit ? (context ? 6 : 1) : 0, 0, 0, 0);
}

} // namespace

void Cloud::load(const double *xyz, const double *normal, const double *radius, const uchar3 *rgb,
                 int n) {
    require(n >= 0 && n <= 32000000, "Point count outside supported range");
    count = n;
    if (!count) return;
    std::vector<Quad> array(n);
    for (int i = 0; i < n; ++i) {
        double r = radius[i];
        array[i] = Quad{xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], r};
    }
    RW(cudaMemcpy(xyzw.resize(n), array.data(), n * sizeof(Quad), cudaMemcpyHostToDevice));
    for (int i = 0; i < n; ++i) array[i] = Quad{normal[3 * i], normal[3 * i + 1], normal[3 * i + 2], 0.};
    RW(cudaMemcpy(normals.resize(n), array.data(), n * sizeof(Quad), cudaMemcpyHostToDevice));
    RW(cudaMemcpy(colors.resize(n), rgb, n * sizeof(uchar3), cudaMemcpyHostToDevice));
}
void Cloud::project(Frame &frame, bool context) const {
    auto l = frame.lens;
    auto stream = frame.stream;
    auto *keys = frame.hits.resize(l.size());
    RW(cudaMemsetAsync(keys, 0xff, l.size() * sizeof(Key), stream));
    if (count) {
        Disc *jobs;
        auto queue = rays::reserve(frame, count, jobs);
        auto *lines = frame.directions.resize(l.w + l.h);
        directions<<<(std::max(l.w, l.h) + 255) / 256, 256, 0, stream>>>(l, lines);
        discs<<<(count + 255) / 256, Block, 0, stream>>>(l, xyzw.get(), normals.get(), count, jobs,
                                                         queue);
        rays::dispatch(frame, queue, Discs{jobs, lines, l.w, keys});
    }
    select_disc<<<(l.size() + Block - 1) / Block, Block, 0, stream>>>(l.size(), keys, colors.get(),
                                                                      frame.base, context);
    RW(cudaGetLastError());
}
} // namespace rw
