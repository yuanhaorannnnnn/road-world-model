#pragma once

#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rw {

inline void require(bool condition, const std::string &why) {
    if (!condition) throw std::runtime_error(why);
}
inline void checked(cudaError_t status, const char *op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + " - " + cudaGetErrorString(status));
}
inline void checked(nvjpegStatus_t status, const char *op) {
    if (status != NVJPEG_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op) + " - nvJPEG " + std::to_string(status));
}
#define RW(expr) ::rw::checked((expr), #expr)

template <class T> class Buffer {
  public:
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() {
        if (data_) cudaFree(data_);
    }

    T *resize(size_t count) {
        if (count > capacity_) {
            if (data_) RW(cudaFree(data_));
            data_ = nullptr;
            capacity_ = 0;
            RW(cudaMalloc(&data_, count * sizeof(T)));
            capacity_ = count;
        }
        return data_;
    }
    void copy(const T *input, size_t count, cudaStream_t stream) {
        if (count)
            RW(cudaMemcpyAsync(resize(count), input, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    T *get() const { return data_; }

  private:
    T *data_ = nullptr;
    size_t capacity_ = 0;
};

struct Lens {
    int w, h;
    double fx, fy, cx, cy;
    // Row-major calibrated transforms, world_from_camera and its inverse.
    double pose[16], view[16];
    __host__ __device__ int size() const { return w * h; }
};

struct Fields {
    uchar3 *rgb;
    float *depth;
    float *alpha;
    // x: provenance, y: donor mask, z: learned colour, w: interpolation.
    uchar4 *tags;
};

struct Output {
    uchar3 *rgb;
    float *depth;
    int *ids;
};

struct Actor {
    int id;
    float paint[3];
    float eye[3], rays[9], ground, span_x, span_y;
};

struct Visible {
    int count, min_x, min_y, max_x, max_y;
};
struct Counts {
    unsigned int finite, projected, sky, contact, context, parallax;
    unsigned int filled, learned_missing, weight;
};

class Frame {
  public:
    Frame();
    ~Frame();
    Frame(const Frame &) = delete;
    Frame &operator=(const Frame &) = delete;
    void start(const Lens &calibration);
    void geometry(const float4 *data, bool colour_only);
    void composite(const float4 *surface, const std::vector<Actor> &actors);
    void encode();
    void sync() const { RW(cudaStreamSynchronize(stream)); }
    void count();
    void gaussian(const float *pixels, const float *alpha, const float *depth, const float *cube,
                  int side, bool learned, int channels, const double *sky_pose);
    void copy(const uchar3 *rgb, const float *depth, const float *alpha);
    cudaStream_t stream{};
    Lens lens{};
    Fields base{};
    Output output{};
    Counts stats{};
    std::vector<Visible> bounds;
    std::vector<unsigned char> jpeg;
    size_t length = 0;
    Buffer<unsigned long long> hits;
    Buffer<double> directions;
    Buffer<int> bins;
    Buffer<uint8_t> primitives;
    Buffer<unsigned long long> transport;
    Buffer<unsigned> contributors;
    Buffer<short> horizontal, vertical;
    Buffer<float4> pyramid;
    Buffer<uchar3> colors;
    Buffer<float> depths, coverage;
    Buffer<uchar4> tags;

  private:
    Buffer<uchar3> composed;
    Buffer<int> ids;
    Buffer<float> visible;
    Buffer<Counts> counters;
    Buffer<Visible> rectangles;
    Buffer<Actor> scene;
    Buffer<float4> illumination;
    nvjpegHandle_t codec{};
    nvjpegEncoderState_t state{};
    nvjpegEncoderParams_t settings{};
};

// Disc positions and unit normals are in the immutable road frame.
struct alignas(16) Quad {
    double x, y, z, w;
};
class Cloud {
  public:
    void load(const double *xyz, const double *normal, const double *radius, const uchar3 *rgb, int n);
    void project(Frame &frame, bool context = false) const;

  private:
    Buffer<Quad> xyzw, normals;
    Buffer<uchar3> colors;
    int count = 0;
};

class Contact {
  public:
    Contact(const double3 *vertices, int n, const int3 *triangles, int m);
    void project(Frame &frame) const;

  private:
    Buffer<double3> xyz;
    Buffer<int3> indices;
    int count = 0;
};

struct View {
    const uchar3 *rgb;
    const uint8_t *layers;
    const float *depth;
    const uchar4 *planes;
    double forward[12], backward[12];
    double weight, scale;
};
struct Selection {
    int w, h, count, base;
    View views[8];
    double inverse_z[64];
    double fixed_scale;
};
void project(Frame &frame, const Selection &input, bool parallax);

class Donor {
    Buffer<uchar3> rgb;
    Buffer<uint8_t> categories;
    Buffer<float> depth;
    Buffer<uchar4> planes;
    int w_ = 0, h_ = 0;

  public:
    Donor(const uchar3 *pixels, const uint8_t *layers, const float *z, const uchar4 *extra, int w, int h);
    View select(int w, int h) const;
};
} // namespace rw
