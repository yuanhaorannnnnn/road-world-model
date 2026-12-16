#pragma once

#include "vision.h"

namespace rw {

// Geometry is immutable. The crop, projection and residuals belong to an
// exposure, never to the static object library.
struct Object {
    Buffer<float> points;
    Buffer<uchar4> colors;
    Buffer<float2> moments;
    int count = 0, texels = 0;
    Object(const float *source, int n, const uchar4 *atlas, const float2 *prior, int length);
};

struct SourcePlane {
    double optical[12];
    double score;
    int w, h, offset;
};
struct Skin {
    double camera[12];
    double bearing;
    int samples;
    SourcePlane source[3];
};

struct Appearance {
    int visible;
    bool skipped;
    double weight, peak;
};

class SkinRenderer {
    Buffer<double> distance, sorted;
    Buffer<unsigned> index, order, input, output;
    Buffer<uint8_t> memory, workspace;
    Buffer<unsigned long long> totals;

  public:
    Appearance paint(Frame &frame, int slot, int actor, const Object &field, const Skin &view);
};

} // namespace rw
