#pragma once
#include "vision.h"

namespace rw {
namespace rays {
// Projected coverage varies from sub-pixel marks to triangles covering
// millions of pixels. Splitting a bounded set of work queues by footprint
// removes the serial tail without approximating geometry or clipping large
// primitives. No queue can hold more than one entry per prepared primitive.
struct Box {
    int x, y, w, area;
};
struct Queue {
    int *counts;
    int capacity;
    __device__ void push(int index, int size) const {
        int group = size <= 128 ? 0 : size <= 2048 ? 1 : size <= 32768 ? 2 : 3;
        int at = atomicAdd(counts + group, 1);
        counts[4 + capacity * group + at] = index;
    }
};

template <int Warps, int Group, class Command> __global__ void trace(Queue queue, Command command) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int size = queue.counts[Group];
    int *order = queue.counts + 4 + queue.capacity * Group;
    int stride = (gridDim.x * blockDim.x) >> 5;
    int lane = threadIdx.x & 31;
    for (long long k = warp; k < static_cast<long long>(size) * Warps; k += stride) {
        const auto &job = command.jobs[order[k / Warps]];
        int start = (k % Warps) * 32 + lane;
        int area = job.box.area;
        for (int j = start; j < area; j += Warps * 32) {
            int row = j / job.box.w;
            command.hit(job, job.box.x + j - row * job.box.w, job.box.y + row);
        }
    }
}

template <class Job> Queue reserve(Frame &frame, int capacity, Job *&jobs) {
    require(capacity > 0 && capacity <= 128000000, "Invalid primitive queue size");
    jobs = reinterpret_cast<Job *>(frame.primitives.resize(sizeof(Job) * capacity));
    auto *bins = frame.bins.resize(4 + 4 * capacity);
    RW(cudaMemsetAsync(bins, 0, 4 * sizeof(int), frame.stream));
    return {bins, capacity};
}

template <class Command> void dispatch(Frame &frame, Queue queue, const Command &command) {
    auto s = frame.stream;
    trace<1, 0><<<1536, 128, 0, s>>>(queue, command);
    trace<8, 1><<<1536, 128, 0, s>>>(queue, command);
    trace<128, 2><<<1536, 128, 0, s>>>(queue, command);
    trace<2048, 3><<<1536, 128, 0, s>>>(queue, command);
    RW(cudaGetLastError());
}
} // namespace rays
} // namespace rw
