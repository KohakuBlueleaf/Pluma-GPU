#pragma once
// One pass of the kept relation by the device sweep (sweep.cuh), written into
// the resident walk's output buffers: per-origin results, rows sorted by tag
// within each origin, events and stops, as the resident fold leaves them.
#include "continuation.cuh"
#include "device_survey.hpp"
#include <cuda_runtime.h>
#include <memory>

namespace bolt::resident::sweep {
    struct PassOut {
        int rows = 0, events = 0, stops = 0, rounds = 0, peak = 0, triples = 0, overflow = 0;
        int active_count = 0;
        int fat_rounds = 0, thin_rounds = 0;
        double loop_ms = 0, fold_ms = 0, fat_ms = 0, thin_ms = 0;
    };
    bool requested();
    // The constant state of the kernels, written before the first pass (the preparation of the scope calls it).
    void prepare();
    struct Prefix;
    struct PrivateRoot {
        Packet packet;
        int expected;
    };
    std::shared_ptr<Prefix> direct_roots(const PrivateRoot*, const int* count, int public_count, int public_tasks,
                                         cudaEvent_t ready);
    void on_roots(Prefix&, std::function<void()>, cudaStream_t, cudaEvent_t);
    void attach(Prefix&, const PrivateRoot*, int, std::shared_ptr<SourcePipeline>);
    int root_grid(bool fog, int n);
    std::shared_ptr<Prefix> start(const View&, Lane*, int, int, const int*, cudaMemPool_t);
    // active, results, rows, events and stops are device arrays; pool may be null.
    using Resume = std::function<void(EventBatch&)>;
    PassOut run_pass(const View& v, Lane* lanes, int lane_count, int n, const int* active, Result* results, Entry* rows,
                     int nr, Event* events, int ne, Stop* stops, int cap, cudaMemPool_t pool, bool profile,
                     const Resume& resume, DeviceSurvey survey, std::shared_ptr<Prefix> prefix);
}  // namespace bolt::resident::sweep
