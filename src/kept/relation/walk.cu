#include <cuda_runtime.h>
#include <algorithm>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>

#include "walk.cuh"

namespace bolt::kept_gpu {
    namespace {
        void check(cudaError_t err, const char* where) {
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("GPU_KEPT ") + where + " " + cudaGetErrorString(err));
        }
        constexpr int CAPACITY = 65536;

        __global__ void follow(Geometry geometry, const Query* input, Hit* output, int size) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < size)
                output[i] = walk(geometry, input[i]);
        }
    }  // namespace

    // Shared by the pass's OpenMP workers. One bounded transfer buffer and one stream.
    struct Device {
        std::mutex mutex;
        std::vector<void*> allocations;
        Geometry geometry{};
        Query* queries = nullptr;
        Hit* hits = nullptr;
        cudaStream_t stream = nullptr;

        ~Device() {
            if (stream)
                cudaStreamDestroy(stream);
            for (void* p : allocations)
                cudaFree(p);
        }

        template <typename T> T* allocate(std::size_t n) {
            allocations.push_back(nullptr);
            check(cudaMalloc(&allocations.back(), n * sizeof(T)), "allocate");
            return static_cast<T*>(allocations.back());
        }
        template <typename T> const T* copy(const std::vector<T>& from) {
            if (from.empty())
                return nullptr;
            auto* p = allocate<T>(from.size());
            check(cudaMemcpyAsync(p, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, stream), "upload");
            return p;
        }
    };

    Geometry device_geometry(const Device* d) { return d->geometry; }

    // Query scratch is owned here. The channel binding owns the view.
    Device* borrow_channels(Geometry view) {
        auto d = std::make_unique<Device>();
        d->geometry = view;
        check(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking), "channel stream");
        d->queries = d->allocate<Query>(CAPACITY);
        d->hits = d->allocate<Hit>(CAPACITY);
        return d.release();
    }

    Device* upload(const Storage& s) {
        auto d = std::make_unique<Device>();
        check(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking), "stream");
        d->geometry = {d->copy(s.bundles),  d->copy(s.listed), d->copy(s.cells), d->copy(s.faces),
                       d->copy(s.polygons), d->copy(s.pieces), d->copy(s.nodes), d->copy(s.members),
                       d->copy(s.in_face),  s.channel_pad};
        d->queries = d->allocate<Query>(CAPACITY);
        d->hits = d->allocate<Hit>(CAPACITY);
        check(cudaStreamSynchronize(d->stream), "finish upload");
        return d.release();
    }

    void release(Device* d) {
        delete d;
    }

    void trace(Device* d, const Query* input, Hit* output, int size) {
        const std::lock_guard<std::mutex> lock(d->mutex);
        while (size > 0) {
            const int n = std::min(size, CAPACITY);
            check(cudaMemcpyAsync(d->queries, input, n * sizeof(Query), cudaMemcpyHostToDevice, d->stream), "input");
            follow<<<(n + 127) / 128, 128, 0, d->stream>>>(d->geometry, d->queries, d->hits, n);
            check(cudaGetLastError(), "follow");
            check(cudaMemcpyAsync(output, d->hits, n * sizeof(Hit), cudaMemcpyDeviceToHost, d->stream), "output");
            check(cudaStreamSynchronize(d->stream), "finish batch");
            input += n;
            output += n;
            size -= n;
        }
    }
}  // namespace bolt::kept_gpu
