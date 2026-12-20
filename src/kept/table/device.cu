#include "device.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>

namespace bolt::assembly_gpu {
    namespace {
        void check(cudaError_t status) {
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("GPU assembly: ") + cudaGetErrorString(status));
        }

        template <class T> struct Buffer {
            T* data = nullptr;
            std::size_t capacity = 0;
            ~Buffer() { cudaFree(data); }
            void reserve(std::size_t n) {
                if (n <= capacity)
                    return;
                check(cudaFree(data));
                data = nullptr;
                check(cudaMalloc(&data, n * sizeof(T)));
                capacity = n;
            }
            void upload(const std::vector<T>& src) {
                if (src.empty())
                    return;
                reserve(src.size());
                check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
            }
        };
        struct Worker {
            cudaStream_t stream = nullptr;
            Buffer<Projection> projections;
            Buffer<Query> queries;
            Buffer<Result> results;
            Worker() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
            ~Worker() { cudaStreamDestroy(stream); }
        };
        __global__ void overlaps(Geometry geometry, const Projection* projections, const Query* queries,
                                 Result* results, std::size_t count) {
            for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
                const Query q = queries[i];
                results[i] = evaluate(geometry, projections[q.projection], q.piece);
            }
        }
    }  // namespace

    struct Device {
        Buffer<Piece> pieces;
        Buffer<std::size_t> polygons;
        Buffer<Point> vertices;
        std::unique_ptr<Worker[]> workers;
        int ordinal;
    };

    Device* upload(const std::vector<Piece>& pieces, const std::vector<std::size_t>& polygons,
                   const std::vector<Point>& vertices, int workers) {
        auto d = std::make_unique<Device>();
        check(cudaGetDevice(&d->ordinal));
        d->workers = std::make_unique<Worker[]>(workers);
        d->pieces.upload(pieces);
        d->polygons.upload(polygons);
        d->vertices.upload(vertices);
        check(cudaStreamSynchronize(nullptr));
        return d.release();
    }

    void release(Device* device) {
        delete device;
    }

    void run(Device* d, int worker, const std::vector<Projection>& projections, const std::vector<Query>& queries,
             Result* results) {
        if (queries.empty())
            return;
        check(cudaSetDevice(d->ordinal));
        Worker& w = d->workers[worker];
        const auto n = queries.size();
        w.projections.reserve(std::max<std::size_t>(projections.size(), 512));
        w.queries.reserve(std::max<std::size_t>(n, 4096));
        w.results.reserve(std::max<std::size_t>(n, 4096));
        check(cudaMemcpyAsync(w.projections.data, projections.data(), projections.size() * sizeof(Projection),
                              cudaMemcpyHostToDevice, w.stream));
        check(cudaMemcpyAsync(w.queries.data, queries.data(), n * sizeof(Query), cudaMemcpyHostToDevice, w.stream));
        const Geometry geometry{d->pieces.data, d->polygons.data, d->vertices.data};
        const int blocks = static_cast<int>(std::min<std::size_t>(65535, (n + 127) / 128));
        overlaps<<<blocks, 128, 0, w.stream>>>(geometry, w.projections.data, w.queries.data, w.results.data, n);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(results, w.results.data, n * sizeof(Result), cudaMemcpyDeviceToHost, w.stream));
        check(cudaStreamSynchronize(w.stream));
    }
}  // namespace bolt::assembly_gpu
