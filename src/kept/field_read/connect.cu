#include <cuda_runtime.h>

#include <cstdio>

#include "connect_sum.cuh"
#include "connect_visibility.cuh"

namespace bolt::read_connect {

    namespace {
        __global__ void connections(SceneView scene, const Job* jobs, const Ray* rays, const Value* values, Result* out,
                                    unsigned char* flags, std::size_t size) {
            const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < size) {
                out[i] = evaluate(jobs[i], rays, values, Visibility{scene}, flags);
            }
        }

        bool ok(cudaError_t status, const char* op) {
            if (status != cudaSuccess) {
                std::fprintf(stderr, "GPU_READ connect CUDA error at %s: %s\n", op, cudaGetErrorString(status));
                return false;
            }
            return true;
        }

        template <class T> struct Buffer {
            T* data = nullptr;
            std::size_t capacity = 0;
            ~Buffer() {
                if (data)
                    cudaFree(data);
            }
            bool fit(std::size_t n) {
                if (n <= capacity) {
                    return true;
                }
                if (data) {
                    cudaFree(data);
                    data = nullptr;
                }
                capacity = 0;
                if (!ok(cudaMalloc(&data, n * sizeof(T)), "allocate")) {
                    return false;
                }
                capacity = n;
                return true;
            }
        };

        struct CudaDevice final : Device {
            Buffer<kept_gpu::Bundle> bundles;
            Buffer<int> listed, members, in_face;
            Buffer<kept_gpu::Cell> cells;
            Buffer<kept_gpu::Face> faces;
            Buffer<Vec2> polygons;
            Buffer<TracePiece> pieces;
            Buffer<TraceNode> nodes;
            Buffer<CellLimits> limits;
            Buffer<Job> jobs;
            Buffer<Ray> rays;
            Buffer<Value> values;
            Buffer<Result> results;
            Buffer<unsigned char> flags;
            SceneView view{};
            cudaStream_t stream = nullptr;

            ~CudaDevice() override {
                if (stream) {
                    cudaStreamSynchronize(stream);
                    cudaStreamDestroy(stream);
                }
            }

            template <class T> bool send(Buffer<T>& b, const std::vector<T>& v) {
                const auto n = v.size() * sizeof(T);
                bytes += n;
                return v.empty() ||
                       (b.fit(v.size()) &&
                        ok(cudaMemcpyAsync(b.data, v.data(), n, cudaMemcpyHostToDevice, stream), "upload"));
            }

            bool init(const Scene& scene) {
                const auto& s = scene.storage;
                if (!ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream") ||
                    !send(bundles, s.bundles) || !send(listed, s.listed) || !send(cells, s.cells) ||
                    !send(faces, s.faces) || !send(polygons, s.polygons) || !send(pieces, s.pieces) ||
                    !send(nodes, s.nodes) || !send(members, s.members) || !send(in_face, s.in_face) ||
                    !send(limits, scene.limits)) {
                    return false;
                }
                view = {{bundles.data, listed.data, cells.data, faces.data, polygons.data, pieces.data, nodes.data,
                         members.data, in_face.data, 0},
                        limits.data,
                        static_cast<int>(s.cells.size())};
                return ok(cudaStreamSynchronize(stream), "upload geometry");
            }

            bool run(Records& r, unsigned char* check) override {
                const auto n = r.jobs.size();
                if (!send(jobs, r.jobs) || !send(rays, r.rays) || !send(values, r.values) || !results.fit(n) ||
                    (check && !flags.fit(r.rays.size()))) {
                    return false;
                }
                constexpr unsigned int threads = 128;
                connections<<<(n + threads - 1) / threads, threads, 0, stream>>>(
                    view, jobs.data, rays.data, values.data, results.data, check ? flags.data : nullptr, n);
                const auto size = n * sizeof(Result);
                bytes += size + (check ? r.rays.size() : 0);
                return ok(cudaGetLastError(), "launch") &&
                       ok(cudaMemcpyAsync(r.results.data(), results.data, size, cudaMemcpyDeviceToHost, stream),
                          "results") &&
                       (!check || ok(cudaMemcpyAsync(check, flags.data, r.rays.size(), cudaMemcpyDeviceToHost, stream),
                                     "visibility flags")) &&
                       ok(cudaStreamSynchronize(stream), "finish");
            }
        };
    }  // namespace

    std::unique_ptr<Device> upload(const Scene& scene) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || !count) {
            return nullptr;
        }
        auto device = std::make_unique<CudaDevice>();
        if (!device->init(scene)) {
            return nullptr;
        }
        return device;
    }
}  // namespace bolt::read_connect
