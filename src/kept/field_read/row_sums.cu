// The read's linear rows summed on the GPU (include/bolt/backend/read/cuda_row_sums.hpp).
// One thread a pixel: row_sum_pixel, the host's own function, compiled for the device (-fmad=false, so the
// span is rounded as the host rounds it; the field is summed in double). A block's per-thread ledgers are
// copied as they are into one buffer each (no host copy in between), with each thread's offsets; the pixel
// table says where each pixel's events are. Buffers grow and are kept between blocks. The caller runs this on a
// thread of its own while the CPU reads the next block.
#include "bolt/backend/read/cuda_row_sums.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <vector>

#include "bolt/backend/read/row_ledger.hpp"

namespace bolt::read_cuda {

    namespace {

        bool ok(cudaError_t e, const char* what) {
            if (e != cudaSuccess) {
                std::fprintf(stderr, "gpu read: %s: %s\n", what, cudaGetErrorString(e));
                return false;
            }
            return true;
        }

        // Each thread's start in the concatenated arrays.
        struct Offsets {
            std::int64_t first, event, item;
        };

        __global__ void rows_kernel(int pixels, const PixelRows* table, const Offsets* offsets,
                                    const std::int64_t* event_first, const float* event_scale,
                                    const std::uint32_t* item_index, const float* item_weight, const float* values,
                                    double* field, double* magnitude, float* span) {
            const int p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p < pixels) {
                const PixelRows r = table[p];
                const Offsets o = offsets[r.thread];
                row_sum_pixel(r.e0, r.e1, event_first + o.first, event_scale + o.event, item_index + o.item,
                              item_weight + 3 * o.item, values, field + 3 * p, magnitude + 3 * p, span + 3 * p);
            }
        }

        // A device buffer that grows.
        template <typename T>
        struct Buffer {
            T* ptr = nullptr;
            std::size_t size = 0;
            bool fit(std::size_t n, const char* what) {
                if (n <= size) {
                    return true;
                }
                if (ptr != nullptr) {
                    cudaFree(ptr);
                    ptr = nullptr;
                }
                size = 0;
                // Grow by a quarter more than asked, so that the next block seldom reallocates.
                const std::size_t want = n + n / 4 + 1;
                if (!ok(cudaMalloc(&ptr, want * sizeof(T)), what)) {
                    return false;
                }
                size = want;
                return true;
            }
            ~Buffer() {
                if (ptr != nullptr) {
                    cudaFree(ptr);
                }
            }
        };

        class CudaDevice final : public Device {
        public:
            ~CudaDevice() override {
                if (stream_ != nullptr) {
                    cudaStreamDestroy(stream_);
                }
            }

            bool upload(const float* values, std::int64_t count) {
                if (!ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream") ||
                    !values_.fit(static_cast<std::size_t>(3 * count), "values")) {
                    return false;
                }
                bytes += static_cast<double>(3 * count * sizeof(float));
                return ok(cudaMemcpy(values_.ptr, values, static_cast<std::size_t>(3 * count) * sizeof(float),
                                     cudaMemcpyHostToDevice),
                          "copy of the values");
            }

            bool sum(int pixels, const void* pixel_rows, int threads, const ThreadRows* rows, double* field,
                     double* magnitude, float* span) override {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<Offsets> offsets(static_cast<std::size_t>(threads));
                std::int64_t F = 0, E = 0, I = 0;
                for (int t = 0; t < threads; ++t) {
                    offsets[static_cast<std::size_t>(t)] = {F, E, I};
                    F += rows[t].events + 1;
                    E += rows[t].events;
                    I += rows[t].items;
                }
                const std::size_t P = static_cast<std::size_t>(pixels);
                if (!table_.fit(P, "pixels") || !offsets_.fit(static_cast<std::size_t>(threads), "offsets") ||
                    !event_first_.fit(static_cast<std::size_t>(F), "events") ||
                    !event_scale_.fit(static_cast<std::size_t>(E), "scales") ||
                    !item_index_.fit(static_cast<std::size_t>(I), "items") ||
                    !item_weight_.fit(static_cast<std::size_t>(3 * I), "weights") || !field_.fit(3 * P, "field") ||
                    !magnitude_.fit(3 * P, "magnitude") || !span_.fit(3 * P, "span")) {
                    return false;
                }
                bool good = true;
                const auto up = [&](void* to, const void* from, std::size_t n, const char* what) {
                    if (good && n > 0) {
                        bytes += static_cast<double>(n);
                        good = ok(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, stream_), what);
                    }
                };
                up(table_.ptr, pixel_rows, P * sizeof(PixelRows), "pixels");
                up(offsets_.ptr, offsets.data(), offsets.size() * sizeof(Offsets), "offsets");
                for (int t = 0; t < threads; ++t) {
                    const Offsets& o = offsets[static_cast<std::size_t>(t)];
                    const ThreadRows& r = rows[t];
                    up(event_first_.ptr + o.first, r.event_first, static_cast<std::size_t>(r.events + 1) * 8,
                       "events");
                    up(event_scale_.ptr + o.event, r.event_scale, static_cast<std::size_t>(r.events) * 4, "scales");
                    up(item_index_.ptr + o.item, r.item_index, static_cast<std::size_t>(r.items) * 4, "items");
                    up(item_weight_.ptr + 3 * o.item, r.item_weight, static_cast<std::size_t>(r.items) * 12,
                       "weights");
                }
                if (!good) {
                    return false;
                }
                const int block = 128;
                const int grid = (pixels + block - 1) / block;
                if (grid > 0) {
                    rows_kernel<<<grid, block, 0, stream_>>>(pixels, table_.ptr, offsets_.ptr, event_first_.ptr,
                                                             event_scale_.ptr, item_index_.ptr, item_weight_.ptr,
                                                             values_.ptr, field_.ptr, magnitude_.ptr, span_.ptr);
                    if (!ok(cudaGetLastError(), "launch")) {
                        return false;
                    }
                }
                if (!ok(cudaMemcpyAsync(field, field_.ptr, 3 * P * 8, cudaMemcpyDeviceToHost, stream_), "field") ||
                    !ok(cudaMemcpyAsync(magnitude, magnitude_.ptr, 3 * P * 8, cudaMemcpyDeviceToHost, stream_),
                        "magnitude") ||
                    !ok(cudaMemcpyAsync(span, span_.ptr, 3 * P * 4, cudaMemcpyDeviceToHost, stream_), "span") ||
                    !ok(cudaStreamSynchronize(stream_), "sum")) {
                    return false;
                }
                seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }

        private:
            cudaStream_t stream_ = nullptr;
            Buffer<float> values_, event_scale_, item_weight_, span_;
            Buffer<double> field_, magnitude_;
            Buffer<std::int64_t> event_first_;
            Buffer<PixelRows> table_;
            Buffer<Offsets> offsets_;
            Buffer<std::uint32_t> item_index_;
        };

    }  // namespace

    std::unique_ptr<Device> make_device(const float* values, std::int64_t count) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::fprintf(stderr, "gpu read: no CUDA device\n");
            return nullptr;
        }
        auto d = std::make_unique<CudaDevice>();
        if (!d->upload(values, count)) {
            return nullptr;
        }
        return d;
    }

}  // namespace bolt::read_cuda
