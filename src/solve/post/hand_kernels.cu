#include "hand_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "hand_rules.hpp"

namespace bolt::hand {

    namespace {

        void check(cudaError_t status, const char* what) {
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("hand: ") + what + ": " + cudaGetErrorString(status));
            }
        }

        // One thread a row; the products and the adds are rounded separately, in the CSR's order.
        __global__ void gather_rows(int first, int unknowns, const int* start, const int* index, const float* rgb,
                                    const float* x, float* y) {
            for (int row = first + blockIdx.x * blockDim.x + threadIdx.x; row < unknowns;
                 row += gridDim.x * blockDim.x) {
                if (!is_private_row(row, first)) {
                    continue;
                }
                float sx = 0, sy = 0, sz = 0;
                for (int k = start[row]; k < start[row + 1]; ++k) {
                    const float* w = rgb + 3 * static_cast<long long>(k);
                    const float* v = x + 3 * static_cast<long long>(index[k]);
                    sx = __fadd_rn(sx, __fmul_rn(w[0], v[0]));
                    sy = __fadd_rn(sy, __fmul_rn(w[1], v[1]));
                    sz = __fadd_rn(sz, __fmul_rn(w[2], v[2]));
                }
                float* out = y + 3 * static_cast<long long>(row - first);
                out[0] = __fadd_rn(0.f, sx);
                out[1] = __fadd_rn(0.f, sy);
                out[2] = __fadd_rn(0.f, sz);
            }
        }

        // One thread a source: the sum of its crossing weights (in the CSR's order) times its value, the channel mean;
        // summed by the block.
        __global__ void crossing_rows(int unknowns, const int* start, const float* rgb, const float* x,
                                      float* partial) {
            __shared__ float sum[256];
            float mine = 0.f;
            const int row = blockIdx.x * blockDim.x + threadIdx.x;
            if (row < unknowns) {
                float wx = 0.f, wy = 0.f, wz = 0.f;
                for (int k = start[row]; k < start[row + 1]; ++k) {
                    const float* w = rgb + 3 * static_cast<long long>(k);
                    wx = __fadd_rn(wx, w[0]);
                    wy = __fadd_rn(wy, w[1]);
                    wz = __fadd_rn(wz, w[2]);
                }
                const float* v = x + 3 * static_cast<long long>(row);
                mine =
                    __fdiv_rn(__fadd_rn(__fadd_rn(__fmul_rn(wx, v[0]), __fmul_rn(wy, v[1])), __fmul_rn(wz, v[2])), 3.f);
            }
            sum[threadIdx.x] = mine;
            __syncthreads();
            for (int step = 128; step > 0; step >>= 1) {
                if (threadIdx.x < step) {
                    sum[threadIdx.x] = __fadd_rn(sum[threadIdx.x], sum[threadIdx.x + step]);
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                partial[blockIdx.x] = sum[0];
            }
        }

    }  // namespace

    struct DeviceGather::Impl {
        float *x = nullptr, *y = nullptr;
        size_t x_bytes = 0, y_bytes = 0;
        cudaStream_t stream = nullptr;
        int device = -1;
        ~Impl() {
            if (x) {
                cudaFree(x);
            }
            if (y) {
                cudaFree(y);
            }
            if (stream) {
                cudaStreamDestroy(stream);
            }
        }
    };

    DeviceGather::DeviceGather() : impl_(new Impl) {
    }
    DeviceGather::~DeviceGather() {
        delete impl_;
    }

    bool DeviceGather::crossings(const DeviceRelation::Csr& csr, int device, int unknowns, const float* x_host,
                                 float& total) {
        if (!csr.start || !csr.rgb || unknowns <= 0) {
            return false;
        }
        Impl& s = *impl_;
        check(cudaSetDevice(device), "device");
        if (!s.stream) {
            check(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "stream");
        }
        const size_t xb = 3 * sizeof(float) * static_cast<size_t>(unknowns);
        if (xb > s.x_bytes) {
            if (s.x) {
                cudaFree(s.x);
            }
            check(cudaMalloc(&s.x, xb), "input");
            s.x_bytes = xb;
        }
        const int blocks = (unknowns + 255) / 256;
        float* partial = nullptr;
        check(cudaMalloc(&partial, sizeof(float) * blocks), "partial sums");
        std::vector<float> host(static_cast<size_t>(blocks));
        check(cudaMemcpyAsync(s.x, x_host, xb, cudaMemcpyHostToDevice, s.stream), "upload");
        crossing_rows<<<blocks, 256, 0, s.stream>>>(unknowns, csr.start, csr.rgb, s.x, partial);
        check(cudaGetLastError(), "crossings launch");
        check(cudaMemcpyAsync(host.data(), partial, sizeof(float) * blocks, cudaMemcpyDeviceToHost, s.stream),
              "download");
        check(cudaStreamSynchronize(s.stream), "crossings");
        cudaFree(partial);
        float sum = 0.f;
        for (const float v : host) {
            sum += v;
        }
        total = sum;
        return true;
    }

    bool DeviceGather::product(const DeviceRelation::Csr& csr, int device, int unknowns, int first, const float* x_host,
                               float* rows_out) {
        if (!csr.start || !csr.index || !csr.rgb || unknowns <= first) {
            return false;
        }
        Impl& s = *impl_;
        check(cudaSetDevice(device), "device");
        if (!s.stream) {
            check(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "stream");
        }
        const size_t xb = 3 * sizeof(float) * static_cast<size_t>(unknowns);
        const size_t yb = 3 * sizeof(float) * static_cast<size_t>(unknowns - first);
        if (xb > s.x_bytes) {
            if (s.x) {
                cudaFree(s.x);
            }
            check(cudaMalloc(&s.x, xb), "input");
            s.x_bytes = xb;
        }
        if (yb > s.y_bytes) {
            if (s.y) {
                cudaFree(s.y);
            }
            check(cudaMalloc(&s.y, yb), "rows");
            s.y_bytes = yb;
        }
        cudaEvent_t a, b;
        check(cudaEventCreate(&a), "event");
        check(cudaEventCreate(&b), "event");
        check(cudaMemcpyAsync(s.x, x_host, xb, cudaMemcpyHostToDevice, s.stream), "upload");
        check(cudaEventRecord(a, s.stream), "event");
        const int blocks = static_cast<int>(std::min<long long>(65535, (unknowns - first + 255) / 256));
        gather_rows<<<blocks, 256, 0, s.stream>>>(first, unknowns, csr.start, csr.index, csr.rgb, s.x, s.y);
        check(cudaGetLastError(), "gather launch");
        check(cudaEventRecord(b, s.stream), "event");
        check(cudaMemcpyAsync(rows_out, s.y, yb, cudaMemcpyDeviceToHost, s.stream), "download");
        check(cudaStreamSynchronize(s.stream), "gather");
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        kernel_ms = ms;
        bytes = static_cast<float>(xb + yb);
        return true;
    }

}  // namespace bolt::hand
