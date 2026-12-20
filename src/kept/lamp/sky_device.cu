// The sky's means by key on the card: one thread a key takes the 32 x 32 directions of its square in the host's order and sums the radiance
// of the sky's functions over them (lay_sky of lamp_side.cpp does the same on the host), with the host's own expressions in single
// precision and no contraction. A constant sky is summed to the bit; a table is looked up by the card's acosf and atan2f, which may decide a
// pixel on its boundary otherwise than the host's library does (probe: LAMP_DEVICE_SKY_CHECK counts the keys that differ).
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>

#include "sky_device.hpp"

namespace bolt::lamp_device {

    namespace {
        constexpr int LATTICE = 32;
        constexpr float PI = 3.14159265358979323846f;

        struct Env {
            int kind, width, height;
            float r, g, b;
            std::size_t offset;
        };

        __device__ int interval_of(float t, int n) {
            const int k = static_cast<int>(floorf(t * static_cast<float>(n)));
            return k < 0 ? 0 : (k > n - 1 ? n - 1 : k);
        }

        // EnvironmentMap::radiance on the card.
        __device__ void lookup(const Env& e, const float* pixels, float dx, float dy, float dz, float* out) {
            if (e.kind == 0) {
                out[0] = e.r;
                out[1] = e.g;
                out[2] = e.b;
                return;
            }
            const float cy = fminf(fmaxf(dy, -1.0f), 1.0f);
            const float theta = acosf(cy);
            float phi = atan2f(dz, dx);
            if (phi < 0.0f) {
                phi += 2.0f * PI;
            }
            const int j = interval_of(theta / PI, e.height);
            const int i = interval_of(phi / (2.0f * PI), e.width);
            const float* p = pixels + 3 * (e.offset + static_cast<std::size_t>(j) * e.width + i);
            out[0] = p[0];
            out[1] = p[1];
            out[2] = p[2];
        }

        __global__ void means(const SkyKeyIn* keys, int count, const Env* envs, const SkyFunctionIn* functions,
                              int function_count, const float* pixels, float* out) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= count) {
                return;
            }
            const SkyKeyIn key = keys[k];
            float mr = 0.0f, mg = 0.0f, mb = 0.0f;
            for (int j = 0; j < LATTICE; ++j) {
                for (int i = 0; i < LATTICE; ++i) {
                    // u as the host writes it, then face_square_direction(frame, u, true).
                    const float ux =
                        (static_cast<float>(key.rev % key.K) + (static_cast<float>(i) + 0.5f) / static_cast<float>(LATTICE)) /
                        static_cast<float>(key.K);
                    const float uy =
                        (static_cast<float>(key.rev / key.K) + (static_cast<float>(j) + 0.5f) / static_cast<float>(LATTICE)) /
                        static_cast<float>(key.K);
                    const float a = 2.0f * ux - 1.0f, b = 2.0f * uy - 1.0f;
                    float dx0 = 0.0f, dy0 = 0.0f;
                    if (!(a == 0.0f && b == 0.0f)) {
                        float r, phi;
                        if (fabsf(a) > fabsf(b)) {
                            r = a;
                            phi = (PI / 4.0f) * (b / a);
                        } else {
                            r = b;
                            phi = PI / 2.0f - (PI / 4.0f) * (a / b);
                        }
                        dx0 = r * cosf(phi);
                        dy0 = r * sinf(phi);
                    }
                    const float z = sqrtf(fmaxf(0.0f, 1.0f - dx0 * dx0 - dy0 * dy0));
                    const float dx = (dx0 * key.t1[0] + dy0 * key.t2[0]) + z * key.m[0];
                    const float dy = (dx0 * key.t1[1] + dy0 * key.t2[1]) + z * key.m[1];
                    const float dz = (dx0 * key.t1[2] + dy0 * key.t2[2]) + z * key.m[2];
                    for (int f = 0; f < function_count; ++f) {
                        float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                        for (std::size_t e = functions[f].first; e < functions[f].first + functions[f].count; ++e) {
                            float v[3];
                            lookup(envs[e], pixels, dx, dy, dz, v);
                            sr = sr + v[0];
                            sg = sg + v[1];
                            sb = sb + v[2];
                        }
                        mr = mr + sr;
                        mg = mg + sg;
                        mb = mb + sb;
                    }
                }
            }
            const float weight = 1.0f / static_cast<float>(LATTICE * LATTICE);
            out[3 * k] = weight * mr;
            out[3 * k + 1] = weight * mg;
            out[3 * k + 2] = weight * mb;
        }

        bool ok(cudaError_t e, std::string* why) {
            if (e != cudaSuccess) {
                *why = std::string("sky: ") + cudaGetErrorString(e);
                cudaGetLastError();
                return false;
            }
            return true;
        }
    }  // namespace

    bool sky_means_device(const SkyJob& job, std::size_t budget, std::vector<float>* result, std::string* why) {
        const std::size_t bytes =
            job.pixels.size() * 4 + job.keys.size() * (sizeof(SkyKeyIn) + 12) + job.envs.size() * sizeof(Env);
        if (bytes > budget / 2) {
            *why = "the sky's tables and keys (" + std::to_string(bytes >> 20) + " MB) exceed half the budget";
            return false;
        }
        const int n = static_cast<int>(job.keys.size());
        std::vector<Env> envs(job.envs.size());
        for (std::size_t e = 0; e < envs.size(); ++e) {
            envs[e] = {job.envs[e].kind,        job.envs[e].width,       job.envs[e].height,      job.envs[e].radiance[0],
                       job.envs[e].radiance[1], job.envs[e].radiance[2], job.envs[e].pixel_offset};
        }
        SkyKeyIn* d_keys = nullptr;
        Env* d_envs = nullptr;
        SkyFunctionIn* d_functions = nullptr;
        float *d_pixels = nullptr, *d_out = nullptr;
        bool good = true;
        const auto reserve = [&](void** p, std::size_t size) { return good = good && ok(cudaMalloc(p, size ? size : 4), why); };
        reserve(reinterpret_cast<void**>(&d_keys), job.keys.size() * sizeof(SkyKeyIn));
        reserve(reinterpret_cast<void**>(&d_envs), envs.size() * sizeof(Env));
        reserve(reinterpret_cast<void**>(&d_functions), job.functions.size() * sizeof(SkyFunctionIn));
        reserve(reinterpret_cast<void**>(&d_pixels), job.pixels.size() * 4);
        reserve(reinterpret_cast<void**>(&d_out), static_cast<std::size_t>(n) * 12);
        if (good) {
            good = ok(cudaMemcpy(d_keys, job.keys.data(), job.keys.size() * sizeof(SkyKeyIn), cudaMemcpyHostToDevice), why) &&
                   ok(cudaMemcpy(d_envs, envs.data(), envs.size() * sizeof(Env), cudaMemcpyHostToDevice), why) &&
                   ok(cudaMemcpy(d_functions, job.functions.data(), job.functions.size() * sizeof(SkyFunctionIn),
                                 cudaMemcpyHostToDevice),
                      why) &&
                   ok(cudaMemcpy(d_pixels, job.pixels.data(), job.pixels.size() * 4, cudaMemcpyHostToDevice), why);
        }
        if (good) {
            means<<<(n + 63) / 64, 64>>>(d_keys, n, d_envs, d_functions, static_cast<int>(job.functions.size()), d_pixels, d_out);
            good = ok(cudaGetLastError(), why);
        }
        if (good) {
            result->assign(static_cast<std::size_t>(n) * 3, 0.0f);
            good = ok(cudaMemcpy(result->data(), d_out, static_cast<std::size_t>(n) * 12, cudaMemcpyDeviceToHost), why);
        }
        cudaFree(d_keys);
        cudaFree(d_envs);
        cudaFree(d_functions);
        cudaFree(d_pixels);
        cudaFree(d_out);
        return good;
    }

}  // namespace bolt::lamp_device
