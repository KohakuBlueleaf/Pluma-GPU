// Vectors, the keyed numbers and the small functions every stage shares. Compiles for the host and the device.
#pragma once
#include <cmath>
#include <cstdint>

#include <cuda_runtime.h>

#ifdef __CUDACC__
#define BCU_FN __host__ __device__ __forceinline__
#else
#define BCU_FN inline
#endif

namespace bcu {

    constexpr float INF = __builtin_huge_valf();
    constexpr float EPSILON = 1.1920929e-7f;  // the single precision unit of rounding, 2^-23
    // The key of a step along a line (backend/read/reader.cpp KEY_STEP).
    constexpr std::uint64_t KEY_STEP = 0x51ed2701f3a5c2b7ULL;

    // The cosine and sine of pi a, and of an angle. On the device the argument is reduced by the function itself: the library's cosf and sinf keep a slow path for large arguments that
    // holds a wider arithmetic than single (the programs' PTX is checked for it, tools/check_precision.py).
    BCU_FN void cos_sin_pi(float a, float* c, float* s) {
#ifdef __CUDA_ARCH__
        sincospif(a, s, c);
#else
        *c = cosf(3.14159265358979323846f * a);
        *s = sinf(3.14159265358979323846f * a);
#endif
    }
    BCU_FN void cos_sin(float angle, float* c, float* s) {
#ifdef __CUDA_ARCH__
        sincospif(angle * 0.31830988618379067154f, s, c);
#else
        *c = cosf(angle);
        *s = sinf(angle);
#endif
    }
    BCU_FN float cos_of(float angle) {
        float c, s;
        cos_sin(angle, &c, &s);
        return c;
    }
    BCU_FN float sin_of(float angle) {
        float c, s;
        cos_sin(angle, &c, &s);
        return s;
    }

    BCU_FN float3 make3(float x, float y, float z) { return make_float3(x, y, z); }
    BCU_FN float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
    BCU_FN float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
    BCU_FN float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
    BCU_FN float3 operator*(float s, float3 a) { return make_float3(s * a.x, s * a.y, s * a.z); }
    BCU_FN float3 operator*(float3 a, float s) { return make_float3(s * a.x, s * a.y, s * a.z); }
    BCU_FN float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    BCU_FN float3 cross(float3 a, float3 b) {
        return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
    }
    BCU_FN float length(float3 a) { return sqrtf(dot(a, a)); }
    BCU_FN float3 normalize(float3 a) { return (1.0f / length(a)) * a; }
    BCU_FN float component(float3 a, int k) { return k == 0 ? a.x : (k == 1 ? a.y : a.z); }
    BCU_FN float3 lower(float3 a, float3 b) { return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
    BCU_FN float3 upper(float3 a, float3 b) { return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
    BCU_FN float2 make2(float x, float y) { return make_float2(x, y); }
    BCU_FN float2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
    BCU_FN float cross(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }

    // The bijective 64-bit mix of core/keyed.hpp (the finaliser of splitmix64).
    BCU_FN std::uint64_t mix64(std::uint64_t z) {
        z += 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // The keyed rank of a cell among those that hold one point of a line: lower wins (backend/carry/carrier.cpp).
    BCU_FN std::uint64_t keyed_rank(std::uint64_t key, int cell) {
        return mix64(key ^ mix64(static_cast<std::uint64_t>(cell) + 1));
    }

}  // namespace bcu
