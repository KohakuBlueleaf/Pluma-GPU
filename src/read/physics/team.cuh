// The lanes that go through a list together: a thread alone (SoloTeam: one lane, every operation is the identity) or the 32 lanes of a warp (WarpTeam: the lanes
// of one warp, all of which call the function with the same arguments). A search written for a team takes the list SIZE places at a time and gives the same answer
// for either: the first place that qualifies, the least by an ordering with the lower place at a tie.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

    // The lowest lane of a non-zero mask.
    BCU_FN int first_lane(unsigned mask) {
#ifdef __CUDA_ARCH__
        return __ffs(static_cast<int>(mask)) - 1;
#else
        return __builtin_ctz(mask);
#endif
    }

    // The number of lanes in a mask, and its highest lane.
    BCU_FN int count_lanes(unsigned mask) {
#ifdef __CUDA_ARCH__
        return __popc(mask);
#else
        return __builtin_popcount(mask);
#endif
    }
    BCU_FN int last_lane(unsigned mask) {
#ifdef __CUDA_ARCH__
        return 31 - __clz(static_cast<int>(mask));
#else
        return 31 - __builtin_clz(mask);
#endif
    }

    struct SoloTeam {
        static constexpr int SIZE = 1;
        BCU_FN int lane() const { return 0; }
        // The lanes whose predicate holds (bit i: lane i).
        BCU_FN unsigned ballot(bool p) const { return p ? 1u : 0u; }
        // The value of lane `from`.
        BCU_FN int pick(int v, int) const { return v; }
        BCU_FN float largest(float v) const { return v; }
        BCU_FN float pick(float v, int) const { return v; }
        BCU_FN bool all(bool p) const { return p; }
        BCU_FN float smallest(float v) const { return v; }
        BCU_FN float3 sum(float3 v) const { return v; }
        // The least of the lanes' (differ, d, at) by that order (the same triple of every lane on return).
        BCU_FN void least(int*, float*, int*) const {}
    };

#ifdef __CUDACC__
    struct WarpTeam {
        static constexpr int SIZE = 32;
        __device__ __forceinline__ int lane() const { return static_cast<int>(threadIdx.x & 31u); }
        __device__ __forceinline__ unsigned ballot(bool p) const { return __ballot_sync(0xffffffffu, p); }
        __device__ __forceinline__ int pick(int v, int from) const { return __shfl_sync(0xffffffffu, v, from); }
        __device__ __forceinline__ float largest(float v) const {
            for (int o = 16; o > 0; o >>= 1) {
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
            }
            return v;
        }
        __device__ __forceinline__ float pick(float v, int from) const { return __shfl_sync(0xffffffffu, v, from); }
        __device__ __forceinline__ bool all(bool p) const { return __all_sync(0xffffffffu, p) != 0; }
        __device__ __forceinline__ float smallest(float v) const {
            for (int o = 16; o > 0; o >>= 1) {
                v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
            }
            return v;
        }
        __device__ __forceinline__ float3 sum(float3 v) const {
            for (int o = 16; o > 0; o >>= 1) {
                v.x += __shfl_xor_sync(0xffffffffu, v.x, o);
                v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
                v.z += __shfl_xor_sync(0xffffffffu, v.z, o);
            }
            return v;
        }
        __device__ __forceinline__ void least(int* differ, float* d, int* at) const {
            for (int o = 16; o > 0; o >>= 1) {
                const int od = __shfl_xor_sync(0xffffffffu, *differ, o);
                const float of = __shfl_xor_sync(0xffffffffu, *d, o);
                const int oa = __shfl_xor_sync(0xffffffffu, *at, o);
                if (od < *differ || (od == *differ && (of < *d || (of == *d && oa < *at)))) {
                    *differ = od;
                    *d = of;
                    *at = oa;
                }
            }
        }
    };
#endif

}  // namespace bcu
