// An event's surface written to and read from the arrays of the prepared queues (Directional): the law's frame, the front frame, the
// direction, the point, the base colour with the metallic factor, the roughness, the handle's word and the flags.
#pragma once
#include "src/read/physics/event.cuh"
#include "src/read/physics/lines.cuh"

namespace bcu {

    BCU_FN float4 pack4(float3 v, float w = 0.0f) { return make_float4(v.x, v.y, v.z, w); }
    BCU_FN float3 unpack3(float4 v) { return make3(v.x, v.y, v.z); }

    BCU_FN void store_surface(const Directional& out, int i, const MetSurface& m) {
        out.law_t1[i] = pack4(m.law.t1, m.coat.factor);
        out.law_t2[i] = pack4(m.law.t2, m.coat.roughness);
        out.law_m[i] = pack4(m.law.m);
        out.front_t1[i] = pack4(m.front.t1);
        out.front_t2[i] = pack4(m.front.t2);
        out.front_m[i] = pack4(m.front.m);
        out.along[i] = pack4(m.along);
        out.point[i] = pack4(m.point, m.cover);
        out.base[i] = pack4(m.base, m.metallic);
        out.roughness[i] = m.roughness;
        out.word[i] = m.word;
        out.flags[i] = (m.back ? 1 : 0) | (m.shaded ? 2 : 0) | (m.lambert ? 4 : 0) | (m.material << 8);
    }

    BCU_FN MetSurface load_surface(const SceneView& s, const Directional& d, int i) {
        MetSurface m{};
        m.law = Frame{unpack3(d.law_t1[i]), unpack3(d.law_t2[i]), unpack3(d.law_m[i])};
        m.front = Frame{unpack3(d.front_t1[i]), unpack3(d.front_t2[i]), unpack3(d.front_m[i])};
        m.along = unpack3(d.along[i]);
        m.point = unpack3(d.point[i]);
        m.cover = d.point[i].w;
        m.base = unpack3(d.base[i]);
        m.metallic = d.base[i].w;
        m.roughness = d.roughness[i];
        m.word = d.word[i];
        m.back = (d.flags[i] & 1) != 0;
        m.shaded = (d.flags[i] & 2) != 0;
        m.lambert = (d.flags[i] & 4) != 0;
        m.side = side_frame(m.front, m.back);
        m.material = d.flags[i] >> 8;
        m.kind = sharp_kind(s, m.material);
        m.layout = sharp_layout(s, m.material);
        m.coat = Coat{d.law_t1[i].w, d.law_t2[i].w};
        return m;
    }

    // A record of a slot (the prepared law, the chart's corners) copied by the W lanes of a group together, a quarter of 16 bytes a lane (a record of 208 bytes is one load of
    // 13 lanes). The record's size is a multiple of 4; the source and the target are aligned to 16 where the record is larger than 36 bytes.
    template <int W, class T>
    __device__ __forceinline__ void load_record(const T* from, T* into, int lane) {
        static_assert(sizeof(T) % 4 == 0, "a record is copied by words");
        if constexpr (sizeof(T) % 16 == 0) {
            const uint4* a = reinterpret_cast<const uint4*>(from);
            uint4* b = reinterpret_cast<uint4*>(into);
            for (int k = lane; k < static_cast<int>(sizeof(T) / 16); k += W) {
                b[k] = a[k];
            }
        } else {
            const unsigned* a = reinterpret_cast<const unsigned*>(from);
            unsigned* b = reinterpret_cast<unsigned*>(into);
            for (int k = lane; k < static_cast<int>(sizeof(T) / 4); k += W) {
                b[k] = a[k];
            }
        }
    }

    // Every collective of the directional read is called by all 32 lanes with the full mask, and what a group of W lanes (W = 32: the warp; W = 16: a half of it) wants is in the
    // arguments (an exclusive-or offset below W, the bits of the group's lanes, a source lane in the group), so that the two halves of a warp are never at different instructions.
    // No collective stands under a condition that one half alone meets (`either`).
    constexpr unsigned FULL_WARP = 0xffffffffu;

    // The sum over the W lanes of an aligned group of a warp (shuffles of the whole warp; the groups do not mix).
    template <int W = 32>
    __device__ __forceinline__ float warp_sum(float v) {
        for (int offset = W / 2; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(FULL_WARP, v, offset);
        }
        return v;
    }

    // Whether the condition holds in any lane of the warp (W = 32: the condition is the warp's, nothing is exchanged): the entrance of a part that has collectives in it, which a
    // half that does not want it passes through with nothing added.
    template <int W>
    __device__ __forceinline__ bool either(bool p) {
        if constexpr (W == 32) {
            return p;
        } else {
            return __any_sync(FULL_WARP, p) != 0;
        }
    }

    // The larger of a value of this group and the other half's (the loops' round counts: the larger of the two events').
    template <int W>
    __device__ __forceinline__ int larger_of_halves(int v) {
        static_assert(W == 16 || W == 32, "a warp is one event or two halves");
        if constexpr (W == 32) {
            return v;
        } else {
            return max(v, __shfl_xor_sync(FULL_WARP, v, W));
        }
    }

    template <int W = 32>
    __device__ __forceinline__ float3 warp_sum(float3 v) { return make3(warp_sum<W>(v.x), warp_sum<W>(v.y), warp_sum<W>(v.z)); }

}  // namespace bcu
