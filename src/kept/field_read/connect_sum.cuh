#pragma once

#include "connect_types.hpp"

#ifdef __CUDACC__
#define CONNECT_FN __device__ inline
#else
#define CONNECT_FN inline
#endif

namespace bolt::read_connect {

    // Keep the source, slot and lattice reduction boundaries from Connector
    // and Reader::run. One independent job is one CUDA thread.
    template <class Visibility>
    CONNECT_FN Result evaluate(const Job& j, const Ray* rays, const Value* values, Visibility visibility,
                               unsigned char* flags) {
        Result out{};
        Colour total{}, source{};
        for (auto i = j.first; i < j.end; ++i) {
            const Ray& ray = rays[i];
            Colour t;
            if (!visibility(ray, t)) {
                return {{}, -1};
            }
            const Real xy = t.x < t.y ? t.y : t.x;
            const Real most = xy < t.z ? t.z : xy;
            const bool blocked = j.kind == Kind::Slots || j.kind == Kind::Surface ? !(most > 0) : most <= 0;
            if (flags) {
                flags[i] = blocked;
            }
            if (blocked) {
                ++out.blocked;
            } else {
                for (auto v = ray.first; v < ray.end; ++v) {
                    const Value value = values[v];
                    const Colour k = j.kind == Kind::Reader ? j.weight * value.kernel : value.kernel;
                    const Colour term = ray.scale * (k * t * ray.radiance);
                    for (int n = 0; n < value.count; ++n) {
                        source = source + term;
                    }
                }
            }
            if (i + 1 == j.end || rays[i + 1].source != ray.source) {
                total = total + (j.kind == Kind::Lattice ? j.factor * source : source);
                source = {};
            }
        }
        if (j.kind == Kind::Reader) {
            out.light = j.share * total;
        } else if (j.kind == Kind::Lattice) {
            out.light = j.share * (j.weight * total);
        } else {
            out.light = j.share * (j.factor * (j.weight * total));
        }
        return out;
    }

}  // namespace bolt::read_connect
#undef CONNECT_FN
