// A job retains one ordered sum at a call site. Each ray may be shared by
// adjacent slots, whose products still enter the sum one slot at a time.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/core/colour.hpp"

namespace bolt::read_connect {

    enum class Kind { Slots, Surface, Lattice, Reader };

    struct Value {
        Colour kernel;
        int count;
    };

    struct Ray {
        Vec3 origin, direction;
        Real length;
        int face;
        Vec2 st;
        Vec3 target;
        int cell, source;
        Real scale;
        Colour radiance;
        std::uint64_t key;
        std::int64_t first, end;  // values
    };

    struct Job {
        std::int64_t first, end;  // rays
        Colour weight;
        Real share, factor;
        Kind kind;
        int pixel;
        bool carried;
    };

    struct Result {
        Colour light{};
        int blocked = 0;  // negative means replay this whole job on the host
    };

    struct Records {
        std::vector<Job> jobs;
        std::vector<Ray> rays;
        std::vector<Value> values;
        std::vector<Result> results;
    };

}  // namespace bolt::read_connect
