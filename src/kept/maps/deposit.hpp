#pragma once
#include "bolt/core/colour.hpp"
#include <vector>

namespace bolt::read2 {
    struct Delta {
        int index;
        Colour weight;
    };
    struct Contribution {
        Colour weight;
        int block;
    };
#ifdef BOLT_READ2_CUDA
    void add_device(const std::vector<int>& keys, const std::vector<Contribution>& values, Colour** fields, size_t n);
#endif
}  // namespace bolt::read2
