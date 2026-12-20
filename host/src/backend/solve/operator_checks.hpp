#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/unified/field_part.hpp"

namespace bolt::detail {

    // A custom cell can construct a block without going through make_sparse_block.
    inline void check_sparse_triplets(const SparseBlock& m, std::size_t cell) {
        if (m.rows.size() != m.vals.size() || m.cols.size() != m.vals.size()) {
            throw std::invalid_argument("solve: inconsistent sparse triplets in cell " + std::to_string(cell));
        }
    }

    inline void check_relation_offsets(int unknowns, const std::vector<int>& starts, const std::vector<int>& indices,
                                       const std::vector<Colour>& weights, const char* axis) {
        const bool valid = starts.empty()
                               ? unknowns == 0 && indices.empty()
                               : starts.size() == static_cast<std::size_t>(unknowns) + 1 && starts.front() == 0 &&
                                     static_cast<std::size_t>(starts.back()) == indices.size() &&
                                     std::is_sorted(starts.begin(), starts.end());
        if (!valid || indices.size() != weights.size()) {
            throw std::invalid_argument(std::string("solve: inconsistent relation ") + axis);
        }
    }

}  // namespace bolt::detail
