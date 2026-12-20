// The solved products a row reads (docs/format.md product.*): the set of a cell by the number of its name, and one item of it.
#pragma once
#include "src/read/physics/scene.cuh"

namespace bcu {

    // The values of product `name_number` of a cell: the cell's set that has the name, -1 if it has none.
    BCU_FN int product_set_of(const SceneView& s, int cell, int name_number) {
        const int begin = s.product_set_first[cell], end = s.product_set_first[cell + 1];
        for (int k = begin; k < end; ++k) {
            if (s.product_set[k] == name_number) {
                return k - begin;
            }
        }
        return -1;
    }

    // The values of a cell's set, 3 floats an item.
    BCU_FN const float* product_values(const SceneView& s, int cell, int set) {
        return s.product_value + 3 * s.product_value_first[s.product_value_cell_first[cell] + set];
    }

    BCU_FN float3 product_item(const SceneView& s, int cell, int set, int index) {
        const int list = s.product_value_cell_first[cell] + set;
        const float* v = s.product_value + 3 * (s.product_value_first[list] + index);
        return make3(v[0], v[1], v[2]);
    }

}  // namespace bcu
