// A box tree over the triangles of each cell (the pieces' triangles), built once at load for the receiver's own shadows: the walk of a pencil's pyramid
// meets only the boxes it reaches. Nodes of a cell are numbered from 0 in its own range; the order lists the cell's pieces by their number in the cell.
#pragma once
#include <vector>

#include "src/read/bcu/loader.hpp"

namespace bcu {

    struct CellTreeData {
        std::vector<int> first;        // cells + 1: the first node of each cell
        std::vector<float> box;        // 6 a node: lower corner, upper corner (the cell's frame)
        std::vector<int> node;         // 4 a node: the two children (-1 for a leaf), the first entry and the count (entries of the cell's order)
        std::vector<int> order_first;  // cells + 1: the first entry of each cell
        std::vector<int> order;        // the pieces (their number in the cell) in the leaves' order
    };

    // Builds the trees from the container's piece triangles (partly covering pieces make no shadow and are left out).
    // `host`: the sink the container was made from, when it was (its sections are used where they are; no copy comes down from the card).
    CellTreeData build_cell_tree(const DeviceContainer& c, const Sink* host = nullptr);

}  // namespace bcu
