// The exposed bundles' listed faces as flat arrays, so that they may be found elsewhere than on the host
// (frontend/triangles/optix finds them on a GPU): what Channels::reach_of_exposed_bundles (channels.cpp) reads and
// writes, the tests being those described there. A set of faces is a mask of `words` 32-bit words, bit f the f-th
// face; the faces lie by cell then face.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "bolt/core/real.hpp"

namespace bolt {

    // A face: its plane in the world, its cell's placement and its own frame in the cell (the face coordinates of a
    // point), and its vertices (world, and face coordinates: the same count from the same first).
    struct BundleFace {
        Real normal[3], point[3];
        Real axis[3][3], place[3];
        Real origin[3], eu[3], ev[3];
        int cell, vert_first, vert_count;
    };

    // An exposed out position piece: its face's frame in the world, its vertices (world, and in that frame), the
    // largest distance between two of them, its cell, and where the direction boxes of its squares and of their
    // SUB x SUB parts start.
    struct BundlePiece {
        Real t[3][3], origin[3];
        Real extent;
        int cell, K, vert_first, vert_count, box_first, finer_first;
    };

    // The box of a set of unit directions in a face's frame.
    struct BundleBox {
        Real lo[3], hi[3];
    };

    // A bundle: an exposed piece and a direction square.
    struct Bundle {
        int piece, square;
    };

    struct BundleProblem {
        std::vector<BundleFace> faces;
        std::vector<Real> face_world;  // 3 a vertex
        std::vector<Real> face_st;     // 2 a vertex
        std::vector<BundlePiece> pieces;
        std::vector<Real> piece_world, piece_local;  // 3 a vertex
        std::vector<BundleBox> boxes;
        std::vector<Bundle> bundles;
        // By face, a mask: the faces wholly behind its plane.
        std::vector<std::uint32_t> behind;
        int words = 0, sub = 0;
        Real pad = 0.0;
    };

    struct BundleLists {
        // By bundle: its listed faces' mask, and whether a blocker shortened the list.
        std::vector<std::uint32_t> masks;
        std::vector<char> pruned;
        long candidates = 0, cone_tests = 0, blocker_tests = 0;
    };

    using BundleLister = std::function<BundleLists(const BundleProblem&)>;

}  // namespace bolt
