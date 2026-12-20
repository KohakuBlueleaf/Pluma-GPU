// Immutable, flat channel and per-cell geometry. A query starts either at a cell's
// entry, at a local event, or just outside a bundle (one channel step then ENTER).
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/unified/line_meeting.hpp"

namespace bolt::kept_gpu {
    struct Bundle {
        int twin = -1;  // flat face index
        int first = 0, end = 0;
        // The read has no field bundles. Its list holds coplanar neighbours
        // of a face, followed on a miss by the carrier's region search.
        int regions = -1;
    };
    struct Cell {
        Vec3 origin, x, y, z;
        int face, end, piece, node, member;
        bool lends, tree;
    };
    struct Face {
        Vec3 world, outward, origin, normal, u, v;
        int cell, local, polygon, end, first, last;
    };
    struct Geometry {
        const Bundle* bundles;
        const int* listed;
        const Cell* cells;
        const Face* faces;
        const Vec2* polygons;
        const TracePiece* pieces;
        const TraceNode* nodes;
        const int* members;
        const int* in_face;
        Real channel_pad;
    };
    struct Storage {
        std::vector<Bundle> bundles;
        std::vector<int> listed;
        std::vector<Cell> cells;
        std::vector<Face> faces;
        std::vector<Vec2> polygons;
        std::vector<TracePiece> pieces;
        std::vector<TraceNode> nodes;
        std::vector<int> members, in_face;
        Real channel_pad;
        Geometry view() const {
            return {bundles.data(), listed.data(), cells.data(),   faces.data(),   polygons.data(),
                    pieces.data(),  nodes.data(),  members.data(), in_face.data(), channel_pad};
        }
    };
    struct Query {
        Vec3 point{}, direction{};  // world for a channel, otherwise local
        Vec2 st{};
        std::uint64_t key = 0;
        int cell = -1, face = -1, piece = -1, bundle = -1;
    };
    struct Hit {
        LineMeeting meeting;
        Vec3 point{};
        Vec2 st{};
        int cell = -1, face = -1;  // -1 means sink if channel is set
        bool channel = false, content = false;
        bool empty = false;
        Real distance = 0;
        // Branch zero only, indexed into the cell's certified flat mirrors.
        int mirror = -1;
        int continuation = -1;  // host slot of a known straight pass's next step
        Vec3 reflected{}, origin{};
    };

    struct Device;
    Device* upload(const Storage& host);
    void release(Device* device);
    void trace(Device* device, const Query* input, Hit* output, int size);
}  // namespace bolt::kept_gpu
