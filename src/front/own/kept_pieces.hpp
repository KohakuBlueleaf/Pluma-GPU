// The cells' pieces as the device keeps them (KeptPieces, ownership.hpp; private to frontend/triangles/optix): in the
// walk's own form, which the walk's inputs and structures point at.
#pragma once
#include <memory>

#include "../device_memory.hpp"
#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "kept_arrays.hpp"

namespace bolt::device_own {

    // The cut's stream and its pieces, which outlive the cut's call.
    struct CutHeld {
        cudaStream_t stream = nullptr;
        std::unique_ptr<device_walk::PoolBlock> pieces;
        CutHeld();
        CutHeld(const CutHeld&) = delete;
        CutHeld& operator=(const CutHeld&) = delete;
        ~CutHeld();
        void wait() const;
    };

    // What the pieces take of their triangles and materials, on the device. The materials' marks are made and sent by
    // the constructor, the triangles' by who packs the triangles (triangles_host.cpp), run after run.
    class SceneMarks {
    public:
        explicit SceneMarks(const Scene& scene);
        // Marks the scene's triangles first .. last in to[0 ..): the Parents they need are numbered from 0 and added
        // to `needed`. Returns one more than their largest mesh's number.
        int mark(const Scene& scene, std::size_t first, std::size_t last, TriangleMarks* to,
                 std::vector<int>& needed) const;
        // Where the triangles' marks go.
        TriangleMarks* room() { return reinterpret_cast<TriangleMarks*>(triangle_.data); }
        const TriangleMarks* triangles() const { return reinterpret_cast<const TriangleMarks*>(triangle_.data); }
        const MaterialMarks* materials() const { return reinterpret_cast<const MaterialMarks*>(material_.data); }
        // As DeviceKept::parents.
        std::vector<int> parents;
        // One more than the largest mesh's number.
        int meshes = 0;

    private:
        CutHeld held_;
        std::vector<char> reads_;  // by material, whether its pieces read their Parent
        device_walk::PoolBlock triangle_, material_;
    };

    class DeviceKept : public KeptPieces {
    public:
        DeviceKept(const Scene& scene, std::shared_ptr<CutHeld> held);
        std::vector<Piece> all(int cell) const override;
        void mark_back_across(const std::vector<std::pair<int, int>>& cell_and_place) override;

        // Every cell's pieces, cell c's from first[c]; their corners, not numbers for a piece in a face.
        const device_walk::Piece* pieces() const { return reinterpret_cast<const device_walk::Piece*>(piece_.data); }
        const V3* vertices() const { return reinterpret_cast<const V3*>(vertex_.data); }
        std::size_t bytes() const { return piece_.size + vertex_.size + triangle_.size + area_.size; }
        // The triangles whose Parent a piece reads: Piece::parent counts in this list.
        std::vector<int> parents;

    private:
        friend std::function<std::shared_ptr<KeptPieces>(const std::vector<int>&)>
        keep_cells(const Scene&, const std::shared_ptr<CutHeld>&, int, DeviceTriangles&, SceneMarks&);
        const Scene& scene_;
        std::shared_ptr<CutHeld> held_;
        device_walk::PoolBlock piece_, vertex_, triangle_, area_;
    };

    // Makes the cells' pieces of the cut's `total` pieces (held->pieces), all but their plane numbers, and gives what
    // own_scene calls with these (TriangleCut::keep; none: those `triangles` keeps). `scene` and `triangles` outlive
    // the call it gives.
    std::function<std::shared_ptr<KeptPieces>(const std::vector<int>&)>
    keep_cells(const Scene& scene, const std::shared_ptr<CutHeld>& held, int total, DeviceTriangles& triangles,
               SceneMarks& marks);

}  // namespace bolt::device_own
