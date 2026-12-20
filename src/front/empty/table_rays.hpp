// The nodes of the table by rays (OptiX), traced against the pieces that have entries and, behind them, the faces: what
// a ray meets first is where its light lands. The nodes are divided by lines from the pieces' centroids; the
// nodes that are not divided further are landed by rays stratified over their piece and their directions.
#pragma once
#include <optix.h>

#include <memory>

#include "bolt/frontend/triangles/optix/empty/device_table.hpp"
#include "table_arrays.hpp"

namespace bolt::device_table {

    struct Triangle {
        int a, b, c;
    };
    // The triangles and their corners: those of the scene's polygons, in their order, then the faces'; by triangle the
    // piece it is of, or ~ the face.
    struct Surfaces {
        V3* corners;
        Triangle* triangles;
        int* surface;
    };
    void make_surfaces(const TableScene& scene, const Surfaces& to, cudaStream_t s);

    // A launch's parameters: every thread a node of the batch.
    struct RayParams {
        TableScene scene;
        Batch batch;
        OptixTraversableHandle surfaces;
        // By triangle (Surfaces).
        const int* surface;
        // The rays of a node: a power of two.
        int node_rays;
    };

    // The structure of the scene's surfaces, and the launches against it.
    class SurfaceStructure {
    public:
        SurfaceStructure(const TablePipeline& pipeline, const TableScene& scene, int node_rays, cudaStream_t s);
        ~SurfaceStructure();
        SurfaceStructure(const SurfaceStructure&) = delete;
        SurfaceStructure& operator=(const SurfaceStructure&) = delete;
        // The batch of the launches that follow.
        void take(const TableScene& scene, const Batch& batch, cudaStream_t s) const;
        // The nodes of the queue that next_nodes gave the launch, `n` at most, divided: their parts added to the queue
        // or to the leaves.
        void divide(int n, cudaStream_t s) const;
        // The first `nodes` leaves of the batch landed.
        void land(int nodes, cudaStream_t s) const;
        OptixTraversableHandle handle() const;
        // By triangle (Surfaces).
        const int* surface() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // The structure and the scene it is of as a table keeps them (DeviceTable::surfaces), for rays of other programs in
    // the same OptiX context; of the scene all but the faces each column can meet, which are null.
    struct KeptSurfaces {
        TableScene scene;
        // By column its out-entry's number.
        const int* column_entry;
        OptixTraversableHandle handle;
        const int* surface;
    };

}  // namespace bolt::device_table
