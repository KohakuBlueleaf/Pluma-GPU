// The builder's field parts of a triangle region's cells made on an NVIDIA GPU (CUDA): the walks of device_walks and
// what build_field_part (unified/build_field.hpp) makes of them, on the device, every cell of a run at once; the
// post's own arrays are made on the host beside the walks, the post put on the device whole after them. Single
// precision; the sums over many lines are added in no fixed order. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once
#include <memory>
#include <vector>

#include "bolt/frontend/triangles/optix/walk/device_walks.hpp"

namespace bolt {

    // The time of each part of device_fields after the walks, in milliseconds (the device's clock for the copies and
    // the kernels, the host's for the others).
    struct DeviceFieldTimes {
        // The host's, on a thread beside the walks: the page-locked slots of the product's way down taken; the
        // post's arrays made; copied up, the pieces' sub-cells and start grids put on a second stream. Then the
        // host's wait for them once the walks are done (0 when they ended first).
        Real slots = 0.0f, host_arrays = 0.0f, upload = 0.0f, prep_wait = 0.0f;
        // The device's: the exits by in-entry; the lines' tables, the in-entries' products, the hand-on lists, pass
        // 1 and the pooled grids' places; the pooled grids; pass 2, the beams' statistics and the product in the
        // host's types.
        Real sort = 0.0f, before_grids = 0.0f, grids = 0.0f, after_grids = 0.0f;
        // The host's: its one wait, for the device's post and the in-entries' starts down; the product down through
        // the host's slots, appended by cell to each cell's part.
        Real product_download = 0.0f, assemble = 0.0f;
        // The runs whose pooled grids outgrew their bounded room and were made again.
        int outgrown = 0;
        // The memory of the device the post holds besides the walks', in bytes.
        long long device_bytes = 0;
        // The most memory of the device the walks held, before the post.
        long long walk_device_bytes = 0;
    };

    // What a run of device_fields leaves on the device (post/device_product.hpp), its exits not yet on the host.
    struct DeviceProduct;

    // The exits of a kept product brought down into the builds, `built` in the order device_fields gave them (their
    // other arrays untouched). From any thread; once.
    void bring_exits(DeviceProduct& kept, const std::vector<BuiltFieldPart*>& built);

    // The device's memory a run of device_fields over `cells` takes for its walks (reserve_device_walks) and its post
    // (its inputs, work arrays and product, and its pooled grids' bounded room, for the walks' first room of exits),
    // taken once from the device's pool and given back to it, which keeps it. Gives the bytes set aside and the time.
    WalkRoom reserve_device_fields(const std::vector<DeviceWalkCell>& cells, const WalkStructures& structures,
                                   const FieldBuildCounts& counts);

    // The field parts (no FieldPart: with_part false) of every cell, by cell; `walks`, when given, gets the walks
    // they were made from (device_walks', traced against `structures`, reading `inputs`). Throws as device_walks does.
    std::vector<BuiltFieldPart> device_fields(const std::vector<DeviceWalkCell>& cells,
                                              const WalkStructures& structures, const WalkInputs& inputs,
                                              const FieldBuildCounts& counts, DeviceWalkTimes* times = nullptr,
                                              DeviceFieldTimes* field_times = nullptr,
                                              std::vector<FieldWalks>* walks = nullptr,
                                              std::shared_ptr<DeviceProduct>* keep = nullptr);

}  // namespace bolt
