// The device's maker of the formula kind's patches (private to frontend/formula): part A of the shapes of all the cells
// of a scene on a GPU (patch_kernels.cu), packed from and unpacked into the host's own structures
// (formula_patches.hpp). Passed to formula_prefill_patches; the host's path stays the default.
#pragma once

#include <memory>

#include "frontend/formula/formula_patches.hpp"
#include "patch_arrays.hpp"

namespace bolt::detail {

    // What one call of the maker took: the host's packing and unpacking, the device's parts (patch_arrays.hpp,
    // Timings), the cells it declined.
    struct DevicePatchReport {
        float seconds_pack = 0.0f, seconds_device = 0.0f, seconds_unpack = 0.0f;
        // The parts of the unpack: the cells' own arrays, the fragments and crossing lists, the members and the
        // lookups.
        float seconds_unpack_cells = 0.0f, seconds_unpack_fragments = 0.0f, seconds_unpack_tasks = 0.0f;
        long requests = 0, declined = 0;
        formula_device::Timings device;
    };

    // The maker; `report` (if not null) is filled at each call.
    // `boxes`: the fragments' boxes are brought down and given in ShapeA::box_signs (the check holds them against the
    // host's).
    std::unique_ptr<PatchMaker> make_device_patch_maker(DevicePatchReport* report, bool boxes = false);

}  // namespace bolt::detail
