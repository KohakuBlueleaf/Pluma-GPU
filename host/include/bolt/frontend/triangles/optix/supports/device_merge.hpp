// The contact classes' polygons joined (backend/interface, ClassMerger) on an NVIDIA GPU (CUDA), all the sets in one
// batch: the same area in fewer polygons, not always the host's polygons. Single precision. Optional
// (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <vector>

#include "bolt/geometry/polygon.hpp"

namespace bolt {

    // Each set joined in place; false (nothing changed) where a set's polygons are too many to number.
    bool device_merge_classes(const std::vector<ConvexSet*>& sets);

}  // namespace bolt
