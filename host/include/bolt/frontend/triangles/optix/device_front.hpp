// The device's front end of one scene (frontend/triangles/optix): the scene cut into the line-built kind's cells,
// assembled, each cell's field part walked and posted on an NVIDIA GPU, and the operators of the solve made from that
// product, one call. Its product is what a frame binds (backend/frame run_frame_bound): the cells, the assembled scene
// and the operators. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <functional>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/build_field.hpp"

namespace bolt {

    // What the call is given. `keys` are those of the program build_field_gpu (a key not given has the program's
    // default): n, K, lp, ld, events, stream, batch, share, handon; table=device|host (the empty space's table),
    // trays=R (the rays of a node of the device's table, a power of two, 16); the places of the steps, each device,
    // host or check: near, group, cut, merge, twice, sections, keep, pieces, hand, ops; device=0 (the host's builder
    // alone), cpu=1 (the host builds every cell as well and the products are compared), post_check=1, repeat=N,
    // materials=lambert. It prints what the program prints.
    struct DeviceFrontOptions {
        std::string name;
        int width = 0, height = 0;
        // The scene when the caller has loaded it (with its camera key applied); else `name` is loaded.
        std::shared_ptr<const Scene> scene;
        // The kinds of the cells as the caller states them; else the line-built kind with lp and ld.
        std::optional<KindChoice> kind;
        // The assembly's counts: the hand-over's lattice, the table's s x s rule and tolerance, the cover.
        int handover_m = 8, table_s = 8;
        Real table_c = EMPTY_TABLE_C_DEFAULT;
        bool retain_cover = false;
        std::map<std::string, std::string> keys;
    };

    // The product. `built` is by cell (null where a cell is another's or has no rays), `host_built` the host's with
    // cpu=1. The assembled scene holds the entries the cells are bound to; none of it may be moved apart.
    struct DeviceFrontResult {
        std::shared_ptr<const Scene> scene;
        UnifiedScene unified;
        AssembledScene assembled;
        Operators ops;
        std::vector<std::shared_ptr<const BuiltFieldPart>> built, host_built;
        FieldBuildCounts counts;
        int events = 0;
        std::uint64_t stream = 0;
    };

    // 0 when made; 2 for a key that is not one, 3 for a cell the device does not walk (named on stderr); an exception
    // for a failure of the device.
    int device_front(const DeviceFrontOptions& options, DeviceFrontResult& result);

    // Called once, on the thread that starts the device, when the device is started and the table's pipeline is made: a program that has more device
    // start-up of its own (the solve's prepare_device) begins it then (e2e: BOLT_PREPARE_AT=device).
    inline std::function<void()> device_front_started_hook;

}  // namespace bolt
