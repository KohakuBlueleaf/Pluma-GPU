// The launch parameters of the walk's pipeline (programs/walk.cu).
#pragma once
#include <optix.h>

#include "src/read/physics/first_hits.cuh"
#include "src/read/physics/lines.cuh"
#include "src/read/physics/long_lines.cuh"
#include "src/read/physics/path.cuh"
#include "src/read/physics/scene.cuh"
#include "src/read/physics/sky_launch.cuh"

namespace bcu {

    struct WalkParams {
        SceneView scene;
        // The traversable of all the scene's pieces in world space (src/host/optix_walk.cpp build_world).
        OptixTraversableHandle world;
        float3 eye;
        FirstHits first_hits;
        int max_steps;    // the answers a line may have had before it is ended (the read's `steps` key)
        Lines lines;
        Events events;
        PathPool pool;  // the walk puts the paths it passes in it (device/spawn.cuh)
        int pass_bound;  // the most smooth events a line goes on past in a launch
        int walk_run;    // the steps' walk: 0, a thread a line (the launch index); else the lines a thread takes at a time from the step's list by an atomic count (PP_WALK_TAKE), until it is empty
        SplitRequests split;  // the lamp connections the walk of the last lines asks (device/spawn_lines.cuh)
        int tail_events;      // the lines a thread of the walk of the last lines walks at most (TAIL_EVENTS), and the passes past smooth events a line takes there
#ifdef BCU_TAIL_COUNTERS
        int tail_mode;            // 0: the tail as it is; 3: one path a warp (only the launch indices that are 0 modulo 32 take paths); 4: the events that are not smooth are not handled
        TailRecord* tail_record;  // a record a launch index, written by the thread at its end
#endif
        int* queue_of;        // Queues::queue_of: the walk of the last lines leaves the events it ends at unclassified
        Segments segments;
        SkyDraws sky;  // the sky's broad part sampled at the receiver (programs/sky.cuh)
        // Counting build only: the per-line record (LR_COUNT numbers a line or segment) the programs fill for the research record of the lines.
        unsigned* record;
        LongLines long_lines;  // (the counting build's)
    };

    enum LineRecord : int {
        LR_TRACES = 0,  // optixTrace calls
        LR_ANYHIT,      // any-hit calls
        LR_PARTIAL,     // partly covered pieces the any-hit met (alpha test)
        LR_CYCLES,      // clock64 cycles of the whole raygen program
        LR_MODE,        // the line's mode (a segment: LR_SEGMENT)
        LR_IGNORED,     // any-hit calls that ignored the hit because the piece lies on the skipped plane
        LR_COUNT
    };
    constexpr unsigned LR_SEGMENT = 100u;

}  // namespace bcu
