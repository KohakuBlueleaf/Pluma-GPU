// Counters of the directional read for the research record (docs/research): a build switch (BCU_WALK_COUNTERS, off in the normal build) adds them; without it every call
// below is nothing. The mask pass, the route and the three paths.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

#define BCU_READ_COUNTERS_LIST(X)                                                                                                       \
    X(RC_MASK_STEP, "mask_events_step")           /* events the mask pass took at a step (their spawn needs the mask) */                \
    X(RC_MASK_READING, "mask_events_reading")     /* events it took when the slots are read (the facts and scales of the read) */      \
    X(RC_MASK_LOBES, "mask_lobes")                /* lobes of those events */                                                           \
    X(RC_MASK_NARROW, "mask_narrow_lobes")        /* of them the narrow ones (they go on as lines) */                                   \
    X(RC_MASK_BRANCH, "mask_branch_lobes")        /* density lines found to be branches (no lobe) */                                    \
    X(RC_MASK_DRAWS, "mask_draws")                /* draws the pass made (lobes x lattice^2) */                                         \
    X(RC_MASK_DRAWS_NARROW, "mask_draws_narrow")  /* of them the draws of narrow lobes (no read repeats them) */                        \
    X(RC_MASK_DRAWS_ZERO, "mask_draws_zero")      /* draws whose line weight is zero in all channels */                                 \
    X(RC_MASK_DRAWS_LEFT_OUT, "mask_draws_left_out") /* draws of lobes whose weights are known to be zero before any draw (no weight made, none kept) */      \
    X(RC_MASK_EVENTS_NARROW, "mask_events_with_narrow") /* events with a narrow lobe */                                                 \
    X(RC_PAIRS, "pairs_of_events")                /* warps that held two valid events (H = 2) */                                         \
    X(RC_PAIRS_DIFFER, "pairs_lobes_differ")      /* ... of them, pairs whose two events' lobes differ in count or in the code of a lobe (coat, Lambert, rough reflection, field law) */ \
    X(RC_PAIRS_KEY_DIFFER, "pairs_key_differ")    /* ... pairs whose potential lobes (the density lines and the field law's, branches not yet known) differ */              \
    X(RC_PAIRS_ROUNDS, "pairs_rounds")            /* the rounds the pair's loops of draws take: the most lobes of the two */            \
    X(RC_PAIRS_LOBES, "pairs_lobes")              /* the lobes of the two events together (a round of the pair is full where both have one) */                         \
    X(RC_ROUTE, "route_events")                   /* events of the directional queue at a reading */                                    \
    X(RC_ROUTE_CAMERA, "route_camera_flight")     /* events a Flight read of a camera line may answer by a path */                      \
    X(RC_LIST_CHART, "list_chart")                /* events whose route has a Flight read and a chart: the list a chart may answer (a mask or not) */                    \
    X(RC_LIST_CHART_MASK, "list_chart_mask")      /* ... of them, events that end with a mask (a narrow line or a branch) */                                           \
    X(RC_ROUTE_CHART, "route_first_chart")        /* the first path is the chart's */                                                   \
    X(RC_ROUTE_ROWS, "route_first_rows")                                                                                                \
    X(RC_ROUTE_RESPONSE, "route_first_response")                                                                                        \
    X(RC_ROUTE_NONE, "route_no_path")             /* no path may answer */                                                              \
    X(RC_CHART_EVENTS, "chart_events")                                                                                                  \
    X(RC_CHART_NO_CHART, "chart_no_chart")        /* the chart or its corners do not exist: the event goes on without a draw */         \
    X(RC_CHART_NOANSWER, "chart_not_answered")    /* events the chart does not answer (they go on) */                                   \
    X(RC_CHART_DRAWS, "chart_draws")              /* wide draws made again in the chart kernel */                                       \
    X(RC_CHART_DRAWS_ZERO, "chart_draws_zero")                                                                                          \
    X(RC_ROWS_EVENTS, "rows_events")                                                                                                    \
    X(RC_ROWS_NOANSWER, "rows_not_answered")                                                                                            \
    X(RC_ROWS_DRAWS, "rows_draws")                                                                                                      \
    X(RC_ROWS_DRAWS_ZERO, "rows_draws_zero")                                                                                            \
    X(RC_RESP_EVENTS, "response_events")                                                                                                \
    X(RC_RESP_FIT, "response_by_fit")             /* answered by the surface fit, no draw */                                            \
    X(RC_RESP_DRAWS, "response_draws")                                                                                                  \
    X(RC_RESP_DRAWS_ZERO, "response_draws_zero")

    enum ReadCounter : int {
#define BCU_RC_ENUM(id, name) id,
        BCU_READ_COUNTERS_LIST(BCU_RC_ENUM)
#undef BCU_RC_ENUM
        RC_COUNT
    };

#ifdef BCU_WALK_COUNTERS
    __device__ unsigned long long g_read_counters[RC_COUNT];

    __device__ __forceinline__ void read_add(int slot, long long n) { atomicAdd(&g_read_counters[slot], static_cast<unsigned long long>(n)); }
    // A draw the read repeats (of an event that is there): counted, and counted in `zero_slot` where its weight is zero in all channels.
    __device__ __forceinline__ void read_draw(bool on, int slot, int zero_slot, float3 weight) {
        if (on) {
            atomicAdd(&g_read_counters[slot], 1ULL);
            if (weight.x == 0.0f && weight.y == 0.0f && weight.z == 0.0f) {
                atomicAdd(&g_read_counters[zero_slot], 1ULL);
            }
        }
    }
#else
    __device__ __forceinline__ void read_add(int, long long) {}
    __device__ __forceinline__ void read_draw(bool, int, int, float3) {}
#endif

}  // namespace bcu
