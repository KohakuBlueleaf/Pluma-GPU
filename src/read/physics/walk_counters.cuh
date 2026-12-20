// Counters of the edge walk and of the receiver's own shadows for the research record (docs/research): a build switch (BCU_WALK_COUNTERS, off in the
// normal build) adds them; without it every call below is nothing. Compiles for the host and the device.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

    // What a call adds (a slot each): sums, and the largest of a call (max_*). A fixed-point sum (fx_*) is in units of 2^-20.
#define BCU_WALK_COUNTERS_LIST(X)                                                                                                          \
    X(WC_CALLS, "calls")                       /* calls of the walk (after the cheap tests) */                                             \
    X(WC_NONE, "none")                         /* ended at once: the window's blockers cannot give a usable edge */                        \
    X(WC_BLOCKS, "blocks")                     /* blocks of the levels read */                                                             \
    X(WC_CELLS, "cells")                       /* cells of the distance array read */                                                      \
    X(WC_MAX_BLOCKS, "max_blocks")                                                                                                         \
    X(WC_MAX_CELLS, "max_cells")                                                                                                           \
    X(WC_RINGS_CPU, "rings_cpu")               /* the rings the CPU's search would have gone through for the same answer */                \
    X(WC_RINGS_WALK, "rings_walk")             /* the rings of the window the walk used */                                                 \
    X(WC_FOUND, "found")                                                                                                                   \
    X(WC_USABLE, "usable")                                                                                                                 \
    X(WC_LANE_SUM, "lane_sum")                                                                                                             \
    X(WC_LANE_STEPS, "lane_steps")                                                                                                         \
    X(WC_JOBS, "tail_jobs")                    /* jobs of the receiver's own shadows (counted once, where they are made) */                \
    X(WC_JOBS_CONES, "tail_jobs_cones")                                                                                                    \
    X(WC_END_ZERO, "tail_end_zero")                                                                                                        \
    X(WC_END_SAME, "tail_end_same")                                                                                                        \
    X(WC_END_BETWEEN, "tail_end_between")                                                                                                  \
    X(WC_END_OVER, "tail_end_over")                                                                                                        \
    X(WC_STRIPS, "strips")                     /* strips of the jobs with a cone */                                                        \
    X(WC_STRIPS_DARK, "strips_one_cone_covers")                                                                                            \
    X(WC_DIRECT_TOTAL, "fx_direct_total")      /* the direct term's sum over the picture */                                                \
    X(WC_CONE_JOBS_WITH, "cone_jobs_with")     /* jobs with a cone: the tree's nodes and triangles they visit */                           \
    X(WC_CONE_NODES_WITH, "cone_nodes_with")                                                                                               \
    X(WC_CONE_TESTED_WITH, "cone_tested_with")                                                                                             \
    X(WC_CONE_JOBS_WITHOUT, "cone_jobs_without")                                                                                           \
    X(WC_CONE_NODES_WITHOUT, "cone_nodes_without")                                                                                         \
    X(WC_CONE_TESTED_WITHOUT, "cone_tested_without")                                                                                       \
    X(WC_CONE_MAX_NODES, "max_cone_nodes")                                                                                                 \
    X(WC_CONE_MAX_TESTED, "max_cone_tested")                                                                                               \
    X(WC_STEPS_WINDOW, "steps_window")         /* the steps of the walk of a call: blocks read by the window's cut, nodes taken off the */ \
    X(WC_STEPS_SEARCH, "steps_search")         /* edge search's stack, nodes taken off the share's stack */                                \
    X(WC_STEPS_SHARE, "steps_share")                                                                                                       \
    X(WC_STEPS_MAX, "max_steps")                                                                                                           \
    X(WC_KIND_PHASE, "kind_phase")             /* the kinds of step a walk_kernel lane takes: the end of a phase (search -> share, or done) */ \
    X(WC_KIND_SKIP, "kind_skip")               /* a search block cut by its bound */                                                       \
    X(WC_KIND_UNIFORM, "kind_uniform")         /* a block all lit or all dark (the share adds its overlap) */                              \
    X(WC_KIND_PUSH, "kind_push")               /* a mixed block above the lowest level: its children are pushed */                         \
    X(WC_KIND_LEAF_SEARCH, "kind_leaf_search") /* a mixed block of 2 x 2 cells in the search */                                            \
    X(WC_KIND_LEAF_SHARE, "kind_leaf_share")   /* a mixed block of 2 x 2 cells in the share */                                             \
    X(WC_KIND_BEGIN, "kind_begin")             /* a job taken from the queue */                                                            \
    X(WC_WINDOWS_16, "windows_16")             /* the walks of each size of window (bit_window.cuh) */                                      \
    X(WC_WINDOWS_32, "windows_32")                                                                                                         \
    X(WC_WINDOWS_64, "windows_64")                                                                                                         \
    X(WC_LIT_CELLS, "window_cells")            /* window_walk: the cells whose lit bit was made (by the plane's slope) */                   \
    X(WC_LIT_MAXREL, "max_window_bit_margin_1e9") /* ... the largest distance of a changed bit's cell from the threshold, over the plane's size, in 1e-9 */                  \
    X(WC_LIT_CHANGED, "window_bits_changed")   /* ... and those whose bit is not the one walk_lit gives (rounding stands on the threshold) */    \
    X(WC_WINDOWS_LEFT, "windows_left")         /* walks whose footprint left their window (made again by the walk of levels) */            \
    X(WC_STRIP_SPLITS, "strip_splits")         /* a strip (or a part of one) with more lines than the worker holds: cut in halves */          \
    X(WC_STRIPS_OPEN, "strips_open")           /* strips no cone is on: their area is added at once */                                     \
    X(WC_WARP_STRIPS, "warp_strips")           /* the strips a warp found the area of by lines (and the sums below over them) */           \
    X(WC_WARP_LINES, "warp_lines")                                                                                                         \
    X(WC_WARP_BREAKS, "warp_breaks")           /* the distinct break heights */                                                            \
    X(WC_WARP_HANDOFFS, "warp_handoffs")       /* strips that did not fit a room and went to the next */                                   \
    X(WC_WARP_CUT_LINES, "warp_cut_lines")     /* cuts of the largest room: the lines or cones did not fit */                               \
    X(WC_WARP_CUT_HEIGHTS, "warp_cut_heights") /* cuts of the largest room: the distinct break heights did not fit */                       \
    X(WC_WARP_PAIR_CYCLES, "warp_pair_cycles") /* of strips with more than 128 lines: cycles in the search for break heights */                    \
    X(WC_WARP_SEGMENT_CYCLES, "warp_segment_cycles") /* and in the open lengths of the stretches */                                          \
    X(WC_WARP_BIG_STRIPS, "warp_big_strips")                                                                                               \
    X(WC_WARP_BIG_SEGMENTS, "warp_big_segments")                                                                                           \
    X(WC_QUEUE_PUSHED, "queue_pushed")         /* the parts of cut strips that went into the queue */                                      \
    X(WC_QUEUE_FULL, "queue_full")             /* the parts that the full queue sent to the larger rooms */                                \
    X(WC_WARP_UNFIT, "warp_unfit")             /* the strips the largest room did not fit */                                               \
    X(WC_CUT_STATE_CYCLES, "cut_state_cycles") /* of the cuts: the parts' classification */                                                   \
    X(WC_CUT_RESERVE_CYCLES, "cut_reserve_cycles") /* the reservation of the queue's slots */                                              \
    X(WC_CUT_WRITE_CYCLES, "cut_write_cycles") /* the writing of the parts (waiting for the slot, the list, the item) */                  \
    X(WC_CUT_WAIT_CYCLES, "cut_wait_cycles")   /* of the writing: waiting for a slot to be free */                                         \
    X(WC_WARP_CYCLES, "warp_cycles")           /* the clock cycles warps spent on strips (from taking one to its answer) */                \
    X(WC_PB_TERM, "beam_terms")                /* the parallel beams' pairs read by the beam kernels, each against the general path (pair_class, pencil_term) */      \
    X(WC_PB_TERM_READ_DIFF, "beam_term_read_differs")   /* ... whose term is dark in one path and not in the other */                           \
    X(WC_PB_TERM_VALUE_DIFF, "beam_term_value_differs") /* ... whose term differs by more than 1e-5 of the larger */                            \
    X(WC_PB_PATCH, "beam_patches")             /* the pairs the parallel patch kernel gave a state, each against patch_state */                  \
    X(WC_PB_PATCH_DIFF, "beam_patch_state_differs")                                                                                          \
    X(WC_PB_LOOK, "beam_looks")                /* the pairs the parallel look-up kernel ended, each against pair_pencil_look */                  \
    X(WC_PB_LOOK_DIFF, "beam_look_differs")    /* ... whose status, line, ramp cell or value differs (value by more than 1e-5 of the larger) */    \
    X(WC_PW_ITERS, "pairs_warp_pencil_iterations") /* pairs_warp_kernel: beams a warp took in which some lane read a pencil pair */                   \
    X(WC_PW_LANES, "pairs_warp_pencil_lanes")  /* ... and the lanes that read one (the sum) */                                              \
    X(WC_PW_BEAMS, "pairs_warp_beams")         /* beams a warp took in all */                                                               \
    X(WC_PW_VALID, "pairs_warp_valid_lanes")   /* the lanes with an event, in all those beams (the sum) */                                  \
    X(WC_OWN_CELLS_0, "window_own_cells_0") /* window cells whose map hit is the receiver's own piece, |across_normal| bin 0 (0: <1e-2, 1: <1e-1, 2: more, 3: no plane) */ \
    X(WC_OWN_CELLS_1, "window_own_cells_1") /* window cells whose map hit is the receiver's own piece, |across_normal| bin 1 (0: <1e-2, 1: <1e-1, 2: more, 3: no plane) */ \
    X(WC_OWN_CELLS_2, "window_own_cells_2") /* window cells whose map hit is the receiver's own piece, |across_normal| bin 2 (0: <1e-2, 1: <1e-1, 2: more, 3: no plane) */ \
    X(WC_OWN_CELLS_3, "window_own_cells_3") /* window cells whose map hit is the receiver's own piece, |across_normal| bin 3 (0: <1e-2, 1: <1e-1, 2: more, 3: no plane) */ \
    X(WC_OWN_DARK_A_0, "window_own_dark_a_0") /* ... of them dark under form A, |across_normal| bin 0 (0: <1e-2, 1: <1e-1, 2: more, 3: no plane) */ \
    X(WC_OWN_DARK_A_1, "window_own_dark_a_1") /* ... of them dark under form A, |across_normal| bin 1 (0: <1e-2, 1: <1e-1, 2: more, 3: no plane) */ \
    X(WC_OWN_DARK_A_2, "window_own_dark_a_2") /* ... of them dark under form A, |across_normal| bin 2 (0: <1e-2, 1: <1e-1, 2: more, 3: no plane) */ \
    X(WC_OWN_DARK_A_3, "window_own_dark_a_3") /* ... of them dark under form A, |across_normal| bin 3 (0: <1e-2, 1: <1e-1, 2: more, 3: no plane) */ \
    X(WC_OWN_DARK_F_0, "window_own_dark_f_0") /* ... under the arrangement of the window (form 5), bin 0 */ \
    X(WC_OWN_DARK_F_1, "window_own_dark_f_1") /* ... under the arrangement of the window (form 5), bin 1 */ \
    X(WC_OWN_DARK_F_2, "window_own_dark_f_2") /* ... under the arrangement of the window (form 5), bin 2 */ \
    X(WC_OWN_DARK_F_3, "window_own_dark_f_3") /* ... under the arrangement of the window (form 5), bin 3 */ \
    X(WC_BAND_IN, "window_band_in") /* window cells inside the band of the filter (form B's distance from the threshold less than the bound) */ \
    X(WC_BAND_OWN, "window_band_own") /* ... of them the receiver's own piece */ \
    X(WC_BAND_PLANE, "window_band_plane") /* ... other pieces of the receiver's cell in its plane (the hit normal is the receiver's) */ \
    X(WC_BAND_REST, "window_band_rest") /* ... the rest */ \
    X(WC_BAND_WRONG, "window_band_wrong") /* cells outside the band whose bit from form B is not walk_plane's (the bound is wrong if any) */ \
    X(WC_BAND_JOBS, "window_band_jobs") /* windows counted */ \
    X(WC_BAND_MAXLANE, "window_band_maxlane") /* sum over the windows of the largest count of band cells of a lane */ \
    X(WC_BAND_LANESUM, "window_band_lanesum") /* sum over the windows of the band cells */ \
    X(WC_BAND_LANES, "window_band_lanes") /* sum over the windows of their lanes */ \
    X(WC_BAND_COLUMNS, "window_band_columns") /* window columns read */ \
    X(WC_BAND_COLUMNS_OPEN, "window_band_columns_open") /* ... of them with a cell inside the band (their rows are taken again) */ \
    X(WC_FIRST32_WALKS, "first32_walks") /* the walks of the size 32 taken first in the window below */ \
    X(WC_FIRST32_UNSURE, "first32_unsure") /* ... that ended: the edge not sure (none, or not nearer than the window's sure distance) */ \
    X(WC_FIRST32_NO_RAMP, "first32_no_ramp") /* ... the edge sure and not usable (no ramp) */ \
    X(WC_FIRST32_SHARE, "first32_share") /* ... the edge sure and its share made in the small window */ \
    X(WC_FIRST32_OUTSIDE, "first32_outside") /* ... the edge sure and its footprint outside the small window */ \
    X(WC_FIRST32_CELLS_OWN, "first32_cells_own") /* the cells the walks' own windows hold (what they read before) */ \
    X(WC_FIRST32_CELLS_FIRST, "first32_cells_first") /* the cells the first pass reads */ \
    X(WC_FIRST32_CELLS_DONE_OWN, "first32_cells_done_own") /* the own windows of the walks the first pass ended */ \
    X(WC_FIRST32_CELLS_DONE_FIRST, "first32_cells_done_first") /* ... and the cells it read for them */ \
    X(WC_FIRST64_WALKS, "first64_walks") /* the walks of the size 64 taken first in the window below */ \
    X(WC_FIRST64_UNSURE, "first64_unsure") /* ... that ended: the edge not sure (none, or not nearer than the window's sure distance) */ \
    X(WC_FIRST64_NO_RAMP, "first64_no_ramp") /* ... the edge sure and not usable (no ramp) */ \
    X(WC_FIRST64_SHARE, "first64_share") /* ... the edge sure and its share made in the small window */ \
    X(WC_FIRST64_OUTSIDE, "first64_outside") /* ... the edge sure and its footprint outside the small window */ \
    X(WC_FIRST64_CELLS_OWN, "first64_cells_own") /* the cells the walks' own windows hold (what they read before) */ \
    X(WC_FIRST64_CELLS_FIRST, "first64_cells_first") /* the cells the first pass reads */ \
    X(WC_FIRST64_CELLS_DONE_OWN, "first64_cells_done_own") /* the own windows of the walks the first pass ended */ \
    X(WC_FIRST64_CELLS_DONE_FIRST, "first64_cells_done_first") /* ... and the cells it read for them */ \
    X(WC_VERIFY_WALKS, "verify_walks") /* the check of the first pass: walks run again in their own size */ \
    X(WC_VERIFY_LEFT, "verify_left") /* ... whose footprint the own window does not hold (not compared) */ \
    X(WC_VERIFY_SHARE_DIFF, "verify_share_diff") /* ... whose share differs from the queue's in any bit */ \
    X(WC_VERIFY_SHARE_BIG, "verify_share_big") /* ... whose share differs by more than 1e-5 (a sum's order is under 1e-6) */ \
    X(WC_VERIFY_HALF_DIFF, "verify_half_diff") /* ... whose half differs in any bit */ \
    X(WC_VERIFY_SHARE_MAX, "verify_share_max_bits") /* the largest difference of a share, as the bits of the float */ \
    X(WC_POOL_STRIPS, "pool_strips") /* strips put in the pool */ \
    X(WC_POOL_FAIL, "pool_fail") /* strips the pool had no room for (their job is not read) */ \
    X(WC_POOL_FAIL_STRIPS, "pool_fail_slots") /* ... for want of a place for the strip */ \
    X(WC_OVF_LIT_LIST_LIVE, "overflow_lit_live_list")   /* lit_pieces: the list of the pieces kept (poly_push) is full where a piece goes on unchanged (apart or untouched) */ \
    X(WC_OVF_LIT_LIST_CUT, "overflow_lit_cut_list")     /* ... where the lit part of a cut piece goes in */ \
    X(WC_OVF_LIT_SIZE, "overflow_lit_piece_size")       /* ... a piece with more corners than a piece may have */ \
    X(WC_OVF_FAN_PROJECTED, "overflow_fans_projected")  /* projected_draw: the fan list is full */ \
    X(WC_OVF_FAN_SPLIT, "overflow_fans_split")          /* split_support: a fan list is full */ \
    X(WC_OVF_PAIRS, "overflow_pairs")                   /* pairs ended as PAIR_OVERFLOW */ \
    X(WC_CLIP_PAIRS, "clip_pairs")                      /* pairs of a clipped bin that lit_pieces was asked about (clip_pair and its retry) */ \
    X(WC_CLIP_OFFERED, "clip_support_offered")          /* ... the support triangles of the scene, a pair each (what the CPU walks) */ \
    X(WC_CLIP_BOX_SKIPPED, "clip_support_box_skipped")  /* ... of them skipped with a box of SUPPORT_RUN */ \
    X(WC_CLIP_FILTERED, "clip_support_after_filter")    /* ... the survivors of the warp's joint filter that a pair was given (pairs with a list) */ \
    X(WC_CLIP_FILTER_PAIRS, "clip_pairs_with_filter")   /* pairs that were given a list of survivors */ \
    X(WC_CLIP_TESTED, "clip_support_tested")            /* ... the triangles the exact gap, plane and cone tests were made on */ \
    X(WC_CLIP_REACHING, "clip_support_reaching")        /* ... of them those that can shadow the bin */ \
    X(WC_CLIP_CUTTING, "clip_support_cutting")          /* ... of them those that cut a piece (a clip edge made) */ \
    X(WC_CLIP_PIECE_VISITS, "clip_piece_visits")        /* pieces visited by the reaching triangles (the sum of the live count at each) */ \
    X(WC_CLIP_PIECES, "clip_pieces_sum")                /* the pieces a pair's list ends with (certificate not rejected), summed */ \
    X(WC_CLIP_CORNERS, "clip_corners_sum")              /* ... their corners */ \
    X(WC_CLIP_LISTED, "clip_pairs_listed")              /* pairs whose lit_pieces ended with a list (LIT_OK) */ \
    X(WC_CLIP_LIT_REJECTED, "clip_pairs_lit_rejected")  /* pairs whose lit_pieces rejected the certificate (budget) */ \
    X(WC_CLIP_UNRESOLVED, "clip_pairs_unresolved")      /* pairs left to the unresolved bin's draw (the pieces' separation or the budget failed) */ \
    X(WC_CLIP_EMPTY, "clip_pairs_no_pieces")            /* pairs whose list is empty (the bin is wholly in shadow) */ \
    X(WC_CLS_LINES, "classify_lines")          /* classify_kernel: the events classified */                                                \
    X(WC_CLS_FACE, "classify_on_face")         /* ... of them on a piece lying in a face (the locator is asked) */                         \
    X(WC_CLS_LOC_PIECES, "classify_loc_pieces") /* the locator's grid list: pieces tested */                                              \
    X(WC_CLS_LOC_POLYS, "classify_loc_polys")  /* ... and the entry polygons tested */                                                     \
    X(WC_CLS_LOC_WHOLE, "classify_loc_whole")  /* ... points of a refined row that no piece of their finer cell held: the whole list was tested */          \
    X(WC_CLS_KEY_STEPS, "classify_key_steps")  /* the bisection of the (piece, entry piece) table */                                       \
    X(WC_CLS_ENTRY_FRAGS, "classify_entry_frags") /* the fragments of the (piece, entry piece) tested */                                  \
    X(WC_CLS_PIECE_FRAGS, "classify_piece_frags") /* no entry fragment: the piece's fragments tested (and, failing, by centroid) */        \
    X(WC_CLS_OFF_FRAGS, "classify_off_frags")  /* a piece off the faces: fragments tried */                                                \
    X(WC_CLS_OFF_PLANES, "classify_off_planes") /* ... and plane signs read */

    enum WalkCounter : int {
#define BCU_WC_ENUM(id, name) id,
        BCU_WALK_COUNTERS_LIST(BCU_WC_ENUM)
#undef BCU_WC_ENUM
        WC_COUNT
    };

    // Distributions: buckets 0, 1, 2, 3-4, 5-8, ... (the last holds all above), and the fine ones (four a doubling) for percentiles.
    enum WalkHistogram : int { WH_CONES = 0, WH_ROWS, WH_LINES, WH_COUNT };
    constexpr int WH_BUCKETS = 16;
    enum WalkFine : int { WF_STEPS = 0, WF_LEAF_LINES, WF_LEAF_BREAKS, WF_STRIP_CYCLES, WF_CUT_LINES, WF_AREA_CYCLES, WF_CUT_CYCLES, WF_ROOM_CYCLES, WF_CLS_CYCLES, WF_COUNT };
    constexpr int WF_BUCKETS = 128;
    // Exact distributions of a small whole number (a bucket a value, the last holds all above and `none`): the window's ring of the nearest edge and the half width its footprint needs
    // (a window of 16, 32, 64), and the tree nodes and triangles a tail job visits (with cones, without).
    enum WalkExact : int { WE_RING_16 = 0, WE_RING_32, WE_RING_64, WE_NEED_16, WE_NEED_32, WE_NEED_64, WE_NODES_WITH, WE_NODES_WITHOUT, WE_TESTED_WITH, WE_TESTED_WITHOUT, WE_COUNT };
    constexpr int WE_BUCKETS = 1024;

#ifdef BCU_WALK_COUNTERS
    __device__ unsigned long long g_walk_counters[WC_COUNT];
    __device__ unsigned long long g_walk_hist[WH_COUNT * WH_BUCKETS];
    __device__ unsigned long long g_walk_fine[WF_COUNT * WF_BUCKETS];
    __device__ unsigned long long g_walk_exact[WE_COUNT * WE_BUCKETS];
    __device__ unsigned long long g_walk_fine_sum[WF_COUNT * WF_BUCKETS];  // the sum of the values in each bucket

    BCU_FN void walk_hist(int which, int value) {
#ifdef __CUDA_ARCH__
        int bucket = 0;
        for (int v = value; v > 0 && bucket < WH_BUCKETS - 1; v = (v + 1) >> 1) {
            ++bucket;
            if (v == 1) {
                break;
            }
        }
        atomicAdd(&g_walk_hist[which * WH_BUCKETS + bucket], 1ULL);
#endif
    }
    BCU_FN void walk_exact(int which, int value) {
#ifdef __CUDA_ARCH__
        atomicAdd(&g_walk_exact[which * WE_BUCKETS + min(max(value, 0), WE_BUCKETS - 1)], 1ULL);
#endif
    }
    BCU_FN void walk_fine(int which, float value) {
#ifdef __CUDA_ARCH__
        int bucket = value >= 1.0f ? 1 + static_cast<int>(4.0f * log2f(value)) : 0;
        bucket = min(bucket, WF_BUCKETS - 1);
        atomicAdd(&g_walk_fine[which * WF_BUCKETS + bucket], 1ULL);
        atomicAdd(&g_walk_fine_sum[which * WF_BUCKETS + bucket], static_cast<unsigned long long>(value));
#endif
    }
    BCU_FN void walk_add(int slot, long long n) {
#ifdef __CUDA_ARCH__
        atomicAdd(&g_walk_counters[slot], static_cast<unsigned long long>(n));
#endif
    }
    // A real number summed in units of 2^-20 (two's complement, so a signed sum works).
    BCU_FN void walk_add_real(int slot, float v) {
#ifdef __CUDA_ARCH__
        walk_add(slot, llrintf(v * 1048576.0f));
#endif
    }
    BCU_FN void walk_max(int slot, long long n) {
#ifdef __CUDA_ARCH__
        atomicMax(&g_walk_counters[slot], static_cast<unsigned long long>(n));
#endif
    }
    // classify_kernel's record of a thread's own lookups (slot 0 locator pieces, 1 entry polygons, 2 key bisection steps, 3 fragments tried); null where
    // no record is kept (a thread of another kernel adds nothing).
    __device__ unsigned* g_cls_record = nullptr;
    BCU_FN void cls_count(int slot, int n) {
#ifdef __CUDA_ARCH__
        if (g_cls_record != nullptr) {
            g_cls_record[4 * (blockIdx.x * blockDim.x + threadIdx.x) + slot] += static_cast<unsigned>(n);
        }
#endif
    }
    // One step of a warp's walk: the lanes that are in it.
    BCU_FN void walk_lanes() {
#ifdef __CUDA_ARCH__
        const unsigned mask = __activemask();
        if ((threadIdx.x & 31u) == static_cast<unsigned>(__ffs(static_cast<int>(mask)) - 1)) {
            atomicAdd(&g_walk_counters[WC_LANE_SUM], static_cast<unsigned long long>(__popc(mask)));
            atomicAdd(&g_walk_counters[WC_LANE_STEPS], 1ULL);
        }
#endif
    }
#else
    BCU_FN void walk_hist(int, int) {}
    BCU_FN void walk_fine(int, float) {}
    BCU_FN void walk_exact(int, int) {}
    BCU_FN void walk_add(int, long long) {}
    BCU_FN void walk_add_real(int, float) {}
    BCU_FN void walk_max(int, long long) {}
    BCU_FN void walk_lanes() {}
    BCU_FN void cls_count(int, int) {}
#endif

}  // namespace bcu
