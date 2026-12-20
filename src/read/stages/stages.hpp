// The CUDA stages that are plain kernels (the walk is an OptiX program, programs/walk.cu). Host side only.
#pragma once
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/read/physics/first_hits.cuh"
#include "src/read/physics/lines.cuh"
#include "src/read/physics/path.cuh"
#include "src/read/physics/scene.cuh"
#include "src/read/host/profile.hpp"

namespace bcu {

    // The picture of `pixels` (width x height sums, each divided by `divisor`) as a PNG file made on the card (src/stages/png.cu): the 8-bit rows, stored blocks, Adler-32 and CRC-32 by kernels; the host writes the bytes.
    void write_png_from_card(const std::string& path, const float4* pixels, int width, int height, float divisor, cudaStream_t stream);

    // The first meetings' distances of the pencils' maps as a plain array (the cells' order of lhit.f) and the levels of least and largest distance over
    // blocks of 2^l cells (device/edge_walk.cuh), made once at load from the views (lview.i) and the lists' first cells (lhit.cell.first). Sets the scene's
    // ldist, lmm and lmm_first; returns the bytes they hold.
    std::size_t build_distance_levels(SceneView* scene, const std::vector<int>& view_i, const std::vector<int>& cell_first);

    // The table of the parallel beams and the lists of the pairs of each kind (SceneView::beam_*); `view_count`: the views of the scene.
    void build_beam_table(SceneView* scene, int view_count);

    // The view of every chart and each patch's chart by its number (SceneView::chart_views, patch_chart), made once at load by the device.
    void build_chart_views(SceneView* scene);

    // What the scene can have (SceneView::pencil_beams ... warp_spawn_possible), from the pieces' materials and the patches' uniformity; once at load, after the beam table.
    void build_scene_needs(SceneView* scene, int pieces, int patch_rows);
    // Whether the empty space's broad part (the environments, with no lattice of sky pencils) is sampled at the receiver, decided once at load (SceneView sky_*): `draws` is the number of draws an event takes (SKY_DRAWS_*), `partial_pieces` whether the scene has pieces that cover partly (the draws' visibility is a bit, a whole one: such a scene is refused by name).
    void build_sky_broad(SceneView* scene, int draws, bool partial_pieces);

    // The pieces the world's acceleration structure holds (src/stages/gas_pieces.cu), made on the device in one pass from the container's sections: the rows of the primitives (the opaque
    // pieces, which have a plane and cover fully, in the order of their rows, then the partly covering ones), their planes, and their corners (9 floats a primitive, world space; a piece
    // lying in a face put `offset` inside its cell, the offset made from the largest coordinate of the cells' boxes). `work`: gas_work_bytes(pieces) bytes; `corners`: 9 floats a piece,
    // `rows` and `planes`: an int a piece (the primitives are the first of them). `refused`: the first piece that is a surface in a face whose other side is the cell across's (the world
    // trace does not walk the cells), -1 where none. The host waits once, for the counts.
    struct GasInput {
        const int* piece_i;
        const std::uint8_t* partial;
        const float* piece_p;
        const float* placement;
        const int* piece_first;
        const int* piece_face;
        const float* piece_frame;
        const float* cell_box;  // the cells' boxes (world.cell.f) and how many floats they are
        std::size_t box_floats;
        int cells, pieces;
    };
    struct GasRows {
        int opaque, partial, refused;
        float offset;
    };
    std::size_t gas_work_bytes(int pieces);
    GasRows gas_make_rows(const GasInput& in, char* work, float* corners, int* rows, int* planes);

    // The blocks of a launch that takes item after item (for_each_item): as many as `items` need, at most 16 a multiprocessor.
    inline int step_blocks(long long items, int block) {
        static int sms = 0;
        if (sms == 0) {
            int device = 0;
            cudaGetDevice(&device);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        }
        return static_cast<int>(std::max<long long>(1, std::min<long long>((items + block - 1) / block, 16LL * sms)));
    }

    // The step (docs/design.md, the steps). The slots take lines, a step at a time, until they are full or nothing can go on without a reading; then they are read.
    // `bound`: a number of lines that the step does not exceed (the launches' sizes).
    // take: the next step's lines (Lines::wave), made on the device from what the pool holds, the slots left and the camera: the paths from the top of the pool (taken
    // out of it), then the camera's lines from its next pixel of `total`, so that what the lines let go on fits the pool's soft capacity, a path giving `fan_a` paths
    // and a lattice of `fan_b` lines at most, a camera line the same, and a path `pass_room` places more for its walk's passes past smooth events (and the number of passes
    // the step may take, PP_PASS_LIMIT).
    void launch_take(const PathPool& pool, int* wave, int* step_counts, int total, int batch, int soft_capacity, int fan_a, int fan_b, int pass_room, int bound, cudaStream_t stream);
    // (`bound`: no more lines than that are taken, and the launches of the step are that size.)
    // start: the step's lines (the camera's of a picture of width x height lines from the scene's camera, its key from the stream, then the pool's paths) into the slots;
    // the camera's lines have their first events from the first hits of their pixels.
    void launch_start(const SceneView& scene, int width, int height, std::uint64_t stream_id, int max_steps, const FirstHits& first, const PathPool& pool, const Lines& lines,
                      const Events& events, int bound, cudaStream_t stream);
    // The walk of the last lines (programs/walk.cu __raygen__tail, docs/design.md): `tail_begin` before the launch of `threads` threads sets what the pool holds as its list and the slots it may
    // fill, `tail_end` after it makes the pool of what is left and what the threads gave back and writes the numbers a step's take does (Lines::wave).
    // A step known to take nothing (the slots are full): only the numbers the host reads are written.
    void launch_idle_step(int* wave, cudaStream_t stream);
    void launch_tail_begin(const PathPool& pool, int* wave, int batch, int soft_capacity, int fan_b, int threads, cudaStream_t stream);
    void launch_tail_end(const PathPool& pool, int* wave, cudaStream_t stream);
    // The lines of the step's slots whose events let the layout's lines go on, and the lamp connections of their lobes (kept until the slots are read): the events
    // the step's classify listed (a smooth glass or mirror a thread, the others a warp).
    void launch_spawn(const SceneView& scene, const Lines& lines, const Events& events, const PathPool& pool, const SplitRequests& split, const DirectionalRead& read, const Directional& prepared,
                      const SpawnWork& work, int bound, cudaStream_t stream);
    // The bytes of a record of the spawn's work (what a batch of events of the spawn holds is `capacity` records and their lists: spawn_work_bytes).
    std::size_t spawn_record_bytes();
    // Their lattices of lines, once the slots are read (ready and chart known): `early` false, every event that owes one and has not given it; `early` true (before the last
    // batch is read: its slots' values are made, not yet joined to the pixels), the events as many as PP_EARLY_ROOM lines hold, each marked as given (Events::given).
    void launch_spawn_lattice(const SceneView& scene, const Lines& lines, const Events& events, const PathPool& pool, const Samples& samples, const SplitRequests& split, bool early, int lines_each,
                              cudaStream_t stream);
    // The queues' counts of the slots read so far added to the frame's and cleared (what the reading's end does for all of them).
    void launch_queue_totals(const Queues& queues, int* wave, cudaStream_t stream);
    // The camera's list (FirstHits::order) from the first hits: the pixels whose first hit is a smooth material (smooth_material), then the others, each part in the tiles' order.
    // `scratch`: total ints, `bytes`: cub's temporary storage (scan_bytes of it).
    void launch_camera_list(const SceneView& scene, const FirstHits& first, int* scratch, char* storage, std::size_t storage_bytes, cudaStream_t stream);
    std::size_t camera_list_bytes(int total);
    // The slots read: their arrays cleared for the next fill and the numbers of the reading kept in Lines::wave.
    void launch_clear(const Lines& lines, const Events& events, const Picture& picture, const PathPool& pool, const Queues& queues, const SplitRequests& split, int* wave, cudaStream_t stream);

    void launch_add(float4* sum, const float4* other, int count, cudaStream_t stream);
    // The camera's lines of the slots put in the frame's arrays (the arrays may be null) and the kinds of the first events counted (24 counters).
    void launch_record(const Lines& lines, const Events& events, const Picture& picture, int* frame_klass, float4* frame_direct, int* frame_cell, unsigned long long* stats,
                       cudaStream_t stream);
    void launch_value(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, int from, cudaStream_t stream);
    // The first repetition of a repeated Flight read keeps the camera events' rows (device/lines.cuh Kept).
    void launch_keep(const Lines& lines, const Events& events, const Picture& picture, const Kept& kept, int from, cudaStream_t stream);
    // How many paths of the pool and filled slots belong to the repetition `rep` (two ints on the device).
    void count_repetition_items(const Lines& lines, const PathPool& pool, int rep, int* counts, cudaStream_t stream);
    void launch_scatter(const Lines& lines, const Picture& picture, const Targets& targets, float observed, cudaStream_t stream);
#ifdef BCU_CENSUS
    // The census build only: the slots' lines counted by class (11 classes of 10 counters) before they are scattered.
    void launch_census(const Lines& lines, const Events& events, const Picture& picture, unsigned long long* out, cudaStream_t stream);
#endif
    void launch_sample(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Samples& samples, float3 eye, float3 forward,
                       int from, cudaStream_t stream);
    // The lamp connections the spawn asked (launch_spawn), once traced: what gets through joins the event's line (Lines::extra).
    void launch_split_apply(const Lines& lines, const SplitRequests& split, int bound, cudaStream_t stream);  // (`bound`: the requests there can be)

    // The bytes of cub's temporary storage for a sort of `count` lines (Queues::sort_storage).
    std::size_t sort_storage_bytes(int count);

    // The sort stage. classify (a step): each of the step's lines' queue and patch (the entry piece and PatchSet::find of the event), the counts of the queues. sort (when
    // the slots are read): the first `n` slots in the order of (queue, cell); lines that no kernel reads get the class they are counted in. The range of each queue
    // in the order (Queues::range) stays on the device.
    // At the step: the events whose spawn needs the patch (a rough surface or a coat); the lists of the spawn and the lattices owed.
    // The shell control's kernel after a step's walk: a thread a line the walk listed (`Lines::shell_list`), `bound` the step's size at most.
    void launch_shell(const SceneView& scene, const Lines& lines, const Events& events, int bound, cudaStream_t stream);

    void launch_classify(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const PathPool& pool, const DirectionalRead& read, int bound,
                         cudaStream_t stream);
    // When the first `n` slots are read: all the others.
    void launch_classify_late(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, int n, cudaStream_t stream);
    // The slots from `from` to `from + n` sorted (the others' queues are read already).
    void run_sort(const Lines& lines, const Queues& queues, int from, int n, cudaStream_t stream);

    // The registers and the local memory (bytes a thread) of the kernels the direct stage's pairs go through, one line printed.
    void print_direct_frames(std::FILE* out);
    // The largest frame (bytes of local memory a thread) of the direct stage's kernels.
    std::size_t direct_largest_frame();

    // The bytes the direct stage's scan of the lines' flags needs for `lines` lines (DirectEvents::scan_storage).
    std::size_t direct_scan_bytes(int lines);

    // Counting build: what classify_kernel did (per event: lookups, cycles), printed and zeroed; nothing in the normal build.
    void print_classify_counters(std::FILE* out);
    void print_directional_counters(std::FILE* out);

    // One kernel a queue, launched for all the lines a wave can hold: the threads past the queue's range (Queues::range) return at once.
    void launch_diffuse(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Kept& kept, cudaStream_t stream);
    void launch_sky(const SceneView& scene, const Lines& lines, const Picture& picture, const Queues& queues, cudaStream_t stream);
    // (`from`: where a reading's slots start that are not read yet.)
    // The events of the directional queue a step (late false: the surfaces whose spawn needs the mask) or a reading (late true: the others) holds: prepared into `prepared` and
    // `read` (a place a slot: the surface, the rough law, the route, the chart's corners), then read once by one kernel (the lobes' mask, scales and facts, and the row by the path that
    // answers). launch_directional: what is left of the reading, the rows a later repetition takes from the first one's.
    void launch_prepare(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Directional& prepared, const DirectionalRead& read,
                        const Kept& kept, int bound, bool late, int from, cudaStream_t stream);
    void launch_directional(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Kept& kept, cudaStream_t stream);
    // The bytes of a slot's prepared law and chart corners (the host places the arrays in the scratch memory; the types are the device's).
    std::size_t rough_prepared_bytes();
    std::size_t corners_bytes();

    // The Flight reader's calibration of one repetition (compose_broad): the samples of the picture's pixels correct `result` (one float4 a pixel). It
    // stands the samples on the lattice cubes of two hash tables (cubes, nodes) and refuses by name a picture whose node keys do not fit 62 bits.
    struct CalibrationStats {
        long long samples, entries, nodes;
    };
    // Its memory is given once (`scratch`, calibration_scratch_bytes long, the memory the direct stage uses between waves); tables that fill are made larger from the device.
    CalibrationStats run_calibration(const SceneView& scene, const SampleSet& samples, float4* result, int width, int height, char* scratch, std::size_t scratch_bytes, cudaStream_t stream);
    std::size_t calibration_scratch_bytes(int count);

    // Traces `count` segments (Segments): the share that gets through each, written to segments.result (the OptiX launch of the host).
    using TraceFn = std::function<void(const Segments&, int count, cudaStream_t)>;

    // Launches `count` draws of the sky's broad part from draws.first (the OptiX launch of the host): the bits of their visibility are written to draws.bits.
    struct SkyDraws;
    using SkyFn = std::function<void(const SkyDraws&, int count, cudaStream_t)>;

    // The direct stage over the camera events (DirectEvents): selects the events it reads into the queue and runs the direct term over
    // it, its pair queues in at most `budget` bytes (a batch of events at a time); returns the queue's length. The per-line results are in queue.mapped / queue.counts (a line each).
    // Its memory is given once (`scratch`, direct_scratch_bytes long): nothing is allocated inside the frame.
    // Returns how many times it made the host wait for the device (none where the scene has no ramp that needs the receiver's own shadows).
    int launch_direct(const SceneView& scene, const Lines& lines, const Events& events, const Picture& picture, const Queues& queues, const Kept& kept, const DirectEvents& queue,
                      std::size_t budget, bool count_work, const TraceFn& trace, const SkyFn& sky, Profile* profile, char* scratch, std::size_t scratch_bytes, cudaStream_t stream);
    std::size_t direct_scratch_bytes(const SceneView& scene, int max_events, std::size_t budget);

}  // namespace bcu
