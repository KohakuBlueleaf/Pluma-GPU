// The camera's lines and the first events they find, as structures of arrays in device memory (docs/design.md 3).
// Vectors are float4 so three components are read in one load; the fourth holds a scalar that goes with them.
#pragma once
#include <cstddef>
#include "src/read/physics/math.cuh"

namespace bcu {

    // The ints of a line's work row: the CPU's twelve counts of the direct term and the map look-ups' counts after them.
    constexpr int WORK_ROW = 32;

    // What a line's walk ended with (the first answer of the cells that is not a pass).
    enum Kind : int { KIND_NONE = 0, KIND_EVENT = 1, KIND_ENDED = 3, KIND_NO_RAYS = 4, KIND_EMPTY_SPACE = 5, KIND_SHELL = 6 };

    // The bits of a path's `flags` (reader.cpp Packet).
    enum PathFlag : int {
        PF_READER = 1,         // the line is a reader's line (an event of it is read by the field row, not walked on)
        PF_CONNECTED = 2,      // its unreflected light was taken by connection and nothing has turned it since
        PF_MAPPED_TAKEN = 4,   // the light of the sources that have a map was taken by the map at the last event
        PF_RAY_ONLY = 8,       // the line goes on as a ray-only line (it reads no field)
        PF_SLOTS_ONLY = 16,    // the line only gives the discrete term of a lattice's other slots
        PF_LATTICE_SPENT = 32, // a lobe's lattice has gone on the path already
        PF_OBSERVE = 128,      // a ray-only line of the Flight reader that gives the calibration the broad row it meets (observe_broad)
        PF_SHELL = 256         // the shell control is pending (shell > 1): a lattice line that may be stopped at its first face crossing (device/shell.cuh); cleared at its first answer
    };

    // How a line starts (Line::Start): from the camera (inside its cell or in empty space, the key mixed once at the first meeting) or leaving a
    // piece of the cell it is in (the key mixed at every cell it enters, as the reader's loop does).
    enum LineMode : int { LINE_CAMERA = 0, LINE_LEAVE = 1 };

    // What the shell rule counted (reader.cpp ShellWork, the incoming entry of the exit face and the outgoing entry of the next region): entries located (a face and a point held), found (an entry holds
    // the point), trials (the control was valid: a draw was made) and stops (the line ended there).
    enum ShellStat : int { SS_IN_LOCATE = 0, SS_IN_VALID, SS_IN_TRIALS, SS_IN_STOPS, SS_OUT_LOCATE, SS_OUT_VALID, SS_OUT_TRIALS, SS_OUT_STOPS,
                           SS_LISTED, SS_CANDIDATES, SS_SMOOTH, SS_COUNT };  // (the lines the step's walk listed for the rule; all that were listed; of them the ones whose first answer is a smooth event)

    struct Lines {
        int count;        // the length of the arrays: the most lines the slots hold (the slots in use are wave[W_FILLED])
        const int* wave;  // device: the slots in hand and the counts of the frame (WaveField)
        float4* origin;   // world start of the line (w unused)
        int* start_cell;  // the cell it starts in (-1: in empty space)
        int* start_piece; // LINE_LEAVE: the cell's local number of the piece it leaves
        int* mode;        // LineMode
        int* steps;       // the cells' answers the line's path has had before this wave (the read's `steps` count)
        int* chain;       // the consecutive events of a transmitting body's surfaces before the line's first answer (a pass resets it)
        // The state of the path the line is on (reader.cpp Packet): its weight and the share of the pixel it carries, the events it has had, the
        // read's own flags (PathFlag), the pushes, the share of a hit of a lamp that the line keeps, and the gain of the roulette of its branches.
        float4* weight;
        float4* extra;  // light the line's path has already put on its pixel (the shell's control term): added as it is, not times the share
        int* shell_stats;  // the shell rule's counts (ShellStat), added by the walk
        int* shell_list;   // the lines of the step that wait for the rule (device/shell.cuh): their slots, SS_LISTED of them
        float* share;
        int *events, *flags, *pushes;
        float *hit_share, *branch_gain;
        std::uint64_t sample;  // the first repetition of the read: the keyed numbers of a line's events are drawn from (stream, sample + the line's repetition, key, purpose)
        int* rep;              // a line's repetition (from 0): the line's path carries it from its camera line (Packet::rep); the open repetitions are two at most, the buffers of a line's light and sample are those of rep % sets
        int camera_rep;        // the repetition the camera's lines taken now belong to (the steps' start kernel)
        int sets;              // the sets of buffers the open repetitions use (1: none overlap): a line's are those of rep % sets
        float4* direction;  // world direction (w unused)
        std::uint64_t* key;
        int* pixel;
        std::uint64_t* stream;  // the pixel's stream (the numbers drawn at its events are keyed by it, the sample and the event's key)
    };

    // The sample of the keyed numbers of the line q: the read's first repetition and the line's.
    BCU_FN std::uint64_t line_sample(const Lines& lines, int q) { return lines.sample + static_cast<std::uint64_t>(lines.rep[q]); }

    // The first event of each line (index = line). Positions are in the frame of the cell that found it.
    struct Events {
        int* kind;
        int* cell;
        int* piece;     // the cell's local piece number
        int* back;      // 1: the back of the piece was met
        int* steps;     // the cells' answers the line's path has had up to and with this one (the camera's first event: 1)
        int* chain;     // the consecutive events of transmitting surfaces up to and with this one
        int* ready;     // Flight: the event's row is the complement's (1 a diffuse patch's fit, 2 the directional projection, 3 the arriving and leaving vectors); 0 not
        int* chart;     // Flight: the chart of the patch of a ready event
        int* given;     // 1: the lattice of lines the event owes was spawned before its reading (the lattices of the last batch, src/host/read_gpu.cpp)
        int* rough;     // a rough event's lobes that go on as lines: bit 0 the reflections' lobe is narrow, bit 1 the diffuse one, bit 2 the reflections are a branch
        float* length;  // the distance from the start of the answer's segment in the cell to the event (a body's volume is taken over it)
        float4* point;  // cell frame, w: distance from the camera
        float4* world;  // world point, w unused
        std::uint64_t* key;  // the line's key at the event (mixed at every cell it crossed): what the event's keyed numbers start from
    };

    // What became of an event: ROW_READ is a value; the others are the classes left to later parts.
    enum RowClass : int {
        ROW_READ = 1,         // a uniform patch read by the surface fit
        ROW_READ_PRODUCTS = 2,  // a uniform patch the fit holds no mass for: read by the products (reader.cpp read_row)
        ROW_NO_PATCH = 3,     // no patch holds the point: the base's answer (the CPU's line by lines)
        ROW_DIRECTIONAL = 4,  // a patch of squares of the metallic-roughness law with no surface fit: the whole response row
        ROW_PARTIAL = 5,      // a partly covered or alpha-tested piece: its coverage is not read yet
        ROW_COMPLEMENT = 8,   // Flight: the complement of the first flight (a ready event)
        ROW_NOT_EVENT = 6,    // the line's first answer is not an event (an emitter, empty space, the end)
        ROW_COATED = 7,       // a patch of squares under a clear coat
        ROW_GLASS = 9,        // a transmitting surface: its lines are the sharp part
        ROW_MIRROR = 10,      // a mirror: its line is the sharp part
        ROW_SKY = 11,         // the line left the scene: the radiance of the environments it looks at
        ROW_SKY_LAMP = 12,    // the line left the scene and the empty space has a lamp the device does not read yet
        ROW_LANDED = 13,      // a patch of squares read by the surface fit of its leaving row
        ROW_NARROW = 14,      // a patch of squares with a narrow lobe or a branch: lines carry part of it
        ROW_RESPONSE = 15     // a patch of squares read by the response row: the lobes' draws times the arriving field
    };

    // The picture of the lines (index = line): the value of the field part and the class of the read (device/read.cuh).
    struct Picture {
        float4* value;
        float4* broad;  // Flight: the row a ray-only line observes for the calibration (value x share x weight is added to the sample's continuation)
        int* klass;
    };

    // The calibration's sample of a pixel (backend/read/spatial/transport.hpp SpatialSample, the fields compose_broad reads): the first event's
    // cell, chart, point (cell frame) and area weight (`a`), the complement row, and the broad row the ray-only line observed. Buffers of the
    // picture's size, reused by every repetition.
    struct SampleSet {
        int* cell;          // -1: none
        int* chart;
        float4* local;      // the point in the cell's frame, w: the area weight of the sample (area())
        float4* field;      // the complement row of the first event times the share (what the pixel's value holds of it)
        float4* continuation;  // the observed broad rows
    };

    // The most repetitions open together (each with its own pixels and calibration samples).
    constexpr int OPEN_MOST = 3;

    // Where the light of a line goes: the pixels of its repetition (the calibration corrects them before they join the mean) and, for the Flight reader, the calibration's continuation (null:
    // none); two sets, the line's repetition % sets.
    struct Targets {
        float4* pixels[OPEN_MOST];
        float4* continuation[OPEN_MOST];
    };

    // Two sets: the repetitions r and r + 1 may be open together (the steps of r + 1 walk what r has left); a line of repetition r uses the set r & 1.
    struct Samples {
        SampleSet set[OPEN_MOST];
    };

    // What a repeated Flight read keeps of a camera line's first event for the later repetitions (the fixed part of the read: the event's row is a function of the solved
    // field and the pixel, none of a draw). The first repetition writes it (reuse 0); the later ones take the row, the readiness and the chart from it instead of reading the
    // event again (the event itself is found again from the first hits). Arrays of the picture's size, none (null) for one repetition. Bytes a pixel: 16 + 4.
    struct Kept {
        float4* field;  // xyz: the row of the event (before the direct term); w: the readiness (Events::ready, 1 to 3) as an int's bits, 0: nothing kept
        int* chart;     // the chart of the event's patch
        float4* direct; // the mapped lamps' light of the event (a pair's values and their lines shares), where the scene's mapped light is fixed (SceneView::fixed_direct_possible), else null; w: 1 where kept
        int reuse;      // 1: there are later repetitions (a line whose repetition is not the first takes what is kept; the first one's lines keep)
    };

    // The most lines a step has to be counted as one of the last lines (the camera's are used up and the step takes all the pool holds): the profile's account of the tail, W_LAST. The walk
    // does not depend on it.
    constexpr int LAST_LINES_MOST = 16384;

    // The steps' walk: a launch of WALK_THREADS threads an SM, each taking WALK_RUN lines at a time from the step's list until it is empty (a thread that is done takes the next line). Round 27 sweep on a 3090
    // (read ms of blog_spheres, workshop, reading_room, arcade; runs of 1, 4 and 16 lines; 512 to 4096 threads an SM): a run of one line was the best (4 and 16 lines cost 10 to 40 %: the lanes of a warp
    // no longer take neighbouring lines), 2048 threads an SM the best of the widths.
    constexpr int WALK_RUN = 1, WALK_THREADS = 2048;

    // A line goes on past smooth events (glass, mirror) at most SMOOTH_PASSES times in a launch. Round 21 sweep on a 3090, sum of the read ms of reading_room, workshop and blog_spheres
    // (medians of 3): B = 4: 269, 8: 257, 16: 253, 32: 258 (out/rounds/r21sweep). `--passes` sets another number. The places a pass takes in the pool (a glass's second branch) are counted by take_kernel: PASS_ROOM places for each line of a step, and
    // what a step leaves unused of the pool's soft capacity (PP_PASS_LIMIT).
    constexpr int SMOOTH_PASSES = 16;
    constexpr int PASS_ROOM = 1;

    // The walk of the last lines (programs/walk.cu __raygen__tail): launched when the camera's lines are used up and the pool holds LAST_LINES_MOST paths at most. A launch index walks
    // a path and its descendants: the first child goes on in the thread, the others wait on a stack of TAIL_STACK paths of the thread (what does not fit goes to the pool), and it
    // walks at most TAIL_EVENTS answers (a path not done goes back to the pool). TAIL_ROUGH: a bit of Events::rough that says the event's lobes' mask was made by the tail's thread and
    // the directional read of the reading is still to read the event.
    constexpr int TAIL_STACK = 8;
    constexpr int TAIL_EVENTS = 256;
    constexpr int TAIL_ROUGH = 1 << 30;

    // The counting build of the tail (BCU_TAIL_COUNTERS): what a thread of the walk of the last lines did, written when it ends. cycles: the trace (closest), the walk's rest (the
    // event, the smooth passes), classify, lobe_pass_solo, the spawn (smooth_children or spawn_solo), the thread's whole time. depth: the longest chain of events (passes and lines)
    // from the path the thread took from the list to a line it walked (a child that went to the pool starts again at 0). stack_taken: paths taken from its own next/stack, list_taken: from the list.
    struct TailRecord {
        unsigned long long cycles[6];
        int passes, traces, lines, depth, stack_taken, list_taken, next_taken, lane, sm, launch, rough_events, smooth_events;
    };
    enum TailSection : int { TS_TRACE = 0, TS_WALK, TS_CLASSIFY, TS_LOBE, TS_SPAWN, TS_TOTAL };

    // Where an event is read: the queue of its class (a kernel each), or none with the class it is counted in.
    enum Queue : int { Q_UNSET = -1, Q_NONE = 0, Q_DIFFUSE = 1, Q_DIRECTIONAL = 2, Q_SKY = 3, Q_COUNT = 4 };

    // The slots of the lines: where each starts, which way, and the key that decides its ties.
    // The slots in hand (device memory, written by the step's first kernel): `filled` of them are taken since they were last read; the step in hand took `step` of them
    // from `at` on, the camera's first `camera` (the pixels from `first`), then the paths taken from the pool at `from`; `next` is the camera's next pixel. The rest
    // are counts of the frame: the steps, the readings, the slots they held, the paths taken, the most lamp connections the slots held, whether the step is of the last
    // lines (the camera's are used up and the step takes all the pool holds: the walk goes on past smooth events), the events of each queue.
    enum WaveField : int {
        W_FILLED = 0, W_AT, W_STEP, W_CAMERA, W_FIRST, W_FROM, W_FROM1, W_P0, W_NEXT, W_STEPS, W_FLUSHES, W_FILL_SUM, W_PATH_LINES, W_SPLIT_MOST, W_LAST, W_QUEUED, W_COUNT = W_QUEUED + Q_COUNT
    };

    // The queues of the classes (Queue): the queue each line is in and its patch, the sort key and the lines in the
    // order of the sort (the queue, then the cell), and the count of each queue.
    struct Queues {
        int* queue_of;
        int* patch_of;
        unsigned* key;
        int* order;
        int* counts;
        int* range;               // device: the first place of each queue in `order` and its lines, two ints a queue (written after the sort)
        int* scratch_index;       // the lines' numbers before the sort, `count` ints
        unsigned* scratch_key;    // the sorted keys (unused after the sort), `count` unsigned
        void* sort_storage;       // cub's temporary storage
        std::size_t sort_bytes;
    };

    // The events of the directional queue prepared into arrays, one entry a queue position: the law's frame, the front frame of the piece,
    // the line's direction, the point, the base colour with the metallic factor, the roughness, the handle's word and the flags (1 back,
    // 2 shaded).
    struct RoughPrepared;
    struct Corners;
    // The records of the layout's spawn (src/stages/spawn.cu): one a slot of the batch of events a launch takes, `capacity` at most, and the lists of the next parts (the records
    // whose slot reads the proposal's floor, and for each side of a lobe's lattice the records whose draws that side has). counts: the records, the floors, then the lists of each side.
    struct SpawnRecord;
    constexpr int LATTICE_SIDE_MAX = 8;
    constexpr int KEY_COUNT_MAX = 16;   // the most a key of the local quality (gd, gs, dq) may count here
    constexpr int LOBE_SLOTS_MAX = 16;  // the most lines of a lattice an event may let go on (the key lobes)
    constexpr int LOBE_RECORDS_MAX = 3;  // the most narrow lobes an event has (a record each)  // the most draws a side of a lobe's lattice may have (the draw kernels are launched for every side up to the scene's largest)
    enum SpawnCount : int { SW_RECORDS = 0, SW_FLOORS = 1, SW_DRAWS = 2, SW_COUNT = SW_DRAWS + LATTICE_SIDE_MAX };
    struct SpawnWork {
        SpawnRecord* record;
        int *counts, *floors, *draws;  // floors: `capacity` x `fan` places; draws: LATTICE_SIDE_MAX lists of `capacity` x `fan` records each
        int capacity;  // the events a round takes (the spawn's batch)
        int fan;       // the records an event makes at most (a narrow lobe each: 1 where the keys give an event one slot)
    };
    // The bit of an entry of the warp spawn's list that says the directional read prepared the event's rough law at its slot (the spawn loads it instead of making it).
    constexpr int LAW_PREPARED = 1 << 30;
    struct Directional {
        float4 *law_t1, *law_t2, *law_m, *front_t1, *front_t2, *front_m, *along, *point, *base;
        float* roughness;
        std::uint64_t* word;
        int* flags;
        RoughPrepared* law;  // the rough law prepared once an event by the thread that prepares it (the directional queue's; null where nobody reads it)
    };

    // What the preparation of a directional event finds and the read uses (one entry a slot; the arrays of `Directional` hold the surface): the paths that may answer the
    // event, the chart's corners at its point, and the lists of the step's events the read takes (counts: how many).
    struct DirectionalRead {
        int* route;  // what the event's preparation found of the paths that may answer it (directional.cu ROUTE_*), and the landed state of its patch
        int* counts;  // counts: the step's directional, smooth and warp-spawned events (places 3, 4, 5), and the step's directional events of 16 draws or fewer (place 9: two of
                      // them share a warp; that list is filled from the end, `capacity` places); the same two lists of the events no chart may answer (places 6 and 7)
        int* list_step;    // the slots of the step's directional events that a chart may answer (the mask kernel's items)
        int* list_plain;   // the slots of the step's other directional events (the same kernel without the chart's code)
        int* list_smooth;  // the slots of the step's smooth glass and mirror events (the thread spawn's items)
        int* list_warp;    // the slots of the step's other events that can give lines (the warp spawn's items)
        int capacity;      // the places of each list
        Corners* corners;  // the chart's corners at the event's point (one a slot, made by the thread that prepares the event; `used` 0: none)
    };

    // The events of the direct stage (a queue of events, each with its own point, side, handle, weight, key and origin): the surface as
    // the directional queue holds it, the world point, the weight the direct term is taken with, the key, the coverage, the kind of
    // kernel (DirectKind) with bit 4 the reflected lobe is wide, the origin (0 a camera event, 1 an event of a reader's line) and the
    // line the event belongs to. Out: the sum over the pairs and, a pair each, how many were done, pending, over the device's capacity.
    struct DirectEvents {
        Directional surface;
        float4 *world, *weight;
        std::uint64_t sample;  // the first repetition of the read (an entry's line adds its repetition: sample_of)
        const int* line_rep;   // Lines::rep
        std::uint64_t *key, *stream;
        float* cover;
        int *kind, *origin, *line, *cell;
        float4* mapped;
        int4* counts;  // x done, y pending, z over capacity, w the reason the event is not in the stage (0: it is)
        int* work;     // WORK_ROW ints a line: the work of the pairs (the CPU's twelve statistics, then the map's, see pencil_pairs.cuh)
        int* queued;   // the count of entries
        // The entries are made in the order of the lines (a flag a line, scanned): neighbouring lines are neighbouring entries.
        int* rank;
        char* scan_storage;
        std::size_t scan_bytes;
    };

    // The segments whose transmittance is asked (general_transmittance): the world start and target, and the share of the light that gets through.
    struct Segments {
        const int* count;  // on the device: the segments asked (a launch is made for as many as can be, and the threads past this return)
        int capacity;
        float4 *start, *target;
        float* result;
    };

    // What a pair's visibility line carries: the contribution it adds to its event's sum where the line passes (times the share that gets
    // through), the event's line and the segment's end points (Segments).
    struct LineRequests {
        float4* contribution;  // w unused
        int* line;
    };

    // The lamp connections of a narrow lobe's line (Reader::run split_surface): the segments to a source's point with the contribution they add to the
    // event's line (the share and the weight of the path, the lobe's share of the light) where they pass. One a source an event at most.
    struct SplitRequests {
        Segments segments;
        float4* contribution;  // w unused
        int* line;
        int* count;
        int capacity;
    };

}  // namespace bcu
