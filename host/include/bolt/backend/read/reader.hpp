// The read on unified cells (docs/implementation.md 7.1, formulation 9.3.1): from the solved field
// to a pixel. THE ROUND'S CENTRAL RULE: the solved field holds ALL the light, the sources' first
// flight too, and the light of a source is added exactly once for every class of path. An event whose
// arrival is READ from the field (the camera's event at push = 0, a fragment of the first pass, the end
// of a pushed line) takes the emission it gives and its row times the solution and NOTHING beside it
// (no map, no connection). An event the weight is PUSHED through (push >= 1: the camera's event, a
// fragment of a later pass, a reader's event) takes the sources' emission term itself, by the lamp
// end's maps or by connections (a source with no `toward` by the lines that meet it), and its field
// part by the gather over the frame's fixed lattice of directions (a raster of fragments) or by a
// lattice of lines; a line that turns (a mirror, a refraction) takes the sources anew at its next
// event. A camera line carrying radiance is carried from cell to cell; at an event it goes on along the
// event's ray lines. The read knows the cells only as unified cells: no scene, no kind, no albedo.
#pragma once

#include "bolt/xport/access.hpp"
#include <algorithm>
#include <array>
#include <optional>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/connect.hpp"
#include "bolt/backend/read/gather.hpp"
#include "bolt/backend/read/inputs.hpp"
#include "bolt/backend/read/lights.hpp"
#include "bolt/backend/read/reconstruct.hpp"
#include "bolt/backend/read/stats.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {
    namespace read2 {
        struct Wave;
    }

    // Visit disjoint cell-local chords in world ray order with the RGB transmission
    // from the receiver to each chord. Does not call the row or launch a new ray.
    void visit_medium_chords(const Carrier& carrier, const std::vector<std::pair<int, MediumBoxes>>& media, Vec3 x,
                             Vec3 direction, Real length,
                             const std::function<void(int, Vec3, Vec3, Real, Colour)>& visit);

    // How a cell's event gives its field part: by the lattice of lines (every cell has
    // it) or by its row times the solution (a cell whose row points only at private
    // unknowns or products, or any row where `bare_rows` is set).
    enum class ReadMode { LINES, ROW };

    // How an event the weight is PUSHED through takes the sources' emission term (formulation 9.3.1: the
    // solved field holds all the light, so an event whose arrival is read from it takes nothing more):
    // MAP the lamp end's visibility map looked up at the event's point for a source that has maps, a
    // connection from the event for the others; CONNECT a connection for every source (the reference).
    // A source with no `toward` is taken by the lines (its emission is counted where a line meets it).
    enum class ArrivalMode { MAP, CONNECT };

    // How a camera event's field part is gathered in the expanded read (ReadOptions::push >= 1):
    // by the cell's own lines (the reference realisation: a lattice of draws, each carried to its
    // next event) or by the frame's fixed lattice of directions and one layered parallel raster
    // a direction (gather.hpp).
    // RANK uses the same cell callbacks and packet paths as LINES, with a shifted rank-one
    // lattice in the cell's sample square. No radiance or visibility is shared across events.
    enum class GatherMode { LINES, RASTER, RANK, ANGULAR, SHARED, SPLIT };
    struct SiteBatch;
    struct SpatialSample;
    // How a solved field is observed, independent of the direction quadrature.
    enum class ReadStrategy { RAY, FIELD, FLIGHT, HYBRID };

    // The form of the gather's sum over the direction nodes (implementation 7.1.1), each a value of the key
    // `gform`, tested separately: POINT a node stands for the value along its centre (the form of the first
    // write); SHARE a node cut by one edge of a nearer object takes the share of its solid angle on each side
    // (exact for one straight edge); LEVELS a cut node is replaced by its four children of the lattice of twice
    // the side, each by its own raster; LINES a cut node sends `gather_m` x `gather_m` regular lines inside its
    // solid angle, each carried to its next event. A node SHARE cannot decide (two edges, a change into
    // nothing, a marked fragment across) goes to LINES.
    enum class GatherForm { POINT, SHARE, LEVELS, LINES };

    // How a node is found cut (LEVELS and LINES): MAP geometrically (in the node's raster the first fragment
    // beyond the point and its neighbours' are not one surface at one depth: the test of the lamp's maps for a
    // lattice cell that cannot be decided); VALUE by the read's inequality (the node's value differs from a
    // neighbouring node's by more than `e` times the event's gathered sum).
    enum class GatherDetect { MAP, VALUE };

    // The name of the product of a cell that carries the arrival at its patches (the contract of a
    // kind that computes its operator by the formula): the WHOLE arrival, each light once (the
    // solved field holds all the light: the lamp is the solve's initial value).
    constexpr const char* ARRIVAL_FIELD = "arrival_field";

    // The counts and the choices of a read. The defaults are stated HERE, once (the program's key table
    // takes them from a default-constructed ReadOptions); max_events and max_steps are the SCENE's (the cut of
    // its largest albedo, `walk_cut`, which the read cannot know): 0 means not set and the reader refuses it.
    class DirectObservation;
    struct FrameResult;
    // The retained frame must remain alive and immutable until the last read.
    std::shared_ptr<const DirectObservation> make_observation(const FrameResult& frame);
    struct ReadOptions {
        ReadStrategy strategy = ReadStrategy::RAY;
        bool chart_read = true;
        bool flight_lines = true;
        bool spatial = true;  // additional field reconstruction, not the row's own reconstruction
        // The boundary between field and rays (section 7): 0 never reads (path tracing
        // through the cells), infinity reads at the first face (the bare field). The
        // default 0.02 is the fraction of the reader's own light at which a bin's outline
        // is not seen on the hand-written rooms (the knob stays).
        Real e = 0.02;
        // The lattice of lines at a camera event is g x g; the lattice of points a
        // source at a camera event is g_direct x g_direct.
        int g = 4, g_direct = 4;
        // The lattice of points a surface source (a lamp of triangles with no light map) at a line that goes on from
        // an event: g_direct_surface x g_direct_surface, one point a source when 1. The key `gs`.
        int g_direct_surface = 1;
        // The draws of the broad part of a source at an event (`Source::toward_broad`, used where the sky has no
        // pencils): a power of two from 4 to 256, independent of g. The key `skyn` of the programs.
        int sky_draws = 16;
        // A path is cut after this many events and this many answers.
        int max_events = 0, max_steps = 0;
        // The most events a path of the READ has, counted from the camera's event (the key `me`): the last event is
        // read as any other and what it would have spawned is lost. Only the read's: max_events is the scene's and
        // is shared with the solve, which this does not touch. 0: no cap of its own, the scene's bound.
        int max_read_events = 8;
        // The expansion of the read by look-up (7.1): how many integrating events the pixel's
        // weight is pushed through, by lines, before the solved values are read. 0: the row of the
        // camera's own event (the raster alone); 1: the g x g lines of the camera's event read the
        // rows of the events they meet; 2 and more: each goes on by one draw an event.
        int push = 1;
        // The realisation of the expansion (push >= 1), and for GatherMode::RASTER: the lattice of
        // directions is `gather_k` x `gather_k` nodes on each face of the direction cube (6 k^2
        // nodes); the raster's cells a side `gather_cells` (0: the rule of Reader::build_gather, the
        // raster cell the footprint of the median pixel, capped at 256); the fragments kept at most
        // `gather_max_fragments` (more: the gather is not used, the lines are); `nodes` the points
        // the gather is evaluated at, 0: every pixel's own point, m: a lattice of m x m points on a
        // visible patch, interpolated to the pixels (the value of an event is made once and shared).
        GatherMode gather = GatherMode::SHARED;
        int spacing = 8, lobes = 4;
        int shell = 1;  // maximum inverse continuation probability; 1 keeps every sample
        bool exchange = false;
        GatherForm gather_form = GatherForm::POINT;
        GatherDetect gather_detect = GatherDetect::MAP;
        int gather_m = 2;
        int gather_k = 4, gather_cells = 0, nodes = 0;
        // The form of an area lamp's direct term at an event the weight is pushed through (the sum
        // over the lamp's own face bins, lights.hpp DirectForm; the keys `dform` and `dm`).
        DirectOptions direct;
        long gather_max_fragments = 40000000;
        // The run's key of the random numbers.
        std::uint64_t stream = 0;
        // By cell: its mode (empty: LINES everywhere).
        std::vector<ReadMode> mode;
        // A row on in-entries is the bare field at the surface itself (t = 0): taken
        // only when this is set (the diagnostic).
        bool bare_rows = false;
        // The short cut of the CLASSICAL lines read (read=lines, e > 0, the sources as rays; off by default):
        // there the field holds mixed light only, so a line that has read it goes on as a ray-only line for
        // the never-mixed light; it is not carried on where `ReadInputs::never_mixed_landed` says no
        // never-mixed light lands on the entry it read (it equals the general path within noise). The
        // read by look-up never reads the field in flight and has no use for it.
        bool skip_ray_only = false;
        // The read by look-up (`sample_meeting`): the realisation of the line-carried arrival,
        // and whether an in-entry is read through the reconstruction (reconstruct.hpp) or as one
        // value an entry (the comparison).
        ArrivalMode arrival = ArrivalMode::MAP;
        bool reconstruct = true;
        // The reconstruction at a part's edge: the held value (the comparison) or the limited linear
        // extrapolation (reconstruct.hpp).
        Reconstruction::EdgeMode edge = Reconstruction::EdgeMode::EXTRAPOLATED;
        // Sharp-branch sampling only; zero enumerates all branches.
        Real branch_target = 1e-3;
        // Optional predictor for the untouched primary diffuse integral only.
        std::shared_ptr<const DirectObservation> observation;
    };

    // What the camera's pencil gave for one line (docs/implementation.md 7.2): its first
    // meeting, so that the read starts there and walks no cell before it.
    struct FirstMeeting {
        Vec3 origin{}, direction{};
        // The cell of the first meeting, or -1: the line leaves every region.
        int cell = -1;
        // The line enters `cell` by `face` at face coordinates `st` and the world point
        // `point` (the read asks the cell from there); false: the line starts inside `cell`,
        // or the pencil had no entry and the line is walked from the camera.
        bool entered = false;
        int face = -1;
        Vec2 st;
        Vec3 point{};
        Real distance = 0.0;
        // The camera's cell (the line starts inside it), or -1.
        int inside = -1;
        std::optional<std::uint64_t> visibility_hint = std::nullopt;
        // What the stage proved for the event the line first meets (7.3); absent where nothing was.
        SkyEvent sky{};
    };

    // Bound to the same carrier, assembly and retained solution as the reader.
    // A failed point query must leave the ordinary rank lattice intact.
    class DirectObservation {
    public:
        virtual ~DirectObservation() = default;
        virtual bool matches(const Carrier&, const ReadInputs&) const = 0;
        virtual ObservationBuild build_cost() const { return {}; }
        virtual bool evaluate(const FirstMeeting&, int, Vec3, const DiffuseSurfacePoint&, Colour&,
                              ObservationQuery&) const = 0;
    };

    class Reader {
        friend struct xport::Access;
    public:
        // Export hook (the device's direct term is compared with it): called for the camera's event of a line with its key, the
        // direct light of the sources without a map (connections) and of those with a map, each per unit weight, and what the
        // maps' direct term added to the statistics there (support triangles, clip edges, box tests, boxes skipped, support requests and
        // successes, area draws and proposals, patches lit / in shadow / mixed, bin visibility lines).
        mutable std::function<void(std::uint64_t, const Colour&, const Colour&, const std::array<long long, 12>&)> direct_hook;

        // The carrier's cells and `inputs.scene`, the assembly of those same cells in the
        // same order, must outlive the reader.
        Reader(const Carrier& carrier, const ReadInputs& inputs, const ReadOptions& options);

        // One sample of pixel (i, j) (the camera line through the pixel's centre); the
        // counts are added to *stats.
        // `tally` (if given) gets the field's term (c) of the reads of the field by the rule.
        Colour sample(const CarryCamera& camera, int i, int j, int s, ReadStats* stats,
                      LookupTally* tally = nullptr) const;

        // THE SKY'S CERTIFICATES AT THE CAMERA'S FIRST EVENTS (7.3). The first events of the camera's lines
        // 0 .. lines - 1 (`meeting(q)` the first meeting of line q, as the picture gives it to the read) are
        // walked to once, with the keys the read uses; for each that takes the sources' light by the maps the
        // sky beams entered for it are proven in bulk. What is proven for line q is `event(q)`, to be put in
        // its FirstMeeting; the counts and the time go to *stats.
        class SkyFirstEvents {
        public:
            SkyEvent event(int line) const;

        private:
            friend class Reader;
            // By line, the place of its event (-1: none), and by event its identity and its bits.
            std::vector<int> of_line;
            std::vector<int> cell;
            std::vector<Vec3> point;
            std::vector<std::uint64_t> key;
            SkyCertificates bits;
        };
        SkyFirstEvents certify_first_events(int lines, const std::function<FirstMeeting(int)>& meeting,
                                            ReadStats* stats) const;

        // What a Flight read of one camera line keeps of its first repetition for the later ones: the
        // line's first event and the arrival read at it, and the light of the sources' maps there where that is
        // fixed too. All of it is a function of the solved field and of where the line starts, none of a draw. The
        // caller owns one for each fine camera line of a picture (176 bytes each, none when there is one
        // repetition); the first repetition fills it, the later ones read it, the one thread that reads the line
        // each time; it lives as long as the picture's read.
        struct FlightPrefix {
            RepeatedEvent event;
            Colour field{}, fixed{};
            int cell = -1;
            bool mapped = false;
        };

        // One line of the read by look-up (7.1): the camera's line of key `line` (replicate
        // `rep`: the keys of the parts made by lines) from its first meeting; what its row
        // events predict of their own error is added to *tally. Counts go to *stats. `prefix`: the line's
        // slot of a repeated Flight read, if the read is one.
        Colour sample_meeting(const FirstMeeting& meeting, std::uint64_t line, int rep, ReadStats* stats,
                              LookupTally* tally, SiteBatch* batch = nullptr, SpatialSample* sample = nullptr,
                              FlightPrefix* prefix = nullptr) const;
        bool spatial() const {
            return options_.strategy == ReadStrategy::HYBRID ||
                   (options_.strategy == ReadStrategy::FIELD && options_.spatial);
        }
        bool chart_read() const { return options_.chart_read && (flight() || spatial()); }
        // The events a path of the read has at most: the read's own cap where it is set and lower than the scene's.
        int event_limit() const {
            return options_.max_read_events > 0 ? std::min(options_.max_read_events, options_.max_events)
                                                : options_.max_events;
        }
        void prepare_surface();
        bool surface_value(int cell, int arrival, Vec3 point, Colour& value, ReadStats& stats) const;
        Real surface_pitch(int cell, int chart) const;
        struct SurfaceTable;
        std::shared_ptr<const SurfaceTable> surfaces_;
        struct DirectionalRow {
            std::vector<Colour> arriving, leaving;
            DirectionalProjection projection;
        };
        std::vector<DirectionalRow> directional_;
        bool split_flight() const { return flight() && chart_read() && options_.flight_lines; }
        bool flight() const { return options_.strategy == ReadStrategy::FLIGHT; }
        bool hybrid() const { return options_.strategy == ReadStrategy::HYBRID; }
        bool shared() const { return options_.gather == GatherMode::SHARED && options_.push == 1; }
        int spacing() const { return options_.spacing; }
        bool exchange() const { return options_.exchange && spacing() > 1; }

        // Whether a camera line that meets the cell ends on its faces: a cell with no ray part,
        // or that gives the field only (its bins are its resolution).
        bool ends_on_faces(int cell) const;

        // Makes the gather's rasters and the fragments' light for the camera's frame (the lattice of
        // directions, one layered raster a direction, B a fragment, `push` passes over the fragments).
        // Called once after the solve and before the render; a reader that has not built it reads by
        // lines. What it did is in gather_stats().
        void build_gather(const CarryCamera& camera);
        // The visible patches of the gather at nodes (ReadOptions::nodes >= 1; after build_gather): the
        // connected sets of coplanar lent triangles of one cell, seen from the camera or not, each with its
        // own coordinates. The tables of nodes are made lazily, once a patch, by the first event that meets
        // it; they hold the fragments' light per direction and do not depend on the camera (the rasters'
        // cell, `gather_cells`, must be fixed for them to survive a camera move).
        void build_patches();
        std::size_t patch_count() const { return patches_.size(); }
        bool gather_active() const { return field_ != nullptr && field_->usable(); }
        const ReadStats& gather_stats() const { return build_stats_; }
        // What the direct term's forms counted so far (all threads).
        DirectCounts direct_counts() const { return lights_.direct_counts(); }
        std::size_t gather_nodes() const { return field_ ? field_->nodes().size() : 0; }
        int gather_cells() const { return field_ ? field_->cells_a_side() : 0; }

    private:
        friend struct read2::Wave;
        struct Packet;
        struct Run;
        Colour trace_meeting(const FirstMeeting&, std::uint64_t line, int rep, ReadStats*, LookupTally*, SiteBatch*,
                             SpatialSample*, std::uint64_t stream, FlightPrefix* = nullptr) const;
        Packet meeting_packet(const FirstMeeting&, Run&, ReadStats*) const;
        class RowSum;
        class LookupRow;
        // What a row read gave: the arrival read from the solved field, and its predicted size.
        struct RowRead {
            Colour field{}, delta{}, span{};
            // The weight of the row on `arrival_field` entries.
            Colour arrival_weight{};
        };
        // Resolve one matching surface row in the selected table, applying its response once.
        bool surface_row(const LookupRow&, int, const Answer&, RowRead&, ReadStats&) const;
        // `stats` takes the counts of what the row could not read (an item whose product the solution
        // does not hold).
        // `along`: the world direction of the line the row is read for (the phase function of a box of squares is
        // taken toward it); `stored`: a medium's box reads its stored gather (push >= 1), else the solution's value.
        RowRead read_row(const LookupRow& row, int cell, const Answer& a, const FieldSolution& solution,
                         ReadStats* stats, Vec3 along = Vec3{}, bool stored = true) const;
        // The medium's in-scatter along the straight segment from the world point x along the unit `direction` for
        // `length`: the cell's own row for it (RayPart::medium_row) read on the SOLVED values of the boxes crossed
        // (the k = 0 read of each box: at push = 1 the gather reads the field, never a stored gather).
        Colour line_in_scatter(Vec3 x, Vec3 direction, Real length, ReadStats* stats) const;
        // What a node's line brings to the world point x: the light of the next fragment (or the environment's)
        // times the transmittance of the cells crossed, plus the in-scatter of the boxes crossed; marked: 0.
        Colour node_value(int cell, Vec3 x, int node, std::uint64_t key, ReadStats* stats) const;
        // The value of the box `box` of medium `medium` for a line along `along` (a box of squares): the sum over the
        // lattice's nodes of the phase function toward the line times the node's stored radiance times its solid
        // angle, over the same sum of the phase function (a constant radiance reads itself), plus the sources' term.
        Colour aniso_value(int medium, int box, Vec3 along, ReadStats* stats) const;
        // A camera line that ends on the faces of a cell: its out-field, through the
        // reconstruction.
        Colour face_read(int cell, int face, Vec2 st, Vec3 w_out, Colour scale, LookupTally* tally) const;
        // The same read of the out-field of a cell's face on `solution`.
        Colour face_value(const FieldSolution& solution, int cell, int face, Vec2 st, Vec3 w_out, Colour scale,
                          LookupTally* delta_span) const;

        Colour run(Packet p, Run& r, bool bare) const;
        // The gather at an integrating event of a line (point `xw`, answer `a` of cell `cell`): the sum over
        // the lattice's nodes of the cell's weight times the light of the next fragment beyond the point
        // (lines that land on a marked fragment or on nothing are pushed on r.stack). False: the cell
        // cannot say its density, the event takes its lines. The sum is per unit share.
        bool gather(const Packet& p, Run& r, int cell, const Answer& a, Vec3 xw, bool took_maps, Colour* sum) const;
        // The light that leaves fragment `index` of node `node` toward the line: the read's answer at the
        // event the fragment is (pass 1: emission, landed light, the row times the solution; pass k > 1:
        // emission, landed light, the gather over the pass before). `marked`: the event is not terminal.
        // `missed`: the run did not return an event at the fragment's own surface (counted and reported,
        // never followed on).
        // `emitted` takes the emission the run left out (see GatherFragment::emitted).
        Colour fragment_light(const GatherField& f, int node, long index, Vec3 point, int pass, ReadStats* stats,
                              bool* marked, bool* missed, Colour* emitted) const;

        // A patch: the coplanar triangles of one cell joined across shared edges (at least two), with the
        // frame (origin, unit axes eu, ev, normal) and the rectangle [u0, u1] x [v0, v1] of its corners in it.
        struct Patch {
            int cell = -1;
            Vec3 origin{}, eu{}, ev{}, normal{};
            Real u0 = 0.0, u1 = 0.0, v0 = 0.0, v1 = 0.0;
            std::vector<std::array<Vec3, 3>> triangles;
            // The cell's keys of those triangles, sorted (the patch's own surface for the gather's fragments).
            std::vector<std::uint64_t> keys;
        };
        // A patch's nodes: an m x m lattice over the rectangle (corners included); a node outside the
        // patch's triangles is dropped (`valid` 0). By node and direction of the lattice: the light of the
        // next fragment beyond the node, or `fallback` where that fragment is not a terminal or none.
        struct NodeTable {
            std::once_flag once;
            int m = 0;
            std::vector<char> valid, fallback;
            std::vector<Colour> light;
        };
        // The gather at the nodes of the event's patch, interpolated bilinearly in the patch's coordinates
        // (with the pixel's own density weights per direction). False: no patch or a node missing, the event
        // gathers at its own point.
        bool gather_at_nodes(const Packet& p, Run& r, int cell, const Answer& a, Vec3 xw, bool took_maps,
                             Colour* sum) const;
        void make_nodes(const Patch& patch, NodeTable& table, int m, ReadStats* stats) const;
        // The weights of the cell's field-law line toward every direction of the lattice (the same as the
        // gather's): 0 unknown, 1 known (`w` filled), 2 known and the line carries nothing.
        int law_weights(const UnifiedCell& c, const Answer& a, std::vector<Colour>* w) const;
        // The light of the next fragment beyond `x` along direction k, false where a line must be followed.
        // 0: the light of the fragment beyond; 1: the next fragment is not a terminal (the node's line is
        // followed by lines); 2: nothing lies beyond (the line leaves the scene: `escape_`, no line).
        int fragment_beyond(int k, Vec3 x, Colour* light, const GatherSelf& self = GatherSelf{}) const;
        // The same on the field `f` (the coarse lattice or the finer one of the form LEVELS).
        // `reference`, when given, takes the index of the fragment the light is of (state 0).
        // `self`: the surface the point is on (its own fragments are never beyond it).
        // `emitted`, when given, takes the same blend of the fragments' left-out emission.
        int fragment_beyond_in(const GatherField& f, int k, Vec3 x, Colour* light, long* reference = nullptr,
                               const GatherSelf& self = GatherSelf{}, Colour* emitted = nullptr,
                               bool* may_continue = nullptr) const;
        // The transmittance of the straight segment from the world point x along the node's direction to the world
        // point y of a fragment of cell `target_cell`, through every cell it crosses (a medium's among them).
        Colour node_transmittance(int cell, Vec3 x, Vec3 direction, Vec3 y, int target_cell, std::uint64_t key,
                                  ReadStats* stats) const;
        // The medium's boxes as gather nodes: the cells that hold a medium (found when the gather is built), and
        // the stored value of each box of an isotropic one, made once after the passes: the mean incident radiance
        // at its centre, (1 / 4 pi) the sum over the direction nodes of the node's solid angle times the
        // transmittance times the light of the next fragment, plus the sources' emission term at the box by the maps
        // and connections, over the albedo (the row has it).
        void build_boxes();
        // The radiance of the environment toward each direction of `f` where no event's source term takes it.
        // `counted`: where no source term takes the environment (a source with no `toward`); `left_out`: where an
        // environment that has `toward` is taken by the event's connection, which an event with no kernel cannot
        // make: such an event adds it (the emission is counted once whichever event reads the node).
        struct Escape {
            std::vector<Colour> counted, left_out;
        };
        Escape escape_of(const GatherField& f) const;
        // The WHOLE value of a landing along the segment from the world point x (an event of `cell`): the light of
        // the fragment `reference` of node `node` of `f` (`left_out` its emission an event with a kernel takes by its
        // connection: put back where the event has none), attenuated by the cells crossed and with the in-scatter of
        // the boxes crossed on that same segment. Every landing of every form (the node's centre, SHARE's fragment
        // across, a LEVELS child, a patch's node) is given by this one function, once.
        Colour landing_value(const GatherField& f, int cell, Vec3 x, int node, long reference, Colour light,
                             Colour left_out, std::uint64_t key, ReadStats* stats) const;
        // The same for a node whose line leaves the scene: the environment's radiance toward the node (`counted`
        // where no event takes it, `left` where an event with a kernel takes it by its connection) and the medium
        // between x and the scene's sphere.
        Colour escape_value(const GatherField& f, int cell, Vec3 x, int node, const std::vector<Colour>& counted,
                            const std::vector<Colour>& left, std::uint64_t key, ReadStats* stats) const;
        // The passes over the fragments of `f` (one pass at a time: build_gather runs the coarse and the finer
        // field in step, so that a pass gathers over the pass before in both).
        void build_pass(GatherField& f, int pass);
        // Radiance of the field at an entry: flux over the cell's measure.
        Colour radiance(const std::vector<Colour>& field, int cell, bool in, int local) const;
        bool counted(const Packet& p, int cell) const;

        const Carrier& carrier_;
        ReadInputs in_;
        ReadOptions options_;
        Connector connector_;
        std::vector<std::unique_ptr<EntryLocator>> locators_;
        std::vector<std::unique_ptr<Reconstruction>> recon_;
        LightMaps lights_;
        std::vector<std::vector<std::string>> product_names_;
        std::vector<std::vector<const std::vector<Colour>*>> flight_products_;
        // The empty space's cell, or -1.
        int empty_ = -1;
        // Every source of the scene can be connected to: only then may a line read (the
        // emission it does not count beyond a read is taken by a connection).
        bool connectable_ = true;
        // Surface emitters whose direct hits and connections have matching support.
        std::vector<int> surface_sources_;
        // By direction of the gather's lattice: the radiance of the environment toward it where no source
        // term of an event takes that source (a source with no `toward`), else 0: the light of a node whose
        // line leaves the scene.
        std::vector<Colour> escape_, escape_left_;
        // The form LEVELS: the lattice of twice the side, its escape light; and by node of the coarse
        // lattice, the nodes within one and a half node widths (the detector VALUE compares with them).
        std::unique_ptr<GatherField> fine_;
        std::vector<Colour> escape_fine_, escape_fine_left_;
        std::vector<std::vector<int>> neighbours_;
        // The media's boxes: by cell with a medium its boxes; whether any cell holds one (the transmittance of the
        // node lines is then taken); the stored value of a box by (cell << 32 | the index of its arriving state).
        std::vector<std::pair<int, MediumBoxes>> media_;
        bool has_medium_ = false;
        std::unordered_map<std::uint64_t, Colour> box_value_;
        // A box of squares: its stored radiance by node of the lattice (by the same key), and for each of its states
        // (cell << 32 | index) the medium and the box it belongs to.
        std::unordered_map<std::uint64_t, std::vector<Colour>> box_nodes_;
        std::unordered_map<std::uint64_t, std::pair<int, int>> aniso_box_;
        // The six views of the direction cube of the lattice (the node k = face * gk^2 + j * gk + i is the
        // cell (i, j) of view `face`): the lines inside a cut node are placed by them.
        Pencil cube_;
        // The gather's lattice of directions and rasters (built by build_gather), and what building
        // them counted.
        std::unique_ptr<GatherField> field_;
        // Exact zero-tail optimization only. Zero sampled flux is NOT a certificate.
        bool flight_no_turns_ = false;
        ReadStats build_stats_;
        // The patches of the gather at nodes, by (cell, triangle key), and their tables of nodes.
        std::vector<Patch> patches_;
        // By (cell, the cell's key of a triangle): the patch the triangle belongs to (an exact key: no bits are
        // shared between the cell and the key).
        std::map<std::pair<int, std::uint64_t>, int> patch_of_;
        mutable std::vector<std::unique_ptr<NodeTable>> tables_;
    };

    struct ReadPicture {
        int width = 0, height = 0, samples = 0;
        // Per pixel (rows from the top) three channels: the mean of the samples and the
        // standard error of that mean.
        std::vector<Real> mean, error;
        // Per pixel and channel: the sum over the samples of the squares of a sample (so that
        // batches of samples combine into one standard error), and the parts of the value at camera
        // events (the emission, the line-carried arrival; the field-carried part is the rest).
        std::vector<Real> sumsq, value, carried;
        ReadStats stats;
    };

    // `samples` samples a pixel through the centre of each, parallel over pixels. A
    // sample has its own keyed shift of every lattice; the samples are independent.
    ReadPicture read_render(const Reader& reader, const CarryCamera& camera, int samples);

}  // namespace bolt
