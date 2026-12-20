#pragma once
#include "geometry.hpp"
#include "kept_survey.hpp"
#include "private_exit.hpp"
#include "bolt/unified/answer_light.hpp"
#include "bolt/unified/answer_kernel.hpp"
#include <memory>
struct CUevent_st;
#include <functional>
#include "bolt/core/host_device.hpp"

namespace bolt {
    struct DeviceRelation;
    answer_kernel::View answer_device_view(const DeviceAnswerTables&);
}  // namespace bolt

namespace bolt::resident {
    struct Meta {
        answer_kernel::View answer;
        int in, out, base, pieces;
        bool draws, traceable;
        answer_detail::Glass glass;
        answer_detail::Mask mask;
        const answer_kernel::LeafCandidate* route_leaves = nullptr;
        const answer_kernel::FaceCandidate* route_faces = nullptr;
    };
    struct Fan {
        Vec2 a, b, c;
        Real before, area;
    };
    struct Seed {
        Vec2 a, b, c;
        int x, y, k, first, last;
        Real weight;
    };
    struct Departure {
        Vec3 point, d;
        Colour weight;
        Vec2 st;
        std::uint64_t key;
        Real cut;
        int face, out;
        bool turned;
    };
    struct Source {
        int cell, global, local, patch, first, last, side;
        Real area;
    };
    struct Places {
        std::vector<answer_kernel::View> views;
        std::vector<Source> sources;
        std::vector<answer_detail::Support::Fragment> fragments;
        std::vector<Vec3> points;
    };
    struct Probe {
        int kind, out;
        Vec2 st;
        Vec3 point, direction;
        int face;
    };
    enum SourceKind { Retry, Pass, Dropped, Absorbed };
    struct ProjectedSource {
        Vec3 point, direction, local;
        Vec2 st;
        std::uint64_t key;
        int out, face;
    };
    struct Projections {
        std::vector<int> status;
        std::vector<ProjectedSource> passed;
    };
    std::vector<Probe> place(const Places&, std::uint64_t stream, const kept_gpu::Cell*, Projections*);
    struct SourcePipeline;
    struct State;
    // Whether the sweep leaves its rows on the card (a caller that takes the device relation: device_relation.hpp) or hands them to the host. One decision a
    // state, made by the caller when it makes the state or starts the pass, and read by both sides of the pass wherever their threads are.
    void accept_device_rows(State&, bool);
    bool accepts_device_rows(const State&);
    struct LiveSource {
        ProjectedSource exit;
        int cell, local;
        Real share;
    };
    void stage_cell(std::shared_ptr<SourcePipeline>&, int total, int offset, int count, int cell, int global,
                    std::uint64_t stream, const kept_gpu::Cell*, const DeviceAnswerTables&,
                    const answer_detail::Support&, const std::vector<SourceGrid>&, const std::vector<int>& outputs,
                    const std::vector<Real>& receivers, Real cut, const ShareCell* descriptor);
    std::vector<LiveSource> finish_cells(State&, std::shared_ptr<SourcePipeline>, std::vector<int>& status);
    struct Origin {
        int cell, global, face, begin, end;
        Colour mass, rays;
        int square = 0;
    };
    struct Config {
        std::uint64_t stream;
        Real cut;
        int max_steps, max_events, depth;
        bool flight;
        int side;
        int glass_limit;
    };
    struct Input {
        int entry_count = 0;
        bool split = false;
        bool packed_route = false;
        Config cfg;
        kept_gpu::Geometry geometry;
        std::vector<Meta> cells;
        std::vector<answer_detail::Fog> fogs;
        std::vector<answer_detail::FogBox> boxes;
        std::vector<int> map;
        std::vector<Seed> seeds;
        std::vector<Origin> origins;
        std::vector<Fan> fan;
        std::vector<Departure> departures;
    };
    enum Reason {
        Done,
        Unsupported,
        HostPiece,
        HostLaw,
        Channel,
        Draw,
        Wide,
        Space,
        Shared,
        GlassShape,
        NoLaw,
        GlassSplit,
        Lattice,
        WideTrig,
        Volume,
        SeedTrig,
        EventLimit,
        FogRetry,
        Tail,
        Reasons
    };
    enum Group { Row, Crossing, Incident, Straight };
    // Keep an aligned colour and its key in a single 16-byte transaction.
    // add() rejects out-of-range identifiers before encoding them.
    struct alignas(16) Entry {
        unsigned tag;
        Colour weight;
        BOLT_HOST_DEVICE int group() const { return int(tag >> 30); }
        BOLT_HOST_DEVICE int key() const { return int(tag & 0x3fffffffu); }
    };
    static_assert(sizeof(Entry) == 16);
    struct Stop {
        Departure exit;
        Vec3 local;
        int cell, out_local, in_face, steps, events;
        bool one;
    };
    struct Result {
        int reason, first, count, start, events, steps, dispatched, stop, stopped;
        Colour sample, absorbed, cut, unresolved, sink;
    };
    struct SegmentView {
        const Entry* data = nullptr;
        int count = 0;
    };
    struct Mirrors {
        std::vector<int> row_out, col_in;
        std::vector<Colour> row_weight, col_weight;
    };
    struct Publication {
        std::shared_ptr<Mirrors> mirrors;
        std::shared_ptr<Entry> pilot, final;
        std::vector<SegmentView> segments, crossings, incidents;
    };
    std::shared_ptr<const DeviceRelation> publish_g(const std::vector<SegmentView>&, const std::vector<Entry>&,
                                                    const std::vector<int>& start, int* row_out, Colour* row_weight,
                                                    int* col_start, int* col_in, Colour* col_weight,
                                                    const std::vector<char>& incoming, const std::vector<Colour>& kept,
                                                    Colour* lost, Colour* landed);
    void scan_offsets(std::vector<int>& rows, std::vector<int>& crossings, std::vector<int>& incidents);
    struct HostSlice {
        int start, skipped, rows = 0, crossings = 0, incidents = 0;
    };
    struct Delivery {
        int slot, start;
        Result result;
    };
    struct DeliveryCounts {
        int exceptions, rows, completed, seeds, lines;
        unsigned long long answers, dispatches;
    };
    struct Output {
        bool device_tail = false;
        DeliveryCounts counts{};
        std::vector<Delivery> delivery;
        std::vector<HostSlice> slices;
        // Indices into results, including retries, stopped origins and missing channels.
        std::vector<int> exceptions;
        std::vector<Real> retry_shares;  // Final per-piece scalars, never event ranges.
        bool compact_exceptions = false;
        std::shared_ptr<Entry> device_rows;
        int folded_rows = 0;
        std::shared_ptr<Result> device_results;
        std::shared_ptr<int> device_active;
        const Origin* device_all_origins = nullptr;
        double prepare_ms = 0, kernel_ms = 0, sort_ms = 0, receive_ms = 0;
        std::vector<Result> results;
        std::vector<Entry> rows;
        std::vector<Event> events;
        const Event* event_view = nullptr;
        std::vector<Stop> stopped;
    };
    int current_device();
    void select_device(int);
    void plan_probes(int cells, int total);
    void prepare_pilot(State&, const std::vector<int>&, int public_tasks, std::shared_ptr<SourcePipeline>,
                       const std::vector<ShareCell>&);

    void start_public(State&, const std::vector<int>&);
    void append_private(State&, const std::vector<Origin>&, const std::vector<Departure>&);
    std::shared_ptr<State> upload(const Input&);
    using Ready = std::function<void(const std::vector<Result>&)>;
    // A one-sweep caller estimates the per-piece shares from the first eligible
    // meetings, while the live beams and accumulated rows remain on the device.
    using Estimate = std::function<std::vector<Real>(EventBatch&)>;
    Output launch_pilot(State&, kept_gpu::Geometry, CUevent_st*, const Estimate&, const std::function<void()>&);
    Output run(State&, const std::vector<int>& active, const std::vector<Real>& shares, const Ready& ready,
               const Estimate& estimate = {});
}  // namespace bolt::resident
