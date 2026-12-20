#ifdef BOLT_CUDA_READ
#include "wave.hpp"
#include "src/kept/field_read/camera_roots.hpp"
#ifdef BOLT_READ2_RESIDENT
#include "ray_tail.hpp"
#include "area_sample.hpp"
#endif
#include "bolt/backend/pencil/lookup.hpp"
#endif
#include "sample_cost.hpp"
#include "flight_samples.hpp"
#include "read2.hpp"
#include "flight_scratch.hpp"
#include "../disabled_stage.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "angular/split_domain.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/backend/read/angular.hpp"
#include "angular/domains.hpp"
#include "site_batch.hpp"
#include "spatial/transport.hpp"
#include "angular/conditional.hpp"
#include "bolt/geometry/triangle_coordinates.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "bolt/backend/carry/goes_on.hpp"
#include "bolt/backend/carry/transmittance.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/backend/read/rule.hpp"

namespace bolt {

    namespace {

        // What a number of the read decides (with the line's key).
        constexpr std::uint64_t PURPOSE_LINE = 100;           // + 2 i
        constexpr std::uint64_t PURPOSE_CONNECTION = 1000;    // + 2 k
        constexpr std::uint64_t PURPOSE_POINTS = 2000;        // + 2 k
        constexpr std::uint64_t PURPOSE_LATTICE = 3000;       // + 0, 1
        constexpr std::uint64_t PURPOSE_LATTICE_PICK = 3100;  // which line of a lobe's lattice goes on
        constexpr std::uint64_t KEY_STEP = 0x51ed2701f3a5c2b7ULL;
        constexpr std::uint64_t KEY_LINE = 0x2545f4914f6cdd1dULL;
        constexpr std::uint64_t KEY_LATTICE = 0x9e6c63d0876a9a99ULL;
        constexpr std::uint64_t KEY_FRAGMENT = 0x7a3c1d5e9b2f4a61ULL;

        Real largest(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

        // num / den per channel, 0 where den is 0: a weight relative to another.
        Colour ratio(Colour num, Colour den) {
            return {den.x > 0.0 ? num.x / den.x : Real(0.0), den.y > 0.0 ? num.y / den.y : Real(0.0),
                    den.z > 0.0 ? num.z / den.z : Real(0.0)};
        }

        // The lattice point a of g, shifted by the offset o (wrapped into [0, 1)).
        Real shifted(int a, int g, Real o) {
            const Real x = (static_cast<Real>(a) + 0.5) / static_cast<Real>(g) + o;
            return x - std::floor(x);
        }

        // The j-th point of a lattice of the unit square turned by `shift` on the torus: j steps of the pair (1/rho,
        // 1/rho^2), rho the plastic number. The steps are irrational, so no run of points repeats one phase of a
        // periodic order (the first coordinate of a connection picks a triangle of a source's list, and a mesh lists
        // its triangles in a symmetric order: equal steps of 1/4 pick four turned copies of one triangle), and the
        // first n points are spread evenly for every n. With a uniform shift each point is uniform and the mean of n is
        // unbiased; point 0 is the shift itself. The steps are exact (whole numbers modulo 2^32).
        Vec2 lattice_point(int j, Vec2 shift) {
            constexpr std::uint32_t A = 3242174889u, B = 2447445414u;  // 2^32 / rho and 2^32 / rho^2
            const Real scale = Real(1) / Real(4294967296);
            const std::uint32_t n = static_cast<std::uint32_t>(j);
            const Real x = static_cast<Real>(n * A) * scale + shift.x, y = static_cast<Real>(n * B) * scale + shift.y;
            return {x - std::floor(x), y - std::floor(y)};
        }

        // At the common budgets use good short-dual rules. Otherwise g+1 is coprime
        // to g^2 and avoids every fixed nonzero dual frequency as g grows.
        int rank_stride(int g) {
            switch (g) {
                case 2:
                    return 3;
                case 4:
                    return 3;
                case 8:
                    return 27;
                case 16:
                    return 27;
                default:
                    return g + 1;
            }
        }

        class Discard : public Receiver {
        public:
            void add(const Unknown&, Colour) override {}
        };

        Colour channel_abs(Colour c) {
            return {std::fabs(c.x), std::fabs(c.y), std::fabs(c.z)};
        }

        Colour channel_max(Colour a, Colour b) {
            return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
        }

        void bump(std::vector<long>& by_cell, int cell, std::size_t cells) {
            by_cell.resize(cells, 0);
            by_cell[static_cast<std::size_t>(cell)] += 1;
        }

    }  // namespace

    struct Reader::Packet {
        // EMPTY: travelling through the empty space from `point` (`cell` is the one it
        // has just left, or -1); ENTER: entering `cell` through `face` at `st`; INSIDE:
        // starting inside `cell`; LEAVE: leaving the event `handle` of `cell`.
        enum class At { EMPTY, ENTER, INSIDE, LEAVE } at = At::EMPTY;
        Vec3 point{}, direction{};
        int cell = -1;
        int face = -1;
        Vec2 st;
        Handle handle;
        Colour weight{1.0, 1.0, 1.0};
        // The line's last event took the direct light by connection and nothing has
        // turned it since (the classical rule's flag).
        bool connected = false;
        int events = 0, steps = 0;
        std::uint64_t key = 0;
        // The share of the pixel this line's whole subtree stands for (1 over the
        // lattice's lines for a line of a lattice).
        Real share = 1.0;
        angular::Conditional* conditional = nullptr;
        Real branch_gain = 1.0;
        // A line of a lattice (and of the draws that continue it): it may read.
        bool reader = false;
        // The weight the reader's event received, and the reader's own light per unit
        // weight there (section 7: the thing the bias is a fraction of).
        Colour origin_weight{1.0, 1.0, 1.0};
        Colour lref{};
        // The path length since the last event (the last segment of the rule).
        Real since = 0.0;
        // The line has read the field and goes on as a ray-only line (7.1): through passes
        // and the ray lines of its events, counting the emission of a source it meets by
        // the classical rule, taking nothing from a field law. `tail_entry` is the global
        // in-entry it read (for the statistics of what the ray-only line found).
        bool ray_only = false;
        Real observe_broad = 0;
        // The chain already follows a line of a lobe's lattice: at its later events one line of a
        // lattice goes on, not all (Handle::lattice).
        bool lattice_spent = false;
        bool shell_pending = false;
        // A sampled lattice continues one child, but all its nodes contribute
        // the next event's discrete response. No sibling continues past it.
        bool slots_only = false;
        Real slot_share = 1;
        // How many times this chain's weight has been pushed through an integrating event (a
        // draw of an event's field law): the expansion of the read (ReadOptions::push). An event
        // that only turns a line (a branch, a narrow lobe's line) does not count.
        int pushes = 0;
        // The event this line left took its direct light by the maps: the emission of a source
        // that has a map, met by this line, is that same light and is not counted again.
        bool mapped_taken = false;
        // Fraction of a certified emitter's straight hit still owned by this line.
        Real hit_share = 1;
        int tail_entry = -1;
        // The camera's pencil said that nothing is met (EMPTY): the line leaves every region
        // and is the empty space's, with no walk.
        bool leaves = false;
        // The line is the one that makes a fragment's light (Reader::fragment_light): its first
        // event is the fragment's.
        bool fragment_root = false;
        // The cell's key of the triangle the fragment stands for (Visibility::key): the event the run
        // returns first must be that one.
        std::uint64_t fragment_key = 0;
        int direction_sample = -1;
    };

    // The state of the sample in hand.
    struct Reader::Run {
#ifdef BOLT_CUDA_READ
        const LineMeeting* cached = nullptr;
        const read2::Seed* seed = nullptr;
#ifdef BOLT_READ2_RESIDENT
        const read2::Primary* primary = nullptr;
        bool primary_used = false;
        int primary_draws = 0;
#endif
        read2::Lane* area = nullptr;
#endif
        SiteBatch* batch = nullptr;
        SpatialSample* receiver = nullptr;
        // The slot of this camera line in a repeated Flight read (reader.hpp, FlightPrefix), or none.
        FlightPrefix* prefix = nullptr;
        bool probe = false;
        int site_depth = -1;
        Vec3 site_point{};
        Real first_distance = 0;
        std::uint64_t stream = 0, sample = 0;
        ReadStats* stats = nullptr;
        ReadStats scratch;
        std::vector<Packet> stack;
        // One lazy depth buffer per run. A nested lattice can evict an older view.
        // Exact geometry and transport key checks make a stale index a cache miss.
        std::vector<Carrier::DirectionSample> directions;
        Vec3 origin{};
        int excluded = -1;
        bool projected = false;

        static bool same_vector(Vec3 a, Vec3 b) {
            for (int i = 0; i < 3; ++i) {
                if (a[i] != b[i] || std::signbit(a[i]) != std::signbit(b[i])) {
                    return false;
                }
            }
            return true;
        }

        void prepare_view(int cell, std::vector<Packet>& lines) {
            if (lines.size() < 4) {
                return;
            }
            directions.clear();
            projected = false;
            origin = lines.front().point;
            excluded = cell;
            for (auto& line : lines) {
                if (same_vector(line.point, origin)) {
                    line.direction_sample = static_cast<int>(directions.size());
                    directions.push_back({line.direction, mix64(line.key ^ KEY_STEP), {}});
                }
            }
        }

        const CarrierHit* lookup_direction(const Carrier& carrier, const Packet& p, int index) {
            if (index < 0 || static_cast<std::size_t>(index) >= directions.size() || p.cell != excluded ||
                !same_vector(p.point, origin)) {
                return nullptr;
            }
            const auto& s = directions[index];
            if (s.key != p.key || !same_vector(p.direction, s.direction)) {
                return nullptr;
            }
            if (!projected) {
                carrier.raster_directions(origin, excluded, directions);
                projected = true;
            }
            if (auto* counts = query_counts()) {
                ++counts->direction_used;
            }
            return &s.hit;
        }
        // The read by look-up: a camera event whose answer has a row is read by it; the
        // tally of what the look-ups predict of their own error.
        bool lookup = false;
        const FirstMeeting* meeting = nullptr;
        // What the stage proved for the event this line first meets (7.3), used where the read reaches the
        // very same event.
        const SkyEvent* sky = nullptr;
        // The walk to the camera's first event (7.3): the run ends there and notes the event in `walk`.
        struct FirstEvent {
            bool found = false;
            int cell = -1;
            Vec3 point{}, normal{};
            std::uint64_t key = 0;
            std::uint64_t* entered = nullptr;
        };
        FirstEvent* walk = nullptr;
        std::optional<std::uint64_t> entry_hint;
        bool predicted = false;
        LookupTally* tally = nullptr;
        // The run makes a fragment's light (pass `pass` of the passes over the fragments): the
        // fragment's event is read as the end of a pushed line (never expanded further by lines),
        // and `marked` is set when that event is not an integrating one.
        bool fragment = false;
        bool marked = false;
        // The fragment's first answer was not an event at its own surface (it is not followed on).
        bool missed = false;
        // The emission the fragment's event or emitter left out because the line was sent by an event that took
        // the sources' emission term itself (a connection or a map): the gather adds it where nothing took it.
        Colour suppressed{};
        int pass = 1;
    };

    // The receiver of the read by look-up: the row of an event as it was written (the unknown
    // and the weight), read after the answer.
    class Reader::LookupRow : public Receiver {
    public:
        struct Item {
            Unknown unknown;
            Colour weight;
        };
        void add(const Unknown& unknown, Colour weight) override { items.push_back({unknown, weight}); }
        std::vector<Item> items;
        const DirectionalProjection* prepared = nullptr;
        ReadStats* stats = nullptr;
        bool projected = false;
        Colour combined{};
        bool project(int id, Vec3 x, Vec3 away, Colour carried, std::span<const WideTerm> law) override {
            if (!prepared || !items.empty())
                return false;
            ProjectedRead value;
            read2::Tick projection;
            const bool ok = prepared->query(id, x, away, law, value);
            projection.charge(read2::PROJECT);
            stats->projection_mac += value.products;
            stats->projection_response += value.response_terms;
            stats->row_entries += value.products + value.response_terms;
            if (!ok)
                return false;
            combined = carried * (value.arriving + value.leaving);
            if (!(combined.x >= 0 && combined.y >= 0 && combined.z >= 0 &&
                  std::isfinite(combined.x + combined.y + combined.z)))
                return false;
            ++stats->projected;
            projected = true;
            return true;
        }
    };

    // The receiver that sums a row times the solution: weight x the solution of the
    // unknown.
    class Reader::RowSum : public Receiver {
    public:
        RowSum(const Reader& reader, int cell) : reader_(reader), cell_(cell) {}
        void add(const Unknown& unknown, Colour weight) override {
            const FieldSolution& sol = *reader_.in_.solution;
            const EntryNumbering& num = reader_.in_.scene->numbering;
            const std::size_t c = static_cast<std::size_t>(cell_);
            ++count;
            switch (unknown.set.kind) {
                case SetKind::IN:
                    entries = true;
                    value =
                        value +
                        weight *
                            sol.xu[static_cast<std::size_t>(num.in_global[c][static_cast<std::size_t>(unknown.index)])];
                    break;
                case SetKind::OUT:
                    entries = true;
                    value =
                        value +
                        weight *
                            sol.u[static_cast<std::size_t>(num.out_global[c][static_cast<std::size_t>(unknown.index)])];
                    break;
                case SetKind::PRIVATE:
                    value = value +
                            weight *
                                sol.u[static_cast<std::size_t>(
                                    num.private_first[c][static_cast<std::size_t>(unknown.set.index)] + unknown.index)];
                    break;
                case SetKind::PRODUCT: {
                    const std::string& name = reader_.product_names_[c][static_cast<std::size_t>(unknown.set.index)];
                    value = value + weight * sol.products[c].at(name)[static_cast<std::size_t>(unknown.index)];
                    break;
                }
            }
        }
        Colour value{};
        // Unknowns written, and whether any is an entry of the cell.
        int count = 0;
        bool entries = false;

    private:
        const Reader& reader_;
        int cell_;
    };

    Reader::Reader(const Carrier& carrier, const ReadInputs& inputs, const ReadOptions& options)
        : carrier_(carrier), in_(inputs), options_(options), connector_(carrier),
          lights_(carrier, inputs.light_maps, inputs.edge, inputs.patch_split, options.direct) {
        static const DisabledStage gpu("BOLT_GPU_READ",
                                       "first flight, receiver sky and visibility keys use the upstream reader");
        if (((hybrid() || flight()) && (options.push != 1 || options.gather != GatherMode::SPLIT || inputs.split)) ||
            (options.strategy == ReadStrategy::FIELD && options.push != 0)) {
            throw std::invalid_argument("hybrid/flight need an unprojected one-push split; field needs push=0");
        }
        lights_.index_cost(build_stats_);
        // A surface certificate does not cover volume emission or field stops.
        for (int i = 0; i < carrier.count(); ++i) {
            const UnifiedCell& c = carrier.cell(i);
            if (!c.rays.present() || !c.rays.transmit || c.declaration.gives == Gives::FIELD_ONLY ||
                !(c.abilities.has(Ability::EMPTY) || c.abilities.has(Ability::PASSES_UNCHANGED)) ||
                (c.rays.medium_boxes ? !c.rays.medium_boxes().centre.empty()
                                     : (c.rays.medium_row || c.rays.collision_handle))) {
                surface_sources_.clear();
                break;
            }
            if (c.source.toward_complete && c.source.toward && c.source.toward_density_lower && !c.source.sky &&
                !c.abilities.has(Ability::EMPTY)) {
                surface_sources_.push_back(i);
            }
        }
        if (!in_.scene || !in_.solution) {
            throw std::invalid_argument("read: the scene and the solution are given");
        }
        if (options.observation && (options.gather != GatherMode::RANK || options.push != 1 ||
                                    !options.observation->matches(carrier, inputs))) {
            throw std::invalid_argument("direct read needs rank, push=1 and the matching retained solution");
        }
        if (options.g < 1 || options.g_direct < 1 || options.g_direct_surface < 1 || options.max_events < 1 ||
            options.max_steps < 1) {
            throw std::invalid_argument("read: g, g_direct, g_direct_surface, max_events and max_steps are counts of 1 "
                                        "or more (the last two are the scene's: the cut of its largest albedo, not a "
                                        "default of the reader)");
        }
        if (options.max_read_events < 0) {
            throw std::invalid_argument("read: the cap of a path's events (me) is 0 (none) or a count");
        }
        if (options.sky_draws < 4 || options.sky_draws > 256 || (options.sky_draws & (options.sky_draws - 1)) != 0) {
            throw std::invalid_argument(
                "read: skyn, the draws of the broad part of a source, is a power of two from 4 to 256");
        }
        if (options.gather == GatherMode::ANGULAR &&
            (!inputs.angular || inputs.angular->carrier != &carrier || !inputs.solution ||
             inputs.angular->solution != inputs.solution || options.push < 1 ||
             (inputs.projection && !inputs.projection->matches(*inputs.solution)))) {
            throw std::invalid_argument("angular read requires matching frame and positive push");
        }
        if (options.shell < 1 || options.shell > 16 || (options.shell != 1 && options.gather != GatherMode::SPLIT)) {
            throw std::invalid_argument("shell requires split and a weight bound from 1 to 16");
        }
        if (options.gather == GatherMode::SPLIT && options.g > (std::numeric_limits<int>::max() - 16) / 4 / options.g) {
            throw std::invalid_argument("split proposal count exceeds int");
        }
        if (options.gather == GatherMode::SPLIT &&
            (options.push != 1 || options.lobes < 0 || (inputs.split && inputs.split->owner != inputs.solution))) {
            throw std::invalid_argument("split requires one push, nonnegative lobes and a matching field");
        }
        if (options.gather == GatherMode::SHARED && (options.spacing < 1 || options.lobes < 0)) {
            throw std::invalid_argument("shared read needs positive spacing and nonnegative lobes");
        }
        if ((options.gather == GatherMode::RANK || options.gather == GatherMode::ANGULAR ||
             options.gather == GatherMode::SHARED) &&
            options.g > std::numeric_limits<int>::max() / options.g) {
            throw std::invalid_argument("read: the rank lattice needs g squared to fit in int");
        }
        if (options.gather == GatherMode::ANGULAR && options.push == 2 &&
            options.g > std::numeric_limits<int>::max() / 4 / options.g) {
            throw std::invalid_argument("read: the paired angular budget needs 4*g*g to fit in int");
        }
        const AssembledScene& scene = *in_.scene;
        if (scene.cell_entries.size() != static_cast<std::size_t>(carrier.count())) {
            throw std::invalid_argument("read: the assembly is not of the carrier's cells");
        }
        // The cells' locators and reconstructions are independent: made by the host team for the Flight reader, whether or not the device read is on
        // (BOLT_READ_SERIAL_PREP=1: one thread, for a comparison).
        const bool parallel_inputs = split_flight() && !std::getenv("BOLT_READ_SERIAL_PREP");
        locators_.resize(carrier.count());
        recon_.resize(carrier.count());
        const auto build_cell = [&](int i) {
            if (xport::surface_only) {
                return;  // (export only: the surface fits alone are wanted)
            }
            const auto& geometry = carrier.cell(i).geometry;
            if (geometry.has_region()) {
                locators_[i] = std::make_unique<EntryLocator>(geometry, scene.cell_entries[i]);
                recon_[i] = std::make_unique<Reconstruction>(geometry, scene.cell_entries[i]);
            }
        };
        if (parallel_inputs) {
            std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < carrier.count(); ++i) {
                try {
                    build_cell(i);
                } catch (...) {
#pragma omp critical(read2_inputs)
                    if (!failure)
                        failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
        }
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            const std::size_t i = static_cast<std::size_t>(c);
            if (!parallel_inputs)
                build_cell(c);
            product_names_.push_back(cell.callbacks.product_names());
            if (read2::enabled() && split_flight()) {
                auto& table = flight_products_.emplace_back();
                if (i < in_.solution->products.size()) {
                    const auto& products = in_.solution->products[i];
                    for (const auto& name : product_names_.back()) {
                        auto it = products.find(name);
                        table.push_back(it == products.end() ? nullptr : &it->second);
                    }
                }
            }
            if (cell.abilities.has(Ability::EMPTY)) {
                empty_ = c;
            }
            if (cell.source.present() && !cell.source.toward) {
                connectable_ = false;
            }
        }
        // The reconstruction joins across the border of a part where the light is continuous, that is,
        // unless one side can never be lit: a piece is dark when all its entries are structurally dark
        // (the frame's pass over the operators; FieldSolution::dark).
        if (in_.solution != nullptr && !in_.solution->dark.empty()) {
            const EntryNumbering& num = scene.numbering;
            for (int c = 0; c < carrier.count(); ++c) {
                if (!recon_[static_cast<std::size_t>(c)]) {
                    continue;
                }
                const CellEntries& en = scene.cell_entries[static_cast<std::size_t>(c)];
                std::vector<char> dark_in(en.pieces.size(), 1), dark_out(en.pieces.size(), 1);
                for (std::size_t p = 0; p < en.pieces.size(); ++p) {
                    for (int k = 0; k < en.in_group[p].count; ++k) {
                        dark_in[p] = dark_in[p] &&
                                     in_.solution->dark[static_cast<std::size_t>(num.in_global[static_cast<std::size_t>(
                                         c)][static_cast<std::size_t>(en.in_group[p].first + k)])];
                    }
                    for (int k = 0; k < en.out_group[p].count; ++k) {
                        dark_out[p] =
                            dark_out[p] &&
                            in_.solution->dark[static_cast<std::size_t>(num.out_global[static_cast<std::size_t>(
                                c)][static_cast<std::size_t>(en.out_group[p].first + k)])];
                    }
                }
                recon_[static_cast<std::size_t>(c)]->set_dark(dark_in, dark_out);
            }
        }
    }

    Colour Reader::radiance(const std::vector<Colour>& field, int cell, bool in, int local) const {
        const AssembledScene& scene = *in_.scene;
        const std::size_t c = static_cast<std::size_t>(cell);
        const int global = in ? scene.numbering.in_global[c][static_cast<std::size_t>(local)]
                              : scene.numbering.out_global[c][static_cast<std::size_t>(local)];
        const CellEntries& e = scene.cell_entries[c];
        const Real nu =
            in ? e.in_measure[static_cast<std::size_t>(local)] : e.out_measure[static_cast<std::size_t>(local)];
        return (1.0 / nu) * field[static_cast<std::size_t>(global)];
    }

    // Whether the emission a cell gives a line is counted by the line: not when the line is connected,
    // that is, when the event it left took the sources' emission term itself (a map or a connection:
    // formulation 9.3.1) and nothing has turned it since; a source with no `toward` is never taken by
    // the event, so the line counts it where it meets it.
    bool Reader::counted(const Packet& p, int cell) const {
        return !(p.connected && static_cast<bool>(carrier_.cell(cell).source.toward));
    }


    bool Reader::ends_on_faces(int cell) const {
        const UnifiedCell& c = carrier_.cell(cell);
        return !c.rays.present() || c.declaration.gives == Gives::FIELD_ONLY;
    }

    bool Reader::surface_row(const LookupRow& row, int cell, const Answer& a, RowRead& out, ReadStats& stats) const {
        if (!surfaces_ || a.kind != Answer::Kind::EVENT || a.segment_row_items || row.items.empty())
            return false;
        const auto& first = row.items.front();
        const auto named = [&](const Unknown& u, const char* name) {
            return u.set.kind == SetKind::PRODUCT && u.index >= 0 &&
                   size_t(u.set.index) < product_names_[cell].size() && product_names_[cell][u.set.index] == name;
        };
        if (split_flight() && a.flight_directional_row && size_t(cell) < directional_.size()) {
            const auto& d = directional_[cell];
            bool arrival = false, exit = false;
            for (const auto& it : row.items) {
                const auto& u = it.unknown;
                if (named(u, ARRIVAL_FIELD) && size_t(u.index) < d.arriving.size()) {
                    out.field = out.field + it.weight * d.arriving[u.index];
                    arrival = true;
                } else if (named(u, "leaving_landed") && size_t(u.index) < d.leaving.size()) {
                    out.field = out.field + it.weight * d.leaving[u.index];
                    exit = true;
                } else
                    return false;
            }
            return arrival && exit;
        }
        const int j = first.unknown.index;
        Colour value{};
        if (!flight() && !a.lines && !a.value && named(first.unknown, "leaving_landed")) {
            if (!surface_value(cell, -1 - j, a.point, value, stats))
                return false;
        } else {
            if (!named(first.unknown, ARRIVAL_FIELD))
                return false;
            for (size_t i = 1; i < row.items.size(); ++i) {
                const auto& u = row.items[i].unknown;
                if (!named(u, "slopes") || u.index / 2 != j)
                    return false;
            }
            if (!surface_value(cell, j, a.point, value, stats))
                return false;
            out.arrival_weight = first.weight;
        }
        out.field = first.weight * value;
        return true;
    }

    // The row of an event, read by look-up (7.1). A named product or a private unknown: weight
    // times the value the cell wrote (the cell reconstructs across its own unknowns itself);
    // `arrival_field` is the whole arrival, so nothing is read beside it. An in-entry: the flux of xu, through the
    // reconstruction of the entries around the line that stands for it (or as one value an entry where `reconstruct` is
    // off). The predicted size is the first order of the representation term: delta the weights times the reconstructed
    // read less the read of one value an entry, span the weights times the largest difference of the neighbouring
    // values the row combines (for the unknowns of a product or a private set: the half range of the values the row
    // combines).
    Reader::RowRead Reader::read_row(const LookupRow& row, int cell, const Answer& a, const FieldSolution& sol,
                                     ReadStats* stats, Vec3 along, bool stored) const {
        RowRead out;
        // Only total tables are valid for a terminal row after an integration.
        if (!flight() && surface_row(row, cell, a, out, *stats))
            return out;
        // The weights of the items on the states of one box of squares, summed by box (read after the loop).
        struct Aniso {
            int medium, box;
            Colour weight;
        };
        std::vector<Aniso> aniso;
        const EntryNumbering& num = in_.scene->numbering;
        const std::size_t c = static_cast<std::size_t>(cell);
        const CellEntries& en = in_.scene->cell_entries[c];
        const Real inf = std::numeric_limits<Real>::infinity();
        Colour lo{inf, inf, inf}, hi{-inf, -inf, -inf}, weights{};
        bool own_unknowns = false;
        std::vector<Reconstruction::Term> terms;
        for (const LookupRow::Item& it : row.items) {
            const Unknown& u = it.unknown;
            Colour value;
            switch (u.set.kind) {
                case SetKind::PRODUCT: {
                    const std::string& name = product_names_[c][static_cast<std::size_t>(u.set.index)];
                    if (options_.gather == GatherMode::ANGULAR) {
                        const auto values = in_.angular->products.at(c).at(u.set.index);
                        if (static_cast<std::size_t>(u.index) >= values.size()) {
                            ++stats->row_item_missing;
                            continue;
                        }
                        value = values[u.index];
                        ++stats->angular_products;
                    } else {
                        const auto found = sol.products[c].find(name);
                        if (found == sol.products[c].end()) {
                            ++stats->row_item_missing;
                            continue;
                        }
                        value = found->second[static_cast<std::size_t>(u.index)];
                    }
                    if (name == ARRIVAL_FIELD) {
                        out.arrival_weight = out.arrival_weight + it.weight;
                        // A medium's box at push >= 1: the weight is pushed through the collision, so the box's
                        // arrival is its stored gather, not the solution's value (no k = 0 read inside the picture).
                        const std::uint64_t state_key =
                            (static_cast<std::uint64_t>(cell) << 32) | static_cast<std::uint64_t>(u.index);
                        if (stored && !box_value_.empty()) {
                            const auto one = box_value_.find(state_key);
                            if (one != box_value_.end()) {
                                value = one->second;
                                stats->box_reads += 1;
                            }
                        }
                        if (stored && !aniso_box_.empty()) {
                            // A box of squares: the item's weight goes to its box; the box's value toward the line
                            // is read once, below.
                            const auto many = aniso_box_.find(state_key);
                            if (many != aniso_box_.end()) {
                                bool added = false;
                                for (Aniso& acc : aniso) {
                                    if (acc.medium == many->second.first && acc.box == many->second.second) {
                                        acc.weight = acc.weight + it.weight;
                                        added = true;
                                    }
                                }
                                if (!added) {
                                    aniso.push_back({many->second.first, many->second.second, it.weight});
                                }
                                continue;
                            }
                        }
                    }
                    break;
                }
                case SetKind::PRIVATE: {
                    const std::size_t g =
                        static_cast<std::size_t>(num.private_first[c][static_cast<std::size_t>(u.set.index)] + u.index);
                    value = sol.u[g];
                    break;
                }
                case SetKind::OUT: {
                    const std::size_t g =
                        static_cast<std::size_t>(num.out_global[c][static_cast<std::size_t>(u.index)]);
                    out.field = out.field + it.weight * sol.u[g];
                    continue;
                }
                case SetKind::IN: {
                    const std::size_t j = static_cast<std::size_t>(u.index);
                    const Colour one = sol.xu[static_cast<std::size_t>(num.in_global[c][j])];
                    const Real nu = en.in_measure[j];
                    Vec2 st, sq;
                    recon_[c]->reading_line(u.index, a.point, &st, &sq);
                    recon_[c]->weights(true, en.in_ref[j].piece, st, sq, &terms);
                    if (terms.empty()) {
                        out.field = out.field + it.weight * one;
                        continue;
                    }
                    const Colour own = (1.0 / nu) * one;
                    Colour dev{};
                    for (const Reconstruction::Term& t : terms) {
                        dev = channel_max(dev, channel_abs(radiance(sol.xu, cell, true, t.local) - own));
                    }
                    const Colour rec = recon_[c]->value(true, en.in_ref[j].piece, st, sq, options_.edge,
                                                        [&](int local) { return radiance(sol.xu, cell, true, local); });
                    const Colour read = nu * rec;
                    out.field = out.field + it.weight * (options_.reconstruct ? read : one);
                    out.delta = out.delta + it.weight * (read - one);
                    out.span = out.span + channel_abs(it.weight) * (nu * dev);
                    continue;
                }
            }
            own_unknowns = true;
            out.field = out.field + it.weight * value;
            weights = weights + channel_abs(it.weight);
            lo = {std::min(lo.x, value.x), std::min(lo.y, value.y), std::min(lo.z, value.z)};
            hi = channel_max(hi, value);
        }
        for (const Aniso& acc : aniso) {
            out.field = out.field + acc.weight * aniso_value(acc.medium, acc.box, along, stats);
        }
        if (own_unknowns) {
            out.span = out.span + weights * (0.5 * (hi - lo));
        }
        return out;
    }

    // A camera line that meets the faces of a cell with no ray part (or that gives the field
    // only): the radiance of the out-entry that holds the point and the direction back toward
    // the camera, through the reconstruction; `scale` is the line's share and weight.
    Colour Reader::face_read(int cell, int face, Vec2 st, Vec3 w_out, Colour scale, LookupTally* tally) const {
        return face_value(*in_.solution, cell, face, st, w_out, scale, tally);
    }

    Colour Reader::face_value(const FieldSolution& sol, int cell, int face, Vec2 st, Vec3 w_out, Colour scale,
                              LookupTally* tally) const {
        const std::size_t c = static_cast<std::size_t>(cell);
        const int local = locators_[c]->find(face, st, w_out);
        if (local < 0) {
            return {};
        }
        const CellEntries& en = in_.scene->cell_entries[c];
        const Colour one = radiance(sol.u, cell, false, local);
        std::vector<Reconstruction::Term> terms;
        recon_[c]->weights(false, en.out_ref[static_cast<std::size_t>(local)].piece, st,
                           recon_[c]->square_point(face, w_out), &terms);
        if (terms.empty()) {
            return scale * one;
        }
        Colour dev{};
        for (const Reconstruction::Term& t : terms) {
            dev = channel_max(dev, channel_abs(radiance(sol.u, cell, false, t.local) - one));
        }
        const Colour rec = recon_[c]->value(false, en.out_ref[static_cast<std::size_t>(local)].piece, st,
                                            recon_[c]->square_point(face, w_out), options_.edge,
                                            [&](int l) { return radiance(sol.u, cell, false, l); });
        if (tally != nullptr) {
            tally->delta = tally->delta + scale * (rec - one);
            tally->span = tally->span + scale * dev;
        }
        return scale * (options_.reconstruct ? rec : one);
    }

#ifdef BOLT_CUDA_READ
#include "wave.inc"
#endif
    Colour Reader::run(Packet p, Run& r, bool bare) const {
#ifdef BOLT_CUDA_READ
        const auto* cached = std::exchange(r.cached, nullptr);
#endif
        Colour L{};
        int view_index = std::exchange(p.direction_sample, -1);
        int pass_face = -1;
        Vec2 pass_st{};
        Discard discard;
        // The read by look-up expanded `push` times (7.1): the pixel's weight goes through `push`
        // integrating events exactly, by lines, before the solved values are read by their rows;
        // no face is read by the rule on the way (e = 0).
        const bool pushing = r.lookup && options_.push > 0;
        // In the read by look-up no line reads the field in flight (also at push = 0, where a camera event
        // with no row falls back to lines): the solved field holds the sources' own light, which the
        // event took by its connections, so a read in flight would count it twice. Only the classical
        // lines read uses the rule `e`, and it is defined with the sources as rays (the programs refuse
        // it otherwise).
        const Real e = bare ? std::numeric_limits<Real>::infinity() : (pushing || r.lookup) ? 0.0 : options_.e;
        ReadStats& st = bare ? r.scratch : *r.stats;
        const std::size_t n_sources = connector_.sources().size();
        const auto uniform = [&](const Packet& q, std::uint64_t purpose) {
            return keyed_uniform(r.stream, r.sample, q.key, purpose);
        };
        // Apply B + Z(F-B)/probability to the unvisited tail only. A declined incoming
        // proxy leaves the actual destination available; never thin the same sample twice.
        const auto shell_stop = [&](int cell, int face, Vec2 st_face, Vec3 direction, bool incoming) {
            const auto& sol = *in_.solution;
            if (face < 0 || !locators_[cell] || sol.d_pos.empty() || sol.d_dir.empty()) {
                return false;
            }
            const auto& num = in_.scene->numbering;
            const auto& entries = incoming ? num.in_global[cell] : num.out_global[cell];
            if (entries.empty()) {
                return false;
            }
            auto& count = incoming ? st.shell_in : st.shell_out;
            ++count.locate;
            const int local = locators_[cell]->find(face, st_face, direction);
            if (local < 0 || std::size_t(local) >= entries.size()) {
                return false;
            }
            const auto index = std::size_t(entries[local]);
            if (index >= sol.d_dir.size() || index >= sol.d_pos.size()) {
                return false;
            }
            ++count.valid;
            const Colour b = p.weight * radiance(incoming ? sol.xu : sol.u, cell, incoming, local);
            const Real light = largest(b);
            const Real variation = largest(p.weight * (sol.d_pos[index] + sol.d_dir[index]));
            if (!(light > 0 && variation >= 0 && 2 * variation < light)) {
                return false;
            }
            const Real probability = std::max(Real(1) / options_.shell, 2 * variation / light);
            const Colour base = p.share * b;
            // Before drawing, test the worst possible continuation (black).
            // If the accrued light cannot cover the control subtraction, trace
            // exactly instead. This leaves the conditional mean unchanged.
            if (flight()) {
                const Colour floor = L + (1 - Real(1) / probability) * base;
                if (floor.x < 0 || floor.y < 0 || floor.z < 0 || base.x < 0 || base.y < 0 || base.z < 0)
                    return false;
            }
            ++count.trials;
            p.shell_pending = false;
            if (r.tally) {
                r.tally->random = true;
            }
            constexpr std::uint64_t SHELL_DRAW = 0x84dbaac326a905bfULL;
            if (uniform(p, SHELL_DRAW) >= probability) {
                ++count.skipped;
                L = L + base;
                return true;
            }
            L = L + (1 - Real(1) / probability) * base;
            p.share /= probability;
            return false;
        };
        // Factor the estimator outside the physical line. The hard cut, cell
        // answers, and subsequent lookup decisions see the enumerated weight.
        const auto selected = [&](Packet& child) {
            // The bare result controls a nonlinear read/continue decision.
            // It must not depend on which branches survive in the estimator.
            if (bare) {
                return true;
            }
            const Real prob = branch_survival(largest(child.weight), child.branch_gain, options_.branch_target,
                                              numerics().walk_cut_weight);
            if (prob < 1) {
                ++st.branch_trials;
                if (r.tally != nullptr) {
                    r.tally->random = true;
                }
                if (uniform(child, BRANCH_DRAW) >= prob) {
                    ++st.branch_skips;
                    return false;
                }
                child.branch_gain /= prob;
                child.share /= prob;
            }
            return true;
        };
        // Whether the emission met in `cell` is light the line's last event already took by a map.
        const auto taken_by_map = [&](const Packet& q, int cell_index) {
            if (!q.mapped_taken) {
                return false;
            }
            const std::vector<int>& mc = lights_.mapped_cells();
            return std::find(mc.begin(), mc.end(), cell_index) != mc.end();
        };
        // What a ray-only line found, by the entry it read (a statistic for the short cut).
        const auto note = [&](const Packet& q, Colour found) {
            if (q.ray_only && q.tail_entry >= 0 && !bare) {
                st.tail_light.resize(static_cast<std::size_t>(in_.scene->numbering.entry_count), 0.0);
                st.tail_light[static_cast<std::size_t>(q.tail_entry)] += q.share * (found.x + found.y + found.z);
            }
        };
        for (;;) {
            if (p.at == Packet::At::EMPTY) {
                st.empty_stretches += 1;
                CarrierHit h;
                const auto* projected = p.leaves ? nullptr : r.lookup_direction(carrier_, p, view_index);
                view_index = -1;
                if (projected) {
                    h = *projected;
                }
                // A line that left a cell by a face into the empty space asks the frame's channels for the
                // region it enters next; they answer as the live search would, or ask it (exposed_hit).
                const int left_by = std::exchange(pass_face, -1);
                const bool listed =
                    !projected && !p.leaves && left_by >= 0 && in_.channels &&
                    in_.channels->bound_to(carrier_, in_.scene) &&
                    in_.channels->exposed_hit({p.cell, left_by, pass_st, p.point, p.direction, p.key}, h);
                if (p.leaves ||
                    (projected || listed ? h.cell < 0
                                         : !carrier_.first_region(p.point, p.direction, p.cell, p.key, &h))) {
                    // A line that has left every region is the empty space's: its ray
                    // part is asked (start INSIDE); with no empty space the line ends.
                    if (p.slots_only) {
                        return L;
                    }
                    if (empty_ >= 0 && carrier_.cell(empty_).rays.present()) {
                        const UnifiedCell& em = carrier_.cell(empty_);
                        Line out;
                        out.start = Line::Start::INSIDE;
                        out.carries = Line::Carries::RADIANCE;
                        out.weight = p.weight;
                        out.key = p.key;
                        out.origin = em.placement.to_local(p.point);
                        out.direction = em.placement.to_local_direction(p.direction);
                        Discard row;
                        const Answer a = em.rays.answer(out, row);
                        if (a.kind == Answer::Kind::EMIT && counted(p, empty_) && !taken_by_map(p, empty_)) {
                            L = L + p.share * a.radiance;
                            note(p, a.radiance);
                        }
                    }
                    return L;
                }
                p.since += h.distance;
                p.at = Packet::At::ENTER;
                p.cell = h.cell;
                p.face = h.face;
                p.st = h.st;
                p.point = h.point;
            }
            if (!(largest(p.weight) > 0.0)) {
                return L;
            }
            if (largest(p.weight) <= numerics().walk_cut_weight) {
                st.cut_by_weight += 1;
                return L;
            }
            if (p.events >= event_limit() || p.steps >= options_.max_steps) {
                st.cut_by_count += 1;
                return L;
            }
            if (p.shell_pending && p.at == Packet::At::ENTER) {
                p.shell_pending = false;
                const auto& dst = carrier_.cell(p.cell);
                if (!dst.source.present() && dst.declaration.gives != Gives::FIELD_ONLY && dst.rays.present() &&
                    shell_stop(p.cell, p.face, p.st, dst.placement.to_local_direction(-p.direction), false)) {
                    return L;
                }
            }
            // LEAVE is a new directed request. ENTER after a crossing is not.
            // Count here, after weight and depth rejection, also for in-place turns.
            if (p.at == Packet::At::LEAVE) {
                ++st.outgoing_walks;
            }
            p.steps += 1;
            p.key = mix64(p.key ^ KEY_STEP);
            st.steps += 1;
            st.tail_steps += p.ray_only ? 1 : 0;
            const int cell = p.cell;
            const UnifiedCell& c = carrier_.cell(cell);
            const bool split_hit =
                p.hit_share != 1 && std::binary_search(surface_sources_.begin(), surface_sources_.end(), cell);
            const Real hit_share = split_hit ? p.hit_share : Real(1);
            Line line;
#ifdef BOLT_CUDA_READ
            line.meeting = std::exchange(cached, nullptr);
#endif
            line.carries = Line::Carries::RADIANCE;
            line.weight = p.weight;
            line.key = p.key;
            line.direction = c.placement.to_local_direction(p.direction);
            switch (p.at) {
                case Packet::At::ENTER:
                    line.start = Line::Start::ENTER;
                    line.face = p.face;
                    line.st = p.st;
                    line.visibility_hint = r.entry_hint;
                    r.entry_hint.reset();
                    break;
                case Packet::At::INSIDE:
                    line.start = Line::Start::INSIDE;
                    line.origin = c.placement.to_local(p.point);
                    break;
                case Packet::At::LEAVE:
                    line.start = Line::Start::LEAVE;
                    line.handle = p.handle;
                    line.origin = c.placement.to_local(p.point);
                    break;
                case Packet::At::EMPTY:
                    break;
            }
            // A cell that gives the field part only has declared that its light is its bins
            // (the stand-in ray part the framework binds to it is for e = 0, the rays-only
            // equivalent): at any finite e a line that meets it is read like a cell with no
            // ray part, the e rule not asked.
            const bool bins_only = (e > 0.0 || r.lookup) && c.declaration.gives == Gives::FIELD_ONLY;
            if (!c.rays.present() || bins_only) {
                if (p.ray_only || p.slots_only) {
                    // A ray-only line ends at a cell with no ray part, or that gives the
                    // field only: it has no never-mixed light, what it would take there
                    // is in the field it has read.
                    return L;
                }
                st.field_only_ends += 1;
                // A cell with no ray part has no edges: a line that entered it reads its
                // out-field, the radiance leaving by the out-entry that holds the point
                // and the direction back along the line, and ends. Its picture is the
                // bins' mean: constant over an out-entry's piece and square.
                if (p.at == Packet::At::ENTER) {
                    const int local =
                        locators_[static_cast<std::size_t>(cell)]->find(p.face, p.st, -1.0 * line.direction);
                    if (local >= 0) {
                        if (r.lookup) {
                            L = L + face_read(cell, p.face, p.st, -1.0 * line.direction, p.share * p.weight,
                                              bare ? nullptr : r.tally);
                            bump(st.face_by_cell, cell, static_cast<std::size_t>(carrier_.count()));
                        } else {
                            L = L + p.share * (p.weight * radiance(in_.solution->u, cell, false, local));
                        }
                        st.table_reads += 1;
                    } else {
                        // No out-entry holds the point and the direction: nothing is read, and it is counted.
                        st.face_unheld += 1;
                    }
                } else {
                    // The line starts inside a cell that has no ray part (a camera inside it): it reads
                    // nothing there (a picture of a cell's own inside is not defined), counted.
                    st.face_unheld += 1;
                }
                return L;
            }
            const bool row_mode = !r.lookup && static_cast<std::size_t>(cell) < options_.mode.size() &&
                                  options_.mode[static_cast<std::size_t>(cell)] == ReadMode::ROW;
            RowSum row_sum(*this, cell);
            LookupRow lookup_row;
            read2::Scratch items(lookup_row.items, read2::enabled() && split_flight());
            if (split_flight() && r.lookup && !bare && !p.reader && !p.ray_only && !p.slots_only && !r.batch &&
                !r.fragment && p.pushes < options_.push && c.rays.kernel && c.rays.line &&
                size_t(cell) < directional_.size() && directional_[cell].projection.query) {
                lookup_row.prepared = &directional_[cell].projection;
                lookup_row.stats = &st;
            }
            read2::IgnoredRow sink;
            const bool unused =
                !flight_products_.empty() && r.lookup && p.ray_only && (bare || !(p.observe_broad > 0) || !r.receiver);
            Receiver& receiver = unused     ? static_cast<Receiver&>(sink)
                                 : r.lookup ? static_cast<Receiver&>(lookup_row)
                                 : row_mode ? static_cast<Receiver&>(row_sum)
                                            : discard;
            line.rows = r.lookup || row_mode;
            // The first answer of a clean camera line may be one an earlier repetition kept. The packet and its key
            // are made as ever above, and every draw that follows has its own key.
            FlightPrefix* const prefix = p.steps == 1 && !bare && !p.reader && !p.events ? r.prefix : nullptr;
            const bool reused = prefix != nullptr && prefix->cell == cell;
            read2::Tick answer_cost;
#ifdef BOLT_READ2_RESIDENT
            const auto* root = std::exchange(r.primary, nullptr);
            if (root && line.start == Line::Start::ENTER && p.steps == 1 && !reused) {
                if (root->hit.directional_row) {
                    r.primary_used = lookup_row.project(root->hit.flight_chart, root->hit.point, -line.direction,
                                                        line.weight, {root->law, size_t(root->size)});
                } else {
                    for (int j = 0; j < root->size; ++j)
                        receiver.add({{SetKind::PRODUCT, root->product[j]}, root->index[j]}, root->weight[j]);
                    r.primary_used = true;
                }
            }
            const Answer a = root && r.primary_used ? root->hit.answer()
                             : reused               ? prefix->event.answer()
                                                    : c.rays.answer(line, receiver);
#else
            const Answer a = reused ? prefix->event.answer() : c.rays.answer(line, receiver);
#endif
            answer_cost.charge(read2::ANSWER);
            if (read2::costs && unused)
                ++read2::costs->unused;
            if (reused) {
                // The answer the cell was not asked: its row is the arrival kept, and it is not a step.
                lookup_row.projected = true;
                lookup_row.combined = prefix->field;
                --st.steps;
            }
            if (r.probe && p.reader && !bare && a.kind == Answer::Kind::EVENT && a.lines > 0) {
                r.receiver->branched = true;
            }
            if (a.kind != Answer::Kind::PASS) {
                p.shell_pending = false;
            }
            // The row an answer wrote before it is an event (a medium's in-scatter along the segment the
            // line crossed: formulation 9.5, "the read"): every answer of the look-up read has it read like
            // an event's, a segment that ends, is turned or passes alike.
            const auto read_segment_row = [&]() {
                if (!p.slots_only && !(p.ray_only && split_flight()) && r.lookup && !bare &&
                    !lookup_row.items.empty()) {
                    L = L + p.share * read_row(lookup_row, cell, a, *in_.solution, &st, p.direction, !r.fragment).field;
                    st.segment_rows += 1;
                }
            };
            // A fragment's run must return an event at the fragment's own surface (or the emission of an
            // emitter it is): anything else is counted and the run ends, it is not followed on.
            if (r.fragment && p.fragment_root && a.kind != Answer::Kind::EVENT && a.kind != Answer::Kind::EMIT) {
                r.missed = true;
                return Colour{};
            }
            if (p.slots_only && a.kind != Answer::Kind::EVENT && a.kind != Answer::Kind::PASS) {
                return L;
            }
            if (a.kind != Answer::Kind::PASS) {
                view_index = -1;
            }
            switch (a.kind) {
                case Answer::Kind::ENDED:
                    read_segment_row();
                    if (a.unresolved.x > 0.0 || a.unresolved.y > 0.0 || a.unresolved.z > 0.0) {
                        // Ended by the cell's work budget (a line trapped in glass): counted, and its flux booked:
                        // the pixel's share of the line times the weight the answer says it still carried.
                        st.unresolved_lines += 1;
                        st.unresolved_weight = st.unresolved_weight + p.share * a.unresolved;
                    }
                    return L;
                case Answer::Kind::EMIT:
                    read_segment_row();
                    if (counted(p, cell) && !taken_by_map(p, cell)) {
                        L = L + p.share * (hit_share * a.radiance);
                        note(p, hit_share * a.radiance);
                    } else if (r.fragment && p.fragment_root) {
                        r.suppressed = r.suppressed + p.share * a.radiance;
                    }
                    return L;
                case Answer::Kind::PASS: {
                    read_segment_row();
                    const bool straight = continues_straight(line, a.direction);
                    const Vec3 d = straight ? p.direction : c.placement.to_world_direction(a.direction);
                    const Vec3 pw = c.placement.to_world(a.point);
                    if (!straight) {
                        // The line is turned: what the last event took (a connection, a map) no longer
                        // stands for what it meets.
                        p.connected = false;
                        p.mapped_taken = false;
                        p.hit_share = 1;
                    }
                    p.since += length(pw - p.point);
                    p.weight = a.weight;
                    if (p.shell_pending) {
                        if (!straight || !p.connected || p.steps >= options_.max_steps || p.events >= event_limit() ||
                            !(largest(p.weight) > numerics().walk_cut_weight)) {
                            p.shell_pending = false;
                        } else if (shell_stop(cell, a.face, a.st, -a.direction, true)) {
                            return L;
                        }
                    }
                    // A line reads the field only while it is connected: its unreflected
                    // light was taken by connection and nothing has turned it since.
                    if (!p.slots_only && p.reader && !p.ray_only && p.connected && connectable_ && e > 0.0) {
                        const int local =
                            locators_[static_cast<std::size_t>(cell)]->find(a.face, a.st, -1.0 * a.direction);
                        if (local < 0) {
                            st.unreadable += 1;
                        } else {
                            const CellEntries& en = in_.scene->cell_entries[static_cast<std::size_t>(cell)];
                            const std::size_t li = static_cast<std::size_t>(local);
                            const int global = in_.scene->numbering.in_global[static_cast<std::size_t>(cell)][li];
                            const Real area = en.pieces[static_cast<std::size_t>(en.in_ref[li].piece)].area;
                            const std::size_t g = static_cast<std::size_t>(global);
                            const Colour dp = in_.solution->d_pos.empty() ? Colour{} : in_.solution->d_pos[g];
                            const Colour dd = in_.solution->d_dir.empty() ? Colour{} : in_.solution->d_dir[g];
                            const Colour w = ratio(p.weight, p.origin_weight);
                            if (reads_entry(e, w, p.since / std::sqrt(area), dp, dd, p.lref)) {
                                L = L + p.share * (p.weight * radiance(in_.solution->xu, cell, true, local));
                                st.reads += 1;
                                // The CLASSICAL lines read (the sources as rays): the field holds mixed light
                                // only, so the never-mixed light that arrives along this line is carried on
                                // by the line as a ray-only line (unless the lamp side's channels say no
                                // such light lands on this entry: the short cut).
                                if (options_.skip_ray_only && !in_.never_mixed_landed.empty() &&
                                    !(in_.never_mixed_landed[g] > 0.0)) {
                                    st.tail_skipped += 1;
                                    return L;
                                }
                                p.ray_only = true;
                                p.tail_entry = global;
                            } else {
                                st.refused += 1;
                                std::vector<long>& by_cell =
                                    dir_alone_refuses(e, w, dd, p.lref) ? st.refused_dir : st.refused_pos;
                                by_cell.resize(static_cast<std::size_t>(carrier_.count()), 0);
                                by_cell[static_cast<std::size_t>(cell)] += 1;
                            }
                        }
                    }
                    p.point = pw;
                    p.direction = d;
                    const Across x = carrier_.across(cell, a.face, p.point, p.key);
                    if (!straight || x.cell >= 0) {
                        view_index = -1;
                    }
                    if (x.cell >= 0) {
                        p.at = Packet::At::ENTER;
                        p.cell = x.cell;
                        p.face = x.face;
                        p.st = x.st;
                    } else {
                        p.at = Packet::At::EMPTY;
                        pass_face = a.face;
                        pass_st = a.st;
                    }
                    continue;
                }
                case Answer::Kind::EVENT:
                    break;
            }
            // A row, map or field-law connection accounts for the field response only.
            // Where ray slots go on, their continuous response to a discrete source
            // cannot be drawn by hitting it. Sum it once, before selecting child lines.
            const auto discrete_slots = [&]() {
                Colour sum{};
                if (!c.rays.line || !c.rays.line_kernel || a.lines <= 0) {
                    return sum;
                }
                const Vec3 point = c.placement.to_world(a.point);
                for (std::size_t k = 0; k < n_sources; ++k) {
                    const Vec2 u{uniform(p, PURPOSE_POINTS + 2 * k), uniform(p, PURPOSE_POINTS + 2 * k + 1)};
                    sum = sum + connector_.discrete_slots(cell, a, point, p.key, k, u, &st);
                }
                return sum;
            };
            const Real slot_share = p.slot_share;
            p.slot_share = 1;
            if (p.slots_only) {
                const Colour slots = slot_share * (p.weight * discrete_slots());
                note(p, slots);
                const Colour direct = p.share * slots;
                if (!bare && !p.reader && r.tally != nullptr) {
                    r.tally->carried = r.tally->carried + direct;
                }
                return direct;
            }
            // For m stored nodes the drawn continuation has weight m*w_i.
            // Integrate just its next discrete term as sum_i w_i*D_i instead:
            // keep the same walk weight for cuts and divide this term by m.
            const auto next_slots = [&](Packet& child, const GoesOn& g) {
                // In shared mode the selected slot also estimates its next discrete term.
                // Its weight already includes the selection factor; do not divide it again.
                if (((shared() || options_.gather == GatherMode::SPLIT) && r.lookup) || !g.of_lattice ||
                    g.factor <= 1 || n_sources == 0) {
                    return;
                }
                child.slot_share = Real(1) / g.factor;
                for (int j = a.lines - static_cast<int>(g.factor); j < a.lines; ++j) {
                    if (j == g.index) {
                        continue;
                    }
                    const auto purpose = PURPOSE_LINE + 2 * j;
                    const Vec2 u{uniform(p, purpose), uniform(p, purpose + 1)};
                    if (auto* q = query_counts()) {
                        ++q->slots;
                    }
                    const LineDraw d = c.rays.line(a.handle, j, u);
                    Packet side = child;
                    side.slots_only = true;
                    side.point = c.placement.to_world(d.origin);
                    side.direction = continues_straight(line, d.direction)
                                         ? p.direction
                                         : c.placement.to_world_direction(d.direction);
                    side.weight = g.factor * (p.weight * d.weight);
                    side.key = mix64(p.key ^ (KEY_LINE * (j + 1)));
                    ++st.chain_lines;
                    L = L + run(side, r, bare);
                }
            };
            // Partition the integrand, not the mass of a stored node. For the slot's
            // continuous density p and a common lower bound b of the source proposal,
            // the line keeps p/(p+b). Connect the complement using the actual PDF.
            Real proposal_floor = -1;
            const auto split_surface = [&](Packet& child, const GoesOn& g, Vec3 direction, bool straight) {
                child.hit_share = straight ? p.hit_share : Real(1);
                if (surface_sources_.empty() || !c.rays.line_kernel || bare) {
                    return;
                }
                const auto response = c.rays.line_kernel(a.handle, g.index, Toward{false, direction});
                if (!response) {
                    return;
                }
                const Vec3 x = c.placement.to_world(a.point);
                if (proposal_floor < 0) {
                    proposal_floor = std::numeric_limits<Real>::infinity();
                    for (const int s : surface_sources_) {
                        const auto& src = carrier_.cell(s);
                        const Real b = src.source.toward_density_lower(src.placement.to_local(x));
                        if (!(b > 0) || !std::isfinite(b)) {
                            proposal_floor = 0;
                            break;
                        }
                        proposal_floor = std::min(proposal_floor, b);
                    }
                }
                if (!(proposal_floor > 0)) {
                    return;
                }
                const auto lamp_share = [&](Real density) {
                    return density >= 0 && std::isfinite(density) ? Real(1) / (1 + density / proposal_floor) : Real(0);
                };
                // Avoid cancellation for a small but nonzero line share.
                const Real pdf = response->density;
                child.hit_share = pdf >= 0 && pdf < proposal_floor ? (pdf / proposal_floor) / (1 + pdf / proposal_floor)
                                                                   : 1 - lamp_share(pdf);
                Colour light{};
                const int gs = options_.g_direct_surface;
                const Real scale = Real(1) / (static_cast<Real>(gs) * gs);
                for (const int s : surface_sources_) {
                    const auto& src = carrier_.cell(s);
                    const auto seed = mix64(child.key ^ mix64(static_cast<std::uint64_t>(s)));
                    const Vec2 u{keyed_uniform(r.stream, r.sample, seed, PURPOSE_POINTS),
                                 keyed_uniform(r.stream, r.sample, seed, PURPOSE_POINTS + 1)};
                    // gs x gs points a surface source: one is the keyed draw itself, more are a lattice shifted by
                    // it on the torus, each point uniform and the mean unbiased.
                    for (int k = 0; k < gs * gs; ++k) {
                        const Vec2 point = lattice_point(k, u);
                        const auto t = src.source.toward(src.placement.to_local(x), point);
                        if (!t.reachable || !(t.density > 0) || !(largest(t.radiance) > 0)) {
                            continue;
                        }
                        const Vec3 target = src.placement.to_world(t.point);
                        const Vec3 d = target - x;
                        const Real r2 = dot(d, d);
                        if (!(r2 > 0)) {
                            continue;
                        }
                        Real inv_pdf = 1 / t.density;
                        if (t.measure == DensityMeasure::AREA) {
                            const Real cosine = -dot(src.placement.to_world_direction(t.normal), d) / std::sqrt(r2);
                            if (!(cosine > 0)) {
                                continue;
                            }
                            inv_pdf *= cosine / r2;
                        }
                        const auto kv =
                            c.rays.line_kernel(a.handle, g.index, Toward{true, c.placement.to_local(target)});
                        if (!kv || !(largest(kv->value) > 0)) {
                            continue;
                        }
                        ++st.connections;
                        const Colour T = segment_transmittance(carrier_, cell, kv->leaving, target, s, child.key);
                        if (!(largest(T) > 0)) {
                            ++st.blocked;
                            continue;
                        }
                        light = light + (scale * (lamp_share(kv->density) * inv_pdf)) * (kv->value * T * t.radiance);
                    }
                }
                const Colour direct = g.factor * (p.weight * light);
                L = L + p.share * direct;
                note(p, direct);
                if (!p.reader && r.tally != nullptr) {
                    r.tally->carried = r.tally->carried + p.share * direct;
                }
            };
            // A straight slot inherits the previous direct-light responsibility;
            // any turn starts a new one. Both kinds of continuations must agree.
            const auto slot_child = [&](const GoesOn& g) {
                const int i = g.index;
                const std::uint64_t purpose = PURPOSE_LINE + 2 * i;
                const Vec2 u{uniform(p, purpose), uniform(p, purpose + 1)};
                if (auto* q = query_counts()) {
                    ++q->slots;
                }
                const LineDraw d = c.rays.line(a.handle, i, u);
                Packet child = p;
                child.at = Packet::At::LEAVE;
                child.point = c.placement.to_world(d.origin);
                const bool straight = continues_straight(line, d.direction);
                child.direction = straight ? p.direction : c.placement.to_world_direction(d.direction);
                child.handle = a.handle;
                child.weight = g.factor * (p.weight * d.weight);
                child.lattice_spent = p.lattice_spent || g.of_lattice;
                child.connected = straight && p.connected;
                child.mapped_taken = straight && p.mapped_taken;
                child.since = 0.0;
                child.key = mix64(p.key ^ (KEY_LINE * (i + 1)));
                child.conditional = nullptr;
                split_surface(child, g, d.direction, straight);
                next_slots(child, g);
                return child;
            };
            // An event of a ray-only line: it takes the emission the event gives by the
            // classical rule and goes on along the event's ray lines. A broad row
            // observed here is evidence for the residual, never another term of L.
            if (p.ray_only) {
                // Sample only the wide row of this event, never its emission or discrete slots.
                // A slot child inherits responsibility for reaching a further wide row.
                if (!bare && p.observe_broad > 0 && r.receiver && !lookup_row.items.empty()) {
                    read2::Tick observe_cost;
                    Colour value{};
                    if (flight_products_.empty() || !box_value_.empty() || !aniso_box_.empty() ||
                        !read2::observe(flight_products_[cell], lookup_row.items, value))
                        value = read_row(lookup_row, cell, a, *in_.solution, &st, p.direction, true).field;
                    observe_cost.charge(read2::OBSERVE);
                    if (read2::costs)
                        ++read2::costs->observed;
                    r.receiver->continuation = r.receiver->continuation + (p.share * p.observe_broad) * value;
                    ++st.lookup_events;
                    st.row_entries += static_cast<long>(lookup_row.items.size());
                    bump(st.lookup_by_cell, cell, static_cast<std::size_t>(carrier_.count()));
                }
                p.events += 1;
                if (a.value && counted(p, cell)) {
                    L = L + p.share * (hit_share * *a.value);
                    note(p, hit_share * *a.value);
                }
                // Only the mixed component was read at the face. A discrete source
                // followed by a ray slot is part of the never-mixed tail.
                const Colour slots = slot_share * (p.weight * discrete_slots());
                L = L + p.share * slots;
                note(p, slots);
                // A walk by lines alone draws ONE line of a lobe's lattice at every event (the
                // classical rule: one line an event for what is drawn).
                // The HEAVIEST of the lines goes on in this same loop and only the others start a
                // run of their own: the others' weights fall by half or more a level (the lines
                // of an event share its weight), so the depth of the recursion is the logarithm of
                // the cut's weight, never a chain's length (light caught between the sides of a
                // glass solid goes on for a thousand events).
                const std::vector<GoesOn> on = lines_that_go_on(c.rays.line ? a.lines : 0, a.handle.lattice, true,
                                                                uniform(p, PURPOSE_LATTICE_PICK));
                if (on.empty()) {
                    return L;
                }
                std::vector<Packet> children;
                children.reserve(on.size());
                std::size_t heaviest = 0;
                for (const GoesOn& g : on) {
                    const int i = g.index;
                    Packet child = slot_child(g);
                    if (sharp_split(a.lines, a.handle.lattice, i) && !selected(child)) {
                        continue;
                    }
                    if (largest(child.weight) > largest(children.empty() ? Colour{} : children[heaviest].weight)) {
                        heaviest = children.size();
                    }
                    children.push_back(child);
                }
                for (std::size_t k = 0; k < children.size(); ++k) {
                    if (k != heaviest) {
                        L = L + run(children[k], r, bare);
                    }
                }
                if (children.empty()) {
                    return L;
                }
                p = children[heaviest];
                continue;
            }
            // An event.
            p.events += 1;
            // A fragment whose event lets a line go on (a mirror's or glass's branch, a narrow lobe's
            // line) is not an integrating event: it is marked, a terminal for no gather.
            if (r.fragment && p.fragment_root &&
                !lines_that_go_on(c.rays.line ? a.lines : 0, a.handle.lattice, true, 0.0).empty()) {
                r.marked = true;
                return Colour{};
            }
            if (r.fragment && p.fragment_root && a.visibility.key != p.fragment_key) {
                // The first event is another surface than the fragment's: not its light.
                r.missed = true;
                return Colour{};
            }
            const bool camera_event = !p.reader;
            (camera_event ? st.camera_events : st.reader_events) += 1;
            const Vec3 xw = c.placement.to_world(a.point);
            if (r.site_depth >= 0 && p.events == r.site_depth + 1) {
                r.first_distance = length(xw - r.site_point);
            }
            if (a.value && counted(p, cell) && !taken_by_map(p, cell)) {
                L = L + p.share * (hit_share * *a.value);
                if (camera_event && r.tally != nullptr && !bare) {
                    r.tally->value = r.tally->value + p.share * (hit_share * *a.value);
                }
            } else if (a.value && r.fragment && p.fragment_root) {
                r.suppressed = r.suppressed + p.share * *a.value;
            }
            // A camera event whose answer has a row, in the read by look-up: the row stands for
            // the event's field part (no lattice of lines is drawn), the line-carried arrival at
            // it is taken by the realisation asked.
            // The event is one the row is to read (not an integrating event that still pushes its
            // weight through lines).
            // The arrival of an event is READ from the solved field, which holds all the light (the
            // sources' first flight too), where the weight is not pushed through it: the camera's event at
            // push = 0, a fragment of the first pass, the end of a pushed line. Nothing is added to such a
            // read. A fragment of a later pass is a pushed event: it takes the sources' emission term
            // itself and gathers over the pass before.
            const bool reads_here = r.lookup && (r.fragment ? (p.fragment_root ? r.pass == 1 : p.pushes >= r.pass)
                                                 : pushing  ? (p.pushes >= options_.push || (r.batch && camera_event))
                                                            : camera_event);
            const bool lookup_event = reads_here && !lookup_row.items.empty();
            if (r.walk != nullptr) {
                // The walk to the camera's first event (7.3) ends here. The event is kept where the read will
                // take the sources' light by the maps, with the sky beams entered for it.
                const Vec3 normal = c.placement.to_world_direction(a.visibility.geometric_normal);
                if (camera_event && !bare && !lookup_event && options_.arrival == ArrivalMode::MAP &&
                    !lights_.sky_beams().empty() && sky_on_axis(normal)) {
                    r.walk->found = true;
                    r.walk->cell = cell;
                    r.walk->point = xw;
                    r.walk->normal = normal;
                    r.walk->key = a.visibility.key;
                    lights_.sky_enter(cell, a, xw, p.key, r.stats, r.walk->entered);
                }
                return L;
            }
            // What the stage proved for this event, where it is the camera line's first (7.3).
            const SkyEvent* certified =
                r.sky != nullptr && camera_event && p.events == 1 && r.sky->same(cell, xw, a.visibility.key) ? r.sky
                                                                                                             : nullptr;
            RowRead rr;
            if (lookup_event) {
                rr = read_row(lookup_row, cell, a, *in_.solution, &st, p.direction, !r.fragment);
                if (r.tally != nullptr) {
                    r.tally->row_sum = r.tally->row_sum + p.share * rr.arrival_weight;
                }
            } else if (reads_here && camera_event) {
                // Counted only where the row is to be read and the cell has none: a line is made then.
                st.fallback_events += 1;
                bump(st.fallback_by_cell, cell, static_cast<std::size_t>(carrier_.count()));
                if (r.tally != nullptr) {
                    r.tally->random = true;
                }
            }
            // Spatial aggregation still needs a clean first event and a surface certificate.
            // A Flight read is local: a texture is applied by the row, never averaged or divided out.
            const bool plain = camera_event && !bare && !a.lines && !a.value && !a.segment_row_items &&
                               (lookup_row.projected || !lookup_row.items.empty());
            const bool primary = plain && p.events == 1 && p.share == 1 && p.weight.x == 1 && p.weight.y == 1 &&
                                 p.weight.z == 1 && L.x == 0 && L.y == 0 && L.z == 0;
            const auto record_row = [&] {
                ++st.lookup_events;
                st.row_entries += static_cast<long>(lookup_row.items.size());
                bump(st.lookup_by_cell, cell, static_cast<std::size_t>(carrier_.count()));
            };
            if (r.receiver && !flight() && primary &&
                (lookup_event || (hybrid() && connectable_ && c.rays.kernel && c.rays.line)) &&
                c.abilities.has(Ability::DIFFUSE_SURFACE_POINT) && c.abilities.diffuse_point) {
                if (auto pt = c.abilities.diffuse_point(a.handle); pt && pt->surface >= 0) {
                    auto& sample = *r.receiver;
                    sample.cell = cell;
                    sample.surface = pt->surface;
                    sample.side = pt->side;
                    sample.local = pt->point;
                    sample.chart = pt->chart;
                    sample.position = xw;
                    sample.normal = c.placement.to_world_direction(pt->geometric_normal);
                    sample.reflectance = pt->reflectance;
                    r.probe = hybrid();
                    if (r.probe) {
                        sample.field = read_row(lookup_row, cell, a, *in_.solution, &st, p.direction, true).field;
                        record_row();
                    } else
                        sample.field = rr.field;
                }
            }
            Colour remainder{};
            bool ready = false;
            if (flight() && plain && !lookup_event && c.rays.kernel && c.rays.line &&
                c.abilities.has(Ability::FLIGHT_PARTITION) &&
                (a.flight_diffuse_row || (split_flight() && a.flight_directional_row)) &&
                (split_flight() || (primary && c.abilities.diffuse_point && c.abilities.diffuse_point(a.handle)))) {
                RowRead projected;
                bool complete = true;
                if (lookup_row.projected)
                    projected.field = lookup_row.combined;
                else if (chart_read()) {
                    complete = surface_row(lookup_row, cell, a, projected, st);
                } else {
                    const auto& products = in_.solution->products[cell];
                    for (const auto& it : lookup_row.items) {
                        const auto& u = it.unknown;
                        if (u.set.kind != SetKind::PRODUCT || size_t(u.set.index) >= product_names_[cell].size()) {
                            complete = false;
                            break;
                        }
                        const auto& name = product_names_[cell][u.set.index];
                        const auto product = name == ARRIVAL_FIELD ? "scattered_arrival"
                                             : name == "slopes"    ? "scattered_slopes"
                                                                   : "";
                        const auto v = products.find(product);
                        if (v == products.end() || size_t(u.index) >= v->second.size()) {
                            complete = false;
                            break;
                        }
                        projected.field = projected.field + it.weight * v->second[u.index];
                    }
                }
                const Colour e = projected.field;
                if (complete && e.x >= 0 && e.y >= 0 && e.z >= 0 && std::isfinite(e.x + e.y + e.z)) {
                    if (p.events == 1)
                        ++st.flight_hits;
                    else
                        ++st.flight_chain;
                    if (!reused) {
                        record_row();
                    }
                    remainder = p.share * e;
                    if (!reused && primary && prefix != nullptr && a.repeatable_event) {
                        prefix->event = RepeatedEvent::of(a);
                        prefix->field = e;
                        prefix->cell = cell;
                    }
                    if (r.receiver && primary && split_flight() && !flight_no_turns_ && a.flight_chart >= 0) {
                        auto& s = *r.receiver;
                        s.cell = cell;
                        s.chart = a.flight_chart;
                        s.position = xw;
                        s.local = a.point;
                        s.normal = c.placement.to_world_direction(a.visibility.geometric_normal);
                        s.field = remainder;
                    }
                    ready = true;
                } else
                    ++st.flight_refused;
            }
            // The segment's in-scatter at an event the weight is pushed through: the first items of its row
            // (Answer::segment_row_items) are the medium's along the segment, read from the field; the
            // rest of the row is the event's own and is not read (the weight goes through the event).
            if (r.lookup && !bare && !lookup_event && a.segment_row_items > 0 && !lookup_row.items.empty()) {
                LookupRow segment;
                const std::size_t count =
                    std::min(static_cast<std::size_t>(a.segment_row_items), lookup_row.items.size());
                segment.items.assign(lookup_row.items.begin(),
                                     lookup_row.items.begin() + static_cast<std::ptrdiff_t>(count));
                L = L + p.share * read_row(segment, cell, a, *in_.solution, &st, p.direction, !r.fragment).field;
                st.segment_rows += 1;
            }
            // The direct light by connection: a lattice of points a source at a camera
            // event (per unit weight; `skip_mapped`: the sources the light maps take are left
            // out), one point at an event of a reader's line.
            const auto connect_lattice = [&](bool skip_mapped) {
                const int gd = options_.g_direct;
                Colour sum_all{};
                for (std::size_t k = 0; k < n_sources; ++k) {
                    const Real ou = uniform(p, PURPOSE_POINTS + 2 * k), ov = uniform(p, PURPOSE_POINTS + 2 * k + 1);
                    const bool skip = skip_mapped && lights_.mapped(connector_.sources()[k]);
                    // A source with a broad part that no pencil represents gives that part by its own connection:
                    // beside the map of its narrow part (a source that has a map), or whole where it has no narrow
                    // part. A source with a narrow part and no map keeps the connection to the whole source: the two
                    // never add.
                    const Source& source = carrier_.cell(connector_.sources()[k]).source;
                    if (source.toward_broad && (skip || !source.toward_rays)) {
                        sum_all = sum_all + connector_.broad(cell, a, xw, Colour{1, 1, 1}, p.key, k, Vec2{ou, ov},
                                                             options_.sky_draws, &st);
                        if (r.tally != nullptr && !bare) {
                            r.tally->random = true;
                        }
                        continue;
                    }
                    if (skip) {
                        continue;  // No broad part: the maps hold the source's whole light.
                    }
                    Colour sum{};
                    for (int b = 0; b < gd; ++b) {
                        for (int aa = 0; aa < gd; ++aa) {
                            const Vec2 u = lattice_point(b * gd + aa, Vec2{ou + Real(0.5), ov + Real(0.5)});
                            sum =
                                sum + connector_.connection(cell, a, xw, Colour{1.0, 1.0, 1.0}, p.key, k, u, &st, skip);
                        }
                    }
                    sum_all = sum_all + (1.0 / (static_cast<Real>(gd) * gd)) * sum;
                }
                return sum_all;
            };
            Colour Dp{};
            bool took_maps = false;
            if (lookup_event) {
                // The arrival is read from the solved field: nothing is added to it (no map, no
                // connection, no deposit: the field holds the sources' light).
            } else if (camera_event) {
                // (An event with no row in the read by look-up takes the direct light of the
                // sources that have a map by the map too: the same light as their connection.)
                const bool maps = r.lookup && options_.arrival == ArrivalMode::MAP && !lights_.mapped_cells().empty();
                took_maps = maps;
                Dp = connect_lattice(maps);
                const Colour connected = Dp;
                // A source taken by a lattice of connections (no map) gives the pixel a keyed random part,
                // which the repetitions measure; where every source has its map the part is exact.
                if (r.tally != nullptr && !bare) {
                    for (const int s : connector_.sources()) {
                        if (!(maps && lights_.mapped(s))) {
                            r.tally->random = true;
                        }
                    }
                }
                Colour mapped_light{};
                // Export only: the counts the map's direct term adds to the statistics at this event.
                const auto counts_now = [&st]() {
                    return std::array<long long, 12>{st.support_triangles, st.shadow_clip_edges, st.box_tests,   st.box_skipped,
                                                     st.support_requests,  st.support_success,   st.area_draws,  st.area_proposals,
                                                     st.patch_lit,         st.patch_shadow,      st.patch_mixed, st.bin_visibility};
                };
                const bool hooked = static_cast<bool>(direct_hook) && p.events == 1;
                const auto before = hooked ? counts_now() : std::array<long long, 12>{};
                if (maps) {
                    if (reused && prefix->mapped) {
                        mapped_light = prefix->fixed;
                        Dp = Dp + mapped_light;
                    } else {
                        read2::Tick direct_cost;
#ifdef BOLT_CUDA_READ
                        if (r.area && primary && ready && !flight_no_turns_ && !r.probe && p.steps == 1 && Dp.x == 0 &&
                            Dp.y == 0 && Dp.z == 0) {
                            read2::capture = r.area;
#ifdef BOLT_READ2_RESIDENT
                            if (auto* event = r.area->event) {
                                if (a.handle.lines >= 0 && a.handle.lines <= event->lines && !a.handle.collision &&
                                    !a.handle.narrow && a.handle.carried == 1 && c.rays.trace_start &&
                                    (event->piece = c.rays.trace_start(a.handle)) >= 0) {
                                    event->lines = a.handle.lines;
                                    std::copy_n(a.handle.word.data(), 4, event->word);
                                } else
                                    r.area->event = nullptr;
                            }
#endif
                        }
#endif
                        mapped_light = lights_.direct(cell, a, xw, Colour{1.0, 1.0, 1.0}, p.key, &st, certified);
#ifdef BOLT_CUDA_READ
                        read2::capture = nullptr;
#endif
                        direct_cost.charge(read2::DIRECT);
                        Dp = Dp + mapped_light;
                        if (prefix != nullptr && prefix->cell == cell && lights_.fixed_direct()) {
                            prefix->mapped = true;
                            prefix->fixed = mapped_light;
                        }
                    }
                }
                if (hooked) {
                    auto delta = counts_now();
                    for (std::size_t k = 0; k < delta.size(); ++k) {
                        delta[k] -= before[k];
                    }
                    direct_hook(p.key, connected, mapped_light, delta);
                }
                if (ready) {
                    if (!split_flight() || flight_no_turns_) {
                        const Colour direct = p.share * (p.weight * Dp);
                        if (r.tally)
                            r.tally->carried = r.tally->carried + direct;
                        return L + direct + remainder;
                    }
                    // Only the broad response is in remainder. Direct light is
                    // added below, and the turned line slots stay live on this pixel.
                    L = L + remainder;
                }
                if (r.probe) {
                    r.receiver->direct = Dp;
                }
                L = L + p.share * (p.weight * Dp);
                if (r.tally != nullptr && !bare) {
                    r.tally->carried = r.tally->carried + p.share * (p.weight * Dp);
                }
            } else {
                // An event of a reader's line: one connection a source; in the expanded look-up
                // the sources that have a map are taken by the map, as at the camera's event.
                const bool maps = pushing && options_.arrival == ArrivalMode::MAP && !lights_.mapped_cells().empty();
                took_maps = maps;
                if (maps) {
                    read2::Tick direct_cost;
                    L = L + p.share * lights_.direct(cell, a, xw, p.weight, p.key, &st);
                    direct_cost.charge(read2::DIRECT);
                }
                for (std::size_t k = 0; k < n_sources; ++k) {
                    const bool mapped = maps && lights_.mapped(connector_.sources()[k]);
                    const Source& source = carrier_.cell(connector_.sources()[k]).source;
                    // The same rule as at the camera's event, above.
                    const bool broad = source.toward_broad && (mapped || !source.toward_rays);
                    if (mapped && !broad) {
                        continue;
                    }
                    const std::uint64_t purpose = PURPOSE_CONNECTION + 2 * k;
                    const Vec2 u{uniform(p, purpose), uniform(p, purpose + 1)};
                    if (broad) {
                        L = L + p.share * connector_.broad(cell, a, xw, p.weight, p.key, k, u, options_.sky_draws, &st);
                        if (r.tally != nullptr && !bare) {
                            r.tally->random = true;
                        }
                    } else {
                        L = L + p.share * connector_.connection(cell, a, xw, p.weight, p.key, k, u, &st);
                    }
                }
            }
            // A marked fragment has already returned. A bare reference takes
            // the direct response too, but does not launch sharp children.
            const Colour slot_response = discrete_slots();
            const Colour slot_direct = p.share * (slot_share * (p.weight * slot_response));
            L = L + slot_direct;
            if (!bare && camera_event && r.tally != nullptr) {
                r.tally->carried = r.tally->carried + slot_direct;
            }
            if (!bare) {
                // A lobe's lattice goes on whole the first time the chain meets one; after that one
                // line of a lattice, or the lattices would multiply at every event of the chain.
                for (GoesOn g : lines_that_go_on(c.rays.line ? a.lines : 0, a.handle.lattice, p.lattice_spent,
                                                 uniform(p, PURPOSE_LATTICE_PICK))) {
                    // Stratify only lattice slots. A selected slot carries its stratum's multiplicity,
                    // including at its next discrete response. Exact delta branches are never thinned here.
                    if ((shared() || options_.gather == GatherMode::SPLIT) && r.lookup && g.of_lattice &&
                        !p.lattice_spent && options_.lobes > 0 && a.handle.lattice > options_.lobes) {
                        const int count = a.handle.lattice;
                        const int j = g.index - (a.lines - count);
                        const auto groups = static_cast<std::int64_t>(options_.lobes);
                        const auto group = ((static_cast<std::int64_t>(j) + 1) * groups - 1) / count;
                        const int begin = static_cast<int>(group * count / groups);
                        const int size = static_cast<int>((group + 1) * count / groups) - begin;
                        if (j - begin != static_cast<int>(mix64(p.key ^ mix64(KEY_LATTICE + group)) % size)) {
                            continue;
                        }
                        g.factor = static_cast<Real>(size);
                    }
                    const int i = g.index;
                    ++st.chain_lines;
                    if (r.tally)
                        r.tally->random = true;
                    Packet child = slot_child(g);
                    if (!sharp_split(a.lines, a.handle.lattice, i) || selected(child)) {
                        r.stack.push_back(child);
                    }
                }
            }
            // A field-law continuation starts its own accounting.
            p.hit_share = 1;
            // The event's field part by look-up: its row times the solution; the line-carried
            // arrival was taken above, the ray lines go on above.
            if (lookup_event) {
                // Defer just the field response. No path weight, sharp child, emission or direct
                // visibility is reused at a neighbour. The enclosing run owns the local fallback.
                if (r.batch && camera_event && !bare && !a.value && !a.lines && !a.segment_row_items && connectable_ &&
                    c.rays.kernel && c.rays.line &&
                    dot(a.visibility.geometric_normal, a.visibility.geometric_normal) > 0) {
                    const bool secondary = p.events > 1;
                    const auto spacing = static_cast<std::uint64_t>(options_.spacing);
                    const bool sample =
                        secondary ? (spacing == 1 || mix64(p.key ^ KEY_LATTICE) % (2 * spacing * spacing) == 0)
                                  : r.batch->primary_site;
                    const SiteKey key{xw, c.placement.to_world_direction(a.visibility.geometric_normal), cell,
                                      a.visibility.side,
                                      c.rays.kernel(a.handle, Toward{false, a.visibility.geometric_normal}).value};
                    const bool maps = options_.arrival == ArrivalMode::MAP && !lights_.mapped_cells().empty();
                    const Colour unit{1, 1, 1};
                    const Colour direct = connect_lattice(maps) +
                                          (maps ? lights_.direct(cell, a, xw, unit, p.key, &st, certified) : Colour{});
                    const Colour weight = p.share * p.weight;
                    r.batch->pixel.requests.push_back({key, weight, weight * direct, p.share * rr.field, secondary});
                    if (sample) {
                        Run inner;
                        inner.lookup = true;
                        inner.stats = &st;
                        inner.stream = r.stream;
                        inner.sample = r.sample;
                        const int g = options_.g, count = g * g, stride = rank_stride(g);
                        const Real ou = uniform(p, PURPOSE_LATTICE), ov = uniform(p, PURPOSE_LATTICE + 1);
                        if (auto* counts = query_counts()) {
                            counts->rank_draws += count;
                        }
                        for (int j = 0; j < count; ++j) {
                            const int k = static_cast<int>((static_cast<std::uint64_t>(j) * stride) % count);
                            const auto d =
                                c.rays.line(a.handle, a.lines, {shifted(j, count, ou), shifted(k, count, ov)});
                            if (!(largest(d.weight) > 0)) {
                                continue;
                            }
                            Packet child = p;
                            child.at = Packet::At::LEAVE;
                            child.point = c.placement.to_world(d.origin);
                            child.direction = c.placement.to_world_direction(d.direction);
                            child.handle = a.handle;
                            child.weight = d.weight;
                            child.origin_weight = unit;
                            child.connected = true;
                            child.reader = true;
                            child.pushes = 1;
                            child.mapped_taken = maps;
                            child.since = 0;
                            child.share = Real(1) / count;
                            child.key = mix64(p.key ^ (KEY_LATTICE * (j + 1)));
                            child.conditional = nullptr;
                            child.direction_sample = -1;
                            ++st.lattice_lines;
                            inner.stack.push_back(child);
                        }
                        if (carrier_.compact_view()) {
                            inner.prepare_view(cell, inner.stack);
                        }
                        Colour indirect{};
                        const bool collect = exchange();
                        auto& draws = r.batch->pixel.draws;
                        std::size_t end = 0;
                        if (collect) {
                            if (!draws) {
                                draws = std::make_unique<std::vector<SiteDraw>>();
                                draws->reserve(static_cast<std::size_t>(count));
                            }
                            end = draws->size() + static_cast<std::size_t>(count);
                            inner.site_depth = p.events;
                            inner.site_point = xw;
                        }
                        while (!inner.stack.empty()) {
                            const auto child = inner.stack.back();
                            inner.stack.pop_back();
                            // Each root is followed by its entire subtree in LIFO order.
                            if (collect && child.events == p.events) {
                                inner.first_distance = 0;
                                draws->emplace_back();
                            }
                            const Colour value = run(child, inner, false);
                            indirect = indirect + value;
                            if (collect) {
                                draws->back().value = draws->back().value + value;
                                draws->back().distance = inner.first_distance;
                            }
                        }
                        if (collect) {
                            // Zero-weight directions were not pushed; they still count in the mean.
                            draws->resize(end);
                        }
                        r.batch->pixel.sites.push_back({key, indirect});
                    }
                    if (r.tally) {
                        r.tally->random = true;
                    }
                } else {
                    L = L + p.share * rr.field;
                }
                if (r.tally != nullptr) {
                    r.tally->delta = r.tally->delta + p.share * rr.delta;
                    r.tally->span = r.tally->span + p.share * rr.span;
                }
                st.lookup_events += 1;
                st.row_entries += static_cast<long>(lookup_row.items.size());
                bump(st.lookup_by_cell, cell, static_cast<std::size_t>(carrier_.count()));
                return L;
            }
            // The event's field part: its row times the solution, where the cell takes
            // that mode and its row is one it may take.
            if (row_mode && row_sum.count > 0 && (!row_sum.entries || options_.bare_rows)) {
                L = L + p.share * row_sum.value;
                st.row_reads += 1;
                return L;
            }
            // A fragment of a later pass is a pushed event: its light is the gather over the pass before (the
            // sources' emission term was taken above).
            if (r.fragment && p.fragment_root && r.pass >= 2 && field_ != nullptr) {
                Colour sum{};
                if (gather(p, r, cell, a, xw, took_maps, &sum)) {
                    L = L + p.share * sum;
                    return L;
                }
            }
            if (!c.rays.line) {
                return L;
            }
            const int n = a.lines;
            if (!camera_event) {
                // One draw of the field-law line continues the line; the reader's own
                // light stays the first event's.
                const Vec2 u = p.conditional
                                   ? p.conditional->sample(cell)
                                   : Vec2{uniform(p, PURPOSE_LINE + 2 * n), uniform(p, PURPOSE_LINE + 2 * n + 1)};
                p.conditional = nullptr;
                if (auto* q = query_counts()) {
                    ++q->continuations;
                }
                const LineDraw d = c.rays.line(a.handle, n, u);
                p.at = Packet::At::LEAVE;
                p.point = c.placement.to_world(d.origin);
                p.direction = c.placement.to_world_direction(d.direction);
                p.handle = a.handle;
                p.weight = p.weight * d.weight;
                p.connected = static_cast<bool>(c.rays.kernel);
                p.since = 0.0;
                p.key = mix64(p.key ^ (KEY_LINE * (n + 1)));
                p.pushes += 1;
                p.fragment_root = false;
                p.mapped_taken = took_maps;
                continue;
            }
            // The gather (7.1): the event's field part by the frame's fixed lattice of directions, the
            // light of each node read on the fragment beyond the point (no line is walked but where a node
            // lands on a marked fragment or on nothing), instead of the lattice of lines.
            if (!r.fragment && r.lookup && pushing && !bare && options_.gather == GatherMode::RASTER &&
                field_ != nullptr && field_->usable()) {
                Colour sum{};
                // At nodes on the event's patch where the key asks for them and the patch has them; else at
                // the pixel's own point.
                if (options_.nodes > 0 && gather_at_nodes(p, r, cell, a, xw, took_maps, &sum)) {
                    L = L + p.share * sum;
                    return L;
                }
                if (gather(p, r, cell, a, xw, took_maps, &sum)) {
                    L = L + p.share * sum;
                    return L;
                }
                st.gather_unknown += 1;
            }
            // Keep the original prefix and every explicit source connection above.
            // Until a prediction succeeds do not consume any lattice randomness.
            if (options_.observation && r.meeting && !r.predicted && camera_event && !bare && !r.fragment && r.lookup &&
                pushing && !p.pushes && p.steps == 1 && p.at == Packet::At::ENTER && connectable_ && c.rays.kernel &&
                !a.segment_row_items && !a.lines && !a.value && r.stack.empty() &&
                c.abilities.has(Ability::DIFFUSE_SURFACE_POINT) && c.abilities.diffuse_point) {
                ++st.observation_candidates;
                Colour v{};
                if (auto d = c.abilities.diffuse_point(a.handle);
                    d && options_.observation->evaluate(*r.meeting, cell, xw, *d, v, st.observation_query)) {
                    r.predicted = true;
                    return L + p.share * (p.weight * v);
                }
            }
            if (options_.gather == GatherMode::ANGULAR && pushing && !bare && !r.fragment) {
                ++st.angular_events;
                if (in_.projection && options_.push == 2 && p.pushes == 0 && !a.lines && !a.segment_row_items &&
                    !a.value && connectable_ && c.rays.kernel && c.abilities.has(Ability::DIFFUSE_SURFACE_POINT) &&
                    c.abilities.diffuse_point) {
                    Colour field{};
                    if (const auto point = c.abilities.diffuse_point(a.handle);
                        point && in_.projection->read(c.placement.to_world(point->point),
                                                      c.placement.to_world_direction(point->geometric_normal),
                                                      point->reflectance, field, st)) {
                        return L + p.share * (p.weight * field);
                    }
                }
                if (r.tally) {
                    r.tally->random = true;
                }
                Run inner;
                inner.lookup = true;
                inner.stats = &st;
                inner.stream = r.stream;
                inner.sample = r.sample;
                angular::Conditional conditional;
                const bool paired = options_.push == 2 && !p.pushes;
                auto* counts = query_counts();
                const auto draw = [&](Vec2 u, std::uint64_t key, bool pilot, Real area) {
                    if (counts) {
                        ++counts->angular_draws;
                    }
                    ++(pilot ? st.angular_pilots : st.angular_domains);
                    const LineDraw d = c.rays.line(a.handle, n, u);
                    Packet child = p;
                    child.at = Packet::At::LEAVE;
                    child.point = c.placement.to_world(d.origin);
                    child.direction = c.placement.to_world_direction(d.direction);
                    child.handle = a.handle;
                    child.weight = p.weight * d.weight;
                    child.connected = static_cast<bool>(c.rays.kernel);
                    child.reader = true;
                    child.pushes = p.pushes + 1;
                    child.mapped_taken = took_maps;
                    child.origin_weight = p.weight;
                    child.since = 0;
                    child.key = key;
                    child.share = pilot ? Real(1) : p.share * area;
                    child.conditional = paired ? &conditional : nullptr;
                    return child;
                };
                const auto carry = [&](const Packet& child, bool pilot) {
                    if (!(largest(child.weight) > 0)) {
                        return Colour{};
                    }
                    ++st.angular_lines;
                    ++st.lattice_lines;
                    inner.tally = pilot ? nullptr : r.tally;
                    inner.stack.push_back(child);
                    Colour answer{};
                    while (!inner.stack.empty()) {
                        const auto next = inner.stack.back();
                        inner.stack.pop_back();
                        answer = answer + run(next, inner, false);
                    }
                    return answer;
                };
                if (paired) {
                    // Use 4g² equal-weight root draws at two pushes.
                    // Each cell gets a conditional sequence, independent
                    // of the first lattice and of the per-draw transport keys.
                    const int g = 2 * options_.g;
                    const int count = g * g, stride = rank_stride(g);
                    const Real ou = uniform(p, PURPOSE_LATTICE), ov = uniform(p, PURPOSE_LATTICE + 1);
                    conditional.seed = mix64(p.key ^ 0x099db15e69305dabULL);
                    std::vector<Packet> roots;
                    // Buffer at most one block. Noncompact carriers stream one root at a time.
                    const int block = carrier_.compact_view() ? std::min(count, 64) : 1;
                    roots.reserve(block);
                    Colour sum{};
                    for (int j = 0; j < count; ++j) {
                        const int k = static_cast<int>((static_cast<std::uint64_t>(j) * stride) % count);
                        const Vec2 u{shifted(j, count, ou), shifted(k, count, ov)};
                        auto root = draw(u, mix64(p.key ^ (KEY_LATTICE * (j + 1))), false, Real(1) / count);
                        if (largest(root.weight) > 0) {
                            roots.push_back(root);
                        }
                        if (static_cast<int>(roots.size()) == block || j + 1 == count) {
                            inner.prepare_view(cell, roots);
                            for (const auto& child : roots) {
                                sum = sum + carry(child, false);
                            }
                            roots.clear();
                        }
                    }
                    return L + sum;
                }
                const auto evaluate = [&](Vec2 u, std::uint64_t key, bool pilot, Real area) {
                    return carry(draw(u, key, pilot, area), pilot);
                };
                return L + angular::integrate(options_.g, mix64(p.key ^ KEY_LATTICE), evaluate);
            }
            // A camera event: the lattice of g x g draws of the field-law line, shifted
            // by a keyed offset, each carried on as a line that may read.
            const int g = r.probe ? 1 : options_.g;
#ifdef BOLT_CUDA_READ
            const bool seeded = r.seed && p.steps == 1 && p.key == mix64(r.seed->key ^ KEY_STEP);
            const Real ou = seeded ? r.seed->shift.x : uniform(p, PURPOSE_LATTICE);
            const Real ov = seeded ? r.seed->shift.y : uniform(p, PURPOSE_LATTICE + 1);
#else
            const Real ou = uniform(p, PURPOSE_LATTICE), ov = uniform(p, PURPOSE_LATTICE + 1);
#endif
            const bool split = options_.gather == GatherMode::SPLIT;
            const bool rank =
                (split || options_.gather == GatherMode::RANK || shared()) && pushing && !bare && !r.fragment;
            SplitDomain domain;
            bool projected = false, complete = false;
            std::vector<Packet> lines;
            read2::Scratch line_storage(lines, read2::enabled() && split_flight());
            if (split && rank && in_.split && !a.lines && !a.value && !a.segment_row_items && connectable_ &&
                c.rays.kernel && c.abilities.has(Ability::DIFFUSE_SURFACE_POINT) && c.abilities.diffuse_point) {
                Colour complement{};
                if (const auto pt = c.abilities.diffuse_point(a.handle);
                    pt && in_.split->read(xw, c.placement.to_world_direction(pt->geometric_normal), pt->reflectance,
                                          complement, domain, st)) {
                    projected = true;
                    L = L + p.share * (p.weight * complement);
                    complete = domain.planes.empty();
                    const Real mu = domain.measure;
                    if (!complete && mu > 0 && mu <= 1) {
                        const int goal = std::max(1, int(std::ceil(mu * g * g - Real(.5))));
                        int tries = 0;
                        // Never trace a partial batch: rejection failure uses the independently shifted rank lattice.
                        for (; tries < 4 * g * g + 16 && int(lines.size()) < goal; ++tries) {
                            const auto purpose = 0x23f8c0b01a4fe02dULL + 2 * tries;
                            Vec3 w;
                            if (!domain.propose(uniform(p, purpose), uniform(p, purpose + 1), w)) {
                                continue;
                            }
                            Packet child = p;
                            child.at = Packet::At::LEAVE;
                            child.point = xw;
                            child.direction = w;
                            child.handle = a.handle;
                            child.weight = p.weight * pt->reflectance;
                            child.connected = true;
                            child.reader = true;
                            child.pushes = p.pushes + 1;
                            child.mapped_taken = took_maps;
                            child.origin_weight = p.weight;
                            child.since = 0;
                            child.share = p.share * mu / goal;
                            child.key = mix64(p.key ^ (KEY_LATTICE * (1 + lines.size())));
                            lines.push_back(child);
                        }
                        st.angular_pilots += tries;
                        if (auto* counts = query_counts()) {
                            counts->rank_draws += tries;
                        }
                        if (int(lines.size()) == goal) {
                            complete = true;
                            ++st.angular_domains;
                            if (r.tally) {
                                r.tally->random = true;
                            }
                        } else {
                            lines.clear();
                            ++st.angular_lines;
                        }
                    }
                }
            }
            if (!complete) {
                const int stride = rank ? rank_stride(g) : 0;
                if (auto* counts = query_counts()) {
                    (rank ? counts->rank_draws : counts->grid_draws) += static_cast<long long>(g) * g;
                }
                // Both lattices use a random shift, including a raster fallback. Decide before
                // discarding zero weights: a different repetition may reach a nonzero direction.
                if (r.lookup && !bare && !r.fragment && r.tally != nullptr) {
                    r.tally->random = true;
                }
                lines.reserve(static_cast<std::size_t>(g) * static_cast<std::size_t>(g));
                for (int b = 0; b < g; ++b) {
                    for (int aa = 0; aa < g; ++aa) {
                        Vec2 u;
                        if (rank) {
                            const int count = g * g, j = aa + g * b;
                            // One per quadrant and per quarter strip before the common shift.
                            constexpr int quarter[4] = {1, 3, 2, 0};
                            const int k = split && options_.shell > 1 && g == 2
                                              ? quarter[j]
                                              : static_cast<int>((static_cast<std::uint64_t>(j) * stride) % count);
                            u = {shifted(j, count, ou), shifted(k, count, ov)};
                        } else {
                            u = {shifted(aa, g, ou), shifted(b, g, ov)};
                        }
#ifdef BOLT_READ2_RESIDENT
                        read2::Tick draw_time;
                        const int slot = aa + g * b;
                        const bool precomputed = root && r.primary_used && root->draws && g == 2 && n == 0 &&
                                                 root->u[slot].x == u.x && root->u[slot].y == u.y;
                        const LineDraw d = precomputed ? root->child[slot] : c.rays.line(a.handle, n, u);
                        r.primary_draws += precomputed;
                        draw_time.charge(read2::DRAW);
#else
                        const LineDraw d = c.rays.line(a.handle, n, u);
#endif
                        Packet child = p;
                        child.at = Packet::At::LEAVE;
                        child.point = c.placement.to_world(d.origin);
                        child.direction = c.placement.to_world_direction(d.direction);
                        child.handle = a.handle;
                        child.weight = p.weight * d.weight;
                        child.connected = static_cast<bool>(c.rays.kernel);
                        child.reader = true;
                        child.pushes = p.pushes + 1;
                        child.mapped_taken = took_maps;
                        child.origin_weight = p.weight;
                        child.since = 0.0;
                        child.share = p.share / (static_cast<Real>(g) * g);
                        child.key = mix64(p.key ^ (KEY_LATTICE * (1 + aa + g * b)));
                        // One uniformly shifted stratum, before the zero-weight rejection.
                        if (aa == 0 && b == 0 && ready && r.receiver && r.receiver->cell >= 0 && p.events == 1)
                            child.observe_broad = Real(g) * g;
                        if (!projected || domain.contains(child.direction, 0, domain.planes.size())) {
                            lines.push_back(child);
                        }
                    }
                }
            }
            // A draw of weight 0 carries nothing (an event whose field law has no weight:
            // a glass ball, a forward-peaked medium): it is not carried.
            lines.erase(
                std::remove_if(lines.begin(), lines.end(), [](const Packet& q) { return !(largest(q.weight) > 0.0); }),
                lines.end());
            st.lattice_lines += static_cast<long>(lines.size());
            // The reader's own light (section 7), needed only where the boundary is
            // neither end: the direct light and the same lines read at their first face,
            // per unit weight.
            Colour lref{};
            if (!bare && e > 0.0 && !std::isinf(e)) {
                Colour sum{};
                for (const Packet& q : lines) {
                    Packet unit = q;
                    unit.weight = ratio(q.weight, p.weight);
                    unit.origin_weight = Colour{1.0, 1.0, 1.0};
                    unit.share = 1.0;
                    sum = sum + run(unit, r, true);
                }
                lref = Dp + slot_response + (1.0 / (static_cast<Real>(g) * g)) * sum;
                // The reader's own light's lines are lines of the read: their answers, empty stretches and
                // connections are kept (the bare run's counts go into the run's).
                // The bare lines are lines of the read: the counts they made are the run's (their answers as
                // `bare_steps`, so that the answers of the picture and of the reader's own light stay apart),
                // the weight of the lines their cells ended by a budget and the reads they could not make included.
                const ReadStats& bare_counts = r.scratch;
                r.stats->bare_steps += bare_counts.steps;
                r.stats->bare_walks += bare_counts.outgoing_walks;
                r.stats->map_unsure += bare_counts.map_unsure;
                r.stats->patch_unsure += bare_counts.patch_unsure;
                r.stats->patch_probes += bare_counts.patch_probes;
                r.stats->map_seen += bare_counts.map_seen;
                r.stats->map_hidden += bare_counts.map_hidden;
                r.stats->map_asked += bare_counts.map_asked;
                r.stats->bin_visibility += bare_counts.bin_visibility;
                r.stats->medium_probes += bare_counts.medium_probes;
                r.stats->support_triangles += bare_counts.support_triangles;
                r.stats->support_bounds += bare_counts.support_bounds;
                r.stats->box_tests += bare_counts.box_tests;
                r.stats->box_skipped += bare_counts.box_skipped;
                r.stats->support_requests += bare_counts.support_requests;
                r.stats->support_success += bare_counts.support_success;
                r.stats->area_draws += bare_counts.area_draws;
                r.stats->area_proposals += bare_counts.area_proposals;
                r.stats->area_accepted += bare_counts.area_accepted;
                r.stats->area_splits += bare_counts.area_splits;
                r.stats->shadow_clip_edges += bare_counts.shadow_clip_edges;
                r.stats->empty_stretches += bare_counts.empty_stretches;
                r.stats->connections += bare_counts.connections;
                r.stats->blocked += bare_counts.blocked;
                r.stats->unresolved_lines += bare_counts.unresolved_lines;
                r.stats->unresolved_weight = r.stats->unresolved_weight + bare_counts.unresolved_weight;
                r.stats->field_only_ends += bare_counts.field_only_ends;
                r.stats->face_unheld += bare_counts.face_unheld;
                r.stats->row_item_missing += bare_counts.row_item_missing;
                r.stats->segment_rows += bare_counts.segment_rows;
                r.stats->arrival_map += bare_counts.arrival_map;
                r.scratch = ReadStats{};
            }
            if (rank && carrier_.compact_view()) {
                r.prepare_view(cell, lines);
            }
#ifdef BOLT_CUDA_READ
            // A suspended root already owns a complete contiguous child
            // lattice. Hand it to the continuation wave without regrowing it.
            const bool handoff = r.area && r.stack.empty();
#else
            constexpr bool handoff = false;
#endif
            for (Packet& q : lines) {
                // Reuse the carrier's existing line-only continuation: no field
                // law or shell read. A straight emitter hit is already in Dp.
                if (ready && split_flight()) {
                    q.ray_only = true;
                    ++st.flight_lines;
                }
                q.shell_pending =
                    !r.probe && split && rank && options_.shell > 1 && q.connected && !q.slots_only && !q.ray_only;
                q.lref = lref;
                if (!handoff)
                    r.stack.push_back(q);
            }
            if (handoff)
                r.stack.swap(lines);
            return L;
        }
    }

    // The gather at an integrating event (docs/implementation.md 7.1, C). The cell's weight at the point
    // toward node d is its field-law line's density there times the solid angle of the node, scaled so that
    // the weights of the whole lattice sum to the law's field mass exactly (the lattice is a quadrature: its
    // sum is made exact); the mass is the mean weight of the field-law line over a regular 4 x 4 lattice of
    // its numbers. The light of the node is the light of the next fragment beyond the point along it, taken
    // between the raster's cells with the depth test (GatherField::beyond).
    bool Reader::gather(const Packet& p, Run& r, int cell, const Answer& a, Vec3 xw, bool took_maps,
                        Colour* sum) const {
        const UnifiedCell& c = carrier_.cell(cell);
        std::vector<Colour> w;
        const int known = law_weights(c, a, &w);
        if (known == 0) {
            return false;
        }
        *sum = Colour{};
        r.stats->gather_events += 1;
        if (known == 2) {
            return true;
        }
        const std::vector<DirectionNode>& nodes = field_->nodes();
        const std::size_t nd = nodes.size();
        // The surface the event is on, by identity: its own fragments are never beyond it.
        const GatherSelf self{cell, a.visibility.key, nullptr};
        // A line from the event along `direction` with the weight `weight`, carried to its next event by the
        // read's own code (the reference realisation, one line of the lattice).
        const auto line_from = [&](Vec3 direction, Colour weight, std::uint64_t key) {
            Packet child = p;
            child.at = Packet::At::LEAVE;
            child.point = xw;
            child.direction = direction;
            child.handle = a.handle;
            child.weight = weight;
            child.connected = static_cast<bool>(c.rays.kernel);
            child.reader = true;
            child.fragment_root = false;
            child.pushes = p.pushes + 1;
            child.mapped_taken = took_maps;
            child.origin_weight = p.weight;
            child.since = 0.0;
            child.key = key;
            r.stack.push_back(child);
        };
        // The value of every node along its centre: 0 landed (`light`), 1 a marked fragment (a line), 2 the line
        // leaves the scene (`light` the environment's), -1 no weight.
        std::vector<Colour> light(nd);
        std::vector<int> state(nd, -1);
        std::vector<char> branch(nd, 0);
        Colour gathered{};
        for (std::size_t k = 0; k < nd; ++k) {
            if (!(largest(w[k]) > 0.0)) {
                continue;
            }
            r.stats->gather_lookups += 1;
            long reference = -1;
            Colour left_out{};
            bool may_continue = false;
            state[k] = fragment_beyond_in(*field_, static_cast<int>(k), xw, &light[k], &reference, self, &left_out,
                                          &may_continue);
            branch[k] = may_continue;
            // The landing's whole value along its segment (the emission an event with no kernel must count, the
            // medium's transmittance and in-scatter), once.
            if (state[k] == 0) {
                light[k] = landing_value(*field_, cell, xw, static_cast<int>(k), reference, light[k], left_out,
                                         mix64(p.key ^ (k + 1)), r.stats);
            } else if (state[k] == 2) {
                light[k] = escape_value(*field_, cell, xw, static_cast<int>(k), escape_, escape_left_,
                                        mix64(p.key ^ (k + 1)), r.stats);
            }
            if (state[k] != 1) {
                gathered = gathered + (p.weight * w[k]) * light[k];
            }
        }
        // The form (gform): which nodes are cut by an edge, and what replaces their centre's value.
        const GatherForm form = options_.gather_form;
        std::vector<char> cut(nd, 0);  // 1: refined by the form (LEVELS' children, LINES' lines); 2: SHARE's undecided
        if (form != GatherForm::POINT) {
            for (std::size_t k = 0; k < nd; ++k) {
                if (state[k] != 0) {
                    continue;
                }
                const Real width = std::sqrt(nodes[k].solid_angle);
                GatherExposure exposure;
                if (form == GatherForm::SHARE || options_.gather_detect == GatherDetect::MAP) {
                    field_->exposure(static_cast<int>(k), xw, width, self, &exposure);
                }
                if (form == GatherForm::SHARE) {
                    if (exposure.state == GatherExposure::State::SHARED &&
                        !field_->fragments(static_cast<int>(k))[static_cast<std::size_t>(exposure.far)].marked) {
                        // One straight edge in the node: the share of the node on each side.
                        const GatherFragment& across =
                            field_->fragments(static_cast<int>(k))[static_cast<std::size_t>(exposure.far)];
                        // The fragment across is read as the centre's is: its whole value along its own segment.
                        const Colour across_light =
                            landing_value(*field_, cell, xw, static_cast<int>(k), exposure.far, across.light,
                                          across.emitted, mix64(p.key ^ (k + 1) ^ 0x5bd1e995ULL), r.stats);
                        light[k] = exposure.share * light[k] + (1.0 - exposure.share) * across_light;
                        r.stats->gather_cut += 1;
                    } else if (exposure.state != GatherExposure::State::NONE) {
                        cut[k] = 2;
                        r.stats->gather_undecided += 1;
                    }
                    continue;
                }
                bool is_cut = false;
                if (options_.gather_detect == GatherDetect::MAP) {
                    is_cut = exposure.state != GatherExposure::State::NONE;
                } else {
                    // The read's inequality: the node differs from a neighbouring one by more than e times the
                    // event's gathered sum (the node's own share of the sum against it).
                    for (const int j : neighbours_[k]) {
                        if (state[static_cast<std::size_t>(j)] != 0) {
                            continue;
                        }
                        const Colour difference = channel_abs(light[k] - light[static_cast<std::size_t>(j)]);
                        if (largest(p.weight * w[k]) * largest(difference) > options_.e * largest(gathered)) {
                            is_cut = true;
                            break;
                        }
                    }
                }
                if (is_cut) {
                    cut[k] = 1;
                    r.stats->gather_cut += 1;
                }
            }
        }
        const int gk = options_.gather_k;
        // One importance draw per non-empty residual face (coverage.md). Keep the
        // lattice key of the selected line independent of the reservoir draws.
        if (form == GatherForm::POINT && gk > 0) {
            const std::size_t area = static_cast<std::size_t>(gk) * gk;
            for (std::size_t start = 0; start < nd; start += area) {
                Real mass = 0, selected_mass = 0;
                std::size_t chosen = nd;
                for (std::size_t k = start; k < std::min(start + area, nd); ++k) {
                    if (state[k] != 1) {
                        continue;
                    }
                    state[k] = -1;
                    const Real part = largest(p.weight * w[k]);
                    if (!(part > 0)) {
                        continue;
                    }
                    mass += part;
                    if (chosen == nd ||
                        keyed_uniform(r.stream, r.sample, p.key, mix64(KEY_LATTICE ^ (k + 1))) * mass < part) {
                        chosen = k;
                        selected_mass = part;
                    }
                }
                if (chosen != nd) {
                    if (r.tally && (branch[chosen] || mass > selected_mass)) {
                        r.tally->random = true;
                    }
                    const auto base = mix64(p.key ^ (KEY_LATTICE * (chosen + 1)));
                    const Vec3 centre_dir = nodes[chosen].direction;
                    const Colour weight = (mass / selected_mass) * p.weight;
                    if (!branch[chosen]) {
                        line_from(centre_dir, (mass / selected_mass) * (p.weight * w[chosen]), base);
                        r.stats->gather_fallback_lines += 1;
                        continue;
                    }
                    // One rare emitter reflection must not stand for the entire bin.
                    // Stratify only the conditional integral, not the face reservoir.
                    const PencilView& view = cube_.views[start / area];
                    const auto index = chosen - start;
                    const auto centre = c.rays.density(a.handle, c.placement.to_local_direction(centre_dir));
                    const Colour factor = ratio(w[chosen], nodes[chosen].solid_angle * centre.value);
                    // A previous glossy lattice has already split the path.
                    // Preserve its one continuation instead of multiplying both lattices.
                    const int side = p.lattice_spent ? 1 : 2;
                    for (int q = 0; q < side * side; ++q) {
                        const auto key = side == 1 ? base : mix64(base ^ mix64(q + 1));
                        const Real u = (q % side + keyed_uniform(r.stream, r.sample, key, PURPOSE_LINE)) / side;
                        const Real v = (q / side + keyed_uniform(r.stream, r.sample, key, PURPOSE_LINE + 1)) / side;
                        const Real x = view.coord_a(static_cast<Real>(index % gk) + u - Real(0.5));
                        const Real y = view.coord_b(static_cast<Real>(index / gk) + v - Real(0.5));
                        const Vec3 raw = view.raw_direction(x, y);
                        const Real radius = length(raw);
                        const Vec3 d = (1 / radius) * raw;
                        const auto sampled = c.rays.density(a.handle, c.placement.to_local_direction(d));
                        const Real measure = view.step_a() * view.step_b() / (radius * radius * radius);
                        const Colour contribution = sampled.known ? factor * (measure * sampled.value) : w[chosen];
                        if (largest(weight * contribution) > 0) {
                            line_from(sampled.known ? d : centre_dir,
                                      (Real(1) / (side * side)) * (weight * contribution), key);
                            r.stats->gather_fallback_lines += 1;
                        }
                    }
                }
            }
        }
        for (std::size_t k = 0; k < nd; ++k) {
            if (state[k] < 0) {
                continue;
            }
            const std::uint64_t key = mix64(p.key ^ (KEY_LATTICE * (1 + static_cast<std::uint64_t>(k))));
            if (state[k] == 2) {
                // The node's line leaves the scene: its light is the environment's radiance toward the node where
                // the event's own source term has not taken that source, nothing otherwise; no line is followed.
                *sum = *sum + (p.weight * w[k]) * light[k];
                continue;
            }
            if (state[k] == 1) {
                // The line lands on a fragment that is not a terminal (a branch or a narrow lobe's line goes on
                // from it): one line from the event.
                line_from(nodes[k].direction, p.weight * w[k], key);
                r.stats->gather_fallback_lines += 1;
                continue;
            }
            if (cut[k] == 0) {
                *sum = *sum + (p.weight * w[k]) * light[k];
                continue;
            }
            if (cut[k] == 1 && form == GatherForm::LEVELS && fine_ != nullptr && gk >= 1) {
                // The four children of the lattice of twice the side, each by its own raster, the node's weight
                // shared among them by their own density times solid angle.
                const int fine_k = 2 * gk;
                const int face = static_cast<int>(k) / (gk * gk), rest = static_cast<int>(k) % (gk * gk);
                const int ci = rest % gk, cj = rest / gk;
                int child[4];
                Colour measure[4];
                Colour total{};
                bool known_children = true;
                for (int q = 0; q < 4 && known_children; ++q) {
                    const int fi = 2 * ci + q % 2, fj = 2 * cj + q / 2;
                    child[q] = face * fine_k * fine_k + fj * fine_k + fi;
                    const DirectionNode& fn = fine_->nodes()[static_cast<std::size_t>(child[q])];
                    const LawDensity d = c.rays.density(a.handle, c.placement.to_local_direction(fn.direction));
                    known_children = d.known;
                    measure[q] = fn.solid_angle * d.value;
                    total = total + measure[q];
                }
                if (known_children && largest(total) > 0.0) {
                    for (int q = 0; q < 4; ++q) {
                        const Colour wq = ratio(w[k] * measure[q], total);
                        if (!(largest(wq) > 0.0)) {
                            continue;
                        }
                        r.stats->gather_fine_lookups += 1;
                        Colour lq{}, lq_left{};
                        long child_reference = -1;
                        const std::size_t fq = static_cast<std::size_t>(child[q]);
                        const int sq = fragment_beyond_in(*fine_, child[q], xw, &lq, &child_reference, self, &lq_left);
                        const std::uint64_t child_key = mix64(key ^ (fq + 1) ^ 0x27d4eb2fULL);
                        if (sq == 0) {
                            // Each finer landing has its OWN segment: its whole value, not the coarse node's.
                            *sum = *sum + (p.weight * wq) * landing_value(*fine_, cell, xw, child[q], child_reference,
                                                                          lq, lq_left, child_key, r.stats);
                        } else if (sq == 2) {
                            *sum = *sum + (p.weight * wq) * escape_value(*fine_, cell, xw, child[q], escape_fine_,
                                                                         escape_fine_left_, child_key, r.stats);
                        } else {
                            line_from(fine_->nodes()[fq].direction, p.weight * wq, mix64(key ^ (fq + 1)));
                            r.stats->gather_fallback_lines += 1;
                        }
                    }
                    continue;
                }
            }
            // LINES (and SHARE's undecided nodes, and LEVELS where the finer lattice is not there): gather_m x
            // gather_m regular lines inside the node's solid angle, each with the share 1 / m^2 of the node's
            // weight, each carried to its next event.
            const int m = std::max(options_.gather_m, 1);
            const int face = static_cast<int>(k) / (gk * gk), rest = static_cast<int>(k) % (gk * gk);
            const PencilView& view = cube_.views[static_cast<std::size_t>(face)];
            for (int sb = 0; sb < m; ++sb) {
                for (int sa = 0; sa < m; ++sa) {
                    const Real ia = static_cast<Real>(rest % gk) - 0.5 + (sa + 0.5) / m;
                    const Real ib = static_cast<Real>(rest / gk) - 0.5 + (sb + 0.5) / m;
                    const Vec3 direction = view.direction(view.coord_a(ia), view.coord_b(ib));
                    line_from(direction, (1.0 / static_cast<Real>(m * m)) * (p.weight * w[k]),
                              mix64(key ^ static_cast<std::uint64_t>(1 + sa + m * sb)));
                    r.stats->gather_sub_lines += 1;
                }
            }
        }
        return true;
    }

    // The light of the next fragment beyond the point x along direction k of the lattice, taken as the gather
    // takes it (the reference cell's layer, the neighbours' within the depth test). 0: the light is given; 1:
    // the node's line must be followed by lines (the reference fragment is marked: not an integrating event);
    // 2: nothing lies beyond (the line leaves the scene).
    int Reader::fragment_beyond_in(const GatherField& f, int k, Vec3 x, Colour* light, long* reference,
                                   const GatherSelf& self, Colour* emitted, bool* may_continue) const {
        GatherBeyond beyond;
        const int proof = f.beyond(k, x, self, &beyond);
        if (may_continue != nullptr) {
            *may_continue = beyond.may_continue;
        }
        if (proof != 0) {
            // 2: the line leaves the scene; 1: the raster cannot prove cover and order, the event takes the line.
            return proof;
        }
        const std::vector<GatherFragment>& frags = f.fragments(k);
        int ref = 0;
        for (int t = 1; t < beyond.count; ++t) {
            if (beyond.weight[t] > beyond.weight[ref]) {
                ref = t;
            }
        }
        if (frags[static_cast<std::size_t>(beyond.index[ref])].marked) {
            return 1;
        }
        Colour sum{}, left_out{};
        Real used = 0.0;
        for (int t = 0; t < beyond.count; ++t) {
            const GatherFragment& g = frags[static_cast<std::size_t>(beyond.index[t])];
            if (g.marked) {
                continue;
            }
            sum = sum + beyond.weight[t] * g.light;
            left_out = left_out + beyond.weight[t] * g.emitted;
            used += beyond.weight[t];
        }
        if (!(used > 0.0)) {
            return 1;
        }
        *light = (1.0 / used) * sum;
        if (emitted != nullptr) {
            *emitted = (1.0 / used) * left_out;
        }
        if (reference != nullptr) {
            *reference = beyond.index[ref];
        }
        return 0;
    }

    Colour Reader::node_transmittance(int cell, Vec3 x, Vec3 direction, Vec3 y, int target_cell, std::uint64_t key,
                                      ReadStats* stats) const {
        const UnifiedCell& c = carrier_.cell(cell);
        const Vec3 o = c.placement.to_local(x), d = c.placement.to_local_direction(direction);
        RayExit exit;
        if (!ray_exit(c.geometry, o, d, exit)) {
            return Colour{1.0, 1.0, 1.0};
        }
        const LineSegment segment{o, d, length(y - x), exit.face, exit.st};
        ++stats->medium_probes;
        return segment_transmittance(carrier_, cell, segment, y, target_cell, key);
    }

    int Reader::fragment_beyond(int k, Vec3 x, Colour* light, const GatherSelf& self) const {
        return fragment_beyond_in(*field_, k, x, light, nullptr, self);
    }

    Colour Reader::landing_value(const GatherField& f, int cell, Vec3 x, int node, long reference, Colour light,
                                 Colour left_out, std::uint64_t key, ReadStats* stats) const {
        if (!carrier_.cell(cell).rays.kernel) {
            // Nothing connects from this event, so no map or connection took the emission of the sources the
            // fragment left out: it is counted here, once.
            light = light + left_out;
        }
        if (has_medium_) {
            // The line crosses a medium: the fragment's light is attenuated by the cells crossed, and each box crossed
            // adds its in-scatter, its row weight times the box's SOLVED value (never a stored gather).
            const GatherFragment& hit = f.fragments(node)[static_cast<std::size_t>(reference)];
            const Vec3 y = f.point(node, reference);
            const Vec3 d = f.nodes()[static_cast<std::size_t>(node)].direction;
            light = node_transmittance(cell, x, d, y, hit.cell, key, stats) * light +
                    line_in_scatter(x, d, length(y - x), stats);
        }
        return light;
    }

    Colour Reader::escape_value(const GatherField& f, int cell, Vec3 x, int node, const std::vector<Colour>& counted,
                                const std::vector<Colour>& left, std::uint64_t key, ReadStats* stats) const {
        Colour light = counted[static_cast<std::size_t>(node)];
        if (!carrier_.cell(cell).rays.kernel) {
            // An environment that has `toward` is taken by the event's connection; nothing connects from this event,
            // so its radiance is counted here, once.
            light = light + left[static_cast<std::size_t>(node)];
        }
        if (has_medium_) {
            const Vec3 d = f.nodes()[static_cast<std::size_t>(node)].direction;
            const Vec3 y = x + (static_cast<Real>(2.0) * f.radius()) * d;
            light =
                node_transmittance(cell, x, d, y, -1, key, stats) * light + line_in_scatter(x, d, length(y - x), stats);
        }
        return light;
    }

    // The weights w_c(x, d) of the gather (see Reader::gather): the cell's field-law density toward each
    // direction of the lattice times its solid angle, scaled so that their sum is the line's mass.
    int Reader::law_weights(const UnifiedCell& c, const Answer& a, std::vector<Colour>* w) const {
        if (!c.rays.density || !c.rays.line || field_ == nullptr) {
            return 0;
        }
        const std::vector<DirectionNode>& nodes = field_->nodes();
        const int n = a.lines;
        constexpr int M = 4;
        if (auto* q = query_counts()) {
            q->mass_probes += M * M;
        }
        Colour mass{};
        for (int b = 0; b < M; ++b) {
            for (int aa = 0; aa < M; ++aa) {
                const Vec2 u{static_cast<Real>((aa + 0.5) / M), static_cast<Real>((b + 0.5) / M)};
                mass = mass + c.rays.line(a.handle, n, u).weight;
            }
        }
        mass = (1.0 / static_cast<Real>(M * M)) * mass;
        w->assign(nodes.size(), Colour{});
        Colour total{};
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            const LawDensity d = c.rays.density(a.handle, c.placement.to_local_direction(nodes[k].direction));
            if (!d.known) {
                return 0;
            }
            (*w)[k] = nodes[k].solid_angle * d.value;
            total = total + (*w)[k];
        }
        if (!(largest(mass) > 0.0)) {
            return 2;
        }
        if (!(largest(total) > 0.0)) {
            return 0;
        }
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            (*w)[k] = ratio(mass * (*w)[k], total);
        }
        return 1;
    }

    // The patches the gather at nodes works on (docs/implementation.md 7.1.1 D): the lent triangles of a
    // cell, joined across the edges they share (equal corners to a millionth of the scene's radius) when
    // they lie in one plane with one orientation; a patch has at least two triangles (a lone triangle
    // gathers at the pixel's own point). Its frame: the first triangle's first edge, the plane's normal.
    void Reader::build_patches() {
        patches_.clear();
        patch_of_.clear();
        tables_.clear();
        if (options_.nodes < 1 || field_ == nullptr) {
            return;
        }
        struct Tri {
            std::array<Vec3, 3> p;
            int cell = -1;
            std::uint64_t key = 0;
            Vec3 n{};
            int v[3] = {0, 0, 0};
        };
        std::vector<Tri> tris;
        const Real q = std::max(static_cast<Real>(1e-6) * field_->radius(), static_cast<Real>(1e-12));
        std::map<std::array<long long, 3>, int> vertex_id;
        const auto vertex = [&](Vec3 pt) {
            const std::array<long long, 3> k{std::llround(pt.x / q), std::llround(pt.y / q), std::llround(pt.z / q)};
            const auto it = vertex_id.find(k);
            if (it != vertex_id.end()) {
                return it->second;
            }
            const int id = static_cast<int>(vertex_id.size());
            vertex_id.emplace(k, id);
            return id;
        };
        for (int c = 0; c < carrier_.count(); ++c) {
            const UnifiedCell& cell = carrier_.cell(c);
            if (!cell.abilities.has(Ability::LENDS_TRIANGLES)) {
                continue;
            }
            for (const LentTriangle& lt : cell.abilities.triangles) {
                Tri t;
                for (int k = 0; k < 3; ++k) {
                    t.p[static_cast<std::size_t>(k)] = cell.placement.to_world(lt.p[static_cast<std::size_t>(k)]);
                    t.v[k] = vertex(t.p[static_cast<std::size_t>(k)]);
                }
                const Vec3 n = cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
                if (!(length(n) > 0.0)) {
                    continue;
                }
                t.n = (1.0 / length(n)) * n;
                t.cell = c;
                t.key = lt.key;
                tris.push_back(t);
            }
        }
        std::vector<int> parent(tris.size());
        std::iota(parent.begin(), parent.end(), 0);
        const auto root = [&](int i) {
            while (parent[static_cast<std::size_t>(i)] != i) {
                parent[static_cast<std::size_t>(i)] =
                    parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(i)])];
                i = parent[static_cast<std::size_t>(i)];
            }
            return i;
        };
        const Real plane_tol = static_cast<Real>(1e-5) * field_->radius();
        std::map<std::pair<int, int>, int> edge_first;
        for (std::size_t i = 0; i < tris.size(); ++i) {
            for (int k = 0; k < 3; ++k) {
                int a = tris[i].v[k], b = tris[i].v[(k + 1) % 3];
                if (a > b) {
                    std::swap(a, b);
                }
                const auto it = edge_first.find({a, b});
                if (it == edge_first.end()) {
                    edge_first.emplace(std::make_pair(a, b), static_cast<int>(i));
                    continue;
                }
                const Tri& o = tris[static_cast<std::size_t>(it->second)];
                if (o.cell == tris[i].cell && dot(o.n, tris[i].n) > 1.0 - 1e-6 &&
                    std::fabs(dot(o.n, tris[i].p[0] - o.p[0])) <= plane_tol) {
                    parent[static_cast<std::size_t>(root(static_cast<int>(i)))] = root(it->second);
                }
            }
        }
        std::map<int, int> index_of_root;
        std::vector<std::vector<int>> members;
        for (std::size_t i = 0; i < tris.size(); ++i) {
            const int rt = root(static_cast<int>(i));
            const auto it = index_of_root.find(rt);
            if (it == index_of_root.end()) {
                index_of_root.emplace(rt, static_cast<int>(members.size()));
                members.push_back({static_cast<int>(i)});
            } else {
                members[static_cast<std::size_t>(it->second)].push_back(static_cast<int>(i));
            }
        }
        for (const std::vector<int>& group : members) {
            if (group.size() < 2) {
                continue;
            }
            const Tri& first = tris[static_cast<std::size_t>(group[0])];
            Patch patch;
            patch.cell = first.cell;
            patch.origin = first.p[0];
            patch.normal = first.n;
            patch.eu = normalize(first.p[1] - first.p[0]);
            patch.ev = cross(patch.normal, patch.eu);
            Real u0 = std::numeric_limits<Real>::infinity(), u1 = -u0, v0 = u0, v1 = -u0;
            for (const int i : group) {
                const Tri& t = tris[static_cast<std::size_t>(i)];
                patch.triangles.push_back(t.p);
                patch.keys.push_back(t.key);
                for (const Vec3& pt : t.p) {
                    const Real u = dot(pt - patch.origin, patch.eu), v = dot(pt - patch.origin, patch.ev);
                    u0 = std::min(u0, u);
                    u1 = std::max(u1, u);
                    v0 = std::min(v0, v);
                    v1 = std::max(v1, v);
                }
            }
            std::sort(patch.keys.begin(), patch.keys.end());
            patch.u0 = u0;
            patch.u1 = u1;
            patch.v0 = v0;
            patch.v1 = v1;
            const int index = static_cast<int>(patches_.size());
            for (const int i : group) {
                const Tri& t = tris[static_cast<std::size_t>(i)];
                patch_of_[{t.cell, t.key}] = index;
            }
            patches_.push_back(std::move(patch));
            tables_.push_back(std::make_unique<NodeTable>());
        }
    }

    // The table of nodes of a patch (made once, by the first event that meets it): an m x m lattice over the
    // patch's rectangle, corners included; a node that lies outside the patch's triangles is DROPPED (an
    // event whose interpolation needs it gathers at its own point). At each valid node, for every direction of
    // the lattice, the light of the next fragment beyond the node, or the flag that its line is to be followed.
    void Reader::make_nodes(const Patch& patch, NodeTable& table, int m, ReadStats* stats) const {
        const std::size_t nd = field_->nodes().size();
        const std::size_t count = static_cast<std::size_t>(m) * static_cast<std::size_t>(m);
        table.m = m;
        table.valid.assign(count, 0);
        table.fallback.assign(count * nd, 0);
        table.light.assign(count * nd, Colour{});
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < m; ++i) {
                const Real u = patch.u0 + (patch.u1 - patch.u0) * static_cast<Real>(i) / static_cast<Real>(m - 1);
                const Real v = patch.v0 + (patch.v1 - patch.v0) * static_cast<Real>(j) / static_cast<Real>(m - 1);
                const Vec3 point = patch.origin + u * patch.eu + v * patch.ev;
                bool inside = false;
                for (const std::array<Vec3, 3>& t : patch.triangles) {
                    const Vec3 e1 = t[1] - t[0], e2 = t[2] - t[0], e3 = point - t[0];
                    const auto coords = triangle_coordinates(e1, e2, e3);
                    if (!coords) {
                        continue;
                    }
                    const Real b1 = coords->x, b2 = coords->y;
                    const Real eps = static_cast<Real>(1e-9);
                    if (b1 >= -eps && b2 >= -eps && b1 + b2 <= 1.0 + eps) {
                        inside = true;
                        break;
                    }
                }
                if (!inside) {
                    continue;
                }
                const std::size_t node =
                    static_cast<std::size_t>(j) * static_cast<std::size_t>(m) + static_cast<std::size_t>(i);
                table.valid[node] = 1;
                for (std::size_t k = 0; k < nd; ++k) {
                    Colour light{}, left_out{};
                    long reference = -1;
                    const std::uint64_t node_key = mix64(0x2545f4914f6cdd1dULL ^ (node << 8) ^ k);
                    const int state = fragment_beyond_in(*field_, static_cast<int>(k), point, &light, &reference,
                                                         GatherSelf{patch.cell, 0, &patch.keys}, &left_out);
                    if (state == 0) {
                        // The landing's whole value along its segment (emission left out where the cell has no kernel,
                        // the medium's transmittance and in-scatter): one function for every form.
                        table.light[node * nd + k] = landing_value(*field_, patch.cell, point, static_cast<int>(k),
                                                                   reference, light, left_out, node_key, stats);
                    } else if (state == 2) {
                        // The line leaves the scene: the environment's radiance toward the node, no line.
                        table.light[node * nd + k] = escape_value(*field_, patch.cell, point, static_cast<int>(k),
                                                                  escape_, escape_left_, node_key, stats);
                    } else {
                        table.fallback[node * nd + k] = 1;
                    }
                }
                stats->gather_nodes_made += 1;
                stats->gather_node_lookups += static_cast<long>(nd);
            }
        }
    }

    // The gather of a pixel's event by interpolation between the nodes of its patch (D): the event's own
    // weights w_c(x, d) toward every direction of the lattice (the cell's density at the pixel's own point,
    // so a law that depends on the view direction is applied by the pixel) times the light each direction
    // has at the node, interpolated bilinearly in the patch's coordinates between the four nodes around the
    // event; a direction whose light a node holds as `fallback` is followed by a line from the event.
    bool Reader::gather_at_nodes(const Packet& p, Run& r, int cell, const Answer& a, Vec3 xw, bool took_maps,
                                 Colour* sum) const {
        if (patches_.empty() || field_ == nullptr) {
            return false;
        }
        const auto found = patch_of_.find({cell, a.visibility.key});
        if (found == patch_of_.end()) {
            r.stats->gather_node_misses += 1;
            return false;
        }
        const Patch& patch = patches_[static_cast<std::size_t>(found->second)];
        NodeTable& table = *tables_[static_cast<std::size_t>(found->second)];
        const int m = std::max(options_.nodes, 2);
        ReadStats* stats = r.stats;
        std::call_once(table.once, [&]() { make_nodes(patch, table, m, stats); });
        const Real du = patch.u1 - patch.u0, dv = patch.v1 - patch.v0;
        if (!(du > 0.0) || !(dv > 0.0)) {
            r.stats->gather_node_misses += 1;
            return false;
        }
        const Real fu = std::clamp(dot(xw - patch.origin, patch.eu) - patch.u0, static_cast<Real>(0.0), du) / du *
                        static_cast<Real>(m - 1);
        const Real fv = std::clamp(dot(xw - patch.origin, patch.ev) - patch.v0, static_cast<Real>(0.0), dv) / dv *
                        static_cast<Real>(m - 1);
        const int i0 = std::min(static_cast<int>(std::floor(fu)), m - 2);
        const int j0 = std::min(static_cast<int>(std::floor(fv)), m - 2);
        const Real tx = fu - static_cast<Real>(i0), ty = fv - static_cast<Real>(j0);
        std::size_t node[4];
        Real weight[4];
        for (int dj = 0; dj < 2; ++dj) {
            for (int di = 0; di < 2; ++di) {
                const int slot = 2 * dj + di;
                node[slot] =
                    static_cast<std::size_t>(j0 + dj) * static_cast<std::size_t>(m) + static_cast<std::size_t>(i0 + di);
                weight[slot] = (di == 0 ? 1.0 - tx : tx) * (dj == 0 ? 1.0 - ty : ty);
                if (weight[slot] > 0.0 && !table.valid[node[slot]]) {
                    r.stats->gather_node_misses += 1;
                    return false;
                }
            }
        }
        const UnifiedCell& c = carrier_.cell(cell);
        std::vector<Colour> w;
        const int known = law_weights(c, a, &w);
        if (known == 0) {
            return false;
        }
        *sum = Colour{};
        r.stats->gather_events += 1;
        r.stats->gather_node_events += 1;
        if (known == 2) {
            return true;
        }
        const std::vector<DirectionNode>& dirs = field_->nodes();
        const std::size_t nd = dirs.size();
        for (std::size_t k = 0; k < nd; ++k) {
            if (!(largest(w[k]) > 0.0)) {
                continue;
            }
            r.stats->gather_lookups += 1;
            Colour light{};
            bool follow = false;
            for (int slot = 0; slot < 4; ++slot) {
                if (!(weight[slot] > 0.0)) {
                    continue;
                }
                if (table.fallback[node[slot] * nd + k] != 0) {
                    follow = true;
                    break;
                }
                light = light + weight[slot] * table.light[node[slot] * nd + k];
            }
            if (!follow) {
                *sum = *sum + (p.weight * w[k]) * light;
                continue;
            }
            Packet child = p;
            child.at = Packet::At::LEAVE;
            child.point = xw;
            child.direction = dirs[k].direction;
            child.handle = a.handle;
            child.weight = p.weight * w[k];
            child.connected = static_cast<bool>(c.rays.kernel);
            child.reader = true;
            child.fragment_root = false;
            child.pushes = p.pushes + 1;
            child.mapped_taken = took_maps;
            child.origin_weight = p.weight;
            child.since = 0.0;
            child.key = mix64(p.key ^ (KEY_LATTICE * (1 + static_cast<std::uint64_t>(k))));
            r.stack.push_back(child);
            r.stats->gather_fallback_lines += 1;
        }
        return true;
    }

    Colour Reader::fragment_light(const GatherField& f, int node, long index, Vec3 point, int pass, ReadStats* stats,
                                  bool* marked, bool* missed, Colour* emitted) const {
        const GatherFragment& fragment = f.fragments(node)[static_cast<std::size_t>(index)];
        const Vec3 d = f.nodes()[static_cast<std::size_t>(node)].direction;
        const UnifiedCell& cell = carrier_.cell(fragment.cell);
        Run r;
        r.stats = stats;
        r.lookup = true;
        r.fragment = true;
        r.pass = pass;
        r.stream = mix64(options_.stream ^ KEY_FRAGMENT);
        r.sample = 0;
        Packet p;
        p.cell = fragment.cell;
        p.direction = d;
        p.reader = true;
        p.fragment_root = true;
        p.fragment_key = fragment.key;
        p.pushes = 1;
        // The event the fragment's line left took the sources' emission term itself (a map or a
        // connection): the emission of a source with `toward` is not counted again where the line meets it.
        p.connected = true;
        p.mapped_taken = options_.arrival == ArrivalMode::MAP && !lights_.mapped_cells().empty();
        p.key = mix64(r.stream ^ mix64(static_cast<std::uint64_t>(node) * 0x9e3779b97f4a7c15ULL +
                                       static_cast<std::uint64_t>(index)));
        // A surface lying in a face of its cell (the walls of a slab room, the faces of a tight box) belongs
        // to the cell out of which its front looks, and a line that ENTERS the cell through that face first
        // asks whether one of its own in-plane surfaces holds the point (implementation 1.1): the fragment
        // is asked so, at its own point, never from a point moved back outside the region. A surface in the
        // cell's interior is queried from its incoming boundary, not a displaced surface point.
        const Vec3 local = cell.placement.to_local(point);
        const Vec3 local_d = cell.placement.to_local_direction(d);
        const Real tolerance = numerics().gather_in_face * f.radius();
        int in_face = -1;
        for (std::size_t f = 0; f < cell.geometry.faces.size() && in_face < 0; ++f) {
            const FaceGeometry& face = cell.geometry.faces[f];
            const Vec3 m = face.normal();
            if (std::fabs(dot(local - face.origin, m)) <= tolerance && dot(local_d, m) < 0.0) {
                in_face = static_cast<int>(f);
            }
        }
        if (in_face >= 0) {
            p.at = Packet::At::ENTER;
            p.face = in_face;
            p.st = cell.geometry.faces[static_cast<std::size_t>(in_face)].coords(local);
            p.point = point;
        } else if (cell.abilities.has(Ability::PASSES_UNCHANGED)) {
            RayExit entry;
            if (!ray_exit(cell.geometry, local, -1 * local_d, entry)) {
                *missed = true;
                *marked = true;
                *emitted = {};
                return {};
            }
            p.at = Packet::At::ENTER;
            p.face = entry.face;
            p.st = entry.st;
            p.point = cell.placement.to_world(entry.point);
            r.entry_hint = fragment.key;
        } else {
            // The medium segment is evaluated from the actual receiver, once.
            *missed = true;
            *marked = true;
            *emitted = {};
            return {};
        }
        r.stack.push_back(p);
        Colour L{};
        while (!r.stack.empty()) {
            Packet next = r.stack.back();
            r.stack.pop_back();
            L = L + run(next, r, false);
        }
        *marked = r.marked || r.missed;
        *missed = r.missed;
        *emitted = (r.marked || r.missed) ? Colour{} : r.suppressed;
        return (r.marked || r.missed) ? Colour{} : L;
    }

    void visit_medium_chords(const Carrier& carrier, const std::vector<std::pair<int, MediumBoxes>>& media, Vec3 x,
                             Vec3 direction, Real length,
                             const std::function<void(int, Vec3, Vec3, Real, Colour)>& visit) {
        // A medium row describes only the walk inside its region. Sending the
        // whole connection extends a boundary box into the surrounding vacuum.
        struct Span {
            int cell;
            Real begin, end;
            int face;
        };
        std::vector<Span> spans;
        for (const auto& medium : media) {
            const UnifiedCell& cell = carrier.cell(medium.first);
            const Vec3 o = cell.placement.to_local(x), d = cell.placement.to_local_direction(direction);
            Real lo = 0, hi = length;
            int face = -1;
            for (std::size_t i = 0; i < cell.geometry.faces.size() && lo < hi; ++i) {
                const FaceGeometry& f = cell.geometry.faces[i];
                const Vec3 n = f.normal();
                const Real a = dot(f.origin - o, n), b = dot(d, n);
                if (b < 0) {
                    lo = std::max(lo, a / b);
                } else if (b > 0 && a / b <= hi) {
                    hi = a / b;
                    face = static_cast<int>(i);
                } else if (b == 0 && a < 0) {
                    hi = 0;
                }
            }
            if (hi > lo) {
                spans.push_back({medium.first, lo, hi, face});
            }
        }
        // A ray lying in a shared face can have positive length in BOTH closed
        // regions. Give the first entrant ownership, breaking ties by cell id.
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return a.begin == b.begin ? a.cell < b.cell : a.begin < b.begin;
        });
        Real covered = 0;
        std::size_t kept = 0;
        for (Span span : spans) {
            span.begin = std::max(span.begin, covered);
            if (span.end > span.begin) {
                covered = span.end;
                spans[kept++] = span;
            }
        }
        spans.resize(kept);
        Colour prefix{1, 1, 1};
        for (const Span& span : spans) {
            const UnifiedCell& cell = carrier.cell(span.cell);
            const Vec3 o = cell.placement.to_local(x), d = cell.placement.to_local_direction(direction);
            visit(span.cell, o + span.begin * d, d, span.end - span.begin, prefix);
            if (&span != &spans.back() && cell.rays.transmit) {
                Vec2 st{};
                if (span.face >= 0) {
                    st = cell.geometry.faces[static_cast<std::size_t>(span.face)].coords(o + span.end * d);
                }
                // The whole remaining connection excludes any prefix owned by
                // another medium, even if this cell is tangent to that prefix.
                prefix =
                    prefix * cell.rays.transmit(LineSegment{o + span.begin * d, d, length - span.begin, span.face, st});
            }
        }
    }

    Colour Reader::line_in_scatter(Vec3 x, Vec3 direction, Real length, ReadStats* stats) const {
        Colour sum{};
        if (media_.empty()) {
            return sum;
        }
        visit_medium_chords(carrier_, media_, x, direction, length,
                            [&](int c, Vec3 o, Vec3 d, Real chord, Colour prefix) {
                                LookupRow row;
                                carrier_.cell(c).rays.medium_row(o, d, chord, prefix, row);
                                if (!row.items.empty()) {
                                    Answer none;
                                    sum = sum + read_row(row, c, none, *in_.solution, stats, direction, false).field;
                                    stats->scatter_evals += 1;
                                }
                            });
        return sum;
    }

    Colour Reader::node_value(int cell, Vec3 x, int node, std::uint64_t key, ReadStats* stats) const {
        const Vec3 d = field_->nodes()[static_cast<std::size_t>(node)].direction;
        Colour light{};
        long reference = -1;
        const int state = fragment_beyond_in(*field_, node, x, &light, &reference);
        Vec3 y{};
        int target = -1;
        if (state == 0) {
            const GatherFragment& hit = field_->fragments(node)[static_cast<std::size_t>(reference)];
            y = field_->point(node, reference);
            target = hit.cell;
        } else if (state == 2) {
            y = x + (static_cast<Real>(2.0) * field_->radius()) * d;
            light = escape_[static_cast<std::size_t>(node)];
        } else {
            stats->box_marked += 1;
            return Colour{};
        }
        return node_transmittance(cell, x, d, y, target, key, stats) * light +
               line_in_scatter(x, d, length(y - x), stats);
    }

    Colour Reader::aniso_value(int medium, int box, Vec3 along, ReadStats* stats) const {
        const int c = media_[static_cast<std::size_t>(medium)].first;
        const MediumBoxes& boxes = media_[static_cast<std::size_t>(medium)].second;
        const UnifiedCell& cell = carrier_.cell(c);
        const auto stored = box_nodes_.find((static_cast<std::uint64_t>(c) << 32) |
                                            static_cast<std::uint64_t>(boxes.first[static_cast<std::size_t>(box)]));
        if (stored == box_nodes_.end()) {
            return Colour{};
        }
        const std::vector<Colour>& radiance = stored->second;
        const std::vector<DirectionNode>& nodes = field_->nodes();
        const Vec3 centre = boxes.centre[static_cast<std::size_t>(box)];
        const Vec3 xw = cell.placement.to_world(centre);
        // The light that arrives from node k travels along -d_k; scattered toward the line it leaves along -along.
        const Toward toward{false, cell.placement.to_local_direction(-1.0 * along)};
        Colour numerator{}, denominator{};
        for (std::size_t k = 0; k < nodes.size() && k < radiance.size(); ++k) {
            const Handle h =
                cell.rays.collision_handle(centre, cell.placement.to_local_direction(-1.0 * nodes[k].direction));
            const Colour phase = nodes[k].solid_angle * cell.rays.kernel(h, toward).value;
            numerator = numerator + phase * radiance[k];
            denominator = denominator + phase;
        }
        Colour value = ratio(numerator, denominator);
        // The sources' emission term at the box toward this line, through the collision's kernel over the albedo.
        Answer a;
        a.kind = Answer::Kind::EVENT;
        a.point = centre;
        a.handle = cell.rays.collision_handle(centre, cell.placement.to_local_direction(along));
        a.lines = 0;
        const std::uint64_t key = mix64(0x1f83d9abfb41bd6bULL ^ static_cast<std::uint64_t>(box));
        Colour term{};
        if (options_.arrival == ArrivalMode::MAP && !lights_.mapped_cells().empty()) {
            term = term + lights_.direct(c, a, xw, Colour{1.0, 1.0, 1.0}, key, stats);
        }
        for (std::size_t k = 0; k < connector_.sources().size(); ++k) {
            if (options_.arrival == ArrivalMode::MAP && lights_.mapped(connector_.sources()[k])) {
                continue;
            }
            term = term + connector_.connection(c, a, xw, Colour{1.0, 1.0, 1.0}, key, k,
                                                Vec2{static_cast<Real>(0.5), static_cast<Real>(0.5)}, stats, false);
        }
        stats->box_reads += 1;
        return value + ratio(term, boxes.albedo);
    }

    void Reader::build_boxes() {
        box_value_.clear();
        box_nodes_.clear();
        aniso_box_.clear();
        if (field_ == nullptr || media_.empty()) {
            return;
        }
        const std::vector<DirectionNode>& nodes = field_->nodes();
        const Real four_pi = static_cast<Real>(4.0 * PI);
        for (std::size_t m = 0; m < media_.size(); ++m) {
            const int c = media_[m].first;
            const MediumBoxes& boxes = media_[m].second;
            const UnifiedCell& cell = carrier_.cell(c);
            // By box: for an isotropic phase function its one value (the mean incident radiance), for a box of
            // squares the radiance of each node (the gather at the centre by direction node).
            std::vector<Colour> values(boxes.centre.size());
            std::vector<std::vector<Colour>> by_node(boxes.isotropic ? 0 : boxes.centre.size());
#pragma omp parallel
            {
                ReadStats local;
#pragma omp for schedule(dynamic, 1)
                for (int b = 0; b < static_cast<int>(boxes.centre.size()); ++b) {
                    const Vec3 xw = cell.placement.to_world(boxes.centre[static_cast<std::size_t>(b)]);
                    std::vector<Colour> radiance(nodes.size());
                    for (std::size_t k = 0; k < nodes.size(); ++k) {
                        radiance[k] =
                            node_value(c, xw, static_cast<int>(k),
                                       mix64(0x6a09e667f3bcc908ULL ^ (static_cast<std::uint64_t>(b) << 8) ^ k), &local);
                    }
                    if (boxes.isotropic) {
                        Colour from_field{};
                        for (std::size_t k = 0; k < nodes.size(); ++k) {
                            from_field = from_field + (nodes[k].solid_angle / four_pi) * radiance[k];
                        }
                        // The sources' emission term at the box: by their maps or connections, as at any pushed
                        // event, through the kernel of a collision (the phase function times the albedo), over the
                        // albedo (the row has it).
                        Answer a;
                        a.kind = Answer::Kind::EVENT;
                        a.point = boxes.centre[static_cast<std::size_t>(b)];
                        a.handle = cell.rays.collision_handle(a.point, Vec3{0.0, 0.0, 1.0});
                        a.lines = 0;
                        const std::uint64_t key = mix64(0x3c6ef372fe94f82bULL ^ static_cast<std::uint64_t>(b));
                        Colour term{};
                        if (options_.arrival == ArrivalMode::MAP && !lights_.mapped_cells().empty()) {
                            term = term + lights_.direct(c, a, xw, Colour{1.0, 1.0, 1.0}, key, &local);
                        }
                        for (std::size_t k = 0; k < connector_.sources().size(); ++k) {
                            if (options_.arrival == ArrivalMode::MAP && lights_.mapped(connector_.sources()[k])) {
                                continue;
                            }
                            term = term + connector_.connection(c, a, xw, Colour{1.0, 1.0, 1.0}, key, k,
                                                                Vec2{static_cast<Real>(0.5), static_cast<Real>(0.5)},
                                                                &local, false);
                        }
                        values[static_cast<std::size_t>(b)] = from_field + ratio(term, boxes.albedo);
                        local.box_values += 3;
                    } else {
                        by_node[static_cast<std::size_t>(b)] = std::move(radiance);
                        local.box_values += 3 * static_cast<long>(nodes.size());
                    }
                    local.box_made += 1;
                }
#pragma omp critical
                build_stats_.add(local);
            }
            for (std::size_t b = 0; b < boxes.centre.size(); ++b) {
                const std::uint64_t key =
                    (static_cast<std::uint64_t>(c) << 32) | static_cast<std::uint64_t>(boxes.first[b]);
                if (boxes.isotropic) {
                    box_value_[key] = values[b];
                } else {
                    box_nodes_[key] = std::move(by_node[b]);
                    const int states = b < boxes.states.size() ? boxes.states[b] : 1;
                    for (int s = 0; s < states; ++s) {
                        aniso_box_[(static_cast<std::uint64_t>(c) << 32) |
                                   static_cast<std::uint64_t>(boxes.first[b] + s)] = {static_cast<int>(m),
                                                                                      static_cast<int>(b)};
                    }
                }
            }
        }
    }

    // The light of a node whose line leaves the scene: the environment's radiance toward the node where no source
    // term takes that source (a source with no `toward`), else nothing.
    Reader::Escape Reader::escape_of(const GatherField& f) const {
        Escape out;
        out.counted.assign(f.nodes().size(), Colour{});
        out.left_out.assign(f.nodes().size(), Colour{});
        if (empty_ >= 0 && carrier_.cell(empty_).rays.present() && carrier_.cell(empty_).source.present()) {
            const UnifiedCell& em = carrier_.cell(empty_);
            const bool taken = static_cast<bool>(em.source.toward);
            for (std::size_t k = 0; k < out.counted.size(); ++k) {
                const Vec3 d = f.nodes()[k].direction;
                Line line;
                line.start = Line::Start::INSIDE;
                line.carries = Line::Carries::RADIANCE;
                line.weight = Colour{1.0, 1.0, 1.0};
                line.origin = em.placement.to_local(f.centre() + (static_cast<Real>(2.0) * f.radius()) * d);
                line.direction = em.placement.to_local_direction(d);
                Discard none;
                const Answer answer = em.rays.answer(line, none);
                if (answer.kind == Answer::Kind::EMIT) {
                    (taken ? out.left_out : out.counted)[k] = answer.radiance;
                }
            }
        }
        return out;
    }

    // One pass over the fragments of `f`: pass 1 the light of the solution, pass k + 1 the gather over the pass
    // before (the values go to `next`; GatherField::commit_pass makes them the current ones).
    void Reader::build_pass(GatherField& f, int pass) {
        const int node_count = static_cast<int>(f.nodes().size());
        const int side = f.cells_a_side();
#pragma omp parallel
        {
            ReadStats local;
#pragma omp for schedule(dynamic, 1)
            for (int k = 0; k < node_count; ++k) {
                std::vector<GatherFragment>& frags = f.fragments(k);
                const PencilView& v = f.view(k);
                const Vec3 d = f.nodes()[static_cast<std::size_t>(k)].direction;
                for (long cell = 0; cell < static_cast<long>(side) * side; ++cell) {
                    const int i = static_cast<int>(cell % side), j = static_cast<int>(cell / side);
                    const Vec3 start = v.start(v.coord_a(i), v.coord_b(j));
                    for (long g = f.first_of(k, cell); g < f.first_of(k, cell + 1); ++g) {
                        GatherFragment& fragment = frags[static_cast<std::size_t>(g)];
                        if (fragment.absorbs || (pass > 1 && fragment.marked)) {
                            fragment.next = Colour{};
                            fragment.emitted_next = fragment.absorbs ? Colour{} : fragment.emitted;
                            continue;
                        }
                        bool marked = false, missed = false;
                        Colour emitted{};
                        fragment.next = fragment_light(f, k, g, start + fragment.depth * d, pass, &local, &marked,
                                                       &missed, &emitted);
                        fragment.emitted_next = emitted;
                        local.gather_answers += 1;
                        local.gather_missed += missed ? 1 : 0;
                        if (pass == 1) {
                            fragment.marked = marked;
                            local.gather_marked += marked ? 1 : 0;
                        }
                    }
                }
            }
#pragma omp critical
            build_stats_.add(local);
        }
    }

    // The gather's lattice of directions, the layered rasters and the light of every fragment, made once
    // after the solve (docs/implementation.md 7.1): `push` passes over the fragments, pass 1 the light of
    // the solution, pass k + 1 the gather of the fragments over pass k. The raster's cell: the footprint of
    // the median pixel (the camera's angular pixel at the distance of the scene's centre), the scene's
    // sphere over it, between 64 and 256 cells a side (no length is a parameter: the rule is the frame's).
    void Reader::build_gather(const CarryCamera& camera) {
        field_.reset();
        build_stats_ = ReadStats{};
        if (chart_read())
            prepare_surface();
        lights_.index_cost(build_stats_);
        if (options_.gather != GatherMode::RASTER || options_.push < 1) {
            return;
        }
        int cells = options_.gather_cells;
        if (cells < 1) {
            Vec3 centre;
            Real radius = 0.0;
            GatherField::scene_bounds(carrier_, &centre, &radius);
            const int ci = camera.width / 2, cj = camera.height / 2;
            const Real angle =
                length(camera.direction(std::min(ci + 1, camera.width - 1), cj) - camera.direction(ci, cj));
            const Real distance = std::max(length(centre - camera.position), static_cast<Real>(0.25) * radius);
            const Real footprint = angle * distance;
            cells = footprint > 0.0 ? static_cast<int>(std::ceil(2.0 * radius / footprint)) : 256;
            cells = std::clamp(cells, 64, 256);
        }
        field_ = std::make_unique<GatherField>(carrier_, direction_lattice(options_.gather_k), cells,
                                               options_.gather_max_fragments);
        build_stats_.gather_tests += field_->raster_tests();
        if (!field_->usable()) {
            field_.reset();
            return;
        }
        {
            Escape escape = escape_of(*field_);
            escape_ = std::move(escape.counted);
            escape_left_ = std::move(escape.left_out);
        }
        cube_ = cube_pencil(Vec3{0.0, 0.0, 0.0}, options_.gather_k);
        // The forms of the gather that need more than the lattice (gform): LEVELS the rasters of the lattice of
        // twice the side (gone when its fragments do not fit), VALUE-detected forms the neighbours of each node.
        fine_.reset();
        escape_fine_.clear();
        escape_fine_left_.clear();
        if (options_.gather_form == GatherForm::LEVELS) {
            fine_ = std::make_unique<GatherField>(carrier_, direction_lattice(2 * options_.gather_k), cells,
                                                  options_.gather_max_fragments);
            build_stats_.gather_tests += fine_->raster_tests();
            if (!fine_->usable()) {
                fine_.reset();
            } else {
                Escape escape = escape_of(*fine_);
                escape_fine_ = std::move(escape.counted);
                escape_fine_left_ = std::move(escape.left_out);
            }
        }
        neighbours_.assign(field_->nodes().size(), {});
        if (options_.gather_form != GatherForm::POINT && options_.gather_detect == GatherDetect::VALUE) {
            const std::vector<DirectionNode>& nodes = field_->nodes();
            for (std::size_t k = 0; k < nodes.size(); ++k) {
                const Real reach = std::cos(static_cast<Real>(1.5) * std::sqrt(nodes[k].solid_angle));
                for (std::size_t j = 0; j < nodes.size(); ++j) {
                    if (j != k && dot(nodes[k].direction, nodes[j].direction) > reach) {
                        neighbours_[k].push_back(static_cast<int>(j));
                    }
                }
            }
        }
        // The cells that hold a medium: their boxes are gather nodes (build_boxes), and the node lines take the
        // medium's transmittance.
        media_.clear();
        box_value_.clear();
        has_medium_ = false;
        for (int c = 0; c < carrier_.count(); ++c) {
            if (carrier_.cell(c).rays.medium_boxes) {
                MediumBoxes boxes = carrier_.cell(c).rays.medium_boxes();
                if (!boxes.centre.empty()) {
                    has_medium_ = true;
                    media_.emplace_back(c, std::move(boxes));
                }
            }
        }
        build_stats_.gather_raster_cells = field_->raster_cells() + (fine_ ? fine_->raster_cells() : 0);
        build_stats_.gather_fragments = field_->fragment_count() + (fine_ ? fine_->fragment_count() : 0);
        for (int pass = 1; pass <= options_.push; ++pass) {
            // The coarse and the finer field in step: both gather over the pass before.
            build_pass(*field_, pass);
            if (fine_) {
                build_pass(*fine_, pass);
            }
            field_->commit_pass();
            if (fine_) {
                fine_->commit_pass();
            }
        }
        build_boxes();
        build_patches();
    }

    Colour Reader::sample(const CarryCamera& camera, int i, int j, int s, ReadStats* stats, LookupTally* tally) const {
        if (options_.observation)
            throw std::invalid_argument("direct read needs sample_meeting");
        Run r;
        r.stats = stats;
        r.tally = tally;
        const std::uint64_t pixel =
            static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(camera.width) + static_cast<std::uint64_t>(i);
        r.stream = mix64(pixel ^ mix64(options_.stream));
        r.sample = static_cast<std::uint64_t>(s);
        Packet p;
        ++stats->primary_walks;
        p.point = camera.position;
        p.direction = camera.direction(i, j);
        p.key = mix64(r.stream ^ mix64(r.sample + 1));
        const int inside = carrier_.inside(camera.position);
        if (inside >= 0) {
            p.at = Packet::At::INSIDE;
            p.cell = inside;
        }
        r.stack.push_back(p);
        Colour L{};
        while (!r.stack.empty()) {
            Packet next = r.stack.back();
            r.stack.pop_back();
            L = L + run(next, r, false);
        }
        return L;
    }

    Colour Reader::sample_meeting(const FirstMeeting& meeting, std::uint64_t line, int rep, ReadStats* stats,
                                  LookupTally* tally, SiteBatch* batch, SpatialSample* sample,
                                  FlightPrefix* prefix) const {
        if (sample) {
            *sample = {};
        }
        const Colour result = trace_meeting(meeting, line, rep, stats, tally, batch, sample, options_.stream, prefix);
        if (sample && hybrid() && !chart_read() && sample->cell >= 0 &&
            (mix64(line ^ 0x8d50479fe139211dULL) & 31) == 0) {
            SpatialSample pilot;
            ++stats->spatial_pilots;
            trace_meeting(meeting, line, rep, stats, nullptr, nullptr, &pilot, options_.stream + 0x6ef2b402fb3eda11ULL);
            sample->decide(pilot);
        }
        return result;
    }

    // The packet of a camera line that starts at its first meeting, and the run's entry hint.
    Reader::Packet Reader::meeting_packet(const FirstMeeting& meeting, Run& r, ReadStats* stats) const {
        Packet p;
        p.point = meeting.origin;
        p.direction = meeting.direction;
        p.key = mix64(r.stream ^ mix64(r.sample + 1));
        if (meeting.cell < 0) {
            // Nothing is met: the line is the empty space's.
            p.at = Packet::At::EMPTY;
            p.leaves = true;
        } else if (meeting.entered) {
            r.entry_hint = meeting.visibility_hint;
            p.at = Packet::At::ENTER;
            p.cell = meeting.cell;
            p.face = meeting.face;
            p.st = meeting.st;
            p.point = meeting.point;
            p.since = meeting.distance;
        } else if (meeting.inside == meeting.cell) {
            p.at = Packet::At::INSIDE;
            p.cell = meeting.cell;
        } else {
            // The pencil gave no entry: the line is walked from the camera.
            stats->walked_from_camera += 1;
            ++stats->primary_walks;
            if (meeting.inside >= 0) {
                p.at = Packet::At::INSIDE;
                p.cell = meeting.inside;
            }
        }
        return p;
    }

    Colour Reader::trace_meeting(const FirstMeeting& meeting, std::uint64_t line, int rep, ReadStats* stats,
                                 LookupTally* tally, SiteBatch* batch, SpatialSample* sample, std::uint64_t stream,
                                 FlightPrefix* prefix) const {
        Run r;
        const bool pool = read2::enabled() && split_flight();
        read2::Scratch stack_storage(r.stack, pool);
        read2::Scratch direction_storage(r.directions, pool);
        // Only a repeated Flight read keeps a line's first event, and only where the line is read for a receiver.
        if (split_flight() && sample != nullptr && batch == nullptr) {
            r.prefix = prefix;
        }
        r.receiver = sample;
        r.stats = stats;
        r.lookup = true;
        r.batch = batch;
        r.meeting = &meeting;
        r.sky = meeting.sky.present() ? &meeting.sky : nullptr;
        r.tally = tally;
        r.stream = mix64(line ^ mix64(stream));
        r.sample = static_cast<std::uint64_t>(rep);
        const auto draws_before = stats->area_draws;
        r.stack.push_back(meeting_packet(meeting, r, stats));
        Colour L{};
        while (!r.stack.empty()) {
            Packet next = r.stack.back();
            r.stack.pop_back();
            const Colour part = run(next, r, false);
            if (r.probe && next.reader) {
                sample->continuation = sample->continuation + part;
            }
            L = L + part;
        }
        if (options_.observation) {
            ++(r.predicted ? stats->observation_used : stats->observation_fallback);
        }
        if (tally && stats->area_draws != draws_before) {
            tally->random = true;
        }
        return L;
    }

    Reader::SkyFirstEvents Reader::certify_first_events(int lines, const std::function<FirstMeeting(int)>& meeting,
                                                        ReadStats* stats) const {
        SkyFirstEvents out;
        const std::vector<SkyBeam>& beams = lights_.sky_beams();
        if (beams.empty() || options_.arrival != ArrivalMode::MAP || lines <= 0) {
            return out;
        }
        const auto clock = [] { return std::chrono::steady_clock::now(); };
        const auto nanoseconds = [](auto from, auto to) {
            return static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
        };
        const auto start = clock();
        const std::size_t words = (beams.size() + 63) / 64, count = static_cast<std::size_t>(lines);
        std::vector<std::uint64_t> entered(count * words, 0);
        std::vector<Run::FirstEvent> found(count);
        ReadStats walked;
#pragma omp parallel
        {
            ReadStats local;
#pragma omp for schedule(dynamic, 16)
            for (int q = 0; q < lines; ++q) {
                const FirstMeeting m = meeting(q);
                if (m.cell < 0) {
                    continue;
                }
                // The run the read makes of this line (the keys of replicate 0), to the first event.
                Run r;
                r.lookup = true;
                r.stats = &local;
                r.stream = mix64(static_cast<std::uint64_t>(q) ^ mix64(options_.stream));
                r.sample = 0;
                r.walk = &found[static_cast<std::size_t>(q)];
                r.walk->entered = &entered[static_cast<std::size_t>(q) * words];
                run(meeting_packet(m, r, &local), r, false);
            }
#pragma omp critical
            {
                // What the walk did for the read at large (the per-patch list's probes and their look-ups, the
                // edge ramp's reads) is the read's; the walk's own steps are the stage's.
                walked.map_asked += local.map_asked;
                walked.map_seen += local.map_seen;
                walked.map_hidden += local.map_hidden;
                walked.map_unsure += local.map_unsure;
                walked.patch_probes += local.patch_probes;
                walked.patch_unsure += local.patch_unsure;
                walked.edge_search_reads += local.edge_search_reads;
                walked.edge_area_reads += local.edge_area_reads;
                if (walked.map_reasons.size() < local.map_reasons.size()) {
                    walked.map_reasons.resize(local.map_reasons.size(), 0);
                }
                for (std::size_t k = 0; k < local.map_reasons.size(); ++k) {
                    walked.map_reasons[k] += local.map_reasons[k];
                }
            }
        }
        // The events that have a beam entered, in the order of the lines.
        std::vector<SkyEventIn> events;
        std::vector<std::uint64_t> kept;
        out.of_line.assign(count, -1);
        for (std::size_t q = 0; q < count; ++q) {
            const Run::FirstEvent& f = found[q];
            bool any = false;
            for (std::size_t w = 0; w < words && f.found; ++w) {
                any = any || entered[q * words + w] != 0;
            }
            if (!any) {
                continue;
            }
            out.of_line[q] = static_cast<int>(events.size());
            events.push_back({f.cell, f.point, f.normal});
            out.cell.push_back(f.cell);
            out.point.push_back(f.point);
            out.key.push_back(f.key);
            kept.insert(kept.end(), entered.begin() + static_cast<std::ptrdiff_t>(q * words),
                        entered.begin() + static_cast<std::ptrdiff_t>((q + 1) * words));
        }
        const auto walk_end = clock();
        SkyCounts counts;
        out.bits = certify_sky(beams, events, kept, &counts);
        counts.walk_nanoseconds = nanoseconds(start, walk_end);
        counts.stage_nanoseconds = nanoseconds(walk_end, clock());
        if (stats != nullptr) {
            stats->add(walked);
            stats->sky.add(counts);
        }
        return out;
    }

    SkyEvent Reader::SkyFirstEvents::event(int line) const {
        SkyEvent e;
        if (line < 0 || static_cast<std::size_t>(line) >= of_line.size() ||
            of_line[static_cast<std::size_t>(line)] < 0) {
            return e;
        }
        const std::size_t k = static_cast<std::size_t>(of_line[static_cast<std::size_t>(line)]),
                          at = k * static_cast<std::size_t>(bits.words);
        e.cell = cell[k];
        e.point = point[k];
        e.key = key[k];
        e.lit = &bits.lit[at];
        e.dark = &bits.dark[at];
        e.clear = &bits.clear[at];
        return e;
    }

    ReadPicture read_render(const Reader& reader, const CarryCamera& camera, int samples) {
        ReadPicture out;
        out.width = camera.width;
        out.height = camera.height;
        out.samples = samples;
        const int n = camera.width * camera.height;
        out.mean.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.error.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.sumsq.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.value.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.carried.assign(static_cast<std::size_t>(3 * n), 0.0);
#pragma omp parallel
        {
            ReadStats local;
#pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < n; ++p) {
                const int i = p % camera.width, j = p / camera.width;
                Colour sum{}, sq{};
                LookupTally tally;
                for (int s = 0; s < samples; ++s) {
                    const Colour c = reader.sample(camera, i, j, s, &local, &tally);
                    sum = sum + c;
                    sq = sq + c * c;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const Real m = sum[ch] / samples;
                    const Real var =
                        samples > 1 ? std::max<Real>(0.0, sq[ch] / samples - m * m) * samples / (samples - 1) : 0.0;
                    out.mean[static_cast<std::size_t>(3 * p + ch)] = m;
                    out.sumsq[static_cast<std::size_t>(3 * p + ch)] = sq[ch];
                    out.value[static_cast<std::size_t>(3 * p + ch)] = tally.value[ch] / samples;
                    out.carried[static_cast<std::size_t>(3 * p + ch)] = tally.carried[ch] / samples;
                    out.error[static_cast<std::size_t>(3 * p + ch)] = std::sqrt(var / samples);
                }
            }
#pragma omp critical
            out.stats.add(local);
        }
        return out;
    }

}  // namespace bolt
