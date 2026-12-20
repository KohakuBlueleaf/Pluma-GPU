#include "bolt/core/gpu_fast.hpp"
#ifdef BOLT_KEPT_RESIDENT
#include "src/kept/relation/resident.hpp"
#include "bolt/backend/lamp/scene_tables.hpp"
#include "bolt/backend/solve/loop_layout.hpp"
#endif
#include "../disabled_stage.hpp"
#include "bolt/core/fast.hpp"
#include <cstdio>
#include <cstdlib>
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/core/query_counts.hpp"

#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <array>
#include <atomic>
#include <cmath>
#include <exception>
#include <future>
#include "bolt/backend/solve/device_relation.hpp"
#include "bolt/unified/scope_budget.hpp"
#include <memory>
#include <stdexcept>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/unified/locate.hpp"
#include "bolt/core/numerics.hpp"
#include "follow.hpp"
#include "kept_check.hpp"
#include "kept_shares.hpp"
#include "kept_tile.hpp"
#include "kept_columns.hpp"
#include "kept_resident.hpp"
#include "kept_replay.hpp"
#include "kept_publish.hpp"
#include "kept_native.hpp"
#include <chrono>
#include <optional>

namespace bolt {

    namespace {

        // A framework table is not a source of relation lines: its in-entries receive them.
        std::vector<char> relation_cells(const Carrier& carrier, std::vector<char> chosen) {
            for (int c = 0; c < carrier.count(); ++c) {
                if (carrier.cell(c).declaration.gives == Gives::FIELD_ONLY) {
                    chosen[static_cast<std::size_t>(c)] = 0;
                }
            }
            return chosen;
        }

        constexpr std::uint64_t KEPT_STREAM = 5ULL << 60;
        constexpr std::uint64_t PURPOSE_POSITION_U = 11, PURPOSE_POSITION_V = 12;
        constexpr std::uint64_t PURPOSE_SQUARE_U = 13, PURPOSE_SQUARE_V = 14;

        // The builder's own measure of an entry's lines (unified/build_field.cpp: its pieces
        // are private there, this is the same rule): a piece's position is cut into strata
        // (piece_strata below: a count of the entry, not of its polygons), each a share of the piece's area; each
        // stratum has l_d x l_d lines, one in each sub-square of the entry's square, each
        // with its own position in its stratum and direction in its sub-square.
        struct Stratum {
            Vec2 a, b, c;
            int x = 0, y = 0, k = 1;
            Real weight = 0.0;
            // A stratum of equal area cut along a piece's fan (k = 0): its number among
            // the `of` strata of the piece.
            int s = 0, of = 0;
        };

        // One fan triangle of a piece, with the area before it along the fan.
        struct FanTriangle {
            Vec2 a, b, c;
            Real before = 0.0, area = 0.0;
        };

        Vec2 triangle_map(Vec2 a, Vec2 b, Vec2 c, Real u, Real v) {
            const Real su = std::sqrt(u);
            return (1.0 - su) * a + (su * (1.0 - v)) * b + (su * v) * c;
        }

        Real grid_cell_area(const FaceGeometry& g) {
            Vec2 lo, hi;
            bounds(g.polygon, lo, hi);
            return (hi.x - lo.x) / g.grid.nu * ((hi.y - lo.y) / g.grid.nv) * g.scale();
        }

        // The strata of a piece's positions. The lines of an in-entry are a count of the
        // entry, not of its polygons: a piece of exactly two fan triangles of equal area
        // (a plain rectangle) has the two triangles, triangle t cut into k_t x k_t
        // sub-cells, k_t = max(1, round(l_p sqrt(A_t / A_cell))), each a stratum of weight
        // A_t / k_t^2. Any other piece has the number of strata that a plain rectangle of
        // its area has, N = 2 max(1, round(l_p sqrt(A / (2 A_cell))))^2, each of the area
        // A / N: the cumulative area along the piece's fan triangles, in their order, cut
        // into N equal intervals (a stratum may lie across several triangles; `fan` is
        // filled for stratum_point). A line takes its position by jittering inside its
        // stratum with numbers of its own: no two lines share a position.
        std::vector<Stratum> piece_strata(const FaceGeometry& g, const EntryPiece& pc, int l_p,
                                          std::vector<FanTriangle>& fan) {
            const Real cell = grid_cell_area(g);
            fan.clear();
            Real total = 0.0;
            for (const Polygon& poly : pc.polygons) {
                for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                    const Vec2 a = poly[0], b = poly[i], c = poly[i + 1];
                    const Real area_t = 0.5 * std::abs(cross(b - a, c - a)) * g.scale();
                    if (area_t == 0.0) {
                        continue;
                    }
                    fan.push_back({a, b, c, total, area_t});
                    total += area_t;
                }
            }
            std::vector<Stratum> out;
            if (fan.size() == 2 && std::abs(fan[0].area - fan[1].area) <= numerics().piece_polygon_sliver * total) {
                for (const FanTriangle& f : fan) {
                    const int k = std::max(1, static_cast<int>(std::lround(l_p * std::sqrt(f.area / cell))));
                    const Real w = f.area / (static_cast<Real>(k) * k);
                    for (int y = 0; y < k; ++y) {
                        for (int x = 0; x < k; ++x) {
                            out.push_back({f.a, f.b, f.c, x, y, k, w, 0, 0});
                        }
                    }
                }
                return out;
            }
            if (fan.empty()) {
                return out;
            }
            const int k = std::max(1, static_cast<int>(std::lround(l_p * std::sqrt(total / (2.0 * cell)))));
            const int n = 2 * k * k;
            for (int s = 0; s < n; ++s) {
                out.push_back({{}, {}, {}, 0, 0, 0, total / n, s, n});
            }
            return out;
        }

        // The point of a stratum jittered by the line's own numbers.
        Vec2 stratum_point(const Stratum& t, const std::vector<FanTriangle>& fan, std::uint64_t stream,
                           std::uint64_t ray) {
            const Real ju = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_U);
            const Real jv = keyed_uniform(stream, ray, 0, PURPOSE_POSITION_V);
            if (t.k > 0) {
                return triangle_map(t.a, t.b, t.c, (t.x + ju) / t.k, (t.y + jv) / t.k);
            }
            // The area along the fan drawn uniformly inside the stratum's interval; in
            // its triangle the fraction f of the triangle's area (the apex strip) and
            // r = sqrt(v) along the strip: uniform over the stratum.
            const Real total = fan.back().before + fan.back().area;
            const Real at = (t.s + ju) * (total / t.of);
            std::size_t i = 0;
            while (i + 1 < fan.size() && at >= fan[i + 1].before) {
                ++i;
            }
            const FanTriangle& f = fan[i];
            const Real fraction = std::min<Real>(1.0, std::max<Real>(0.0, (at - f.before) / f.area));
            const Vec2 far = f.b + fraction * (f.c - f.b);
            return f.a + std::sqrt(jv) * (far - f.a);
        }

    }  // namespace

    EntryRelation kept_relation(const Carrier& carrier, const AssembledScene& scene, const std::vector<char>& chosen,
                                const KeptCounts& counts, KeptLedger* ledger, const Channels* given_channels) {
        if (counts.l_p < 1 || counts.l_d < 1 || counts.max_events < 1 || counts.max_steps < 1) {
            throw std::invalid_argument("kept relation: l_p, l_d, max_events and max_steps are counts of 1 or more");
        }
        if (static_cast<std::size_t>(carrier.count()) != scene.cell_entries.size() ||
            chosen.size() != scene.cell_entries.size()) {
            throw std::invalid_argument("kept relation: the cells chosen and the scene are of another list of cells");
        }
        const std::vector<char> by_lines = relation_cells(carrier, chosen);
        const EntryNumbering& num = scene.numbering;
        const int entries = num.entry_count;
        std::unique_ptr<Channels> own_channels;
        if (!given_channels) {
            own_channels = std::make_unique<Channels>(carrier, scene);
        }
        const Channels& channels = given_channels ? *given_channels : *own_channels;
        std::vector<std::unique_ptr<EntryLocator>> locators(static_cast<std::size_t>(carrier.count()));
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (cell.geometry.has_region()) {
                locators[static_cast<std::size_t>(c)] =
                    std::make_unique<EntryLocator>(cell.geometry, scene.cell_entries[static_cast<std::size_t>(c)]);
            }
            if (by_lines[static_cast<std::size_t>(c)] && (!cell.geometry.has_region() || !cell.rays.present())) {
                throw std::invalid_argument("kept relation: a cell chosen has no region or no ray part");
            }
        }
        // The chosen in-entries, as (cell, local in-entry): the unit of parallel work.
        struct Work {
            int cell, local;
        };
        std::vector<Work> work;
        for (int c = 0; c < carrier.count(); ++c) {
            if (!by_lines[static_cast<std::size_t>(c)]) {
                continue;
            }
            for (int e = 0; e < scene.cell_entries[static_cast<std::size_t>(c)].in_count(); ++e) {
                work.push_back({c, e});
            }
        }

        LampCounts lc;
        lc.lines = 1;
        lc.direction_side = 1;
        lc.max_events = counts.max_events;
        lc.max_steps = counts.max_steps;
        lc.sequence_length = 0;
        lc.stream = counts.stream;

        const std::size_t n_entries = static_cast<std::size_t>(entries);
        std::vector<std::vector<std::pair<int, Colour>>> rows(n_entries), incidents(n_entries);
        std::vector<Colour> kept(static_cast<std::size_t>(num.unknown_count)), lost(kept.size());
        KeptLedger local;
        local.emitted.assign(n_entries, Colour{});
        local.dropped = local.absorbed = local.cut = local.unresolved = local.sink = local.lost = local.landed =
            local.laid_in = local.kept = local.emitted;
        long long dispatches = 0;
        long lines_total = 0, answers_total = 0, events_total = 0, passes_total = 0, draws_total = 0;
        ChannelCounts channel_total;
        std::string error;
#pragma omp parallel reduction(+ : lines_total, answers_total, events_total, passes_total, draws_total, dispatches)
        {
            ChannelCounts channel_here;
            lamp_detail::Follower follower(carrier, scene, locators, channels, lc);
            follower.enable_kept(counts.cut_at_exit);
#pragma omp for schedule(dynamic, 1)
            for (long w = 0; w < static_cast<long>(work.size()); ++w) {
                try {
                    const int c = work[static_cast<std::size_t>(w)].cell;
                    const int local_in = work[static_cast<std::size_t>(w)].local;
                    const UnifiedCell& cell = carrier.cell(c);
                    const CellEntries& e = scene.cell_entries[static_cast<std::size_t>(c)];
                    const int K = cell.geometry.K;
                    const int ge = num.in_global[static_cast<std::size_t>(c)][static_cast<std::size_t>(local_in)];
                    const EntryRef ref = e.in_ref[static_cast<std::size_t>(local_in)];
                    const EntryPiece& pc = e.pieces[static_cast<std::size_t>(ref.piece)];
                    const FaceGeometry& face = cell.geometry.faces[static_cast<std::size_t>(pc.face)];
                    const Frame frame = face.frame();
                    std::vector<FanTriangle> fan;
                    const std::vector<Stratum> strata = piece_strata(face, pc, counts.l_p, fan);
                    Real total = 0.0;
                    for (const Stratum& s : strata) {
                        total += s.weight;
                    }
                    const std::uint64_t stream =
                        mix64(mix64(KEPT_STREAM ^ counts.stream) ^ static_cast<std::uint64_t>(ge));
                    const int k = ref.square;
                    std::uint64_t ray = 0;
                    for (const Stratum& s : strata) {
                        const Real each = s.weight / (total * counts.l_d * counts.l_d);
                        for (int b = 0; b < counts.l_d; ++b) {
                            for (int a = 0; a < counts.l_d; ++a, ++ray) {
                                const Vec2 sq{
                                    (k % K + (a + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_U)) / counts.l_d) / K,
                                    (k / K + (b + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_V)) / counts.l_d) / K};
                                follower.follow_enter(c, pc.face, stratum_point(s, fan, stream, ray),
                                                      face_square_direction(frame, sq, false), {each, each, each},
                                                      mix64(stream ^ ray));
                            }
                        }
                    }
                    const std::size_t g = static_cast<std::size_t>(ge);
                    follower.take_row(&rows[g], nullptr, &incidents[g]);
                    const LampLedger l = follower.take_ledger();
                    kept[g] = follower.take_kept_exit();
                    local.emitted[g] = l.emitted;
                    local.dropped[g] = follower.take_dropped();
                    local.absorbed[g] = l.absorbed;
                    local.cut[g] = l.cut;
                    local.unresolved[g] = l.unresolved;
                    local.sink[g] = l.sink;
                    local.lost[g] = l.lost;
                    local.laid_in[g] = l.laid_in;
                    local.landed[g] = l.s_exits + l.s_rows;
                    local.kept[g] = kept[g];
                    Colour landed{};
                    for (const auto& [out, v] : rows[g]) {
                        landed = landed + v;
                    }
                    lost[g] = kept[g] - landed;
                    dispatches += l.dispatched;
                    lines_total += l.lines;
                    answers_total += l.steps;
                    events_total += l.events;
                    passes_total += l.passes;
                    draws_total += l.line_draws;
                    channel_here.add(l.channel);
                } catch (const std::exception& ex) {
#pragma omp critical(kept_relation_error)
                    if (error.empty()) {
                        error = ex.what();
                    }
                }
            }
#pragma omp critical(kept_relation_channels)
            channel_total.add(channel_here);
        }
        if (!error.empty()) {
            throw std::invalid_argument(error);
        }
        std::vector<RelationValue> values, incident_values;
        for (std::size_t g = 0; g < n_entries; ++g) {
            for (const auto& [out, v] : rows[g]) {
                values.push_back({static_cast<int>(g), out, v});
            }
            // The incident twin of a landing on a PRIVATE unknown (an entry's is the row's own).
            for (const auto& [out, v] : incidents[g]) {
                if (out >= num.entry_count) {
                    incident_values.push_back({static_cast<int>(g), out, v});
                }
            }
        }
        RelationMaking made;
        made.dispatched = dispatches;
        made.lines = lines_total;
        made.segments = answers_total;
        made.answers = answers_total;
        local.lines = lines_total;
        local.answers = answers_total;
        local.events = events_total;
        local.passes = passes_total;
        local.line_draws = draws_total;
        local.in_entries = static_cast<long>(work.size());
        local.channel = channel_total;
        if (ledger) {
            *ledger = std::move(local);
        }
        return make_relation(entries, num.unknown_count, values, std::move(kept), std::move(lost), by_lines, made,
                             incident_values);
    }

    namespace {

        // A row of pairs (entry, weight) with each entry once, in increasing entry.
        void gather(std::vector<std::pair<int, Colour>>& row) {
            std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::size_t w = 0;
            for (std::size_t i = 0; i < row.size(); ++i) {
                if (w > 0 && row[w - 1].first == row[i].first) {
                    row[w - 1].second = row[w - 1].second + row[i].second;
                } else {
                    row[w++] = row[i];
                }
            }
            row.resize(w);
        }

    }  // namespace

    namespace {

        // The survey (the pilot pass) and the assembly follow the same lines of an in-entry: the same strata,
        // keys and local response. What the two share is the first split of a column, the part that does not
        // depend on the event shares the survey is making: the lines' first exits from the cell (`pass`), the
        // packets of the first split of the response (`first`) and the weight that left unmixed (`through`).
        // The survey keeps it and the assembly takes it instead of following the lines again; what comes
        // after the split (the downstream hits) depends on the event shares and is always made again.
        using KeptPrefix = lamp_detail::Split;
        // The splits kept by the survey, one place for each in-entry, for the one call of the relation that
        // made them. A column that finds its place empty (nothing kept, or the budget was used up) is followed
        // again, by the same keyed lines: what is kept never changes a number, only the work. Which columns
        // were kept can differ from run to run with the threads; the result cannot.
        void kept_mark(const char* tag) {
            if (!std::getenv("BOLT_KEPT4_TIMELINE"))
                return;
            const auto t = std::chrono::steady_clock::now().time_since_epoch();
            std::printf("KEPT_MARK %s %lld\n", tag,
                        (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
        }
        struct KeptSurvey {
            struct Origin {
                int cell, local, global;
                // A private unknown of a cell that gives its leaving lines (RayPart::leaving): the set
                // (else -1: an in-entry).
                int set = -1;
            };
            std::vector<Origin> origins;
            std::vector<std::unique_ptr<EntryLocator>> locators;
            using ExitColumn = std::vector<std::pair<int, Colour>>;
            std::vector<std::vector<ExitColumn>> columns;
            bool resident = false;
            bool prepared = false;
            lamp_detail::WaveTables waves;
#ifdef BOLT_KEPT_RESIDENT
            lamp_detail::Resident gpu;
            lamp_detail::StageReplay replay;
            std::vector<std::vector<lamp_detail::ExitRecord>> retired_records;
            std::vector<char> incoming;
            std::shared_ptr<bolt::resident::sweep::PreparedDownload> publication_download;
#endif
            lamp_detail::Columns output;
            long reused_columns = 0;
            std::vector<RayWalk> walks;
            std::vector<std::unique_ptr<SubCells>> grids;
            // The sub-cells depend on the geometry alone: made while the wave tables bind.
            std::shared_future<void> pending_grids;
            std::future<void> binding;
            // The bytes of records the survey may hold (the records themselves, not the containers around them).
            static constexpr std::size_t BUDGET = std::size_t(64) << 20;
            std::vector<std::unique_ptr<KeptPrefix>> entries;
            std::atomic<std::size_t> available{BUDGET};
            void save(std::size_t q, const std::vector<lamp_detail::HomeExit>& home,
                      const std::vector<lamp_detail::Packet>& first, Colour through) {
                const std::size_t bytes = sizeof(KeptPrefix) + home.size() * sizeof(lamp_detail::HomeExit) +
                                          first.size() * sizeof(lamp_detail::Packet);
                std::size_t left = available.load(std::memory_order_relaxed);
                while (bytes <= left) {
                    if (available.compare_exchange_weak(left, left - bytes, std::memory_order_relaxed)) {
                        entries[q] = std::make_unique<KeptPrefix>(home, first, through);
                        return;
                    }
                }
            }
        };

        void describe_origins(const Carrier& carrier, const AssembledScene& scene, const Operators& ops,
                              const std::vector<char>& by_lines, const KeptCounts& counts,
                              std::vector<std::unique_ptr<EntryLocator>>& locators,
                              std::vector<KeptSurvey::Origin>& origins,
                              std::vector<std::vector<KeptSurvey::ExitColumn>>& columns,
                              std::chrono::steady_clock::time_point& init_t1,
                              std::chrono::steady_clock::time_point& init_t2) {
            const auto& num = scene.numbering;
            locators.resize(carrier.count());
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (cell.geometry.has_region()) {
                    locators[static_cast<std::size_t>(c)] =
                        std::make_unique<EntryLocator>(cell.geometry, scene.cell_entries[static_cast<std::size_t>(c)]);
                }
                if (by_lines[static_cast<std::size_t>(c)] && (!cell.geometry.has_region() || !cell.rays.present())) {
                    throw std::invalid_argument("exit relation: a cell chosen has no region or no ray part");
                }
            }
            init_t1 = std::chrono::steady_clock::now();
            // The origins: the chosen in-entries, as (cell, local in-entry, global in-entry).
            origins.clear();
            origins.reserve(num.unknown_count);
            for (int c = 0; c < carrier.count(); ++c) {
                if (!by_lines[static_cast<std::size_t>(c)]) {
                    continue;
                }
                for (int e = 0; e < scene.cell_entries[static_cast<std::size_t>(c)].in_count(); ++e) {
                    origins.push_back(
                        {c, e, num.in_global[static_cast<std::size_t>(c)][static_cast<std::size_t>(e)], -1});
                }
                // FIELD IN, RAYS OUT: the private unknowns of a chosen cell that gives their leaving lines
                // are sources of the relation too (H); with every exit field (ALL_FIELD) there are none.
                if (counts.share != ShareSetting::ALL_FIELD && carrier.cell(c).rays.leaving &&
                    !num.private_first[static_cast<std::size_t>(c)].empty()) {
                    const UnifiedCell& cell = carrier.cell(c);
                    const FieldPart* part = ops.parts[static_cast<std::size_t>(c)].get();
                    for (std::size_t k = 0; part != nullptr && k < part->sets.size(); ++k) {
                        for (int i = 0; i < part->sets[k].count; ++i) {
                            origins.push_back(
                                {c, i, num.private_first[static_cast<std::size_t>(c)][k] + i, static_cast<int>(k)});
                        }
                    }
                    (void)cell;
                }
            }
            init_t2 = std::chrono::steady_clock::now();
            // An expressed cell supplies the departure mass jointly with its MIXED
            // columns. Independent walks estimate only the conditional continuation.
            // Keep local OUT destinations for channels with no sampled departure.
            {
                columns.clear();
                columns.resize(by_lines.size());
            }
            for (std::size_t c = 0; c < by_lines.size(); ++c) {
                if (!by_lines[c] || ops.built[c] || !ops.parts[c]) {
                    continue;
                }
                const auto& first_rays = ops.parts[c]->first_rays;
                if (first_rays && first_rays->size() != num.in_global[c].size()) {
                    throw std::invalid_argument("exit relation: first_rays must have one weight per IN");
                }
                // A missing block is the zero map, just like an empty sparse block.
                columns[c].resize(num.in_global[c].size());
                for (const Block& b : ops.parts[c]->blocks) {
                    if (b.arrival != Arrival::KEPT || b.from.kind != SetKind::IN || b.to.kind != SetKind::OUT) {
                        continue;
                    }
                    if (b.format() == BlockFormat::APPLY) {
                        columns[c].clear();  // no explicit columns: use the original walk
                        break;
                    }
                    const SparseBlock t = triplets_of(b);
                    for (std::size_t j = 0; j < t.vals.size(); ++j) {
                        const int out = num.out_global[c].at(static_cast<std::size_t>(t.rows[j]));
                        columns[c].at(static_cast<std::size_t>(t.cols[j])).emplace_back(out, t.vals[j]);
                    }
                }
            }
        }
#ifdef BOLT_KEPT_RESIDENT
        auto seed_generator(const Carrier& carrier, const AssembledScene& scene, const KeptCounts& counts) {
            const auto native_cfg = kept_native::config();
            return [&, native_cfg](int c, int piece, resident::Input& input) {
                const auto& pc = scene.cell_entries[c].pieces[piece];
                std::vector<FanTriangle> fan;
                auto strata = piece_strata(carrier.cell(c).geometry.faces[pc.face], pc, counts.l_p, fan);
                if (native_cfg.enabled && native_cfg.one_ray && strata.size() > 1) {
                    strata.resize(1);
                }
                Real total = 0;
                for (const auto& t : strata)
                    total += t.weight;
                int first = int(input.fan.size());
                for (const auto& f : fan)
                    input.fan.push_back({f.a, f.b, f.c, f.before, f.area});
                for (const auto& t : strata)
                    input.seeds.push_back({t.a, t.b, t.c, t.k ? t.x : t.s, t.k ? t.y : t.of, t.k, first,
                                           int(input.fan.size()), t.weight / (total * counts.l_d * counts.l_d)});
            };
        }
#endif
        // One pass of the relation by ONE walk. `event_table` (null: none) gives the share of an event with
        // a row; with `pilot` (by origin: its arriving bundles) the pass records them for make_event_shares.
        EntryRelation exit_relation_pass(const Carrier& carrier, const AssembledScene& scene, const Operators& ops,
                                         const std::vector<char>& chosen, const KeptCounts& counts, KeptLedger* ledger,
                                         const Channels* given_channels, const lamp_detail::EventShares* event_table,
                                         std::vector<std::vector<lamp_detail::EventRecord>>* pilot,
                                         KeptSurvey& survey) {
            if (counts.l_p < 1 || counts.l_d < 1 || counts.max_events < 1 || counts.max_steps < 1) {
                throw std::invalid_argument(
                    "exit relation: l_p, l_d, max_events and max_steps are counts of 1 or more");
            }
            if (static_cast<std::size_t>(carrier.count()) != scene.cell_entries.size() ||
                chosen.size() != scene.cell_entries.size() || ops.built.size() != scene.cell_entries.size()) {
                throw std::invalid_argument(
                    "exit relation: the cells chosen, the operators and the scene are of another "
                    "list of cells");
            }
            const std::vector<char> by_lines = relation_cells(carrier, chosen);
            const EntryNumbering& num = scene.numbering;
            const std::size_t n_entries = static_cast<std::size_t>(num.entry_count);
            const std::size_t n_unknowns = static_cast<std::size_t>(num.unknown_count);
            std::unique_ptr<Channels> own_channels;
            if (!given_channels) {
                own_channels = std::make_unique<Channels>(carrier, scene);
            }
            const Channels& channels = given_channels ? *given_channels : *own_channels;
            const auto* binding = std::getenv("BOLT_KEPT4_BIND_INPUT");
            const bool bind = survey.prepared || (survey.resident && binding && *binding == '1');
            const bool reuse = survey.prepared || (bind && !pilot && !survey.locators.empty());
            using InitClock = std::chrono::steady_clock;
            const auto init_t0 = InitClock::now();
            std::vector<std::unique_ptr<EntryLocator>> local_locators;
            auto& locators = bind ? survey.locators : local_locators;
            using Origin = KeptSurvey::Origin;
            std::vector<Origin> local_origins;
            auto& origins = bind ? survey.origins : local_origins;
            using ExitColumn = KeptSurvey::ExitColumn;
            std::vector<std::vector<ExitColumn>> local_exits;
            auto& columns = bind ? survey.columns : local_exits;
            auto init_t1 = init_t0, init_t2 = init_t0;
            if (!reuse)
                describe_origins(carrier, scene, ops, by_lines, counts, locators, origins, columns, init_t1, init_t2);
            const auto n_origins = origins.size();
            const auto init_t3 = InitClock::now();
            LampCounts lc;
            lc.lines = 1;
            lc.direction_side = 1;
            lc.max_events = counts.max_events;
            lc.max_steps = counts.max_steps;
            lc.sequence_length = 0;
            lc.stream = counts.stream;
            lc.want_flight = counts.want_flight;
            lc.event_depth = counts.event_depth;
            lc.event_share = counts.event_share >= 0.0 ? counts.event_share : 0.0;

            // By origin: G's row (the field parts landed), the crossings, the ray part that left
            // the origin's cell, its fate, and the records of the stage now being made.
            const bool cache_columns =
                survey.resident || (!survey.walks.empty() && !counts.retain_paths && !survey.entries.empty());
            lamp_detail::Columns local_columns;
            auto& output = cache_columns ? survey.output : local_columns;
            if (pilot) {
                // Independent zero-initialization for legacy callback outputs.
                std::exception_ptr init_error;
#pragma omp parallel for schedule(static, 1)
                for (int i = 0; i < 13; ++i) {
                    lamp_detail::Columns::Rows* rows_group[] = {&output.rows, &output.crossings, &output.incidents,
                                                                &output.straight, &output.straight_out};
                    std::vector<Colour>* value_group[] = {&output.kept,       &output.absorbed, &output.cut,
                                                          &output.unresolved, &output.sink,     &output.lost,
                                                          &output.laid,       &output.dropped};
                    try {
                        if (i < 5)
                            rows_group[i]->resize(n_origins);
                        else
                            value_group[i - 5]->resize(n_origins);
                    } catch (...) {
#pragma omp critical(kept_init_error)
                        if (!init_error)
                            init_error = std::current_exception();
                    }
                }
                if (init_error)
                    std::rethrow_exception(init_error);
            } else
                output.resize(n_origins);
            if (cache_columns && (pilot || output.complete.empty()))
                output.complete.resize(n_origins);
            auto& [rows, crossings, incidents, straight, straight_out, kept_of, absorbed, cut, unresolved, sink,
                   lost_walk, laid, dropped, complete] = output;
            const auto init_t4 = InitClock::now();
            std::vector<std::vector<lamp_detail::ExitRecord>> records(n_origins);
            long lines_total = 0, answers_total = 0;
            std::shared_ptr<RelationPaths> paths;
            if (counts.retain_paths && !pilot) {
                paths = std::make_shared<RelationPaths>(n_origins);
                for (std::size_t w = 0; w < n_origins; ++w)
                    (*paths)[w].origin = origins[w].global;
            }
            long long dispatches = 0, pilots = 0;
            const auto book = [&](std::size_t w, lamp_detail::Follower& follower, long long& issued) {
                straight[w].insert(straight[w].end(), follower.straight.begin(), follower.straight.end());
                follower.straight.clear();
                follower.take_row(&rows[w], &crossings[w], &incidents[w]);
                const LampLedger l = follower.take_ledger();
                issued += l.dispatched;
                absorbed[w] = absorbed[w] + l.absorbed;
                cut[w] = cut[w] + l.cut;
                unresolved[w] = unresolved[w] + l.unresolved;
                sink[w] = sink[w] + l.sink;
                lost_walk[w] = lost_walk[w] + l.lost;
                laid[w] = laid[w] + l.laid_in;
                return l.steps;
            };
            // The origins of each cell: [cell_first[c], cell_first[c + 1]) (the origins are in the
            // cells' order). A cell is processed on its own, through all its stages, so that what is
            // held at once is the stopped lines of one cell and not of the scene.
            std::vector<std::size_t> cell_first(static_cast<std::size_t>(carrier.count()) + 1, 0);
            for (const Origin& o : origins) {
                cell_first[static_cast<std::size_t>(o.cell) + 1] += 1;
            }
            for (std::size_t c = 0; c < static_cast<std::size_t>(carrier.count()); ++c) {
                cell_first[c + 1] += cell_first[c];
            }
            std::vector<std::unique_ptr<SubCells>> own_grids;
            auto& sub = survey.walks.empty() ? own_grids : survey.grids;
            const auto init_t5 = InitClock::now();
            if (counts.share == ShareSetting::NEEDED) {
                if (&sub == &survey.grids && survey.pending_grids.valid())
                    survey.pending_grids.get();
                else if (sub.empty())
                    sub = lamp_detail::make_sub_cells(carrier, scene);
            }
            {
                auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
                std::printf("KEPT_INIT pass=%s locators_ms=%.3f origins_ms=%.3f columns_ms=%.3f output_ms=%.3f "
                            "records_ms=%.3f sub_cells_ms=%.3f origins=%zu\n",
                            pilot ? "pilot" : "final", ms(init_t1 - init_t0), ms(init_t2 - init_t1),
                            ms(init_t3 - init_t2), ms(init_t4 - init_t3), ms(init_t5 - init_t4),
                            ms(InitClock::now() - init_t5), n_origins);
            }
            const int leaving_lines = counts.l_p * counts.l_p * counts.l_d * counts.l_d;
            std::vector<std::vector<Real>> leaving_r(static_cast<std::size_t>(carrier.count()));
            const auto seeds = [&](const Origin& o, auto emit) {
                const UnifiedCell& cell = carrier.cell(o.cell);
                const CellEntries& e = scene.cell_entries[static_cast<std::size_t>(o.cell)];
                const int K = cell.geometry.K;
                const EntryRef ref = e.in_ref[static_cast<std::size_t>(o.local)];
                const EntryPiece& pc = e.pieces[static_cast<std::size_t>(ref.piece)];
                const FaceGeometry& face = cell.geometry.faces[static_cast<std::size_t>(pc.face)];
                const Frame frame = face.frame();
                std::vector<FanTriangle> fan;
                const std::vector<Stratum> strata = piece_strata(face, pc, counts.l_p, fan);
                Real total = 0.0;
                for (const Stratum& st : strata) {
                    total += st.weight;
                }
                const std::uint64_t stream =
                    mix64(mix64(KEPT_STREAM ^ counts.stream) ^ static_cast<std::uint64_t>(o.global));
                std::uint64_t ray = 0;
                for (const Stratum& st : strata) {
                    const Real each = st.weight / (total * counts.l_d * counts.l_d);
                    for (int b = 0; b < counts.l_d; ++b) {
                        for (int a = 0; a < counts.l_d; ++a, ++ray) {
                            const Vec2 sq{
                                (ref.square % K + (a + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_U)) / counts.l_d) /
                                    K,
                                (ref.square / K + (b + keyed_uniform(stream, ray, 0, PURPOSE_SQUARE_V)) / counts.l_d) /
                                    K};
                            emit(lamp_detail::Seed{pc.face,
                                                   stratum_point(st, fan, stream, ray),
                                                   face_square_direction(frame, sq, false),
                                                   {each, each, each},
                                                   mix64(stream ^ ray)});
                        }
                    }
                }
            };
            // Keep successful departures until their shares are known.
            const auto depart = [&](lamp_detail::Follower& follower, std::size_t w, long long& issued) {
                const Origin& o = origins[w];
                const UnifiedCell& cell = carrier.cell(o.cell);
                const std::uint64_t stream =
                    mix64(mix64(0x4c4541564e47ULL ^ counts.stream) ^ static_cast<std::uint64_t>(o.global));
                const Unknown unknown{{SetKind::PRIVATE, o.set}, o.local};
                for (int i = 0; i < leaving_lines; ++i) {
                    const Vec2 u{keyed_uniform(stream, static_cast<std::uint64_t>(i), 0, PURPOSE_SQUARE_U),
                                 keyed_uniform(stream, static_cast<std::uint64_t>(i), 0, PURPOSE_SQUARE_V)};
                    const auto* calls = follower.walks;
                    const LeavingDraw d = calls && calls[o.cell].leaving
                                              ? calls[o.cell].leaving(unknown, i, leaving_lines, u)
                                              : cell.rays.leaving(unknown, i, leaving_lines, u);
                    issued += d.geometry_probes;
                    lamp_detail::ExitRecord rec;
                    if (follower.leaving_exit(o.cell, d, mix64(stream ^ static_cast<std::uint64_t>(i + 1)), &rec)) {
                        records[w].push_back(std::move(rec));
                    }
                }
                dropped[w] = follower.take_dropped();
                return book(w, follower, issued);
            };
            const auto share_departures = [&](int c, const std::vector<lamp_detail::ExitRecord>& pooled) {
                const std::vector<int> beam_key(pooled.size(), 0);
                const std::vector<Real> r_of =
                    lamp_detail::stage_shares(pooled, beam_key, counts.share, sub, &ops.spread, nullptr, 0);
                leaving_r[static_cast<std::size_t>(c)].assign(
                    static_cast<std::size_t>(scene.cell_entries[static_cast<std::size_t>(c)].out_count()),
                    counts.share == ShareSetting::ALL_RAYS ? Real(1.0) : Real(0.0));
                for (std::size_t i = 0; i < pooled.size(); ++i) {
                    leaving_r[static_cast<std::size_t>(c)][static_cast<std::size_t>(pooled[i].out_local)] = r_of[i];
                }
            };
            const std::vector<size_t>* stage_origins = nullptr;
            std::vector<char> gpu_done;
#ifdef _OPENMP
            int team_size = omp_get_max_threads();
#endif
#ifdef BOLT_KEPT_RESIDENT
            const auto native_cfg = kept_native::config();
            std::vector<int> native_src;
            if (survey.resident &&
                (pilot || (survey.prepared && survey.gpu.frontier) || (!survey.gpu.state && !survey.gpu.fast_state))) {
                const auto* tail = std::getenv("BOLT_KEPT_SWEEP_T3");
                if (survey.prepared && survey.gpu.frontier && tail && *tail == '1' && ledger) {
                    const auto* device = std::getenv("BOLT_KEPT_SWEEP_DEVICE_T3");
                    if (device && *device == '1' && survey.gpu.entry_measure)
                        survey.gpu.device_unknowns = n_unknowns;
                    else
                        survey.gpu.prepare_ledger(n_unknowns);
                }
                survey.replay.saved.resize(n_origins);
                const auto pack = seed_generator(carrier, scene, counts);
                if (survey.binding.valid() && !lamp_detail::split_walk_for(origins.size()))
                    survey.binding.get();
                const bool early = survey.binding.valid();
                if (early) {
                    kept_mark("public_prepare");
                    survey.gpu.prepare(carrier, scene, ops, origins, columns, pack, counts, survey.waves,
                                       &survey.binding);
                }
                if (auto then = std::move(after_kept_setup)) {
                    after_kept_setup = nullptr;
                    then();
                }
                kept_mark("private_source");
                if ((early || survey.prepared) && survey.gpu.pipeline) {
                    survey.gpu.collect_roots(origins, cell_first, output, leaving_r, carrier, scene, lines_total,
                                             answers_total, pilots);
                    for (auto& cell : survey.waves.cells)
                        cell.support.release_fragments();
                    kept_mark("upload");
                } else {
                    const auto* beam_flag = std::getenv("BOLT_KEPT4_BEAMS");
                    const bool batch = beam_flag && *beam_flag == '1' && counts.share == ShareSetting::NEEDED;
                    lamp_detail::SourceBatch beams;
                    if (batch)
                        beams.cells.resize(carrier.count());
                    std::atomic<long> fallback_cells{0}, fallback_records{0}, fallback_us{0}, batched_us{0};
                    const auto source_share = [&](int c, const std::vector<lamp_detail::ExitRecord>& pool) {
                        const auto t0 = std::chrono::steady_clock::now();
                        const auto us = [&] {
                            return long(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - t0)
                                            .count());
                        };
                        if (batch && sub[c] && beams.collect(c, pool, *sub[c], scene, ops.spread, leaving_r[c])) {
                            batched_us += us();
                            return;
                        }
                        share_departures(c, pool);
                        ++fallback_cells;
                        fallback_records += long(pool.size());
                        fallback_us += us();
                    };
                    if (native_cfg.enabled && native_cfg.stride > 1)
                        native_src = kept_native::select_origins(origins, scene, output.complete, native_cfg.stride);
                    survey.gpu.sources(
                        origins, cell_first, output, records, leaving_r, depart, source_share, batch,
                        [&] { beams.finish(leaving_r); },
                        [&] {
                            auto f = std::make_unique<lamp_detail::Follower>(carrier, scene, locators, channels, lc,
                                                                             nullptr, true);
                            f->enable_kept(false);
                            f->walks = survey.walks.data();
                            return f;
                        },
                        leaving_lines, lines_total, answers_total, pilots, carrier, scene, survey.waves, counts.stream);
                    std::printf(
                        "KEPT_SOURCE_SHARE fallback_cells=%ld fallback_records=%ld fallback_ms=%.3f batched_ms=%.3f\n",
                        fallback_cells.load(), fallback_records.load(), fallback_us.load() / 1e3,
                        batched_us.load() / 1e3);
                    kept_mark("upload");
                    if (early)
                        survey.gpu.finish_private(origins);
                    else
                        survey.gpu.prepare(carrier, scene, ops, origins, columns, pack, counts, survey.waves);
                }
            } else if (survey.resident) {
                survey.gpu.restore(output, leaving_r);
                survey.replay.restore(output, records);
            }
            const auto exit_scales = [&] {
                std::vector<Real> scale;
                for (size_t cell = 0; cell < leaving_r.size(); ++cell) {
                    if (leaving_r[cell].empty())
                        continue;
                    if (scale.empty())
                        scale.assign(scene.numbering.entry_count, 1);
                    for (size_t o = 0; o < leaving_r[cell].size(); ++o)
                        scale[scene.numbering.out_global[cell][o]] = 1 - leaving_r[cell][o];
                }
                return scale;
            };
            const auto* late = std::getenv("BOLT_KEPT_T3_LATE_PATCH");
            const bool late_patch = late && *late == '1' && !pilot && survey.resident && accept_device_relation &&
                                    on_target_ready && survey.gpu.column_start && survey.gpu.device_unknowns;
            std::vector<Real> base_scale;
            std::shared_ptr<const DeviceRelation> base_target;
            std::function<void()> publish_base;
            if (late_patch) {
                base_scale = exit_scales();
                publish_base = [&, arena = kept_arena, notify = on_target_ready] {
                    KeptArenaScope binding(arena);
                    resident::sweep::PublishInput base;
                    base.pilot = survey.gpu.pilot_hold.view();
                    base.final_pass = survey.gpu.final_hold.view();
                    base.d_all_origins = survey.gpu.dev_all_origins;
                    base.unknowns = scene.numbering.unknown_count;
                    base.entry_count = scene.numbering.entry_count;
                    base.column_start = survey.gpu.column_start;
                    base.column_entries = survey.gpu.column_entries;
                    base.column_count = survey.gpu.column_count;
                    base.exit_scale = &base_scale;
                    base.by_lines = &by_lines;
                    std::vector<int> excluded;
                    excluded.reserve(survey.gpu.staged.size());
                    for (size_t w : survey.gpu.staged)
                        excluded.push_back(origins[w].global);
                    base.excluded_sources = &excluded;
                    base_target = resident::sweep::publish_base_target(base, notify);
                };
            }
            long gpu_lines = 0, gpu_answers = 0;
            long long gpu_dispatches = 0;
            std::unique_ptr<std::promise<void>> status;
            bool publish_on_delivery = false;
            std::promise<void> delivery_complete;
            std::future<void> pending, ready, delivered;
            using PublishTask = std::packaged_task<resident::sweep::PublishOutput()>;
            // If the owner unwinds, break the handoff before joining the delivery worker.
            std::promise<PublishTask> final_publication;
            const auto join_delivery = [&] {
                if (delivered.valid())
                    delivered.get();
                else if (!publish_on_delivery && pending.valid())
                    pending.get();
            };
            const bool device_tail = survey.gpu.device_unknowns != 0;
            kept_mark("final_host_begin");
            if (survey.resident && (pilot || lamp_detail::split_requested() || *gpu_setting("BOLT_GPU_KEPT3") == '1')) {
                status = std::make_unique<std::promise<void>>();
                ready = status->get_future();
                int workers = 1;
#ifdef _OPENMP
                // Reserve a bounded part of the team for row delivery.
                // Otherwise two full OpenMP teams can spin at the join.
                workers = std::max(1, team_size / 3);
                if (team_size >= 2)
                    team_size -= workers;
#endif
                bool concurrent = false;
#ifdef _OPENMP
                concurrent = omp_get_max_threads() > 1;
#endif
                publish_on_delivery = late_patch && concurrent;
                std::future<PublishTask> publish_work;
                if (publish_on_delivery) {
                    workers = 1;
                    delivered = delivery_complete.get_future();
                    publish_work = final_publication.get_future();
                }
                kept_mark(pilot ? "pilot_device" : "final_device");
                auto submit = [&, workers, work = std::move(publish_work)]() mutable {
                    try {
                        survey.gpu.scatter(origins, columns, counts, output, pilot, gpu_done, gpu_lines, gpu_answers,
                                           gpu_dispatches, records, event_table, survey.replay, *status, workers,
                                           publish_base);
                    } catch (...) {
                        // Unblock the caller if submission failed before the
                        // retry bitmap was published. Later errors reach get().
                        try {
                            status->set_exception(std::current_exception());
                        } catch (const std::future_error&) {
                        }
                        if (work.valid())
                            delivery_complete.set_exception(std::current_exception());
                        throw;
                    }
                    if (work.valid()) {
                        delivery_complete.set_value();
                        work.get()();
                    }
                };
                if (!concurrent)
                    submit();
                else
                    pending = std::async(std::launch::async, std::move(submit));
                if (!device_tail) {
                    ready.get();
                    kept_mark(pilot ? "pilot_delivery" : "final_delivery");
                }
            }
#endif
            // One parallel region for the whole relation: each thread makes its follower once (its
            // buffers are three colours an unknown), the cells are taken one after another by all
            // threads, each cell's origins shared among them stage by stage, and the stage's shares are
            // made by one thread between two barriers.
            // The landing rule (5.2): where a stopped line lands one step on, and the fine content there.
            std::unique_ptr<Lander> landing;
            kept_mark("landing_begin");
            if (counts.share == ShareSetting::NEEDED) {
                bool any = false;
                for (const Real f : ops.fine) {
                    any = any || f > 0.0;
                }
                if (any) {
#ifdef BOLT_KEPT_RESIDENT
                    if (survey.gpu.column_start)
                        landing = std::make_unique<Lander>(carrier, scene, channels, locators);
                    else
#endif
                        landing = std::make_unique<Lander>(carrier, scene, channels);
                }
            }
            kept_mark("landing_end");
#ifdef BOLT_KEPT_RESIDENT
            if (ready.valid()) {
                ready.get();
                kept_mark(pilot ? "pilot_delivery" : "final_delivery");
            }
#endif
            kept_mark("host_retry_setup");
            const char* cells = fast_setting("BOLT_KEPT_CELLS");
            // Whole cells let one worker submit both frontiers without a
            // team-wide wait for each cell. Retain explicit scheduling overrides.
            // A handful of long sources can concentrate in a single cell.
            // Before the first beam barrier they are independent across cells.
            // Use a common work list, then pool in the original cell order.
            const bool residue = !gpu_done.empty();
            std::vector<double> retry_ms;
            if (residue && std::getenv("BOLT_KEPT3_PROFILE"))
                retry_ms.resize(n_origins);
            std::vector<std::size_t> retry;
#ifdef BOLT_KEPT_RESIDENT
            if (survey.gpu.sparse_tail) {
                retry = survey.gpu.retries;
                stage_origins = &survey.gpu.staged;
            } else
#endif
                if (residue) {
                for (std::size_t w = 0; w < n_origins; ++w)
                    if (!gpu_done[w] && (pilot || !complete[w]))
                        retry.push_back(w);
            }
            const bool by_cell = !residue && (cells ? cells[0] == '1' : survey.waves.device);
            const char* skip = fast_setting("BOLT_KEPT_PILOT_ROWLESS");
            const bool rowless = !cache_columns && pilot && !(lc.event_share > 0) && skip && *skip && *skip != '0';
            if (const char* v = std::getenv("BOLT_KEPT_PHASES"); v && *v == '1')
                std::printf("KEPT_PHASES pass=%s concurrent=%d rowless=%d\n", pilot ? "pilot" : "final", int(by_cell),
                            int(rowless));
            // Each worker can own a whole cell with private stage buffers. The
            // inner region then has one thread. Without this option the whole
            // team processes origins of each successive cell, as upstream.
            std::atomic<int> next{0};
            const auto host_start =
                survey.resident ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const auto run = [&](long& lines_total, long& answers_total, long long& dispatches, long long& pilots) {
                std::string error;
                std::vector<lamp_detail::ExitRecord> all;
                std::vector<std::size_t> first;
                std::vector<Real> r;
                bool stage_empty = false;
                int stage_number = 0;
                std::exception_ptr pool_failure;
                // Stopped and retried origins remain in their original order.
                // Keep the cell partition and per-stage pooling unchanged.
                const auto stage_index = [&](size_t i) { return stage_origins ? (*stage_origins)[i] : i; };
                const auto pool_records = [&](std::size_t begin, std::size_t end) {
                    all.clear();
                    first.assign(end - begin + 1, 0);
                    for (std::size_t i = begin; i < end; ++i) {
                        const size_t w = stage_index(i);
                        for (auto& x : records[w]) {
                            all.push_back(std::move(x));
                        }
                        std::vector<lamp_detail::ExitRecord>().swap(records[w]);
                        first[i + 1 - begin] = all.size();
                    }
                };
#pragma omp parallel if (!by_cell) num_threads(team_size) reduction(+ : lines_total, answers_total, dispatches, pilots)
                {
                    static const bool paged_pass = [] {
                        // The follower of a resident pass holds its three colours an unknown in pages, made when touched
                        // (BOLT_KEPT_PASS_SPARSE=0 for the dense buffers): dense, each thread of the team made and cleared 36
                        // bytes an unknown before it had anything to redo (reading_room: 275 ms for 320 origins).
                        const char* v = std::getenv("BOLT_KEPT_PASS_SPARSE");
                        return !v || *v != '0';
                    }();
                    lamp_detail::Follower follower(carrier, scene, locators, channels, lc, nullptr,
                                                   paged_pass && survey.resident);
                    follower.enable_kept(false);
                    follower.walks = survey.walks.empty() ? nullptr : survey.walks.data();
                    follower.set_event_shares(event_table);
                    follower.rows_unread(rowless);
                    follower.keep_survey_rows = cache_columns;
                    std::vector<lamp_detail::ExitRecord> local;
                    std::vector<lamp_detail::HomeExit> home;
                    std::vector<lamp_detail::Packet> first_packets;
                    follower.record_exits(&local);
                    std::optional<lamp_detail::SplitTile> tile;
#ifdef BOLT_KEPT_RESIDENT
                    if (!device_tail)
#endif
                        tile.emplace(survey.waves, carrier, channels);
                    const auto stage_bound = [&](size_t w) -> size_t {
                        if (!stage_origins)
                            return w;
                        return std::lower_bound(stage_origins->begin(), stage_origins->end(), w) -
                               stage_origins->begin();
                    };
                    // Cell -1 is the one cross-cell residue sweep. The
                    // following real cells need only their stopped beam stages.
                    for (int cell_index = residue   ? -1
                                          : by_cell ? next.fetch_add(1)
                                                    : 0;
                         cell_index < carrier.count(); cell_index = by_cell ? next.fetch_add(1) : cell_index + 1) {
                        const std::size_t first_origin =
                            cell_index < 0 ? 0 : cell_first[static_cast<std::size_t>(cell_index)];
                        const std::size_t last_origin =
                            cell_index < 0 ? n_origins : cell_first[static_cast<std::size_t>(cell_index) + 1];
                        if (first_origin == last_origin) {
                            continue;
                        }
#ifdef BOLT_KEPT_RESIDENT
                        if (survey.gpu.column_start && stage_origins && cell_index >= 0 &&
                            stage_bound(first_origin) == stage_bound(last_origin))
                            continue;
#endif
                        // Private origins follow IN origins. Pool in origin order, never
                        // in worker order; reuse the stage buffers for just this cell.
                        if (!survey.resident && origins[last_origin - 1].set >= 0) {
#pragma omp for schedule(dynamic, 1)
                            for (long wi = static_cast<long>(first_origin); wi < static_cast<long>(last_origin); ++wi) {
                                const auto w = static_cast<std::size_t>(wi);
                                if (origins[w].set < 0) {
                                    continue;
                                }
                                try {
                                    follower.path = nullptr;  // unscaled departures are not arrivals
                                    answers_total += depart(follower, w, pilots);
                                    lines_total += leaving_lines;
                                } catch (const std::exception& ex) {
#pragma omp critical(exit_relation_error)
                                    if (error.empty()) {
                                        error = ex.what();
                                    }
                                }
                            }
#pragma omp single
                            {
                                if (error.empty()) {
                                    try {
                                        pool_records(first_origin, last_origin);
                                        share_departures(cell_index, all);
                                    } catch (...) {
                                        // Do not throw through an OpenMP barrier or allocate a new error string.
                                        pool_failure = std::current_exception();
                                    }
                                }
                                stage_empty = pool_failure || !error.empty();
                            }
                            if (stage_empty) {
                                break;
                            }
                        }
                        // Stage 0: the builder's exits (the ray part of each carried on), or the lines of
                        // an in-entry of a cell the builder did not make.
                        const bool batched = !survey.resident && tile->enabled(cell_index) &&
                                             !columns[cell_index].empty() &&
                                             ops.parts[cell_index]->first_rays.has_value();
                        const long n = static_cast<long>(last_origin - first_origin);
                        const long tiles = residue   ? (cell_index < 0 ? long(retry.size()) : 0)
                                           : batched ? (n + 511) / 512
                                                     : n;
#pragma omp for schedule(dynamic, 1)
                        for (long block = 0; block < tiles; ++block) {
                            const size_t first_slot = residue ? retry[block] : first_origin + block;
                            const size_t slots = residue ? 1 : 1 + (n - block - 1) / tiles;
                            if (batched) {
                                try {
                                    tile->prepare(follower, cell_index, carrier.cell(cell_index), 0, slots, first_slot,
                                                  tiles, origins, columns[cell_index],
                                                  *ops.parts[cell_index]->first_rays, seeds, survey, pilot != nullptr,
                                                  lines_total, answers_total, dispatches);
                                } catch (const std::exception& ex) {
#pragma omp critical(exit_relation_error)
                                    if (error.empty())
                                        error = ex.what();
                                    continue;
                                }
                            }
                            for (size_t slot = 0; slot < slots; ++slot) {
                                const size_t w = first_slot + slot * tiles;
                                try {
                                    if ((!gpu_done.empty() && gpu_done[w]) || (cache_columns && !pilot && complete[w]))
                                        continue;
                                    const auto retry_start = retry_ms.empty() ? std::chrono::steady_clock::time_point{}
                                                                              : std::chrono::steady_clock::now();
                                    const Origin& o = origins[w];
                                    follower.path = paths ? &(*paths)[w] : nullptr;
                                    if (pilot != nullptr) {
                                        follower.record_events(&(*pilot)[w], o.global);
                                    }
                                    const BuiltFieldPart* built = ops.built[static_cast<std::size_t>(o.cell)].get();
#ifdef BOLT_KEPT_RESIDENT
                                    if (survey.resident && o.set >= 0) {
                                        for (const auto& rec : survey.gpu.exits(w)) {
                                            kept_of[w] = kept_of[w] + rec.p.weight;
                                            follower.follow_exit(rec, rec.p.weight);
                                        }
                                        dropped[w] = dropped[w] + follower.take_dropped();
                                    } else
#endif
                                        if (o.set >= 0) {
                                        // A private unknown's leaving lines: an event in its cell is dropped (the
                                        // table's private -> private part), a pass through out-entry o goes on as
                                        // a line with the share r_o of its weight (the rest is the scaled exit).
                                        const std::vector<Real>& r_out = leaving_r[static_cast<std::size_t>(o.cell)];
                                        const auto k = w - first_origin;
                                        for (std::size_t i = first[k]; i < first[k + 1]; ++i) {
                                            const auto& rec = all[i];
                                            const Real r = r_out.empty()
                                                               ? Real(0.0)
                                                               : r_out[static_cast<std::size_t>(rec.out_local)];
                                            if (!(r > 0.0)) {
                                                continue;
                                            }
                                            kept_of[w] = kept_of[w] + r * rec.p.weight;
                                            follower.follow_exit(rec, r * rec.p.weight);
                                        }
                                        dropped[w] = dropped[w] + follower.take_dropped();
                                    } else if (built) {
                                        const CellEntries& oe = scene.cell_entries[static_cast<std::size_t>(o.cell)];
                                        const int in_face =
                                            oe.pieces[static_cast<std::size_t>(
                                                          oe.in_ref[static_cast<std::size_t>(o.local)].piece)]
                                                .face;
                                        for (int k = built->exit_start[static_cast<std::size_t>(o.local)];
                                             k < built->exit_start[static_cast<std::size_t>(o.local) + 1]; ++k) {
                                            const BuiltExit& x = built->exits[static_cast<std::size_t>(k)];
                                            Real share = x.field_law ? ops.shares.at(o.cell, x.out, in_face)
                                                                     : ray_share(counts.share, false, nullptr, 0.0);
                                            if (x.field_law &&
                                                static_cast<std::size_t>(o.cell) < ops.exit_fine.size() &&
                                                !ops.exit_fine[static_cast<std::size_t>(o.cell)].empty()) {
                                                // The landing rule: the line goes on whole by the fine content of
                                                // the in-entry it lands on.
                                                const Real f = ops.exit_fine[static_cast<std::size_t>(o.cell)]
                                                                            [static_cast<std::size_t>(k)];
                                                share = f + (1.0 - f) * share;
                                            }
                                            const Colour ray = share * x.weight;
                                            if (!(share > 0.0)) {
                                                continue;
                                            }
                                            kept_of[w] = kept_of[w] + ray;
                                            lines_total += 1;
                                            follower.follow_exit(follower.built_exit(o.cell, x, in_face), ray);
                                        }
                                    } else {
                                        // The lines of the builder's measure through the cell, as kept_relation.
                                        const auto& exits = columns[static_cast<std::size_t>(o.cell)];
                                        home.clear();
                                        first_packets.clear();
                                        const auto cell_id = static_cast<std::size_t>(o.cell);
                                        const bool split = !exits.empty() && ops.parts[cell_id]->first_rays.has_value();
                                        follower.collect_home(exits.empty() ? nullptr : &home,
                                                              split ? &first_packets : nullptr);
                                        // A column with an explicit D and first_rays R whose D is empty and whose R is
                                        // zero in every channel sends no line: the cell's own response holds all of
                                        // what it does not pass on, so no continuation can start from it (that the
                                        // lines of a pilot hit no target is not a reason to drop them; this is).
                                        const Colour tail =
                                            split ? ops.parts[cell_id]->first_rays->at(o.local) : Colour{};
                                        const bool empty = split && exits[o.local].empty() && tail.x == 0 &&
                                                           tail.y == 0 && tail.z == 0;
                                        Colour sample{};
                                        if (batched) {
                                            auto& prefix = tile->at(slot);
                                            home.swap(prefix.pass);
                                            first_packets.swap(prefix.first);
                                            sample = prefix.through;
                                        } else if (!pilot && split && !survey.entries.empty() &&
                                                   survey.entries[o.global]) {
                                            if (follower.walks)
                                                ++survey.waves.reused;
                                            auto saved = std::move(survey.entries[o.global]);
                                            home.swap(saved->pass);
                                            first_packets.swap(saved->first);
                                            sample = saved->through;
                                        } else if (!empty) {
                                            seeds(o, [&](const lamp_detail::Seed& seed) {
                                                ++lines_total;
                                                follower.follow_enter(o.cell, seed.face, seed.st, seed.direction,
                                                                      seed.weight, seed.key);
                                            });
                                            sample = follower.take_kept_exit();
                                            if (pilot && split) {
                                                survey.save(o.global, home, first_packets, sample);
                                            }
                                        }
                                        kept_of[w] = sample;
                                        dropped[w] = follower.take_dropped();
                                        follower.collect_home(nullptr);
                                        if (!exits.empty()) {
                                            // Account for the home probes, not their independent estimates
                                            // of absorption: the cell operator owns all non-departures.
                                            const LampLedger probes = follower.take_ledger();
                                            dispatches += probes.dispatched;
                                            answers_total += probes.steps;
                                            const ExitColumn& column = exits.at(static_cast<std::size_t>(o.local));
                                            Colour mass{};
                                            for (const auto& [out, v] : column) {
                                                mass = mass + v;
                                                const Colour fallback{sample.x > 0 ? Real(0) : v.x,
                                                                      sample.y > 0 ? Real(0) : v.y,
                                                                      sample.z > 0 ? Real(0) : v.z};
                                                if (fallback.x != 0 || fallback.y != 0 || fallback.z != 0) {
                                                    rows[w].emplace_back(out, fallback);
                                                    if (counts.want_flight)
                                                        straight_out[w].emplace_back(out, fallback);
                                                }
                                            }
                                            kept_of[w] = mass;
                                            dropped[w] = Colour{1, 1, 1} - mass;
                                            for (const auto& rec : home) {
                                                const Colour v = rec.p.weight;
                                                const Colour fraction{sample.x > 0 ? v.x / sample.x : Real(0),
                                                                      sample.y > 0 ? v.y / sample.y : Real(0),
                                                                      sample.z > 0 ? v.z / sample.z : Real(0)};
                                                if (batched)
                                                    tile->resume_home(follower, rec, mass * fraction);
                                                else
                                                    follower.resume_home(rec, mass * fraction);
                                            }
                                            if (split) {
                                                const Colour rays = ops.parts[cell_id]->first_rays->at(
                                                    static_cast<std::size_t>(o.local));
                                                Colour initial{};
                                                for (const auto& child : first_packets) {
                                                    initial = initial + child.weight;
                                                }
                                                const Colour missing{initial.x > 0 ? Real(0) : rays.x,
                                                                     initial.y > 0 ? Real(0) : rays.y,
                                                                     initial.z > 0 ? Real(0) : rays.z};
                                                unresolved[w] = unresolved[w] + missing;
                                                // G begins at the split. Absorption beyond it is part of G's loss.
                                                kept_of[w] = mass + rays;
                                                dropped[w] = Colour{1, 1, 1} - kept_of[w];
                                                for (const auto& child : first_packets) {
                                                    const Colour v = child.weight;
                                                    const Colour fraction{initial.x > 0 ? v.x / initial.x : Real(0),
                                                                          initial.y > 0 ? v.y / initial.y : Real(0),
                                                                          initial.z > 0 ? v.z / initial.z : Real(0)};
                                                    if (batched)
                                                        tile->resume(follower, o.cell, carrier.cell(o.cell), child);
                                                    else
                                                        follower.resume_first(child, rays * fraction);
                                                }
                                            }
                                        }
                                    }
                                    answers_total += book(w, follower, dispatches);
                                    if (cache_columns && pilot)
                                        complete[w] = (survey.resident || o.set < 0) && local.empty();
#ifdef BOLT_KEPT_RESIDENT
                                    if (survey.resident && pilot)
                                        survey.replay.save(w, output, local, (*pilot)[w].size());
#endif
                                    if (!retry_ms.empty())
                                        retry_ms[w] = std::chrono::duration<double, std::milli>(
                                                          std::chrono::steady_clock::now() - retry_start)
                                                          .count();
                                    records[w] = std::move(local);
                                    local.clear();
                                } catch (const std::exception& ex) {
#pragma omp critical(exit_relation_error)
                                    if (error.empty()) {
                                        error = ex.what();
                                    }
                                }
                            }
                            if (batched) {
                                try {
                                    tile->finish(follower);
                                } catch (const std::exception& ex) {
#pragma omp critical(exit_relation_error)
                                    if (error.empty())
                                        error = ex.what();
                                }
                            }
                        }
                        if (cell_index < 0) {
#ifdef BOLT_KEPT_RESIDENT
                            // CPU retries only touched unsuccessful origins. All
                            // row payloads must be visible before ordered pooling.
#pragma omp single
                            {
                                try {
                                    join_delivery();
                                } catch (...) {
                                    pool_failure = std::current_exception();
                                }
                            }
                            if (pool_failure)
                                break;
#endif
                            continue;
                        }
                        const size_t begin = stage_bound(first_origin), end = stage_bound(last_origin);
                        if (begin == end)
                            continue;
                        // The stages: every stopped line of the cell is shared by ray_share (the beam: the
                        // cell's lines of the stage in an out-entry); the field part lands in G's row of its
                        // origin, the ray part goes on.
                        for (;;) {
#pragma omp single
                            {
                                stage_number += 1;
                                const bool shared_beams = counts.share == ShareSetting::NEEDED;
                                if (!shared_beams) {
                                    // The share is one number: each origin follows its own records, nothing
                                    // is gathered.
                                    stage_empty = !error.empty();
                                    if (!stage_empty) {
                                        stage_empty = true;
                                        for (std::size_t w = first_origin; w < last_origin && stage_empty; ++w) {
                                            stage_empty = records[w].empty();
                                        }
                                    }
                                } else {
                                    try {
                                        pool_records(begin, end);
                                        stage_empty = all.empty() || !error.empty();
                                        if (!stage_empty) {
                                            const std::vector<int> key(all.size(), 0);
                                            r = lamp_detail::stage_shares(all, key, counts.share, sub, &ops.spread,
                                                                          nullptr, stage_number);
                                        }
                                    } catch (...) {
                                        pool_failure = std::current_exception();
                                        stage_empty = true;
                                    }
                                }
                            }
                            if (stage_empty) {
                                break;
                            }
#pragma omp for schedule(dynamic, 1)
                            for (long wi = static_cast<long>(begin); wi < static_cast<long>(end); ++wi) {
                                const std::size_t w = stage_index(wi);
                                const bool shared_beams = counts.share == ShareSetting::NEEDED;
                                std::vector<lamp_detail::ExitRecord> own;
                                if (!shared_beams) {
                                    own = std::move(records[w]);
                                    records[w].clear();
                                }
                                const std::size_t from = shared_beams ? first[wi - begin] : 0;
                                const std::size_t to = shared_beams ? first[wi - begin + 1] : own.size();
                                if (from == to) {
                                    continue;
                                }
                                try {
                                    follower.path = paths ? &(*paths)[w] : nullptr;
                                    if (pilot != nullptr) {
                                        follower.record_events(&(*pilot)[w], origins[w].global);
                                    }
                                    const Real constant = ray_share(counts.share, true, nullptr, 0.0);
                                    for (std::size_t i = from; i < to; ++i) {
                                        const lamp_detail::ExitRecord& rec = shared_beams ? all[i] : own[i];
                                        Real share = shared_beams ? r[i] : constant;
                                        if (landing && scene.table.can_continue(rec.out)) {
                                            ++dispatches;  // independent next-cell probe, not the subsequent
                                                           // follow_exit
                                            const int in = landing->in_entry(rec.p.cell, rec.face, rec.st, rec.p.point,
                                                                             rec.p.direction, rec.p.key);
                                            if (in >= 0) {
                                                const Real f = ops.fine[static_cast<std::size_t>(in)];
                                                share = f + (1.0 - f) * share;
                                            }
                                        }
                                        const Colour weight = rec.p.weight;
                                        if (share < 1.0) {
                                            rows[w].push_back({rec.out, (1.0 - share) * weight});
                                            if (counts.want_flight && rec.p.before_response()) {
                                                straight_out[w].emplace_back(rec.out, (1 - share) * weight);
                                            }
                                        }
                                        if (share > 0.0) {
                                            lines_total += 1;
                                            follower.follow_exit(rec, share * weight);
                                        }
                                    }
                                    answers_total += book(w, follower, dispatches);
                                    records[w] = std::move(local);
                                    local.clear();
                                } catch (const std::exception& ex) {
#pragma omp critical(exit_relation_error)
                                    if (error.empty()) {
                                        error = ex.what();
                                    }
                                }
                            }
                        }
                        if (pool_failure) {
                            break;
                        }
                        // The stage counter restarts with the next cell (one thread, between barriers).
#pragma omp single
                        stage_number = 0;
                    }
#ifdef BOLT_CUDA_KEPT
                    survey.waves.channels += follower.geometry_steps;
#endif
                }
                if (pool_failure) {
                    std::rethrow_exception(pool_failure);
                }
                if (!error.empty()) {
                    throw std::invalid_argument(error);
                }
            };
            host_trace::Span retry_span("host_retry_and_continuations");
            if (by_cell) {
                std::exception_ptr failure;
#pragma omp parallel reduction(+ : lines_total, answers_total, dispatches, pilots)
                {
                    try {
                        run(lines_total, answers_total, dispatches, pilots);
                    } catch (...) {
#pragma omp critical(kept_cell_error)
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
                if (failure)
                    std::rethrow_exception(failure);
            } else {
                run(lines_total, answers_total, dispatches, pilots);
            }
            retry_span.finish();
            kept_mark("host_run_end");
#ifdef BOLT_KEPT_RESIDENT
            join_delivery();
            kept_mark("join_end");
            lines_total += gpu_lines;
            answers_total += gpu_answers;
            dispatches += gpu_dispatches;
            if (!retry_ms.empty()) {
                constexpr const char* labels[]{"done",      "unsupported", "piece",   "law",       "channel",
                                               "draw",      "wide",        "space",   "shared",    "glass_shape",
                                               "no_law",    "glass_split", "lattice", "wide_trig", "volume",
                                               "seed_trig", "event_limit", "fog",     "tail"};
                static_assert(std::size(labels) == resident::Reasons);
                double times[resident::Reasons]{}, longest[resident::Reasons]{};
                int tally[resident::Reasons]{};
                for (auto w : retry) {
                    int c = survey.gpu.causes[w];
                    ++tally[c];
                    times[c] += retry_ms[w];
                    longest[c] = std::max(longest[c], retry_ms[w]);
                }
                for (int c = 0; c < resident::Reasons; ++c)
                    if (tally[c])
                        std::printf("GPU_KEPT3 pass=%s retry=%s n=%d thread_ms=%.3f longest_ms=%.3f\n",
                                    pilot ? "pilot" : "final", labels[c], tally[c], times[c], longest[c]);
            }
#endif
            if (survey.resident)
                std::printf(
                    "GPU_KEPT3 pass=%s host_ms=%.3f\n", pilot ? "pilot" : "final",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_start).count());
            if (pilot) {
                // The survey is consumed for its event records and its counts only: no matrix is
                // made from it and it publishes no ledger.
                EntryRelation probe;
                probe.made.lines = lines_total;
                probe.made.answers = probe.made.segments = answers_total;
                probe.made.dispatched = dispatches + pilots;
                return probe;
            }
#ifdef BOLT_KEPT_RESIDENT
            if (survey.resident) {
                kept_mark("publication");
                if (native_cfg.enabled) {
                    if (native_cfg.prune_tau > Real(0))
                        kept_native::prune_rows(output, native_cfg.prune_tau);
                    if (!native_src.empty())
                        kept_native::fill_subsampled(native_src, output);
                }
                const RelationMaking made{lines_total, answers_total, answers_total, dispatches + pilots, pilots};
                // Direct device publication owns segments omitted from host
                // columns and must take precedence over the host-packed path.
                const char* dev_pub_env = std::getenv("BOLT_KEPT_DEVICE_PUBLISH");
                const char* sw_env = std::getenv("BOLT_KEPT_SWEEP");
                if (((dev_pub_env && *dev_pub_env == '1') || (sw_env && *sw_env == '1')) && accept_device_relation &&
                    survey.gpu.dev_all_origins) {
                    using Clock = std::chrono::steady_clock;
                    const auto pub_t0 = Clock::now();
                    host_trace::Span host_span("select_exceptions_and_record_ledger");
                    const auto& num = scene.numbering;
                    const int n = num.unknown_count;
                    const auto& resolved = survey.gpu.dev_resolved;
                    const auto& touched = survey.gpu.dev_touched;
                    // Separate full host patches (dev_resolved == 0) from tiny additive Row deltas (dev_resolved == 2).
                    std::vector<size_t> patch_w, add_w;
                    patch_w.reserve(1024);
                    add_w.reserve(16384);
                    const auto& exceptions = survey.gpu.patches;
                    const bool sparse = survey.gpu.sparse_tail;
                    if (survey.gpu.column_start) {
                        patch_w = survey.gpu.staged;
                        if (counts.want_flight)
                            add_w = exceptions;
                    } else {
                        for (size_t i = 0; i < (sparse ? exceptions.size() : origins.size()); ++i) {
                            const size_t w = sparse ? exceptions[i] : i;
                            if (sparse)
                                survey.gpu.record_ledger(output, w, origins[w].global);
                            const char res = w < resolved.size() ? resolved[w] : 0;
                            if (res == 1)
                                continue;
                            if (res == 2) {
                                if (!output.rows[w].empty() || (counts.want_flight && !output.straight_out[w].empty()))
                                    add_w.push_back(w);
                                continue;
                            }
                            const bool has_data = !output.rows[w].empty() || !output.crossings[w].empty() ||
                                                  !output.incidents[w].empty() ||
                                                  (counts.want_flight &&
                                                   (!output.straight[w].empty() || !output.straight_out[w].empty())) ||
                                                  output.kept[w].x != 0 || output.kept[w].y != 0 ||
                                                  output.kept[w].z != 0 || (w < touched.size() && touched[w]);
                            if (has_data || survey.gpu.device_unknowns)
                                patch_w.push_back(w);
                        }
                    }
                    if (std::getenv("BOLT_KEPT_SWEEP_LOG"))
                        std::printf("T3_TAIL sparse=%d retry=%zu staged=%zu candidates=%zu full=%zu add=%zu\n",
                                    int(sparse), retry.size(), survey.gpu.staged.size(),
                                    survey.gpu.column_start ? patch_w.size() + add_w.size()
                                    : sparse                ? exceptions.size()
                                                            : origins.size(),
                                    patch_w.size(), add_w.size());
                    host_span.next("sort_full_patches_and_count_entries");
                    const size_t P = patch_w.size();
                    resident::sweep::HostPatchInput patches;
                    std::vector<RelationValue> host_straight_out;
                    if (survey.gpu.column_start) {
                        patches.raw_start.push_back(0);
                        for (const size_t w : patch_w) {
                            const int g = origins[w].global;
                            patches.unknowns.push_back(g);
                            patches.kept.push_back(output.kept[w]);
                            patches.ledger.push_back({output.dropped[w], output.absorbed[w], output.cut[w],
                                                      output.unresolved[w], output.sink[w], output.lost[w],
                                                      output.laid[w]});
                            auto append = [&](auto& row, unsigned group, int min_target) {
                                for (const auto& [target, weight] : row)
                                    if (target >= min_target)
                                        patches.raw_entries.push_back({(group << 30) | unsigned(target), weight});
                            };
                            append(output.rows[w], resident::Row, 0);
                            append(output.crossings[w], resident::Crossing, 0);
                            append(output.incidents[w], resident::Incident, num.entry_count);
                            if (counts.want_flight) {
                                append(output.straight[w], resident::Straight, 0);
                                auto& straight = output.straight_out[w];
                                gather(straight);
                                for (const auto& [target, weight] : straight)
                                    host_straight_out.push_back({g, target, weight});
                            }
                            patches.raw_start.push_back(int(patches.raw_entries.size()));
                        }
                    } else {
                        patches.unknowns.resize(P);
                        patches.kept.resize(P);
                        if (survey.gpu.device_unknowns)
                            patches.ledger.resize(P);
                        patches.row_start.assign(P + 1, 0);
                        patches.cross_start.assign(P + 1, 0);
                        patches.inc_start.assign(P + 1, 0);
                        if (counts.want_flight)
                            patches.straight_start.assign(P + 1, 0);
                        std::vector<int> sout_start(counts.want_flight ? P + 1 : 0, 0);
#pragma omp parallel for schedule(dynamic, 64) if (P > 256)
                        for (long idx = 0; idx < long(P); ++idx) {
                            const size_t w = patch_w[idx];
                            gather(output.rows[w]);
                            gather(output.crossings[w]);
                            gather(output.incidents[w]);
                            if (counts.want_flight) {
                                gather(output.straight[w]);
                                gather(output.straight_out[w]);
                            }
                            patches.unknowns[idx] = origins[w].global;
                            patches.kept[idx] = output.kept[w];
                            if (survey.gpu.device_unknowns)
                                patches.ledger[idx] = {output.dropped[w],    output.absorbed[w], output.cut[w],
                                                       output.unresolved[w], output.sink[w],     output.lost[w],
                                                       output.laid[w]};
                            patches.row_start[idx + 1] = int(output.rows[w].size());
                            patches.cross_start[idx + 1] = int(output.crossings[w].size());
                            int inc_n = 0;
                            for (const auto& [t, val] : output.incidents[w])
                                if (t >= num.entry_count)
                                    ++inc_n;
                            patches.inc_start[idx + 1] = inc_n;
                            if (counts.want_flight) {
                                patches.straight_start[idx + 1] = int(output.straight[w].size());
                                sout_start[idx + 1] = int(output.straight_out[w].size());
                            }
                        }
                        std::partial_sum(patches.row_start.begin(), patches.row_start.end(), patches.row_start.begin());
                        std::partial_sum(patches.cross_start.begin(), patches.cross_start.end(),
                                         patches.cross_start.begin());
                        std::partial_sum(patches.inc_start.begin(), patches.inc_start.end(), patches.inc_start.begin());
                        host_span.next("grow_and_fill_full_patch_vectors");
                        patches.row_entries.resize(patches.row_start.back());
                        patches.cross_entries.resize(patches.cross_start.back());
                        patches.inc_entries.resize(patches.inc_start.back());
                        if (counts.want_flight) {
                            std::partial_sum(patches.straight_start.begin(), patches.straight_start.end(),
                                             patches.straight_start.begin());
                            std::partial_sum(sout_start.begin(), sout_start.end(), sout_start.begin());
                            patches.straight_entries.resize(patches.straight_start.back());
                            host_straight_out.resize(sout_start.back());
                        }
#pragma omp parallel for schedule(dynamic, 64) if (P > 256)
                        for (long idx = 0; idx < long(P); ++idx) {
                            const size_t w = patch_w[idx];
                            const int g = patches.unknowns[idx];
                            int k = patches.row_start[idx];
                            for (const auto& [t, val] : output.rows[w])
                                patches.row_entries[k++] = {unsigned(t), val};
                            k = patches.cross_start[idx];
                            for (const auto& [t, val] : output.crossings[w])
                                patches.cross_entries[k++] = {unsigned(t), val};
                            k = patches.inc_start[idx];
                            for (const auto& [t, val] : output.incidents[w])
                                if (t >= num.entry_count)
                                    patches.inc_entries[k++] = {unsigned(t), val};
                            if (counts.want_flight) {
                                k = patches.straight_start[idx];
                                for (const auto& [t, val] : output.straight[w])
                                    patches.straight_entries[k++] = {unsigned(t), val};
                                k = sout_start[idx];
                                for (const auto& [t, val] : output.straight_out[w])
                                    host_straight_out[k++] = {g, t, val};
                            }
                        }
                    }
                    host_span.next("sort_and_pack_additive_patches");
                    // Pack tiny additive Row deltas (1-3 entries per missing-channel origin) + their straight_out.
                    resident::sweep::AdditiveRowPatch add_patch;
                    if (!add_w.empty()) {
                        const size_t A = add_w.size();
                        add_patch.unknowns.resize(A);
                        add_patch.row_start.assign(A + 1, 0);
                        std::vector<int> asout_start(counts.want_flight ? A + 1 : 0, 0);
#pragma omp parallel for schedule(static) if (A > 256)
                        for (long idx = 0; idx < long(A); ++idx) {
                            const size_t w = add_w[idx];
                            gather(output.rows[w]);
                            if (counts.want_flight)
                                gather(output.straight_out[w]);
                            add_patch.unknowns[idx] = origins[w].global;
                            add_patch.row_start[idx + 1] = int(output.rows[w].size());
                            if (counts.want_flight)
                                asout_start[idx + 1] = int(output.straight_out[w].size());
                        }
                        std::partial_sum(add_patch.row_start.begin(), add_patch.row_start.end(),
                                         add_patch.row_start.begin());
                        add_patch.row_entries.resize(add_patch.row_start.back());
                        const size_t base_sout = host_straight_out.size();
                        if (counts.want_flight) {
                            std::partial_sum(asout_start.begin(), asout_start.end(), asout_start.begin());
                            host_straight_out.resize(base_sout + asout_start.back());
                        }
#pragma omp parallel for schedule(static) if (A > 256)
                        for (long idx = 0; idx < long(A); ++idx) {
                            const size_t w = add_w[idx];
                            const int g = add_patch.unknowns[idx];
                            int k = add_patch.row_start[idx];
                            for (const auto& [t, val] : output.rows[w])
                                add_patch.row_entries[k++] = {unsigned(t), val};
                            if (counts.want_flight) {
                                k = asout_start[idx];
                                for (const auto& [t, val] : output.straight_out[w])
                                    host_straight_out[base_sout + k++] = {g, t, val};
                            }
                        }
                    }
                    host_span.next("prepare_publication_inputs");
                    auto& incoming = survey.incoming;
                    if (!survey.gpu.incoming_entries && incoming.empty()) {
                        incoming.resize(n);
                        for (const auto& cell : num.in_global)
                            for (int g : cell)
                                incoming[g] = 1;
                    }
                    resident::sweep::PublishInput pin;
                    pin.pilot = survey.gpu.pilot_hold.view();
                    pin.final_pass = survey.gpu.final_hold.view();
                    pin.d_all_origins = survey.gpu.dev_all_origins;
                    pin.h_incoming = &incoming;
                    pin.host_patches = patches.unknowns.empty() ? nullptr : &patches;
                    pin.additive_rows = add_patch.unknowns.empty() ? nullptr : &add_patch;
                    pin.unknowns = n;
                    pin.entry_count = num.entry_count;
                    pin.want_flight = counts.want_flight;
                    pin.want_landed = (ledger != nullptr);
                    pin.download = survey.publication_download.get();
                    pin.entry_measure = survey.gpu.device_unknowns ? survey.gpu.entry_measure : nullptr;
                    if (pin.entry_measure) {
                        pin.d_incoming = survey.gpu.incoming_entries;
                        pin.column_start = survey.gpu.column_start;
                        pin.column_entries = survey.gpu.column_entries;
                    }

                    EntryRelation r;
                    pin.base_target = base_target.get();
                    r.exit_scale = base_target ? std::move(base_scale) : exit_scales();
                    if (survey.gpu.device_unknowns && on_target_ready) {
                        pin.exit_scale = &r.exit_scale;
                        pin.by_lines = &by_lines;
                    }

                    std::future<void> release_sources;
                    const char* overlap = std::getenv("BOLT_KEPT4_OVERLAP");
                    if (sparse)
                        survey.retired_records = std::move(records);
                    else if (overlap && *overlap == '1')
                        release_sources = std::async(std::launch::async, [exits = std::move(survey.gpu.leave),
                                                                          records = std::move(records)]() mutable {
                            exits.clear();
                            records.clear();
                        });

                    host_span.next("cuda_publication");
                    kept_mark("publish_begin");
                    auto pub = [&] {
                        if (!publish_on_delivery)
                            return resident::sweep::publish_device(pin, on_target_ready);
                        PublishTask publish([&pin, arena = kept_arena, notify = on_target_ready] {
                            KeptArenaScope binding(arena);
                            return resident::sweep::publish_device(pin, notify);
                        });
                        auto result = publish.get_future();
                        final_publication.set_value(std::move(publish));
                        pending.get();
                        return result.get();
                    }();
                    kept_mark("publish_end");
                    if (release_sources.valid())
                        release_sources.get();

                    host_span.next("materialize_host_relation");
                    r.entries = num.entry_count;
                    r.unknowns = n;
                    r.made = made;
                    r.by_lines = by_lines;
                    r.tagged = counts.want_flight;
                    r.device_g = std::move(pub.device_g);
                    r.device_crossings = std::move(pub.device_crossings);
                    r.device_incidents = std::move(pub.device_incidents);
                    r.row_start = std::move(pub.row_start);
                    r.col_start = std::move(pub.col_start);
                    r.cross_start = std::move(pub.cross_start);
                    r.inc_start = std::move(pub.inc_start);
                    r.kept = std::move(pub.kept);
                    r.lost = std::move(pub.lost);
                    r.straight_inc = std::move(pub.straight_inc);
                    r.registration.owner = std::move(pub.registration);
                    r.straight_out = std::move(host_straight_out);
                    host_span.next("materialize_host_ledger");
                    if (ledger && survey.gpu.device_unknowns) {
                        *ledger = {};
                        ledger->reduced = true;
                        ledger->totals = pub.totals;
                        ledger->lines = made.lines;
                        ledger->answers = made.answers;
                    } else if (ledger && sparse) {
                        *ledger = std::move(survey.gpu.staged_ledger);
                        ledger->lines = made.lines;
                        ledger->answers = made.answers;
                        ledger->landed = std::move(pub.landed);
                    } else if (ledger) {
                        *ledger = {};
                        ledger->lines = made.lines;
                        ledger->answers = made.answers;
                        ledger->emitted.resize(n);
                        ledger->dropped.resize(n);
                        ledger->absorbed.resize(n);
                        ledger->cut.resize(n);
                        ledger->unresolved.resize(n);
                        ledger->sink.resize(n);
                        ledger->lost.resize(n);
                        ledger->laid_in.resize(n);
                        ledger->landed = std::move(pub.landed);
                        for (size_t w = 0; w < origins.size(); ++w) {
                            const int g = origins[w].global;
                            ledger->emitted[g] = output.kept[w] + output.dropped[w];
                            ledger->dropped[g] = output.dropped[w];
                            ledger->absorbed[g] = output.absorbed[w];
                            ledger->cut[g] = output.cut[w];
                            ledger->unresolved[g] = output.unresolved[w];
                            ledger->sink[g] = output.sink[w];
                            ledger->lost[g] = output.lost[w];
                            ledger->laid_in[g] = output.laid[w];
                        }
                    }
                    if (ledger && !ledger->reduced) {
                        if (pub.ledger_kept.empty())
                            ledger->kept = r.kept;
                        else
                            ledger->kept = std::move(pub.ledger_kept);
                    }
                    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - pub_t0).count();
                    std::printf(
                        "KEPT_DEVICE_PUBLISH patch_origins=%zu g_nnz=%d cross_nnz=%d inc_nnz=%d straight_nnz=%d "
                        "resolve_ms=%.3f csr_ms=%.3f account_ms=%.3f copy_ms=%.3f total_ms=%.3f\n",
                        patches.unknowns.size(), pub.g_nnz, pub.cross_nnz, pub.inc_nnz, pub.straight_nnz,
                        pub.resolve_ms, pub.csr_ms, pub.account_ms, pub.copy_ms, total_ms);
                    return r;
                }
                const char* native = std::getenv("BOLT_KEPT_NATIVE_GPU_PUB");
                if (native && *native == '1' && survey.gpu.publication.segments.empty())
                    return kept_native::publish_gpu(scene, origins, output, by_lines, made, ledger, counts.want_flight,
                                                    leaving_r, gather);
                std::future<void> release_sources;
                const char* overlap = std::getenv("BOLT_KEPT4_OVERLAP");
                if (overlap && *overlap == '1')
                    release_sources = std::async(std::launch::async, [exits = std::move(survey.gpu.leave),
                                                                      records = std::move(records)]() mutable {
                        exits.clear();
                        records.clear();
                    });
                auto relation = lamp_detail::publish(scene, origins, output, by_lines, made, ledger, counts.want_flight,
                                                     leaving_r, gather, survey.gpu.publication);
                if (release_sources.valid())
                    release_sources.get();
                return relation;
            }
#endif
            std::vector<RelationValue> values, incident_values;
            std::vector<Colour> kept(n_unknowns), lost(n_unknowns);
            KeptLedger local;
            local.emitted.assign(n_unknowns, Colour{});
            local.dropped = local.absorbed = local.cut = local.unresolved = local.sink = local.lost = local.landed =
                local.laid_in = local.kept = local.emitted;
            EntryRelation made_rel;
            std::vector<int> cross_start(n_unknowns + 1, 0), cross_entry;
            std::vector<Colour> cross_weight;
            {
                std::vector<std::size_t> order(n_origins);
                for (std::size_t w = 0; w < n_origins; ++w) {
                    order[w] = w;
                }
                std::sort(order.begin(), order.end(),
                          [&](std::size_t a, std::size_t b) { return origins[a].global < origins[b].global; });
                for (const std::size_t w : order) {
                    gather(rows[w]);
                    gather(crossings[w]);
                    gather(incidents[w]);
                }
                std::size_t next = 0;
                for (std::size_t g = 0; g < n_unknowns; ++g) {
                    cross_start[g] = static_cast<int>(cross_entry.size());
                    while (next < order.size() && static_cast<std::size_t>(origins[order[next]].global) == g) {
                        const std::size_t w = order[next++];
                        Colour landed{}, returned_in{};
                        for (const auto& [target, v] : rows[w]) {
                            values.push_back({static_cast<int>(g), target, v});
                            if (target < num.entry_count && scene.faces.entry_side(target) == SIDE_IN) {
                                returned_in = returned_in + v;
                            } else {
                                landed = landed + v;
                            }
                        }
                        for (const auto& [entry, v] : crossings[w]) {
                            cross_entry.push_back(entry);
                            cross_weight.push_back(v);
                        }
                        for (const auto& [out, v] : incidents[w]) {
                            if (out >= num.entry_count) {
                                incident_values.push_back({static_cast<int>(g), out, v});
                            }
                        }
                        kept[g] = kept_of[w];
                        lost[g] = kept_of[w] - (landed + returned_in);
                        local.emitted[g] = kept_of[w] + dropped[w];
                        local.dropped[g] = dropped[w];
                        local.absorbed[g] = absorbed[w];
                        local.cut[g] = cut[w];
                        local.unresolved[g] = unresolved[w];
                        local.sink[g] = sink[w];
                        local.lost[g] = lost_walk[w];
                        local.laid_in[g] = laid[w];
                        local.landed[g] = landed;
                        local.kept[g] = kept_of[w];
                    }
                }
                cross_start[n_unknowns] = static_cast<int>(cross_entry.size());
            }
            RelationMaking made;
            made.dispatched = dispatches;
            made.lines = lines_total;
            made.segments = answers_total;
            made.answers = answers_total;
            local.lines = lines_total;
            local.answers = answers_total;
            if (ledger) {
                *ledger = std::move(local);
            }
            made.pilot_dispatches = pilots;
            made.dispatched += pilots;
            EntryRelation relation = make_relation(num.entry_count, num.unknown_count, values, std::move(kept),
                                                   std::move(lost), by_lines, made, incident_values);
            relation.tagged = counts.want_flight;
            for (size_t w = 0; w < n_origins; w++) {
                gather(straight[w]);
                gather(straight_out[w]);
                for (auto [j, v] : straight[w])
                    relation.straight_inc.push_back({origins[w].global, j, v});
                for (auto [j, v] : straight_out[w])
                    relation.straight_out.push_back({origins[w].global, j, v});
            }
            relation.paths = std::move(paths);
            relation.cross_start = std::move(cross_start);
            relation.cross_entry = std::move(cross_entry);
            relation.cross_weight = std::move(cross_weight);
            // The shares of the expressed cells' exits (B4): the field keeps (1 - r_o) of a chosen cell's
            // private -> out-entry values; the relation is the one place that holds the factor.
            bool any_leaving = false;
            for (const std::vector<Real>& v : leaving_r) {
                any_leaving = any_leaving || !v.empty();
            }
            if (any_leaving) {
                relation.exit_scale.assign(n_entries, 1.0);
                for (std::size_t c = 0; c < leaving_r.size(); ++c) {
                    for (std::size_t o = 0; o < leaving_r[c].size(); ++o) {
                        relation.exit_scale[static_cast<std::size_t>(num.out_global[c][o])] = 1.0 - leaving_r[c][o];
                    }
                }
            }
            return relation;
        }

    }  // namespace

    namespace {
        // BOLT_KEPT_HASH=1: a digest of the relation's every stored number (FNV-1a over the bytes), to
        // tell two runs' G apart bit for bit.
        template <typename T> void hash_into(std::uint64_t& h, const std::vector<T>& v) {
            const auto* b = reinterpret_cast<const unsigned char*>(v.data());
            for (std::size_t i = 0; i < v.size() * sizeof(T); ++i) {
                h = (h ^ b[i]) * 1099511628211ULL;
            }
            h = (h ^ v.size()) * 1099511628211ULL;
        }

        void print_relation_hash(const EntryRelation& g) {
            const char* on = std::getenv("BOLT_KEPT_HASH");
            if (on == nullptr || on[0] == '\0' || on[0] == '0') {
                return;
            }
            std::uint64_t h = 1469598103934665603ULL;
            hash_into(h, g.row_start);
            hash_into(h, g.row_out);
            hash_into(h, g.row_weight);
            hash_into(h, g.col_start);
            hash_into(h, g.col_in);
            hash_into(h, g.col_weight);
            hash_into(h, g.kept);
            hash_into(h, g.lost);
            hash_into(h, g.exit_scale);
            hash_into(h, g.cross_start);
            hash_into(h, g.cross_entry);
            hash_into(h, g.cross_weight);
            hash_into(h, g.inc_start);
            hash_into(h, g.inc_in);
            hash_into(h, g.inc_weight);
            hash_into(h, g.straight_inc);
            hash_into(h, g.straight_out);
            std::printf("KEPT_HASH G=%016llx values=%zu dispatched=%lld\n", static_cast<unsigned long long>(h),
                        g.row_out.size(), static_cast<long long>(g.made.dispatched));
            std::fflush(stdout);
        }

    }  // namespace

#ifdef BOLT_KEPT_RESIDENT
#include "loop_layout.inc"
    struct resident::SceneTables {
        LoopLayout loop;
        std::shared_ptr<SceneImage> image;
        std::shared_ptr<KeptArena> scratch;
        KeptSurvey survey;
    };
    const resident::LoopLayout* resident::loop_layout(const SceneTables& scene) {
        return scene.loop.device_f_logical ? &scene.loop : nullptr;
    }
    struct resident::SceneEarly {
        std::future<void> done;
        std::vector<std::unique_ptr<SubCells>> grids;
        lamp_detail::WaveTables waves;
        double ms = 0;
        ~SceneEarly() {
            if (done.valid())
                done.wait();
        }
    };
    std::shared_ptr<resident::SceneEarly> resident::prepare_scene_early(const Carrier& carrier,
                                                                        const AssembledScene& scene, int device) {
        auto early = std::make_shared<SceneEarly>();
        early->done = std::async(std::launch::async, [e = early.get(), &carrier, &scene, device] {
            const auto begin = std::chrono::steady_clock::now();
            select_device(device);
            e->grids = lamp_detail::make_sub_cells(carrier, scene);
            e->waves.export_scene(carrier);
            e->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        });
        return early;
    }
    std::shared_ptr<resident::SceneTables> resident::prepare(const Carrier& carrier, const AssembledScene& scene,
                                                             const Operators& ops, const std::vector<char>& chosen,
                                                             const KeptCounts& counts, int device,
                                                             std::shared_ptr<SceneImage> image,
                                                             std::shared_ptr<SceneEarly> early) {
        const auto begin = std::chrono::steady_clock::now();
        const auto enabled = [](const char* name) {
            const auto* s = std::getenv(name);
            return s && *s == '1';
        };
        if (!lamp_detail::resident_requested() || !enabled("BOLT_KEPT_SWEEP") || counts.retain_paths ||
            counts.share != ShareSetting::NEEDED || counts.event_share >= 0 || counts.l_p != 1 || counts.l_d != 1 ||
            enabled("BOLT_KEPT3_TREE") || std::getenv("BOLT_KEPT_PILOT_STRIDE") || kept_wave_fast::requested() ||
            kept_native::config().enabled || answer_tap())
            return {};
        select_device(device);
        auto owner = std::make_shared<SceneTables>();
        prepare_part("(start)");
        owner->image = image ? std::move(image) : std::make_shared<SceneImage>();
        auto& survey = owner->survey;
        const auto selected = relation_cells(carrier, chosen);
        auto t1 = begin, t2 = begin;
        describe_origins(carrier, scene, ops, selected, counts, survey.locators, survey.origins, survey.columns, t1,
                         t2);
        prepare_part("describe_origins");
        if (!lamp_detail::split_walk_for(survey.origins.size()))
            return {};
        if (early) {
            // The cells' tables, the grids and the pool were made beside the host's stages before: wait for what is left of them.
            early->done.get();
            survey.grids = std::move(early->grids);
            survey.waves.cells = std::move(early->waves.cells);
            survey.waves.device = true;
            std::printf("KEPT_EARLY ms=%.1f waited_ms=%.1f\n", early->ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
            prepare_part("early scene (waited)");
        } else {
            survey.grids = lamp_detail::make_sub_cells(carrier, scene);
            prepare_part("make_sub_cells");
            survey.waves.export_scene(carrier);
            prepare_part("export_scene (cells' tables)");
        }
        survey.gpu.stage_sources(carrier, scene, ops, selected, survey.waves, counts.stream, survey.grids, {});
        prepare_part("stage_sources");
        if (survey.gpu.base.empty() || !survey.gpu.base.back())
            return {};
        struct Restore {
            std::shared_ptr<SceneImage> old = packing_scene;
            ~Restore() { packing_scene = std::move(old); }
        } restore;
        packing_scene = owner->image;
        std::vector<int> x_rows;
        if (enabled("BOLT_LOOP_COLOUR")) {
            owner->loop = make_loop_layout(scene);
            x_rows = loop_x_rows(scene, ops, selected, survey, owner->loop);
            packing_scene->plan_vectors(owner->loop.f_logical, x_rows);
        }
        prepare_part("loop layout");
        owner->scratch = make_kept_arena(device, scene.numbering.unknown_count);
        prepare_part("make_kept_arena");
        KeptArenaScope active(owner->scratch);
        survey.gpu.prepare(carrier, scene, ops, survey.origins, survey.columns, seed_generator(carrier, scene, counts),
                           counts, survey.waves);
        prepare_part("gpu.prepare (total)", owner->image->planned_bytes());
        if (enabled("BOLT_KEPT_SWEEP_T3")) {
            survey.incoming.resize(scene.numbering.unknown_count);
            survey.publication_download = resident::sweep::prepare_download(
                scene.numbering.unknown_count, counts.want_flight, survey.gpu.entry_measure != nullptr);
            for (const auto& cell : scene.numbering.in_global)
                for (int g : cell)
                    survey.incoming[g] = 1;
        }
        if (!owner->loop.f_logical.empty()) {
            auto& layout = owner->loop;
            layout.device_f_logical = packing_scene->put(layout.f_logical);
            layout.device_x = packing_scene->put(x_rows);
        }
        prepare_part("download plan, layout puts");
        survey.prepared = true;
        std::printf("KEPT_DESCRIPTION origins=%zu upstream_ms=%.3f\n", survey.origins.size(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
        return owner;
    }
    std::shared_ptr<KeptArena> resident::workspace(SceneTables& owner) {
        return owner.scratch;
    }
    CUevent_st* resident::submit(SceneTables& owner, CUstream_st* stream) {
        return owner.image->submit(stream);
    }
    void resident::start_pilot(SceneTables& owner, const Carrier& carrier, const Channels& channels,
                               CUevent_st* event) {
        auto& survey = owner.survey;
        survey.waves.geometry = std::make_unique<kept_gpu::Context>(carrier, channels, true);
        Estimate estimate;
        const auto* frontier = std::getenv("BOLT_KEPT_SWEEP_FRONTIER");
        if (frontier && *frontier == '1' && gpu_default_on("BOLT_KEPT_SWEEP_KINDS")) {
            estimate = [ready = survey.gpu.resume_estimate.get_future().share()](EventBatch& batch) {
                return ready.get()(batch);
            };
        }
        std::promise<void> staged;
        survey.gpu.staged_sources = staged.get_future();
        // The pass runs on a thread of its own: it takes the caller's choice of who consumes the relation as it is now (device_relation.hpp), and
        // the host's side of the pass reads the same decision from the state, whatever thread it runs on.
        resident::accept_device_rows(*survey.gpu.state, accept_device_relation);
        survey.gpu.pilot_run =
            std::async(std::launch::async, [state = survey.gpu.state, geometry = survey.waves.geometry->view(), event,
                                            estimate, staged = std::move(staged)]() mutable {
                bool sent = false;
                try {
                    return launch_pilot(*state, geometry, event, estimate, [&] {
                        staged.set_value();
                        sent = true;
                    });
                } catch (...) {
                    if (!sent)
                        staged.set_exception(std::current_exception());
                    throw;
                }
            });
    }
#endif

    static EntryRelation walk_relation(bool fast, const Carrier& carrier, const AssembledScene& scene,
                                       const Operators& ops, const std::vector<char>& by_lines,
                                       const KeptCounts& counts, KeptLedger* ledger, const Channels* given_channels) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        kept_mark("setup");
        auto pilot_end = start;
        static const DisabledStage gpu("BOLT_GPU_KEPT", "first-flight survey and straight rows use the upstream walk");
        static const DisabledStage lean("BOLT_KEPT_PILOT_LEAN", "the upstream survey retains first splits");
        // The event shares by need (the definition's block "rays in, rays and field out" at an event
        // with a row, by the one function ray_share): a pilot pass of the relation's own lines records,
        // by origin in-entry, the bundle that lands on each patch's bin; make_event_shares turns the
        // bundles into e per cell and piece; the pass that makes the relation then shares by it.
        // `event_share` >= 0 forces a constant (comparison only); ALL_FIELD gives 0, ALL_RAYS 1.
        std::unique_ptr<Channels> own_channels;
        if (!given_channels) {
            own_channels = std::make_unique<Channels>(carrier, scene);
        }
        const Channels* channels = given_channels ? given_channels : own_channels.get();
        const auto native_cfg = kept_native::config();
        const bool native_single = native_cfg.enabled && !counts.retain_paths;
        KeptCounts eff_counts = counts;
        if (native_single) {
            eff_counts.share = ShareSetting::ALL_FIELD;
            eff_counts.event_share = 0.0;
            if (native_cfg.one_ray) {
                eff_counts.l_p = 1;
                eff_counts.l_d = 1;
            }
            if (native_cfg.max_steps > 0) {
                eff_counts.max_steps = std::min(eff_counts.max_steps, native_cfg.max_steps);
            }
        }
        lamp_detail::EventShares table;
        KeptSurvey local_survey;
#ifdef BOLT_KEPT_RESIDENT
        auto& survey = fast && resident::scene_binding ? resident::scene_binding->survey : local_survey;
#else
        auto& survey = local_survey;
#endif
        if (fast) {
            survey.resident =
                lamp_detail::resident_requested() && !eff_counts.retain_paths &&
                (native_single || (eff_counts.share == ShareSetting::NEEDED && eff_counts.event_share < 0));
#ifndef BOLT_KEPT_RESIDENT
            if (survey.resident)
                throw std::runtime_error("GPU_KEPT3 requires CUDA_KEPT and CUDA_ANSWER");
#endif
            if (!survey.prepared && eff_counts.share == ShareSetting::NEEDED && eff_counts.event_share < 0)
                survey.pending_grids = std::async(std::launch::async, [&carrier, &scene, &survey] {
                                           survey.grids = lamp_detail::make_sub_cells(carrier, scene);
                                       }).share();
#ifdef BOLT_KEPT_RESIDENT
            const auto on = [](const char* name) {
                auto p = std::getenv(name);
                return p && *p == '1';
            };
            if (survey.resident && survey.pending_grids.valid() && on("BOLT_KEPT_SWEEP") && on("BOLT_KEPT_PREROOT") &&
                answer_detail::AnswerBinding::staging && !kept_arena && !answer_tap() && !on("BOLT_KEPT3_TREE") &&
                !std::getenv("BOLT_KEPT_PILOT_STRIDE") && !kept_wave_fast::requested() && !native_single) {
                if (eff_counts.l_p == 1 && eff_counts.l_d == 1 && on("BOLT_KEPT4_PROJECT") &&
                    !on("BOLT_KEPT_ARENA_OVERLAP"))
                    survey.gpu.stage_sources(carrier, scene, ops, relation_cells(carrier, by_lines), survey.waves,
                                             eff_counts.stream, survey.grids, survey.pending_grids);
                const int device = resident::current_device();
                survey.binding =
                    std::async(std::launch::async, [&, device, arena = answer_detail::AnswerBinding::staging] {
                        resident::select_device(device);
                        answer_detail::AnswerBinding scope(arena);
                        survey.waves.bind(carrier, *channels, true);
                    });
            } else
#endif
                if (!survey.prepared)
                survey.waves.bind(carrier, *channels, survey.resident);
            survey.available.store(std::size_t(1024) << 20);
            survey.walks.resize(carrier.count());
            for (int c = 0; c < carrier.count(); ++c) {
                const auto& rays = carrier.cell(c).rays;
                if (rays.walk_calls)
                    survey.walks[c] = rays.walk_calls(rays);
            }
        }
        const auto setup_end = Clock::now();
        if (!survey.binding.valid())
            if (auto then = std::move(after_kept_setup)) {
                after_kept_setup = nullptr;
                then();
            }
        kept_mark("pilot_init");
        pilot_end = setup_end;
        RelationMaking probe{};
        std::future<void> release_events;
#ifdef BOLT_KEPT_RESIDENT
        // Keep the independent departure survey. Only the event survey moves
        // into the sweep, after the GPU has routed the first eligible hits.
        const auto enabled = [](const char* name) {
            const char* flag = std::getenv(name);
            return flag && *flag == '1';
        };
        if (survey.resident && eff_counts.share == ShareSetting::NEEDED && eff_counts.event_share < 0 &&
            enabled("BOLT_KEPT_SWEEP") && gpu_default_on("BOLT_KEPT_SWEEP_KINDS") &&
            enabled("BOLT_KEPT_SWEEP_FRONTIER")) {
            survey.gpu.retry_table = &table;
            survey.gpu.frontier = [&](resident::EventBatch& batch) {
                std::vector<std::vector<lamp_detail::EventRecord>> empty(batch.ranges.size());
                table = lamp_detail::device_shares(scene, empty, survey.grids, ops.spread, batch);
            };
        } else
#endif
            if (eff_counts.event_share >= 0.0) {
            table.forced = eff_counts.event_share;
        } else if (eff_counts.share == ShareSetting::NEEDED) {
            // The pass's origins are numbered from 0 (in-entries, then the leaving private unknowns), at most
            // one for each unknown: the pilot is indexed by that number.
            std::vector<std::vector<lamp_detail::EventRecord>> by_origin(
                static_cast<std::size_t>(scene.numbering.unknown_count) + 1);
            survey.entries.resize(scene.numbering.entry_count);
            probe = exit_relation_pass(carrier, scene, ops, by_lines, eff_counts, nullptr, channels, nullptr,
                                       &by_origin, survey)
                        .made;
            kept_mark("shares");
            pilot_end = Clock::now();
            if (fast) {
#ifdef BOLT_KEPT_RESIDENT
                const char* gpu_survey = std::getenv("BOLT_KEPT4_SURVEY");
                if (survey.resident && gpu_survey && *gpu_survey == '1')
                    table =
                        lamp_detail::device_shares(scene, by_origin, survey.grids, ops.spread, survey.gpu.pilot_events);
                else
#endif
                    table = lamp_detail::survey_shares(scene, by_origin, survey.grids, ops.spread);
#ifdef BOLT_KEPT_RESIDENT
                const auto& invalid = survey.gpu.pilot_events.invalidate;
#pragma omp parallel for schedule(static) if (!invalid.empty())
                for (long w = 0; w < long(invalid.size()); ++w) {
                    if (!invalid[w])
                        continue;
                    survey.output.complete[w] = 0;
                    survey.replay.saved[w].reset();
                    if (size_t(w) < survey.gpu.dev_resolved.size())
                        survey.gpu.dev_resolved[w] = 0;
                }
#endif
                survey.reused_columns = survey.output.select(by_origin, table);
#ifdef BOLT_KEPT_RESIDENT
                if (survey.resident)
                    survey.reused_columns += survey.replay.select(survey.output, by_origin, table);
#endif
            } else {
                std::vector<lamp_detail::EventRecord> pooled;
                for (std::vector<lamp_detail::EventRecord>& v : by_origin) {
                    for (lamp_detail::EventRecord& r : v) {
                        pooled.push_back(std::move(r));
                    }
                }
                const std::vector<std::unique_ptr<SubCells>> sub = lamp_detail::make_sub_cells(carrier, scene);
                table = lamp_detail::make_event_shares(carrier, scene, pooled, eff_counts.share, sub, &ops.spread);
            }
            // Selection is the last reader. Reclaim event records while the
            // GPU traverses the final frontier, joining before returning.
            const char* overlap = std::getenv("BOLT_KEPT4_OVERLAP");
            if (survey.resident && overlap && *overlap == '1')
                release_events =
                    std::async(std::launch::async, [events = std::move(by_origin)]() mutable { events.clear(); });
            report_queries("relation_pilot");
        } else {
            const std::vector<std::unique_ptr<SubCells>> none;
            table = lamp_detail::make_event_shares(carrier, scene, {}, eff_counts.share, none, nullptr);
        }
        kept_mark("final_init");
        const auto final_start = Clock::now();
        EntryRelation result =
            exit_relation_pass(carrier, scene, ops, by_lines, eff_counts, ledger, channels, &table, nullptr, survey);
        if (release_events.valid())
            release_events.get();
        result.made.dispatched += probe.dispatched;
        result.made.pilot_dispatches += probe.dispatched;
        result.made.lines += probe.lines;
        result.made.segments += probe.segments;
        result.made.answers += probe.answers;
        if (fast) {
            kept_mark("cleanup");
            const auto final_end = Clock::now();
            const bool batched = !survey.waves.cells.empty();
            survey.waves.await_tables();
            // Prepared tables belong to this frame and outlive the timed scope.
            // Release their sweep scratch with the owner, after the consumer.
#ifdef BOLT_KEPT_RESIDENT
            if (!survey.gpu.sparse_tail)
#endif
            {
                survey.waves.cells.clear();
#ifdef BOLT_CUDA_KEPT
                survey.waves.geometry.reset();
#ifdef BOLT_KEPT_RESIDENT
                survey.gpu = {};
#endif
#endif
                survey.grids.clear();
                survey.entries.clear();
                survey.output = {};
            }
            const auto end = Clock::now();
            auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
            auto& t = survey.waves;
            std::printf(
                "GPU_KEPT2 backend=%s batches=%lld submitted=%lld done=%lld reused=%lld columns=%ld channels=%lld "
                "answer_thread_ms=%.3f setup_ms=%.3f survey_ms=%.3f shares_ms=%.3f final_ms=%.3f cleanup_ms=%.3f "
                "total_ms=%.3f\n",
                t.device  ? "cuda"
                : batched ? "host_batch"
                          : "host",
                t.batches.load(), t.submitted.load(), t.done.load(), t.reused.load(), survey.reused_columns,
                t.channels.load(), double(t.batch_ns.load()) / 1000000, ms(setup_end - start),
                ms(pilot_end - setup_end), ms(final_start - pilot_end), ms(final_end - final_start),
                ms(end - final_end), ms(end - start));
            kept_mark("registry");
        }
        return result;
    }

    EntryRelation exit_relation(const Carrier& carrier, const AssembledScene& scene, const Operators& ops,
                                const std::vector<char>& by_lines, const KeptCounts& counts, KeptLedger* ledger,
                                const Channels* given_channels) {
        const char* flag = std::getenv("BOLT_GPU_KEPT2");
        const bool fast = (flag && *flag == '1') || lamp_detail::resident_requested();
        const char* verify = std::getenv("BOLT_GPU_KEPT2_CHECK");
        const char* mode = gpu_setting("BOLT_GPU_KEPT3");
        const char* validate = std::getenv("BOLT_GPU_KEPT3_CHECK");
        const bool check = (fast && ((verify && *verify == '1') || (flag && std::strcmp(flag, "1_CHECK=1") == 0))) ||
                           (lamp_detail::resident_requested() &&
                            ((validate && *validate == '1') || (mode && std::strcmp(mode, "1_CHECK=1") == 0)));
        KeptLedger scratch;
        auto* output = check && !ledger ? &scratch : ledger;
        auto result = walk_relation(fast, carrier, scene, ops, by_lines, counts, output, given_channels);
        if (check) {
            KeptLedger other;
            const auto ref = walk_relation(false, carrier, scene, ops, by_lines, counts, &other, given_channels);
            lamp_detail::KeptCheck comparison;
            comparison.compare(result, ref, *output, other, lamp_detail::resident_requested());
            if (!comparison.same)
                throw std::runtime_error(lamp_detail::resident_requested() ? "GPU_KEPT3 relation mismatch"
                                                                           : "GPU_KEPT2 relation mismatch");
        }
        print_relation_hash(result);
        return result;
    }

}  // namespace bolt
