#include "bolt/unified/answer_export.hpp"
#include "bolt/core/solve_fast.hpp"
#include "bolt/unified/answer_light.hpp"
#include "bolt/core/fast.hpp"
#include "bolt/frontend/formula/formula_cell.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include "bolt/core/numerics.hpp"
#include "formula_certificate.hpp"
#include "formula_correction.hpp"
#include "formula_law.hpp"
#include "formula_law_batch.hpp"
#include "formula_leaving.hpp"
#include "formula_operator.hpp"
#include "formula_patches.hpp"
#include "formula_phase.hpp"
#include "formula_tau.hpp"
#include "formula_geometry.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/core/sum.hpp"
#include "bolt/material/medium.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/unified/answer_tap.hpp"
#include "bolt/unified/locate.hpp"

#include "bolt/backend/read/reader.hpp"
#include "bolt/xport/views.hpp"
#include "surface_cubature.hpp"
#include "directional_projection.hpp"
namespace bolt {

    namespace {

        // Reuse the callback team's idle workers for the two independent fields of
        // a large cell. Both tasks finish before either result is consumed.
        template <class Full, class Indirect> void arrival_pair(bool parallel, Full full, Indirect indirect) {
            if (!parallel) {
                full();
                indirect();
                return;
            }
            std::exception_ptr first, second;
#pragma omp taskgroup
            {
#pragma omp task shared(second, indirect)
                {
                    try {
                        indirect();
                    } catch (...) {
                        second = std::current_exception();
                    }
                }
                try {
                    full();
                } catch (...) {
                    first = std::current_exception();
                }
            }
            if (first)
                std::rethrow_exception(first);
            if (second)
                std::rethrow_exception(second);
        }

        // A receiver that passes every item on and counts them (the items of the segment's in-scatter,
        // Answer::segment_row_items).
        struct CountingRow : Receiver {
            explicit CountingRow(Receiver& inner) : inner_(inner) {}
            void add(const Unknown& unknown, Colour weight) override {
                ++count;
                inner_.add(unknown, weight);
            }
            // The incident light goes on with the row (not counted: it is no item of the row).
            void add_incident(const Unknown& unknown, Colour incident) override {
                inner_.add_incident(unknown, incident);
            }
            int count = 0;

        private:
            Receiver& inner_;
        };


        std::mutex ledger_mutex;
        FormulaLedger the_ledger;

        using formula_constants::SOLID_END_MARGIN;

        // What a formula cell holds besides the line-built cell it was made over: the content
        // in the cell's frame, and what its last `express` bound it to (the entries, the
        // patches, the operator): the ray part's answers read the patches from here.
        struct State {
            ~State() {
                if (counts.report && events > 0) {
                    std::fprintf(stderr,
                                 "formula events of cell '%s' (the answers to real lines, a camera's, a lamp's, the "
                                 "relation's): %ld surface events, "
                                 "%ld of them at a point no patch holds (the base's own answer): %ld on the back of a "
                                 "piece lying in a face (no patch by "
                                 "construction: the back is a piece of its own), %ld where no entry piece was found "
                                 "for a piece lying in a face, %ld at a "
                                 "border where the entry piece found holds no fragment of the piece, %ld other\n%s",
                                 name.c_str(), events.load(), events_no_patch.load(), events_back_in_face.load(),
                                 events_no_entry.load(), events_border.load(), events_other.load(),
                                 no_patch_text.c_str());
                    std::fprintf(stderr,
                                 "formula answers of cell '%s' (the response of real light events, a channel mean, one "
                                 "unit arriving each): whole %.6e = lines "
                                 "(branches and narrow lattices) %.6e + wide rows on leaving states %.6e + "
                                 "wide rows dropped %.6e + absorbed/dropped draws %.6e; radiance events' wide rows "
                                 "with no patch on the far side, dropped %.6e\n",
                                 name.c_str(), static_cast<double>(ev_total.value()),
                                 static_cast<double>(ev_lines.value()), static_cast<double>(ev_rows_states.value()),
                                 static_cast<double>(ev_rows_dropped.value()),
                                 static_cast<double>(ev_total.value() - ev_lines.value() - ev_rows_states.value() -
                                                     ev_rows_dropped.value()),
                                 static_cast<double>(ev_radiance_dropped.value()));
                }
            }
            // The account of the real events (breport): how many events, how many at a point no patch holds.
            mutable std::atomic<long> events{0}, events_no_patch{0}, events_no_entry{0}, events_back_in_face{0},
                events_border{0}, events_other{0};
            // Where the response of the real LIGHT events goes (breport; a channel mean of the weights, one unit of
            // arriving weight an event): its whole (branches + budgets), its lines (the branches and the narrow lobes'
            // lattices), the wide density's rows on leaving states and dropped; and the radiance events' wide rows
            // dropped for the far side having no patch.
            mutable LockedSum ev_total, ev_lines, ev_rows_states, ev_rows_dropped, ev_radiance_dropped;
            mutable std::mutex no_patch_lock;
            mutable std::string no_patch_text;
            mutable int no_patch_shown = 0;
            std::shared_ptr<const Scene> scene;
            std::string name;
            // The budgets of the law's lobes (empty: the law gives none and the estimates stand).
            LobeBudgetFn lobe;
            LobeLatticeFn joint;
            // Where an event of the content is, by its handle (empty: the cell cannot say, and gives no certificate).
            EventPlaceFn place;
            // The handle of a line that starts on a piece's surface (empty: the tables' lines ask the law from the
            // middle of a gap).
            EventStartFn start;
            std::vector<Piece> pieces;
            Vec3 world_origin{};
            UnifiedCell lines;
            // This state never moves. Bind against its own immutable triangle
            // callbacks, not a temporary copy in a formula closure.
            RayWalk base_walk;
            FormulaCounts counts;
            std::shared_ptr<const CellEntries> entries;
            // The parts a driver gave (formula_stage_give), taken by the next `make`.
            detail::StageGiven staged;
            std::shared_ptr<const detail::PatchSet> patches;
            // The same set, for fix_support (before the solve, serially).
            std::shared_ptr<detail::PatchSet> fixable;
            // The dark set and the covered parts' edge tolerance (numerics().component_edge) the supports of
            // `fixable` were last fixed by (support_fixed: they have been, and `neighbours` follows them).
            std::vector<char> support_dark;
            Real support_edge = 0.0;
            bool support_fixed = false;
            std::shared_ptr<const EntryLocator> locator;
            std::shared_ptr<detail::Operator> made;
            // The first-moment correction's tables (null: order 0).
            std::shared_ptr<const detail::Correction> correction;
            // The product `neighbours` (the patches' own, made once).
            std::vector<Colour> neighbours;
            // By piece: 1 where the piece is of a closed mesh that transmits (glass). A closed solid
            // displaces the region's medium: inside it the medium does not exist (a line that leaves
            // such a piece toward its back side flies inside it to its next event).
            std::vector<char> solid_piece;
            // The pieces of those solids that lie in no face, in a tree (positions are piece indices), to find along
            // any segment where it is inside a closed solid (the tables' test: the entering and leaving crossings of
            // the same closed mesh, a mesh whose FIRST crossing along the segment is from behind began inside).
            struct SolidIndex {
                SolidIndex(std::vector<std::array<Vec3, 3>> t, std::vector<int> p, std::vector<int> members)
                    : triangles(std::move(t)), plane(std::move(p)), tree(triangles, plane, std::move(members)) {}
                std::vector<std::array<Vec3, 3>> triangles;
                std::vector<int> plane;
                detail::TriangleTree tree;
            };
            std::shared_ptr<const SolidIndex> solid_index;

            // "INSIDE A CLOSED SOLID" is decided in three places, each for its own caller: (1) HERE, by the
            // crossings of the segment with the pieces of the transmitting closed meshes (a mesh whose
            // first crossing along the segment is from behind began inside, the counter of its entering
            // and leaving crossings), used by the rows (the medium's collision row and its passage), the
            // connection's transmittance (`transmit`) and the walk by lines alone's free flight, from ANY
            // start (an event, a face, a point); (2) formula_tau.cpp's crossing counter over the same
            // meshes, for the tables' lines (the same rule, the same set of pieces); (3) PatchSet's
            // `in_matter`, the first surface met from a box's sample point in six fixed directions (ANY
            // mesh, an opaque one included), for which boxes exist at all. (1) and (2) agree by
            // construction; (3) agrees on a closed mesh and may differ on an open one or one clipped by a
            // face of the region.
            //
            // The intervals [t1, t2] of the segment from `origin` along `direction` for `length` (the cell's frame)
            // that lie inside a closed solid that transmits, in increasing t, disjoint, clipped to [0, length]. The
            // medium does not exist there: the connection's transmittance, the gather's medium row and the tables use
            // the same optical length (the segment's length less these intervals).
            void solid_intervals(Vec3 origin, Vec3 direction, Real length,
                                 std::vector<std::pair<Real, Real>>* out) const {
                out->clear();
                if (!solid_index) {
                    return;
                }
                // The crossings are looked for a little past the segment's end (SOLID_END_MARGIN of its
                // length): a segment that ends ON a surface of the solid it is inside (a line that left
                // an event toward the back side, the connection's end on a surface) has that surface
                // as its first crossing, from behind, which is how it is known to have begun inside.
                std::vector<std::pair<Real, int>> hits;
                solid_index->tree.all_hits(origin, direction, length * (1.0 + SOLID_END_MARGIN), &hits);
                if (hits.empty()) {
                    return;
                }
                // A mesh whose first crossing is from behind began inside: its counter starts at 1.
                std::map<int, int> counter;
                int solid = 0;
                for (const auto& hit : hits) {
                    const int mesh = pieces[static_cast<std::size_t>(hit.second)].mesh;
                    if (counter.find(mesh) == counter.end()) {
                        const bool from_front =
                            dot(direction, pieces[static_cast<std::size_t>(hit.second)].frame.m) < 0.0;
                        counter[mesh] = from_front ? 0 : 1;
                        solid += counter[mesh];
                    }
                }
                Real opened = 0.0;
                for (const auto& hit : hits) {
                    const int mesh = pieces[static_cast<std::size_t>(hit.second)].mesh;
                    const bool from_front = dot(direction, pieces[static_cast<std::size_t>(hit.second)].frame.m) < 0.0;
                    const int before = solid;
                    counter[mesh] += from_front ? 1 : -1;
                    solid += from_front ? 1 : -1;
                    if (before <= 0 && solid > 0) {
                        opened = hit.first;
                    } else if (before > 0 && solid <= 0) {
                        if (opened < length) {
                            out->push_back({opened, std::min(hit.first, length)});
                        }
                    }
                }
                if (solid > 0 && opened < length) {
                    out->push_back({opened, length});
                }
            }
            // The medium filling the region (null: none) and, when its phase function is not
            // isotropic, the squares of the sphere it is averaged on.
            const Medium* medium = nullptr;
            std::shared_ptr<const detail::SphereSquares> sphere;
            // The indices of the products in the cell's product names.
            int product_field = 0, product_landed = 2, product_slopes = 5;

            // The FOOTPRINT of a line that carries light, split among the patches (FormulaCounts::deposit
            // = FOOTPRINT): the line's beam (Line::beam_u, beam_v and their growth) at its hit, a
            // parallelogram of the cross-section perpendicular to its direction, is clipped against the
            // fragments of every uniform patch of the hit patch's support that face the line (the
            // patches of the same connected surface, side and material within one part of a face: the
            // support of the light rows) projected along the direction onto the same plane, and a
            // patch gets its overlap area over the beam's; the part of the beam that falls on none
            // of them stays with the hit patch `p`. The overlaps add up to at most the beam (where
            // folds of a curved surface overlap in projection they are scaled to it). Gives nothing
            // for a line with no beam (the caller then hits). Never a patch the beam does not overlap.
            void footprint_shares(const Line& line, const Answer& a, int p,
                                  std::vector<std::pair<int, Real>>* out) const {
                out->clear();
                const Vec3 u = line.beam_u + a.distance * line.beam_growth_u,
                           v = line.beam_v + a.distance * line.beam_growth_v;
                const Vec3 d = line.direction;
                Vec3 e1 = u - dot(u, d) * d;
                if (!(length(e1) > 0.0)) {
                    return;
                }
                e1 = normalize(e1);
                const Vec3 e2 = cross(d, e1);
                const Vec3 corner[4] = {-0.5 * u - 0.5 * v, 0.5 * u - 0.5 * v, 0.5 * u + 0.5 * v, -0.5 * u + 0.5 * v};
                Polygon beam;
                for (const Vec3& c : corner) {
                    beam.push_back({dot(c, e1), dot(c, e2)});
                }
                beam = counter_clockwise(beam);
                const Real beam_area = area(beam);
                if (!(beam_area > 0.0)) {
                    return;
                }
                const detail::PatchSet& set = *patches;
                std::vector<std::pair<int, Real>> parts;
                Real overlapped = 0.0;
                for (const int r : set.patch(p).row_neighbours) {
                    const detail::Patch& R = set.patch(r);
                    if (!R.uniform) {
                        continue;
                    }
                    Real sum = 0.0;
                    for (const int fi : R.fragments) {
                        const detail::Fragment& f = set.fragments()[static_cast<std::size_t>(fi)];
                        if (!(dot(d, static_cast<Real>(R.side) * f.normal) < 0.0)) {
                            continue;  // not facing the line
                        }
                        Polygon poly;
                        for (const Vec3& w : f.poly) {
                            const Vec3 rel = w - a.point;
                            poly.push_back({dot(rel, e1), dot(rel, e2)});
                        }
                        poly = counter_clockwise(poly);
                        if (poly.size() < 3) {
                            continue;
                        }
                        const Polygon part = intersect_convex(beam, poly);
                        if (part.size() >= 3) {
                            sum += area(part);
                        }
                    }
                    if (sum > 0.0) {
                        parts.push_back({r, sum});
                        overlapped += sum;
                    }
                }
                if (parts.empty()) {
                    return;
                }
                const Real norm = std::max(overlapped, beam_area);
                Real rest = std::max<Real>(beam_area - overlapped, 0.0) / norm;
                for (const auto& [r, sum] : parts) {
                    Real share = sum / norm;
                    if (r == p) {
                        share += rest;
                        rest = 0.0;
                    }
                    out->push_back({r, share});
                }
                if (rest > 0.0) {
                    out->push_back({p, rest});
                }
            }

            // The medium's in-scatter along the straight segment from `start` along `direction` for `length` (9.5): the
            // collided part of the line, written as a row on the boxes it crosses (`light`: the leaving states of the
            // boxes, for a line that carries light; else the arriving states through the reconstruction, the phase
            // function toward the line for a box of squares), `line_weight` the weight of the line. The rows of an
            // answer and the row a gather asks of a segment (RayPart::medium_row) are this one function.
            void write_medium_row(Vec3 start, Vec3 direction, Real length, Colour line_weight, bool light,
                                  Receiver& row) const {
                if (!patches) {
                    return;
                }
                const State& st = *this;
                const detail::PatchSet& patches = *st.patches;
                const Real sigma = patches.sigma();
                if (!(sigma > 0.0)) {
                    return;
                }
                std::vector<detail::PatchSet::BoxPiece> crossed;
                patches.segment_boxes(start, direction, length, &crossed);
                // The medium does not exist inside a closed solid that transmits: the pieces of the segment inside one
                // are left out and the optical length counts only what lies outside (the tables' own rule).
                std::vector<std::pair<Real, Real>> solids;
                st.solid_intervals(start, direction, length, &solids);
                const auto optical = [&](Real t) {
                    Real inside = 0.0;
                    for (const auto& interval : solids) {
                        inside += std::max<Real>(0.0, std::min(t, interval.second) - interval.first);
                    }
                    return t - inside;
                };
                std::vector<detail::PatchSet::BoxPiece> boxes;
                for (const detail::PatchSet::BoxPiece& piece : crossed) {
                    Real a = piece.t1;
                    for (const auto& interval : solids) {
                        if (interval.second <= a || interval.first >= piece.t2) {
                            continue;
                        }
                        if (interval.first > a) {
                            boxes.push_back({piece.box, a, interval.first});
                        }
                        a = std::max(a, interval.second);
                    }
                    if (a < piece.t2) {
                        boxes.push_back({piece.box, a, piece.t2});
                    }
                }
                const Colour albedo = patches.medium_albedo();
                std::vector<std::pair<int, Real>> support;
                for (const detail::PatchSet::BoxPiece& piece : boxes) {
                    if (piece.box < 0) {
                        continue;
                    }
                    const Real collided = std::exp(-sigma * optical(piece.t1)) - std::exp(-sigma * optical(piece.t2));
                    const Colour weight = collided * (albedo * line_weight);
                    const bool isotropic = patches.patch(piece.box).uniform;
                    if (light) {
                        if (isotropic) {
                            // The box's one state: the row is after the response (the albedo), the light
                            // that arrives in it is the collided share of the line's light.
                            const Unknown box_unknown{{SetKind::PRIVATE, 0}, patches.leaving_first(piece.box)};
                            row.add(box_unknown, weight);
                            row.add_incident(box_unknown, collided * line_weight);
                        } else {
                            const std::vector<Real> share = st.sphere->leaving_shares(direction, patches.medium_g());
                            for (std::size_t k = 0; k < share.size(); ++k) {
                                row.add({{SetKind::PRIVATE, 0}, patches.leaving_first(piece.box) + static_cast<int>(k)},
                                        share[k] * weight);
                            }
                        }
                    } else {
                        const Vec3 middle = start + (0.5 * (piece.t1 + piece.t2)) * direction;
                        patches.reconstruction(piece.box, middle, &support);
                        std::vector<Real> phase_toward;
                        if (!isotropic) {
                            phase_toward = st.sphere->arriving_phase(-1.0 * direction, patches.medium_g());
                        }
                        for (const auto& [r, w] : support) {
                            if (isotropic) {
                                row.add({{SetKind::PRODUCT, st.product_field}, patches.arriving_first(r)}, w * weight);
                            } else {
                                for (std::size_t k = 0; k < phase_toward.size(); ++k) {
                                    row.add({{SetKind::PRODUCT, st.product_field},
                                             patches.arriving_first(r) + static_cast<int>(k)},
                                            (w * 4.0 * PI * phase_toward[k]) * weight);
                                }
                            }
                        }
                    }
                }
            }

            // Makes the operator on `entries` (the cell is bound to them from now on).
            // What the certificate's decision reads of this cell as it was last made.
            detail::CertificateContext certificate_context() const {
                detail::CertificateContext c;
                c.scene = scene.get();
                c.pieces = &pieces;
                c.patches = patches.get();
                c.locator = locator.get();
                c.entries = entries.get();
                c.geometry = &lines.geometry;
                c.place = &place;
                c.medium = medium != nullptr;
                return c;
            }

            void make(const CellEntries& given) {
                const auto t0 = std::chrono::steady_clock::now();
                using Clock = std::chrono::steady_clock;
                const auto since = [](Clock::time_point a) {
                    return std::chrono::duration<Real>(Clock::now() - a).count();
                };
                Real s_patches = 0.0, s_tau = 0.0, s_operator = 0.0;
                detail::StageGiven taken = std::move(staged);
                staged = detail::StageGiven{};
                if (!entries || !taken.set) {
                    entries = std::make_shared<const CellEntries>(given);
                }
                std::shared_ptr<detail::PatchSet> set = taken.set;
                if (!set) {
                    const auto t = Clock::now();
                    set = detail::recall_patch_set(name, *entries, pieces, lines.geometry, [&] {
                        return std::make_shared<detail::PatchSet>(*scene, pieces, world_origin, lines.geometry, *entries,
                                                                  medium,
                                                                  counts.deposit == FormulaCounts::Deposit::WEIGHTS);
                    });
                    s_patches = since(t);
                }
                std::shared_ptr<const detail::Tau> tau_made = taken.tau;
                if (!tau_made) {
                    const auto t = Clock::now();
                    tau_made = std::make_shared<const detail::Tau>(
                        detail::recall_tau(name, *entries, set->leaving_count(), [&] {
                            return detail::compute_tau(lines, *scene, world_origin, *set, pieces, *entries, counts,
                                                       lobe ? &lobe : nullptr, start ? &start : nullptr,
                                                       joint ? &joint : nullptr);
                        }));
                    s_tau = since(t);
                }
                const detail::Tau& tau = *tau_made;
                const bool operator_given = taken.op != nullptr;
                {
                    const auto t = Clock::now();
                    made = operator_given
                               ? taken.op
                               : std::make_shared<detail::Operator>(detail::form_operator(tau, *set, *entries));
                    s_operator = since(t);
                }
                {
                    // Nothing that is not finite leaves `express`: the kind tests its own tables.
                    if (!tau.table_fault.empty()) {
                        throw std::runtime_error("formula cell '" + name +
                                                 "': a table fails the kind's own test: " + tau.table_fault);
                    }
                    const std::string bad = detail::first_non_finite(tau, *made);
                    if (!bad.empty()) {
                        throw std::runtime_error("formula cell '" + name +
                                                 "': a number of its tables is not finite: " + bad);
                    }
                }
                if (std::getenv("BOLT_CELL_PRINT") != nullptr) {
                    // For the check: one line a cell with what each stage made of it (the patches' counts, tau's whole
                    // numbers, the operator's counts, a hash of its blocks' entries bit by bit, one hash of its
                    // sources), so that two frames that differ can be compared product by product.
                    const auto fnv = [](std::uint64_t h, std::uint64_t v) { return (h ^ v) * 1099511628211ULL; };
                    std::string blocks_text;
                    for (const Block& block : made->part.blocks) {
                        std::uint64_t h = 1469598103934665603ULL;
                        if (const SparseBlock* sp = std::get_if<SparseBlock>(&block.payload)) {
                            for (std::size_t k = 0; k < sp->vals.size(); ++k) {
                                h = fnv(h, static_cast<std::uint32_t>(sp->rows[k]));
                                h = fnv(h, static_cast<std::uint32_t>(sp->cols[k]));
                                for (const Real v : {sp->vals[k].x, sp->vals[k].y, sp->vals[k].z}) {
                                    std::uint32_t bits;
                                    std::memcpy(&bits, &v, sizeof bits);
                                    h = fnv(h, bits);
                                }
                            }
                        } else {
                            h = fnv(h, 0xdeadbeefULL);
                        }
                        char one[24];
                        std::snprintf(one, sizeof one, "%s%08llx", blocks_text.empty() ? "" : ",",
                                      static_cast<unsigned long long>(h & 0xffffffffULL));
                        blocks_text += one;
                    }
                    std::uint64_t source_hash = 1469598103934665603ULL;
                    for (const SourceVector& sv : made->source) {
                        for (const Colour& c : sv.values) {
                            for (const Real v : {c.x, c.y, c.z}) {
                                std::uint32_t bits;
                                std::memcpy(&bits, &v, sizeof bits);
                                source_hash = fnv(source_hash, bits);
                            }
                        }
                    }
                    std::lock_guard<std::mutex> lock(ledger_mutex);
                    std::printf(
                        "CELLPRINT %s | patches count %d fragments %zu leaving %d arriving %d | tau lines %ld probes "
                        "%ld crossings %ld segments %ld unplaced %ld arrivals %ld law_lost %ld law_draws %ld "
                        "narrow_lobes %ld narrow_arrivals %ld | operator stored %ld sx %ld sz %ld ex %ld ez %ld "
                        "matrix %ld | blocks %s | sources %08llx\n",
                        name.c_str(), set->count(), set->fragments().size(), set->leaving_count(),
                        set->arriving_count(), tau.lines, tau.probes, tau.crossings, tau.segments, tau.unplaced,
                        tau.arrivals, tau.law_lost, tau.law_draws, tau.narrow_lobes, tau.narrow_arrivals, made->stored,
                        made->sx, made->sz, made->ex, made->ez, made->matrix, blocks_text.c_str(),
                        static_cast<unsigned long long>(source_hash & 0xffffffffULL));
                }
                if (counts.report) {
                    std::fprintf(
                        stderr,
                        "formula tables of cell '%s' (%d in-entries, %d states): sweeps %d, stop %d, residual %.3e -> "
                        "%.3e; "
                        "support components %ld (%ld kept the raw table, %ld proven unequal%s%s); quadrature loss / "
                        "sum e "
                        "%.3e (worst element %.3e); material per unit of arrival weight: excess %.3e, shortfall %.3e, "
                        "loss %.3e "
                        "(arrival weight %.3e), worst column of B_x %.6f and B_z %.6f, largest branches + budgets "
                        "%.6f, "
                        "largest MIXED share of an in-entry %.6f; first rays R (the branches and narrow lines that "
                        "leave an in-entry's first event): mean over "
                        "the arrivals from the in-entries %.6f, largest R of an in-entry %.6f, largest D + M + R of an "
                        "in-entry %.6f (D the passage, M the "
                        "wide density, at most 1); of R (arrival weight) the part whose leaving side holds NO PATCH "
                        "%.3e and the part whose direction "
                        "no square of the leaving patch holds %.3e (R needs neither: kept, not lost); where the lines "
                        "of the arrivals' responses go (arrival "
                        "weight): from inside to leaving states %.3e, lost %.3e; from the in-entries (the wide "
                        "density, the "
                        "rest being R) to leaving states %.3e, lost %.3e; of the material loss: on a side with no "
                        "patch %.3e, in no square %.3e (arrival weight); meetings of a state's line with its own plane "
                        "(a rounding artefact, excluded): %ld\n%s",
                        name.c_str(), entries->in_count(), set->leaving_count(), tau.balance_sweeps, tau.balance_stop,
                        double(tau.balance_residual_before), double(tau.balance_residual), tau.balance_components,
                        tau.balance_components_raw, tau.balance_components_unequal,
                        tau.balance_note.empty() ? "" : ": ", tau.balance_note.c_str(),
                        double(tau.quad_measure > 0 ? tau.quad_loss / tau.quad_measure : Real(0)),
                        double(tau.quad_loss_worst),
                        double(tau.material_weight > 0 ? tau.material_excess / tau.material_weight : Real(0)),
                        double(tau.material_weight > 0 ? tau.material_shortfall / tau.material_weight : Real(0)),
                        double(tau.material_weight > 0 ? tau.material_loss / tau.material_weight : Real(0)),
                        double(tau.material_weight), double(tau.b_x_worst), double(tau.b_z_worst),
                        double(tau.response_top),
                        double(tau.in_mixed.empty() ? Real(0)
                                                    : *std::max_element(tau.in_mixed.begin(), tau.in_mixed.end())),
                        double(tau.rays_mean), double(tau.rays_worst), double(tau.sent_worst),
                        double(tau.first_rays_no_patch), double(tau.first_rays_no_square), double(tau.z_to_states),
                        double(tau.z_lost), double(tau.x_to_states), double(tau.x_lost),
                        double(tau.unrepresented_no_patch), double(tau.unrepresented_no_square), tau.own_plane_hits,
                        tau.report.c_str());
                    // The material's lobes of this cell: by material and lobe index, per unit of arrival weight.
                    for (const auto& [key, acc] : tau.by_lobe) {
                        const Material& m = scene->materials[static_cast<std::size_t>(key / 16)];
                        std::fprintf(stderr,
                                     "  material %d (rho %.2f %.2f %.2f, metallic %.2f, roughness %.2f%s) lobe line "
                                     "%d: arrival weight %.3e; per unit: "
                                     "budget %.5f, raw mean %.5f, stored %.5f, dropped %.5f, loss %.5f\n",
                                     key / 16, double(m.rho.x), double(m.rho.y), double(m.rho.z), double(m.metallic),
                                     double(m.roughness), m.coat.present() ? ", coat" : "", key % 16,
                                     double(acc.weight), double(acc.budget / acc.weight), double(acc.raw / acc.weight),
                                     double(acc.stored / acc.weight), double(acc.dropped / acc.weight),
                                     double(acc.loss / acc.weight));
                        if (acc.reference_weight > 0.0) {
                            std::fprintf(
                                stderr,
                                "    fine reference (a quadrature of %d points of the law's integral of this "
                                "lobe, on %s of the arrivals' weight): "
                                "budget %.5f, the law's integral %.5f, ratio %.5f\n",
                                counts.fine_reference,
                                std::to_string(double(acc.reference_weight / acc.weight)).substr(0, 6).c_str(),
                                double(acc.reference_budget / acc.reference_weight),
                                double(acc.reference_value / acc.reference_weight),
                                double(acc.reference_value > 0 ? acc.reference_budget / acc.reference_value : Real(0)));
                        }
                    }
                }
                {
                    const auto t = Clock::now();
                    if (operator_given) {
                        correction = taken.correction;
                    } else if (counts.order > 0) {
                        correction = std::make_shared<const detail::Correction>(tau, *set, *entries, lines.geometry);
                    }
                    s_operator += since(t);
                }
                // What making it cost, for the cost table's builder row: the tables' lines and
                // their segments, the crossings of the content, the law's lines and the values of
                // B formed; the arrival tables are what the cell keeps beside its blocks.
                MadeCost& cost = made->part.made;
                cost.lines = tau.lines + tau.probes + set->shape_probes();
                cost.segments = tau.segments;
                cost.operations = {{"formula: geometry probes included in lines", tau.probes},
                                   {"formula: medium shape probes included in lines", set->shape_probes()},
                                   {"formula: lines' crossings of the content", tau.crossings},
                                   {"formula: law lines drawn", tau.law_draws},
                                   {"formula: B values formed", made->matrix}};
                cost.stored = {{"formula: arrival tables S_x, S_z", made->sx + made->sz},
                               {"formula: first ray weights", entries->in_count()}};
                if (correction) {
                    cost.stored.push_back({"formula: first moments of S_x, E_x (4) and S_z, E_z (5 slots)",
                                           correction->stored_moments()});
                }
                // A new patch set: the supports fixed for the old one no longer stand.
                support_fixed = false;
                support_dark.clear();
                patches = set;
                {
                    const auto t = Clock::now();
                    if (operator_given) {
                        neighbours = std::move(taken.neighbours);
                    } else {
                        set->neighbour_table(&neighbours);
                    }
                    fixable = set;
                    locator =
                        operator_given ? taken.locator : std::make_shared<const EntryLocator>(lines.geometry, *entries);
                    s_operator += since(t);
                }
                const Real seconds = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
                std::lock_guard<std::mutex> lock(ledger_mutex);
                FormulaLedger& l = the_ledger;
                l.cells += 1;
                l.patches += set->count();
                l.fragments += static_cast<long>(set->fragments().size());
                l.lines += tau.lines;
                l.crossings += tau.crossings;
                l.segments += tau.segments;
                l.unplaced += tau.unplaced;
                l.arrivals += tau.arrivals;
                l.law_lost += tau.law_lost;
                l.matrix_values += made->matrix;
                l.sx_values += made->sx;
                l.sz_values += made->sz;
                l.ex_values += made->ex;
                l.ez_values += made->ez;
                l.stored_values += made->stored;
                l.balance_sweeps = std::max(l.balance_sweeps, tau.balance_sweeps);
                l.balance_weighted = std::max<LedgerReal>(l.balance_weighted, tau.balance_residual_weighted);
                l.balance_before = std::max<LedgerReal>(l.balance_before, tau.balance_residual_before);
                l.material_weight += tau.material_weight;
                l.material_excess += tau.material_excess;
                l.material_shortfall += tau.material_shortfall;
                l.material_loss += tau.material_loss;
                l.b_x_worst = std::max<LedgerReal>(l.b_x_worst, tau.b_x_worst);
                l.b_z_worst = std::max<LedgerReal>(l.b_z_worst, tau.b_z_worst);
                l.response_top = std::max<LedgerReal>(l.response_top, tau.response_top);
                for (const Real v : tau.in_mixed) {
                    l.in_mixed_worst = std::max<LedgerReal>(l.in_mixed_worst, v);
                }
                l.quad_loss += tau.quad_loss;
                l.quad_measure += tau.quad_measure;
                l.quad_loss_worst = std::max<LedgerReal>(l.quad_loss_worst, tau.quad_loss_worst);
                l.balance_components += tau.balance_components;
                l.balance_components_raw += tau.balance_components_raw;
                l.balance_components_unequal += tau.balance_components_unequal;
                l.balance_after = std::max<LedgerReal>(l.balance_after, tau.balance_residual);
                l.balance_min = std::min<LedgerReal>(l.balance_min, tau.balance_factor_min);
                l.balance_max = std::max<LedgerReal>(l.balance_max, tau.balance_factor_max);
                l.balance_unscaled_entries += tau.balance_unscaled_entries;
                l.balance_unscaled_states += tau.balance_unscaled_states;
                l.balance_unmatched += tau.balance_unmatched_mass;
                l.balance_no_solution += tau.balance_stop == 3 ? 1 : 0;
                l.balance_rounded += tau.balance_stop == 0 ? 1 : 0;
                l.balance_settled += tau.balance_stop == 1 ? 1 : 0;
                l.balance_flat += tau.balance_stop == 2 ? 1 : 0;
                l.balance_limit += tau.balance_stop == 4 ? 1 : 0;
                l.unreached_states += tau.unreached_states;
                l.dropped_slivers += set->dropped_slivers();
                l.mass_branches += tau.mass_branches;
                l.mass_wide += tau.mass_wide;
                l.mass_narrow += tau.mass_narrow;
                if (correction) {
                    l.moment_values += correction->stored_moments();
                    l.moment_residual = std::max<LedgerReal>(l.moment_residual, correction->energy_residual());
                }
                l.seconds += seconds;
                l.seconds_patches += s_patches;
                l.seconds_tau += s_tau;
                l.seconds_operator += s_operator;
                l.seconds_cell_worst = std::max(l.seconds_cell_worst, seconds);
                l.measure_gap_max = std::max<LedgerReal>(l.measure_gap_max, made->measure_gap);
                l.measure_gap_sum += made->measure_gap_mean;
            }
        };

    }  // namespace

    std::string formula_refusal(const Scene&, const std::vector<Piece>&, const Medium* medium) {
        if (medium != nullptr && (medium->emitted.x > 0.0 || medium->emitted.y > 0.0 || medium->emitted.z > 0.0)) {
            return "the medium emits (9.5 gives its scattering and its passage, no emission)";
        }
        return "";
    }

    namespace {

        // BOLT_LAW_LEAN_ANSWER=1 (off by default): the answer skips the stored weights of its narrow lobes, which only
        // the report reads (the walker's lattice lines are made by `lattice_line` with the event's own shift).
        bool lean_answer() {
            static const bool on = [] {
                const char* v = fast_setting("BOLT_LAW_LEAN_ANSWER");
                return v != nullptr && v[0] == '1';
            }();
            return on;
        }

        // The numbers of the narrow lobes' lattice shift (the keyed uniforms of the answer's line).
        constexpr std::uint64_t PURPOSE_LATTICE_U = 41, PURPOSE_LATTICE_V = 42;


        // A collision in the medium is an event whose handle holds the point (three words) and
        // the direction of the line that met it (the octahedral map of the sphere, each
        // coordinate on 31 bits, in the fourth word).
        constexpr Real OCTA_SCALE = 2147483647.0;
        constexpr std::uint64_t OCTA_MASK = 0x7fffffffULL;

        Real sign_of(Real v) {
            return v >= 0.0 ? 1.0 : -1.0;
        }

        std::uint64_t bits_of(Real r) {
            std::uint64_t w = 0;
            std::memcpy(&w, &r, sizeof(Real));
            return w;
        }

        Real real_of(std::uint64_t w) {
            Real r = 0.0;
            std::memcpy(&r, &w, sizeof(Real));
            return r;
        }

        Handle collision_handle(Vec3 point, Vec3 along) {
            Handle h;
            h.collision = true;
            const Real l1 = std::abs(along.x) + std::abs(along.y) + std::abs(along.z);
            Real u = along.x / l1, v = along.y / l1;
            if (along.z < 0.0) {
                const Real ou = u;
                u = (1.0 - std::abs(v)) * sign_of(ou);
                v = (1.0 - std::abs(ou)) * sign_of(v);
            }
            const auto q = [](Real c) {
                return static_cast<std::uint64_t>(std::llround((c * 0.5 + 0.5) * OCTA_SCALE));
            };
            h.word[0] = bits_of(point.x);
            h.word[1] = bits_of(point.y);
            h.word[2] = bits_of(point.z);
            h.word[3] = (q(v) << 31) | q(u);
            return h;
        }

        Vec3 collision_point(const Handle& h) {
            return {real_of(h.word[0]), real_of(h.word[1]), real_of(h.word[2])};
        }

        Vec3 collision_along(const Handle& h) {
            const auto d = [](std::uint64_t q) { return (static_cast<Real>(q) / OCTA_SCALE - 0.5) * 2.0; };
            Real u = d(h.word[3] & OCTA_MASK), v = d((h.word[3] >> 31) & OCTA_MASK);
            const Real z = 1.0 - std::abs(u) - std::abs(v);
            if (z < 0.0) {
                const Real ou = u;
                u = (1.0 - std::abs(v)) * sign_of(ou);
                v = (1.0 - std::abs(ou)) * sign_of(v);
            }
            return normalize({u, v, z});
        }

        // The key of a line's free flight: the line's own key with its start and direction (a
        // probe that gives several lines one key still draws a flight for each).
        std::uint64_t flight_key(const Line& line, Vec3 origin) {
            std::uint64_t h = mix64(line.key);
            for (const Real r : {origin.x, origin.y, origin.z, line.direction.x, line.direction.y, line.direction.z}) {
                h = mix64(h ^ bits_of(r));
            }
            return h;
        }

        // The region is a convex polyhedron of the geometry's faces.
        // The ends [lo, hi] of the part of the segment inside the region (hi <= lo: none).
        void chord_range(const CellGeometry& geometry, const LineSegment& s, Real* lo_out, Real* hi_out) {
            Real lo = 0.0, hi = s.length;
            for (const FaceGeometry& f : geometry.faces) {
                const Vec3 n = f.normal();
                const Real c = dot(n, s.origin - f.origin), v = dot(n, s.direction);
                if (v > 0.0) {
                    hi = std::min(hi, -c / v);
                } else if (v < 0.0) {
                    lo = std::max(lo, -c / v);
                } else if (c > 0.0) {
                    hi = lo;
                    break;
                }
            }
            *lo_out = lo;
            *hi_out = hi;
        }

        // The handle of the cell's own event on the piece `piece` at `point` (a point of the piece,
        // `side` the unit normal of the side the line leaves from), made from the piece itself and
        // never from the fragment alone: the base cell's answer to a probe that meets the piece
        // there. A surface lying in a face is met by a line entering by its face at the point's face
        // coordinates (the cell's answer at an entry is that surface, at distance 0); any other by a
        // line from `reach` above the side, back along the normal. The tries: the place with the
        // piece's own reach, the place with a hundredth of it (an occluder nearer than the reach),
        // the piece's centroid with the reach (a place at the border of its triangle, which a
        // rounding puts outside), and the piece's FRONT at its centroid (the handle of a leaving
        // line does not name the side: the base cell skips the piece's plane). False when none meets
        // the piece (a hole of a partly covered surface at all of them).
        bool surface_handle(const RayPart& base, const CellGeometry& geometry, const Piece& piece, int index,
                            Vec3 point, Vec3 side, Real reach, Handle* handle, int& probes) {
            struct Discard : Receiver {
                void add(const Unknown&, Colour) override {}
            } discard;
            const Vec3 centroid = (1.0 / 3.0) * (piece.p[0] + piece.p[1] + piece.p[2]);
            const auto try_probe = [&](Vec3 at, Vec3 normal, Real r) {
                Line probe;
                probe.carries = Line::Carries::LIGHT;
                probe.weight = {1.0, 1.0, 1.0};
                Answer met;
                if (piece.face >= 0) {
                    const FaceGeometry& f = geometry.faces[static_cast<std::size_t>(piece.face)];
                    probe.start = Line::Start::ENTER;
                    probe.face = piece.face;
                    probe.st = f.coords(at);
                    probe.direction = -1.0 * f.normal();
                    ++probes;
                    met = base.answer(probe, discard);
                    if (met.kind != Answer::Kind::EVENT || static_cast<int>(met.visibility.key) != index) {
                        return false;
                    }
                } else {
                    probe.start = Line::Start::INSIDE;
                    probe.origin = at + r * normal;
                    probe.direction = -1.0 * normal;
                    ++probes;
                    met = base.answer(probe, discard);
                    if (met.kind != Answer::Kind::EVENT || static_cast<int>(met.visibility.key) != index ||
                        std::abs(met.distance - r) > formula_constants::PROBE_DISTANCE_MATCH * r) {
                        return false;
                    }
                }
                *handle = met.handle;
                return true;
            };
            return try_probe(point, side, reach) || try_probe(point, side, 0.01 * reach) ||
                   try_probe(centroid, side, reach) || try_probe(centroid, piece.frame.m, reach);
        }

    }  // namespace

    namespace {

        // The cell's `express`: a named type, so that the patches of all the cells can be made before they express
        // (formula_prefill_patches).
        struct Express {
            std::shared_ptr<State> state;
            std::shared_ptr<RayPart> final_rays;
            FieldPart operator()(const CellEntries& entries) const {
                state->make(entries);
                if (state->counts.report && state->counts.certify && state->place && final_rays->present() &&
                    state->patches) {
                    std::fputs(detail::certificate_account(state->certificate_context(), *final_rays, state->name,
                                                           state->counts.l_u)
                                   .c_str(),
                               stderr);
                }
                FieldPart part = std::move(state->made->part);
                return part;
            }
        };

    }  // namespace

    std::shared_ptr<const Scene> formula_patch_cells(const std::vector<UnifiedCell>& cells,
                                                     const std::vector<CellEntries>& entries,
                                                     std::vector<detail::PrefillCell>* out,
                                                     std::vector<std::size_t>* cell_index) {
        std::shared_ptr<const Scene> scene;
        for (std::size_t u = 0; u < cells.size() && u < entries.size(); ++u) {
            const Express* express = cells[u].callbacks.express.target<Express>();
            if (express == nullptr) {
                continue;
            }
            const State& state = *express->state;
            scene = state.scene;
            out->push_back({&state.pieces, &state.lines.geometry, &entries[u],
                            state.medium != nullptr && state.medium->extinction > 0.0});
            if (cell_index != nullptr) {
                cell_index->push_back(u);
            }
        }
        return scene;
    }

    std::shared_ptr<const Scene> formula_stage_views(const std::vector<UnifiedCell>& cells,
                                                     const std::vector<CellEntries>& entries,
                                                     std::vector<detail::StageView>* out) {
        std::shared_ptr<const Scene> scene;
        for (std::size_t u = 0; u < cells.size() && u < entries.size(); ++u) {
            const Express* express = cells[u].callbacks.express.target<Express>();
            if (express == nullptr) {
                continue;
            }
            State& state = *express->state;
            scene = state.scene;
            state.entries = std::make_shared<const CellEntries>(entries[u]);
            detail::StageView v;
            v.cell = u;
            v.scene = state.scene.get();
            v.pieces = &state.pieces;
            v.world_origin = state.world_origin;
            v.lines = &state.lines;
            v.geometry = &state.lines.geometry;
            v.entries = state.entries.get();
            v.medium = state.medium;
            v.weights = state.counts.deposit == FormulaCounts::Deposit::WEIGHTS;
            v.counts = &state.counts;
            v.lobe = state.lobe ? &state.lobe : nullptr;
            v.start = state.start ? &state.start : nullptr;
            v.joint = state.joint ? &state.joint : nullptr;
            out->push_back(v);
        }
        return scene;
    }

    void formula_stage_give(const UnifiedCell& cell, detail::StageGiven&& given) {
        const Express* express = cell.callbacks.express.target<Express>();
        if (express == nullptr) {
            throw std::invalid_argument("formula_stage_give: not a formula cell");
        }
        express->state->staged = std::move(given);
    }

    std::shared_ptr<detail::PatchPrefill> formula_prefill_patches(const std::vector<UnifiedCell>& cells,
                                                                  const std::vector<CellEntries>& entries,
                                                                  detail::PatchMaker& maker) {
        std::vector<detail::PrefillCell> list;
        const std::shared_ptr<const Scene> scene = formula_patch_cells(cells, entries, &list, nullptr);
        if (list.empty()) {
            return std::make_shared<detail::PatchPrefill>();
        }
        return detail::prefill_shapes(*scene, list, maker);
    }

    UnifiedCell formula_cell(UnifiedCell lines, std::shared_ptr<const Scene> scene, const std::vector<Piece>& pieces,
                             const FormulaCounts& counts, const Medium* medium, const std::string& name,
                             LobeBudgetFn lobe, EventPlaceFn place, EventStartFn start, LobeKernelFn lobe_kernel,
                             LobeLatticeFn lattice) {
        if (counts.l_p < 1 || counts.l_d < 1 || counts.l_u < 1) {
            throw std::invalid_argument("formula cell: l_p, l_d and l_u are counts of 1 or more");
        }
        // Content the kind does not take is refused here too, whoever asked (9.5 gives a medium's
        // scattering and passage, no emission: an emitting medium would be accepted with its emission
        // dropped).
        const std::string refusal = formula_refusal(*scene, pieces, medium);
        if (!refusal.empty()) {
            throw std::invalid_argument("formula cell: " + refusal);
        }
        auto state = std::make_shared<State>();
        state->scene = scene;
        state->name = name;
        state->lobe = lobe;
        state->joint = lattice;
        state->place = std::move(place);
        state->start = std::move(start);
        state->world_origin = lines.placement.origin;
        state->counts = counts;
        state->medium = medium;
        if (medium != nullptr && medium->g != 0.0) {
            state->sphere = std::make_shared<const detail::SphereSquares>(lines.geometry.K, counts.l_u);
        }
        bool emits = false;
        for (Piece pc : pieces) {
            for (Vec3& p : pc.p) {
                p = p - state->world_origin;
            }
            const Material& m = scene->materials[static_cast<std::size_t>(pc.material)];
            // A surface a line can pass through or be refracted through is met from both sides
            // (the triangle kind's rule for a transmitting or a partly covered surface).
            pc.two_sided = pc.two_sided || (m.gltf && m.transmission > 0.0) || m.opacity.partial();
            emits = emits || m.emitted.x > 0.0 || m.emitted.y > 0.0 || m.emitted.z > 0.0;
            state->pieces.push_back(std::move(pc));
        }
        {
            // The closed meshes that transmit: a mesh is opaque unless a piece of it transmits (as the
            // tables' rule); a piece of a transmitting mesh is a piece of a solid that displaces the
            // medium.
            std::map<int, char> opaque;
            for (const Piece& pc : state->pieces) {
                if (pc.mesh >= 0) {
                    char& o = opaque.emplace(pc.mesh, char(1)).first->second;
                    if (scene->materials[static_cast<std::size_t>(pc.material)].transmission > 0.0) {
                        o = 0;
                    }
                }
            }
            state->solid_piece.assign(state->pieces.size(), 0);
            for (std::size_t i = 0; i < state->pieces.size(); ++i) {
                const int mesh = state->pieces[i].mesh;
                state->solid_piece[i] = mesh >= 0 && opaque.at(mesh) == 0 ? 1 : 0;
            }
            std::vector<std::array<Vec3, 3>> triangles;
            std::vector<int> plane, members;
            for (std::size_t i = 0; i < state->pieces.size(); ++i) {
                triangles.push_back(state->pieces[i].p);
                plane.push_back(state->pieces[i].plane);
                if (state->solid_piece[i] != 0 && state->pieces[i].face < 0) {
                    members.push_back(static_cast<int>(i));
                }
            }
            if (!members.empty()) {
                state->solid_index = std::make_shared<const State::SolidIndex>(std::move(triangles), std::move(plane),
                                                                               std::move(members));
            }
        }
        state->lines = lines;
        if (state->lines.rays.walk_calls) {
            state->base_walk = state->lines.rays.walk_calls(state->lines.rays);
        }

        UnifiedCell cell = std::move(lines);
        cell.abilities.set(Ability::PRIVATE_UNKNOWNS);
        cell.abilities.set(Ability::FLIGHT_PARTITION);
        if (!medium && cell.abilities.has(Ability::PASSES_UNCHANGED)) {
            cell.abilities.set(Ability::FIXED_TRANSMISSION);
        }
        // The base kind's certificate of its source (`Source::toward_complete`) is proved for the base's own answer.
        // This cell changes that answer on the path of an emission in ONE way: the medium's passage (below, a walk
        // that uses the rows scales an event's value and an EMIT's radiance by e^(-sigma L); a walk by lines alone
        // cuts the line at a collision), while the base's `toward` carries no passage. Where the region has no medium
        // (extinction 0) the passage is 1, and nothing else of the answer's value, of `toward` or of the emitters is
        // changed (the pencils and the emitter groups below concern `emit`): the base's proof stands and the
        // certificate stays as the base gave it. With a medium it is withdrawn: this cell's `transmit` does carry the
        // medium's attenuation (below), but that a connection's transmittance and a met emission's passage agree on
        // every path of such a cell is not proved here.
        if (medium != nullptr && medium->extinction > 0.0) {
            cell.source.toward_complete = false;
        }
        // The base kind's lower bound of `toward`'s density (`Source::toward_density_lower`) is given with its
        // certificate only: this cell's `toward` is the base's, so the bound stays exactly where the certificate
        // stays.
        if (!cell.source.toward_complete) {
            cell.source.toward_density_lower = nullptr;
        }
        // The cell's finished ray part (set at the end): the account of the certificates asks its answers and
        // densities.
        const auto final_rays = std::make_shared<RayPart>();
        cell.callbacks.express = Express{state, final_rays};
        if (emits) {
            cell.abilities.set(Ability::SOURCE_FIELD);
            cell.callbacks.express_source = [state](const CellEntries& entries) {
                if (!state->made || !state->entries || state->entries->in_count() != entries.in_count() ||
                    state->entries->out_count() != entries.out_count()) {
                    state->make(entries);
                }
                return state->made->source;
            };
        }

        // The products after the solve: the light arriving at the patches' arriving states, as
        // irradiance (flux over the measure of the patch's unknown, which is the patch's AREA except
        // under deposit=weights, a state's own share of it).
        Callback arrival;
        arrival.when = CallbackWhen::AFTER_SOLVE;
        arrival.independent = true;
        arrival.takes = {CallbackTakes::IN_FIELD,         CallbackTakes::PRIVATE_SOLUTIONS,
                         CallbackTakes::RIGHT_HAND_SIDES, CallbackTakes::RELATION_LANDED,
                         CallbackTakes::INCIDENT,         CallbackTakes::RELATION_INCIDENT};
        arrival.products = {"arrival_field",        "neighbours",         "leaving_landed",
                            "correction_private",   "correction_out",     "correction_out_private",
                            "correction_out_other", "omitted_first_rays", "slopes",
                            "scattered_arrival",    "scattered_slopes",   "flight_exit_delta",
                            "diffuse_exit_mean"};
        arrival.moments = [state] { return state->correction.get(); };
        arrival.run = [state](CellVectors& v) {
            const auto arrival_start = std::chrono::steady_clock::now();
            if (!state->made || !state->patches) {
                throw std::logic_error("formula cell: the arrival before its operator");
            }
            const detail::ArrivalTables& t = *state->made->arrival;
            const std::vector<Colour> in(v.in_field.begin(), v.in_field.end());
            const std::vector<Colour> z(v.private_solutions.at(0).begin(), v.private_solutions.at(0).end());
            const char* setting = solve_setting("BOLT_SOLVE_ARRIVAL_TASKS");
            const bool parallel =
                setting && std::strcmp(setting, "1") == 0 && !v.after_first.empty() && in.size() + z.size() >= 1024;
            std::vector<Colour> field, indirect, exit_delta;
            detail::Correction::Result corrected, rem;
            // The full field and the field after subtracting first flight use
            // identical read-only tables, but their slope limiters are nonlinear.
            arrival_pair(
                parallel,
                [&] {
                    field = t.field_flux(in, z);
                    if (state->correction) {
                        state->correction->run(in, z, &corrected);
                        for (int a = 0; a < t.arriving; ++a) {
                            field[a] = field[a] + corrected.arrival_x[a] + corrected.arrival_z[a];
                        }
                    }
                },
                [&] {
                    if (v.after_first.empty())
                        return;
                    auto xi = in, zi = z;
                    for (size_t i = 0; i < xi.size(); i++)
                        xi[i] = xi[i] - v.first_in[i];
                    for (size_t j = 0; j < zi.size(); j++)
                        zi[j] = zi[j] - v.first_z.at(0)[j];
                    indirect = t.field_flux(xi, zi);
                    if (state->correction) {
                        state->correction->run(xi, zi, &rem);
                        for (size_t a = 0; a < indirect.size(); a++) {
                            const Colour d = rem.arrival_x[a] + rem.arrival_z[a];
                            indirect[a] = indirect[a] + d;
                        }
                    }
                });
            if (!v.after_first.empty() && state->correction) {
                exit_delta = corrected.out_private;
                for (size_t i = 0; i < exit_delta.size(); i++)
                    exit_delta[i] = exit_delta[i] - rem.out_private[i];
            }
            rem = {};
            // The arrival the read looks up at a patch is the WHOLE arrival, each light once: the field's
            // (S_x in + S_z z, with the correction, once) and the light that ARRIVED by lines, which is
            // RECORDED where it is laid, not recovered from a deposit by a division: `incident`,
            // what the lamp side's receiver accumulated from `Receiver::add_incident` (the lamp end's
            // lines at their first events and at the later events of continued lines; the lamp is the
            // solve's initial value), and `relation_incident`, its twin for the relation's landing
            // (the light that arrives by lines, in no right-hand side); both by the cell's private
            // unknowns, both before the response, neither holding the correction's source (the field's
            // arrival has it) nor any emission (an emission leaves a side, it is never incident). Over
            // the patch's measure. The solved field holds all the light, so the read takes nothing
            // beside this at an event it reads from the field. A channel with albedo 0 has a known
            // arrival like any other: nothing is divided.
            const std::span<const Colour>& rhs = v.right_hand_sides.at(0);
            const std::span<const Colour>& landed = v.relation_landed.at(0);
            (*v.products)["flight_exit_delta"] = std::move(exit_delta);
            const std::span<const Colour>& incident = v.incident.at(0);
            const std::span<const Colour>& landed_incident = v.relation_incident.at(0);
            for (int a = 0; a < t.arriving; ++a) {
                // (a patch with no measure has no irradiance: 0, not infinity)
                const Real inv_area = t.area[static_cast<std::size_t>(a)] > 0.0
                                          ? Real(1.0 / t.area[static_cast<std::size_t>(a)])
                                          : Real(0.0);
                Colour& f = field[static_cast<std::size_t>(a)];
                f = inv_area * f;
                // A uniform side's arrival is one state: the incident light recorded on its unknown. A
                // side of squares has its laid light as LEAVING light (after the law), the product
                // `leaving_landed` below.
                if (!v.after_first.empty() && !t.uniform[a]) {
                    // Only the field arrives in these directional states. The relation
                    // deposits leaving flux, handled separately by directional_landed.
                    indirect[a] = inv_area * indirect[a];
                }
                if (t.uniform[static_cast<std::size_t>(a)] != 0) {
                    const std::size_t l = static_cast<std::size_t>(t.leaving_of[static_cast<std::size_t>(a)]);
                    if (!v.after_first.empty()) {
                        const Colour val = v.after_first[0][l], r0 = v.first_rel[0][l];
                        indirect[a] = inv_area * (indirect[a] + val + (landed_incident[l] - r0));
                    }
                    f = f + inv_area * (incident[l] + landed_incident[l]);
                }
            }
            // The flux laid on the leaving states of a side of squares (the whole right-hand side and
            // what the relation landed) is LEAVING light (after the law): no arrival is recoverable
            // from it. As radiance (the flux of the state over the patch's area and the square's
            // projected solid angle, held at one value a square) it is the product `leaving_landed`,
            // by leaving unknown, 0 on a uniform side (whose laid light is in `arrival_field`); a row
            // event on a side of squares reads it.
            std::vector<Colour> leaving_landed(landed.size());
            const Real unit = static_cast<Real>(state->patches->square_count()) / PI;
            for (int a = 0; a < t.arriving; ++a) {
                if (t.uniform[static_cast<std::size_t>(a)] == 0) {
                    const std::size_t l = static_cast<std::size_t>(t.leaving_of[static_cast<std::size_t>(a)]);
                    leaving_landed[l] = t.area[static_cast<std::size_t>(a)] > 0.0
                                            ? (unit / t.area[static_cast<std::size_t>(a)]) * (rhs[l] + landed[l])
                                            : Colour{};
                }
            }
            (*v.products)["leaving_landed"] = std::move(leaving_landed);
            (*v.products)["neighbours"] = state->neighbours;
            (*v.products)["correction_private"] = std::move(corrected.priv);
            (*v.products)["omitted_first_rays"] = std::move(corrected.first_rays);
            // Formula exits consist solely of KEPT E_x and private E_z.
            (*v.products)["correction_out_other"] = std::vector<Colour>(corrected.out.size());
            (*v.products)["correction_out"] = std::move(corrected.out);
            (*v.products)["correction_out_private"] = std::move(corrected.out_private);
            std::vector<Colour> slopes(static_cast<std::size_t>(2 * t.arriving));
            std::vector<Colour> grad(v.after_first.empty() ? 0 : 2 * t.arriving);
            if (state->correction) {
                arrival_pair(
                    parallel, [&] { state->patches->arrival_slopes(field, &slopes); },
                    [&] {
                        if (!v.after_first.empty())
                            state->patches->arrival_slopes(indirect, &grad);
                    });
            }
            // The projected solid angle of a hemisphere is pi. A smooth-normal
            // diffuse side holds exiting flux per direction, not irradiance.
            std::vector<Colour> exit_mean;
            for (int i = 0; i < state->patches->count(); i++) {
                const auto& patch = state->patches->patch(i);
                if (!patch.diffuse_average || !(patch.area > 0))
                    continue;
                if (exit_mean.empty())
                    exit_mean.resize(state->patches->count());
                const int j = state->patches->leaving_first(i);
                Colour flux{};
                for (int d = 0; d < state->patches->square_count(); d++)
                    flux = flux + z.at(j + d);
                exit_mean[i] = (Real(1) / (PI * patch.area)) * flux;
            }
            (*v.products)["diffuse_exit_mean"] = std::move(exit_mean);
            (*v.products)["slopes"] = std::move(slopes);
            (*v.products)["scattered_arrival"] = std::move(indirect);
            (*v.products)["scattered_slopes"] = std::move(grad);
            (*v.products)["arrival_field"] = std::move(field);
            const Real arrival_seconds =
                std::chrono::duration<Real>(std::chrono::steady_clock::now() - arrival_start).count();
            std::lock_guard<std::mutex> lock(ledger_mutex);
            the_ledger.arrival_seconds += arrival_seconds;
            the_ledger.arrival_worst_seconds = std::max(the_ledger.arrival_worst_seconds, arrival_seconds);
            the_ledger.arrival_callbacks += 1;
        };
        cell.callbacks.add("arrival", arrival);
        // Before the solve: the frame says which private unknowns nothing can ever put light on (the
        // structurally dark ones), and the patches' supports are fixed by it (PatchSet::fix_support):
        // a reconstruction never reaches across the border of what can be lit and what cannot.
        Callback support;
        support.when = CallbackWhen::BEFORE_SOLVE;
        // Only the arrival callback and later reads need the rebuilt supports.
        support.independent = true;
        support.takes = {CallbackTakes::DARK};
        support.isolate_solve_cache = [state]() {
            if (!state->fixable) {
                throw std::logic_error("formula cell: a repeat before its operator");
            }
            // Isolate both the stencils and the parallel table's output vector.
            struct Saved {
                std::shared_ptr<State> cell;
                detail::PatchSet::Support patches;
                std::vector<Colour> neighbours;
                std::vector<char> dark;
                Real edge = 0;
                bool fixed = false;

                explicit Saved(const std::shared_ptr<State>& s) : cell(s), patches(s->fixable->initial_support()) {
                    exchange();
                }
                ~Saved() { exchange(); }
                void exchange() noexcept {
                    cell->fixable->swap_support(patches);
                    cell->neighbours.swap(neighbours);
                    cell->support_dark.swap(dark);
                    std::swap(cell->support_edge, edge);
                    std::swap(cell->support_fixed, fixed);
                }
            };
            auto saved = std::make_shared<Saved>(state);
            // Restore the unmasked table produced at binding, outside solve time.
            // support_fixed stays false. The timed callback must still build the
            // dark-dependent table. The OpenMP loop joins before either swap.
            state->fixable->neighbour_table(&state->neighbours);
            return saved;
        };
        support.run = [state](CellVectors& v) {
            if (!state->fixable) {
                throw std::logic_error("formula cell: the support before its operator");
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<char> dark(v.dark_private.at(0).begin(), v.dark_private.at(0).end());
            // fix_support and neighbour_table are functions of the dark set alone (every support is rebuilt from the
            // shape): the same dark set as the last call leaves both as they are.
            const Real edge = numerics().component_edge;
            const bool same = state->support_fixed && edge == state->support_edge && dark == state->support_dark;
            if (!same) {
                // Invalid until both the supports and the table are rebuilt (a throw leaves it invalid).
                state->support_fixed = false;
                state->support_dark.clear();
                state->fixable->fix_support(dark);
                state->fixable->form_charts();
                state->fixable->neighbour_table(&state->neighbours);
                state->support_dark = std::move(dark);
                state->support_edge = edge;
                state->support_fixed = true;
            }
            if (std::getenv("BOLT_SUPPORT_TIMES") != nullptr) {
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "SUPPORT_TIMES cell=%s ms=%.1f reused=%d\n", state->name.c_str(), ms,
                             same ? 1 : 0);
            }
        };
        cell.callbacks.add("support", support);
        const std::vector<std::string> names = cell.callbacks.product_names();
        state->product_field = static_cast<int>(std::find(names.begin(), names.end(), "arrival_field") - names.begin());
        state->product_landed =
            static_cast<int>(std::find(names.begin(), names.end(), "leaving_landed") - names.begin());
        state->product_slopes = static_cast<int>(std::find(names.begin(), names.end(), "slopes") - names.begin());

        // The ray part: the triangle kind's. The BRANCHES of an event's response (its lines whose
        // direction does not depend on the law's numbers) go on as lines; the part with a density
        // is written into the field and followed by no line: for light a row on the patch's
        // leaving unknowns, for radiance the reconstruction's row on `arrival_field`.
        const RayPart base = cell.rays;
        const auto inner = [state, base](const Line& line, Receiver& row, RayUse use) {
            const auto* direct = use == RayUse::KEPT ? &state->base_walk : nullptr;
            Answer a = direct && direct->answer ? direct->answer(line, row) : base.answer(line, row);
            if (!state->patches) {
                return a;
            }
            const State& st = *state;
            const detail::PatchSet& patches = *st.patches;
            const bool light = line.carries == Line::Carries::LIGHT;

            // The medium (9.5): along the line from its start to its end (the surface it meets,
            // the face it leaves by) the collided part is written in the field at once, as a row
            // on the boxes it crosses (the expectation of the collision: no draw, no walk), and
            // the surface's row at its end carries the weight e^(-sigma_t L) (the expectation of
            // the line's passage); the lines themselves are drawn by `answer` below.
            Real through = 1.0;
            const Real sigma = patches.sigma();
            // Inside a closed solid that transmits the region's medium does not exist: no passage
            // weight, no collision row (the solid's own medium is the law's).
            if (sigma > 0.0) {
                const Vec3 start = line.start == Line::Start::ENTER
                                       ? st.lines.geometry.faces[static_cast<std::size_t>(line.face)].point(line.st)
                                       : line.origin;
                const Real length = std::max<Real>(a.distance, 0.0);
                // The passage has the optical length the row has: the segment's length less its
                // intervals inside a closed solid that transmits (write_medium_row's own rule).
                std::vector<std::pair<Real, Real>> solids;
                st.solid_intervals(start, line.direction, length, &solids);
                Real inside = 0.0;
                for (const auto& interval : solids) {
                    inside += std::max<Real>(0.0, std::min(length, interval.second) - interval.first);
                }
                through = std::exp(-sigma * std::max<Real>(length - inside, 0.0));
                CountingRow counting(row);
                st.write_medium_row(start, line.direction, length, line.weight, light, counting);
                a.segment_row_items = counting.count;
            }
            // A walk that uses the rows: the line goes on with the weight e^(-sigma_t L) of the
            // passage, no draw (its collided part is the row); a walk by lines alone is given the
            // collisions by lines (the answer below) and its lines go on with the weight they had.
            const Real passage = line.rows ? through : 1.0;
            if (a.kind == Answer::Kind::PASS) {
                a.weight = passage * a.weight;
            } else if (a.kind == Answer::Kind::EMIT) {
                a.radiance = passage * a.radiance;
            } else if (a.kind == Answer::Kind::ENDED) {
                // A line ended by the work budget books the weight it had at its end: the medium's
                // passage up to there (the other answers' weights are scaled the same way).
                a.unresolved = passage * a.unresolved;
            }
            if (a.kind != Answer::Kind::EVENT) {
                return a;
            }
            if (a.value) {
                a.value = passage * *a.value;
            }
            a.handle.carried = passage;
            const Colour carried = through * line.weight;
            const int piece = static_cast<int>(a.visibility.key);
            const Piece& pc = st.pieces[static_cast<std::size_t>(piece)];
            int entry_piece = -1;
            if (pc.face >= 0) {
                // The entry the line is in at the face: an in-entry when it enters the cell there,
                // an out-entry when it comes from inside (the locator says which numbering).
                bool leaves = false;
                const int in = st.locator->find(
                    pc.face, st.lines.geometry.faces[static_cast<std::size_t>(pc.face)].coords(a.point), line.direction,
                    &leaves);
                entry_piece = in < 0   ? -1
                              : leaves ? st.entries->out_ref[static_cast<std::size_t>(in)].piece
                                       : st.entries->in_ref[static_cast<std::size_t>(in)].piece;
            }
            const int side = a.visibility.side;
            const int p = patches.find(piece, side, a.point, entry_piece);
            const int n = a.lines;
            if (st.counts.report) {
                ++st.events;
                if (p < 0) {
                    ++st.events_no_patch;
                    if (pc.face >= 0 && side < 0) {
                        ++st.events_back_in_face;
                    } else if (pc.face >= 0 && entry_piece < 0) {
                        ++st.events_no_entry;
                    } else if (pc.face >= 0) {
                        ++st.events_border;
                    } else {
                        ++st.events_other;
                    }
                    std::lock_guard<std::mutex> guard(st.no_patch_lock);
                    if (st.no_patch_shown < 6) {
                        ++st.no_patch_shown;
                        char buf[512];
                        std::snprintf(buf, sizeof buf,
                                      "    event at no patch: piece %d (face %d), side %+d, entry piece %d, line start "
                                      "%d, point (%.6f %.6f %.6f), direction (%.4f %.4f %.4f)\n",
                                      piece, pc.face, side, entry_piece, static_cast<int>(line.start),
                                      double(a.point.x), double(a.point.y), double(a.point.z), double(line.direction.x),
                                      double(line.direction.y), double(line.direction.z));
                        st.no_patch_text += buf;
                    }
                }
            }
            if (p < 0) {
                // No patch holds the point: the answer is the base's own, with the base's lines and
                // their numbering (the handle names no split: `line` gives the base's line i).
                return a;
            }
            a.handle.lines = n;
            // A directional patch takes its texture from the law's decoded event.
            Colour rho{};
            if (!st.joint || patches.patch(p).uniform) {
                const auto& triangle = st.scene->triangles[static_cast<std::size_t>(pc.triangle)];
                rho = base_colour(*st.scene, pc.triangle, detail::barycentric(triangle.p, a.point + st.world_origin));
            }
            if (patches.patch(p).uniform) {
                a.lines = 0;
                if (light) {
                    // The light a line carries is put on the patches in the TABLES' BASIS: the
                    // tables are made with the patches' indicator functions and balanced to their
                    // areas, so the unknown of a patch is its mean (its measure the area) and the line's
                    // light belongs to the patch it covers. HIT: the whole to the patch hit.
                    // FOOTPRINT (the default): a line with a beam is split among the patches of the
                    // same connected surface, side and material by the overlap of its footprint with
                    // each (State::footprint_shares), so that a lattice of lines against the patches'
                    // lattice does not beat into a grid, with the measure still the area; a line with
                    // no beam is HIT. The read's reconstruction is NOT the transpose of this: it is a
                    // post-process of the patch means.
                    // WHERE the line's light is put: the patches and the share of it each takes (the shares sum
                    // to one). The row (after the response) and the INCIDENT light (the light that arrives,
                    // before the response) are written from this one list, so that they follow the same
                    // distribution over the patches whatever the setting.
                    if (use == RayUse::KEPT && st.counts.deposit != FormulaCounts::Deposit::WEIGHTS) {
                        // Kept packets have no footprint. The sole share is the hit itself.
                        const Unknown laid{{SetKind::PRIVATE, 0}, patches.leaving_first(p)};
                        row.add(laid, rho * carried);
                        row.add_incident(laid, carried);
                        return a;
                    }
                    std::vector<std::pair<int, Real>> where;
                    if (st.counts.deposit == FormulaCounts::Deposit::FOOTPRINT) {
                        st.footprint_shares(line, a, p, &where);
                    } else if (st.counts.deposit == FormulaCounts::Deposit::WEIGHTS) {
                        // WEIGHTS, a comparison value that mixes in a SECOND basis: the reconstruction's
                        // weights over the patch and its neighbours on the same connected surface
                        // (non-negative, summing to one over the support: the energy is the same), within
                        // the border of one part of a face; the unknown's measure is then the integral of
                        // the weight (Patch::measure of a set made by weights), so that a uniform light
                        // gives a uniform field in that basis, which the tables are not made in. A
                        // neighbour that is a side of squares has no arrival to hold this light: its
                        // weight goes to the others by normalising over the uniform ones.
                        std::vector<std::pair<int, Real>> support;
                        patches.row_reconstruction(p, a.point, &support);
                        Real held = 0.0;
                        for (const auto& [r, w] : support) {
                            held += patches.patch(r).uniform ? w : Real(0.0);
                        }
                        if (held > 0.0) {
                            for (const auto& [r, w] : support) {
                                if (patches.patch(r).uniform) {
                                    where.push_back({r, w / held});
                                }
                            }
                        }
                    }
                    if (where.empty()) {
                        // HIT, a line with no beam, or no patch to share with: the whole to the patch hit.
                        where.push_back({p, Real(1.0)});
                    }
                    for (const auto& [r, share] : where) {
                        const Unknown laid{{SetKind::PRIVATE, 0}, patches.leaving_first(r)};
                        // The albedo the share of the light is laid with: the row's weight on patch r is
                        // the albedo AT THE PART OF THE FOOTPRINT ON r. The patch hit has the albedo at
                        // the hit point, a one-point sample of its part (exact in expectation for a line
                        // that falls inside the patch; at a TEXTURED SEAM, where the footprint reaches
                        // across a change of colour, the sample is the colour of the hit side only, so it
                        // is NOT used for the part on another patch). A
                        // patch the footprint reaches but the line did not hit takes its OWN MEAN albedo
                        // (Patch::rho, the area mean of the base colour), the albedo B of its own column
                        // holds, so no light is laid on r with the colour of another patch; the cost is that
                        // on r the texture is the patch's mean, not the part's.
                        const Colour albedo_on = r == p ? rho : patches.patch(r).rho;
                        row.add(laid, share * (albedo_on * carried));
                        row.add_incident(laid, share * carried);
                    }
                } else {
                    a.flight_diffuse_row = !a.segment_row_items && !a.value && !st.patches->sigma();
                    a.flight_chart = patches.patch(p).chart;
                    a.repeatable_event = a.flight_diffuse_row && !a.lines && !a.handle.narrow;
                    // The LINEAR reconstruction (5.5): the weights phi_r on `arrival_field` and
                    // phi_r (x - c_r) on `slopes`, so that a linear field is read exactly. It is the
                    // read's own post-process of the patches' means, not the transpose of the deposit.
                    std::vector<detail::PatchSet::Node> nodes;
                    patches.reconstruction_nodes(p, a.point, &nodes);
                    for (const detail::PatchSet::Node& n : nodes) {
                        const Colour weight = (n.phi / PI) * (rho * carried);
                        row.add({{SetKind::PRODUCT, st.product_field}, patches.arriving_first(n.patch)}, weight);
                        if (st.counts.order > 0 && (n.dx != 0.0 || n.dy != 0.0)) {
                            row.add({{SetKind::PRODUCT, st.product_slopes}, 2 * patches.arriving_first(n.patch)},
                                    n.dx * weight);
                            row.add({{SetKind::PRODUCT, st.product_slopes}, 2 * patches.arriving_first(n.patch) + 1},
                                    n.dy * weight);
                        }
                    }
                }
                return a;
            }
            // The response's split BY SCALE (5.5, formulation 9.1): the density lines whose lobe is
            // narrower than a direction square go on as the lines of their regular lattice (shifted
            // by the line's own key, so that neighbouring pixels do not share one set of directions:
            // grain, not copies); the wide ones are the field's, read and written through the
            // bilinear tent over the squares.
            std::uint32_t narrow = 0;
            int narrow_lines = 0;
            static thread_local detail::WalkResponse scratch;
            auto* walk = direct && direct->line && !st.counts.report ? &scratch : nullptr;
            detail::Response response = detail::respond_by_scale(
                base, a.handle, n, st.counts.l_u, st.lines.geometry.K, patches.patch(p).frame.m, nullptr, &narrow,
                &narrow_lines, st.lobe ? &st.lobe : nullptr, nullptr, st.joint ? &st.joint : nullptr, walk, direct,
                st.counts.report || st.counts.fine_reference > 0 || !lean_answer());
            a.handle.narrow = narrow;
            if (narrow != 0) {
                const std::uint64_t key = flight_key(line, a.point);
                a.handle.shift = {keyed_uniform(key, 0, 0, PURPOSE_LATTICE_U),
                                  keyed_uniform(key, 0, 0, PURPOSE_LATTICE_V)};
            }
            const int branches = (st.joint || walk)
                                     ? response.branch_slots
                                     : static_cast<int>(detail::split_law(base, a.handle, n).branches.size());
            a.lines = branches + narrow_lines * st.counts.l_u * st.counts.l_u;
            a.handle.lattice = narrow_lines * st.counts.l_u * st.counts.l_u;
            a.flight_directional_row =
                !light && !a.lines && !a.segment_row_items && !a.value && !patches.sigma() && !response.density.empty();
            a.flight_chart = patches.patch(p).chart;
            a.repeatable_event = a.flight_directional_row && !a.handle.narrow;
            if (a.flight_directional_row && patches.patch(p).chart >= 0 &&
                std::all_of(response.density.begin(), response.density.end(),
                            [&](const auto& d) { return (dot(d.direction, pc.frame.m) >= 0 ? 1 : -1) == side; }) &&
                row.project(patches.patch(p).chart, a.point, -1.0 * line.direction, carried, response.density))
                return a;
            const Real unit = static_cast<Real>(patches.square_count()) / PI;
            std::vector<std::pair<int, Real>> support;
            if (!light) {
                // The light the relation landed on this side's leaving states, toward the line's
                // origin: the leaving state of the square the reversed line leaves in, through the
                // same reconstruction over the neighbouring patches (a read of one value a square).
                patches.reconstruction(p, a.point, &support);
                for (const auto& [r, w] : support) {
                    const int s = patches.patch(r).uniform ? -1 : patches.leaving_state(r, -1.0 * line.direction);
                    if (s >= 0) {
                        row.add({{SetKind::PRODUCT, st.product_landed}, s}, w * carried);
                    }
                }
            }
            const auto mean_of = [](const Colour& c) { return (c.x + c.y + c.z) / 3.0; };
            if (st.counts.report && light) {
                Real lines_weight = 0.0;
                for (const detail::LawLine& d : response.branches) {
                    lines_weight += mean_of(d.weight);
                }
                for (const detail::LawLine& d : response.narrow) {
                    lines_weight += mean_of(d.weight);
                }
                st.ev_total += mean_of(response.branch_sum + response.budget) * mean_of(carried);
                st.ev_lines += lines_weight * mean_of(carried);
            }
            std::vector<std::pair<int, Real>> tent;
            int reconstructed = p;
            if (st.joint && !response.density.empty()) {
                tent.reserve(4);
            }
            for (const detail::LawLine& d : response.density) {
                const int out_side = dot(d.direction, pc.frame.m) >= 0.0 ? 1 : -1;
                const int q = out_side == side ? p : patches.find(piece, out_side, a.point, -1);
                if (q < 0) {
                    // No patch on the far side (a one-sided surface's back, a point no patch holds): the line has
                    // nowhere to go.
                    if (st.counts.report) {
                        (light ? st.ev_rows_dropped : st.ev_radiance_dropped) += mean_of(d.weight * carried);
                    }
                    continue;
                }
                const Colour weight = d.weight * carried;
                static thread_local std::vector<std::pair<int, Real>> cached_states;
                std::vector<std::pair<int, Real>> local_states;
                auto& states = walk ? cached_states : (st.joint ? tent : local_states);
                if (light) {
                    if (st.counts.direction_tent) {
                        patches.law_tent(q, d.direction, true, d.cosine_slot, &states);
                    } else {
                        states.clear();
                        const int l = patches.leaving_state(q, d.direction);
                        if (l >= 0) {
                            states.push_back({l, 1.0});
                        }
                    }
                    if (st.joint && !st.counts.report) {
                        row.add_scaled({SetKind::PRIVATE, 0}, states, weight);
                        continue;
                    }
                    Real placed = 0.0;
                    for (const auto& [l, tw] : states) {
                        row.add({{SetKind::PRIVATE, 0}, l}, tw * weight);
                        placed += tw;
                    }
                    if (st.counts.report) {
                        st.ev_rows_states += placed * mean_of(weight);
                        st.ev_rows_dropped += (1.0 - placed) * mean_of(weight);
                    }
                } else {
                    // The landed row already made this reconstruction at the same point.
                    if (!st.joint || q != reconstructed) {
                        patches.reconstruction(q, a.point, &support);
                        reconstructed = q;
                    }
                    for (const auto& [r, w] : support) {
                        if (st.counts.direction_tent) {
                            patches.law_tent(r, d.direction, false, d.cosine_slot, &states);
                        } else {
                            states.clear();
                            const int s0 = patches.arriving_state(r, d.direction);
                            if (s0 >= 0) {
                                states.push_back({s0, 1.0});
                            }
                        }
                        if (st.joint) {
                            const Real scale = patches.patch(r).uniform ? Real(1.0 / PI) : unit;
                            for (auto& state : states) {
                                state.second = w * state.second * scale;
                            }
                            row.add_scaled({SetKind::PRODUCT, st.product_field}, states, weight);
                            continue;
                        }
                        for (const auto& [s, tw] : states) {
                            row.add({{SetKind::PRODUCT, st.product_field}, s},
                                    (w * tw * (patches.patch(r).uniform ? Real(1.0 / PI) : unit)) * weight);
                        }
                    }
                }
            }
            if (walk) {
                response.density.swap(walk->density);
            }
            return a;
        };
        // The lines of the medium's collisions (9.5, the line form of the collided part), for a
        // walk by lines alone (`Line::rows` false; a walk that uses the rows is answered with no
        // draw above): a line that flies in the medium collides where its free flight, drawn for
        // the line's own key with the exact density sigma_t e^(-sigma_t t), ends before the line's
        // first meeting; the collision is then the line's event (a handle that holds the point
        // and the direction), with the one line the phase function draws (weight: the albedo). A
        // line that meets its surface or leaves first goes on with the weight it had (the
        // weights of a line drawn this way are in expectation the collided part and e^(-sigma_t
        // L) of (VOL)).
        const Real sigma_medium = medium != nullptr ? medium->extinction : 0.0;
        const auto outer = [state, inner, sigma_medium](const Line& given, Receiver& row,
                                                        RayUse use = RayUse::GENERAL) {
            Line line = given;
            if (line.start == Line::Start::LEAVE && line.handle.collision) {
                line.start = Line::Start::INSIDE;
            }
            Answer a = inner(line, row, use);
            // The medium's free flight is the ray form's own (the closed solids' intervals come from the
            // pieces the cell was made over, the flight from the line's key): it needs no patches, so a
            // cell whose field form was never expressed (a bare carrier, path tracing under the cell
            // contract) answers the same.
            if (line.rows || !(sigma_medium > 0.0)) {
                return a;
            }
            const Vec3 start = line.start == Line::Start::ENTER
                                   ? state->lines.geometry.faces[static_cast<std::size_t>(line.face)].point(line.st)
                                   : line.origin;
            // The free flight is drawn in OPTICAL length (the medium does not exist inside a closed solid
            // that transmits): its geometric distance is the optical one plus the solids' intervals before it.
            Real flight = flight_distance(keyed_uniform(flight_key(line, start), 0, 0, PURPOSE_FLIGHT), sigma_medium);
            std::vector<std::pair<Real, Real>> solids;
            state->solid_intervals(start, line.direction, std::max<Real>(a.distance, 0.0), &solids);
            for (const auto& interval : solids) {
                if (flight < interval.first) {
                    break;
                }
                flight += interval.second - interval.first;
            }
            if (!(flight < a.distance)) {
                return a;
            }
            Answer c;
            c.kind = Answer::Kind::EVENT;
            c.distance = flight;
            c.point = start + flight * line.direction;
            c.handle = collision_handle(c.point, line.direction);
            c.lines = 0;
            c.visibility = {c.point, {}, {}, 1, 0};
            return c;
        };
        // A tap (answer_tap.hpp) sees the answer when a program installs one; none by default.
        auto answer = [outer, state](const Line& line, Receiver& row, RayUse use = RayUse::GENERAL) {
            if (AnswerTap* tap = answer_tap()) {
                return tap->call(state.get(), state->patches != nullptr, state->support_fixed, line, row,
                                 [&](const Line& l, Receiver& r) { return outer(l, r, use); });
            }
            return outer(line, row, use);
        };
        // The answer's tables in plain data (answer_batch.hpp): the base's meeting, the entry locator, the patches. A
        // medium, or the deposit by weights, leaves the cell uncovered; no patches yet: the base's tables alone (the
        // answer is then the base's).
        cell.rays.tables = [state, base_tables = base.tables, sigma_medium]() -> std::shared_ptr<const AnswerTables> {
            if (!base_tables) {
                return nullptr;
            }
            const std::shared_ptr<const AnswerTables> made = base_tables();
            if (!made) {
                return nullptr;
            }
            const bool base_covered = made->covered;
            auto* draft = answer_detail::AnswerExport::current;
            auto t = draft && draft->meeting == made && made.use_count() == 2 ? std::move(draft->meeting)
                                                                              : std::make_shared<AnswerTables>(*made);
            t->id = state.get();
            if (sigma_medium > 0.0) {
                t->covered = false;
            }
            if (!state->patches || !state->locator || !state->entries) {
                return t;
            }
            if (state->patches->sigma() > 0.0 || state->counts.deposit == FormulaCounts::Deposit::WEIGHTS) {
                t->covered = false;
            }
            t->formula = true;
            t->deposit_hit = state->counts.deposit == FormulaCounts::Deposit::HIT;
            t->product_field = state->product_field;
            t->product_slopes = state->product_slopes;
            t->order = state->counts.order;
            state->locator->export_to(t.get());
            state->patches->export_find(t.get());
            if (auto* light = answer_detail::light_export; light && light->extended && sigma_medium > 0) {
                if (base_covered && state->counts.deposit != FormulaCounts::Deposit::WEIGHTS &&
                    light->capture_fog(*state->patches, int(t->planes.size()), bool(state->solid_index))) {
                    t->covered = true;
                    if (light->fog.solid && light->glass.ior > 0)
                        light->fog.single_body =
                            std::all_of(state->pieces.begin(), state->pieces.end(), [&](const auto& pc) {
                                return pc.face < 0 && pc.mesh == state->pieces.front().mesh;
                            });
                }
            }
            if (answer_detail::light_export)
                answer_detail::light_export->capture(*state->patches);
            if (state->lobe) {
                detail::export_answer_laws(*t, *state->scene, state->pieces, state->world_origin, state->counts,
                                           state->product_landed);
            }
            return t;
        };
        // The i-th line: a branch of the response as the kind gives it; the line after them draws
        // the density part, one of its lines by the first number (each of the nd lines with
        // weight nd times its own). A collision's line is the phase function's draw.
        const Colour albedo = medium != nullptr ? medium->albedo : Colour{};
        const Real phase_g = medium != nullptr ? medium->g : 0.0;
        const int l_u = counts.l_u;
        // THE WIDE PART OF AN EVENT'S RESPONSE toward a direction or a point: what the cell's field-law line stands
        // for (the line `lines` of the answer, drawn below). The event's density lobes are narrow (a lattice of public
        // slots, answered by `line_kernel`) or wide (the field's; the field-law line draws one of them by the first
        // number, each 1 / nd); the field-law term of the base's kernel (the diffuse term) is the law's line n, which
        // is wide whatever the material. `k.value` is the sum of the wide lobes' responses (cosine, coverage, coat and
        // volume each once: the base's kernel for the line n, the law's own lobe response `lobe_kernel` for each
        // other wide lobe) and `k.density` the density with which that line draws the direction: the mean of the wide
        // lobes' own densities. With the line n alone wide (nd = 1: a Lambert, a mirror, a glass, a rough surface whose
        // lobes are all narrow) it is the base's result untouched. `complete` is false where a wide lobe has no
        // continuous response the law can give (nothing is then claimed whole). The narrow lobes are NOT in it: the
        // width decision is the bit `h.narrow`, read here and by `line_kernel` and `line` alike.
        struct WideResponse {
            KernelValue k;
            int lobes = 1;
            bool complete = true;
        };
        const auto narrow_bit = [](const Handle& h, int t) {
            return t < 32 && ((h.narrow >> static_cast<unsigned>(t)) & 1u) != 0;
        };
        // Every ray slot is marked narrow and the field line is wide. This determines the
        // complete split from the handle alone, even for the common case of no ray slots.
        const auto all_narrow = [fast = bool(lattice)](const Handle& h) {
            return fast && h.lines >= 0 && h.lines < 32 && h.narrow == (std::uint32_t(1) << h.lines) - 1;
        };
        // The lines the field-law line draws: the density lobes with no narrow bit. The field-law line n is one of them
        // unless it stands for nothing (a law whose line n has the budget 0 in every channel: a mirror's, a glass's,
        // the frosted dielectric's, a pure metal's) while another wide lobe is there: it would take its share of the
        // draws at weight 0, and its own density (the cosine law) is not one the base's kernel gives for such a law, so
        // the mixture would not be the density the line draws with. With the line n alone the event is as it was.
        const auto wide_set = [lobe, narrow_bit, fast = bool(lattice)](const Handle& h, int n,
                                                                       const std::vector<int>& density,
                                                                       std::vector<int>& wide, bool kept) {
            wide.clear();
            for (const int t : density) {
                if (!narrow_bit(h, t)) {
                    wide.push_back(t);
                }
            }
            if (wide.size() > 1 && lobe) {
                Colour budget{};
                static thread_local std::vector<Colour> cached_raw;
                std::vector<Colour> local_raw;
                auto& raw = kept ? cached_raw : local_raw;
                raw.clear();
                static const std::vector<Vec2> single{Vec2{0.5, 0.5}}, empty;
                const auto& numbers = fast ? empty : single;
                if (lobe(h, n, numbers, &budget, &raw, nullptr, 0) &&
                    !(budget.x > 0.0 || budget.y > 0.0 || budget.z > 0.0)) {
                    wide.erase(std::remove(wide.begin(), wide.end(), n), wide.end());
                }
            }
        };
        const auto wide_response = [base, lobe_kernel, wide_set, all_narrow](const Handle& h, const Toward& to,
                                                                             const std::vector<int>* known = nullptr) {
            WideResponse out;
            out.k = base.kernel(h, to);
            const int n = h.lines;
            if (h.collision || n <= 0 || all_narrow(h)) {
                return out;
            }
            std::vector<int> local_wide;
            if (!known) {
                const auto split = detail::split_law(base, h, n);
                wide_set(h, n, split.density, local_wide, false);
            }
            const auto& wide = known ? *known : local_wide;
            out.lobes = static_cast<int>(wide.size());
            if (wide.size() == 1 && wide.front() == n) {
                return out;
            }
            const Vec3 w = out.k.leaving.direction;
            // (the line n, where it is drawn, is the base's term; where it stands for nothing it is not in `wide`
            // and the lobes alone are the response)
            const bool field_line = wide.back() == n;
            Colour value = field_line ? out.k.value : Colour{};
            Real density = field_line ? out.k.density : Real(0.0);
            for (const int t : wide) {
                if (t == n) {
                    continue;
                }
                LobeKernel lobe;
                if (!lobe_kernel || !lobe_kernel(h, t, w, &lobe)) {
                    out.complete = false;
                    continue;
                }
                value = value + lobe.value;
                density += lobe.density;
            }
            out.k.value = value;
            out.k.density = density / static_cast<Real>(wide.size());
            return out;
        };
        auto line_draw = [state, base, albedo, phase_g, l_u, lobe, wide_response, wide_set, lattice, all_narrow,
                          narrow_bit](const Handle& h, int i, Vec2 u, RayUse use = RayUse::GENERAL) {
            if (h.collision) {
                const Vec3 along = collision_along(h);
                LineDraw d;
                d.origin = collision_point(h);
                d.direction = phase_direction(along, phase_g, u);
                d.weight = albedo;
                d.density = phase(dot(d.direction, along), phase_g);
                return d;
            }
            const auto* direct = use == RayUse::KEPT ? &state->base_walk : nullptr;
            const int n = h.lines;
            if (n < 0) {
                // The base's own line, carrying what the cell's content did to the line on the way.
                LineDraw d = detail::law_draw(base, direct, h, i, u);
                d.weight = h.carried * d.weight;
                return d;
            }
            // When every ray slot is marked narrow there are no branches and the only
            // remaining wide slot is the field line. No probe draws or lists are needed.
            if (all_narrow(h)) {
                const int per = l_u * l_u;
                LineDraw d = i < n * per ? detail::lattice_line(base, lobe ? &lobe : nullptr, h, i / per, l_u, h.shift,
                                                                i % per, &lattice)
                                         : base.line(h, n, u);
                d.weight = h.carried * d.weight;
                return d;
            }
            // A kept EVENT draws exactly i=0..last on this thread before the
            // next answer. Resolve the law once for the whole sequence. Other
            // callers may draw in arbitrary order and always recompute the split.
            const bool kept = use == RayUse::KEPT;
            static thread_local detail::LawSplit cached_split;
            detail::LawSplit local_split;
            auto& split = kept ? cached_split : local_split;
            if (!kept || i == 0) {
                detail::split_into(base, h, n, split, nullptr, direct);
            }
            const int nb = static_cast<int>(split.branches.size());
            if (i < nb) {
                LineDraw d = detail::law_draw(base, direct, h, split.branches[static_cast<std::size_t>(i)], u);
                d.weight = h.carried * d.weight;
                return d;
            }
            // The lattice of a narrow lobe: the lines after the branches, each lattice draw with its
            // share 1 / l_u^2 of the lobe's weight.
            static thread_local std::vector<int> cached_ids;
            std::vector<int> local_ids;
            auto& narrow_ids = kept ? cached_ids : local_ids;
            if (!kept || i == nb) {
                narrow_ids.clear();
                for (const int t : split.density) {
                    if (narrow_bit(h, t)) {
                        narrow_ids.push_back(t);
                    }
                }
            }
            static thread_local std::vector<int> cached_wide;
            std::vector<int> local_wide;
            auto& wide_ids = kept ? cached_wide : local_wide;
            if (!kept) {
                wide_set(h, n, split.density, wide_ids, false);
            }
            const int per = l_u * l_u;
            const int in_lattice = static_cast<int>(narrow_ids.size()) * per;
            if (i < nb + in_lattice) {
                const int k = i - nb;
                const int t = narrow_ids[static_cast<std::size_t>(k / per)];
                // The stored weight of the lattice's draw: its lobe's budget over the lattice (the same
                // total as the table saw, whatever the shift), or the old estimate's share.
                static thread_local detail::LatticeScratch scratch;
                LineDraw d = detail::lattice_line(base, lobe ? &lobe : nullptr, h, t, l_u, h.shift, k % per,
                                                  lattice ? &lattice : nullptr, kept ? &scratch : nullptr, direct);
                d.weight = h.carried * d.weight;
                return d;
            }
            // The line after them: the wide density part drawn as one line, one of its lines by the
            // first number (each of the nd lines with weight nd times its own).
            if (kept) {
                wide_set(h, n, split.density, wide_ids, true);
            }
            const int nd = static_cast<int>(wide_ids.size());
            if (nd == 0) {
                return LineDraw{};
            }
            const Real x = u.x * nd;
            const int t = std::min(nd - 1, static_cast<int>(x));
            LineDraw d = detail::law_draw(base, direct, h, wide_ids[static_cast<std::size_t>(t)], {x - t, u.y});
            // (a draw the law gave no density for, a sample it failed to make, stays a draw of weight 0: its direction
            // is not a direction of the mixture)
            if (nd > 1 && d.density > 0.0) {
                // One wide lobe drawn by 1 / nd, then its own law: the direction's density is the MIXTURE's, the
                // mean of the wide lobes' densities there, and the weight is the whole wide response over it, so
                // that weight x density is the kernel's value (the kernel is what this line stands for), the same
                // expectation as nd times the chosen lobe's own weight.
                const WideResponse r =
                    wide_response(h, Toward{false, d.direction}, (kept || lattice) ? &wide_ids : nullptr);
                if (r.complete) {
                    d.density = r.k.density;
                    d.weight = r.k.density > 0.0 ? (h.carried / r.k.density) * r.k.value : Colour{};
                    return d;
                }
            }
            d.weight = (h.carried * static_cast<Real>(nd)) * d.weight;
            return d;
        };

        // FIELD IN, RAYS OUT: the i-th of n leaving lines of a private unknown (the cell's patches'
        // leaving states, a medium box's): lines of the state's own measure, the lattice rule of its
        // support and its law (formula_leaving.hpp), each with the weight 1 / n (the weights add to
        // what one unit of the state sends out, 1 a channel), and the handle with which `answer`
        // treats a LEAVE line from that place: for a box the collision there; for a patch the cell's
        // own event on the patch's piece (`surface_handle`), the piece's front met at its face for a
        // surface lying in a face, whose line then leaves AT ONCE through that face (the base cell's
        // answer to a LEAVE line from a piece in a face, when the direction looks out of the cell).
        // EVERY draw has a handle the base cell can answer, a draw of weight 0 included: a draw the
        // relation asks for is answered whatever its weight.
        auto leaving = [state, base](const Unknown& unknown, int i, int n, Vec2 u) {
            LeavingDraw out;
            out.direction = {0.0, 0.0, 1.0};
            out.handle = collision_handle(out.origin, out.direction);
            if (!state->patches || unknown.set.kind != SetKind::PRIVATE || unknown.set.index != 0 ||
                unknown.index < 0 || unknown.index >= state->patches->leaving_count() || n < 1) {
                return out;
            }
            const detail::LeavingPlace place =
                detail::leaving_place(*state->patches, state->pieces, unknown.index, i, n, u);
            out.origin = place.origin;
            out.direction = place.direction;
            out.handle = collision_handle(place.origin, place.direction);
            if (!(place.weight > 0.0)) {
                return out;
            }
            if (!place.box) {
                Handle handle;
                if (!surface_handle(base, state->lines.geometry, state->pieces[static_cast<std::size_t>(place.piece)],
                                    place.piece, place.origin, place.normal, place.reach, &handle,
                                    out.geometry_probes)) {
                    // No probe meets the piece (a hole of a partly covered surface at the place, an
                    // occluder in front of it): the line has no event to leave.
                    return out;
                }
                out.handle = handle;
            }
            out.weight = Colour{place.weight, place.weight, place.weight};
            return out;
        };

        cell.rays.set_walk(std::move(answer), std::move(line_draw), std::move(leaving));
        if (medium != nullptr) {
            // The medium takes weight off a segment between its ends: the connection's
            // transmittance has it (the part of the segment inside the region), and a line the cell
            // does not meet no longer leaves as it entered.
            const RayPart plain = cell.rays;
            const Real sigma = medium->extinction;
            cell.rays.transmit = [state, plain, sigma](const LineSegment& segment) {
                const Colour surfaces = plain.transmit(segment);
                // The optical length: the chord inside the region less what lies inside a closed solid that
                // transmits (the medium does not exist there: the tables' own rule along the same segment).
                Real lo = 0.0, hi = 0.0;
                chord_range(state->lines.geometry, segment, &lo, &hi);
                Real optical = std::max<Real>(0.0, hi - lo);
                if (optical > 0.0) {
                    std::vector<std::pair<Real, Real>> solids;
                    state->solid_intervals(segment.origin, segment.direction, segment.length, &solids);
                    for (const auto& interval : solids) {
                        optical -= std::max<Real>(0.0, std::min(hi, interval.second) - std::max(lo, interval.first));
                    }
                }
                const Real t = std::exp(-sigma * std::max<Real>(0.0, optical));
                return t * surfaces;
            };
            // The response of a collision toward a direction or a point: the phase function times
            // the albedo (the kernel of the event a collision is).
            const Colour rho = medium->albedo;
            const Real g = medium->g;
            cell.rays.kernel = [state, plain, rho, g](const Handle& h, const Toward& to) {
                if (!h.collision) {
                    return plain.kernel(h, to);
                }
                const Vec3 along = collision_along(h), point = collision_point(h);
                const Vec3 w = to.is_point ? normalize(to.where - point) : to.where;
                const Real p = phase(dot(along, w), g);
                KernelValue k;
                k.value = p * rho;
                k.density = p;
                k.leaving.origin = point;
                k.leaving.direction = w;
                if (to.is_point) {
                    k.leaving.length = length(to.where - point);
                }
                RayExit exit;
                if (ray_exit(state->lines.geometry, point, w, exit) && !(k.leaving.length < exit.distance)) {
                    k.leaving.face = exit.face;
                    k.leaving.st = exit.st;
                }
                return k;
            };
            cell.abilities.flags &= ~(1u << static_cast<unsigned>(Ability::PASSES_UNCHANGED));
        }
        // THE KERNEL is the response of what has no ray slot: the contract's own sentence (what has no line is in
        // the kernel). At an event with the field form it is the WIDE part (`wide_response`: the base's field-law term
        // and every wide lobe), so that kernel + the sum of the slots' `line_kernel` / carried is the whole
        // continuous response of the law there; a handle with no field form and a collision keep the base's.
        {
            const RayPart whole = cell.rays;
            cell.rays.kernel = [whole, wide_response](const Handle& h, const Toward& to) {
                if (h.collision || h.lines <= 0) {
                    return whole.kernel(h, to);
                }
                return wide_response(h, to).k;
            };
        }
        // The density of the event's field-law line toward a direction (the read's gather asks it at an
        // integrating event): the kernel's value, as a weighted density, which is what the field-law line draws,
        // times what the line carried into the event. Known where every wide lobe of the event answers (a wide lobe
        // the law gives no continuous response for is another line whose density the kernel does not hold: the
        // read takes the cell's lines then).
        {
            const RayPart whole = cell.rays;
            cell.rays.density = [base, whole, wide_response](const Handle& h, Vec3 w) {
                LawDensity out;
                if (h.collision) {
                    out.known = true;
                    out.value = whole.kernel(h, Toward{false, w}).value;
                    return out;
                }
                if (h.lines >= 0) {
                    const WideResponse r = wide_response(h, Toward{false, w});
                    if (!r.complete) {
                        return out;
                    }
                    out.known = true;
                    out.value = h.carried * r.k.value;
                    return out;
                }
                out.known = true;
                out.value = h.carried * base.kernel(h, Toward{false, w}).value;
                return out;
            };
        }
        // THE CONTINUOUS RESPONSE OF A RAY SLOT toward a point or a direction (`RayPart::line_kernel`, 5.1): the
        // back end connects such a lobe to a lamp itself. A slot is supported where it is one of the lattice's
        // slots of a NARROW lobe of the law (the lobe's response is continuous, its lines are fixed directions) or a
        // line of the base's own (a handle the field form was not made for); a branch (a mirror's or a smooth
        // interface's line, the straight pass), a medium's collision and the field-law line are not (nullopt, whatever
        // the direction). Each of the L = l_u^2 slots of a narrow lobe has its share of the ORIGINAL lobe's response,
        // value = carried x the lobe's response / L, and the lobe's own density (not divided by L: it is the density
        // of the continuous law, not of the fixed direction the slot's line has); the L slots add up to the lobe.
        // The base kind's own `line_kernel` answers the base's slots, which are not this cell's public slots (its are
        // numbered by its lattice): the cell never keeps the inherited one, it has its own or none.
        cell.rays.line_kernel = nullptr;
        // Likewise the base's bound of a slot's density (`line_density_bound`) is by the base's own slot numbers: the
        // cell never keeps the inherited one (it gives its own through `lobe_bound_of` or none).
        cell.rays.line_density_bound = nullptr;
        if (lobe_kernel) {
            cell.rays.line_kernel = [base, l_u, lobe_kernel, narrow_bit, all_narrow](
                                        const Handle& h, int i, const Toward& to) -> std::optional<KernelValue> {
                if (h.collision || i < 0) {
                    return std::nullopt;
                }
                int line = -1;
                Real share = 1.0;
                const int n = h.lines;
                if (n < 0) {
                    // The base's own line i of the event, carrying what the cell's content did on the way.
                    line = i;
                } else if (all_narrow(h)) {
                    const int per = l_u * l_u;
                    if (i >= n * per) {
                        return std::nullopt;
                    }
                    line = i / per;
                    share = 1.0 / static_cast<Real>(per);
                } else {
                    const detail::LawSplit split = detail::split_law(base, h, n);
                    const int nb = static_cast<int>(split.branches.size());
                    const int per = l_u * l_u;
                    std::vector<int> narrow_ids;
                    for (const int t : split.density) {
                        if (narrow_bit(h, t)) {
                            narrow_ids.push_back(t);
                        }
                    }
                    const int k = i - nb;
                    if (k < 0 || k >= static_cast<int>(narrow_ids.size()) * per) {
                        return std::nullopt;
                    }
                    line = narrow_ids[static_cast<std::size_t>(k / per)];
                    share = 1.0 / static_cast<Real>(per);
                }
                // The direction (a point's: from the event's own point, as `kernel` has it) and the segment's
                // convention are the base kernel's.
                KernelValue out = base.kernel(h, to);
                const Vec3 w = to.is_point ? normalize(to.where - out.leaving.origin) : to.where;
                LobeKernel lobe;
                if (!lobe_kernel(h, line, w, &lobe)) {
                    return std::nullopt;
                }
                out.value = (h.carried * share) * lobe.value;
                out.density = lobe.density;
                return out;
            };
        }
        // A medium's boxes as gather nodes (the read stores a gather at each box centre: 9.5, 9.3.1) and the handle of
        // a collision there; the answer is empty for a cell with no medium (the patches are made when the cell is
        // expressed).
        cell.rays.collision_handle = [](Vec3 point, Vec3 along) { return collision_handle(point, along); };
        cell.rays.medium_boxes = [state]() {
            MediumBoxes boxes;
            if (!state->patches || !(state->patches->sigma() > 0.0)) {
                return boxes;
            }
            const detail::PatchSet& set = *state->patches;
            boxes.isotropic = true;
            boxes.albedo = set.medium_albedo();
            for (int b = 0; b < set.count(); ++b) {
                const auto& patch = set.patch(b);
                if (!patch.box) {
                    continue;
                }
                boxes.isotropic = boxes.isotropic && patch.uniform;
                boxes.centre.push_back(patch.centroid);
                boxes.first.push_back(set.arriving_first(b));
                const int next = b + 1 < set.count() ? set.arriving_first(b + 1) : set.arriving_count();
                boxes.states.push_back(next - set.arriving_first(b));
            }
            return boxes;
        };
        cell.rays.medium_row = [state](Vec3 origin, Vec3 direction, Real length, Colour weight, Receiver& row) {
            state->write_medium_row(origin, direction, length, weight, false, row);
        };
        cell.declaration.gives = Gives::BOTH;
        // The emitters of the region are the `e` of the kind's equation (EXT-SYS) where every
        // surface that emits is a uniform side (the field form holds the whole source). They are
        // carried by regular PENCILS (a source is regular pencils wherever it can declare them):
        // each emitting piece a lattice of HEMISPHERE pencils about its normal with the cosine law, the
        // groups and the least count ALWAYS declared (the read's maps are one pencil a face bin of the
        // lamp, whichever way the lamp's light enters the solve); the field vectors (`express_source`)
        // and the ray form (`emit`) stay beside them, and the declaration states no preference for
        // either. Any other emitter is carried by its lines.
        if (emits) {
            bool all_uniform = true;
            for (const Piece& pc : state->pieces) {
                const Material& m = scene->materials[static_cast<std::size_t>(pc.material)];
                if (m.emitted.x > 0.0 || m.emitted.y > 0.0 || m.emitted.z > 0.0) {
                    all_uniform =
                        all_uniform && detail::PatchSet::uniform_surface(
                                           *scene, m, scene->triangles[static_cast<std::size_t>(pc.triangle)]);
                }
            }
            if (all_uniform && counts.emitter_points >= 1) {
                // Every emitter of the cell is a pencil's: there is no part of the source that is not a
                // pencil (`emit_rest` empty, `rest_power` 0). `emit` stays the whole of the same
                // emitters' lines (the base cell's), for the back end that does not take pencils.
                cell.source.emit_rest = nullptr;
                cell.source.rest_power = Colour{};
                for (const Piece& pc : state->pieces) {
                    const Material& m = scene->materials[static_cast<std::size_t>(pc.material)];
                    if (!(m.emitted.x > 0.0 || m.emitted.y > 0.0 || m.emitted.z > 0.0)) {
                        continue;
                    }
                    // THE POINTS OF A PIECE: the centres of the p^2 congruent triangles of its edge
                    // subdivision, each a Lambert point (the whole hemisphere about the normal to
                    // the horizon, the cosine law, its power exactly pi x the strength). The count p
                    // is declared at its least (`emitter_points`) and a GENERATOR for any other p is
                    // kept with the piece: the back end sets p from the geometry the piece's own
                    // pilot raster sees (backend/lamp/emitter_points.hpp), since the penumbra's
                    // first-order ramp that joins neighbouring points needs their spacing small
                    // against the distance to the nearest blocker.
                    const Colour emitted = m.emitted;
                    const Vec3 normal = pc.frame.m;
                    const Piece piece = pc;
                    const auto points = [piece, emitted, normal](int p) {
                        const Real piece_area = 0.5 * length(cross(piece.p[1] - piece.p[0], piece.p[2] - piece.p[0]));
                        const Real point_area = piece_area / static_cast<Real>(p * p);
                        const auto point_at = [&](Real b1, Real b2) {
                            return piece.p[0] + (b1 / static_cast<Real>(p)) * (piece.p[1] - piece.p[0]) +
                                   (b2 / static_cast<Real>(p)) * (piece.p[2] - piece.p[0]);
                        };
                        // The spacing of the lattice of points: the longest edge of the piece over p
                        // (the distance between neighbouring points of the edge subdivision).
                        const Real spacing = std::max({length(piece.p[1] - piece.p[0]), length(piece.p[2] - piece.p[1]),
                                                       length(piece.p[0] - piece.p[2])}) /
                                             static_cast<Real>(p);
                        std::vector<SourcePencil> out;
                        const auto declare = [&](Vec3 origin) {
                            SourcePencil pencil;
                            pencil.shape = SourcePencil::Shape::HEMISPHERE;
                            pencil.origin = origin;
                            pencil.axis = normal;
                            // The default HEMISPHERE law declares the cosine exactly.
                            pencil.strength = point_area * emitted;
                            pencil.power = PI * pencil.strength;
                            // The point stands for the patch of the emitter between the lattice's
                            // points: its spacing, the width of the penumbra's ramp.
                            pencil.spacing = spacing;
                            out.push_back(std::move(pencil));
                        };
                        for (int i = 0; i < p; ++i) {
                            for (int j = 0; i + j < p; ++j) {
                                declare(point_at(i + 1.0 / 3.0, j + 1.0 / 3.0));
                                if (i + j + 1 < p) {
                                    declare(point_at(i + 2.0 / 3.0, j + 2.0 / 3.0));
                                }
                            }
                        }
                        return out;
                    };
                    EmitterGroup group;
                    group.first = cell.source.pencils.size();
                    group.longest =
                        std::max({length(pc.p[1] - pc.p[0]), length(pc.p[2] - pc.p[1]), length(pc.p[0] - pc.p[2])});
                    group.centre = (1.0 / 3.0) * (pc.p[0] + pc.p[1] + pc.p[2]);
                    group.axis = normal;
                    group.points = points;
                    for (SourcePencil& pencil : points(counts.emitter_points)) {
                        cell.source.pencils.push_back(std::move(pencil));
                    }
                    group.count = cell.source.pencils.size() - group.first;
                    cell.source.emitter_groups.push_back(std::move(group));
                }
            }
        }
        cell.declaration.costs.lines_a_entry = counts.l_p * counts.l_p * counts.l_d * counts.l_d;
        cell.declaration.premise =
            "the field part is a quadrature of (TAU) with the material's matrix made by the law at "
            "the lines' crossings, over the patches' private unknowns, its measure declared "
            "(nu_hat); the ray part is the line-built kind's with an event's density part written "
            "as a row and its branches kept as lines; a line the cell does not meet passes "
            "unchanged (PASSES_UNCHANGED, as the line-built kind's, unless a medium fills the "
            "region); `arrival_field` is the whole arrival at a patch (the field's and the incident light "
            "recorded where the light was laid, over the patch's measure), so the read of a radiance row "
            "takes nothing beside it; a side of squares' laid light (the right-hand side and the "
            "relation's landing) is `leaving_landed`";
        // THE CERTIFICATE of a diffuse surface point (Ability::DIFFUSE_SURFACE_POINT): asked by an event's handle,
        // decided by the kind's own material record and its patches (formula_certificate.cpp), never inferred; nothing
        // of the answers, the lines or the tables is changed by it. `certify=0` leaves the flag and the callback unset.
        if (counts.certify && state->place) {
            // A statement about every side, independent of any point probes.
            // The optional response data follow the public visibility ordering.
            if (cell.abilities.has(Ability::LENDS_TRIANGLES) && cell.abilities.has(Ability::PASSES_UNCHANGED)) {
                std::vector<Colour> law;
                for (const auto& t : cell.abilities.triangles) {
                    if (t.key >= state->pieces.size()) {
                        break;
                    }
                    const auto& pc = state->pieces[t.key];
                    if (pc.triangle < 0 || pc.material < 0) {
                        break;
                    }
                    const auto& m = state->scene->materials[pc.material];
                    const auto& tri = state->scene->triangles[pc.triangle];
                    if (!detail::PatchSet::uniform_surface(*state->scene, m, tri) || m.base_texture >= 0) {
                        break;
                    }
                    law.push_back(m.rho);
                }
                if (law.size() == cell.abilities.triangles.size()) {
                    cell.abilities.diffuse_albedo = std::move(law);
                    cell.abilities.set(Ability::DIFFUSE_SUPPORT);
                }
            }
            cell.abilities.set(Ability::DIFFUSE_SURFACE_POINT);
            cell.abilities.set(Ability::SURFACE_CUBATURE);
            cell.abilities.separate_tail = [state](std::span<const Colour> tail, std::vector<Colour>& field,
                                                   std::vector<Colour>& slopes) {
                const auto& t = *state->made->arrival;
                if (tail.size() != size_t(state->patches->leaving_count()) || field.size() != size_t(t.arriving))
                    throw std::logic_error("flight tail: inconsistent local measure");
                for (int j = 0; j < t.arriving; ++j) {
                    if (t.uniform[j] && t.area[j] > 0) {
                        field[j] = field[j] - (Real(1) / t.area[j]) * tail[t.leaving_of[j]];
                    }
                }
                if (state->correction)
                    state->patches->arrival_slopes(field, &slopes);
                else
                    slopes.assign(2 * field.size(), Colour{});
            };
            cell.abilities.project_directions = [state](std::span<const Colour> arriving,
                                                        std::span<const Colour> leaving) {
                return detail::project_directions(*state->patches, arriving, leaving);
            };
            cell.abilities.directional_landed = [state](std::span<const Colour> flux) {
                const auto& t = *state->made->arrival;
                const Real unit = Real(state->patches->square_count()) / PI;
                std::vector<Colour> result(flux.size());
                bool any = false;
                for (int i = 0; i < t.arriving; ++i) {
                    if (t.uniform[i] || !(t.area[i] > 0))
                        continue;
                    const auto l = size_t(t.leaving_of[i]);
                    if (l >= flux.size())
                        throw std::logic_error("directional landing: wrong state count");
                    result[l] = (unit / t.area[i]) * flux[l];
                    any = true;
                }
                if (!any)
                    return std::vector<Colour>{};
                return result;
            };
            cell.abilities.receiver_barriers = [state](Real pitch) {
                return receiver_barriers(*state->patches, pitch);
            };
            cell.abilities.surface_cubature = [state](const std::vector<Colour>& arrival,
                                                      const std::vector<Colour>& slopes,
                                                      const std::vector<Colour>& mean) {
                return surface_cubature(*state->patches, arrival, slopes, mean);
            };
            cell.abilities.diffuse_point = [state](const Handle& handle) -> std::optional<DiffuseSurfacePoint> {
                if (!state->patches || !state->entries || !state->locator) {
                    return std::nullopt;
                }
                DiffuseSurfacePoint out;
                if (detail::certify_event(state->certificate_context(), handle, &out) != detail::Reason::CERTIFIED) {
                    return std::nullopt;
                }
                return out;
            };
        }
        *final_rays = cell.rays;
        cell.describe = [state](xport::CellView& v) {
            if (state->lines.describe) {
                state->lines.describe(v);
            }
            xport::Access::formula(*state, &v.formula);
        };
        return cell;
    }

    FormulaLedger formula_ledger() {
        std::lock_guard<std::mutex> lock(ledger_mutex);
        return the_ledger;
    }

    void formula_ledger_reset() {
        std::lock_guard<std::mutex> lock(ledger_mutex);
        the_ledger = FormulaLedger{};
    }

    namespace xport {
        template <class State>
        void Access::formula(const State& st, FormulaV* out) {
            out->present = true;
            out->pieces = st.pieces;
            out->solid_piece = st.solid_piece;
            out->l_p = st.counts.l_p;
            out->l_d = st.counts.l_d;
            out->l_u = st.counts.l_u;
            out->emitter_points = st.counts.emitter_points;
            out->order = st.counts.order;
            out->direction_tent = st.counts.direction_tent ? 1 : 0;
            if (st.solid_index) {
                out->solid.present = true;
                out->solid.triangles = st.solid_index->triangles;
                out->solid.plane = st.solid_index->plane;
                out->solid.members = st.solid_index->tree.members_;
                for (const auto& n : st.solid_index->tree.nodes_) {
                    out->solid.nodes.push_back({n.lo, n.hi, n.first, n.count, n.second});
                }
            }
            if (!st.patches) {
                return;
            }
            const detail::PatchSet& ps = *st.patches;
            const detail::PatchShape& S = *ps.shape_;
            PatchSetV& o = out->patches;
            o.present = true;
            o.K = ps.K_;
            o.leaving_count = ps.leaving_count_;
            o.arriving_count = ps.arriving_count_;
            o.first_box = S.first_box;
            for (const auto& pl : S.planes) {
                o.planes.push_back({pl.n, pl.d});
            }
            for (const auto& f : S.fragments) {
                FragmentV v;
                v.piece = f.piece;
                v.entry_piece = f.entry_piece;
                v.st = f.st;
                v.poly = f.poly;
                v.area = f.area;
                v.centroid = f.centroid;
                v.normal = f.normal;
                v.patch[0] = f.patch[0];
                v.patch[1] = f.patch[1];
                o.fragments.push_back(std::move(v));
            }
            for (std::size_t i = 0; i < ps.patches_.size(); ++i) {
                const auto& P = ps.patches_[i];
                PatchV v;
                v.side = P.side;
                v.material = P.material;
                v.face = P.face;
                v.area = P.area;
                v.frame = P.frame;
                v.normal = P.normal;
                v.uniform = P.uniform ? 1 : 0;
                v.diffuse_average = P.diffuse_average ? 1 : 0;
                v.rho = P.rho;
                v.emitted = P.emitted;
                v.measure = P.measure;
                v.fragments = P.fragments;
                v.surface = P.surface;
                v.chart = P.chart;
                v.centroid = P.centroid;
                v.radius = P.radius;
                v.hull = P.hull;
                v.half = P.half;
                v.neighbours = P.neighbours;
                v.row_neighbours = P.row_neighbours;
                v.box = P.box ? 1 : 0;
                v.volume = P.volume;
                v.extent = P.extent;
                v.leaving_first = ps.leaving_first_[i];
                v.arriving_first = ps.arriving_first_[i];
                v.dark = i < ps.dark_.size() ? ps.dark_[i] : 0;
                o.patches.push_back(std::move(v));
            }
            o.adjacent = S.adjacent;
            o.crossing = S.crossing;
            o.piece_fragments = S.piece_fragments;
            o.signs = S.signs;
            {
                std::vector<int> frags;
                for (const auto& kv : S.by_signs) {
                    frags.push_back(kv.second);
                }
                std::sort(frags.begin(), frags.end());
                o.by_signs = frags;
            }
            for (const auto& kv : S.by_entry) {
                EntryKeyV e;
                std::memcpy(&e.piece, kv.first.data(), sizeof(int));
                std::memcpy(&e.entry, kv.first.data() + sizeof(int), sizeof(int));
                e.fragments = kv.second;
                o.by_entry.push_back(std::move(e));
            }
            for (const auto& kv : S.by_piece) {
                EntryKeyV e;
                e.piece = kv.first;
                e.entry = -1;
                e.fragments = kv.second;
                o.by_piece.push_back(std::move(e));
            }
            const auto order = [](const EntryKeyV& a, const EntryKeyV& b) {
                return a.piece != b.piece ? a.piece < b.piece : a.entry < b.entry;
            };
            std::sort(o.by_entry.begin(), o.by_entry.end(), order);
            std::sort(o.by_piece.begin(), o.by_piece.end(), order);
        }

        void Access::directional(const Reader& reader, int cell, std::vector<DirChartV>* out) {
            out->clear();
            if (static_cast<std::size_t>(cell) >= reader.directional_.size()) {
                return;
            }
            const auto data = std::static_pointer_cast<const std::map<int, detail::observation::Chart>>(
                reader.directional_[static_cast<std::size_t>(cell)].projection.data);
            if (!data) {
                return;
            }
            for (const auto& [id, chart] : *data) {
                DirChartV v;
                v.id = id;
                v.pitch = chart.pitch;
                v.knots = chart.metric.coordinates;
                v.k = chart.directions.k;
                v.n = chart.directions.n;
                v.normal_axis = chart.normal_axis;
                v.frame = chart.directions.frame;
                v.axes = chart.directions.axes;
                v.offset = chart.offset;
                v.index = chart.directions.index;
                for (const auto& [key, bins] : chart.nodes) {
                    v.node_keys.push_back(key);
                    for (const auto& b : bins) {
                        DirBinV bin;
                        bin.in = b.in;
                        bin.out = b.out;
                        bin.mass = b.mass;
                        v.node_bins.push_back(bin);
                    }
                }
                out->push_back(std::move(v));
            }
        }
    }  // namespace xport

}  // namespace bolt
