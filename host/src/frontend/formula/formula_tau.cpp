#include "formula_tau.hpp"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <map>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <omp.h>
#include <unordered_map>

#include "bolt/frontend/formula/formula_constants.hpp"
#include "bolt/core/trig_real.hpp"
#include "formula_trig.hpp"
#include "formula_geometry.hpp"
#include "formula_law.hpp"
#include "formula_law_batch.hpp"
#include "formula_phase.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    namespace detail {

        namespace {

            using formula_constants::SELF_HIT;
            // Every this-many-th arrival of a collector is drawn again with another lattice shift for the
            // kind's own invariance test of the material's response.
            constexpr long MATERIAL_SHIFT_TEST_EVERY = 8;
            // The shifts of the lattices: a fixed irrational part of a cell, so that no line runs
            // along an edge or a corner of the content or of a square (a null set that rounding
            // would decide). Regular, not random: the same for every cell.
            constexpr Vec2 POSITION_SHIFT{0.6180339887498949, 0.4142135623730951};
            constexpr Vec2 DIRECTION_SHIFT{0.4142135623730951, 0.6180339887498949};
            // The balance's numbers (the sweeps' stops and the tests' tolerance) are in
            // formula_constants.hpp, one sentence each.
            using formula_constants::BALANCE_FIRST_CHECK;
            using formula_constants::BALANCE_GAIN;
            using formula_constants::BALANCE_TOLERANCE;
            using formula_constants::TEST_ULPS_PER_TERM;

            struct Position2 {
                Vec2 st;
                Real weight = 0.0;
            };

            using EntrySample = TriangleTree::EntrySample;


            // The squares' maps of core/squares.hpp with the sine, cosine and arctangent of formula_trig.hpp (one routine for the host and the device):
            // the lines' directions and the moments of tau.
            Vec2 shared_square_to_disc(Vec2 s) {
                const float a = 2.0f * s.x - 1.0f, b = 2.0f * s.y - 1.0f;
                if (a == 0.0f && b == 0.0f) {
                    return {0.0f, 0.0f};
                }
                const float pi = 3.14159265358979323846f;
                float r, phi;
                if (std::fabs(a) > std::fabs(b)) {
                    r = a;
                    phi = (pi / 4.0f) * (b / a);
                } else {
                    r = b;
                    phi = pi / 2.0f - (pi / 4.0f) * (a / b);
                }
                float sn, cs;
                trig::sin_cos(phi, &sn, &cs);
                return {r * cs, r * sn};
            }
            Vec2 shared_disc_to_square(Vec2 d) {
                const float pi = 3.14159265358979323846f;
                const float r = std::sqrt(d.x * d.x + d.y * d.y);
                if (r == 0.0f) {
                    return {0.5f, 0.5f};
                }
                float phi = trig::atan2_f(d.y, d.x);
                if (phi < -pi / 4.0f) {
                    phi += 2.0f * pi;
                }
                float a, b;
                if (phi < pi / 4.0f) {
                    a = r;
                    b = phi * a / (pi / 4.0f);
                } else if (phi < 3.0f * pi / 4.0f) {
                    b = r;
                    a = -(phi - pi / 2.0f) * b / (pi / 4.0f);
                } else if (phi < 5.0f * pi / 4.0f) {
                    a = -r;
                    b = (phi - pi) * a / (pi / 4.0f);
                } else {
                    b = -r;
                    a = -(phi - 3.0f * pi / 2.0f) * b / (pi / 4.0f);
                }
                return {0.5f * (a + 1.0f), 0.5f * (b + 1.0f)};
            }
            Vec3 shared_face_square_direction(const Frame& f, Vec2 s, bool out) {
                const Vec2 d = shared_square_to_disc(s);
                const float q = 1.0f - d.x * d.x - d.y * d.y;
                const float z = std::sqrt(q > 0.0f ? q : 0.0f);
                return d.x * f.t1 + d.y * f.t2 + (out ? z : -z) * f.m;
            }

            int lattice_side(Real share, int l_p) {
                const Real count = std::max<Real>(1.0, std::round(static_cast<Real>(l_p) * l_p * share));
                return std::max(1, static_cast<int>(std::ceil(std::sqrt(count))));
            }

            // The lattice of a piece of a face: each polygon fanned into triangles, each triangle
            // its own lattice by the area-preserving map, its count in proportion to its share of
            // the piece's area and never less than one.
            std::vector<Position2> piece_positions(const ConvexSet& polygons, const FaceGeometry& face, int l_p) {
                Real total = 0.0;
                for (const Polygon& poly : polygons) {
                    total += area(poly);
                }
                std::vector<Position2> out;
                for (const Polygon& poly : polygons) {
                    for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                        const Real at = 0.5 * std::abs(cross(poly[i] - poly[0], poly[i + 1] - poly[0]));
                        if (!(at > 0.0)) {
                            continue;
                        }
                        const int a = lattice_side(at / total, l_p);
                        for (int v = 0; v < a; ++v) {
                            for (int u = 0; u < a; ++u) {
                                out.push_back({triangle_map(poly[0], poly[i], poly[i + 1], (u + POSITION_SHIFT.x) / a,
                                                            (v + POSITION_SHIFT.y) / a),
                                               at * face.scale() / (static_cast<Real>(a) * a)});
                            }
                        }
                    }
                }
                return out;
            }

            // A state at the end of a segment: of the source side an in-entry, a leaving state
            // or the sink; of the destination side an arriving state, an out-entry or the sink.
            struct End {
                enum class Kind { IN, LEAVE, ARRIVE, OUT, SINK } kind = Kind::SINK;
                int index = 0;
            };

            // `order`: the place of the record in its line (the line's number in the cell's numbering, entry lines first, then the
            // states' own lines, and the record's sequence in its line): the sums that feed the balance's choice are added in the order of
            // (source, destination, order), the same on the device.
            struct Triple {
                int source, destination;
                Real weight;
                Moment mom;
                std::uint64_t order;
            };

            struct SinkEntry {
                int source;
                Real weight;
                Moment mom;
                std::uint64_t order;
            };

            // Where the two ends of a segment lie and the direction it travels from the first to
            // the second; an end that is a box (or no real state) has no place on its element.
            struct Ends {
                Vec3 pa{}, pb{}, d{};
                bool a_real = true, b_real = true;
            };

            // What one thread collects.
            struct Collector {
                std::vector<Triple> triples;
                std::vector<SinkEntry> sinks;
                // The line being walked (its number) and the sequence of its records.
                std::uint64_t line_key = 0, seq = 0;
                std::vector<Real> arrived, arrived_x, arrived_z;
                std::vector<Colour> rays_x;
                // THE TERMS ACCUMULATED, by arriving state, for the rounding bounds of the kind's own tests (nothing
                // below changes a sum): the number of additions made into the arrival weights arrived_x /
                // arrived_z (only the arrivals the law answers are added) and the sum of the magnitudes of those
                // terms, the number of terms accumulated into the sums of the lines'
                // weights (`rays_x`, `law_x` for the arrivals from an in-entry; `law` for those from inside), and the
                // largest rounding allowance of the arrival response's own passivity test.
                std::vector<long> x_den_ops, z_den_ops, x_num_terms, z_num_terms;
                std::vector<Real> x_den_mass, z_den_mass, response_allowance;
                // The material's accounts over the arrivals whose lobes all have budgets: the arrival
                // weight, the lattice's excess and shortfall against the budgets, the quadrature
                // loss, the largest sum of branches and budgets, and the first fault of the response's tests.
                std::map<int, LobeAccounts> by_lobe;
                Real unrepresented_no_patch = 0.0, unrepresented_no_square = 0.0;
                // The first rays R (arrival-weighted, a channel mean) whose leaving side holds no patch, or a patch
                // with no square for the line's direction: R does not need one, the account says how much of it has
                // none.
                Real first_rays_no_patch = 0.0, first_rays_no_square = 0.0;
                // The meetings of a state's line with its own plane that the test found (a rounding artefact:
                // excluded).
                long own_plane_hits = 0;
                Real material_weight = 0.0, material_excess = 0.0, material_shortfall = 0.0, material_loss = 0.0,
                     response_top = 0.0;
                std::string response_fault;
                std::vector<Colour> albedo;
                std::unordered_map<std::uint64_t, Colour> law, law_x;
                // The accounts of where the lines of an arrival's response go (arrival-weighted, a channel mean): from
                // inside to leaving states / lost, from an in-entry (the wide density, the rays being R) to leaving
                // states / lost.
                Real z_to_states = 0.0, z_lost = 0.0, x_to_states = 0.0, x_lost = 0.0;
                long lines = 0, probes = 0, crossings = 0, segments = 0, unplaced = 0, arrivals = 0, law_lost = 0,
                     law_draws = 0;
                std::vector<Tau::Rejected> rejected;
                long narrow_lobes = 0, narrow_arrivals = 0;
                std::vector<Tau::ArrivalTrace> trace;
                std::vector<ArrivalTerm> terms;
                std::uint64_t arr_seq = 0;
                // The response's mass by part (the law's weights times the arrivals' weights).
                Real mass_branches = 0.0, mass_wide = 0.0, mass_narrow = 0.0;
                // The lines that end in matter or meet no face, and the weight of the lines of a
                // state's own measure that point below the plane they start on.
                long matter_ends = 0, open_ends = 0;
                Real matter_weight = 0.0, open_weight = 0.0, below_weight = 0.0;
            };

            struct Discard : Receiver {
                void add(const Unknown&, Colour) override {}
            };

            bool in_footprint(const FaceGeometry& face, Vec2 st) {
                for (const Polygon& poly : face.footprint) {
                    if (holds_half_open(poly, st)) {
                        return true;
                    }
                }
                return false;
            }

            struct Crossing {
                Real t = 0.0;
                int piece = -1;
                bool front_first = true;
            };


            using formula_constants::ZERO_FURNACE;

            // THE SLOTS of the tables: by node (an in-entry, then a leaving state), the destinations
            // of its column, the arriving states first and then the out-entries, as they are stored;
            // `to` the node each belongs to and `rev` the slot of the same pair seen from the other end
            // (-1 where the other end has no such pair).
            struct SlotGraph {
                std::vector<int> start, to, rev;
            };

            template <class NodeOf>
            SlotGraph slot_graph(const Tau& tau, int nin, int nodes, int nA, const NodeOf& node_of) {
                SlotGraph g;
                const auto column = [&](int s) -> const Column& {
                    return s < nin ? tau.in_columns[static_cast<std::size_t>(s)]
                                   : tau.leave_columns[static_cast<std::size_t>(s - nin)];
                };
                g.start.assign(static_cast<std::size_t>(nodes) + 1, 0);
                for (int s = 0; s < nodes; ++s) {
                    const Column& col = column(s);
                    g.start[static_cast<std::size_t>(s) + 1] =
                        g.start[static_cast<std::size_t>(s)] + static_cast<int>(col.arrive.size() + col.out.size());
                }
                g.to.assign(static_cast<std::size_t>(g.start.back()), 0);
                for (int s = 0; s < nodes; ++s) {
                    const Column& col = column(s);
                    int slot = g.start[static_cast<std::size_t>(s)];
                    for (const int d : col.arrive) {
                        g.to[static_cast<std::size_t>(slot++)] = node_of(d);
                    }
                    for (const int o : col.out) {
                        g.to[static_cast<std::size_t>(slot++)] = node_of(o + nA);
                    }
                }
                std::vector<int> by_to(g.to.size());
                for (int s = 0; s < nodes; ++s) {
                    const auto first = by_to.begin() + g.start[static_cast<std::size_t>(s)];
                    const auto last = by_to.begin() + g.start[static_cast<std::size_t>(s) + 1];
                    std::iota(first, last, g.start[static_cast<std::size_t>(s)]);
                    std::sort(first, last, [&](int a, int b) {
                        return g.to[static_cast<std::size_t>(a)] < g.to[static_cast<std::size_t>(b)];
                    });
                }
                g.rev.assign(g.to.size(), -1);
                for (int s = 0; s < nodes; ++s) {
                    for (int slot = g.start[static_cast<std::size_t>(s)];
                         slot < g.start[static_cast<std::size_t>(s) + 1]; ++slot) {
                        const int t = g.to[static_cast<std::size_t>(slot)];
                        const auto first = by_to.begin() + g.start[static_cast<std::size_t>(t)];
                        const auto last = by_to.begin() + g.start[static_cast<std::size_t>(t) + 1];
                        const auto at = std::lower_bound(first, last, s, [&](int x, int value) {
                            return g.to[static_cast<std::size_t>(x)] < value;
                        });
                        if (at != last && g.to[static_cast<std::size_t>(*at)] == s) {
                            g.rev[static_cast<std::size_t>(slot)] = *at;
                        }
                    }
                }
                return g;
            }

            // The percentile of a sample (the sample is sorted by the call).
            Real percentile(std::vector<Real>* v, Real p) {
                if (v->empty()) {
                    return 0.0;
                }
                std::sort(v->begin(), v->end());
                return (*v)[std::min(v->size() - 1, static_cast<std::size_t>(p * static_cast<Real>(v->size())))];
            }

            // THE MEASUREMENT of the tables as they are handed out, by class of element (0 in-entries,
            // 1 surface states, 2 boxes), no element left out (an element with a target and an empty row
            // counts with a ratio of 0): `ratio` the row sum of the candidate over the element's exact
            // measure (what the sweeps began with is the raw table's; the declared components' are the
            // lines' own), the segments and the largest single weight over the measure, the geometric
            // furnace F_b = (1 / e_b) sum_a e_a P(b <- a) of the handed table P (`transfer` by slot),
            // the two directions' gap |D_ab - D_ba| / (D_ab + D_ba) of D_ab = e_a P(b <- a) over the
            // pairs, and the refused part sum |D_ab - D_ba| over the sum of e.
            std::string table_report(const SlotGraph& g, const std::vector<Real>& exact, const std::vector<Real>& ratio,
                                     const std::vector<long>& segments, const std::vector<Real>& largest,
                                     const std::vector<char>& klass, const std::vector<Real>& transfer,
                                     const std::vector<Real>& lost, const std::vector<Real>& sink_share,
                                     long unmatched) {
                const int nodes = static_cast<int>(exact.size());
                std::vector<Real> furnace(static_cast<std::size_t>(nodes), 0.0);
                for (int a = 0; a < nodes; ++a) {
                    for (int slot = g.start[static_cast<std::size_t>(a)];
                         slot < g.start[static_cast<std::size_t>(a) + 1]; ++slot) {
                        furnace[static_cast<std::size_t>(g.to[static_cast<std::size_t>(slot)])] +=
                            exact[static_cast<std::size_t>(a)] * transfer[static_cast<std::size_t>(slot)];
                    }
                }
                std::ostringstream out;
                out << std::scientific << std::setprecision(3);
                static const char* const names[3] = {"in-entries", "surface states", "boxes"};
                for (int c = 0; c < 3; ++c) {
                    std::vector<Real> r, f, gaps;
                    // The elements that receive nothing (furnace 0): why (all their lines end in the
                    // geometric sink, all their measure is loss, no line at all, else).
                    long zero = 0, zero_sink = 0, zero_loss = 0, zero_empty = 0;
                    int worst = -1, worst_f = -1, best_f = -1;
                    Real total = 0.0, refused = 0.0, own_loss = 0.0;
                    long count = 0;
                    for (int a = 0; a < nodes; ++a) {
                        if (klass[static_cast<std::size_t>(a)] != c || !(exact[static_cast<std::size_t>(a)] > 0.0)) {
                            continue;
                        }
                        ++count;
                        total += exact[static_cast<std::size_t>(a)];
                        own_loss += lost[static_cast<std::size_t>(a)];
                        const Real ra = ratio[static_cast<std::size_t>(a)];
                        r.push_back(ra);
                        if (worst < 0 || ra > ratio[static_cast<std::size_t>(worst)]) {
                            worst = a;
                        }
                        const Real fa = furnace[static_cast<std::size_t>(a)] / exact[static_cast<std::size_t>(a)];
                        f.push_back(fa);
                        if (fa <= ZERO_FURNACE) {
                            ++zero;
                            const bool empty =
                                g.start[static_cast<std::size_t>(a)] == g.start[static_cast<std::size_t>(a) + 1];
                            zero_empty += empty ? 1 : 0;
                            zero_sink += sink_share[static_cast<std::size_t>(a)] >= 1.0 - ZERO_FURNACE ? 1 : 0;
                            zero_loss += lost[static_cast<std::size_t>(a)] >=
                                                 (1.0 - ZERO_FURNACE) * exact[static_cast<std::size_t>(a)]
                                             ? 1
                                             : 0;
                        }
                        if (worst_f < 0 || fa > furnace[static_cast<std::size_t>(worst_f)] /
                                                    exact[static_cast<std::size_t>(worst_f)]) {
                            worst_f = a;
                        }
                        if (best_f < 0 ||
                            fa < furnace[static_cast<std::size_t>(best_f)] / exact[static_cast<std::size_t>(best_f)]) {
                            best_f = a;
                        }
                        for (int slot = g.start[static_cast<std::size_t>(a)];
                             slot < g.start[static_cast<std::size_t>(a) + 1]; ++slot) {
                            const int b = g.to[static_cast<std::size_t>(slot)];
                            const int back = g.rev[static_cast<std::size_t>(slot)];
                            if (b <= a) {
                                continue;  // each pair once
                            }
                            const Real dab =
                                exact[static_cast<std::size_t>(a)] * transfer[static_cast<std::size_t>(slot)];
                            const Real dba = back >= 0 ? exact[static_cast<std::size_t>(b)] *
                                                             transfer[static_cast<std::size_t>(back)]
                                                       : Real(0.0);
                            if (dab + dba > 0.0) {
                                gaps.push_back(std::abs(dab - dba) / (dab + dba));
                                refused += std::abs(dab - dba);
                            }
                        }
                    }
                    if (count == 0) {
                        continue;
                    }
                    out << "  " << names[c] << " (" << count << ") furnace 0: " << zero << " (all lines to the sink "
                        << zero_sink << ", all loss " << zero_loss << ", no line " << zero_empty << "): r/e min "
                        << percentile(&r, 0.0) << " p50 " << percentile(&r, 0.5) << " p95 " << percentile(&r, 0.95)
                        << " p99 " << percentile(&r, 0.99) << " max " << percentile(&r, 1.0);
                    if (worst >= 0) {
                        out << " [element " << worst << " measure " << exact[static_cast<std::size_t>(worst)]
                            << " segments " << segments[static_cast<std::size_t>(worst)] << " largest line / e "
                            << largest[static_cast<std::size_t>(worst)] / exact[static_cast<std::size_t>(worst)] << "]";
                    }
                    out << "; furnace F min " << percentile(&f, 0.0) << " p50 " << percentile(&f, 0.5) << " p95 "
                        << percentile(&f, 0.95) << " p99 " << percentile(&f, 0.99) << " max " << percentile(&f, 1.0);
                    if (worst_f >= 0) {
                        out << " [max at element " << worst_f << " measure " << exact[static_cast<std::size_t>(worst_f)]
                            << "]";
                    }
                    out << "; pair gap max " << percentile(&gaps, 1.0) << " p50 " << percentile(&gaps, 0.5) << " p95 "
                        << percentile(&gaps, 0.95) << " (" << gaps.size() << " pairs); refused / sum e "
                        << (total > 0.0 ? refused / total : Real(0.0)) << "; loss / sum e "
                        << (total > 0.0 ? own_loss / total : Real(0.0)) << "\n";
                }
                out << "  pairs with no reverse slot: " << unmatched << "\n";
                return out.str();
            }

        }  // namespace

        Tau compute_tau(const UnifiedCell& lines, const Scene& scene, Vec3 world_origin, const PatchSet& patches,
                        const std::vector<Piece>& pieces, const CellEntries& entries, const FormulaCounts& counts,
                        const LobeBudgetFn* lobe, const EventStartFn* start, const LobeLatticeFn* joint) {
            const CellGeometry& geometry = lines.geometry;
            const int K = geometry.K, l_p = counts.l_p, l_d = counts.l_d;
            const Real pi_over = PI / static_cast<Real>(K * K);
            const int nin = entries.in_count(), nA = patches.arriving_count(), nL = patches.leaving_count();
            Tau tau;
            const EntryLocator locator(geometry, entries);
            const TauLaw tau_law(lines.rays, scene, pieces, world_origin, counts, lobe);

            // The tree over the content that lies in no face; which meshes are opaque matter
            // (no light inside) and which pieces are partly covered (a hole there is no crossing).
            std::vector<std::array<Vec3, 3>> triangles;
            std::vector<int> plane, members;
            std::vector<char> partial;
            std::map<int, char> opaque;
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                triangles.push_back(pieces[j].p);
                plane.push_back(pieces[j].plane);
                if (pieces[j].face < 0) {
                    members.push_back(static_cast<int>(j));
                }
                const Material& m = scene.materials[static_cast<std::size_t>(pieces[j].material)];
                partial.push_back(m.opacity.partial() ? 1 : 0);
                if (pieces[j].mesh >= 0) {
                    char& o = opaque.emplace(pieces[j].mesh, char(1)).first->second;
                    if (m.transmission > 0.0) {
                        o = 0;
                    }
                }
            }
            const TriangleTree tree(triangles, plane, members);
            // The faces that hold a partly covered surface: where it holds, the line may pass
            // through a hole of it (the kind's own answer says).
            std::vector<char> face_partial(geometry.faces.size(), 0);
            for (std::size_t j = 0; j < pieces.size(); ++j) {
                if (pieces[j].face >= 0 && partial[j]) {
                    face_partial[static_cast<std::size_t>(pieces[j].face)] = 1;
                }
            }
            std::vector<Frame> face_frame;
            for (const FaceGeometry& f : geometry.faces) {
                face_frame.push_back(f.frame());
            }
            std::vector<std::vector<Position2>> piece_lattice(entries.pieces.size());
#pragma omp parallel for schedule(dynamic, 4)
            for (long p = 0; p < static_cast<long>(entries.pieces.size()); ++p) {
                const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(p)];
                // The piece's integral is taken over the parts the content cuts it into: every
                // surface lying in the face is a part of its own (its polygon in the piece) and
                // the rest of the piece is the others, each its own lattice (the integrand
                // changes at their borders), so that every patch of the piece has lines.
                ConvexSet parts = pc.polygons;
                std::vector<Polygon> holes;
                patches.in_face_polygons(static_cast<int>(p), &holes);
                if (!holes.empty()) {
                    parts.clear();
                    for (const Polygon& poly : pc.polygons) {
                        for (Polygon& rest : minus_polygons(poly, holes)) {
                            parts.push_back(std::move(rest));
                        }
                    }
                    for (Polygon& hole : holes) {
                        parts.push_back(std::move(hole));
                    }
                }
                piece_lattice[static_cast<std::size_t>(p)] =
                    piece_positions(parts, geometry.faces[static_cast<std::size_t>(pc.face)], l_p);
            }

            // The reverse states of the faces.
            const auto reverse_out = [&](int i) {
                const EntryRef r = entries.in_ref[static_cast<std::size_t>(i)];
                return entries.out_group[static_cast<std::size_t>(r.piece)].first + reversed_square(r.square, K);
            };
            const auto reverse_in = [&](int o) {
                const EntryRef r = entries.out_ref[static_cast<std::size_t>(o)];
                return entries.in_group[static_cast<std::size_t>(r.piece)].first + reversed_square(r.square, K);
            };

            const int threads = omp_get_max_threads();
            std::vector<Collector> collectors(static_cast<std::size_t>(threads));
            for (Collector& c : collectors) {
                c.arrived.assign(static_cast<std::size_t>(nA), 0.0);
                c.rays_x.resize(static_cast<std::size_t>(nA));
                c.x_den_ops.assign(static_cast<std::size_t>(nA), 0);
                c.z_den_ops.assign(static_cast<std::size_t>(nA), 0);
                c.x_num_terms.assign(static_cast<std::size_t>(nA), 0);
                c.z_num_terms.assign(static_cast<std::size_t>(nA), 0);
                c.x_den_mass.assign(static_cast<std::size_t>(nA), 0.0);
                c.z_den_mass.assign(static_cast<std::size_t>(nA), 0.0);
                c.response_allowance.assign(static_cast<std::size_t>(nA), 0.0);
                c.arrived_x.assign(static_cast<std::size_t>(nA), 0.0);
                c.arrived_z.assign(static_cast<std::size_t>(nA), 0.0);
                c.albedo.assign(static_cast<std::size_t>(nA), Colour{});
            }

            using Kind = End::Kind;
            const auto source_of = [&](const End& e) { return e.kind == Kind::IN ? e.index : nin + e.index; };
            const auto destination_of = [&](const End& e) { return e.kind == Kind::ARRIVE ? e.index : nA + e.index; };
            // The source state that is the reverse of a destination state.
            const auto reverse_source = [&](const End& e) {
                return e.kind == Kind::OUT ? reverse_in(e.index) : nin + patches.leaving_of(e.index);
            };

            // The places of the source ends on their elements, for the moments. An in-entry: the
            // place on its piece in the face's own scaled coordinates (s |eu|, t |ev|: lengths
            // along the face's two orthogonal axes, the frame the correction's widths and spacings
            // are in), relative to the piece's reference point (the mean of its vertices), and the
            // square coordinates of the direction the line travels inward, relative to the
            // square's centre; a leaving state: the place on its patch relative to its centroid
            // along its two axes.
            const auto polygon_centroid = [](const Polygon& poly, Real* weight) {
                Vec2 sum{};
                Real total = 0.0;
                for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                    const Real at = 0.5 * std::abs(cross(poly[i] - poly[0], poly[i + 1] - poly[0]));
                    sum = sum + at * (1.0 / 3.0) * (poly[0] + poly[i] + poly[i + 1]);
                    total += at;
                }
                *weight = total;
                return total > 0.0 ? (1.0 / total) * sum : Vec2{};
            };
            std::vector<Vec2> piece_ref(entries.pieces.size());
            // By piece: the area centroid of its polygons relative to the reference point, scaled
            // (the exact mean place of its lines).
            std::vector<Vec2> piece_centroid(entries.pieces.size());
            for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                const EntryPiece& pc = entries.pieces[p];
                const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
                Vec2 sum{}, centroid{};
                Real total = 0.0, area_total = 0.0;
                for (const Polygon& poly : pc.polygons) {
                    for (const Vec2& v : poly) {
                        sum = sum + v;
                        total += 1.0;
                    }
                    Real a = 0.0;
                    const Vec2 c = polygon_centroid(poly, &a);
                    centroid = centroid + a * c;
                    area_total += a;
                }
                piece_ref[p] = total > 0.0 ? (1.0 / total) * sum : Vec2{};
                const Vec2 rel = (area_total > 0.0 ? (1.0 / area_total) * centroid : piece_ref[p]) - piece_ref[p];
                piece_centroid[p] = {Real(rel.x * length(face.eu)), Real(rel.y * length(face.ev))};
            }
            const auto in_moment = [&](int in, Vec3 point, Vec3 inward, Real w) {
                const EntryRef r = entries.in_ref[static_cast<std::size_t>(in)];
                const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(r.piece)];
                const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
                const Frame& f = face_frame[static_cast<std::size_t>(pc.face)];
                const Vec2 rel = face.coords(point) - piece_ref[static_cast<std::size_t>(r.piece)];
                const Vec2 sq = shared_disc_to_square({dot(inward, f.t1), dot(inward, f.t2)});
                const int iu = r.square % K, iv = r.square / K;
                const Real inv = 1.0 / static_cast<Real>(K);
                return Moment{Real(w * rel.x * length(face.eu)), Real(w * rel.y * length(face.ev)),
                              Real(w * (sq.x - (iu + 0.5) * inv)), Real(w * (sq.y - (iv + 0.5) * inv)), Real(0.0)};
            };
            // The moment at a leaving state, the line leaving its place `point` along `away`: the
            // place relative to the support's centroid along the slots 0, 1 (a box: 0, 1, 2 of the
            // cell frame) and, for a state of a side or a box of squares, the direction's place in
            // its square relative to the square's centre along the slots 3, 4.
            const auto leave_moment = [&](int leaving, Vec3 point, Vec3 away, Real w) {
                const int pi = patches.patch_of_leaving(leaving);
                const Patch& P = patches.patch(pi);
                const Vec3 rel = point - P.centroid;
                Moment m{};
                if (P.box) {
                    m[0] = w * rel.x;
                    m[1] = w * rel.y;
                    m[2] = w * rel.z;
                } else {
                    m[0] = w * dot(rel, P.frame.t1);
                    m[1] = w * dot(rel, P.frame.t2);
                }
                if (!P.uniform) {
                    static const Frame up{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
                    static const Frame down{{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, -1.0}};
                    const int s = leaving - patches.leaving_first(pi);
                    const int local = s % (K * K);
                    const Frame& f = P.box ? (s < K * K ? up : down) : P.frame;
                    const Vec2 sq = shared_disc_to_square({dot(away, f.t1), dot(away, f.t2)});
                    const Real inv = 1.0 / static_cast<Real>(K);
                    m[3] = Real(w * (sq.x - (local % K + 0.5) * inv));
                    m[4] = Real(w * (sq.y - (local / K + 0.5) * inv));
                }
                return m;
            };
            // The moment of the segment's weight at the source end `e` placed at `point`, the line
            // travelling `inward` (into the cell, for an in-entry).
            const auto source_moment = [&](const End& e, Vec3 point, Vec3 inward, Real w) {
                if (e.kind == Kind::IN) {
                    return in_moment(e.index, point, inward, w);
                }
                if (e.kind == Kind::LEAVE) {
                    return leave_moment(e.index, point, inward, w);
                }
                return Moment{};
            };
            // The moment at the source end that is the REVERSE of the destination end `b`.
            const auto reverse_moment = [&](const End& b, Vec3 point, Vec3 travel, Real w) {
                if (b.kind == Kind::OUT) {
                    return in_moment(reverse_in(b.index), point, -1.0 * travel, w);
                }
                if (b.kind == Kind::ARRIVE) {
                    return leave_moment(patches.leaving_of(b.index), point, -1.0 * travel, w);
                }
                return Moment{};
            };

            // The segment from `a` to `b` with the weight w: G[b, a] and the reverse's.
            const auto add_gap = [&](Collector& c, const End& a, const End& b, Real w, const Ends& ends) {
                if (a.kind == Kind::SINK && b.kind == Kind::SINK) {
                    return;
                }
                c.segments += 1;
                const Moment ma = ends.a_real ? source_moment(a, ends.pa, ends.d, w) : Moment{};
                const Moment mb = ends.b_real ? reverse_moment(b, ends.pb, ends.d, w) : Moment{};
                if (b.kind == Kind::SINK) {
                    c.sinks.push_back({source_of(a), w, ma, (c.line_key << 16) | c.seq++});
                    return;
                }
                if (a.kind == Kind::SINK) {
                    c.sinks.push_back({reverse_source(b), w, mb, (c.line_key << 16) | c.seq++});
                    return;
                }
                c.triples.push_back({source_of(a), destination_of(b), w, ma, (c.line_key << 16) | c.seq++});
                const int destination_back =
                    a.kind == Kind::IN ? nA + reverse_out(a.index) : patches.arriving_of(a.index);
                c.triples.push_back({reverse_source(b), destination_back, w, mb, (c.line_key << 16) | c.seq++});
            };

            // The medium (9.5): along a gap of length L in free space from `a` to `b`, the flights
            // between its two ends and the boxes it crosses, in closed form (VOL), each added by
            // add_gap (so counted for both its ends). t is measured from the gap's start. The
            // boxes the gap crosses are given back in `crossed` (empty without a medium).
            const Real sigma = patches.sigma();
            const auto series = [](Real x) {
                // x + expm1(-x) = x^2/2 - x^3/6 + ...: the flights that start and collide in one box.
                return x < 0.1 ? x * x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0))) : x + std::expm1(-x);
            };
            // The mean of the free flight that starts and collides in one box of chord T, as a
            // share of T, x = sigma T: the place of the source end (T less it from the box's far
            // side) and of the destination end (from its near side) of the pair the box makes
            // with itself, whose density along the chord is sigma (1 - e^{-sigma u}) in the
            // distance u to the far (near) side: (x^2 / 2 - 1 + e^{-x} (1 + x)) / (x (x - 1 + e^{-x})),
            // 2/3 for a thin box (series), 1/2 for a thick one.
            const auto self_fraction = [](Real x) {
                if (x < 0.1) {
                    const Real top = 1.0 / 3.0 - x * (1.0 / 8.0 - x * (1.0 / 30.0 - x * (1.0 / 144.0 - x / 840.0)));
                    const Real bottom = 0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x * (1.0 / 120.0 - x / 720.0)));
                    return Real(top / bottom);
                }
                const Real decay = std::exp(-x);
                return Real((0.5 * x * x - 1.0 + decay * (1.0 + x)) / (x * (x - 1.0 + decay)));
            };
            // `in_solid`: the gap lies inside a closed solid that transmits: the region's medium does not
            // exist there (the solid displaces it; its own medium is the law's), so the gap is a flight
            // with no attenuation, no collision and no box.
            const auto medium_gap = [&](Collector& c, const End& a, const End& b, Real w, Vec3 o, Vec3 d, Real length,
                                        std::vector<PatchSet::BoxPiece>* crossed, bool in_solid) {
                crossed->clear();
                const Ends whole{o, o + length * d, d, true, true};
                if (in_solid || !(sigma > 0.0) || !(length > 0.0)) {
                    add_gap(c, a, b, w, whole);
                    return;
                }
                add_gap(c, a, b, w * std::exp(-sigma * length), whole);
                patches.segment_boxes(o, d, length, crossed);
                const std::vector<PatchSet::BoxPiece>& boxes = *crossed;
                std::vector<End> leave(boxes.size()), arrive(boxes.size());
                for (std::size_t i = 0; i < boxes.size(); ++i) {
                    if (boxes[i].box >= 0) {
                        const int l = patches.leaving_state(boxes[i].box, d);
                        const int r = patches.arriving_state(boxes[i].box, -1.0 * d);
                        leave[i] = {Kind::LEAVE, l};
                        arrive[i] = {Kind::ARRIVE, r};
                    }
                }
                const auto e = [&](Real x) { return std::exp(-sigma * x); };
                // The mean depth, from the start of a stretch, of a collision whose free flight has
                // the density sigma e^(-sigma s) on [s1, s2]: the place of a box's end of a segment
                // from (or to) a surface, exact for that density.
                const auto mean_depth = [&](Real s1, Real s2) {
                    const Real m = e(s1) - e(s2);
                    return m > 0.0 ? Real((s1 * e(s1) - s2 * e(s2) + m / sigma) / m) : Real(0.5 * (s1 + s2));
                };
                // The pair measure of the box i and a later box j along the line factorises,
                // sigma e^{sigma x} dx sigma e^{-sigma y} dy, so the place of each end is the mean of
                // its own factor: the source end in [t1, t2] at t2 less the mean depth of a collision
                // from t2 backwards, the destination end in [t3, t4] at t3 plus the mean depth from
                // t3 forwards (the same densities as a box's end of a segment from or to a surface,
                // with the box's own far or near side in the place of the surface). Exact for the
                // pair, so are the places of a box with itself (self_fraction).
                for (std::size_t i = 0; i < boxes.size(); ++i) {
                    const Real t1 = boxes[i].t1, t2 = boxes[i].t2;
                    add_gap(c, a, arrive[i], w * (e(t1) - e(t2)), {o, o + mean_depth(t1, t2) * d, d, true, true});
                    add_gap(c, leave[i], b, w * (e(length - t2) - e(length - t1)),
                            {o + (length - mean_depth(length - t2, length - t1)) * d, o + length * d, d, true, true});
                    const Real chord = t2 - t1;
                    const Real within = self_fraction(sigma * chord) * chord;
                    add_gap(c, leave[i], arrive[i], w * series(sigma * chord),
                            {o + (t2 - within) * d, o + (t1 + within) * d, d, true, true});
                    for (std::size_t j = i + 1; j < boxes.size(); ++j) {
                        const Real t3 = boxes[j].t1, t4 = boxes[j].t2;
                        add_gap(c, leave[i], arrive[j], w * (e(t3 - t2) - e(t4 - t2) - e(t3 - t1) + e(t4 - t1)),
                                {o + (t2 - mean_depth(0.0, t2 - t1)) * d, o + (t3 + mean_depth(0.0, t4 - t3)) * d, d,
                                 true, true});
                    }
                }
            };
            // The collided part of a gap of length L as the arrivals the boxes' flights make: the
            // sum over the boxes it crosses of the weights of (VOL)'s pairs a box to the end of the
            // gap (`forward`: w (e^{-sigma (L - t2)} - e^{-sigma (L - t1)})) or the start of the gap
            // to a box, reversed (w (e^{-sigma t1} - e^{-sigma t2})). Where the boxes tile the gap
            // (every point of the free space has a box) either sum is 1 - e^{-sigma L}: with the
            // passed part e^{-sigma L} the arrival at a surface is the line's own weight w. The
            // albedo is not in it: the weight is the pair's measure (geometry, G); what a collision
            // scatters is the box's matrix B = varpi p, applied once to the light the box holds.
            const auto collided_share = [&](const std::vector<PatchSet::BoxPiece>& boxes, Real length, bool forward) {
                Real share = 0.0;
                for (const PatchSet::BoxPiece& bp : boxes) {
                    if (bp.box < 0) {
                        continue;
                    }
                    share += forward ? std::exp(-sigma * (length - bp.t2)) - std::exp(-sigma * (length - bp.t1))
                                     : std::exp(-sigma * bp.t1) - std::exp(-sigma * bp.t2);
                }
                return share;
            };

            // An arrival at the arriving state `a` of `patch` (side `side` of `piece`) at
            // `point`, travelling along `travel`, the other end of its segment at `other`.
            const auto albedo_at = [&](int piece, Vec3 point) {
                const Piece& pc = pieces[static_cast<std::size_t>(piece)];
                return base_colour(
                    scene, pc.triangle,
                    barycentric(scene.triangles[static_cast<std::size_t>(pc.triangle)].p, point + world_origin));
            };
            // The triangle kind's event at `piece`, met by the line of the gap that ends at `point`, along `travel`,
            // from `from`, the gap's TRUE START: the entering line given (a line that enters through a face), else
            // the line that leaves the surface of `start_piece` (its handle says the piece: the answer does not meet
            // the piece's plane again, and the attenuation of a body counts the path from the start, the whole gap),
            // else (no piece to say) a line from the middle of the gap. False when the first meeting is not that
            // piece at that distance (a hole of a partly covered surface).
            const auto event_at = [&](Collector& c, int piece, Vec3 point, Vec3 from, Vec3 travel, const Line* entering,
                                      int start_piece, Answer* out) {
                Discard discard;
                Line line;
                Vec3 begin = from;
                if (entering) {
                    line = *entering;
                } else if (start_piece >= 0 && start != nullptr && *start) {
                    line.start = Line::Start::LEAVE;
                    line.handle = (*start)(start_piece);
                    line.origin = from;
                    line.direction = travel;
                } else {
                    begin = 0.5 * (from + point);
                    line.start = Line::Start::INSIDE;
                    line.origin = begin;
                    line.direction = travel;
                }
                line.carries = Line::Carries::LIGHT;
                line.weight = {1.0, 1.0, 1.0};
                ++c.probes;
                *out = lines.rays.answer(line, discard);
                if (out->kind != Answer::Kind::EVENT || static_cast<int>(out->visibility.key) != piece) {
                    return false;
                }
                const Real expected = length(point - begin);
                return std::abs(out->distance - expected) <= numerics().pencil_distance_round * expected;
            };
            const auto arrival = [&](Collector& c, int a, int patch, int piece, int side, Vec3 point, Vec3 travel,
                                     Vec3 other, Real w, const Line* entering, const Answer* known, bool from_entry,
                                     int start_piece) {
                c.arrivals += 1;
                // The arrival weights count only the arrivals the law answers (an arrival it gives no answer for is not
                // one of those the matrix is the mean over: its weight would stay in the denominator and the column
                // would lose that light with no entry in the ledger): it is added when the answer is known, never added
                // and taken out again (the net of the two is rounding, relative to the magnitudes that were added).
                const auto book = [&]() {
                    c.arrived[static_cast<std::size_t>(a)] += w;
                    if (from_entry) {
                        c.arrived_x[static_cast<std::size_t>(a)] += w;
                        c.x_den_ops[static_cast<std::size_t>(a)] += 1;
                        c.x_den_mass[static_cast<std::size_t>(a)] += w;
                    } else {
                        c.arrived_z[static_cast<std::size_t>(a)] += w;
                        c.z_den_ops[static_cast<std::size_t>(a)] += 1;
                        c.z_den_mass[static_cast<std::size_t>(a)] += w;
                    }
                };
                const Patch& P = patches.patch(patch);
                if (P.uniform) {
                    book();
                    c.albedo[static_cast<std::size_t>(a)] =
                        c.albedo[static_cast<std::size_t>(a)] + w * albedo_at(piece, point);
                    return;
                }
                Answer ans;
                if (known) {
                    ans = *known;
                } else if (!event_at(c, piece, point, other, travel, entering, start_piece, &ans)) {
                    c.law_lost += 1;
                    Tau::Rejected r;
                    r.piece = piece;
                    r.side = side;
                    r.face = pieces[static_cast<std::size_t>(piece)].face;
                    r.answer_kind = static_cast<int>(ans.kind);
                    r.answer_piece = ans.kind == Answer::Kind::EVENT ? static_cast<int>(ans.visibility.key) : -1;
                    r.point[0] = static_cast<float>(point.x);
                    r.point[1] = static_cast<float>(point.y);
                    r.point[2] = static_cast<float>(point.z);
                    r.travel[0] = static_cast<float>(travel.x);
                    r.travel[1] = static_cast<float>(travel.y);
                    r.travel[2] = static_cast<float>(travel.z);
                    r.distance = static_cast<float>(ans.distance);
                    r.expected = static_cast<float>(length(point - other));
                    c.rejected.push_back(r);
                    return;
                }
                book();
                // The response's split BY SCALE (5.5): the narrow density lines go by lines where the
                // light comes from an in-entry (the relation carries them), so B_x holds the wide
                // density only; light from inside the cell has no lines that start there, so B_z
                // holds the whole response.
                // (the response's narrow lines are in `r.narrow`; the bit set the call also gives is
                // not read: formula_law.cpp writes it through the pointer whatever it is)
                std::uint32_t narrow_bits = 0;
                set_fine_reference(counts.report ? counts.fine_reference : 0);
                const Response r = tau_law.response(lines.rays, ans, counts.l_u, K, P.frame.m, &c.law_draws,
                                                    &narrow_bits, lobe, nullptr, joint);
                set_fine_reference(0);
                for (std::uint32_t bits = narrow_bits; bits != 0; bits &= bits - 1) {
                    c.narrow_lobes += 1;
                }
                c.narrow_arrivals += narrow_bits != 0 ? 1 : 0;
                static const bool trace_on = std::getenv("TAU_TRACE") != nullptr;
                Tau::ArrivalTrace t;
                if (trace_on) {
                    t.piece = piece;
                    t.side = side;
                    t.state = a;
                    t.from_entry = from_entry ? 1 : 0;
                    t.w = static_cast<float>(w);
                    t.point[0] = static_cast<float>(point.x);
                    t.point[1] = static_cast<float>(point.y);
                    t.point[2] = static_cast<float>(point.z);
                    t.travel[0] = static_cast<float>(travel.x);
                    t.travel[1] = static_cast<float>(travel.y);
                    t.travel[2] = static_cast<float>(travel.z);
                    t.nbranch = static_cast<int>(r.branches.size());
                    t.nwide = static_cast<int>(r.density.size());
                    t.nnarrow = static_cast<int>(r.narrow.size());
                    t.narrow_bits = narrow_bits;
                    for (const LawLine& line : r.branches) {
                        t.sum_branch += static_cast<float>((line.weight.x + line.weight.y + line.weight.z) / 3.0);
                    }
                    for (const LawLine& line : r.density) {
                        t.sum_wide += static_cast<float>((line.weight.x + line.weight.y + line.weight.z) / 3.0);
                    }
                    for (const LawLine& line : r.narrow) {
                        t.sum_narrow += static_cast<float>((line.weight.x + line.weight.y + line.weight.z) / 3.0);
                    }
                }
                const auto note_placed = [&](int l) {
                    if (trace_on) {
                        if (t.nplaced < 6) {
                            t.placed[t.nplaced] = l;
                        }
                        ++t.nplaced;
                        t.placed_hash = (t.placed_hash ^ static_cast<unsigned>(l + 7)) * 16777619u;
                    }
                };
                const Piece& pc = pieces[static_cast<std::size_t>(piece)];
                ArrivalTerm term;
                term.key = (c.line_key << 24) | c.arr_seq++;
                float* tm = term.v;
                // The response's accounts at this arrival: what was represented on a state, what no
                // state holds (the line's direction falls in no square of its patch).
                Colour represented{}, unrepresented{};
                for (const std::vector<LawLine>* set : {&r.branches, &r.density, &r.narrow}) {
                    const bool density = set == &r.density;
                    const int mass_field = set == &r.branches ? 0 : density ? 1 : 2;
                    for (const LawLine& line : *set) {
                        tm[mass_field] += w * (line.weight.x + line.weight.y + line.weight.z) / 3.0;
                        // R leaves by ray, not a patch state. A transmitting branch can
                        // cross a boundary with no opposite-side leaving state at all.
                        if (from_entry && !density) {
                            Colour& rx = c.rays_x[static_cast<std::size_t>(a)];
                            rx = rx + w * line.weight;
                            c.x_num_terms[static_cast<std::size_t>(a)] += 1;
                            represented = represented + line.weight;
                            note_placed(-3);
                            // (the account only: where the line goes after the first event needs no state of this cell)
                            const int far_side = dot(line.direction, pc.frame.m) >= 0.0 ? 1 : -1;
                            const int far_patch = far_side == side ? patch : patches.find(piece, far_side, point, -1);
                            if (far_patch < 0 || patches.leaving_state(far_patch, line.direction) < 0) {
                                tm[far_patch < 0 ? 7 : 8] += w * (line.weight.x + line.weight.y + line.weight.z) / 3.0;
                            }
                            continue;
                        }
                        const int out_side = dot(line.direction, pc.frame.m) >= 0.0 ? 1 : -1;
                        const int q = out_side == side ? patch : patches.find(piece, out_side, point, -1);
                        const int l = q >= 0 ? patches.leaving_state(q, line.direction) : -1;
                        const Real line_mean = (line.weight.x + line.weight.y + line.weight.z) / 3.0;
                        note_placed(l);
                        if (l >= 0) {
                            tm[from_entry ? 5 : 3] += w * line_mean;
                        } else {
                            tm[from_entry ? 6 : 4] += w * line_mean;
                        }
                        if (l < 0) {
                            c.law_lost += 1;
                            unrepresented = unrepresented + line.weight;
                            // Why: the line leaves to the other side of the piece than the side met, where
                            // no patch holds its point (no state of that side), or it falls in no square of
                            // the patch that holds it.
                            tm[q < 0 ? 9 : 10] += w * (line.weight.x + line.weight.y + line.weight.z) / 3.0;
                            continue;
                        }
                        represented = represented + line.weight;
                        const std::uint64_t key = (static_cast<std::uint64_t>(l) << 32) | static_cast<std::uint32_t>(a);
                        if (from_entry) {
                            Colour& vx = c.law_x[key];
                            vx = vx + w * line.weight;
                            c.x_num_terms[static_cast<std::size_t>(a)] += 1;
                        } else {
                            Colour& v = c.law[key];
                            v = v + w * line.weight;
                            c.z_num_terms[static_cast<std::size_t>(a)] += 1;
                        }
                    }
                }
                // THE THREE ACCOUNTS (formula_law.hpp): the lattice's excess and shortfall against the
                // budgets (a diagnostic, not light), the material's quadrature LOSS (the budget no
                // draw could carry, and what the lines placed on no state), and the passivity of the
                // arrival's response: branches + budgets at most 1 per channel, and represented + loss
                // = branches + budgets (the rest of 1 is absorbed). Where every lobe has a budget.
                if (r.all_known) {
                    const Real mean_excess = (r.excess.x + r.excess.y + r.excess.z) / 3.0;
                    const Real mean_shortfall = (r.shortfall.x + r.shortfall.y + r.shortfall.z) / 3.0;
                    const Colour lost = unrepresented + r.loss;
                    // The invariance test: an arrival whose response is represented whole (no draw dropped,
                    // no budget without a draw, every line on a state: a lossless full-support response,
                    // a white lossless material above all) has the same represented total, branches and
                    // budgets, whatever the lattice's shift; a second shift is drawn for a share of the
                    // arrivals and the totals compared.
                    const bool whole = !(r.dropped.x > 0.0 || r.dropped.y > 0.0 || r.dropped.z > 0.0 || lost.x > 0.0 ||
                                         lost.y > 0.0 || lost.z > 0.0);
                    if (whole && (c.arrivals % MATERIAL_SHIFT_TEST_EVERY) == 0 && c.response_fault.empty()) {
                        const Vec2 other{Real(1.0) - NUMBER_SHIFT.x, Real(1.0) - NUMBER_SHIFT.y};
                        std::uint32_t bits = 0;
                        const Response second = tau_law.response(lines.rays, ans, counts.l_u, K, P.frame.m, nullptr,
                                                                 &bits, lobe, &other, joint);
                        const Colour total_second = stored_total(second);
                        const Colour expected_whole = r.branch_sum + r.budget;
                        // (the stored totals add up the weights of ALL the lines of the response: the branches, the
                        // wide density lines and the lattice of every narrow lobe, so the terms are those lines)
                        const Real tol_shift = TEST_ULPS_PER_TERM *
                                               static_cast<Real>(second.branches.size() + second.density.size() +
                                                                 second.narrow.size() + 4) *
                                               std::numeric_limits<Real>::epsilon();
                        const bool second_whole =
                            !(second.dropped.x > 0.0 || second.dropped.y > 0.0 || second.dropped.z > 0.0 ||
                              second.loss.x > 0.0 || second.loss.y > 0.0 || second.loss.z > 0.0);
                        // (the second lattice's lines may fall on no state: then the totals differ by what the
                        // squares do not hold, which is the placement's loss, not the lattice's: compare only
                        // the stored totals, which do not depend on where the lines go)
                        if (second_whole && !(std::abs(total_second.x - expected_whole.x) <= tol_shift &&
                                              std::abs(total_second.y - expected_whole.y) <= tol_shift &&
                                              std::abs(total_second.z - expected_whole.z) <= tol_shift)) {
                            c.response_fault =
                                "the response of an arrival at state " + std::to_string(a) + " stores a total of " +
                                std::to_string(total_second.x) + " (channel 0) with another lattice shift, " +
                                std::to_string(expected_whole.x) +
                                " with the table's: a response with full support must not depend on the shift";
                        }
                    }
                    // By material and lobe (printed under breport): the arrival weight and, per unit of it, the
                    // budget, the draws' raw mean, what was stored, the dropped flux and the loss.
                    for (const LobeReport& lobe_report : r.lobes) {
                        LobeAccounts& acc = c.by_lobe[pc.material * 16 + std::min(lobe_report.line, 15)];
                        const auto mean3 = [](Colour v) { return (v.x + v.y + v.z) / 3.0; };
                        acc.weight += w;
                        acc.budget += w * mean3(lobe_report.budget);
                        acc.raw += w * mean3(lobe_report.raw_mean);
                        acc.stored += w * mean3(lobe_report.stored);
                        acc.dropped += w * mean3(lobe_report.dropped);
                        acc.loss += w * mean3(lobe_report.loss);
                        if (lobe_report.has_reference) {
                            acc.reference_weight += w;
                            acc.reference_budget += w * mean3(lobe_report.budget);
                            acc.reference_value += w * mean3(lobe_report.reference);
                        }
                    }
                    tm[11] = w;
                    tm[12] = w * mean_excess;
                    tm[13] = w * mean_shortfall;
                    tm[14] = w * (lost.x + lost.y + lost.z) / 3.0;
                    const Colour expected = r.branch_sum + r.budget;
                    const Real top = std::max({expected.x, expected.y, expected.z});
                    c.response_top = std::max(c.response_top, top);
                    const Real tol = TEST_ULPS_PER_TERM *
                                     static_cast<Real>(r.density.size() + r.narrow.size() + r.branches.size() + 4) *
                                     std::numeric_limits<Real>::epsilon();
                    const Colour gap = represented + lost + r.dropped - expected;
                    c.response_allowance[static_cast<std::size_t>(a)] =
                        std::max(c.response_allowance[static_cast<std::size_t>(a)], tol);
                    if (c.response_fault.empty()) {
                        if (!(top <= 1.0 + tol) || !(expected.x >= 0.0 && expected.y >= 0.0 && expected.z >= 0.0)) {
                            c.response_fault = "the response of an arrival at state " + std::to_string(a) +
                                               " has branches and budgets summing to " + std::to_string(top) +
                                               " in a channel, above 1";
                        } else if (!(std::abs(gap.x) <= tol && std::abs(gap.y) <= tol && std::abs(gap.z) <= tol)) {
                            c.response_fault = "the response of an arrival at state " + std::to_string(a) +
                                               " represents " + std::to_string(represented.x) + " and loses " +
                                               std::to_string(lost.x) + " of " + std::to_string(expected.x) +
                                               " (channel 0)";
                        }
                    }
                }
                if (trace_on) {
                    c.trace.push_back(t);
                }
                c.terms.push_back(term);
            };

            // THE TWO-ENDED QUADRATURE. Every element has lines of its own: an in-entry's regular
            // lattice, and every state with a surface of its own (not a box, not a surface lying in a
            // face: the entries' lines are those) `l_p^2` points of its support, picked by the area
            // (the fragment the point (j + 1/2) / l_p^2 of the cumulative area falls in, its
            // centroid), l_d x l_d directions in each square of the state. A family has a DENSITY, its
            // lines a unit of measure e_x: q_x = n_x / e_x. A segment (a gap between two elements)
            // that a line of the family O has found may be found by the lines of the families of its
            // two ends as well (the reverse line), and by O's own: the balance heuristic gives a
            // sample the weight 1 / (the sum of the densities of the families that can produce the
            // segment), so that a gap met by one line of a large family, whose end is a tiny state of
            // its own density n / e (large), weighs at most e / n, never the large family's weight.
            // The numbering of the lines (the order of the sums that feed the balance's choice, the device's numbering): the entry lines by
            // in-entry, position, direction; then the states' own lines by arriving state, point, square, direction.
            std::vector<std::uint64_t> in_line_first(static_cast<std::size_t>(nin) + 1, 0);
            for (int i = 0; i < nin; ++i) {
                in_line_first[static_cast<std::size_t>(i) + 1] =
                    in_line_first[static_cast<std::size_t>(i)] +
                    static_cast<std::uint64_t>(piece_lattice[static_cast<std::size_t>(entries.in_ref[static_cast<std::size_t>(i)].piece)].size()) * l_d * l_d;
            }
            const std::uint64_t entry_lines_total = in_line_first[static_cast<std::size_t>(nin)];
            std::vector<Real> family(static_cast<std::size_t>(nin + nL), 0.0);
            std::vector<int> own_points(static_cast<std::size_t>(nL), 0);
            const int own_count = std::max(1, l_p * l_p);
            // THE STATES THAT MAKE LINES OF THEIR OWN: every patch but a box and the FRONT of a surface lying in a face
            // (that one leaves at once through its face, and its lines are the entries' reversed). The BACK of a
            // two-sided surface lying in a face (the inside of a body that fills its cell against the face) has no
            // entry's line to be the reverse of: its lines go from the face into the cell and are its own, made from
            // the fragments the surface's entry pieces cut. A fragment is the patch's own where it is cut by an entry
            // piece exactly for a patch lying in a face.
            const auto makes_own_lines = [&](const Patch& P) { return !P.box && (P.face < 0 || P.side < 0); };
            const auto fragment_counts = [&](const Patch& P, const Fragment& fr) {
                return (P.face >= 0 ? fr.entry_piece >= 0 : fr.entry_piece < 0) && fr.area > 0.0;
            };
            for (int i = 0; i < nin; ++i) {
                const EntryRef ref = entries.in_ref[static_cast<std::size_t>(i)];
                family[static_cast<std::size_t>(i)] =
                    static_cast<Real>(piece_lattice[static_cast<std::size_t>(ref.piece)].size()) * l_d * l_d /
                    entries.in_measure[static_cast<std::size_t>(i)];
            }
            for (int a = 0; a < nA; ++a) {
                const int patch_index = patches.patch_of_arriving(a);
                const Patch& P = patches.patch(patch_index);
                if (!makes_own_lines(P)) {
                    continue;
                }
                Real area = 0.0;
                for (const int fi : P.fragments) {
                    const Fragment& fr = patches.fragments()[static_cast<std::size_t>(fi)];
                    area += fragment_counts(P, fr) ? fr.area : Real(0.0);
                }
                const int l = patches.leaving_of(a);
                if (!(area > 0.0) || !(patches.state_measure(l) > 0.0)) {
                    continue;
                }
                own_points[static_cast<std::size_t>(l)] = own_count;
                family[static_cast<std::size_t>(nin + l)] =
                    static_cast<Real>(own_count) * (P.uniform ? K * K : 1) * l_d * l_d / patches.state_measure(l);
            }
            std::vector<std::uint64_t> own_line_first(static_cast<std::size_t>(nA) + 1, 0);
            for (int a = 0; a < nA; ++a) {
                const Patch& Pa = patches.patch(patches.patch_of_arriving(a));
                own_line_first[static_cast<std::size_t>(a) + 1] =
                    own_line_first[static_cast<std::size_t>(a)] +
                    static_cast<std::uint64_t>(own_points[static_cast<std::size_t>(patches.leaving_of(a))]) * (Pa.uniform ? K * K : 1) * l_d * l_d;
            }
            // THE TWO-SIDED SURFACE A LINE REACHES AT A FACE: where a line that leaves through a face meets a surface
            // lying in that face that is TWO-SIDED (a transmitting or partly covered one: its back is the inside of the
            // body), the line does not end there (that is a one-sided surface's back, which absorbs: the sink): it
            // crosses the surface, arriving at its back and going on from its front, and leaves through the face. Its
            // piece, or -1.
            const auto through_piece = [&](const RayExit& exit, Vec3 d) {
                bool leaves_by = false;
                const int o = locator.find(exit.face, exit.st, d, &leaves_by);
                if (o < 0 || !leaves_by) {
                    return -1;
                }
                const int j = patches.in_face_piece(entries.out_ref[static_cast<std::size_t>(o)].piece, exit.st);
                return j >= 0 && pieces[static_cast<std::size_t>(j)].two_sided &&
                               pieces[static_cast<std::size_t>(j)].face == exit.face
                           ? j
                           : -1;
            };
            const auto family_of = [&](const End& e) -> Real {
                switch (e.kind) {
                    case Kind::IN:
                        return family[static_cast<std::size_t>(e.index)];
                    case Kind::LEAVE:
                        return family[static_cast<std::size_t>(nin + e.index)];
                    case Kind::ARRIVE:
                        return family[static_cast<std::size_t>(nin + patches.leaving_of(e.index))];
                    case Kind::OUT:
                        return family[static_cast<std::size_t>(reverse_in(e.index))];
                    default:
                        return 0.0;
                }
            };

            // The walk along one line of the family of `previous` (nominal weight `nominal`, the
            // inverse of the family's density there) from the state `previous` at the point q in the
            // direction d (the crossings of the content in order, `start_patch` the patch the line
            // starts on when it starts in a face's surface), booking its gaps, each with its own
            // weight (above); an in-entry's line carries `entering_line` (the law's question at the
            // entry), a state's does not.
            const auto walk = [&](Collector& c, End previous, Vec3 q, Vec3 d, Real nominal,
                                  const std::vector<Crossing>& crossings, int start_patch, const Line* entering_line,
                                  bool leaves, const RayExit& exit, int previous_piece, int previous_side,
                                  int previous_patch) {
                // The walk along the line: `previous` is the state that begins the
                // next gap (the far side of the last crossing; the entry at first).
                Vec3 previous_point = q;
                const Real q_origin = 1.0 / nominal;
                bool previous_is_origin = true;
                Real w = nominal;
                // The weight of a gap from x to y: one over the densities of the families that can
                // find it (the line's own, the family at the gap's start when it is not the line's
                // origin, the family at its end).
                const auto gap_weight = [&](const End& x, const End& y) {
                    return 1.0 / (q_origin + (previous_is_origin ? Real(0.0) : family_of(x)) + family_of(y));
                };
                int depth = 0;
                std::map<int, int> inside;
                // The closed solids that transmit (glass): `solid` counts those the line is inside, the
                // region's medium not being there. A line that begins inside one (it enters the cell
                // through a face inside the solid, or starts on its surface going in) meets the solid's
                // BACK first: for a mesh whose first crossing is a back one the line began inside it.
                int solid = 0;
                std::map<int, int> inside_solid;
                {
                    for (const Crossing& cr : crossings) {
                        const int mesh = pieces[static_cast<std::size_t>(cr.piece)].mesh;
                        if (mesh >= 0 && opaque.at(mesh) == 0 && inside_solid.find(mesh) == inside_solid.end()) {
                            inside_solid[mesh] = cr.front_first ? 0 : 1;
                            solid += cr.front_first ? 0 : 1;
                        }
                    }
                }
                for (const Crossing& cr : crossings) {
                    const Piece& met = pieces[static_cast<std::size_t>(cr.piece)];
                    const Vec3 point = cr.t > 0.0 ? q + cr.t * d : q;
                    const bool at_entry = cr.t == 0.0 && start_patch >= 0 && &cr == &crossings.front();
                    const int near_side = cr.front_first ? 1 : -1, far_side = -near_side;
                    const int patch_near = at_entry ? start_patch : patches.find(cr.piece, near_side, point, -1);
                    const int patch_far = at_entry ? -1 : patches.find(cr.piece, far_side, point, -1);
                    // A partly covered surface: the crossing is there only where the
                    // surface is (the kind's own answer at the point).
                    Answer known;
                    bool have_known = false;
                    const bool non_uniform = patch_near >= 0 && !patches.patch(patch_near).uniform;
                    if (partial[static_cast<std::size_t>(cr.piece)] || non_uniform) {
                        have_known = event_at(c, cr.piece, point, previous_point, d,
                                              previous.kind == Kind::IN ? entering_line : nullptr,
                                              previous.kind == Kind::LEAVE ? previous_piece : -1, &known);
                        if (!have_known && partial[static_cast<std::size_t>(cr.piece)]) {
                            continue;  // a hole: no crossing
                        }
                    }
                    c.crossings += 1;
                    End near_end{Kind::SINK, 0};
                    if (patch_near >= 0) {
                        const int s = patches.arriving_state(patch_near, -1.0 * d);
                        if (s >= 0) {
                            near_end = {Kind::ARRIVE, s};
                        } else {
                            c.unplaced += 1;
                        }
                    }
                    End far_end{Kind::SINK, 0};
                    if (patch_far >= 0) {
                        const int s = patches.leaving_state(patch_far, d);
                        if (s >= 0) {
                            far_end = {Kind::LEAVE, s};
                        } else {
                            c.unplaced += 1;
                        }
                    }
                    const bool matter = met.mesh >= 0 && opaque.at(met.mesh) != 0;
                    if (depth == 0) {
                        w = gap_weight(previous, near_end);
                        const Real gap_length = length(point - previous_point);
                        std::vector<PatchSet::BoxPiece> crossed;
                        const bool in_solid = solid > 0;
                        medium_gap(c, previous, near_end, w, previous_point, d, gap_length, &crossed, in_solid);
                        // What arrives at a state is the line's whole weight: the part that passed
                        // (from the state that began the gap, an in-entry's or a leaving state's)
                        // and the part the boxes collided, which arrives as the boxes' flights to
                        // the state (their pairs of (VOL), along the line's own direction: a box's
                        // leaving state of that direction), summed (collided_share). The part that
                        // comes from the sink is only the collided one.
                        const Real through = in_solid ? Real(1.0) : std::exp(-sigma * gap_length);
                        const Real flights = collided_share(crossed, gap_length, true);
                        const Real returns = collided_share(crossed, gap_length, false);
                        const bool from_real = previous.kind == Kind::IN || previous.kind == Kind::LEAVE;
                        if (near_end.kind == Kind::ARRIVE) {
                            if (from_real) {
                                arrival(c, near_end.index, patch_near, cr.piece, near_side, point, d, previous_point,
                                        w * through, previous.kind == Kind::IN ? entering_line : nullptr,
                                        have_known ? &known : nullptr, previous.kind == Kind::IN,
                                        previous.kind == Kind::LEAVE ? previous_piece : -1);
                            }
                            if (flights > 0.0) {
                                arrival(c, near_end.index, patch_near, cr.piece, near_side, point, d, previous_point,
                                        w * flights, previous.kind == Kind::IN ? entering_line : nullptr,
                                        have_known ? &known : nullptr, false,
                                        previous.kind == Kind::LEAVE ? previous_piece : -1);
                            }
                        }
                        if (previous.kind == Kind::LEAVE) {
                            if (near_end.kind == Kind::ARRIVE) {
                                // (the reversed line leaves the surface the line met: the piece it crossed)
                                arrival(c, patches.arriving_of(previous.index), previous_patch, previous_piece,
                                        previous_side, previous_point, -1.0 * d, point, w * through, nullptr, nullptr,
                                        false, cr.piece);
                            }
                            if (returns > 0.0) {
                                arrival(c, patches.arriving_of(previous.index), previous_patch, previous_piece,
                                        previous_side, previous_point, -1.0 * d, point, w * returns, nullptr, nullptr,
                                        false, cr.piece);
                            }
                        }
                    }
                    if (matter) {
                        int& n = inside[met.mesh];
                        const int before = n;
                        n = cr.front_first ? n + 1 : std::max(0, n - 1);
                        depth += n - before;
                    } else if (met.mesh >= 0) {
                        // A crossing of a closed solid that transmits: the medium of the region is
                        // absent inside it (only a transmission through the surface changes it: the
                        // line goes straight through; a reflection is another line).
                        int& n = inside_solid[met.mesh];
                        const int before = n;
                        n = cr.front_first ? n + 1 : std::max(0, n - 1);
                        solid += n - before;
                    }
                    if (at_entry) {
                        // AN ENTRY'S LINE ENDS AT THE SURFACE LYING IN ITS FACE. What the surface does to the light
                        // that enters (the event just booked) is the law's; the light goes on from the surface's BACK,
                        // whose states have lines of their own (their family, above), so that every segment from the
                        // back into the cell is found by the families of its two ends. The entry's straight
                        // continuation would find the same segments a third time, a producer the densities of the other
                        // two do not count: booked as a gap from the sink, it takes the share of the state it reaches
                        // (the reverse of its gap) from the state's transfers. The same rule is below: the reverse of a
                        // line that leaves through a surface lying in its exit face is the entry's own line at that
                        // surface, which the entry's lines book.
                        return;
                    }
                    previous = far_end;
                    previous_is_origin = false;
                    previous_point = point;
                    previous_piece = cr.piece;
                    previous_side = far_side;
                    previous_patch = patch_far;
                }
                if (leaves && depth == 0) {
                    const FaceGeometry& out_face = geometry.faces[static_cast<std::size_t>(exit.face)];
                    End end{Kind::SINK, 0};
                    // (a two-sided surface lying in the face was crossed as the last crossing: the line passes it)
                    const bool crossed_surface =
                        !crossings.empty() && crossings.back().t == exit.distance &&
                        pieces[static_cast<std::size_t>(crossings.back().piece)].face == exit.face &&
                        pieces[static_cast<std::size_t>(crossings.back().piece)].two_sided;
                    bool held = crossed_surface ? false : in_footprint(out_face, exit.st);
                    if (held && face_partial[static_cast<std::size_t>(exit.face)]) {
                        // A hole lets the line out: the kind's own answer from the
                        // middle of the gap says whether it leaves there.
                        Discard discard;
                        Line probe;
                        probe.start = Line::Start::INSIDE;
                        probe.origin = 0.5 * (previous_point + exit.point);
                        probe.direction = d;
                        probe.weight = {1.0, 1.0, 1.0};
                        ++c.probes;
                        const Answer through = lines.rays.answer(probe, discard);
                        held = !(through.kind == Answer::Kind::PASS && through.face == exit.face);
                    }
                    if (!held) {
                        const int out = locator.find(exit.face, exit.st, d);
                        if (out >= 0) {
                            end = {Kind::OUT, out};
                        } else {
                            c.unplaced += 1;
                        }
                    }
                    w = gap_weight(previous, end);
                    const Real gap_length = length(exit.point - previous_point);
                    std::vector<PatchSet::BoxPiece> crossed;
                    const bool in_solid = solid > 0;
                    medium_gap(c, previous, end, w, previous_point, d, gap_length, &crossed, in_solid);
                    if (previous.kind == Kind::LEAVE) {
                        const Real through = in_solid ? Real(1.0) : std::exp(-sigma * gap_length);
                        const Real returns = collided_share(crossed, gap_length, false);
                        // (the reverse of a line that leaves through a face is a line that ENTERS through it)
                        Line reversed;
                        reversed.start = Line::Start::ENTER;
                        reversed.face = exit.face;
                        reversed.st = exit.st;
                        reversed.direction = -1.0 * d;
                        if (end.kind == Kind::OUT && !crossed_surface) {
                            arrival(c, patches.arriving_of(previous.index), previous_patch, previous_piece,
                                    previous_side, previous_point, -1.0 * d, exit.point, w * through, &reversed,
                                    nullptr, true, -1);
                        }
                        if (returns > 0.0) {
                            arrival(c, patches.arriving_of(previous.index), previous_patch, previous_piece,
                                    previous_side, previous_point, -1.0 * d, exit.point, w * returns, &reversed,
                                    nullptr, false, -1);
                        }
                    }
                } else if (depth == 0) {
                    // A line that meets no face (a convex region has none but by rounding): what
                    // is left of its weight travels to nothing, the sink.
                    w = gap_weight(previous, End{Kind::SINK, 0});
                    c.open_ends += 1;
                    c.open_weight += w;
                    add_gap(c, previous, End{Kind::SINK, 0}, w, Ends{previous_point, previous_point, d, true, false});
                } else {
                    // A line that ends inside opaque matter (a closed mesh clipped by a face of the
                    // cell): the rest of its weight lies in the matter, which is no state; the gaps
                    // before it were booked as they were met, and the weight of this end is named.
                    c.matter_ends += 1;
                    c.matter_weight += nominal;
                }
            };

            // Dense parallel bundles can share one projection. Keep large triangle sets
            // and sparse positions on the tree rather than scanning a mostly empty view.
            const auto entry_direction = [&](int face, int square, int a, int b) {
                const Vec2 sq{(square % K + (a + DIRECTION_SHIFT.x) / l_d) / K,
                              (square / K + (b + DIRECTION_SHIFT.y) / l_d) / K};
                return shared_face_square_direction(face_frame[face], sq, false);
            };
            std::vector<std::size_t> offsets;
            std::vector<std::vector<EntrySample>> views;
            if (BOLT_RASTER_CONSTRUCTION && l_d == 1 && !members.empty() && members.size() <= 32) {
                offsets.resize(nin);
                views.resize(geometry.faces.size() * K * K);
                for (int i = 0; i < nin; ++i) {
                    const auto ref = entries.in_ref[i];
                    const int face = entries.pieces[ref.piece].face;
                    auto& view = views[face * K * K + ref.square];
                    offsets[i] = view.size();
                    for (const auto& pos : piece_lattice[ref.piece]) {
                        view.push_back({geometry.faces[face].point(pos.st), {}, false, {}});
                    }
                }
#pragma omp parallel for schedule(dynamic, 1)
                for (int k = 0; k < static_cast<int>(views.size()); ++k) {
                    auto& view = views[k];
                    if (view.size() < members.size()) {
                        view.clear();
                        continue;
                    }
                    const auto d = entry_direction(k / (K * K), k % (K * K), 0, 0);
                    for (auto& s : view) {
                        s.leaves = ray_exit(geometry, s.origin, d, s.exit);
                    }
                    tree.raster_entries(d, view);
                }
                if (auto* counts = query_counts()) {
                    auto bytes = offsets.capacity() * sizeof(std::size_t) + views.capacity() * sizeof(views[0]);
                    for (const auto& view : views) {
                        bytes += view.capacity() * sizeof(EntrySample);
                        for (const auto& sample : view) {
                            bytes += sample.hits.capacity() * sizeof(TriangleTree::Layers::value_type);
                        }
                    }
                    counts->entry_capacity = std::max(counts->entry_capacity, static_cast<long long>(bytes));
                }
            }
#pragma omp parallel for schedule(dynamic, 4)
            for (long i = 0; i < static_cast<long>(nin); ++i) {
                Collector& c = collectors[static_cast<std::size_t>(omp_get_thread_num())];
                const EntryRef ref = entries.in_ref[static_cast<std::size_t>(i)];
                const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(ref.piece)];
                const FaceGeometry& face = geometry.faces[static_cast<std::size_t>(pc.face)];
                const auto* view = views.empty() ? nullptr : &views[pc.face * K * K + ref.square];
                const auto& positions = piece_lattice[static_cast<std::size_t>(ref.piece)];
                const bool paired = BOLT_RASTER_CONSTRUCTION && l_d == 1 && positions.size() == 2 && !tree.empty();
                std::array<TriangleTree::Layers, 2> layers;
                std::array<RayExit, 2> exits;
                std::array<bool, 2> leaves_at{};
                std::vector<Crossing> crossings;
                for (std::size_t jpos = 0; jpos < positions.size(); ++jpos) {
                    const Position2& pos = positions[jpos];
                    const Vec3 q = face.point(pos.st);
                    const int start_patch = patches.in_face_patch(ref.piece, pos.st);
                    const int start_piece = start_patch >= 0 ? patches.in_face_piece(ref.piece, pos.st) : -1;
                    for (int b = 0; b < l_d; ++b) {
                        for (int a = 0; a < l_d; ++a) {
                            const Vec3 d = entry_direction(pc.face, ref.square, a, b);
                            const Real w = pos.weight * pi_over / (static_cast<Real>(l_d) * l_d);
                            c.lines += 1;
                            const auto limit = [&](Vec3 origin, int j) {
                                leaves_at[j] = ray_exit(geometry, origin, d, exits[j]);
                                return leaves_at[j] ? std::max<Real>(exits[j].distance, 0)
                                                    : std::numeric_limits<Real>::infinity();
                            };
                            const auto* sample = view && !view->empty() ? &(*view)[offsets[i] + jpos] : nullptr;
                            // Consume layers in the scalar path's contribution order, including ties.
                            if (!sample && !paired) {
                                tree.all_hits(q, d, limit(q, 0), &layers[0]);
                            } else if (!sample && jpos == 0) {
                                const Vec3 other = face.point(positions[1].st);
                                tree.paired_hits({q, other}, d, {limit(q, 0), limit(other, 1)}, layers);
                            }
                            const auto j = paired ? jpos : 0;
                            const auto& hits = sample ? sample->hits : layers[j];
                            const RayExit& exit = sample ? sample->exit : exits[j];
                            const bool leaves = sample ? sample->leaves : leaves_at[j];
                            crossings.clear();
                            if (start_patch >= 0) {
                                crossings.push_back({0.0, start_piece, true});
                            }
                            for (const auto& [t, j] : hits) {
                                crossings.push_back({t, j, dot(d, pieces[static_cast<std::size_t>(j)].frame.m) < 0.0});
                            }
                            if (leaves) {
                                const int through = through_piece(exit, d);
                                if (through >= 0) {
                                    crossings.push_back({exit.distance, through, false});
                                }
                            }
                            Line entering;
                            entering.start = Line::Start::ENTER;
                            entering.face = pc.face;
                            entering.st = pos.st;
                            entering.direction = d;
                            entering.key = static_cast<std::uint64_t>(i);

                            c.line_key = in_line_first[static_cast<std::size_t>(i)] + (jpos * l_d + b) * l_d + a;
                            c.seq = 0;
                                c.arr_seq = 0;
                            walk(c, End{Kind::IN, static_cast<int>(i)}, q, d, w, crossings, start_patch, &entering,
                                 leaves, exit, -1, 0, -1);
                        }
                    }
                }
            }

            // THE STATES' OWN LINES (the two-ended quadrature above). Every state with a surface of its
            // own makes `own_count` points of its support (the fragment the point (j + 1/2) / own_count
            // of the area falls in, at its centroid), `l_d x l_d` directions in each square of the
            // state (a uniform side's state holds all `K x K`; a side of squares' state its own
            // square), the state's exact measure shared over the lines, booked as any other segment
            // with its gaps' weights. A direction below the plane of the fragment the line starts on
            // is a direction the surface does not hold: its share of the measure is the SINK's, so that
            // the lines of a state sum to its measure. A surface lying in a face keeps the entries'
            // lines (it leaves at once through its face). The states no entry line reached are counted.
            std::vector<char> reached_by_entries(static_cast<std::size_t>(nA), 0);
            {
                std::vector<Real> reached(static_cast<std::size_t>(nA), 0.0);
                for (const Collector& c : collectors) {
                    for (int a = 0; a < nA; ++a) {
                        reached[static_cast<std::size_t>(a)] += c.arrived[static_cast<std::size_t>(a)];
                    }
                }
                for (int a = 0; a < nA; ++a) {
                    reached_by_entries[static_cast<std::size_t>(a)] =
                        reached[static_cast<std::size_t>(a)] > 0.0 ? 1 : 0;
                    const Patch& P = patches.patch(patches.patch_of_arriving(a));
                    if (!(reached[static_cast<std::size_t>(a)] > 0.0) && !P.box && P.face < 0) {
                        tau.unreached_states += 1;
                    }
                }
            }
#pragma omp parallel for schedule(dynamic, 4)
            for (long a = 0; a < static_cast<long>(nA); ++a) {
                Collector& c = collectors[static_cast<std::size_t>(omp_get_thread_num())];
                const int patch_index = patches.patch_of_arriving(static_cast<int>(a));
                const Patch& P = patches.patch(patch_index);
                const int l = patches.leaving_of(static_cast<int>(a));
                if (own_points[static_cast<std::size_t>(l)] == 0) {
                    continue;
                }
                const Real measure = patches.state_measure(l);
                const int squares = P.uniform ? K * K : 1;
                const int own_square = static_cast<int>(a) - patches.arriving_first(patch_index);
                std::vector<std::pair<Real, int>> hits;
                std::vector<Crossing> crossings;
                Real area = 0.0;
                for (const int fi : P.fragments) {
                    const Fragment& fr = patches.fragments()[static_cast<std::size_t>(fi)];
                    area += fragment_counts(P, fr) ? fr.area : Real(0.0);
                }
                const int points = own_points[static_cast<std::size_t>(l)];
                Real before = 0.0;
                std::size_t next = 0;
                const Fragment* last = nullptr;
                for (int j = 0; j < points; ++j) {
                    // The fragment the point's place on the cumulative area falls in.
                    const Real target = (static_cast<Real>(j) + 0.5) / static_cast<Real>(points) * area;
                    const Fragment* chosen = nullptr;
                    for (; next < P.fragments.size(); ++next) {
                        const Fragment& fr = patches.fragments()[static_cast<std::size_t>(P.fragments[next])];
                        if (!fragment_counts(P, fr)) {
                            continue;
                        }
                        chosen = last = &fr;
                        if (before + fr.area >= target) {
                            break;
                        }
                        before += fr.area;
                    }
                    if (chosen == nullptr) {
                        chosen = last;  // rounding at the end of the area
                    }
                    if (chosen == nullptr) {
                        continue;
                    }
                    const Fragment& fr = *chosen;
                    const Piece& source_piece = pieces[static_cast<std::size_t>(fr.piece)];
                    const Frame side_frame = P.side > 0 ? source_piece.frame
                                                        : Frame{source_piece.frame.t1, -1.0 * source_piece.frame.t2,
                                                                -1.0 * source_piece.frame.m};
                    const Vec3 q = fr.centroid;
                    for (int k = 0; k < squares; ++k) {
                        const int square = P.uniform ? k : own_square;
                        const int iu = square % K, iv = square / K;
                        for (int b = 0; b < l_d; ++b) {
                            for (int aa = 0; aa < l_d; ++aa) {
                                const Vec2 sq{(iu + (aa + DIRECTION_SHIFT.x) / l_d) / K,
                                              (iv + (b + DIRECTION_SHIFT.y) / l_d) / K};
                                const Vec3 d = shared_face_square_direction(P.uniform ? side_frame : P.frame, sq, true);
                                const Real w = measure / static_cast<Real>(squares) / static_cast<Real>(points) /
                                               (static_cast<Real>(l_d) * l_d);
                                c.line_key = entry_lines_total + own_line_first[static_cast<std::size_t>(a)] +
                                             (static_cast<std::uint64_t>(j) * squares + k) * l_d * l_d + static_cast<std::uint64_t>(b) * l_d + aa;
                                c.seq = 0;
                                c.arr_seq = 0;
                                if (!(dot(d, side_frame.m) > 0.0)) {
                                    c.sinks.push_back({source_of(End{Kind::LEAVE, l}), w, leave_moment(l, q, d, w), (c.line_key << 16) | c.seq++});
                                    c.below_weight += w;
                                    continue;
                                }
                                c.lines += 1;
                                RayExit exit;
                                const bool leaves = ray_exit(geometry, q, d, exit);
                                const Real tmax =
                                    leaves ? std::max<Real>(exit.distance, 0.0) : std::numeric_limits<Real>::infinity();
                                tree.all_hits(q, d, tmax, &hits);
                                crossings.clear();
                                for (const auto& [t, j2] : hits) {
                                    // THE SURFACE THE LINE STARTS ON cannot be met again: a piece is flat, and a line
                                    // that leaves the plane of its piece never returns to it, nor to a piece of the
                                    // same plane (another triangle of the face). A body's back is another piece (the
                                    // facets of a ball are flat pieces: the line inside meets the OTHER facets), so
                                    // excluding the plane excludes only what is impossible. In single precision the
                                    // test finds such a piece at a rounding distance (1e-8 and the like), which no
                                    // threshold of one value for both types separates; it is counted, and not a
                                    // crossing.
                                    if (pieces[static_cast<std::size_t>(j2)].plane ==
                                        pieces[static_cast<std::size_t>(fr.piece)].plane) {
                                        c.own_plane_hits += t > SELF_HIT ? 1 : 0;
                                        continue;
                                    }
                                    if (t <= SELF_HIT) {
                                        continue;  // another plane's surface at the point the line starts on (a
                                                   // contact)
                                    }
                                    crossings.push_back(
                                        {t, j2, dot(d, pieces[static_cast<std::size_t>(j2)].frame.m) < 0.0});
                                }
                                if (leaves) {
                                    const int through = through_piece(exit, d);
                                    if (through >= 0) {
                                        crossings.push_back({exit.distance, through, false});
                                    }
                                }
                                walk(c, End{Kind::LEAVE, l}, q, d, w, crossings, -1, nullptr, leaves, exit, fr.piece,
                                     P.side, patch_index);
                            }
                        }
                    }
                }
            }

            // The sums G[d, s], by source, in the order of the source and the destination.
            std::vector<Triple> all;
            std::vector<Real> sink(static_cast<std::size_t>(nin + nL), 0.0);
            std::vector<Moment> sink_mom(static_cast<std::size_t>(nin + nL), Moment{});
            std::vector<Real> arrived(static_cast<std::size_t>(nA), 0.0);
            std::vector<Colour> albedo(static_cast<std::size_t>(nA), Colour{});
            std::vector<Real> arrived_x(static_cast<std::size_t>(nA), 0.0),
                arrived_z(static_cast<std::size_t>(nA), 0.0);
            std::map<std::uint64_t, Colour> law, law_x;
            // The terms accumulated into the sums of each arriving state (the collectors' counts, summed; the
            // sum of the collectors' partial sums adds one term for each collector).
            std::vector<long> x_den_ops(static_cast<std::size_t>(nA), 0), z_den_ops(static_cast<std::size_t>(nA), 0),
                x_num_terms(static_cast<std::size_t>(nA), 0), z_num_terms(static_cast<std::size_t>(nA), 0);
            std::vector<Real> x_den_mass(static_cast<std::size_t>(nA), 0.0),
                z_den_mass(static_cast<std::size_t>(nA), 0.0), response_allowance(static_cast<std::size_t>(nA), 0.0);
            const long collector_count = static_cast<long>(collectors.size());
            std::vector<SinkEntry> all_sinks;
            std::vector<ArrivalTerm> all_terms;
            tau.first_rays.assign(static_cast<std::size_t>(nA), Colour{});
            for (Collector& c : collectors) {
                tau.lines += c.lines;
                tau.probes += c.probes;
                tau.crossings += c.crossings;
                tau.segments += c.segments;
                tau.unplaced += c.unplaced;
                tau.arrivals += c.arrivals;
                tau.law_lost += c.law_lost;
                all_terms.insert(all_terms.end(), c.terms.begin(), c.terms.end());
                tau.narrow_lobes += c.narrow_lobes;
                tau.trace.insert(tau.trace.end(), c.trace.begin(), c.trace.end());
                tau.narrow_arrivals += c.narrow_arrivals;
                tau.rejected.insert(tau.rejected.end(), c.rejected.begin(), c.rejected.end());
                tau.law_draws += c.law_draws;
                tau.matter_ends += c.matter_ends;
                tau.matter_weight += c.matter_weight;
                tau.open_ends += c.open_ends;
                tau.open_weight += c.open_weight;
                tau.below_weight += c.below_weight;
                for (const auto& [key, acc] : c.by_lobe) {
                    LobeAccounts& total = tau.by_lobe[key];
                    total.weight += acc.weight;
                    total.budget += acc.budget;
                    total.raw += acc.raw;
                    total.stored += acc.stored;
                    total.dropped += acc.dropped;
                    total.loss += acc.loss;
                    total.reference_weight += acc.reference_weight;
                    total.reference_budget += acc.reference_budget;
                    total.reference_value += acc.reference_value;
                }
                tau.own_plane_hits += c.own_plane_hits;
                tau.response_top = std::max(tau.response_top, c.response_top);
                if (tau.table_fault.empty() && !c.response_fault.empty()) {
                    tau.table_fault = c.response_fault;
                }
                all.insert(all.end(), c.triples.begin(), c.triples.end());
                all_sinks.insert(all_sinks.end(), c.sinks.begin(), c.sinks.end());
                for (int a = 0; a < nA; ++a) {
                    arrived[static_cast<std::size_t>(a)] += c.arrived[static_cast<std::size_t>(a)];
                    albedo[static_cast<std::size_t>(a)] =
                        albedo[static_cast<std::size_t>(a)] + c.albedo[static_cast<std::size_t>(a)];
                }
                for (const auto& [key, v] : c.law) {
                    Colour& t = law[key];
                    t = t + v;
                }
                for (const auto& [key, v] : c.law_x) {
                    Colour& t = law_x[key];
                    t = t + v;
                }
                for (int a = 0; a < nA; ++a) {
                    Colour& rx = tau.first_rays[static_cast<std::size_t>(a)];
                    rx = rx + c.rays_x[static_cast<std::size_t>(a)];
                    arrived_x[static_cast<std::size_t>(a)] += c.arrived_x[static_cast<std::size_t>(a)];
                    arrived_z[static_cast<std::size_t>(a)] += c.arrived_z[static_cast<std::size_t>(a)];
                    const std::size_t i = static_cast<std::size_t>(a);
                    x_den_ops[i] += c.x_den_ops[i];
                    z_den_ops[i] += c.z_den_ops[i];
                    x_num_terms[i] += c.x_num_terms[i];
                    z_num_terms[i] += c.z_num_terms[i];
                    x_den_mass[i] += c.x_den_mass[i];
                    z_den_mass[i] += c.z_den_mass[i];
                    response_allowance[i] = std::max(response_allowance[i], c.response_allowance[i]);
                }
                c = Collector{};
            }
            {
                // the ledger's sums over the arrivals, by key and in the fixed tree (formula_tau.hpp)
                std::sort(all_terms.begin(), all_terms.end(),
                          [](const ArrivalTerm& a, const ArrivalTerm& b) { return a.key < b.key; });
                const long count = static_cast<long>(all_terms.size());
                const long leaves = (count + TAU_TERM_LEAF - 1) / TAU_TERM_LEAF;
                float total[TAU_TERM_FIELDS];
                for (int f = 0; f < TAU_TERM_FIELDS; ++f) {
                    std::vector<float> leaf(static_cast<std::size_t>(leaves), 0.0f);
                    for (long i = 0; i < count; ++i) {
                        leaf[static_cast<std::size_t>(i / TAU_TERM_LEAF)] += all_terms[static_cast<std::size_t>(i)].v[f];
                    }
                    total[f] = tau_tree_sum(leaf.data(), 0, leaves);
                }
                tau.mass_branches = total[0];
                tau.mass_wide = total[1];
                tau.mass_narrow = total[2];
                tau.z_to_states = total[3];
                tau.z_lost = total[4];
                tau.x_to_states = total[5];
                tau.x_lost = total[6];
                tau.first_rays_no_patch = total[7];
                tau.first_rays_no_square = total[8];
                tau.unrepresented_no_patch = total[9];
                tau.unrepresented_no_square = total[10];
                tau.material_weight = total[11];
                tau.material_excess = total[12];
                tau.material_shortfall = total[13];
                tau.material_loss = total[14];
            }
            // The sums that feed the balance's choice (G and the sink) are added in the order of (key, order): the same on the device.
            std::sort(all.begin(), all.end(), [](const Triple& a, const Triple& b) {
                if (a.source != b.source) {
                    return a.source < b.source;
                }
                return a.destination != b.destination ? a.destination < b.destination : a.order < b.order;
            });
            std::sort(all_sinks.begin(), all_sinks.end(), [](const SinkEntry& a, const SinkEntry& b) {
                return a.source != b.source ? a.source < b.source : a.order < b.order;
            });
            for (const SinkEntry& se : all_sinks) {
                sink[static_cast<std::size_t>(se.source)] += se.weight;
                for (std::size_t k = 0; k < MOMENT_COMPONENTS; ++k) {
                    sink_mom[static_cast<std::size_t>(se.source)][k] += se.mom[k];
                }
            }
            all_sinks = {};
            tau.in_columns.resize(static_cast<std::size_t>(nin));
            tau.leave_columns.resize(static_cast<std::size_t>(nL));
            const auto column_of = [&](int source) -> Column& {
                return source < nin ? tau.in_columns[static_cast<std::size_t>(source)]
                                    : tau.leave_columns[static_cast<std::size_t>(source - nin)];
            };
            // THE ELEMENTS: the exact measure of each (an in-entry's, a state's in the tables' basis),
            // the node a destination belongs to (the element that is the reverse of the arriving
            // state, the in-entry that is the reverse of an out-entry), and, for the measurement of
            // the tables, the segments each element's lines made and the largest weight of one.
            const int nodes = nin + nL;
            std::vector<Real> exact(static_cast<std::size_t>(nodes), 0.0);
            for (int i = 0; i < nin; ++i) {
                exact[static_cast<std::size_t>(i)] = entries.in_measure[static_cast<std::size_t>(i)];
            }
            for (int l = 0; l < nL; ++l) {
                exact[static_cast<std::size_t>(nin + l)] = patches.state_measure(l);
            }
            const auto node_of = [&](int d) { return d < nA ? nin + patches.leaving_of(d) : reverse_in(d - nA); };
            std::vector<long> element_segments(static_cast<std::size_t>(nodes), 0);
            std::vector<Real> element_largest(static_cast<std::size_t>(nodes), 0.0);
            for (std::size_t k = 0; k < all.size();) {
                std::size_t m = k;
                Real w = 0.0;
                Moment mom{};
                while (m < all.size() && all[m].source == all[k].source && all[m].destination == all[k].destination) {
                    w += all[m].weight;
                    element_segments[static_cast<std::size_t>(all[m].source)] += 1;
                    element_largest[static_cast<std::size_t>(all[m].source)] =
                        std::max(element_largest[static_cast<std::size_t>(all[m].source)], all[m].weight);
                    for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                        mom[q] += all[m].mom[q];
                    }
                    ++m;
                }
                Column& col = column_of(all[k].source);
                col.nu += w;
                if (all[k].destination < nA) {
                    col.arrive.push_back(all[k].destination);
                    col.arrive_tau.push_back(w);
                    col.arrive_mom.push_back(mom);
                } else {
                    col.out.push_back(all[k].destination - nA);
                    col.out_tau.push_back(w);
                    col.out_mom.push_back(mom);
                }
                k = m;
            }
            // THE TABLES ARE HANDED OUT AS A RECIPROCAL SUB-MEASURE of the exact measures, the loss
            // booked. The lines made a symmetric table G (a line adds its weight at both its ends),
            // a sink weight sigma and, for every element a, an EXACT measure e_a (an in-entry's, pi
            // times a uniform side's area, a square's share of it, a box's collisions). The candidate
            // J is G after finitely many sweeps of the damped symmetric scaling, written on the EDGES
            // in the logarithm (u_a = 1/2 log(e_a / r_a), r_a the row with the sink; log J_ab += u_a +
            // u_b, log sigma_a += u_a: no end factor is accumulated, so nothing can diverge; the rows by
            // a stable log-sum-exp), up to `FormulaCounts::balance_sweeps`, stopped earlier by the
            // residual's own decrease. From any finite symmetric J the cell hands out
            //     D_ab = e_a J_ab / r_a,   h_a = e_a sigma_a / r_a,
            //     H_ab = min(D_ab, D_ba),  l_a = sum_b (D_ab - H_ab),
            // and the transfer P(b <- a) = H_ab / e_a: H = H^T >= 0 is the largest reciprocal table below
            // both directions' estimates; what is refused goes to the quadrature LOSS l, never back to
            // the source and never to another edge; H 1 + h + l = e, so no element sends more than
            // it receives and the uniform furnace F_b = (1 / e_b) sum_a e_a P(b <- a) = 1 - (h_b + l_b) /
            // e_b <= 1 never brightens. Where the exact balance holds H is the balanced table and l = 0;
            // an element with a target and no line at all has l = e. Per connected component of the
            // support graph the candidate of least loss is kept among the raw table and the checkpoints
            // 16, 32, 64, ... of the sweeps. balance_stop: 0 rounded, 1 settled, 2 flat, 3 not
            // decreasing, 4 at the limit.
            const SlotGraph graph = slot_graph(tau, nin, nodes, nA, node_of);
            const std::size_t slot_count = graph.to.size();
            const Real NEG = -std::numeric_limits<Real>::infinity();
            std::vector<Real> raw(slot_count, 0.0), log_j(slot_count, NEG), log_s(static_cast<std::size_t>(nodes), NEG),
                log_e(static_cast<std::size_t>(nodes), NEG), row_ratio(static_cast<std::size_t>(nodes), 0.0);
            long unmatched = 0;
            for (int s = 0; s < nodes; ++s) {
                const Column& col = column_of(s);
                int slot = graph.start[static_cast<std::size_t>(s)];
                for (const Real v : col.arrive_tau) {
                    raw[static_cast<std::size_t>(slot++)] = v;
                }
                for (const Real v : col.out_tau) {
                    raw[static_cast<std::size_t>(slot++)] = v;
                }
                if (exact[static_cast<std::size_t>(s)] > 0.0) {
                    log_e[static_cast<std::size_t>(s)] = log_of(exact[static_cast<std::size_t>(s)]);
                }
                if (sink[static_cast<std::size_t>(s)] > 0.0) {
                    log_s[static_cast<std::size_t>(s)] = log_of(sink[static_cast<std::size_t>(s)]);
                }
            }
            for (std::size_t slot = 0; slot < slot_count; ++slot) {
                const int back = graph.rev[slot];
                unmatched += back < 0 ? 1 : 0;
                // The table is symmetric by its construction; the two sums of one pair differ by the
                // rounding of the order they were added in: the candidate takes their mean.
                const Real w = back >= 0 ? Real(0.5) * (raw[slot] + raw[static_cast<std::size_t>(back)]) : raw[slot];
                log_j[slot] = w > 0.0 ? log_of(w) : NEG;
            }
            const std::vector<Real> log_j0 = log_j;
            const auto log_row = [&](const std::vector<Real>& lj, const std::vector<Real>& ls, int s) {
                Real m = ls[static_cast<std::size_t>(s)];
                for (int slot = graph.start[static_cast<std::size_t>(s)];
                     slot < graph.start[static_cast<std::size_t>(s) + 1]; ++slot) {
                    m = std::max(m, lj[static_cast<std::size_t>(slot)]);
                }
                if (!(m > NEG)) {
                    return NEG;
                }
                Real sum =
                    ls[static_cast<std::size_t>(s)] > NEG ? exp_of(ls[static_cast<std::size_t>(s)] - m) : Real(0.0);
                for (int slot = graph.start[static_cast<std::size_t>(s)];
                     slot < graph.start[static_cast<std::size_t>(s) + 1]; ++slot) {
                    if (lj[static_cast<std::size_t>(slot)] > NEG) {
                        sum += exp_of(lj[static_cast<std::size_t>(slot)] - m);
                    }
                }
                return m + log_of(sum);
            };
            // The elements the hand-out acts on: a target and a row (a line at all).
            std::vector<char> active(static_cast<std::size_t>(nodes), 0);
            std::vector<Real> log_r(static_cast<std::size_t>(nodes), NEG);
            for (int s = 0; s < nodes; ++s) {
                log_r[static_cast<std::size_t>(s)] = log_row(log_j, log_s, s);
                active[static_cast<std::size_t>(s)] =
                    exact[static_cast<std::size_t>(s)] > 0.0 && log_r[static_cast<std::size_t>(s)] > NEG ? 1 : 0;
                if (exact[static_cast<std::size_t>(s)] > 0.0 && log_r[static_cast<std::size_t>(s)] > NEG) {
                    row_ratio[static_cast<std::size_t>(s)] =
                        exp_of(log_r[static_cast<std::size_t>(s)] - log_e[static_cast<std::size_t>(s)]);
                } else if (exact[static_cast<std::size_t>(s)] > 0.0) {
                    (s < nin ? tau.balance_unscaled_entries : tau.balance_unscaled_states) += 1;
                }
            }
            // THE SUPPORT GRAPH of the active elements (an edge where J > 0): its connected components
            // are kept apart. A component with no sink and no odd cycle (no self line: bipartite)
            // whose two sides' targets differ has no exact scaling at all (any symmetric table has
            // the same total on its two sides), its relative residual is at least the difference over
            // the sum: PROVEN, counted and said. Nothing else is claimed about a component's
            // feasibility (a flat residual is "not converged", never a proof).
            std::vector<int> component(static_cast<std::size_t>(nodes), -1);
            std::vector<std::vector<int>> comp_members;
            {
                std::vector<char> side(static_cast<std::size_t>(nodes), 0);
                std::vector<int> stack;
                for (int root = 0; root < nodes; ++root) {
                    if (!active[static_cast<std::size_t>(root)] || component[static_cast<std::size_t>(root)] >= 0) {
                        continue;
                    }
                    const int id = static_cast<int>(comp_members.size());
                    comp_members.emplace_back();
                    bool grounded = false;
                    Real sum_side[2] = {0.0, 0.0};
                    component[static_cast<std::size_t>(root)] = id;
                    stack.assign(1, root);
                    while (!stack.empty()) {
                        const int s = stack.back();
                        stack.pop_back();
                        comp_members[static_cast<std::size_t>(id)].push_back(s);
                        sum_side[static_cast<int>(side[static_cast<std::size_t>(s)])] +=
                            exact[static_cast<std::size_t>(s)];
                        grounded = grounded || sink[static_cast<std::size_t>(s)] > 0.0;
                        for (int slot = graph.start[static_cast<std::size_t>(s)];
                             slot < graph.start[static_cast<std::size_t>(s) + 1]; ++slot) {
                            const int t = graph.to[static_cast<std::size_t>(slot)];
                            if (!(log_j[static_cast<std::size_t>(slot)] > NEG) ||
                                !active[static_cast<std::size_t>(t)]) {
                                continue;
                            }
                            if (t == s) {
                                grounded = true;  // a self line: an odd cycle
                            } else if (component[static_cast<std::size_t>(t)] < 0) {
                                component[static_cast<std::size_t>(t)] = id;
                                side[static_cast<std::size_t>(t)] =
                                    static_cast<char>(1 - side[static_cast<std::size_t>(s)]);
                                stack.push_back(t);
                            } else if (side[static_cast<std::size_t>(t)] == side[static_cast<std::size_t>(s)]) {
                                grounded = true;  // an odd cycle
                            }
                        }
                    }
                    if (!grounded &&
                        std::abs(sum_side[0] - sum_side[1]) > numerics().solve_stop * (sum_side[0] + sum_side[1])) {
                        tau.balance_components_unequal += 1;
                        if (tau.balance_note.empty()) {
                            tau.balance_note =
                                "a component of " + std::to_string(comp_members[static_cast<std::size_t>(id)].size()) +
                                " elements has no sink and no odd cycle and the targets of its two sides are " +
                                std::to_string(sum_side[0]) + " and " + std::to_string(sum_side[1]) +
                                ": no exact scaling exists (proven)";
                        }
                    }
                }
            }
            const int component_count = static_cast<int>(comp_members.size());
            tau.balance_components = component_count;
            // The rows at the candidate and its residual; the loss of each component.
            Real worst = 0.0;
            // (the rows of different elements are independent: the pass is parallel)
            const auto rows_pass = [&](const std::vector<Real>& lj, const std::vector<Real>& ls) {
                Real top = 0.0;
                long not_a_number = 0;
#pragma omp parallel for schedule(static) reduction(max : top) reduction(+ : not_a_number)
                for (int s = 0; s < nodes; ++s) {
                    if (!active[static_cast<std::size_t>(s)]) {
                        continue;
                    }
                    log_r[static_cast<std::size_t>(s)] = log_row(lj, ls, s);
                    const Real d =
                        std::abs(expm1_of(log_r[static_cast<std::size_t>(s)] - log_e[static_cast<std::size_t>(s)]));
                    if (!std::isfinite(d)) {
                        ++not_a_number;
                    } else {
                        top = std::max(top, d);
                    }
                }
                worst = not_a_number > 0 ? std::numeric_limits<Real>::quiet_NaN() : top;
            };
            const auto loss_pass = [&](const std::vector<Real>& lj, std::vector<Real>* by_component) {
                by_component->assign(static_cast<std::size_t>(component_count), 0.0);
                for (int s = 0; s < nodes; ++s) {
                    if (!active[static_cast<std::size_t>(s)]) {
                        continue;
                    }
                    Real l = 0.0;
                    for (int slot = graph.start[static_cast<std::size_t>(s)];
                         slot < graph.start[static_cast<std::size_t>(s) + 1]; ++slot) {
                        if (!(lj[static_cast<std::size_t>(slot)] > NEG)) {
                            continue;
                        }
                        const int t = graph.to[static_cast<std::size_t>(slot)];
                        const int back = graph.rev[static_cast<std::size_t>(slot)];
                        const Real dab =
                            exact[static_cast<std::size_t>(s)] *
                            exp_of(lj[static_cast<std::size_t>(slot)] - log_r[static_cast<std::size_t>(s)]);
                        const Real dba =
                            back >= 0 && active[static_cast<std::size_t>(t)] && lj[static_cast<std::size_t>(back)] > NEG
                                ? exact[static_cast<std::size_t>(t)] *
                                      exp_of(lj[static_cast<std::size_t>(back)] - log_r[static_cast<std::size_t>(t)])
                                : Real(0.0);
                        l += dab - std::min(dab, dba);
                    }
                    (*by_component)[static_cast<std::size_t>(component[static_cast<std::size_t>(s)])] += l;
                }
            };
            std::vector<Real> candidate_loss;
            rows_pass(log_j, log_s);
            tau.balance_residual_before = worst;
            std::vector<Real> best_j = log_j, best_s = log_s, best_loss;
            std::vector<int> best_at(static_cast<std::size_t>(component_count), 0);
            loss_pass(log_j, &best_loss);
            tau.balance_choice.assign(static_cast<std::size_t>(component_count), {});
            for (int c = 0; c < component_count; ++c) {
                tau.balance_choice[static_cast<std::size_t>(c)].push_back({0, best_loss[static_cast<std::size_t>(c)]});
            }
            const auto keep = [&](int sweeps) {
                loss_pass(log_j, &candidate_loss);
                for (int c = 0; c < component_count; ++c) {
                    tau.balance_choice[static_cast<std::size_t>(c)].push_back({sweeps, candidate_loss[static_cast<std::size_t>(c)]});
                }
                for (int c = 0; c < component_count; ++c) {
                    if (candidate_loss[static_cast<std::size_t>(c)] < best_loss[static_cast<std::size_t>(c)]) {
                        best_loss[static_cast<std::size_t>(c)] = candidate_loss[static_cast<std::size_t>(c)];
                        best_at[static_cast<std::size_t>(c)] = sweeps;
                        for (const int s : comp_members[static_cast<std::size_t>(c)]) {
                            best_s[static_cast<std::size_t>(s)] = log_s[static_cast<std::size_t>(s)];
                            for (int slot = graph.start[static_cast<std::size_t>(s)];
                                 slot < graph.start[static_cast<std::size_t>(s) + 1]; ++slot) {
                                best_j[static_cast<std::size_t>(slot)] = log_j[static_cast<std::size_t>(slot)];
                            }
                        }
                    }
                }
            };
            {
                std::vector<Real> u(static_cast<std::size_t>(nodes), 0.0);
                const int limit = std::max(0, counts.balance_sweeps);
                int sweeps = 0;
                Real previous_loss = 0.0, measure_active = 0.0;
                tau.balance_stop = 0;
                for (int s = 0; s < nodes; ++s) {
                    measure_active +=
                        active[static_cast<std::size_t>(s)] ? exact[static_cast<std::size_t>(s)] : Real(0.0);
                }
                bool kept_last = true;
                while (sweeps < limit && worst > BALANCE_TOLERANCE) {
                    Real moved = 0.0;
                    long not_a_number = 0;
#pragma omp parallel for schedule(static) reduction(max : moved) reduction(+ : not_a_number)
                    for (int s = 0; s < nodes; ++s) {
                        u[static_cast<std::size_t>(s)] = 0.0;
                        if (active[static_cast<std::size_t>(s)]) {
                            const Real v =
                                Real(0.5) * (log_e[static_cast<std::size_t>(s)] - log_r[static_cast<std::size_t>(s)]);
                            if (!std::isfinite(v)) {
                                ++not_a_number;
                            } else {
                                u[static_cast<std::size_t>(s)] = v;
                                moved = std::max(moved, std::abs(expm1_of(v)));
                            }
                        }
                    }
                    const bool bad = not_a_number > 0;
                    if (bad) {
                        tau.balance_stop = 3;
                        tau.balance_note = tau.balance_note.empty() ? "a row left the finite range after " +
                                                                          std::to_string(sweeps) + " sweeps"
                                                                    : tau.balance_note;
                        break;
                    }
#pragma omp parallel for schedule(static)
                    for (int s = 0; s < nodes; ++s) {
                        log_s[static_cast<std::size_t>(s)] += u[static_cast<std::size_t>(s)];
                        for (int slot = graph.start[static_cast<std::size_t>(s)];
                             slot < graph.start[static_cast<std::size_t>(s) + 1]; ++slot) {
                            log_j[static_cast<std::size_t>(slot)] +=
                                u[static_cast<std::size_t>(s)] +
                                u[static_cast<std::size_t>(graph.to[static_cast<std::size_t>(slot)])];
                        }
                    }
                    ++sweeps;
                    rows_pass(log_j, log_s);
                    kept_last = false;
                    if (!std::isfinite(worst)) {
                        tau.balance_stop = 3;
                        break;
                    }
                    if (worst <= BALANCE_TOLERANCE) {
                        break;
                    }
                    if (moved <= numerics().solve_stop) {
                        tau.balance_stop = 1;  // settled: no factor moves
                        break;
                    }
                    if (sweeps >= BALANCE_FIRST_CHECK && (sweeps & (sweeps - 1)) == 0) {
                        keep(sweeps);
                        kept_last = true;
                        if (!(worst < tau.balance_residual_before)) {
                            tau.balance_stop = 3;  // not decreasing: the candidates stand
                            break;
                        }
                        // FLAT: the doubling of the sweeps lowered the loss of the kept candidates (what is
                        // handed out) by less than BALANCE_GAIN of the measure.
                        Real kept_loss = 0.0;
                        for (const Real l : best_loss) {
                            kept_loss += l;
                        }
                        if (sweeps > BALANCE_FIRST_CHECK &&
                            previous_loss - kept_loss <= BALANCE_GAIN * measure_active) {
                            tau.balance_stop = 2;
                            break;
                        }
                        previous_loss = kept_loss;
                    }
                }
                if (tau.balance_stop == 0 && worst > BALANCE_TOLERANCE && sweeps >= limit) {
                    tau.balance_stop = 4;  // the sweeps' own limit (FormulaCounts::balance_sweeps)
                }
                if (!kept_last && std::isfinite(worst)) {
                    keep(sweeps);
                }
                tau.balance_sweeps = sweeps;
                tau.balance_residual = worst;
            }
            // THE HAND-OUT from the kept candidates.
            {
                for (int s = 0; s < nodes; ++s) {
                    log_r[static_cast<std::size_t>(s)] =
                        active[static_cast<std::size_t>(s)] ? log_row(best_j, best_s, s) : NEG;
                }
                Real edge_lo = 1.0, edge_hi = 1.0;
                for (std::size_t slot = 0; slot < slot_count; ++slot) {
                    if (log_j0[slot] > NEG && best_j[slot] > NEG) {
                        const Real f = exp_of(best_j[slot] - log_j0[slot]);
                        edge_lo = std::min(edge_lo, f);
                        edge_hi = std::max(edge_hi, f);
                    }
                }
                tau.balance_factor_min = edge_lo;
                tau.balance_factor_max = edge_hi;
                for (int c = 0; c < component_count; ++c) {
                    tau.balance_components_raw += best_at[static_cast<std::size_t>(c)] == 0 ? 1 : 0;
                }
                Real off = 0.0, total = 0.0, residual_weighted_total = 0.0;
                for (int s = 0; s < nodes; ++s) {
                    Column& col = column_of(s);
                    const Real e = exact[static_cast<std::size_t>(s)];
                    col.nu = e > 0.0 ? e : Real(0.0);
                    col.sink = 0.0;
                    col.loss = 0.0;
                    col.loss_mom = Moment{};
                    col.sink_mom = Moment{};
                    if (!(e > 0.0)) {
                        std::fill(col.arrive_tau.begin(), col.arrive_tau.end(), Real(0.0));
                        std::fill(col.out_tau.begin(), col.out_tau.end(), Real(0.0));
                        for (Moment& m : col.arrive_mom) {
                            m = Moment{};
                        }
                        for (Moment& m : col.out_mom) {
                            m = Moment{};
                        }
                        continue;
                    }
                    total += e;
                    if (!active[static_cast<std::size_t>(s)]) {
                        // A target and no line at all: the whole measure is quadrature loss.
                        std::fill(col.arrive_tau.begin(), col.arrive_tau.end(), Real(0.0));
                        std::fill(col.out_tau.begin(), col.out_tau.end(), Real(0.0));
                        for (Moment& m : col.arrive_mom) {
                            m = Moment{};
                        }
                        for (Moment& m : col.out_mom) {
                            m = Moment{};
                        }
                        col.loss = 1.0;
                        tau.quad_loss += e;
                        tau.quad_loss_worst = std::max<Real>(tau.quad_loss_worst, 1.0);
                        continue;
                    }
                    const Real lr = log_r[static_cast<std::size_t>(s)];
                    Moment accepted_total{}, refused_total{};
                    Real loss_weight = 0.0;
                    const int first = graph.start[static_cast<std::size_t>(s)];
                    const int arrive_count = static_cast<int>(col.arrive.size());
                    const auto hand = [&](int slot, Real* tau_value, Moment* mom) {
                        const int t = graph.to[static_cast<std::size_t>(slot)];
                        const int back = graph.rev[static_cast<std::size_t>(slot)];
                        Real h = 0.0, d = 0.0;
                        if (best_j[static_cast<std::size_t>(slot)] > NEG) {
                            d = e * exp_of(best_j[static_cast<std::size_t>(slot)] - lr);
                            const Real dba = back >= 0 && active[static_cast<std::size_t>(t)] &&
                                                     best_j[static_cast<std::size_t>(back)] > NEG
                                                 ? exact[static_cast<std::size_t>(t)] *
                                                       exp_of(best_j[static_cast<std::size_t>(back)] -
                                                                log_r[static_cast<std::size_t>(t)])
                                                 : Real(0.0);
                            h = std::min(d, dba);
                        }
                        const Real w = raw[static_cast<std::size_t>(slot)];
                        // The moments of the raw lines scale with the weight handed out: the accepted
                        // part H, the refused part D - H (the loss's).
                        Moment accepted{}, refused{};
                        if (w > 0.0) {
                            for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                                accepted[q] = (*mom)[q] * (h / w);
                                refused[q] = (*mom)[q] * ((d - h) / w);
                            }
                        }
                        for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                            accepted_total[q] += accepted[q];
                            refused_total[q] += refused[q];
                        }
                        loss_weight += d - h;
                        *mom = accepted;
                        *tau_value = h;
                    };
                    for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                        hand(first + static_cast<int>(k), &col.arrive_tau[k], &col.arrive_mom[k]);
                    }
                    for (std::size_t k = 0; k < col.out.size(); ++k) {
                        hand(first + arrive_count + static_cast<int>(k), &col.out_tau[k], &col.out_mom[k]);
                    }
                    const Real h_sink = best_s[static_cast<std::size_t>(s)] > NEG
                                            ? e * exp_of(best_s[static_cast<std::size_t>(s)] - lr)
                                            : Real(0.0);
                    Moment sink_moment{};
                    if (sink[static_cast<std::size_t>(s)] > 0.0) {
                        for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                            sink_moment[q] =
                                sink_mom[static_cast<std::size_t>(s)][q] * (h_sink / sink[static_cast<std::size_t>(s)]);
                        }
                    }
                    // The moments about the mean place of the element's lines: over every destination,
                    // the sink and the loss they add to zero (the correction moves light and makes none).
                    Moment mean{};
                    for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                        mean[q] = (accepted_total[q] + sink_moment[q] + refused_total[q]) / e;
                    }
                    col.mean = mean;
                    if (s < nin) {
                        const std::size_t piece =
                            static_cast<std::size_t>(entries.in_ref[static_cast<std::size_t>(s)].piece);
                        col.exact_mean = Moment{piece_centroid[piece].x, piece_centroid[piece].y, 0.0, 0.0, 0.0};
                    }
                    const auto centre = [&](Moment& mm, Real weight) {
                        for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                            mm[q] -= weight * mean[q];
                        }
                    };
                    for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                        centre(col.arrive_mom[k], col.arrive_tau[k]);
                        col.arrive_tau[k] /= e;
                    }
                    for (std::size_t k = 0; k < col.out.size(); ++k) {
                        centre(col.out_mom[k], col.out_tau[k]);
                        col.out_tau[k] /= e;
                    }
                    col.sink_mom = sink_moment;
                    centre(col.sink_mom, h_sink);
                    col.sink = h_sink / e;
                    col.loss_mom = refused_total;
                    centre(col.loss_mom, loss_weight);
                    col.loss = loss_weight / e;
                    tau.quad_loss += loss_weight;
                    tau.quad_loss_worst = std::max<Real>(tau.quad_loss_worst, col.loss);
                    const Real r = exp_of(lr);
                    off += std::abs(r - e);
                    residual_weighted_total += e;
                }
                tau.quad_measure = total;
                tau.balance_residual_weighted = residual_weighted_total > 0.0 ? off / residual_weighted_total : 0.0;
                tau.balance_unmatched_mass = off;
            }
            if (counts.report) {
                std::vector<Real> transfer(graph.to.size(), 0.0), lost(static_cast<std::size_t>(nodes), 0.0);
                std::vector<char> klass(static_cast<std::size_t>(nodes), 0);
                long unmatched = 0;
                for (int s = 0; s < nodes; ++s) {
                    const Column& col = column_of(s);
                    int slot = graph.start[static_cast<std::size_t>(s)];
                    for (const Real v : col.arrive_tau) {
                        transfer[static_cast<std::size_t>(slot++)] = v;
                    }
                    for (const Real v : col.out_tau) {
                        transfer[static_cast<std::size_t>(slot++)] = v;
                    }
                    klass[static_cast<std::size_t>(s)] = s < nin                                                ? 0
                                                         : patches.patch(patches.patch_of_leaving(s - nin)).box ? 2
                                                                                                                : 1;
                    lost[static_cast<std::size_t>(s)] = col.loss * exact[static_cast<std::size_t>(s)];
                }
                for (const int back : graph.rev) {
                    unmatched += back < 0 ? 1 : 0;
                }
                std::vector<Real> sink_share(static_cast<std::size_t>(nodes), 0.0);
                for (int s = 0; s < nodes; ++s) {
                    sink_share[static_cast<std::size_t>(s)] = column_of(s).sink;
                }
                tau.report = table_report(graph, exact, row_ratio, element_segments, element_largest, klass, transfer,
                                          lost, sink_share, unmatched);
            }
            // The material's matrix: a column of B by arriving state, the law's leaving lines
            // over the weight that arrived there; a uniform side's is the mean albedo of what
            // arrived (the patch's area mean where nothing did).
            tau.matrix_x.assign(static_cast<std::size_t>(nA), {});
            tau.matrix_z.assign(static_cast<std::size_t>(nA), {});
            tau.arrived = arrived;
            {
                Real rays_sum = 0.0, entry_weight = 0.0;
                for (std::size_t a = 0; a < arrived_x.size(); ++a) {
                    rays_sum += (tau.first_rays[a].x + tau.first_rays[a].y + tau.first_rays[a].z) / 3.0;
                    entry_weight += arrived_x[a];
                }
                tau.rays_mean = entry_weight > 0.0 ? rays_sum / entry_weight : 0.0;
            }
            for (std::size_t a = 0; a < arrived_x.size(); ++a) {
                tau.first_rays[a] = arrived_x[a] > 0 ? (1.0 / arrived_x[a]) * tau.first_rays[a] : Colour{};
            }
            for (int a = 0; a < nA; ++a) {
                const int p = patches.patch_of_arriving(a);
                const Patch& P = patches.patch(p);
                if (P.uniform) {
                    const Real w = arrived[static_cast<std::size_t>(a)];
                    const Colour rho = w > 0.0 ? (1.0 / w) * albedo[static_cast<std::size_t>(a)] : P.rho;
                    tau.matrix_x[static_cast<std::size_t>(a)].push_back({patches.leaving_first(p), rho});
                    tau.matrix_z[static_cast<std::size_t>(a)].push_back({patches.leaving_first(p), rho});
                }
            }
            // The boxes of a medium whose phase function is not isotropic: B = albedo times the
            // phase function averaged over the squares of the sphere.
            if (patches.sigma() > 0.0 && patches.medium_g() != 0.0) {
                const SphereSquares sphere(K, counts.l_u);
                const std::vector<std::vector<Real>> F = sphere.scatter_matrix(patches.medium_g());
                const Colour albedo = patches.medium_albedo();
                for (int p = 0; p < patches.count(); ++p) {
                    if (!patches.patch(p).box) {
                        continue;
                    }
                    for (int k = 0; k < sphere.count(); ++k) {
                        auto& column = tau.matrix_z[static_cast<std::size_t>(patches.arriving_first(p) + k)];
                        for (int kp = 0; kp < sphere.count(); ++kp) {
                            const Real f = F[static_cast<std::size_t>(kp)][static_cast<std::size_t>(k)];
                            if (f > 0.0) {
                                column.push_back({patches.leaving_first(p) + kp, f * albedo});
                                tau.matrix_x[static_cast<std::size_t>(patches.arriving_first(p) + k)].push_back(
                                    {patches.leaving_first(p) + kp, f * albedo});
                            }
                        }
                    }
                }
            }
            for (const auto& [key, v] : law) {
                const int l = static_cast<int>(key >> 32), a = static_cast<int>(key & 0xFFFFFFFFULL);
                const Real w = arrived_z[static_cast<std::size_t>(a)];
                if (w > 0.0) {
                    tau.matrix_z[static_cast<std::size_t>(a)].push_back({l, (1.0 / w) * v});
                }
            }
            for (const auto& [key, v] : law_x) {
                const int l = static_cast<int>(key >> 32), a = static_cast<int>(key & 0xFFFFFFFFULL);
                const Real w = arrived_x[static_cast<std::size_t>(a)];
                if (w > 0.0) {
                    tau.matrix_x[static_cast<std::size_t>(a)].push_back({l, (1.0 / w) * v});
                }
            }
            // What the cell hands over as MIXED, by in-entry (for the relation's `kept` to be added
            // to), and the worst column sums of B_x and B_z (the largest channel).
            tau.in_mixed.assign(static_cast<std::size_t>(nin), 0.0);
            {
                const auto column_top = [&](const std::vector<std::pair<int, Colour>>& column) {
                    Colour sum{};
                    for (const auto& [l, b] : column) {
                        sum = sum + b;
                    }
                    return sum;
                };
                for (int a = 0; a < nA; ++a) {
                    const Colour x = column_top(tau.matrix_x[static_cast<std::size_t>(a)]);
                    const Colour z = column_top(tau.matrix_z[static_cast<std::size_t>(a)]);
                    tau.b_x_worst = std::max({tau.b_x_worst, x.x, x.y, x.z});
                    tau.b_z_worst = std::max({tau.b_z_worst, z.x, z.y, z.z});
                }
                for (int i = 0; i < nin; ++i) {
                    const Column& col = tau.in_columns[static_cast<std::size_t>(i)];
                    Colour mixed{}, rays{}, passage{};
                    for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                        mixed = mixed +
                                col.arrive_tau[k] * column_top(tau.matrix_x[static_cast<std::size_t>(col.arrive[k])]);
                        rays = rays + col.arrive_tau[k] * tau.first_rays[static_cast<std::size_t>(col.arrive[k])];
                    }
                    for (const Real v : col.out_tau) {
                        passage = passage + Colour{v, v, v};
                    }
                    tau.in_mixed[static_cast<std::size_t>(i)] = std::max({mixed.x, mixed.y, mixed.z});
                    tau.rays_worst = std::max({tau.rays_worst, rays.x, rays.y, rays.z});
                    const Colour sent = passage + mixed + rays;
                    tau.sent_worst = std::max({tau.sent_worst, sent.x, sent.y, sent.z});
                }
            }
            // THE KIND'S OWN HARD TESTS of what it hands out (the first fault is named; the cell
            // throws with its name). Tolerances are the rounding of the sums only: eight units of the
            // last place of the type for each term added.
            {
                const Real eps = std::numeric_limits<Real>::epsilon();
                std::string fault;
                const auto fail = [&](const std::string& what) {
                    if (fault.empty()) {
                        fault = what;
                    }
                };
                const auto where = [&](int s) {
                    return s < nin ? "in-entry " + std::to_string(s) : "leaving state " + std::to_string(s - nin);
                };
                std::vector<Real> furnace(static_cast<std::size_t>(nodes), 0.0);
                for (int s = 0; s < nodes && fault.empty(); ++s) {
                    const Column& col = column_of(s);
                    const Real e = exact[static_cast<std::size_t>(s)];
                    if (!(e > 0.0)) {
                        continue;
                    }
                    Real sum = col.sink + col.loss;
                    if (!(col.sink >= 0.0) || !(col.loss >= 0.0)) {
                        fail("the sink or the quadrature loss of " + where(s) + " is negative or not a number");
                    }
                    const int first = graph.start[static_cast<std::size_t>(s)];
                    const int arrive_count = static_cast<int>(col.arrive.size());
                    for (std::size_t k = 0; k < col.arrive_tau.size() + col.out_tau.size(); ++k) {
                        const Real v =
                            k < col.arrive_tau.size() ? col.arrive_tau[k] : col.out_tau[k - col.arrive_tau.size()];
                        if (!(v >= 0.0)) {
                            fail("a transfer of " + where(s) + " is negative or not a number");
                        }
                        sum += v;
                        furnace[static_cast<std::size_t>(graph.to[static_cast<std::size_t>(first) + k])] += e * v;
                    }
                    const Real tol =
                        TEST_ULPS_PER_TERM * static_cast<Real>(col.arrive_tau.size() + col.out_tau.size() + 2) * eps;
                    if (!(std::abs(sum - 1.0) <= tol)) {
                        fail("the transfers, the sink and the loss of " + where(s) + " sum to " + std::to_string(sum) +
                             ", not 1");
                    }
                    (void)arrive_count;
                }
                for (int s = 0; s < nodes && fault.empty(); ++s) {
                    const Column& col = column_of(s);
                    const Real e = exact[static_cast<std::size_t>(s)];
                    if (!(e > 0.0)) {
                        continue;
                    }
                    const int first = graph.start[static_cast<std::size_t>(s)];
                    for (std::size_t k = 0; k < col.arrive_tau.size() + col.out_tau.size(); ++k) {
                        const int slot = first + static_cast<int>(k);
                        const int back = graph.rev[static_cast<std::size_t>(slot)];
                        const int t = graph.to[static_cast<std::size_t>(slot)];
                        const Real v =
                            k < col.arrive_tau.size() ? col.arrive_tau[k] : col.out_tau[k - col.arrive_tau.size()];
                        if (back < 0) {
                            if (v > 0.0) {
                                fail("a transfer of " + where(s) + " to " + where(t) + " has no reverse pair");
                            }
                            continue;
                        }
                        const Column& other = column_of(t);
                        const std::size_t kb =
                            static_cast<std::size_t>(back - graph.start[static_cast<std::size_t>(t)]);
                        const Real vb = kb < other.arrive_tau.size() ? other.arrive_tau[kb]
                                                                     : other.out_tau[kb - other.arrive_tau.size()];
                        const Real x = e * v, y = exact[static_cast<std::size_t>(t)] * vb;
                        if (!(std::abs(x - y) <= TEST_ULPS_PER_TERM * eps * (x + y))) {
                            fail("the pair " + where(s) + " and " + where(t) + " is not reciprocal in the measure: " +
                                 std::to_string(x) + " against " + std::to_string(y));
                        }
                    }
                }
                for (int s = 0; s < nodes && fault.empty(); ++s) {
                    const Real e = exact[static_cast<std::size_t>(s)];
                    if (!(e > 0.0)) {
                        continue;
                    }
                    const Column& col = column_of(s);
                    const Real f = furnace[static_cast<std::size_t>(s)] / e;
                    const Real tol = TEST_ULPS_PER_TERM *
                                     static_cast<Real>(graph.start[static_cast<std::size_t>(s) + 1] -
                                                       graph.start[static_cast<std::size_t>(s)] + 2) *
                                     eps;
                    if (!(f >= 0.0 && f <= 1.0 + tol)) {
                        fail("the geometric furnace of " + where(s) + " is " + std::to_string(f) + ", outside [0, 1]");
                    } else if (!(std::abs(f - (1.0 - col.sink - col.loss)) <= 4.0 * tol)) {
                        fail("the geometric furnace of " + where(s) + " is " + std::to_string(f) +
                             ", not 1 - sink - loss = " + std::to_string(1.0 - col.sink - col.loss));
                    }
                }
                // The material's matrix: per channel non-negative, a column at most 1, and what a source
                // sends (the out-entries and the arrivals through B) at most 1.
                const auto channel = [](const Colour& c, int q) { return q == 0 ? c.x : q == 1 ? c.y : c.z; };
                // THE ROUNDING BOUND OF A COLUMN. The sum of the column of arriving state a of B_x (with the first rays
                // R) or of B_z is (the sum, over the arrivals at a, of their weight times the weights of their lines)
                // over the net arrival weight D, accumulated in the type. A sum of m terms added one after the other
                // has the computed value (sum of t_k (1 + d_k)) with |d_k| <= m u / (1 - m u) = gamma_m, u = eps / 2
                // the unit roundoff of the type (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., 3.1
                // and 4.2); so the relative error of the numerator, of non-negative terms, is at most gamma_(2 n) (n
                // terms, each the product of the weights and one addition) and its entries' sum adds gamma_(entries);
                // the denominator D is accumulated by additions (of the arrivals the law answers; before they were
                // added and taken out again, which left M / D large), so its error is gamma_ops times the sum M of the
                // MAGNITUDES of the terms, relative to D that is gamma_ops M / D (M = D where every term is a
                // non-negative addition: the number of terms bounds it). The partial sums of the
                // collectors add one term each. The kind keeps its allowance of TEST_ULPS_PER_TERM units of the last
                // place for each term (16 u: sixteen times the bound of the sum itself, for the tabulated weights'
                // own rounding), and counts the terms as they were accumulated. A column is a mean of the arrivals'
                // response sums, each at most 1 plus the allowance of the passivity test of the arrival.
                const auto column_tolerance = [&](int a, bool x, std::size_t entries) {
                    const std::size_t i = static_cast<std::size_t>(a);
                    const Real net = x ? arrived_x[i] : arrived_z[i];
                    const Real ops = static_cast<Real>((x ? x_den_ops[i] : z_den_ops[i]) + collector_count + 1);
                    const Real mass = x ? x_den_mass[i] : z_den_mass[i];
                    const Real terms = static_cast<Real>((x ? x_num_terms[i] : z_num_terms[i]) +
                                                         collector_count * (static_cast<long>(entries) + 1));
                    Real count = 2.0 * terms + static_cast<Real>(entries) + 3.0;
                    if (net > 0.0) {
                        count += ops * std::max<Real>(1.0, mass / net);
                    }
                    return TEST_ULPS_PER_TERM * count * eps + response_allowance[i];
                };
                for (int which = 0; which < 2 && fault.empty(); ++which) {
                    const auto& matrix = which == 0 ? tau.matrix_x : tau.matrix_z;
                    for (int a = 0; a < nA && fault.empty(); ++a) {
                        Colour column = which == 0 ? tau.first_rays[static_cast<std::size_t>(a)] : Colour{};
                        if (!(column.x >= 0 && column.y >= 0 && column.z >= 0)) {
                            fail("invalid first-ray response at arriving state " + std::to_string(a));
                        }

                        for (const auto& [l, b] : matrix[static_cast<std::size_t>(a)]) {
                            if (!(b.x >= 0.0 && b.y >= 0.0 && b.z >= 0.0)) {
                                fail(std::string("B_") + (which == 0 ? "x" : "z") + " of arriving state " +
                                     std::to_string(a) + " is negative or not a number");
                            }
                            column = column + b;
                        }
                        const Real tol = column_tolerance(a, which == 0, matrix[static_cast<std::size_t>(a)].size());
                        for (int q = 0; q < 3; ++q) {
                            if (!(channel(column, q) <= 1.0 + tol)) {
                                fail(std::string("the column of B_") + (which == 0 ? "x" : "z") +
                                     " of arriving state " + std::to_string(a) + " sums to " +
                                     std::to_string(channel(column, q)) + " in channel " + std::to_string(q) +
                                     ", above 1");
                            }
                        }
                    }
                }
                for (int s = 0; s < nodes && fault.empty(); ++s) {
                    const Column& col = column_of(s);
                    const auto& matrix = s < nin ? tau.matrix_x : tau.matrix_z;
                    Colour sent{};
                    for (const Real v : col.out_tau) {
                        sent = sent + Colour{v, v, v};
                    }
                    for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                        if (s < nin) {
                            sent = sent + col.arrive_tau[k] * tau.first_rays[static_cast<std::size_t>(col.arrive[k])];
                        }
                        for (const auto& [l, b] : matrix[static_cast<std::size_t>(col.arrive[k])]) {
                            sent = sent + col.arrive_tau[k] * b;
                        }
                    }
                    // What the column's transfers, sink and loss add up to (the test above), the columns of B and of
                    // the first rays that it takes weights of (their own bounds), and the additions of this sum.
                    Real tol = TEST_ULPS_PER_TERM * static_cast<Real>(col.arrive.size() + col.out.size() + 2) * eps;
                    Real outer_terms = static_cast<Real>(col.out.size() + 2);
                    Real worst_column = 0.0;
                    for (std::size_t k = 0; k < col.arrive.size(); ++k) {
                        const std::size_t entries = matrix[static_cast<std::size_t>(col.arrive[k])].size();
                        outer_terms += static_cast<Real>(entries + 2);
                        worst_column = std::max(worst_column, column_tolerance(col.arrive[k], s < nin, entries));
                    }
                    tol += TEST_ULPS_PER_TERM * 2.0 * outer_terms * eps + worst_column;
                    for (int q = 0; q < 3; ++q) {
                        if (!(channel(sent, q) <= 1.0 + tol)) {
                            fail("what " + where(s) + " sends (exits and B S) is " + std::to_string(channel(sent, q)) +
                                 " in channel " + std::to_string(q) + ", above 1");
                        }
                    }
                }
                if (tau.table_fault.empty()) {
                    tau.table_fault = fault;
                }
            }
            tau_law.verify();
            return tau;
        }

    }  // namespace detail

}  // namespace bolt
