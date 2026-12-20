// The host's flattening of a batch of cells for the device (see tau_host.hpp).
// The lattices of the pieces and the choice of the states' own points are the
// host's own code (formula_tau.cpp), run once per cell here and uploaded;
// everything per line is on the device.
#include "tau_host.hpp"
#include "tau_buffer.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/opacity.hpp"
#include "frontend/formula/formula_geometry.hpp"
#include "frontend/formula/formula_patches.hpp"

namespace bolt::tau {

    using namespace bolt;
    using namespace bolt::detail;

    namespace {

        constexpr Vec2 POSITION_SHIFT{0.6180339887498949, 0.4142135623730951};

        struct Position2 {
            Vec2 st;
            Real weight = 0.0;
        };

        int lattice_side(Real share, int l_p) {
            const Real count = std::max<Real>(1.0, std::round(static_cast<Real>(l_p) * l_p * share));
            return std::max(1, static_cast<int>(std::ceil(std::sqrt(count))));
        }

        // formula_tau.cpp piece_positions, verbatim.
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

        float3 f3(Vec3 v) {
            return make_float3(v.x, v.y, v.z);
        }
        float2 f2(Vec2 v) {
            return make_float2(v.x, v.y);
        }

        // The tree of formula_geometry.cpp (TriangleTree::build), the same algorithm
        // and the same order, as arrays.
        // The number of nodes of the tree of n members (both builders split n into n / 2 and n - n / 2; a leaf has at
        // most four): the node numbers of a depth-first build are then known before it, so that the two halves of a
        // node can be built at once and still make the numbering of the serial build.
        std::vector<int> node_counts(int n) {
            std::vector<int> c(static_cast<std::size_t>(n) + 1, 1);
            for (int k = 5; k <= n; ++k) {
                c[static_cast<std::size_t>(k)] =
                    1 + c[static_cast<std::size_t>(k / 2)] + c[static_cast<std::size_t>(k - k / 2)];
            }
            return c;
        }
        constexpr int TREE_TASK_SIZE = 4096;

        // The tree of formula_geometry.cpp (TriangleTree::build), the same algorithm and the same order, as arrays.
        struct TreeBuilder {
            const std::vector<Piece>& pieces;
            std::vector<int> members;
            std::vector<TauTreeNode> nodes;
            const std::vector<int>* counts = nullptr;
            static Vec3 lo_of(const std::array<Vec3, 3>& p) {
                return {std::min({p[0].x, p[1].x, p[2].x}), std::min({p[0].y, p[1].y, p[2].y}),
                        std::min({p[0].z, p[1].z, p[2].z})};
            }
            static Vec3 hi_of(const std::array<Vec3, 3>& p) {
                return {std::max({p[0].x, p[1].x, p[2].x}), std::max({p[0].y, p[1].y, p[2].y}),
                        std::max({p[0].z, p[1].z, p[2].z})};
            }
            void build(int begin, int end, int index) {
                const auto triangle = [&](int k) -> const std::array<Vec3, 3>& {
                    return pieces[static_cast<std::size_t>(members[static_cast<std::size_t>(k)])].p;
                };
                Vec3 lo = lo_of(triangle(begin)), hi = hi_of(triangle(begin));
                for (int k = begin; k < end; ++k) {
                    const Vec3 a = lo_of(triangle(k)), b = hi_of(triangle(k));
                    lo = {std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)};
                    hi = {std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)};
                }
                const Vec3 size = hi - lo;
                const Real pad = numerics().piece_tree_pad * std::max({size.x, size.y, size.z});
                const Vec3 plo = lo - Vec3{pad, pad, pad}, phi = hi + Vec3{pad, pad, pad};
                TauTreeNode n{};
                n.lo = f3(plo);
                n.hi = f3(phi);
                if (end - begin <= 4) {
                    n.first = begin;
                    n.count = end - begin;
                    n.second = 0;
                    nodes[static_cast<std::size_t>(index)] = n;
                    return;
                }
                const int axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2;
                const auto centre = [&](int m) {
                    const auto& t = pieces[static_cast<std::size_t>(m)].p;
                    return lo_of(t)[axis] + hi_of(t)[axis];
                };
                const int mid = begin + (end - begin) / 2;
                std::nth_element(members.begin() + begin, members.begin() + mid, members.begin() + end,
                                 [&](int a, int b) { return centre(a) < centre(b); });
                const int left = index + 1;
                const int right = index + 1 + (*counts)[static_cast<std::size_t>(mid - begin)];
                n.first = left;
                n.second = right;
                n.count = 0;
                nodes[static_cast<std::size_t>(index)] = n;
                if (end - begin > TREE_TASK_SIZE) {
#pragma omp task
                    build(begin, mid, left);
                } else {
                    build(begin, mid, left);
                }
                build(mid, end, right);
            }
        };

        // The base cell's own piece tree (frontend/triangles/piece_tree.cpp PieceTree::build), as arrays: the host's
        // `event_at` asks THIS tree for the first meeting, so the first-meeting test on the device walks it too (its
        // boxes, its split, its padding).
        struct BaseTreeBuilder {
            const std::vector<Piece>& pieces;
            std::vector<int> members;
            std::vector<TauTreeNode> nodes;
            const std::vector<int>* counts = nullptr;
            static Vec3 min3(Vec3 a, Vec3 b) {
                return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
            }
            static Vec3 max3(Vec3 a, Vec3 b) {
                return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
            }
            void build(int begin, int end, int index) {
                Vec3 lo = pieces[static_cast<std::size_t>(members[static_cast<std::size_t>(begin)])].p[0], hi = lo;
                Vec3 clo{std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max(),
                         std::numeric_limits<Real>::max()},
                    chi{-std::numeric_limits<Real>::max(), -std::numeric_limits<Real>::max(),
                        -std::numeric_limits<Real>::max()};
                for (int k = begin; k < end; ++k) {
                    const Piece& pc = pieces[static_cast<std::size_t>(members[static_cast<std::size_t>(k)])];
                    Vec3 c{};
                    for (const Vec3& p : pc.p) {
                        lo = min3(lo, p);
                        hi = max3(hi, p);
                        c = c + (1.0 / 3.0) * p;
                    }
                    clo = min3(clo, c);
                    chi = max3(chi, c);
                }
                const Real pad = numerics().piece_tree_pad * length(hi - lo);
                TauTreeNode node{};
                node.lo = f3(lo - Vec3{pad, pad, pad});
                node.hi = f3(hi + Vec3{pad, pad, pad});
                if (end - begin <= 4) {
                    node.first = begin;
                    node.count = end - begin;
                    nodes[static_cast<std::size_t>(index)] = node;
                    return;
                }
                const Vec3 span = chi - clo;
                const int axis = span.x >= span.y && span.x >= span.z ? 0 : (span.y >= span.z ? 1 : 2);
                auto centre = [&](int i) {
                    const Piece& pc = pieces[static_cast<std::size_t>(i)];
                    return pc.p[0][axis] + pc.p[1][axis] + pc.p[2][axis];
                };
                const int mid = (begin + end) / 2;
                std::nth_element(members.begin() + begin, members.begin() + mid, members.begin() + end,
                                 [&](int a, int b) {
                                     const Real ca = centre(a), cb = centre(b);
                                     return ca < cb || (ca == cb && a < b);
                                 });
                const int left = index + 1;
                const int right = index + 1 + (*counts)[static_cast<std::size_t>(mid - begin)];
                node.first = left;
                node.second = right;
                node.count = 0;
                nodes[static_cast<std::size_t>(index)] = node;
                if (end - begin > TREE_TASK_SIZE) {
#pragma omp task
                    build(begin, mid, left);
                } else {
                    build(begin, mid, left);
                }
                build(mid, end, right);
            }
        };

        // What the device does not read yet, named. The first thing found is thrown.
        void refuse_unread(const TauCellInput& in, const std::string& name) {
            const PatchSet& set = *in.patches;
            if (set.sigma() > 0.0) {
                throw std::invalid_argument("formula tau on the device: cell " + name +
                                            " has a medium (the boxes' flights are not on the device)");
            }
            bool non_uniform = false;
            for (int p = 0; p < set.count(); ++p) {
                const Patch& P = set.patch(p);
                if (P.box) {
                    throw std::invalid_argument("formula tau on the device: cell " + name + " has a medium box");
                }
                non_uniform = non_uniform || !P.uniform;
            }
            if (non_uniform && in.lobe == nullptr) {
                throw std::invalid_argument("formula tau on the device: cell " + name +
                                            " has a surface with a law and no lobe budgets "
                                            "were given (the unbudgeted estimate is not on "
                                            "the device)");
            }
            for (const Piece& pc : *in.pieces) {
                const Triangle& t = in.scene->triangles[static_cast<std::size_t>(pc.triangle)];
                const Material& m = in.scene->materials[static_cast<std::size_t>(t.material)];
                const std::string where = "formula tau on the device: cell " + name + " has ";
                if (m.gltf && m.transmission > 0.0 && !is_smooth_dielectric(m)) {
                    throw std::invalid_argument(
                        where + "a frosted dielectric (its rough transmission law and budgets are not on the device)");
                }
            }
        }

    } // namespace

    // What can be made before the flattening, from the cells' inputs alone (see tau_host.hpp).
    struct TauPre {
        std::vector<std::vector<std::vector<Position2>>> lattices;
        long long lines = 0;
        std::size_t pieces = 0;
        double seconds = 0.0;
    };

    // The entry pieces' lattices of every cell, a piece an item over the whole scene (what a piece holds of the face
    // after the surfaces lying in it are taken out, then the positions of its triangles' lattices).
    static std::vector<std::vector<std::vector<Position2>>> entry_lattices(const std::vector<TauCellInput>& cells) {
        const int C = static_cast<int>(cells.size());
        std::vector<std::vector<std::vector<Position2>>> lattices(static_cast<std::size_t>(C));
        {
            HostClock hc("flatten: the entry pieces' lattices (host, a piece an item over the scene)");
            std::vector<long> first(static_cast<std::size_t>(C) + 1, 0);
            for (int c = 0; c < C; ++c) {
                const std::size_t u = static_cast<std::size_t>(c);
                lattices[u].resize(cells[u].entries->pieces.size());
                first[u + 1] = first[u] + static_cast<long>(cells[u].entries->pieces.size());
            }
#pragma omp parallel for schedule(dynamic, 16)
            for (long item = 0; item < first[static_cast<std::size_t>(C)]; ++item) {
                const int c = static_cast<int>(std::upper_bound(first.begin(), first.end(), item) - first.begin()) - 1;
                const long p = item - first[static_cast<std::size_t>(c)];
                const TauCellInput& in = cells[static_cast<std::size_t>(c)];
                const CellGeometry& geometry = in.lines->geometry;
                const PatchSet& set = *in.patches;
                const CellEntries& entries = *in.entries;
                const int l_p = in.counts->l_p;
                const EntryPiece& pc = entries.pieces[static_cast<std::size_t>(p)];
                ConvexSet parts = pc.polygons;
                std::vector<Polygon> holes;
                set.in_face_polygons(static_cast<int>(p), &holes);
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
                lattices[static_cast<std::size_t>(c)][static_cast<std::size_t>(p)] =
                    piece_positions(parts, geometry.faces[static_cast<std::size_t>(pc.face)], l_p);
            }
        }
        return lattices;
    }

    std::shared_ptr<TauPre> prepare_batch(const std::vector<TauCellInput>& cells) {
        const auto t0 = std::chrono::steady_clock::now();
        auto pre = std::make_shared<TauPre>();
        const int C = static_cast<int>(cells.size());
        std::vector<std::string> refused(static_cast<std::size_t>(C));
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < C; ++c) {
            try {
                refuse_unread(cells[static_cast<std::size_t>(c)], "#" + std::to_string(c));
            } catch (const std::invalid_argument& e) {
                refused[static_cast<std::size_t>(c)] = e.what();
            }
        }
        for (const std::string& r : refused) {
            if (!r.empty()) {
                throw std::invalid_argument(r);
            }
        }
        pre->lattices = entry_lattices(cells);
        // The lines the cells make (the line numbering of the flattening, from the same counts): the entries' lattice
        // positions a lattice of directions each, and the own points of the arriving states.
        std::vector<long long> lines(static_cast<std::size_t>(C), 0);
        std::size_t pieces = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : pieces)
        for (int c = 0; c < C; ++c) {
            const TauCellInput& in = cells[static_cast<std::size_t>(c)];
            pieces += in.pieces->size();
            const PatchSet& set = *in.patches;
            const CellEntries& entries = *in.entries;
            const int K = in.lines->geometry.K, l_p = in.counts->l_p, l_d = in.counts->l_d;
            const long long per_direction = static_cast<long long>(l_d) * l_d;
            long long n = 0;
            for (int i = 0; i < entries.in_count(); ++i) {
                n += static_cast<long long>(pre->lattices[static_cast<std::size_t>(
                         c)][static_cast<std::size_t>(entries.in_ref[static_cast<std::size_t>(i)].piece)]
                                                .size()) *
                     per_direction;
            }
            const int own_count = std::max(1, l_p * l_p);
            const std::vector<Fragment>& fr = set.fragments();
            std::vector<int> points_l(static_cast<std::size_t>(set.leaving_count()), 0);
            for (int a = 0; a < set.arriving_count(); ++a) {
                const Patch& P = set.patch(set.patch_of_arriving(a));
                if (!(!P.box && (P.face < 0 || P.side < 0))) {
                    continue;
                }
                Real area_sum = 0.0;
                for (const int fi : P.fragments) {
                    const Fragment& f = fr[static_cast<std::size_t>(fi)];
                    const bool counts = (P.face >= 0 ? f.entry_piece >= 0 : f.entry_piece < 0) && f.area > 0.0;
                    area_sum += counts ? f.area : Real(0.0);
                }
                const int l = set.leaving_of(a);
                if (!(area_sum > 0.0) || !(set.state_measure(l) > 0.0)) {
                    continue;
                }
                points_l[static_cast<std::size_t>(l)] = own_count;
            }
            for (int a = 0; a < set.arriving_count(); ++a) {
                const Patch& P = set.patch(set.patch_of_arriving(a));
                const long long squares = P.uniform ? static_cast<long long>(K) * K : 1;
                n += points_l[static_cast<std::size_t>(set.leaving_of(a))] * squares * per_direction;
            }
            lines[static_cast<std::size_t>(c)] = n;
        }
        for (const long long n : lines) {
            pre->lines += n;
        }
        pre->pieces = pieces;
        pre->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return pre;
    }

    long long prepared_lines(const TauPre& pre) {
        return pre.lines;
    }
    std::size_t prepared_pieces(const TauPre& pre) {
        return pre.pieces;
    }
    double prepared_seconds(const TauPre& pre) {
        return pre.seconds;
    }

    TauHostData flatten_batch(const std::vector<TauCellInput>& cells, TauPre* pre) {
        TauHostData H;
        H.solve_stop = static_cast<float>(numerics().solve_stop);
        H.law = TauLawConst{static_cast<float>(numerics().shading_bend_cosine),
                            static_cast<float>(numerics().shading_raise_fraction),
                            static_cast<float>(numerics().shading_raise_height), std::numeric_limits<float>::epsilon(),
                            static_cast<float>(numerics().pencil_distance_round)};
        const int C = static_cast<int>(cells.size());
        {
            // the cells in parallel; the first refusal in the order of the cells is thrown
            HostClock hc("flatten: what is refused (host)");
            std::vector<std::string> refused(static_cast<std::size_t>(C));
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < C; ++c) {
                try {
                    refuse_unread(cells[static_cast<std::size_t>(c)], "#" + std::to_string(c));
                } catch (const std::invalid_argument& e) {
                    refused[static_cast<std::size_t>(c)] = e.what();
                }
            }
            for (const std::string& r : refused) {
                if (!r.empty()) {
                    throw std::invalid_argument(r);
                }
            }
        }
        auto first_clock = std::make_unique<HostClock>("flatten: the bases of the cells and the arrays' sizes (host)");
        H.desc.resize(static_cast<std::size_t>(C));
        H.root.assign(static_cast<std::size_t>(C), -1);
        H.broot.assign(static_cast<std::size_t>(C), -1);
        // ---- first pass: the bases
        {
            std::size_t pieces_total = 0, patches_total = 0, faces_total = 0, epieces_total = 0;
            for (const TauCellInput& in : cells) {
                pieces_total += in.pieces->size();
                patches_total += static_cast<std::size_t>(in.patches->count());
                faces_total += in.lines->geometry.faces.size();
                epieces_total += in.entries->pieces.size();
            }
            H.piece.reserve(pieces_total);
            H.patch.reserve(patches_total);
            H.face.reserve(faces_total);
            H.epiece.reserve(epieces_total);
        }
        for (int c = 0; c < C; ++c) {
            const TauCellInput& in = cells[static_cast<std::size_t>(c)];
            TauCellDesc& d = H.desc[static_cast<std::size_t>(c)];
            d = TauCellDesc{};
            const CellGeometry& geometry = in.lines->geometry;
            d.K = geometry.K;
            d.l_p = in.counts->l_p;
            d.l_d = in.counts->l_d;
            d.l_u = in.counts->l_u;
            d.nin = in.entries->in_count();
            d.nA = in.patches->arriving_count();
            d.nL = in.patches->leaving_count();
            d.nout = in.entries->out_count();
            d.in_base = H.n_in;
            d.node_base = H.n_nodes;
            d.arrive_base = H.n_arrive;
            d.leave_base = H.n_leave;
            d.out_base = H.n_out;
            d.dest_base = H.n_dest;
            d.piece_base = static_cast<int>(H.piece.size());
            d.piece_count = static_cast<int>(in.pieces->size());
            d.patch_base = static_cast<int>(H.patch.size());
            d.patch_count = in.patches->count();
            d.face_base = static_cast<int>(H.face.size());
            d.face_count = static_cast<int>(geometry.faces.size());
            d.epiece_base = static_cast<int>(H.epiece.size());
            d.epiece_count = static_cast<int>(in.entries->pieces.size());
            d.world_origin = f3(in.world_origin);
            d.sigma_positive = 0;
            d.balance_sweeps = in.counts->balance_sweeps;
            d.fine_reference = in.counts->report ? in.counts->fine_reference : 0;
            d.report = in.counts->report ? 1 : 0;
            d.has_lobe = in.lobe != nullptr ? 1 : 0;
            H.n_in += d.nin;
            H.n_nodes += d.nin + d.nL;
            H.n_arrive += d.nA;
            H.n_leave += d.nL;
            H.n_out += d.nout;
            H.n_dest += d.nA + d.nout;
            // placeholders to size the global arrays
            H.piece.resize(H.piece.size() + static_cast<std::size_t>(d.piece_count));
            H.patch.resize(H.patch.size() + static_cast<std::size_t>(d.patch_count));
            H.face.resize(H.face.size() + static_cast<std::size_t>(d.face_count));
            H.epiece.resize(H.epiece.size() + static_cast<std::size_t>(d.epiece_count));
        }
        H.pfind.resize(H.piece.size());
        H.in_piece.assign(static_cast<std::size_t>(H.n_in), 0);
        H.in_square.assign(static_cast<std::size_t>(H.n_in), 0);
        H.in_cell.assign(static_cast<std::size_t>(H.n_in), 0);
        H.out_piece.assign(static_cast<std::size_t>(H.n_out), 0);
        H.out_square.assign(static_cast<std::size_t>(H.n_out), 0);
        H.leaving_of_arrive.assign(static_cast<std::size_t>(H.n_arrive), 0);
        H.arrive_cell.assign(static_cast<std::size_t>(H.n_arrive), 0);
        H.patch_of_arrive.assign(static_cast<std::size_t>(H.n_arrive), 0);
        H.patch_of_leave.assign(static_cast<std::size_t>(H.n_leave), 0);
        H.arriving_of_leave.assign(static_cast<std::size_t>(H.n_leave), 0);
        H.family.assign(static_cast<std::size_t>(H.n_nodes), 0.0f);
        H.state_measure.assign(static_cast<std::size_t>(H.n_leave), 0.0f);
        H.exact.assign(static_cast<std::size_t>(H.n_nodes), 0.0f);
        H.node_cell.assign(static_cast<std::size_t>(H.n_nodes), 0);
        H.dest_node.assign(static_cast<std::size_t>(H.n_dest), 0);
        H.own_points.assign(static_cast<std::size_t>(H.n_arrive), 0);
        H.own_point_first.assign(static_cast<std::size_t>(H.n_arrive) + 1, 0);
        H.own_line_first.assign(static_cast<std::size_t>(H.n_arrive) + 1, 0);
        H.in_line_first.assign(static_cast<std::size_t>(H.n_in) + 1, 0);

        first_clock.reset();
        // ---- the trees of the cells: the host's own build (std::nth_element), every cell's two trees and the halves
        // of a big node as tasks of one pool over the whole scene (the node numbers are those of the serial build, see
        // node_counts)
        struct TreeOut {
            std::vector<TauTreeNode> nodes;
            std::vector<int> members;
        };
        std::vector<TreeOut> trees(static_cast<std::size_t>(C)), btrees(static_cast<std::size_t>(C));
        {
            HostClock hc("flatten: the cells' trees (host, tasks over the scene)");
            int most = 0;
            for (int c = 0; c < C; ++c) {
                most = std::max(most, static_cast<int>(cells[static_cast<std::size_t>(c)].pieces->size()));
            }
            const std::vector<int> counts = node_counts(most);
#pragma omp parallel
#pragma omp single
            for (int c = 0; c < C; ++c) {
#pragma omp task firstprivate(c) shared(trees, btrees, cells, counts)
                {
                    const std::vector<Piece>& pieces = *cells[static_cast<std::size_t>(c)].pieces;
                    std::vector<int> members;
                    for (std::size_t j = 0; j < pieces.size(); ++j) {
                        if (pieces[j].face < 0) {
                            members.push_back(static_cast<int>(j));
                        }
                    }
                    if (!members.empty()) {
                        const int n = static_cast<int>(members.size());
                        TreeBuilder tb{
                            pieces, members,
                            std::vector<TauTreeNode>(static_cast<std::size_t>(counts[static_cast<std::size_t>(n)])),
                            &counts};
                        BaseTreeBuilder bt{
                            pieces, members,
                            std::vector<TauTreeNode>(static_cast<std::size_t>(counts[static_cast<std::size_t>(n)])),
                            &counts};
#pragma omp taskgroup
                        {
#pragma omp task shared(tb)
                            tb.build(0, n, 0);
                            bt.build(0, n, 0);
                        }
                        trees[static_cast<std::size_t>(c)] = {std::move(tb.nodes), std::move(tb.members)};
                        btrees[static_cast<std::size_t>(c)] = {std::move(bt.nodes), std::move(bt.members)};
                    }
                }
            }
        }
        {
            // the trees' tables: a cell's nodes and members after the cells before it (the cells in parallel)
            HostClock hc("flatten: the trees' tables (host)");
            std::vector<int> nb(static_cast<std::size_t>(C) + 1, 0), mb(static_cast<std::size_t>(C) + 1, 0),
                bnb(static_cast<std::size_t>(C) + 1, 0), bmb(static_cast<std::size_t>(C) + 1, 0);
            for (int c = 0; c < C; ++c) {
                const std::size_t u = static_cast<std::size_t>(c);
                nb[u + 1] = nb[u] + static_cast<int>(trees[u].nodes.size());
                mb[u + 1] = mb[u] + static_cast<int>(trees[u].members.size());
                bnb[u + 1] = bnb[u] + static_cast<int>(btrees[u].nodes.size());
                bmb[u + 1] = bmb[u] + static_cast<int>(btrees[u].members.size());
            }
            H.node.resize(static_cast<std::size_t>(nb[static_cast<std::size_t>(C)]));
            H.member.resize(static_cast<std::size_t>(mb[static_cast<std::size_t>(C)]));
            H.bnode.resize(static_cast<std::size_t>(bnb[static_cast<std::size_t>(C)]));
            H.bmember.resize(static_cast<std::size_t>(bmb[static_cast<std::size_t>(C)]));
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < C; ++c) {
                const std::size_t u = static_cast<std::size_t>(c);
                const int piece_base = H.desc[u].piece_base;
                const auto place = [&](const TreeOut& tb, std::vector<TauTreeNode>& nodes, std::vector<int>& members,
                                       int node_base, int member_base, std::vector<int>& root) {
                    if (tb.members.empty()) {
                        return;
                    }
                    for (std::size_t k = 0; k < tb.nodes.size(); ++k) {
                        TauTreeNode n = tb.nodes[k];
                        if (n.count > 0) {
                            n.first += member_base;
                        } else {
                            n.first += node_base;
                            n.second += node_base;
                        }
                        nodes[static_cast<std::size_t>(node_base) + k] = n;
                    }
                    for (std::size_t k = 0; k < tb.members.size(); ++k) {
                        members[static_cast<std::size_t>(member_base) + k] = piece_base + tb.members[k];
                    }
                    root[u] = node_base;
                };
                place(trees[u], H.node, H.member, nb[u], mb[u], H.root);
                place(btrees[u], H.bnode, H.bmember, bnb[u], bmb[u], H.broot);
            }
        }
        // ---- the entry pieces' lattices of every cell (made early by prepare_batch where the caller did that)
        std::vector<std::vector<std::vector<Position2>>> lattices;
        if (pre != nullptr && !pre->lattices.empty()) {
            lattices = std::move(pre->lattices);
        } else {
            lattices = entry_lattices(cells);
        }
        // ---- the fragments and the find tables of every cell, the cells in parallel (each into its own lists, joined
        // in the order of the cells after, the starts into the joined lists moved by the cells before)
        std::vector<std::vector<int>> fragment_order(static_cast<std::size_t>(C));
        std::vector<int> fragment_base(static_cast<std::size_t>(C) + 1, 0);
        {
            HostClock hc("flatten: fragments and find tables (host, the cells in parallel)");
            for (int c = 0; c < C; ++c) {
                fragment_base[static_cast<std::size_t>(c) + 1] =
                    fragment_base[static_cast<std::size_t>(c)] +
                    static_cast<int>(cells[static_cast<std::size_t>(c)].patches->fragments().size());
            }
            H.frag.resize(static_cast<std::size_t>(fragment_base[static_cast<std::size_t>(C)]));
            struct FindOut {
                std::vector<TauPlane> plane;
                std::vector<int> cross;
                std::vector<float2> st;
                std::vector<signed char> sign;
            };
            std::vector<FindOut> out(static_cast<std::size_t>(C));
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < C; ++c) {
                const std::size_t u = static_cast<std::size_t>(c);
                const TauCellInput& in = cells[u];
                const TauCellDesc& d = H.desc[u];
                const PatchSet& set = *in.patches;
                const std::vector<Piece>& pieces = *in.pieces;
                const std::vector<Fragment>& fr = set.fragments();
                FindOut& o = out[u];
                // the fragments by (piece, index): a counting sort (stable)
                std::vector<int>& order = fragment_order[u];
                order.assign(fr.size(), 0);
                std::vector<int> piece_first(pieces.size() + 1, 0);
                for (const Fragment& f : fr) {
                    ++piece_first[static_cast<std::size_t>(f.piece) + 1];
                }
                for (std::size_t j = 0; j < pieces.size(); ++j) {
                    piece_first[j + 1] += piece_first[j];
                }
                {
                    std::vector<int> fill(piece_first.begin(), piece_first.end() - 1);
                    for (std::size_t i = 0; i < fr.size(); ++i) {
                        order[static_cast<std::size_t>(fill[static_cast<std::size_t>(fr[i].piece)]++)] =
                            static_cast<int>(i);
                    }
                }
                const int frag_base = fragment_base[u];
                const std::vector<Plane3> planes = shape_planes(in.lines->geometry);
                for (const Plane3& pl : planes) {
                    o.plane.push_back({f3(pl.n), pl.d});
                }
                for (int j = 0; j < d.piece_count; ++j) {
                    TauPieceFind& pf = H.pfind[static_cast<std::size_t>(d.piece_base + j)];
                    const int first = piece_first[static_cast<std::size_t>(j)],
                              last = piece_first[static_cast<std::size_t>(j) + 1];
                    pf.frag_first = frag_base + (first == last ? 0 : first);
                    pf.frag_count = last - first;
                    pf.cross_first = static_cast<int>(o.cross.size());
                    pf.cross_count = 0;
                    if (pieces[static_cast<std::size_t>(j)].face < 0 && last - first > 1) {
                        for (std::size_t k = 0; k < planes.size(); ++k) {
                            bool above = false, below = false;
                            for (int q = first; q < last; ++q) {
                                const Fragment& f = fr[static_cast<std::size_t>(order[static_cast<std::size_t>(q)])];
                                (planes[k].value(f.centroid) >= 0.0 ? above : below) = true;
                            }
                            if (above && below) {
                                o.cross.push_back(static_cast<int>(k)); // (the plane's place in the cell: moved below)
                                ++pf.cross_count;
                            }
                        }
                    }
                    for (int q = first; q < last; ++q) {
                        const Fragment& f = fr[static_cast<std::size_t>(order[static_cast<std::size_t>(q)])];
                        TauFrag& t = H.frag[static_cast<std::size_t>(frag_base + q)];
                        t.centroid = f3(f.centroid);
                        for (int s = 0; s < 2; ++s) {
                            const int pp = f.patch[static_cast<std::size_t>(s)];
                            t.patch[s] = pp >= 0 ? d.patch_base + pp : -1;
                        }
                        t.st_first = static_cast<int>(o.st.size());
                        t.st_count = static_cast<int>(f.st.size());
                        for (const Vec2& v : f.st) {
                            o.st.push_back(f2(v));
                        }
                        t.sign_first = static_cast<int>(o.sign.size());
                        for (int k = 0; k < pf.cross_count; ++k) {
                            const Plane3& pl =
                                planes[static_cast<std::size_t>(o.cross[static_cast<std::size_t>(pf.cross_first + k)])];
                            o.sign.push_back(pl.value(f.centroid) >= 0.0 ? 1 : -1);
                        }
                        t.entry_piece = f.entry_piece;
                        t.piece = d.piece_base + j;
                    }
                }
            }
            // the joined lists, and the starts moved by the cells before
            std::vector<std::size_t> plane_at(static_cast<std::size_t>(C) + 1, 0),
                cross_at(static_cast<std::size_t>(C) + 1, 0), st_at(static_cast<std::size_t>(C) + 1, 0),
                sign_at(static_cast<std::size_t>(C) + 1, 0);
            for (int c = 0; c < C; ++c) {
                const std::size_t u = static_cast<std::size_t>(c);
                plane_at[u + 1] = plane_at[u] + out[u].plane.size();
                cross_at[u + 1] = cross_at[u] + out[u].cross.size();
                st_at[u + 1] = st_at[u] + out[u].st.size();
                sign_at[u + 1] = sign_at[u] + out[u].sign.size();
            }
            H.plane.resize(plane_at[static_cast<std::size_t>(C)]);
            H.cross_plane.resize(cross_at[static_cast<std::size_t>(C)]);
            H.st_poly.resize(st_at[static_cast<std::size_t>(C)]);
            H.sign.resize(sign_at[static_cast<std::size_t>(C)]);
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < C; ++c) {
                const std::size_t u = static_cast<std::size_t>(c);
                const TauCellDesc& d = H.desc[u];
                const FindOut& o = out[u];
                std::copy(o.plane.begin(), o.plane.end(), H.plane.begin() + static_cast<std::ptrdiff_t>(plane_at[u]));
                for (std::size_t k = 0; k < o.cross.size(); ++k) {
                    H.cross_plane[cross_at[u] + k] = static_cast<int>(plane_at[u]) + o.cross[k];
                }
                std::copy(o.st.begin(), o.st.end(), H.st_poly.begin() + static_cast<std::ptrdiff_t>(st_at[u]));
                std::copy(o.sign.begin(), o.sign.end(), H.sign.begin() + static_cast<std::ptrdiff_t>(sign_at[u]));
                for (int j = 0; j < d.piece_count; ++j) {
                    H.pfind[static_cast<std::size_t>(d.piece_base + j)].cross_first += static_cast<int>(cross_at[u]);
                }
                for (int q = fragment_base[u]; q < fragment_base[u + 1]; ++q) {
                    H.frag[static_cast<std::size_t>(q)].st_first += static_cast<int>(st_at[u]);
                    H.frag[static_cast<std::size_t>(q)].sign_first += static_cast<int>(sign_at[u]);
                }
            }
        }
        // ---- the nodes, families and own points of every cell, the cells in parallel (the own points of a cell in
        // lists of its own, joined in the order of the cells)
        {
            HostClock hc("flatten: nodes, families, own points (host, the cells in parallel)");
            std::vector<std::vector<float3>> cell_q(static_cast<std::size_t>(C));
            std::vector<std::vector<int>> cell_piece(static_cast<std::size_t>(C));
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < C; ++c) {
                const TauCellInput& in = cells[static_cast<std::size_t>(c)];
                const TauCellDesc& d = H.desc[static_cast<std::size_t>(c)];
                const PatchSet& set = *in.patches;
                const CellEntries& entries = *in.entries;
                const std::vector<Fragment>& fr = set.fragments();
                const std::vector<std::vector<Position2>>& lattice = lattices[static_cast<std::size_t>(c)];
                const int K = d.K, l_p = d.l_p, l_d = d.l_d;
                std::vector<float3>& own_q = cell_q[static_cast<std::size_t>(c)];
                std::vector<int>& own_piece = cell_piece[static_cast<std::size_t>(c)];
                // nodes: their exact measures and the node each destination belongs to
                // (formula_tau.cpp node_of)
                for (int s = 0; s < d.nin + d.nL; ++s) {
                    H.node_cell[static_cast<std::size_t>(d.node_base + s)] = c;
                }
                for (int i = 0; i < d.nin; ++i) {
                    H.exact[static_cast<std::size_t>(d.node_base + i)] =
                        entries.in_measure[static_cast<std::size_t>(i)];
                }
                for (int l = 0; l < d.nL; ++l) {
                    H.exact[static_cast<std::size_t>(d.node_base + d.nin + l)] = set.state_measure(l);
                }
                for (int a = 0; a < d.nA; ++a) {
                    H.dest_node[static_cast<std::size_t>(d.dest_base + a)] = d.node_base + d.nin + set.leaving_of(a);
                }
                for (int o = 0; o < d.nout; ++o) {
                    const EntryRef r = entries.out_ref[static_cast<std::size_t>(o)];
                    H.dest_node[static_cast<std::size_t>(d.dest_base + d.nA + o)] =
                        d.node_base + entries.in_group[static_cast<std::size_t>(r.piece)].first +
                        reversed_square(r.square, K);
                }
                // in/out entries
                for (int i = 0; i < d.nin; ++i) {
                    H.in_piece[static_cast<std::size_t>(d.in_base + i)] =
                        entries.in_ref[static_cast<std::size_t>(i)].piece;
                    H.in_square[static_cast<std::size_t>(d.in_base + i)] =
                        entries.in_ref[static_cast<std::size_t>(i)].square;
                    H.in_cell[static_cast<std::size_t>(d.in_base + i)] = c;
                }
                for (int o = 0; o < d.nout; ++o) {
                    H.out_piece[static_cast<std::size_t>(d.out_base + o)] =
                        entries.out_ref[static_cast<std::size_t>(o)].piece;
                    H.out_square[static_cast<std::size_t>(d.out_base + o)] =
                        entries.out_ref[static_cast<std::size_t>(o)].square;
                }
                // the families (formula_tau.cpp 937 to 974)
                const int own_count = std::max(1, l_p * l_p);
                const auto makes_own_lines = [&](const Patch& P) { return !P.box && (P.face < 0 || P.side < 0); };
                const auto fragment_counts = [&](const Patch& P, const Fragment& f) {
                    return (P.face >= 0 ? f.entry_piece >= 0 : f.entry_piece < 0) && f.area > 0.0;
                };
                for (int i = 0; i < d.nin; ++i) {
                    const EntryRef ref = entries.in_ref[static_cast<std::size_t>(i)];
                    H.family[static_cast<std::size_t>(d.node_base + i)] =
                        static_cast<Real>(lattice[static_cast<std::size_t>(ref.piece)].size()) * l_d * l_d /
                        entries.in_measure[static_cast<std::size_t>(i)];
                }
                // the own points of every arriving state: the fragment of each point
                std::vector<int> points_l(static_cast<std::size_t>(d.nL), 0);
                for (int a = 0; a < d.nA; ++a) {
                    const int patch_index = set.patch_of_arriving(a);
                    const Patch& P = set.patch(patch_index);
                    if (!makes_own_lines(P)) {
                        continue;
                    }
                    Real area_sum = 0.0;
                    for (const int fi : P.fragments) {
                        const Fragment& f = fr[static_cast<std::size_t>(fi)];
                        area_sum += fragment_counts(P, f) ? f.area : Real(0.0);
                    }
                    const int l = set.leaving_of(a);
                    if (!(area_sum > 0.0) || !(set.state_measure(l) > 0.0)) {
                        continue;
                    }
                    points_l[static_cast<std::size_t>(l)] = own_count;
                    H.family[static_cast<std::size_t>(d.node_base + d.nin + l)] =
                        static_cast<Real>(own_count) * (P.uniform ? K * K : 1) * l_d * l_d / set.state_measure(l);
                }
                // own points: (formula_tau.cpp 1395 to 1420)
                for (int a = 0; a < d.nA; ++a) {
                    const int ga = d.arrive_base + a;
                    const int l = set.leaving_of(a);
                    const int points = points_l[static_cast<std::size_t>(l)];
                    const int patch_index = set.patch_of_arriving(a);
                    const Patch& P = set.patch(patch_index);
                    H.own_points[static_cast<std::size_t>(ga)] = points;
                    H.own_point_first[static_cast<std::size_t>(ga)] = static_cast<int>(own_q.size());
                    if (points == 0) {
                        continue;
                    }
                    Real area_sum = 0.0;
                    for (const int fi : P.fragments) {
                        const Fragment& f = fr[static_cast<std::size_t>(fi)];
                        area_sum += fragment_counts(P, f) ? f.area : Real(0.0);
                    }
                    Real before = 0.0;
                    std::size_t next = 0;
                    const Fragment* last = nullptr;
                    for (int j = 0; j < points; ++j) {
                        const Real target = (static_cast<Real>(j) + 0.5) / static_cast<Real>(points) * area_sum;
                        const Fragment* chosen = nullptr;
                        for (; next < P.fragments.size(); ++next) {
                            const Fragment& f = fr[static_cast<std::size_t>(P.fragments[next])];
                            if (!fragment_counts(P, f)) {
                                continue;
                            }
                            chosen = last = &f;
                            if (before + f.area >= target) {
                                break;
                            }
                            before += f.area;
                        }
                        if (chosen == nullptr) {
                            chosen = last;
                        }
                        if (chosen == nullptr) {
                            own_q.push_back(make_float3(0.0f, 0.0f, 0.0f));
                            own_piece.push_back(-1);
                            continue;
                        }
                        own_q.push_back(f3(chosen->centroid));
                        own_piece.push_back(d.piece_base + chosen->piece);
                    }
                }
            }
            std::size_t total = 0;
            std::vector<std::size_t> at(static_cast<std::size_t>(C) + 1, 0);
            for (int c = 0; c < C; ++c) {
                at[static_cast<std::size_t>(c) + 1] =
                    at[static_cast<std::size_t>(c)] + cell_q[static_cast<std::size_t>(c)].size();
            }
            total = at[static_cast<std::size_t>(C)];
            H.own_q.resize(total);
            H.own_piece.resize(total);
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < C; ++c) {
                const std::size_t u = static_cast<std::size_t>(c);
                const TauCellDesc& d = H.desc[u];
                std::copy(cell_q[u].begin(), cell_q[u].end(), H.own_q.begin() + static_cast<std::ptrdiff_t>(at[u]));
                std::copy(cell_piece[u].begin(), cell_piece[u].end(),
                          H.own_piece.begin() + static_cast<std::ptrdiff_t>(at[u]));
                for (int a = 0; a < d.nA; ++a) {
                    H.own_point_first[static_cast<std::size_t>(d.arrive_base + a)] += static_cast<int>(at[u]);
                }
            }
        }
        HostClock cells_clock(
            "flatten: the cells one after another (tables, patch lookups, lattices, own points; host)");
        // ---- the cells, one after another (the lattices inside a cell in parallel)
        for (int c = 0; c < C; ++c) {
            const TauCellInput& in = cells[static_cast<std::size_t>(c)];
            const TauCellDesc& d = H.desc[static_cast<std::size_t>(c)];
            const CellGeometry& geometry = in.lines->geometry;
            const PatchSet& set = *in.patches;
            const CellEntries& entries = *in.entries;
            const std::vector<Piece>& pieces = *in.pieces;
            const int K = d.K, l_p = d.l_p, l_d = d.l_d;

            // pieces
            std::unique_ptr<HostClock> clk =
                std::make_unique<HostClock>("flatten: the pieces' table (host, a piece an item)");
#define TAU_SECTION(name)                                                                                              \
    clk.reset();                                                                                                       \
    clk = std::make_unique<HostClock>(name)
            int most_mesh = -1;
            for (const Piece& pc : pieces) {
                most_mesh = std::max(most_mesh, pc.mesh);
            }
            // a mesh is opaque unless a piece of it is of a material that transmits
            std::vector<char> opaque(static_cast<std::size_t>(most_mesh + 1), char(-1));
            for (const Piece& pc : pieces) {
                if (pc.mesh >= 0) {
                    const Material& m = in.scene->materials[static_cast<std::size_t>(pc.material)];
                    char& o = opaque[static_cast<std::size_t>(pc.mesh)];
                    if (o < 0) {
                        o = 1;
                    }
                    if (m.transmission > 0.0) {
                        o = 0;
                    }
                }
            }
#pragma omp parallel for schedule(static)
            for (int j = 0; j < d.piece_count; ++j) {
                const Piece& pc = pieces[static_cast<std::size_t>(j)];
                TauPiece& t = H.piece[static_cast<std::size_t>(d.piece_base + j)];
                for (int k = 0; k < 3; ++k) {
                    t.p[k] = f3(pc.p[static_cast<std::size_t>(k)]);
                    t.st[k] = f2(pc.st[static_cast<std::size_t>(k)]);
                }
                t.t1 = f3(pc.frame.t1);
                t.t2 = f3(pc.frame.t2);
                t.m = f3(pc.frame.m);
                t.plane = pc.plane;
                t.face = pc.face;
                t.mesh = pc.mesh;
                t.material = pc.material;
                t.triangle = pc.triangle;
                t.cell = c;
                t.flags =
                    (pc.two_sided ? PIECE_TWO_SIDED : 0) |
                    (in.scene->materials[static_cast<std::size_t>(pc.material)].opacity.partial() ? PIECE_PARTIAL : 0) |
                    (pc.mesh >= 0 && opaque[static_cast<std::size_t>(pc.mesh)] != 0 ? PIECE_OPAQUE_MESH : 0);
                const Triangle& tr = in.scene->triangles[static_cast<std::size_t>(pc.triangle)];
                t.albedo = f3(in.scene->materials[static_cast<std::size_t>(tr.material)].rho);
                const Material& tm = in.scene->materials[static_cast<std::size_t>(tr.material)];
                for (int k = 0; k < 3; ++k) {
                    t.tp[k] = f3(tr.p[static_cast<std::size_t>(k)]);
                    t.tn[k] = f3(tr.normal[static_cast<std::size_t>(k)]);
                }
                t.smooth = tr.smooth() ? 1 : 0;
                t.tri_two_sided = tr.two_sided ? 1 : 0;
                t.law_kind =
                    tm.gltf ? (tm.transmission > 0.0 ? LAW_GLASS : LAW_ROUGH) : (tm.mirror ? LAW_MIRROR : LAW_LAMBERT);
                t.ior = tm.ior;
                t.metallic = tm.metallic;
                t.roughness = tm.roughness;
                t.base_texture = tm.base_texture;
                t.normal_texture = tm.normal.texture;
                t.normal_scale = tm.normal.scale;
                for (int k = 0; k < 3; ++k) {
                    t.tuv[k] = f2(tr.uv[static_cast<std::size_t>(k)]);
                    t.ttan[k] = f3(tr.tangent[static_cast<std::size_t>(k)]);
                    t.ttan_w[k] = tr.tangent_w[static_cast<std::size_t>(k)];
                }
                t.has_coat = tm.coat.present() ? 1 : 0;
                t.coat_factor = tm.coat.factor;
                t.coat_roughness = tm.coat.roughness;
                t.coat_factor_texture = tm.coat.factor_texture;
                t.coat_roughness_texture = tm.coat.roughness_texture;
                t.opacity_mode = tm.opacity.mode == AlphaMode::MASK ? 1 : (tm.opacity.mode == AlphaMode::BLEND ? 2 : 0);
                t.opacity_cutoff = tm.opacity.cutoff;
                t.opacity_factor = tm.opacity.factor;
                t.opacity_texture = tm.opacity.texture;
                t.attenuation = f3(tm.attenuation);
                t.back_across = pc.back_across ? 1 : 0;
            }
            TAU_SECTION("flatten: patches and states (host)");
            // patches
            for (int p = 0; p < d.patch_count; ++p) {
                const Patch& P = set.patch(p);
                TauPatch& t = H.patch[static_cast<std::size_t>(d.patch_base + p)];
                t.side = P.side;
                t.material = P.material;
                t.face = P.face;
                t.flags = (P.uniform ? PATCH_UNIFORM : 0) | (P.box ? PATCH_BOX : 0);
                t.area = P.area;
                t.t1 = f3(P.frame.t1);
                t.t2 = f3(P.frame.t2);
                t.m = f3(P.frame.m);
                t.centroid = f3(P.centroid);
                t.rho = f3(P.rho);
                t.leaving_first = set.leaving_first(p);
                t.arriving_first = set.arriving_first(p);
                t.cell = c;
            }
            for (int a = 0; a < d.nA; ++a) {
                H.leaving_of_arrive[static_cast<std::size_t>(d.arrive_base + a)] = set.leaving_of(a);
                H.arrive_cell[static_cast<std::size_t>(d.arrive_base + a)] = c;
                H.patch_of_arrive[static_cast<std::size_t>(d.arrive_base + a)] =
                    d.patch_base + set.patch_of_arriving(a);
            }
            for (int l = 0; l < d.nL; ++l) {
                H.arriving_of_leave[static_cast<std::size_t>(d.leave_base + l)] = set.arriving_of(l);
                H.state_measure[static_cast<std::size_t>(d.leave_base + l)] = set.state_measure(l);
                H.patch_of_leave[static_cast<std::size_t>(d.leave_base + l)] = d.patch_base + set.patch_of_leaving(l);
            }

            TAU_SECTION("flatten: fragments (the order the find tables made, host)");
            const std::vector<Fragment>& fr = set.fragments();
            const std::vector<int>& order = fragment_order[static_cast<std::size_t>(c)];
            const int frag_base = fragment_base[static_cast<std::size_t>(c)];

            TAU_SECTION("flatten: faces and locator grids (host)");
            // faces, locator grids, entry pieces
            for (int f = 0; f < d.face_count; ++f) {
                const FaceGeometry& g = geometry.faces[static_cast<std::size_t>(f)];
                TauFace& t = H.face[static_cast<std::size_t>(d.face_base + f)];
                t.origin = f3(g.origin);
                t.eu = f3(g.eu);
                t.ev = f3(g.ev);
                t.normal = f3(g.normal());
                const Frame fr_ = g.frame();
                t.t1 = f3(fr_.t1);
                t.t2 = f3(fr_.t2);
                Vec2 lo, hi;
                bounds(g.polygon, lo, hi);
                t.lo = f2(lo);
                t.hi = f2(hi);
                t.nu = g.grid.nu;
                t.nv = g.grid.nv;
                t.eu_len = length(g.eu);
                t.ev_len = length(g.ev);
                t.fp_first_piece = static_cast<int>(H.face_piece.size());
                t.fp_count_piece = 0;
                t.has_partial = 0;
                for (int j = 0; j < d.piece_count; ++j) {
                    if (pieces[static_cast<std::size_t>(j)].face == f) {
                        H.face_piece.push_back(d.piece_base + j);
                        ++t.fp_count_piece;
                        t.has_partial =
                            t.has_partial ||
                            (in.scene->materials[static_cast<std::size_t>(pieces[static_cast<std::size_t>(j)].material)]
                                     .opacity.partial()
                                 ? 1
                                 : 0);
                    }
                }
                t.fp_first = static_cast<int>(H.poly.size());
                t.fp_count = static_cast<int>(g.footprint.size());
                for (const Polygon& poly : g.footprint) {
                    H.poly.push_back({static_cast<int>(H.pts.size()), static_cast<int>(poly.size())});
                    for (const Vec2& v : poly) {
                        H.pts.push_back(f2(v));
                    }
                }
                t.grid_first = static_cast<int>(H.grid_start.size());
                std::vector<std::vector<int>> grid(static_cast<std::size_t>(t.nu) * static_cast<std::size_t>(t.nv));
                for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
                    const EntryPiece& pc = entries.pieces[p];
                    if (pc.face == f) {
                        grid[static_cast<std::size_t>(pc.iu + t.nu * pc.iv)].push_back(static_cast<int>(p));
                    }
                }
                for (const std::vector<int>& cell : grid) {
                    H.grid_start.push_back(static_cast<int>(H.grid_piece.size()));
                    H.grid_count.push_back(static_cast<int>(cell.size()));
                    for (const int p : cell) {
                        H.grid_piece.push_back(p);
                    }
                }
            }
            TAU_SECTION("flatten: the entry pieces' fragments and centroids (host)");
            std::vector<std::vector<int>> frag_of_epiece(entries.pieces.size());
            for (std::size_t k = 0; k < order.size(); ++k) {
                const Fragment& f = fr[static_cast<std::size_t>(order[k])];
                if (f.entry_piece >= 0) {
                    frag_of_epiece[static_cast<std::size_t>(f.entry_piece)].push_back(frag_base + static_cast<int>(k));
                }
            }
            // The entry piece's fragments in the host's by_piece order: the order the
            // fragments were made in (by original index).
            for (std::size_t p = 0; p < frag_of_epiece.size(); ++p) {
                std::sort(frag_of_epiece[p].begin(), frag_of_epiece[p].end(), [&](int a, int b) {
                    // new ids back to the original index
                    return order[static_cast<std::size_t>(a - frag_base)] <
                           order[static_cast<std::size_t>(b - frag_base)];
                });
            }
            std::vector<Vec2> piece_ref(entries.pieces.size());
            std::vector<Vec2> piece_centroid(entries.pieces.size());
            std::vector<std::vector<Position2>>& lattice = lattices[static_cast<std::size_t>(c)];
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
            TAU_SECTION("flatten: the entry pieces' tables and positions (host)");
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
                    const Vec2 cc = polygon_centroid(poly, &a);
                    centroid = centroid + a * cc;
                    area_total += a;
                }
                piece_ref[p] = total > 0.0 ? (1.0 / total) * sum : Vec2{};
                const Vec2 rel = (area_total > 0.0 ? (1.0 / area_total) * centroid : piece_ref[p]) - piece_ref[p];
                piece_centroid[p] = {Real(rel.x * length(face.eu)), Real(rel.y * length(face.ev))};
                TauEPiece& t = H.epiece[static_cast<std::size_t>(d.epiece_base) + p];
                t.face = pc.face;
                t.iu = pc.iu;
                t.iv = pc.iv;
                t.poly_first = static_cast<int>(H.poly.size());
                t.poly_count = static_cast<int>(pc.polygons.size());
                for (const Polygon& poly : pc.polygons) {
                    H.poly.push_back({static_cast<int>(H.pts.size()), static_cast<int>(poly.size())});
                    for (const Vec2& v : poly) {
                        H.pts.push_back(f2(v));
                    }
                }
                t.in_first = entries.in_group[p].first;
                t.out_first = entries.out_group[p].first;
                t.frag_first = static_cast<int>(H.epiece_frag.size());
                t.frag_count = static_cast<int>(frag_of_epiece[p].size());
                for (const int q : frag_of_epiece[p]) {
                    H.epiece_frag.push_back(q);
                }
                t.ref = f2(piece_ref[p]);
                t.centroid = f2(piece_centroid[p]);
                // lattice positions with the surface lying in the face that holds them
                t.pos_first = static_cast<int>(H.pos_st.size());
                t.pos_count = static_cast<int>(lattice[p].size());
                for (const Position2& pos : lattice[p]) {
                    H.pos_st.push_back(f2(pos.st));
                    H.pos_w.push_back(pos.weight);
                    const int sp = set.in_face_patch(static_cast<int>(p), pos.st);
                    const int spiece = sp >= 0 ? set.in_face_piece(static_cast<int>(p), pos.st) : -1;
                    H.pos_start_patch.push_back(sp >= 0 ? d.patch_base + sp : -1);
                    H.pos_start_piece.push_back(spiece >= 0 ? d.piece_base + spiece : -1);
                }
            }
            clk.reset();
#undef TAU_SECTION
            // lines: the offsets are set after all cells (global running counts)
        }
        // ---- the line numbering: all entry lines, then all own lines
        {
            HostClock hc("flatten: the line numbering (host)");
            int running = 0;
            for (int c = 0; c < C; ++c) {
                const TauCellDesc& d = H.desc[static_cast<std::size_t>(c)];
                for (int i = 0; i < d.nin; ++i) {
                    const TauEPiece& ep = H.epiece[static_cast<std::size_t>(
                        d.epiece_base + H.in_piece[static_cast<std::size_t>(d.in_base + i)])];
                    H.in_line_first[static_cast<std::size_t>(d.in_base + i)] = running;
                    running += ep.pos_count * d.l_d * d.l_d;
                }
            }
            H.in_line_first[static_cast<std::size_t>(H.n_in)] = running;
            H.entry_lines = running;
            for (int c = 0; c < C; ++c) {
                const TauCellDesc& d = H.desc[static_cast<std::size_t>(c)];
                for (int a = 0; a < d.nA; ++a) {
                    const int ga = d.arrive_base + a;
                    H.own_line_first[static_cast<std::size_t>(ga)] = running;
                    const Patch& P = cells[static_cast<std::size_t>(c)].patches->patch(
                        cells[static_cast<std::size_t>(c)].patches->patch_of_arriving(a));
                    const int squares = P.uniform ? d.K * d.K : 1;
                    running += H.own_points[static_cast<std::size_t>(ga)] * squares * d.l_d * d.l_d;
                }
            }
            H.own_line_first[static_cast<std::size_t>(H.n_arrive)] = running;
            H.total_lines = running;
            for (int c = 0; c < C; ++c) {
                H.desc[static_cast<std::size_t>(c)].lines_first = 0;
            }
        }
        return H;
    }

} // namespace bolt::tau
