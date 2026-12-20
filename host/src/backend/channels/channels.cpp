#include "bolt/backend/channels/channels.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include "../assembly/settings.hpp"
#include <limits>
#include <map>

#include "bolt/core/keyed.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    namespace {

        // The keyed rank of a cell among those that hold one point of a line: lower wins
        // (the carrier's own rule for regions met at the very same distance).
        std::uint64_t keyed_rank(std::uint64_t key, int cell) {
            return mix64(key ^ mix64(static_cast<std::uint64_t>(cell) + 1));
        }

        constexpr Real INF = std::numeric_limits<Real>::infinity();
        // A square's cone is tested as SUB x SUB parts.
        constexpr int SUB = 4;

        // An axis-aligned box of local vectors.
        struct Box {
            Vec3 lo{INF, INF, INF}, hi{-INF, -INF, -INF};
            void add(Vec3 v) {
                lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
                hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
            }
            Real extent() const { return std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z}); }
        };

        // The box that holds every unit direction of square k of the K x K squares, in the
        // face's frame (x, y the face's axes, z the normal), widened by the map's reach
        // between samples (a lattice of 9 x 9 points, the concentric map's slope at most 2
        // per unit of the square's own coordinate, doubled by the map to [-1, 1]) and by
        // the rounding pad. z follows from the box of x and y.
        Box square_box(int K, int k) {
            constexpr int S = 8;
            const Real pad = numerics().channel_pad;
            Real xlo = INF, xhi = -INF, ylo = INF, yhi = -INF;
            for (int j = 0; j <= S; ++j) {
                for (int i = 0; i <= S; ++i) {
                    const Vec2 d = square_to_disc(
                        {(k % K + static_cast<Real>(i) / S) / K, (k / K + static_cast<Real>(j) / S) / K});
                    xlo = std::min(xlo, d.x);
                    xhi = std::max(xhi, d.x);
                    ylo = std::min(ylo, d.y);
                    yhi = std::max(yhi, d.y);
                }
            }
            const Real reach = 4.0 / (static_cast<Real>(K) * S) + pad;
            xlo -= reach;
            xhi += reach;
            ylo -= reach;
            yhi += reach;
            const Real fx = std::max(std::fabs(xlo), std::fabs(xhi)), fy = std::max(std::fabs(ylo), std::fabs(yhi));
            const Real nx = xlo > 0.0 ? xlo : xhi < 0.0 ? -xhi : 0.0, ny = ylo > 0.0 ? ylo : yhi < 0.0 ? -yhi : 0.0;
            Box b;
            b.add({xlo, ylo, std::sqrt(std::max<Real>(0.0, 1.0 - fx * fx - fy * fy)) - pad});
            b.add({xhi, yhi, std::min<Real>(1.0, std::sqrt(std::max<Real>(0.0, 1.0 - nx * nx - ny * ny)) + pad)});
            b.lo.z = std::max<Real>(b.lo.z, -pad);
            return b;
        }

        // Whether some vector of the cone over box B (every positive multiple of a vector
        // of B) lies in box H: the two boxes in one frame, per axis the multiple's interval.
        bool cone_meets_box(const Box& B, const Box& H) {
            Real lower = 0.0, upper = INF;
            const Real lo[3] = {B.lo.x, B.lo.y, B.lo.z}, hi[3] = {B.hi.x, B.hi.y, B.hi.z};
            const Real h0[3] = {H.lo.x, H.lo.y, H.lo.z}, h1[3] = {H.hi.x, H.hi.y, H.hi.z};
            for (int a = 0; a < 3; ++a) {
                // lambda lo <= h1 and lambda hi >= h0.
                if (lo[a] > 0.0) {
                    upper = std::min(upper, h1[a] / lo[a]);
                } else if (lo[a] < 0.0) {
                    lower = std::max(lower, h1[a] / lo[a]);
                } else if (h1[a] < 0.0) {
                    return false;
                }
                if (hi[a] > 0.0) {
                    lower = std::max(lower, h0[a] / hi[a]);
                } else if (hi[a] < 0.0) {
                    upper = std::min(upper, h0[a] / hi[a]);
                } else if (h0[a] > 0.0) {
                    return false;
                }
            }
            return upper > 0.0 && lower <= upper;
        }

    }  // namespace

    Channels::Channels(const Carrier& carrier, const AssembledScene& scene, const BundleLister& reach)
        : carrier_(&carrier), scene_(&scene), entries_data_(scene.cell_entries.data()) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const std::size_t cells = static_cast<std::size_t>(carrier.count());
        locators_.resize(cells);
        plane_first_.assign(cells + 1, 0);
        for (std::size_t c = 0; c < cells; ++c) {
            const UnifiedCell& cell = carrier.cell(static_cast<int>(c));
            plane_first_[c + 1] = plane_first_[c];
            if (!cell.geometry.has_region()) {
                continue;
            }
            locators_[c] = std::make_unique<EntryLocator>(cell.geometry, scene.cell_entries[c]);
            for (const FaceGeometry& f : cell.geometry.faces) {
                planes_.push_back({cell.placement.to_world(f.origin), cell.placement.to_world_direction(f.normal())});
                plane_first_[c + 1] += 1;
            }
        }
        const EntryNumbering& num = scene.numbering;
        const Interface& faces = scene.faces;
        const std::size_t entries = static_cast<std::size_t>(num.entry_count);
        kind_.assign(entries, Kind::NONE);
        twin_.assign(entries, {-1, -1});
        // Every out-entry is a bundle: through a shared part its twin, else exposed.
        for (std::size_t g = 0; g < entries; ++g) {
            if (num.side_of[g] != SIDE_OUT) {
                continue;
            }
            const PositionPiece& piece = faces.pieces[static_cast<std::size_t>(faces.entry_piece(static_cast<int>(g)))];
            const Part& part = faces.parts[static_cast<std::size_t>(piece.part)];
            bundles_ += 1;
            if (!part.shared) {
                kind_[g] = Kind::EXPOSED;
                continue;
            }
            const bool on_a = piece.cell == part.cell_a && piece.face == part.face_a;
            const int other = on_a ? part.cell_b : part.cell_a;
            kind_[g] = Kind::SHARED;
            twin_[g] = {scene.cell_of_face_cell[static_cast<std::size_t>(other)], on_a ? part.face_b : part.face_a};
        }
        const auto reach_start = Clock::now();
        const bool fast = assembly2::enabled();
        reach_of_exposed_bundles(reach, fast);
        if (!fast)
            return;
        const auto end = Clock::now();
        long mismatch = 0;
        if (assembly2::check()) {
            auto first = std::move(first_);
            auto faces = std::move(faces_);
            auto kind = kind_;
            const auto built = built_;
            first_.clear();
            faces_.clear();
            built_ = {};
            std::replace(kind_.begin(), kind_.end(), Kind::PRUNED, Kind::EXPOSED);
            reach_of_exposed_bundles(reach, false);
            mismatch = (first != first_) + (faces != faces_) + (kind != kind_) + (built.listed != built_.listed) +
                       (built.blocker_tests != built_.blocker_tests);
            first_ = std::move(first);
            faces_ = std::move(faces);
            kind_ = std::move(kind);
            built_ = built;
        }
        using Ms = std::chrono::duration<double, std::milli>;
        std::fprintf(stderr, "CHANNELS2_TIMES total_ms=%.3f setup_ms=%.3f reach_ms=%.3f checked=%d mismatches=%ld\n",
                     Ms(end - start).count(), Ms(reach_start - start).count(), Ms(end - reach_start).count(),
                     int(assembly2::check()), mismatch);
        if (mismatch)
            throw std::runtime_error("Channels2 failed host comparison");
    }

    void Channels::reach_of_exposed_bundles(const BundleLister& reach, bool fast) {
        // THE REACH of a bundle (an out position piece P of a face, a direction square D),
        // a superset of the faces some line of the bundle meets FIRST, so that a line that
        // meets a listed face first finds it and the nearest listed face it meets is the
        // one the live search finds:
        //  (1) the cone: every direction of D lies in a box B of the face's own frame
        //      (square_box); a face F can be met only if some vector from a point of P to a
        //      point of F is a multiple of a vector of B: the box of those vectors
        //      (vertex minus vertex, in the face's frame) meets the cone over B
        //      (cone_meets_box), and only if a direction of B looks against F's outward
        //      normal (a line enters a region by a face it looks against);
        //  (2) the blockers: a face G is met by EVERY line of the bundle when P lies in
        //      front of G's plane and every generator of the cone (the 8 corners of B)
        //      looks against its normal and the points where the generators from the
        //      vertices of P cut G's plane lie inside G's polygon (the cut of a plane with
        //      the sum of P and the cone is the hull of those points); a face F that lies
        //      wholly behind that plane is then never first and is dropped.
        using Timer = std::chrono::steady_clock;
        const bool profile = std::getenv("BOLT_CHANNELS_PROFILE") != nullptr;
        auto mark = [&] { return profile ? Timer::now() : Timer::time_point{}; };
        const auto start = mark();
        // Every test errs on the side of keeping a face (numerics().channel_pad).
        const Real pad = numerics().channel_pad;
        const Interface& faces = scene_->faces;
        struct FaceInfo {
            int cell = 0, face = 0;
            std::vector<Vec3> verts;
            Vec3 normal{}, point{};
        };
        std::vector<FaceInfo> all;
        std::map<int, std::vector<Box>> boxes;
        for (int c = 0; c < carrier_->count(); ++c) {
            const UnifiedCell& cell = carrier_->cell(c);
            if (!cell.geometry.has_region()) {
                continue;
            }
            const int K = cell.geometry.K;
            for (const int count : {K, SUB * K}) {
                if (!boxes.count(count)) {
                    std::vector<Box>& list = boxes[count];
                    for (int k = 0; k < count * count; ++k) {
                        list.push_back(square_box(count, k));
                    }
                }
            }
            for (std::size_t f = 0; f < cell.geometry.faces.size(); ++f) {
                const FaceGeometry& g = cell.geometry.faces[f];
                FaceInfo info;
                info.cell = c;
                info.face = static_cast<int>(f);
                for (const Vec2 v : g.polygon) {
                    info.verts.push_back(cell.placement.to_world(g.point(v)));
                }
                info.normal = plane(c, static_cast<int>(f)).normal;
                info.point = plane(c, static_cast<int>(f)).point;
                all.push_back(std::move(info));
            }
        }
        // Enclose exactly the padded child boxes. A miss of this larger
        // cone excludes all children. A hit still takes the original tests.
        std::map<int, std::vector<Box>> hulls;
        if (fast) {
            for (const auto& [K, coarse] : boxes) {
                if (!boxes.count(SUB * K))
                    continue;
                const auto& fine = boxes.at(SUB * K);
                auto& hull = hulls[K];
                hull.resize(coarse.size());
                for (int j = 0; j < SUB * K; ++j)
                    for (int i = 0; i < SUB * K; ++i) {
                        auto& parent = hull[i / SUB + K * (j / SUB)];
                        const auto& child = fine[i + SUB * K * j];
                        parent.add(child.lo);
                        parent.add(child.hi);
                    }
            }
        }
        const auto boxes_done = mark();
        std::vector<std::vector<std::pair<int, int>>> lists(kind_.size());
        const long pieces = static_cast<long>(faces.pieces.size());
        long n_pieces = 0, n_pairs = 0, n_candidates = 0, n_cone = 0, n_blocker = 0;
        if (reach) {
            const auto set3 = [](Real(&to)[3], Vec3 v) {
                to[0] = v.x;
                to[1] = v.y;
                to[2] = v.z;
            };
            const auto put3 = [](std::vector<Real>& to, Vec3 v) { to.insert(to.end(), {v.x, v.y, v.z}); };
            BundleProblem q;
            q.pad = pad;
            q.sub = SUB;
            q.words = static_cast<int>((all.size() + 31) / 32);
            for (const FaceInfo& F : all) {
                const UnifiedCell& cell = carrier_->cell(F.cell);
                const FaceGeometry& g = cell.geometry.faces[static_cast<std::size_t>(F.face)];
                BundleFace f{};
                set3(f.normal, F.normal);
                set3(f.point, F.point);
                for (int a = 0; a < 3; ++a) {
                    set3(f.axis[a], cell.placement.axis[static_cast<std::size_t>(a)]);
                }
                set3(f.place, cell.placement.origin);
                set3(f.origin, g.origin);
                set3(f.eu, g.eu);
                set3(f.ev, g.ev);
                f.cell = F.cell;
                f.vert_first = static_cast<int>(q.face_st.size() / 2);
                f.vert_count = static_cast<int>(F.verts.size());
                for (std::size_t v = 0; v < F.verts.size(); ++v) {
                    put3(q.face_world, F.verts[v]);
                    q.face_st.insert(q.face_st.end(), {g.polygon[v].x, g.polygon[v].y});
                }
                q.faces.push_back(f);
            }
            q.behind.assign(all.size() * static_cast<std::size_t>(q.words), 0);
            const long n_faces = static_cast<long>(all.size());
#pragma omp parallel for schedule(dynamic, 8)
            for (long gi = 0; gi < n_faces; ++gi) {
                const FaceInfo& G = all[static_cast<std::size_t>(gi)];
                for (std::size_t fi = 0; fi < all.size(); ++fi) {
                    const FaceInfo& F = all[fi];
                    Real far = 0.0;
                    for (const Vec3& X : F.verts) {
                        far = std::max(far, length(X - G.point));
                    }
                    bool behind = true;
                    for (const Vec3& X : F.verts) {
                        behind = behind && dot(X - G.point, G.normal) <= pad * far;
                    }
                    if (behind) {
                        q.behind[static_cast<std::size_t>(gi) * static_cast<std::size_t>(q.words) + fi / 32] |=
                            std::uint32_t{1} << (fi % 32);
                    }
                }
            }
            std::map<int, int> box_first;
            for (const auto& [count, list] : boxes) {
                box_first[count] = static_cast<int>(q.boxes.size());
                for (const Box& b : list) {
                    BundleBox out{};
                    set3(out.lo, b.lo);
                    set3(out.hi, b.hi);
                    q.boxes.push_back(out);
                }
            }
            std::vector<int> face_piece;
            for (long pi = 0; pi < pieces; ++pi) {
                const PositionPiece& P = faces.pieces[static_cast<std::size_t>(pi)];
                if (faces.parts[static_cast<std::size_t>(P.part)].shared) {
                    continue;
                }
                const int u = scene_->cell_of_face_cell[static_cast<std::size_t>(P.cell)];
                const UnifiedCell& cell = carrier_->cell(u);
                const FaceGeometry& fg = cell.geometry.faces[static_cast<std::size_t>(P.face)];
                const Frame fr = fg.frame();
                const Vec3 T[3] = {cell.placement.to_world_direction(fr.t1), cell.placement.to_world_direction(fr.t2),
                                   cell.placement.to_world_direction(fr.m)};
                const Vec3 origin = cell.placement.to_world(fg.origin);
                BundlePiece out{};
                for (int a = 0; a < 3; ++a) {
                    set3(out.t[a], T[a]);
                }
                set3(out.origin, origin);
                out.cell = u;
                out.K = cell.geometry.K;
                out.vert_first = static_cast<int>(q.piece_world.size() / 3);
                out.box_first = box_first.at(out.K);
                out.finer_first = box_first.at(SUB * out.K);
                Vec3 first{};
                for (const Polygon& poly : P.polygons) {
                    for (const Vec2 v : poly) {
                        const Vec3 w = cell.placement.to_world(fg.point(v));
                        const Vec3 d = w - origin;
                        if (out.vert_count == 0) {
                            first = w;
                        }
                        ++out.vert_count;
                        out.extent = std::max(out.extent, length(w - first));
                        put3(q.piece_world, w);
                        put3(q.piece_local, {dot(d, T[0]), dot(d, T[1]), dot(d, T[2])});
                    }
                }
                for (int k = 0; k < out.K * out.K; ++k) {
                    q.bundles.push_back({static_cast<int>(q.pieces.size()), k});
                }
                q.pieces.push_back(out);
                face_piece.push_back(static_cast<int>(pi));
                n_pieces += 1;
                for (const FaceInfo& F : all) {
                    n_pairs += F.cell != u ? 1 : 0;
                }
            }
            const BundleLists found = reach(q);
            n_candidates = found.candidates;
            n_cone = found.cone_tests;
            n_blocker = found.blocker_tests;
            const long n_bundles = static_cast<long>(q.bundles.size());
#pragma omp parallel for schedule(static)
            for (long b = 0; b < n_bundles; ++b) {
                const Bundle& one = q.bundles[static_cast<std::size_t>(b)];
                const auto entry = static_cast<std::size_t>(
                    faces.entry(face_piece[static_cast<std::size_t>(one.piece)], SIDE_OUT, one.square));
                std::vector<std::pair<int, int>>& list = lists[entry];
                for (int w = 0; w < q.words; ++w) {
                    std::uint32_t m = found.masks[static_cast<std::size_t>(b) * static_cast<std::size_t>(q.words) +
                                                  static_cast<std::size_t>(w)];
                    for (; m; m &= m - 1) {
                        const FaceInfo& F = all[static_cast<std::size_t>(32 * w + std::countr_zero(m))];
                        list.push_back({F.cell, F.face});
                    }
                }
                if (found.pruned[static_cast<std::size_t>(b)]) {
                    kind_[entry] = Kind::PRUNED;
                }
            }
        }
        const long host_pieces = reach ? 0 : pieces;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : n_pieces, n_pairs, n_candidates, n_cone, n_blocker)
        for (long pi = 0; pi < host_pieces; ++pi) {
            const PositionPiece& P = faces.pieces[static_cast<std::size_t>(pi)];
            if (faces.parts[static_cast<std::size_t>(P.part)].shared) {
                continue;
            }
            const int u = scene_->cell_of_face_cell[static_cast<std::size_t>(P.cell)];
            const UnifiedCell& cell = carrier_->cell(u);
            const FaceGeometry& fg = cell.geometry.faces[static_cast<std::size_t>(P.face)];
            const Frame fr = fg.frame();
            const Vec3 T[3] = {cell.placement.to_world_direction(fr.t1), cell.placement.to_world_direction(fr.t2),
                               cell.placement.to_world_direction(fr.m)};
            const Vec3 origin = cell.placement.to_world(fg.origin);
            const auto local = [&](Vec3 x) {
                const Vec3 d = x - origin;
                return Vec3{dot(d, T[0]), dot(d, T[1]), dot(d, T[2])};
            };
            std::vector<Vec3> pw, pl;
            for (const Polygon& poly : P.polygons) {
                for (const Vec2 v : poly) {
                    pw.push_back(cell.placement.to_world(fg.point(v)));
                    pl.push_back(local(pw.back()));
                }
            }
            Real piece_extent = 0.0;
            for (const Vec3& a : pw) {
                piece_extent = std::max(piece_extent, length(a - pw.front()));
            }
            n_pieces += 1;
            // The faces some vector from the piece can reach at all.
            struct Cand {
                std::size_t index;
                Box H;
                Vec3 n;
            };
            std::vector<Cand> cands;
            for (std::size_t i = 0; i < all.size(); ++i) {
                const FaceInfo& F = all[i];
                if (F.cell == u) {
                    continue;
                }
                n_pairs += 1;
                Box H;
                for (const Vec3& X : F.verts) {
                    const Vec3 x = local(X);
                    for (const Vec3& p : pl) {
                        H.add(x - p);
                    }
                }
                const Real w = pad * H.extent();
                if (H.hi.z < -w) {
                    continue;
                }
                H.lo = H.lo - Vec3{w, w, w};
                H.hi = H.hi + Vec3{w, w, w};
                cands.push_back({i, H, Vec3{dot(F.normal, T[0]), dot(F.normal, T[1]), dot(F.normal, T[2])}});
            }
            n_candidates += static_cast<long>(cands.size());
            const int K = cell.geometry.K;
            std::vector<std::size_t> reusable;
            std::vector<char> marks;
            const Box* hull = fast ? hulls.at(K).data() : nullptr;
            for (int k = 0; k < K * K; ++k) {
                const Box& B = boxes.at(K)[static_cast<std::size_t>(k)];
                std::vector<std::size_t> local_indices;
                auto& C = fast ? reusable : local_indices;
                C.clear();
                // The square is taken as its SUB x SUB parts (a tighter cone each): a face is a
                // candidate if one of them can meet it.
                const std::vector<Box>& finer = boxes.at(SUB * K);
                const int iu = k % K, iv = k / K;
                for (std::size_t i = 0; i < cands.size(); ++i) {
                    const Vec3& n = cands[i].n;
                    n_cone += 1;
                    if (hull && !cone_meets_box(hull[k], cands[i].H))
                        continue;
                    for (int h = 0; h < SUB * SUB; ++h) {
                        const Box& S =
                            finer[static_cast<std::size_t>((SUB * iu + h % SUB) + SUB * K * (SUB * iv + h / SUB))];
                        const Real against = (n.x > 0.0 ? S.lo.x : S.hi.x) * n.x + (n.y > 0.0 ? S.lo.y : S.hi.y) * n.y +
                                             (n.z > 0.0 ? S.lo.z : S.hi.z) * n.z;
                        if (against < pad && cone_meets_box(S, cands[i].H)) {
                            C.push_back(i);
                            break;
                        }
                    }
                }
                // The blockers.
                Vec3 gens[8];
                for (int c8 = 0; c8 < 8; ++c8) {
                    const Vec3 b{(c8 & 1) ? B.hi.x : B.lo.x, (c8 & 2) ? B.hi.y : B.lo.y, (c8 & 4) ? B.hi.z : B.lo.z};
                    gens[c8] = b.x * T[0] + b.y * T[1] + b.z * T[2];
                }
                std::vector<char> local_hidden;
                auto& hidden = fast ? marks : local_hidden;
                hidden.assign(C.size(), 0);
                for (std::size_t a = 0; a < C.size(); ++a) {
                    n_blocker += 1;
                    const FaceInfo& G = all[cands[C[a]].index];
                    const UnifiedCell& gc = carrier_->cell(G.cell);
                    const FaceGeometry& gf = gc.geometry.faces[static_cast<std::size_t>(G.face)];
                    bool total = true;
                    for (const Vec3& g : gens) {
                        total = total && dot(g, G.normal) < -pad;
                    }
                    for (const Vec3& p : pw) {
                        total = total && dot(p - G.point, G.normal) > pad * piece_extent;
                    }
                    for (std::size_t j = 0; total && j < pw.size(); ++j) {
                        for (const Vec3& g : gens) {
                            const Real t = dot(G.point - pw[j], G.normal) / dot(g, G.normal);
                            const Vec2 st = gf.coords(gc.placement.to_local(pw[j] + t * g));
                            if (!(inside_margin(gf.polygon, st) > pad)) {
                                total = false;
                                break;
                            }
                        }
                    }
                    if (!total) {
                        continue;
                    }
                    for (std::size_t b2 = 0; b2 < C.size(); ++b2) {
                        if (b2 == a) {
                            continue;
                        }
                        const FaceInfo& F = all[cands[C[b2]].index];
                        Real reach = 0.0;
                        for (const Vec3& X : F.verts) {
                            reach = std::max(reach, length(X - G.point));
                        }
                        bool behind = true;
                        for (const Vec3& X : F.verts) {
                            behind = behind && dot(X - G.point, G.normal) <= pad * reach;
                        }
                        if (behind) {
                            hidden[b2] = 1;
                        }
                    }
                }
                const auto entry = static_cast<std::size_t>(faces.entry(static_cast<int>(pi), SIDE_OUT, k));
                std::vector<std::pair<int, int>>& list = lists[entry];
                for (std::size_t a = 0; a < C.size(); ++a) {
                    if (!hidden[a]) {
                        const FaceInfo& F = all[cands[C[a]].index];
                        list.push_back({F.cell, F.face});
                    }
                }
                // Existing next() honours blocker pruning. The reader additionally
                // needs live keyed ties, including contenders hidden by that rule.
                if (list.size() != C.size()) {
                    kind_[entry] = Kind::PRUNED;
                }
                // Candidates and their surviving subsequence follow (cell, face).
                if (!fast)
                    std::sort(list.begin(), list.end());
            }
        }
        const auto tested = mark();
        built_.pieces = n_pieces;
        built_.pairs = n_pairs;
        built_.candidates = n_candidates;
        built_.cone_tests = n_cone;
        built_.blocker_tests = n_blocker;
        if (fast) {
            std::size_t count = 0;
            for (const auto& list : lists)
                count += list.size();
            faces_.reserve(count);
        }
        first_.assign(kind_.size() + 1, 0);
        for (std::size_t g = 0; g < kind_.size(); ++g) {
            first_[g + 1] = first_[g] + lists[g].size();
            faces_.insert(faces_.end(), lists[g].begin(), lists[g].end());
            built_.listed += lists[g].empty() ? 0 : 1;
        }
        if (profile) {
            using Ms = std::chrono::duration<double, std::milli>;
            std::fprintf(stderr,
                         "CHANNELS_HOST boxes_ms=%.3f test_ms=%.3f pack_ms=%.3f pieces=%ld faces=%zu "
                         "entries=%zu refs=%zu pairs=%ld candidates=%ld cone=%ld blocker=%ld\n",
                         Ms(boxes_done - start).count(), Ms(tested - boxes_done).count(), Ms(mark() - tested).count(),
                         n_pieces, all.size(), kind_.size(), faces_.size(), n_pairs, n_candidates, n_cone, n_blocker);
        }
    }

    std::pair<const std::pair<int, int>*, const std::pair<int, int>*> Channels::list(int out) const {
        const std::size_t g = static_cast<std::size_t>(out);
        return {faces_.data() + first_[g], faces_.data() + first_[g + 1]};
    }

    int Channels::bundle(int cell, int face, Vec2 st, Vec3 direction) const {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (cell < 0 || !locators_[c]) {
            return -1;
        }
        bool out = false;
        const int e = locators_[c]->find(face, st, carrier_->cell(cell).placement.to_local_direction(direction), &out);
        if (e < 0 || !out) {
            return -1;
        }
        return scene_->numbering.out_global[c][static_cast<std::size_t>(e)];
    }

    bool Channels::exposed_hit(const Leaving& line, CarrierHit& hit) const {
        auto* q = query_counts();
        if (q) {
            ++q->pass_bundles;
        }
        const auto fallback = [q]() {
            if (q) {
                ++q->pass_fallback;
            }
            return false;
        };
        const int out = bundle(line.cell, line.face, line.st, line.direction);
        if (out < 0 || kind_[out] != Kind::EXPOSED) {
            return fallback();
        }
        // EntryLocator may settle a rounding gap. Require the actual exit to
        // project strictly inside this same piece rather than trusting that choice.
        const auto& source = carrier_->cell(line.cell);
        const auto& face_out = source.geometry.faces[line.face];
        const auto& pieces = scene_->faces;
        const auto& polygons = pieces.pieces[pieces.entry_piece(out)].polygons;
        const Vec3 local = source.placement.to_local(line.point);
        const Vec2 actual = face_out.coords(local);
        const auto& plane_out = plane(line.cell, line.face);
        const Real depth = dot(line.point - plane_out.point, plane_out.normal);
        if (!(std::abs(depth) <= numerics().channel_pad * (length(line.point) + length(plane_out.point)))) {
            return fallback();
        }
        const Real guard = numerics().entry_settle / std::max(face_out.grid.nu, face_out.grid.nv);
        bool held = false;
        for (const auto& polygon : polygons) {
            if (q) {
                q->pass_edges += polygon.size();
            }
            if (inside_margin(polygon, actual) > guard) {
                held = true;
                break;
            }
        }
        if (!held) {
            return fallback();
        }
        // The list is sorted by (cell,face). Test a candidate region once,
        // with the same positive chord and face tie rules as first_region.
        int previous = -1;
        Real best = INF;
        hit = {};
        for (std::size_t i = first_[out]; i < first_[out + 1]; ++i) {
            if (q) {
                ++q->pass_list;
            }
            const int c = faces_[i].first;
            if (c == previous || c == line.cell) {
                continue;
            }
            previous = c;
            if (q) {
                ++q->pass_cells;
            }
            Real distance = 0;
            int face = -1;
            if (!carrier_->enter_candidate(c, line.point, line.direction, best, &distance, &face) || distance > best) {
                continue;
            }
            if (distance == best || !(distance > 0)) {
                return fallback();  // Preserve the carrier's keyed tie and contact rule.
            }
            best = distance;
            hit.cell = c;
            hit.face = face;
        }
        if (hit.cell < 0) {
            if (q) {
                ++q->pass_sinks;
            }
            return true;
        }
        hit.distance = best;
        hit.point = line.point + best * line.direction;
        const auto& cell = carrier_->cell(hit.cell);
        const auto& face = cell.geometry.faces[hit.face];
        hit.st = face.coords(cell.placement.to_local(hit.point));
        if (q) {
            q->pass_edges += face.polygon.size();
        }
        if (!(inside_margin(face.polygon, hit.st) > numerics().entry_settle)) {
            return fallback();
        }
        if (q) {
            ++q->pass_hits;
        }
        return true;
    }

    NextCell Channels::live(const Leaving& line, ChannelCounts* counts) const {
        ChannelCounts scratch;
        long* tested = &(counts ? counts : &scratch)->live_faces_tested;
        if (line.cell >= 0) {
            const Across x = carrier_->across(line.cell, line.face, line.point, line.key, tested);
            if (x.cell >= 0) {
                return {x.cell, x.face, x.st, line.point, 0.0};
            }
        }
        CarrierHit h;
        if (!carrier_->first_region(line.point, line.direction, line.cell, line.key, &h, tested)) {
            return {};
        }
        return {h.cell, h.face, h.st, h.point, h.distance};
    }

    NextCell Channels::next(const Leaving& line, ChannelCounts* counts) const {
        ChannelCounts scratch;
        ChannelCounts& n = counts ? *counts : scratch;
        n.steps += 1;
        const int out = bundle(line.cell, line.face, line.st, line.direction);
        if (out < 0) {
            n.no_bundle += 1;
            return live(line, &n);
        }
        const std::size_t g = static_cast<std::size_t>(out);
        if (kind_[g] == Kind::SHARED) {
            // The twin: the line leaves one cell and enters the other at the same point.
            n.shared += 1;
            const int c = twin_[g].first, f = twin_[g].second;
            const UnifiedCell& cell = carrier_->cell(c);
            return {c, f, cell.geometry.faces[static_cast<std::size_t>(f)].coords(cell.placement.to_local(line.point)),
                    line.point, 0.0};
        }
        const auto [begin, end] = list(out);
        if (begin == end) {
            n.stored_sink += 1;
            return {};
        }
        n.listed += 1;
        constexpr Real INF = std::numeric_limits<Real>::infinity();
        Real best = INF;
        std::uint64_t best_rank = 0;
        bool near_miss = false;
        Real nearest_miss = INF;
        NextCell hit;
        for (const std::pair<int, int>* it = begin; it != end; ++it) {
            n.faces_tested += 1;
            const Plane& pl = plane(it->first, it->second);
            const Real dn = dot(line.direction, pl.normal);
            if (!(dn < 0.0)) {
                continue;
            }
            const Real t = dot(pl.point - line.point, pl.normal) / dn;
            if (!(t >= 0.0) || t > best) {
                continue;
            }
            const UnifiedCell& cell = carrier_->cell(it->first);
            const FaceGeometry& g_face = cell.geometry.faces[static_cast<std::size_t>(it->second)];
            const Vec3 point = line.point + t * line.direction;
            const Vec2 st = g_face.coords(cell.placement.to_local(point));
            const Real margin = inside_margin(g_face.polygon, st);
            if (margin < 0.0) {
                // A line that misses a listed face by no more than rounding may have met
                // it in the live search: that one is asked.
                if (margin >= -numerics().channel_pad) {
                    near_miss = true;
                    nearest_miss = std::min(nearest_miss, t);
                }
                continue;
            }
            const std::uint64_t rank = keyed_rank(line.key, it->first);
            if (t < best || rank < best_rank) {
                best = t;
                best_rank = rank;
                hit = {it->first, it->second, st, point, t};
            }
        }
        if (hit.cell >= 0 && !(nearest_miss < hit.distance)) {
            return hit;
        }
        if (!near_miss) {
            // The list holds every face the bundle's lines can meet first: a line that
            // meets none of them meets no region.
            n.stored_sink += 1;
            return {};
        }
        n.fallbacks += 1;
        return live(line, &n);
    }

}  // namespace bolt

#ifdef BOLT_CUDA_KEPT
#include "device.hpp"
#include "bolt/unified/kept_arena.hpp"
#include <cstring>
namespace bolt {
    void Channels::prepare_device(SceneImage* image) {
        input_ = std::make_shared<channel_gpu::Input>();
        auto& input = *input_;
        if (const auto* option = std::getenv("BOLT_CHANNELS_PLAN")) {
            input.plan = std::atoi(option);
            if (input.plan < 0 || input.plan > 3)
                throw std::invalid_argument("channel plan must be 0, 1, 2 or 3");
        }
        auto& s = input.geometry;
        s.channel_pad = numerics().channel_pad;
        input.entries = int(kind_.size());
        std::map<int, int> cones;
        // Reuse the host's exact trigonometric table for the small set of
        // direction resolutions. Group all pieces of a cell consecutively.
        for (int i = 0; i < carrier_->count(); ++i) {
            const auto& cell = carrier_->cell(i);
            const auto& p = cell.placement;
            const auto& faces = cell.geometry.faces;
            s.cells.push_back(
                {p.origin, p.axis[0], p.axis[1], p.axis[2], int(s.faces.size()), 0, 0, 0, 0, false, false});
            for (int j = 0; j < int(faces.size()); ++j) {
                const auto& f = faces[j];
                int first = int(s.polygons.size());
                for (auto v : f.polygon) {
                    input.vertices.push_back(p.to_world(f.point(v)));
                    s.polygons.push_back(v);
                }
                s.faces.push_back({p.to_world(f.origin), p.to_world_direction(f.normal()), f.origin, f.normal(), f.eu,
                                   f.ev, i, j, first, int(s.polygons.size()), 0, 0});
            }
            s.cells.back().end = int(s.faces.size());
            if (!cell.geometry.has_region())
                continue;
            int K = cell.geometry.K;
            if (!cones.emplace(K, int(input.cones.size())).second)
                continue;
            for (int k = 0; k < K * K; ++k) {
                auto& cone = input.cones.emplace_back();
                Box coarse = square_box(K, k), hull;
                cone.coarse = {coarse.lo, coarse.hi};
                for (int h = 0; h < SUB * SUB; ++h) {
                    Box b = square_box(SUB * K, SUB * (k % K) + h % SUB + SUB * K * (SUB * (k / K) + h / SUB));
                    cone.fine[h] = {b.lo, b.hi};
                    hull.add(b.lo);
                    hull.add(b.hi);
                }
                cone.hull = {hull.lo, hull.hi};
            }
        }
        const auto& faces = scene_->faces;
        std::vector<std::vector<int>> by_cell(carrier_->count());
        for (int i = 0; i < int(faces.pieces.size()); ++i) {
            const auto& piece = faces.pieces[i];
            by_cell[scene_->cell_of_face_cell[piece.cell]].push_back(i);
        }
        for (int c = 0; c < carrier_->count(); ++c) {
            const auto& cell = carrier_->cell(c);
            const auto& p = cell.placement;
            const int K = cell.geometry.K;
            for (int i : by_cell[c]) {
                const auto& piece = faces.pieces[i];
                const auto& part = faces.parts[piece.part];
                const int entry = faces.entry(i, SIDE_OUT, 0);
                if (part.shared) {
                    const auto [other, face] = twin_.at(entry);
                    input.twins.push_back({entry, K * K, s.cells.at(other).face + face});
                    continue;
                }
                const auto& f = cell.geometry.faces[piece.face];
                const auto frame = f.frame();
                int first = int(input.points.size());
                Real extent = 0;
                for (const auto& poly : piece.polygons)
                    for (auto v : poly) {
                        input.points.push_back(p.to_world(f.point(v)));
                        extent = std::max(extent, length(input.points.back() - input.points[first]));
                    }
                const int index = int(input.pieces.size());
                input.pieces.push_back({p.to_world(f.origin), p.to_world_direction(frame.t1),
                                        p.to_world_direction(frame.t2), p.to_world_direction(frame.m), c, first,
                                        int(input.points.size()), extent});
                const int start = cones.at(K);
                if (input.plan) {
                    input.ranges.push_back({input.count, K * K, start, entry});
                    input.count += K * K;
                } else {
                    for (int k = 0; k < K * K; ++k)
                        input.tasks.push_back({index, start + k, entry + k});
                }
            }
        }
        if (image) {
            size_t total = 0;
            auto pin = [&](const auto& v) {
                if (v.empty())
                    return;
                const auto bytes = v.size() * sizeof(v[0]);
                total += bytes;
                image->reserve_host(bytes, [owner = input_, src = v.data(), bytes](char* dst) {
                    std::memcpy(dst, src, bytes);
                    owner->pinned[src] = dst;
                });
            };
            pin(s.cells);
            pin(s.faces);
            pin(s.polygons);
            pin(input.tasks);
            pin(input.ranges);
            pin(input.pieces);
            pin(input.cones);
            pin(input.vertices);
            pin(input.points);
            pin(input.twins);
            std::printf("CHANNEL_WIRE bytes=%zu\n", total);
        }
    }
    void Channels::build_device(bool custom_scan, const std::function<void()>& submitted) {
        if (!input_)
            prepare_device(nullptr);
        auto input = std::move(input_);
        device_ = channel_gpu::build(*input, custom_scan, submitted);
    }

    void Channels::verify_device() const {
        if (!device_)
            throw std::logic_error("missing channel device state");
        kept_gpu::Storage s;
        std::vector<int> base;
        int faces = 0;
        for (int i = 0; i < carrier_->count(); ++i) {
            base.push_back(faces);
            faces += int(carrier_->cell(i).geometry.faces.size());
        }
        auto flat = [&](auto pair) { return base.at(pair.first) + pair.second; };
        s.bundles.resize(kind_.size());
        for (int g = 0; g < int(kind_.size()); ++g) {
            auto& b = s.bundles[g];
            if (kind_[g] == Kind::SHARED)
                b.twin = flat(twin_[g]);
            b.first = int(s.listed.size());
            for (auto j = first_[g]; j < first_[g + 1]; ++j)
                s.listed.push_back(flat(faces_[j]));
            b.end = int(s.listed.size());
        }
        channel_gpu::verify(*device_, s.bundles, s.listed);
    }
}  // namespace bolt
#endif
