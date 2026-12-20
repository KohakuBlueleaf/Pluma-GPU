#include "bolt/unified/answer_export.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include "region_content.hpp"
#include "bolt/unified/answer_batch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bolt/frontend/triangles/primitive.hpp"

namespace bolt {

    namespace detail {

        namespace {

            std::vector<Piece> localised(const std::vector<Piece>& world, Vec3 origin) {
                std::vector<Piece> out = world;
                for (Piece& pc : out) {
                    for (Vec3& p : pc.p) {
                        p = p - origin;
                    }
                }
                return out;
            }

            std::vector<int> inner_pieces(const std::vector<Piece>& pieces) {
                std::vector<int> inner;
                for (std::size_t i = 0; i < pieces.size(); ++i) {
                    if (pieces[i].face < 0) {
                        inner.push_back(static_cast<int>(i));
                    }
                }
                return inner;
            }

            Meeting absorbed(Real distance) {
                Meeting m;
                m.kind = Meeting::Kind::ABSORBED;
                m.distance = distance;
                return m;
            }

        }  // namespace

        RegionContent::RegionContent(const std::vector<Piece>& world_pieces, Vec3 origin, CellGeometry geometry,
                                     Real plane_tolerance, std::vector<char> partial,
                                     std::function<Real(const Piece&, Vec3)> cover)
            : pieces_(localised(world_pieces, origin)), origin_(origin), geometry_(std::move(geometry)),
              tolerance_(plane_tolerance), in_face_(geometry_.faces.size()), partial_(std::move(partial)),
              cover_(std::move(cover)) {
            for (std::size_t i = 0; i < pieces_.size(); ++i) {
                if (pieces_[i].face >= 0) {
                    in_face_[static_cast<std::size_t>(pieces_[i].face)].push_back(static_cast<int>(i));
                }
            }
        }

        RegionContent::RegionContent(KeptPieces::Some read, int count, Load load, Vec3 origin, CellGeometry geometry,
                                     Real plane_tolerance, std::function<Real(const Piece&, Vec3)> cover)
            : load_(std::move(load)), read_(std::move(read)), count_(count), origin_(origin),
              geometry_(std::move(geometry)), tolerance_(plane_tolerance), in_face_(geometry_.faces.size()),
              cover_(std::move(cover)) {
            for (std::size_t k = 0; k < read_.pieces.size(); ++k) {
                if (read_.pieces[k].face >= 0) {
                    in_face_[static_cast<std::size_t>(read_.pieces[k].face)].push_back(read_.place[k]);
                }
            }
        }

        const PieceTree& RegionContent::tree() const {
            std::call_once(tree_made_,
                           [this] { tree_ = std::make_unique<const PieceTree>(pieces(), inner_pieces(pieces())); });
            return *tree_;
        }

        bool RegionContent::there(int piece, Vec3 point) const {
            return partial().empty() || !partial()[static_cast<std::size_t>(piece)] ||
                   cover_(pieces()[static_cast<std::size_t>(piece)], point) > 0.0;
        }

        bool RegionContent::on_plane(const Piece& pc, Vec3 x) const {
            return std::abs(dot(pc.frame.m, x - pc.p[0])) <= tolerance_;
        }

        Meeting RegionContent::march(Vec3 o, Vec3 d, int skip_plane, int candidate) const {
            RayExit ex;
            if (!ray_exit(geometry_, o, d, ex)) {
                return absorbed(0.0);
            }
            const Real to_exit = std::max<Real>(0.0, ex.distance);
            Real best = to_exit, past = 0.0;
            int hit = tree().nearest(pieces(), o, d, skip_plane, -1, &best, past, candidate);
            // A partly covered surface of coverage 0 at the point is not there: look past it.
            int holes = 0;
            while (hit >= 0 && !there(hit, o + best * d)) {
                holes += fine(hit) ? 1 : 0;
                past = best;
                best = to_exit;
                hit = tree().nearest(pieces(), o, d, skip_plane, -1, &best, past);
            }
            if (hit >= 0) {
                const Piece& pc = pieces()[static_cast<std::size_t>(hit)];
                const bool back = dot(d, pc.frame.m) > 0.0;
                if (back && !pc.two_sided) {
                    return absorbed(best);
                }
                Meeting m;
                m.kind = Meeting::Kind::SURFACE;
                m.distance = best;
                m.piece = hit;
                m.back = back;
                m.point = o + best * d;
                m.holes = holes;
                m.board = fine(hit);
                return m;
            }
            // At the exit, a surface lying in that face is met from behind.
            for (const int i : in_face_[static_cast<std::size_t>(ex.face)]) {
                const Piece& pc = pieces()[static_cast<std::size_t>(i)];
                if (pc.back_across) {
                    // The side that faces this cell here is the neighbour's: the line leaves and meets it there.
                    continue;
                }
                if (point_in_triangle_2d(ex.st, pc.st)) {
                    if (!there(i, ex.point)) {
                        holes += fine(i) ? 1 : 0;
                        continue;
                    }
                    if (!pc.two_sided) {
                        return absorbed(to_exit);
                    }
                    Meeting m;
                    m.kind = Meeting::Kind::SURFACE;
                    m.distance = to_exit;
                    m.piece = i;
                    m.back = true;
                    m.face = ex.face;
                    m.st = ex.st;
                    m.point = ex.point;
                    m.holes = holes;
                    m.board = fine(i);
                    return m;
                }
            }
            Meeting m;
            m.kind = Meeting::Kind::EXIT;
            m.distance = to_exit;
            m.face = ex.face;
            m.st = ex.st;
            m.point = ex.point;
            m.holes = holes;
            return m;
        }

        Meeting RegionContent::enter(int face, Vec2 st, Vec3 d, std::optional<std::uint64_t> hint) const {
            const FaceGeometry& fg = geometry_.faces[static_cast<std::size_t>(face)];
            const Vec3 q = fg.point(st);
            int holes = 0;
            for (const int i : in_face_[static_cast<std::size_t>(face)]) {
                if (point_in_triangle_2d(st, pieces()[static_cast<std::size_t>(i)].st)) {
                    if (!there(i, q)) {
                        holes += fine(i) ? 1 : 0;
                        continue;
                    }
                    Meeting m;
                    m.kind = Meeting::Kind::SURFACE;
                    m.distance = 0.0;
                    m.piece = i;
                    m.back = false;
                    m.face = face;
                    m.st = st;
                    m.point = q;
                    m.holes = holes;
                    m.board = fine(i);
                    return m;
                }
            }
            // Only this cell interprets the key it lent. Face pieces were already considered above.
            int candidate = -1;
            if (hint && *hint < pieces().size() && pieces()[*hint].face < 0) {
                candidate = static_cast<int>(*hint);
            }
            Meeting m = march(q, d, -1, candidate);
            m.holes += holes;
            return m;
        }

        Meeting RegionContent::leave(int piece, Vec3 from, Vec3 d) const {
            const Piece& pc = pieces()[static_cast<std::size_t>(piece)];
            if (pc.face >= 0) {
                // A surface in a face looks out of the region: a line leaving it along d
                // above the surface leaves by that face at once; below it, it is into
                // matter and absorbed (a transmitting surface lets it into the region).
                const FaceGeometry& fg = geometry_.faces[static_cast<std::size_t>(pc.face)];
                if (dot(d, fg.normal()) > 0.0) {
                    Meeting m;
                    m.kind = Meeting::Kind::EXIT;
                    m.distance = 0.0;
                    m.face = pc.face;
                    m.st = fg.coords(from);
                    m.point = from;
                    return m;
                }
                // A transmitting surface lets the line into the region.
                return pc.two_sided ? march(from, d, pc.plane) : absorbed(0.0);
            }
            return march(from, d, pc.plane);
        }

        Meeting RegionContent::start(Vec3 o, Vec3 d) const {
            return march(o, d, -1);
        }

        Meeting RegionContent::start_on_face(int face, Vec3 o, Vec3 d) const {
            const FaceGeometry& fg = geometry_.faces[static_cast<std::size_t>(face)];
            if (dot(d, fg.normal()) > 0.0) {
                Meeting m;
                m.kind = Meeting::Kind::EXIT;
                m.distance = 0.0;
                m.face = face;
                m.st = fg.coords(o);
                m.point = o;
                return m;
            }
            return march(o, d, -1);
        }

        Real RegionContent::length_inside(const LineSegment& s) const {
            Real t0 = 0.0, t1 = s.length;
            for (const FaceGeometry& f : geometry_.faces) {
                const Vec3 m = f.normal();
                const Real height = dot(s.origin - f.origin, m);
                const Real rate = dot(s.direction, m);
                if (rate == 0.0) {
                    if (height >= 0.0) {
                        return 0.0;
                    }
                    continue;
                }
                const Real t = -height / rate;
                if (rate > 0.0) {
                    t1 = std::min(t1, t);
                } else {
                    t0 = std::max(t0, t);
                }
            }
            return t1 > t0 ? t1 - t0 : Real(0.0);
        }

        Real RegionContent::passes(const LineSegment& s) const {
            const Vec3 o = s.origin, d = s.direction;
            const bool finite = std::isfinite(s.length);
            const Vec3 end = finite ? o + s.length * d : o;
            // The part of the line inside the region, by its planes: it enters at t_in
            // (the last plane it goes into) and leaves at t_out (the first it goes out
            // of).
            constexpr Real inf = std::numeric_limits<Real>::infinity();
            Real t_in = -inf, t_out = inf;
            int f_in = -1, f_out = -1;
            for (std::size_t f = 0; f < geometry_.faces.size(); ++f) {
                const FaceGeometry& fg = geometry_.faces[f];
                const Vec3 m = fg.normal();
                const Real dn = dot(d, m), num = dot(fg.origin - o, m);
                if (dn < 0.0) {
                    const Real t = num / dn;
                    if (t > t_in) {
                        t_in = t;
                        f_in = static_cast<int>(f);
                    }
                } else if (dn > 0.0) {
                    const Real t = num / dn;
                    if (t < t_out) {
                        t_out = t;
                        f_out = static_cast<int>(f);
                    }
                } else if (num < 0.0) {
                    return 1.0;
                }
            }
            if (!(t_in < t_out) || t_in >= s.length || t_out <= 0.0) {
                return 1.0;
            }
            // A surface that lies in a face: its front is met entering by it, its back
            // leaving by it; a surface whose plane holds the segment's start or end is
            // the one it starts or ends on. The share it leaves: 0 if opaque, 1 - a if partly
            // covered, 1 if none holds the point.
            const auto face_share = [&](int face, Real t, bool leaving) {
                const Vec3 point = o + t * d;
                const Vec2 st = geometry_.faces[static_cast<std::size_t>(face)].coords(point);
                for (const int i : in_face_[static_cast<std::size_t>(face)]) {
                    const Piece& pc = pieces()[static_cast<std::size_t>(i)];
                    if (leaving && pc.back_across) {
                        continue;  // the side it leaves by is the neighbour's: the neighbour's entry counts it
                    }
                    if (point_in_triangle_2d(st, pc.st) && !on_plane(pc, o) && !(finite && on_plane(pc, end))) {
                        const bool partly = !partial().empty() && partial()[static_cast<std::size_t>(i)];
                        return partly ? Real(1.0 - cover_(pc, point)) : Real(0.0);
                    }
                }
                return Real(1.0);
            };
            Real share = 1.0;
            if (t_in > 0.0) {
                share *= face_share(f_in, t_in, false);
            }
            if (t_out < s.length) {
                share *= face_share(f_out, t_out, true);
            }
            if (!(share > 0.0)) {
                return 0.0;
            }
            // The other surfaces strictly between the start and the end (or the exit): an
            // opaque one stops the segment, a partly covered one leaves 1 - a of it.
            const Real limit = std::min(s.length, t_out);
            int skip_a = -1, skip_b = -1, skipped = 0;
            Real past = 0.0;
            for (;;) {
                Real t = limit;
                const int hit = tree().nearest(pieces(), o, d, skip_a, skip_b, &t, past);
                if (hit < 0) {
                    return share;
                }
                const Piece& pc = pieces()[static_cast<std::size_t>(hit)];
                if (on_plane(pc, o) || (finite && on_plane(pc, end))) {
                    if (skipped == 2) {
                        return 0.0;
                    }
                    (skip_a < 0 ? skip_a : skip_b) = pc.plane;
                    ++skipped;
                    continue;
                }
                if (partial().empty() || !partial()[static_cast<std::size_t>(hit)]) {
                    return 0.0;
                }
                share *= 1.0 - cover_(pc, o + t * d);
                if (!(share > 0.0)) {
                    return 0.0;
                }
                past = t;
            }
        }

        void RegionContent::export_meeting(AnswerTables* t) const {
            t->faces.clear();
            for (const FaceGeometry& f : geometry_.faces) {
                AnswerTables::Face out;
                out.origin = f.origin;
                out.eu = f.eu;
                out.ev = f.ev;
                out.normal = f.normal();
                t->faces.push_back(out);
            }
            t->K = geometry_.K;
            t->pieces.clear();
            if (answer_detail::AnswerExport::current) {
                t->pieces.reserve(pieces_.size());
                t->in_face_first.reserve(in_face_.size() + 1);
            }
            for (std::size_t i = 0; i < pieces_.size(); ++i) {
                const Piece& pc = pieces_[i];
                AnswerTables::Piece out;
                out.p = pc.p;
                out.frame = pc.frame;
                out.st = pc.st;
                out.plane = pc.plane;
                out.face = pc.face;
                out.flags = (pc.two_sided ? AnswerTables::TWO_SIDED : 0u) |
                            (pc.back_across ? AnswerTables::BACK_ACROSS : 0u) |
                            (!partial_.empty() && partial_[i] != 0 ? AnswerTables::HOST_MEETING : 0u);
                t->pieces.push_back(out);
            }
            TriangleExport exported;
            tree().export_to(&exported);
            t->nodes.swap(exported.nodes);
            t->members.swap(exported.members);
            t->in_face_first.clear();
            t->in_face.clear();
            for (const std::vector<int>& list : in_face_) {
                t->in_face_first.push_back(static_cast<int>(t->in_face.size()));
                t->in_face.insert(t->in_face.end(), list.begin(), list.end());
            }
            t->in_face_first.push_back(static_cast<int>(t->in_face.size()));
        }

    }  // namespace detail

}  // namespace bolt
