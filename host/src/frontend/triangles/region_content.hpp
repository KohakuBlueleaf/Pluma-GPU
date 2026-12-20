// What a triangle region holds and how a line meets it (private to frontend/triangles):
// the pieces the region owns in the cell's own frame, their tree, and the three
// questions the kind's answers are made of: where a line first meets a surface or leaves,
// and whether a straight segment is blocked.
//
// The cell's own frame is the world translated by `origin` (a rigid placement, so a
// region moved as a whole is only solved again). A surface that lies in a face looks out
// of the region (ownership, docs/implementation.md 2): a line that enters by that face at
// a point it holds meets its front at distance 0; a line that reaches the face at a point
// it holds from inside meets its back. Every other surface is met for t > 0 strictly, the
// plane of the surface a line leaves left out; no ray is moved off a surface.
#pragma once

#include "bolt/xport/access.hpp"
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/piece_tree.hpp"
#include "bolt/unified/geometry.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    namespace detail {

        using Meeting = LineMeeting;

        class RegionContent {
            friend struct xport::Access;
        public:
            // `world_pieces`: the region's pieces (ownership) in the world; `origin`:
            // the world point of the cell frame's origin; `geometry`: the region in the
            // cell's frame; `plane_tolerance`: the length within which a point lies on
            // a surface's plane (numerics' plane_group_distance of the scene's size).
            // `partial`: by piece, whether its surface is partly covered (13.5; 2: an alpha-tested
            // MASK surface, whose coverage is 0 or 1: fine content), and `cover` the
            // coverage of a piece (in the cell's frame) at a point of the cell's frame (called
            // for partial pieces only): a surface of coverage 0 at the point a line meets is not there, a segment
            // that crosses a partly covered surface keeps the share 1 - a.
            RegionContent(const std::vector<Piece>& world_pieces, Vec3 origin, CellGeometry geometry,
                          Real plane_tolerance, std::vector<char> partial = {},
                          std::function<Real(const Piece&, Vec3)> cover = {});

            // The same for a region whose pieces are kept elsewhere: `read` are the pieces the host reads (in the
            // cell's frame, with their places), `count` all of them; `load` gives every piece and by piece whether it
            // is partly covered, asked at the first reading of either.
            using Load = std::function<void(std::vector<Piece>*, std::vector<char>*)>;
            RegionContent(KeptPieces::Some read, int count, Load load, Vec3 origin, CellGeometry geometry,
                          Real plane_tolerance, std::function<Real(const Piece&, Vec3)> cover);

            const CellGeometry& geometry() const { return geometry_; }
            // The pieces in the cell's frame, in the ownership's order.
            const std::vector<Piece>& pieces() const {
                loaded();
                return pieces_;
            }
            int piece_count() const { return load_ ? count_ : static_cast<int>(pieces_.size()); }
            // f(place, piece) for the pieces lying in a face or of a material that emits, in order, and for no reason
            // to load the others (where nothing is kept elsewhere: for every piece).
            template <class F> void each_read(const F& f) const {
                const std::size_t n = load_ ? read_.pieces.size() : pieces_.size();
                for (std::size_t k = 0; k < n; ++k) {
                    load_ ? f(read_.place[k], read_.pieces[k]) : f(static_cast<int>(k), pieces_[k]);
                }
            }
            Vec3 origin() const { return origin_; }
#if defined(BOLT_CUDA_KEPT) || defined(BOLT_READ_GEOMETRY)
            void export_geometry(TraceReceiver& out) const {
                for (std::size_t i = 0; i < pieces_.size(); ++i) {
                    const auto& p = pieces_[i];
                    out.piece({{{p.p[0], p.p[1], p.p[2]},
                                {p.st[0], p.st[1], p.st[2]},
                                p.face,
                                p.plane,
                                p.two_sided,
                                p.back_across},
                               p.frame.m,
                               !partial_.empty() && partial_[i] != 0,
                               p.frame.t1,
                               p.frame.t2,
                               -1,
                               tolerance_});
                }
                TriangleExport exported;
                tree().export_to(&exported);
                for (const auto& node : exported.nodes)
                    out.node(node);
                for (int member : exported.members)
                    out.member(member);
            }
#endif
            // The coverage of a piece at a point of the cell's frame (1 for an opaque one).
            Real cover(int piece, Vec3 point) const {
                return partial().empty() || !partial()[static_cast<std::size_t>(piece)]
                           ? Real(1.0)
                           : cover_(pieces()[static_cast<std::size_t>(piece)], point);
            }
            // The look-up itself (a piece in the cell's frame and a point of it).
            const std::function<Real(const Piece&, Vec3)>& cover_function() const { return cover_; }

            // The line entering by `face` at the face coordinates `st` along d (into the
            // region).
            Meeting enter(int face, Vec2 st, Vec3 d, std::optional<std::uint64_t> hint = std::nullopt) const;
            // The line leaving the surface point `from` of `piece` along d.
            Meeting leave(int piece, Vec3 from, Vec3 d) const;
            // The line starting at the point o inside the region along d.
            Meeting start(Vec3 o, Vec3 d) const;
            // The line starting at the point o of the face `face` (the point a surface in the
            // face emits from: it looks out of the region) along d: outward it leaves by that
            // face at once, inward it is a line starting inside.
            Meeting start_on_face(int face, Vec3 o, Vec3 d) const;

            // The share of the segment (the whole connection, in the cell's frame) that the
            // surfaces of this region leave: 0 if one it strictly crosses is opaque, else the
            // product of 1 - a over the partly covered ones it crosses; a surface whose plane
            // holds the segment's start or its end is the one it starts or ends on and is not
            // crossed.
            Real passes(const LineSegment& segment) const;

            // The length of the segment inside the region (what a medium of the region
            // attenuates).
            Real length_inside(const LineSegment& segment) const;
            // The tree over the pieces not in a face, made at its first reading (a device's walks read none),
            // and by face the pieces lying in each (what march reads).
            const PieceTree& tree() const;
            const std::vector<std::vector<int>>& in_face() const { return in_face_; }
            // By piece: 0 opaque, 1 partly covered, 2 alpha-tested (empty: none partly covered).
            const std::vector<char>& partial() const {
                loaded();
                return partial_;
            }

            // The meeting's tables in plain data (answer_batch.hpp): the faces, the pieces (a partly covered one marked
            // HOST_MEETING), the tree and the pieces lying in each face.
            void export_meeting(AnswerTables* t) const;

        private:
            Meeting march(Vec3 o, Vec3 d, int skip_plane, int candidate = -1) const;
            // The point x lies on the plane of the piece (within the tolerance).
            bool on_plane(const Piece& pc, Vec3 x) const;

            void loaded() const {
                if (load_) {
                    std::call_once(load_made_, [this] { load_(&pieces_, &partial_); });
                }
            }

            Load load_;
            KeptPieces::Some read_;
            int count_ = 0;
            mutable std::once_flag load_made_;
            mutable std::vector<Piece> pieces_;
            Vec3 origin_;
            CellGeometry geometry_;
            Real tolerance_;
            // The pieces lying in each face.
            std::vector<std::vector<int>> in_face_;
            mutable std::vector<char> partial_;
            std::function<Real(const Piece&, Vec3)> cover_;
            // The piece is there at the point (not a partly covered one of coverage 0).
            bool there(int piece, Vec3 point) const;
            // The piece's surface is alpha-tested (MASK): content finer than any entry.
            bool fine(int piece) const { return !partial().empty() && partial()[static_cast<std::size_t>(piece)] == 2; }
            // Over the pieces not in a face; made by tree().
            mutable std::once_flag tree_made_;
            mutable std::unique_ptr<const PieceTree> tree_;
        };

    }  // namespace detail

}  // namespace bolt
