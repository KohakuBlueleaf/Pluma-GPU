// The reach of a bundle (docs/implementation.md 4 and 6.8): for an out position piece and a
// set of directions (a direction square, or one direction), a superset by geometry of the
// faces some line of the bundle can meet, found once and not by every direction.
#pragma once

#include <utility>
#include <vector>

#include "bolt/backend/interface/interface.hpp"

namespace bolt {

    // A face of a region of the interface.
    struct FaceRef {
        int cell = 0, face = 0;
    };

    // An axis-aligned box of vectors in a face's frame (x, y the face's axes, z the normal).
    struct VectorBox {
        Vec3 lo, hi;
    };

    // The box that holds every unit direction of square k of the K x K squares in the face's
    // frame (the concentric map's image of the square, widened by the map's reach between
    // its samples and by channel_pad; z from the box of x and y).
    VectorBox square_directions_box(int K, int k);

    // The box of one unit direction given in the face's frame, widened by channel_pad.
    VectorBox direction_box(Vec3 local);

    // Whether some positive multiple of a vector of box B lies in box H (per axis, an
    // interval of the multiple).
    bool cone_meets_box(const VectorBox& B, const VectorBox& H);

    class BundleReach {
    public:
        explicit BundleReach(const Interface& itf);

        // The faces some vector from the piece can reach at all (a face of another region
        // whose box of vectors from the piece's vertices to its own reaches ahead of the
        // piece's plane), from which a bundle's faces are taken.
        class OfPiece {
        public:
            // The faces square k of the piece's cell K x K can meet, in increasing order
            // of (cell, face): a face is kept when a direction of the square looks against
            // its normal and the cone over the square (taken as 4 x 4 parts, each its own
            // box) meets the box of vectors from the piece to the face, and it is not wholly
            // behind a face that every line of the bundle enters (the piece in front of its
            // plane, every generator of the cone looking against it, and the points where the
            // generators from the piece's vertices cut its plane inside its polygon: the cut
            // of the plane with the sum of the piece and the cone is the hull of those points,
            // so every line meets it, and a face wholly behind its plane is never first).
            void square(int k, std::vector<FaceRef>* out) const;
            // Read-only packed data for batched direction filtering.
            const auto& candidates() const { return cands_; }
            // The same for one direction `d` of the world.
            void direction(Vec3 d, std::vector<FaceRef>* out) const;
            // The faces of `among` (a list this piece's `square` made, in increasing order of
            // (cell, face)) that one direction `d` can meet: a superset by the same test with
            // the box of the one direction, for the landing of a node along `d`.
            void direction_among(Vec3 d, const std::vector<FaceRef>& among, std::vector<FaceRef>* out) const;

        private:
            friend class BundleReach;
            struct Cand {
                std::size_t index;  // in the owner's faces
                FaceRef face;
                VectorBox H;
                Vec3 n;  // the face's outward normal in the piece's face frame
            };
            const BundleReach* owner_ = nullptr;
            Frame frame_;
            int K_ = 0;
            std::vector<Cand> cands_;
            std::vector<Vec3> piece_;  // the piece's vertices in the world
            Real piece_extent_ = 0.0;
            bool kept(const Cand& c, const VectorBox& B) const;
        };

        OfPiece of(int piece) const;

    private:
        struct FaceInfo {
            FaceRef face;
            std::vector<Vec3> vertices;
            Vec3 normal;
        };
        const Interface& itf_;
        std::vector<FaceInfo> faces_;
        // The boxes of the squares of a K x K, and of their 4 x 4 parts, by K.
        std::vector<std::pair<int, std::vector<VectorBox>>> boxes_;
        const std::vector<VectorBox>& boxes_of(int K) const;
    };

}  // namespace bolt
