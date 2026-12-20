// The emitters of a triangle region and its source (private to frontend/triangles): the
// pieces whose material emits and does not reflect by a sharp branch, in the forms
// docs/implementation.md 5.1 asks of a source.
//   emit(k, of, u, v)  a line carrying light: an emitter chosen by its power, a point on
//                      it uniform in area, a direction with density cos / pi about the
//                      normal of the side it emits from (a two-sided emitter is two, one
//                      a side, each with the radiance and the power of its own); weight power / (of p), p the emitter's
//                      share of the power. A piece that lies in a face starts on it (Line::face), any other leaves its
//                      own surface (start LEAVE, the handle of the emitter's event: no ray is moved off it).
//   toward(x, u)       the emitter chosen by its power, a point on it uniform in the
//                      solid angle it subtends at x (Arvo's map), density in solid angle:
//                      bounded however close the emitter is. An emitter that x is not in
//                      front of has density 0.
// A mirror that emits is met by lines only (docs/implementation.md 11): it is no source
// here, its emission is the value of its event. A sharp emitter is never drawn by a
// connection.
#pragma once

#include "bolt/xport/access.hpp"
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "region_content.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/abilities.hpp"
#include "bolt/unified/source.hpp"

namespace bolt {

    namespace detail {

        struct Emitter {
            int piece = -1;
            // The emitter's coverage at a point (13.5): a partly covered emitter emits a Le.
            std::function<Real(Vec3)> cover;
            // The piece in the cell's frame, its radiance, and its power over pi
            // (area x radiance, a channel each).
            Piece pc;
            Colour radiance{};
            Real area = 0.0;
            // The side it emits from: the front (false) or, for a two-sided surface (a
            // surface of a two-sided triangle that lies in no face), the back, which is an
            // emitter of its own with the corners 1 and 2 swapped and the normal turned.
            // `p` the corners counter-clockwise about `normal`.
            bool back = false;
            std::array<Vec3, 3> p;
            Vec3 normal{};
        };

        class EmitterSet;

        // THE CERTIFICATE (Source::toward_complete): "" when the reachable part of the emitters' `toward`
        // represents exactly once all and only the SURFACE emission a straight line can meet in the cell, else
        // the sentence that says which piece or what breaks it. What a line meets is the cell's answer
        // (triangle_region.cpp): at a surface of the piece i, from the front or the back, an EVENT whose value is
        // surface_cover(piece, point, side) x weight x emitted, for a material of any kind; the emitters are
        // the Lambert pieces of emitted channel sum > 0, one emitter a piece and a side. The conditions,
        // each judged from the content itself (not from a count):
        //   1. a medium that emits is no surface emission but its collisions put it in EVENT.value (the answer
        //      of a scattering): the statement "all and only the surface emission" is then about a value that
        //      holds more than the surface's: not certified;
        //   2. no channel of an emission is negative (the event's test `any channel > 0` and the list's `sum > 0`
        //      then name the same pieces);
        //   3. every piece that emits is a LAMBERT surface (a mirror, a rough, a glass or a frosted surface that
        //      emits is met by a line with its emission as the value and is no emitter of the source);
        //   4. its SIDES: the front always (a line meets the front of the piece and the event carries
        //      `emitted`); the back iff the piece is met from behind (the cell's piece is two-sided) and the
        //      back does not absorb (`surface_cover`: the PARENT triangle is two-sided: a one-sided
        //      parent's back, met only when the piece is forced two-sided by partial coverage, has
        //      cover 0) and the back is not the neighbour's (`Piece::back_across`: a two-sided surface lying in
        //      a face has its other side owned by the cell across, which a line from inside meets there). The
        //      list holds a back emitter iff the parent is two-sided and the piece is met from behind here: it
        //      lies in no face, or lies in a face with no cell across its other side and is partly covered.
        //      The two are checked to agree;
        //   5. the emitter's radiance is the material's, its area the piece's, its corners the piece's (the
        //      side's order), its coverage function present exactly when the material is partly covered (then
        //      it is the content's `cover`, the function the event's surface_cover calls), once a piece and a side.
        // The support of the draw is the whole triangle of the emitter (the solid-angle sampler of the
        // triangle seen from x covers all of it where x is strictly in front; a receiver behind or in the plane
        // of the emitter's side has no draw from that side: it sees no front of it).
        std::string toward_gap_of(const Scene& scene, const RegionContent& content, const EmitterSet& emitters,
                                      bool medium_emits);

        class EmitterSet {
            friend struct xport::Access;
        public:
            EmitterSet(const Scene& scene, const RegionContent& content);

            bool empty() const { return list_.empty(); }
            const std::vector<Emitter>& list() const { return list_; }

            // The source of the cell and what it says of its emitters (the abilities'
            // data).
            Source source(std::shared_ptr<const EmitterSet> self) const;
            void describe(Abilities* abilities) const;

            // A LOWER bound, per unit solid angle at x (the cell's frame), of the density with which the source's
            // `toward(x, u)` proposes a point: share_k / omega_k(x) of the emitter k it draws, the least over the
            // emitters that x is strictly in front of: an emitter facing away from x proposes nothing toward x (toward
            // draws it with density 0 and no point) and a straight ray from x cannot meet its emission, so it has no
            // proposal density to bound. 0 where it is not proved: x not finite, an emitter that x is in
            // front of whose solid angle has no draw.
            //   Up to kExactMax emitters: the least of the emitters' own share / omega, the numbers `toward` reports
            //   (the same call), less 64 eps of it.
            //   More: a best-first refinement over a tree of the emitters (boxes of at most four emitters a leaf):
            //   a node's bound is max(least share / (2 pi (1 + 8 eps) + eps / 100), 1 / ((1 + 8 eps) / (least
            //   share-per-area x r^2) + (eps / 100) / least share)), r the distance from x to the node's box
            //   (omega_k <= area_k / r_k^2 and <= 2 pi, the reported value within a relative 8 eps and an absolute
            //   eps / 100 of the true one: the largest errors of triangle_point_seen measured are 1.1 eps and 8e-4
            //   eps); the node of the least bound is replaced by its children, a leaf by the exact values of its
            //   emitters, at most kRefine times; the least value on the heap is the answer, less 64 eps of it. A call
            //   costs O(kRefine log n); the bound is the exact least once the node of the least bound is an emitter's
            //   own value.
            Real density_lower(Vec3 x) const;
            static constexpr std::size_t kExactMax = 32;
            static constexpr int kRefine = 48;

        private:
            // The emitter chosen by the number x (cumulative power) and the number
            // remapped to [0, 1) within it.
            int pick(Real x, Real* within) const;

            std::vector<Emitter> list_;
            // The cumulative power (the sum of the channels), by emitter, over the total.
            std::vector<Real> cumulative_;
            Real total_ = 0.0;
            // The share of each emitter (the cumulative's difference as `toward` has it) and the tree of the emitters
            // (boxes, least share, least share per unit of area): density_lower's data.
            std::vector<Real> share_;
            struct Node {
                Vec3 lo{}, hi{};
                Real share_min = 0.0, per_area_min = 0.0;
                int left = -1, right = -1, first = 0, count = 0;
            };
            int build_node(int first, int count);
            std::vector<Node> nodes_;
            std::vector<int> order_;
        };

    }  // namespace detail

}  // namespace bolt
