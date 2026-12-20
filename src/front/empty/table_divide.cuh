// A node of an out-entry divided (backend/empty/table.cpp, NodeRule) by what its lines meet first: those from the
// piece's centroid along the node's own direction and the ends of its extent, traced by the program that includes this.
#pragma once
#include "table_geometry.cuh"

#include <climits>

namespace bolt::device_table {

    namespace {

        constexpr int NOTHING = INT_MIN;
        // The face of what a line met, or -1.
        __device__ __forceinline__ int face_of(const TableScene& sc, int met) {
            return met == NOTHING ? -1 : met < 0 ? ~met : sc.pieces[met].face;
        }

        __device__ int parts(const TableScene& sc, Real m, int room) {
            const Real ratio = m / sc.c * (Real(1) - sc.count_tie);
            if (!(ratio > 1) || room < 2) {
                return 1;
            }
            if (isinf(ratio)) {
                return 2;
            }
            return ratio >= room ? room : static_cast<int>(ceilf(ratio));
        }

        // The node landed (added to the leaves) or its parts added to the queue.
        // `first_met(from, w)`: what a line first meets, a piece, ~ a face or NOTHING.
        template <class FirstMet>
        __device__ __forceinline__ void divide(const TableScene& sc, const Batch& b, const Node& nd,
                                               const FirstMet& first_met) {
            const RectMeasure geo(nd.x0, nd.x1, nd.y0, nd.y1);
            const Real mass = geo.mass(nd.lo, nd.hi);
            if (!(mass > 0)) {
                return;
            }
            const Piece& piece = sc.pieces[sc.senders[sc.columns[nd.column].sender].piece];
            const Face& own = sc.faces[piece.face];
            const Real lo = most(nd.lo, geo.rmin), hi = least(nd.hi, geo.rmax);
            Rect rects[2];
            const int n = geo.part(nd.lo, nd.hi, rects);
            V2 ctr{0, 0}, box_lo{INFINITY, INFINITY}, box_hi{-INFINITY, -INFINITY};
            for (int k = 0; k < n; ++k) {
                const Rect& r = rects[k];
                ctr = ctr + r.share * V2{Real(0.5f) * (r.x0 + r.x1), Real(0.5f) * (r.y0 + r.y1)};
                box_lo = {least(box_lo.x, r.x0), least(box_lo.y, r.y0)};
                box_hi = {most(box_hi.x, r.x1), most(box_hi.y, r.y1)};
            }
            const V2 dc = square_to_disc(ctr);
            const Real lc = sqrtf(dot(dc, dc));
            const auto at_rho = [&](Real r) { return lc > 0 ? disc_to_square((r / lc) * dc) : ctr; };
            const Real dbar = geo.mean_dn(nd.lo, nd.hi);
            const V2 pt = at_rho(sqrtf(most(0, 1 - dbar * dbar)));
            const bool x_radial = magnitude(2 * ctr.x - 1) >= magnitude(2 * ctr.y - 1);
            const int room_radial = NODE_CAP / nd.pd, room_tangent = NODE_CAP / (x_radial ? nd.py : nd.px);
            int t_radial = 1, t_tangent = 1;
            if (sc.c > 0 && (room_radial >= 2 || room_tangent >= 2)) {
                // The node's own line, then the two ends of its extent along the radius and across it.
                const V2 end[5] = {pt, at_rho(lo), at_rho(hi), x_radial ? V2{pt.x, box_lo.y} : V2{box_lo.x, pt.y},
                                   x_radial ? V2{pt.x, box_hi.y} : V2{box_hi.x, pt.y}};
                const V3 from = point(own, piece.centroid);
                int met = 0;
                // An end that meets another face: the node is too wide that way, the other end is not asked.
                bool other[2] = {room_radial < 2, room_tangent < 2};
                for (int k = 0; k < 5; ++k) {
                    while (k > 0 && k < 5 && other[(k - 1) / 2]) {
                        ++k;
                    }
                    if (k == 5) {
                        break;
                    }
                    const int surface = first_met(from, direction_out(own, end[k]));
                    if (k == 0) {
                        met = surface;
                    } else {
                        other[(k - 1) / 2] = face_of(sc, surface) != face_of(sc, met);
                    }
                }
                const auto move = [&](int k) -> Real {
                    if (other[k]) {
                        return INFINITY;
                    }
                    if (met == NOTHING) {
                        return 0;
                    }
                    const Face& f = sc.faces[face_of(sc, met)];
                    const Real h = dot(f.origin - from, f.normal);
                    const V3 e1 = direction_out(own, end[2 * k + 1]), e2 = direction_out(own, end[2 * k + 2]);
                    const Real unit =
                        met >= 0 ? sc.pieces[met].area : length(f.eu) * length(f.ev) / (static_cast<Real>(f.nu) * f.nv);
                    return length((h / dot(e1, f.normal)) * e1 - (h / dot(e2, f.normal)) * e2) / sqrtf(unit);
                };
                t_radial = room_radial >= 2 ? parts(sc, move(0), room_radial) : 1;
                t_tangent = room_tangent >= 2 ? parts(sc, move(1), room_tangent) : 1;
            }
            if (t_radial < 2 && t_tangent < 2) {
                const int K = sc.regions[own.region].K;
                const int at = take(&b.count->leaves, 1, b.leaf_room, b.count, FULL_LEAVES);
                if (at >= 0) {
                    b.leaves[at] = {nd, mass * static_cast<Real>(K * K) / 4, pt, ctr};
                }
                return;
            }
            const int at = take_nodes(b, t_radial * t_tangent);
            if (at < 0) {
                return;
            }
            Node whole = nd;
            whole.divided = 1;
            if (t_tangent > 1) {
                if (x_radial) {
                    whole.y0 = box_lo.y;
                    whole.y1 = box_hi.y;
                } else {
                    whole.x0 = box_lo.x;
                    whole.x1 = box_hi.x;
                }
            }
            for (int j = 0; j < t_tangent; ++j) {
                Node slice = whole;
                if (t_tangent > 1) {
                    const Real f0 = static_cast<Real>(j) / t_tangent, f1 = static_cast<Real>(j + 1) / t_tangent;
                    if (x_radial) {
                        slice.y0 = j == 0 ? whole.y0 : whole.y0 + (whole.y1 - whole.y0) * f0;
                        slice.y1 = j + 1 == t_tangent ? whole.y1 : whole.y0 + (whole.y1 - whole.y0) * f1;
                        slice.py = static_cast<std::uint8_t>(nd.py * t_tangent);
                    } else {
                        slice.x0 = j == 0 ? whole.x0 : whole.x0 + (whole.x1 - whole.x0) * f0;
                        slice.x1 = j + 1 == t_tangent ? whole.x1 : whole.x0 + (whole.x1 - whole.x0) * f1;
                        slice.px = static_cast<std::uint8_t>(nd.px * t_tangent);
                    }
                }
                const int out = at + j * t_radial;
                const RectMeasure part(slice.x0, slice.x1, slice.y0, slice.y1);
                const Real slo = most(slice.lo, part.rmin), shi = least(slice.hi, part.rmax);
                if (t_radial < 2 || !(shi > slo)) {
                    node_at(b, out) = slice;
                    // The places of the strata that are not: nodes that hold nothing.
                    for (int k = 1; k < t_radial; ++k) {
                        Node& none = node_at(b, out + k);
                        none = slice;
                        none.hi = slice.lo;
                    }
                    continue;
                }
                const Real dlo = sqrtf(most(0, 1 - shi * shi)), dhi = sqrtf(most(0, 1 - slo * slo));
                slice.pd = static_cast<std::uint8_t>(nd.pd * t_radial);
                for (int k = 0; k < t_radial; ++k) {
                    const Real dk = dlo + (dhi - dlo) * k / t_radial, dk1 = dlo + (dhi - dlo) * (k + 1) / t_radial;
                    Node& stratum = node_at(b, out + k);
                    stratum = slice;
                    stratum.hi = k == 0 ? shi : sqrtf(most(0, 1 - dk * dk));
                    stratum.lo = k + 1 == t_radial ? slo : sqrtf(most(0, 1 - dk1 * dk1));
                }
            }
        }

    }  // namespace

}  // namespace bolt::device_table
