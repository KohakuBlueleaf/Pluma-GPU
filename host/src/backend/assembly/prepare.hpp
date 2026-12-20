#pragma once
#include "bolt/core/squares.hpp"
#include <array>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <vector>

namespace bolt::assembly2 {
    // A rectangle contributes only its four side coordinates plus the
    // two band endpoints. Keep these cuts on the stack during wave fill.
    struct BandCuts {
        Real data[6];
        size_t used = 2;
        BandCuts(Real lo, Real hi) : data{lo, hi} {}
        void push_back(Real e) { data[used++] = e; }
        void sort() {
            for (size_t i = 1; i < used; ++i)
                for (size_t j = i; j && data[j] < data[j - 1]; --j)
                    std::swap(data[j], data[j - 1]);
        }
        size_t size() const { return used; }
        Real operator[](int i) const { return data[i]; }
    };
    // An angular patch depends only on the six bounds of the node.
    // Positions, face frames, capacities and receiving geometry affect
    // subdivision but cannot enter the local directions.
    template <class Rect> struct Angular {
        Rect rects[2];
        int n = 0;
        Vec2 lo, hi, point;
        bool radial;
        Vec3 local[5];
        Vec3 direction(const Frame& frame, int i) const {
            auto d = local[i];
            return d.x * frame.t1 + d.y * frame.t2 + d.z * frame.m;
        }
        template <class Node, class Measure> static const Angular& get(const Node& nd, const Measure& geo) {
            using Key = std::array<Real, 6>;
            struct Slot {
                Key key;
                Angular value;
            };
            static thread_local std::vector<Slot> cache(16384);
            Key key{nd.x0, nd.x1, nd.y0, nd.y1, nd.lo, nd.hi};
            std::uint32_t hash = 0;
            for (Real x : key) {
                std::uint32_t u;
                std::memcpy(&u, &x, sizeof u);
                hash = (hash ^ u) * 0x9e3779b1u;
                hash ^= hash >> 16;
            }
            auto& slot = cache[hash & (cache.size() - 1)];
            auto& a = slot.value;
            if (a.n && std::memcmp(slot.key.data(), key.data(), sizeof(key)) == 0)
                return a;
            slot.key = key;
            calculate<false>(a, nd, geo);
            return a;
        }
        template <bool stack, class Node, class Measure>
        static void calculate(Angular& a, const Node& nd, const Measure& geo) {
            const auto part = geo.part(nd.lo, nd.hi);
            a.n = part.n;
            a.lo = {INFINITY, INFINITY};
            a.hi = {-INFINITY, -INFINITY};
            Vec2 centre{};
            for (int i = 0; i < a.n; i++) {
                const auto& r = a.rects[i] = part.r[i];
                centre = centre + r.share * Vec2{Real(.5 * (r.x0 + r.x1)), Real(.5 * (r.y0 + r.y1))};
                a.lo = {std::min(a.lo.x, r.x0), std::min(a.lo.y, r.y0)};
                a.hi = {std::max(a.hi.x, r.x1), std::max(a.hi.y, r.y1)};
            }
            auto d = square_to_disc(centre);
            Real len = std::sqrt(dot(d, d));
            auto at = [&](Real r) { return len > 0 ? disc_to_square((r / len) * d) : centre; };
            Real dn = stack ? geo.wave_dn(nd.lo, nd.hi) : geo.mean_dn(nd.lo, nd.hi);
            a.point = at(std::sqrt(std::max<Real>(0, 1 - dn * dn)));
            a.radial = std::fabs(2 * centre.x - 1) >= std::fabs(2 * centre.y - 1);
            auto local = [](Vec2 p) {
                Vec2 xy = square_to_disc(p);
                return Vec3{xy.x, xy.y, std::sqrt(std::max<Real>(0, 1 - xy.x * xy.x - xy.y * xy.y))};
            };
            a.local[0] = local(a.point);
            a.local[1] = local(at(std::max(nd.lo, geo.rmin)));
            a.local[2] = local(at(std::min(nd.hi, geo.rmax)));
            a.local[3] = local(a.radial ? Vec2{a.point.x, a.lo.y} : Vec2{a.lo.x, a.point.y});
            a.local[4] = local(a.radial ? Vec2{a.point.x, a.hi.y} : Vec2{a.hi.x, a.point.y});
        }
    };
    // Two rectangles suffice for the L-shaped part of an angular band.
    // Preserve the vector on the reference path for independent comparison.
    template <class Rect> struct Rectangles {
        std::vector<Rect> original;
        std::array<Rect, 2> packed{};
        int n = 0;
        Rectangles(std::vector<Rect> r) : original(std::move(r)) {}
        Rectangles(const Angular<Rect>& a) : n(a.n) { std::copy_n(a.rects, n, packed.begin()); }
        std::size_t size() const { return n ? n : original.size(); }
        bool empty() const { return !size(); }
        const Rect* data() const { return n ? packed.data() : original.data(); }
        auto begin() const { return data(); }
        auto end() const { return data() + size(); }
    };
    template <class Node, class RectMeasure, class Put>
    void slices(const Node& nd, const RectMeasure& geo, int t_radial, int t_tangent, bool x_radial, Vec2 box_lo,
                Vec2 box_hi, Put put) {
        // The slices across the tangential coordinate (over the part's box, in the
        // square's own coordinate: equal measure), each cut into its strata equal in
        // d_n.
        Node whole = nd;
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
            slice.divided = true;
            if (t_tangent > 1) {
                const Real f0 = static_cast<Real>(j) / t_tangent, f1 = static_cast<Real>(j + 1) / t_tangent;
                if (x_radial) {
                    slice.y0 = j == 0 ? whole.y0 : whole.y0 + (whole.y1 - whole.y0) * f0;
                    slice.y1 = j + 1 == t_tangent ? whole.y1 : whole.y0 + (whole.y1 - whole.y0) * f1;
                    slice.py = nd.py * t_tangent;
                } else {
                    slice.x0 = j == 0 ? whole.x0 : whole.x0 + (whole.x1 - whole.x0) * f0;
                    slice.x1 = j + 1 == t_tangent ? whole.x1 : whole.x0 + (whole.x1 - whole.x0) * f1;
                    slice.px = nd.px * t_tangent;
                }
            }
            // The measure of the slice's rectangle, made once for the slice (the node's
            // own where it is not cut across).
            const RectMeasure own(t_tangent > 1 ? RectMeasure(slice.x0, slice.x1, slice.y0, slice.y1) : geo);
            if (t_radial < 2) {
                put(slice, own);
                continue;
            }
            const Real slo = std::max(slice.lo, own.rmin), shi = std::min(slice.hi, own.rmax);
            if (!(shi > slo)) {
                put(slice, own);
                continue;
            }
            const Real dlo = std::sqrt(std::max<Real>(0.0, 1 - shi * shi));
            const Real dhi = std::sqrt(std::max<Real>(0.0, 1 - slo * slo));
            slice.pd = nd.pd * t_radial;
            for (int k = 0; k < t_radial; ++k) {
                const Real dk = dlo + (dhi - dlo) * k / t_radial;
                const Real dk1 = dlo + (dhi - dlo) * (k + 1) / t_radial;
                Node stratum = slice;
                stratum.hi = k == 0 ? shi : std::sqrt(std::max<Real>(0.0, 1 - dk * dk));
                stratum.lo = k + 1 == t_radial ? slo : std::sqrt(std::max<Real>(0.0, 1 - dk1 * dk1));
                put(stratum, own);
            }
        }
    }
}  // namespace bolt::assembly2
