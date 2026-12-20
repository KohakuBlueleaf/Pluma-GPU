// The CPU and CUDA batch paths share the exact arithmetic. One query is
// a projected fragment against a receiving piece from the face grid.
#pragma once

#include <cmath>
#include <cstddef>

#ifdef __CUDACC__
#define BOLT_OVERLAP_HD __host__ __device__
#else
#define BOLT_OVERLAP_HD
#endif

namespace bolt::assembly_gpu {
    struct Point {
        float x, y;
    };
    BOLT_OVERLAP_HD inline Point operator+(Point a, Point b) {
        return {a.x + b.x, a.y + b.y};
    }
    BOLT_OVERLAP_HD inline Point operator-(Point a, Point b) {
        return {a.x - b.x, a.y - b.y};
    }
    BOLT_OVERLAP_HD inline Point operator*(float s, Point p) {
        return {s * p.x, s * p.y};
    }
    BOLT_OVERLAP_HD inline float cross(Point a, Point b) {
        return a.x * b.y - a.y * b.x;
    }

    // Capacities only bound the fast path. Retry the entire direction on the
    // unrestricted CPU path if either projection or clipping would overflow.
    constexpr int capacity = 16;
    struct Projection {
        Point lo, hi, x0, xu, xv, y0, yu, yv;
        float determinant, area;
        int size;
        Point vertices[capacity];
    };
    struct Piece {
        Point lo, hi;
        std::size_t begin, end;
        float area;
        bool shared;
    };
    struct Geometry {
        const Piece* pieces;
        const std::size_t* polygons;
        const Point* vertices;
    };
    struct Query {
        int piece;
        std::size_t projection;
    };
    struct Result {
        // -1 requests CPU retry, 0 a box miss, 1 a tested piece.
        int tested;
        float area;
        Point moment;
    };

    BOLT_OVERLAP_HD inline Point crossing(Point a, Point b, float fa, float fb, Point u, Point v) {
        if (fa == 0)
            return a;
        if (fb == 0)
            return b;
        Point cut = fabsf(fb) < fabsf(fa) ? b + (fb / (fb - fa)) * (a - b) : a + (fa / (fa - fb)) * (b - a);
        if (u.x == v.x)
            cut.x = u.x;
        if (u.y == v.y)
            cut.y = u.y;
        return cut;
    }

    // Sutherland-Hodgman as in overlap_area and overlap_centroid. Preserve the
    // fan used for area, the separate shoelace sum used for the centroid,
    // and the FP32 reciprocal used by the host.
    template <int slots = capacity, bool bounds = false, bool shared = false>
    BOLT_OVERLAP_HD inline bool clip(const Projection& f, const Point* poly, std::size_t n, Result& result, Point* scratch = nullptr) {
        if (f.size < 3 || f.size > capacity) return false;
        static_assert(slots >= capacity);
        Point buffers[shared ? 1 : 2 * slots];
        Point* from = shared ? scratch : buffers;
        Point* into = from + slots;
        int count = f.size;
        for (int j = 0; j < count; ++j)
            from[j] = f.vertices[j];
        bool cuts = false;
        for (std::size_t i = 0; i < n; ++i) {
            const Point u = poly[i], v = poly[i + 1 == n ? 0 : i + 1], e = v - u;
            float lo = INFINITY, hi = -INFINITY;
            // An axis-aligned edge has one varying coordinate. The extrema
            // of its signed tests occur at the two existing box endpoints.
            if (bounds && (e.x == 0 || e.y == 0)) {
                float a = cross(e, f.lo - u), b = cross(e, f.hi - u);
                lo = fminf(a, b);
                hi = fmaxf(a, b);
            } else for (int j = 0; j < f.size; ++j) {
                const float value = cross(e, f.vertices[j] - u);
                if (value < lo)
                    lo = value;
                if (value > hi)
                    hi = value;
            }
            if (hi < 0)
                return true;
            if (bounds && !cuts && lo >= 0)
                continue;
            cuts = cuts || lo < 0;
            int size = 0;
            if constexpr (shared) {
                // The output before edge j contains one vertex per accepted
                // start plus one per prior transition. Mark both in registers
                // and defer interpolation so lanes process crossings together.
                static_assert(slots <= 32);
                unsigned accepted = 0, transitions = 0;
                Point a = from[0];
                float fa = cross(e, a - u);
                for (int j = 0; j < count; ++j) {
                    const Point b = from[j + 1 == count ? 0 : j + 1];
                    const float fb = cross(e, b - u);
                    bool inside = fa >= 0;
                    bool change = inside != (fb >= 0);
                    if (inside && size < slots)
                        into[size] = a;
                    accepted |= unsigned(inside) << j;
                    transitions |= unsigned(change) << j;
                    size += int(inside) + int(change);
                    a = b;
                    fa = fb;
                }
                if (size > slots)
                    return false;
                int prior = 0;
                for (; transitions; transitions &= transitions - 1) {
#ifdef __CUDA_ARCH__
                    int j = __ffs(transitions) - 1;
                    int target = __popc(accepted & (~0u >> (31 - j))) + prior++;
#else
                    int j = 0;
                    while (!(transitions & (1u << j)))
                        ++j;
                    int target = prior++;
                    for (unsigned m = accepted & (~0u >> (31 - j)); m; m &= m - 1)
                        ++target;
#endif
                    const Point x = from[j], y = from[j + 1 == count ? 0 : j + 1];
                    const float fx = cross(e, x - u), fy = cross(e, y - u);
                    const bool reverse = fabsf(fy) < fabsf(fx);
                    const Point start = reverse ? y : x, end = reverse ? x : y;
                    const float nearValue = reverse ? fy : fx, farValue = reverse ? fx : fy;
                    Point cut = start + (nearValue / (nearValue - farValue)) * (end - start);
                    if (u.x == v.x)
                        cut.x = u.x;
                    if (u.y == v.y)
                        cut.y = u.y;
                    into[target] = nearValue == 0 ? start : cut;
                }
            } else for (int j = 0; j < count; ++j) {
                const Point a = from[j], b = from[j + 1 == count ? 0 : j + 1];
                const float fa = cross(e, a - u), fb = cross(e, b - u);
                if (fa >= 0) {
                    if (size == slots)
                        return false;
                    into[size++] = a;
                }
                if ((fa >= 0) != (fb >= 0)) {
                    if (size == slots)
                        return false;
                    into[size++] = crossing(a, b, fa, fb, u, v);
                }
            }
            if (size < 3)
                return true;
            Point* old = from;
            from = into;
            into = old;
            count = size;
        }
        const Point origin = from[0];
        for (int i = 0; i < count; ++i)
            from[i] = from[i] - origin;
        float fan = 0, twice = 0;
        Point moment{};
        for (int i = 0; i < count; ++i) {
            const Point a = from[i], b = from[i + 1 == count ? 0 : i + 1];
            const float cr = cross(a, b);
            if (i > 0 && i + 1 < count)
                fan += cr;
            twice += cr;
            moment = moment + cr * (a + b);
        }
        const float area = cuts ? 0.5f * fan : f.area;
        if (!(area > 0))
            return true;
        const Point centre = (twice == 0 ? from[0] : (1.f / (3.f * twice)) * moment) + origin;
        const Point q = centre - f.y0;
        const float a = cross(q, f.yv) / f.determinant, b = cross(f.yu, q) / f.determinant;
        result.area += area;
        result.moment = result.moment + area * (f.x0 + a * f.xu + b * f.xv);
        return true;
    }

    template <int slots = capacity, bool bounds = false, bool shared = false>
    BOLT_OVERLAP_HD inline Result evaluate(Geometry g, const Projection& f, int id, Point* scratch = nullptr) {
        const Piece& p = g.pieces[id];
        if (p.lo.x > f.hi.x || f.lo.x > p.hi.x || p.lo.y > f.hi.y || f.lo.y > p.hi.y)
            return {};
        Result result{1, 0, {}};
        if (!p.shared) {
            for (std::size_t i = p.begin; i < p.end; ++i) {
                if (!clip<slots, bounds, shared>(f, g.vertices + g.polygons[i], g.polygons[i + 1] - g.polygons[i], result, scratch)) {
                    return {-1, 0, {}};
                }
            }
        }
        return result;
    }
}  // namespace bolt::assembly_gpu

#undef BOLT_OVERLAP_HD
