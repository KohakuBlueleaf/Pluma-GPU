// The clips of the formula kind's patches, written once for the host and the device (private to frontend/formula): a
// piece cut by the lattice planes that cross it into fragments, a surface lying in a face cut by the face's entry
// polygons, and the tests that join two fragments (the shared edge). The host's build_shape and the device's kernels
// call these same functions, so that a decision that turns on a threshold (a sliver, a plane that crosses, a shared
// edge) comes out the same on both sides: the operations and their order are those of formula_geometry.cpp (clip_poly,
// poly_area, poly_centroid, poly_extent, polys_share_edge) and geometry/polygon.cpp (clip, tidy, intersect_convex),
// with no fused multiply-add (the tree's single precision flags: -ffp-contract=off, --fmad=false) and every literal a
// float.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define BPC_HD __host__ __device__
#else
#define BPC_HD
#endif

namespace bolt::patch_clip {

    // The room of a polygon: a clip of a triangle by planes gains at most one corner a plane, and a part holds the
    // corners of the triangle and of the boxes of the lattice about it; one that does not fit sets `over` and its cell
    // is made by the host.
    constexpr int MAX_CORNERS = 12;
    constexpr int MAX_CORNERS_2D = 32;
    // The most planes that cross one piece, and the most planes a cell has (its signs are bits of two words).
    constexpr int MAX_CROSSING = 40;
    constexpr int MAX_PLANES = 128;

    struct V2 {
        float x, y;
    };
    struct V3 {
        float x, y, z;
    };
    struct Plane {
        V3 n;
        float d;
    };
    struct Poly {
        int n;
        bool over;
        V3 v[MAX_CORNERS];
    };
    struct Poly2 {
        int n;
        bool over;
        V2 v[MAX_CORNERS_2D];
    };
    // The numbers of numerics() these routines read.
    struct Numbers {
        float owned_sliver, polygon_vertex_merge, component_edge;
    };

    BPC_HD inline V3 add(V3 a, V3 b) {
        return {a.x + b.x, a.y + b.y, a.z + b.z};
    }
    BPC_HD inline V3 sub(V3 a, V3 b) {
        return {a.x - b.x, a.y - b.y, a.z - b.z};
    }
    BPC_HD inline V3 scale(float s, V3 a) {
        return {s * a.x, s * a.y, s * a.z};
    }
    BPC_HD inline float dot(V3 a, V3 b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }
    BPC_HD inline V3 cross(V3 a, V3 b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }
    BPC_HD inline float length(V3 a) {
        return ::sqrtf(dot(a, a));
    }
    BPC_HD inline float fmin_(float a, float b) {
        return b < a ? b : a;
    }
    BPC_HD inline float fmax_(float a, float b) {
        return a < b ? b : a;
    }
    BPC_HD inline float fabs_(float a) {
        return ::fabsf(a);
    }

    BPC_HD inline float plane_value(const Plane& p, V3 x) {
        return dot(p.n, x) - p.d;
    }

    // clip_poly: the part of the convex polygon where the plane's value is at least 0 (`above`) or at most 0; none when
    // under 3 corners.
    BPC_HD inline void clip3(const Poly& p, const Plane& plane, bool above, Poly* out) {
        out->n = 0;
        out->over = p.over;
        const int n = p.n;
        const float sign = above ? 1.0f : -1.0f;
        for (int i = 0; i < n; ++i) {
            const V3 a = p.v[i], b = p.v[(i + 1) % n];
            const float va = sign * plane_value(plane, a), vb = sign * plane_value(plane, b);
            if (va >= 0.0f) {
                if (out->n < MAX_CORNERS) {
                    out->v[out->n++] = a;
                } else {
                    out->over = true;
                }
            }
            if ((va > 0.0f && vb < 0.0f) || (va < 0.0f && vb > 0.0f)) {
                const float s = va / (va - vb);
                if (out->n < MAX_CORNERS) {
                    out->v[out->n++] = add(a, scale(s, sub(b, a)));
                } else {
                    out->over = true;
                }
            }
        }
        if (out->n < 3) {
            out->n = 0;
        }
    }

    // The functions below take the corners as a pointer and a count (the host's polygons are vectors of three floats:
    // the same layout).
    BPC_HD inline float poly_area(const V3* v, int n) {
        V3 sum{0.0f, 0.0f, 0.0f};
        for (int i = 1; i + 1 < n; ++i) {
            sum = add(sum, cross(sub(v[i], v[0]), sub(v[i + 1], v[0])));
        }
        return 0.5f * length(sum);
    }
    BPC_HD inline float poly_area(const Poly& p) {
        return poly_area(p.v, p.n);
    }

    BPC_HD inline V3 poly_centroid(const V3* v, int n) {
        V3 c{0.0f, 0.0f, 0.0f};
        float total = 0.0f;
        for (int i = 1; i + 1 < n; ++i) {
            const float a = 0.5f * length(cross(sub(v[i], v[0]), sub(v[i + 1], v[0])));
            c = add(c, scale(a / 3.0f, add(add(v[0], v[i]), v[i + 1])));
            total += a;
        }
        return total > 0.0f ? scale(1.0f / total, c) : v[0];
    }
    BPC_HD inline V3 poly_centroid(const Poly& p) {
        return poly_centroid(p.v, p.n);
    }

    BPC_HD inline float poly_extent(const V3* v, int n) {
        float e = 0.0f;
        for (int i = 0; i < n; ++i) {
            e = fmax_(e, length(sub(v[(i + 1) % n], v[i])));
        }
        return e;
    }

    // polys_share_edge: two edges lie on one line (every end within `distance` of the other's line) and overlap along
    // it by more than `length_min`.
    BPC_HD inline bool share_edge(const V3* a, int na, const V3* b, int nb, float distance, float length_min) {
        for (int i = 0; i < na; ++i) {
            const V3 a0 = a[i], a1 = a[(i + 1) % na];
            const float la = length(sub(a1, a0));
            if (!(la > 0.0f)) {
                continue;
            }
            const V3 da = scale(1.0f / la, sub(a1, a0));
            for (int j = 0; j < nb; ++j) {
                const V3 b0 = b[j], b1 = b[(j + 1) % nb];
                bool on_line = true;
                float t[2];
                int k = 0;
                for (int e = 0; e < 2; ++e) {
                    const V3 q = e == 0 ? b0 : b1;
                    const V3 r = sub(q, a0);
                    const float along = dot(r, da);
                    on_line = on_line && length(sub(r, scale(along, da))) <= distance;
                    t[k++] = along;
                }
                if (!on_line) {
                    continue;
                }
                const float lo = fmax_(0.0f, fmin_(t[0], t[1]));
                const float hi = fmin_(la, fmax_(t[0], t[1]));
                if (hi - lo > length_min) {
                    return true;
                }
            }
        }
        return false;
    }

    // The planes (of `planes`) that cross the triangle: the lowest value below -tol and the highest above tol; their
    // indices in order into `out`; returns the count, or -1 when more than MAX_CROSSING cross.
    BPC_HD inline int crossing_planes(const V3 tri[3], const Plane* planes, int plane_count, float tol, int* out) {
        int count = 0;
        for (int k = 0; k < plane_count; ++k) {
            float lo = plane_value(planes[k], tri[0]), hi = lo;
            for (int c = 1; c < 3; ++c) {
                const float v = plane_value(planes[k], tri[c]);
                lo = fmin_(lo, v);
                hi = fmax_(hi, v);
            }
            if (lo < -tol && hi > tol) {
                if (count == MAX_CROSSING) {
                    return -1;
                }
                out[count++] = k;
            }
        }
        return count;
    }

    // The fragments of one piece (build_shape): the triangle clipped by the crossing planes in order, depth first, the
    // half above a plane before the half below. A part whose area is a sliver of the triangle's (owned_sliver) is not
    // split: it stays whole with the larger part's side. A leaf of no area is no fragment. `emit(poly, signs)` gets
    // each fragment in the host's order; bit k of `signs` is 1 where the fragment lies above plane crossing[k]. False
    // where a polygon did not fit.
    template <class Emit>
    BPC_HD inline bool fragments_of_piece(const Numbers& num, const V3 tri[3], const Plane* planes, const int* crossing,
                                          int ncross, Emit&& emit) {
        struct Node {
            Poly poly;
            std::uint64_t signs;
            int level;
        };
        Node stack[MAX_CROSSING + 2];
        int top = 0;
        Poly whole;
        whole.n = 3;
        whole.over = false;
        whole.v[0] = tri[0];
        whole.v[1] = tri[1];
        whole.v[2] = tri[2];
        const float sliver = num.owned_sliver * poly_area(whole);
        stack[0].poly = whole;
        stack[0].signs = 0;
        stack[0].level = 0;
        top = 1;
        while (top > 0) {
            const Node node = stack[--top];
            if (node.poly.over) {
                return false;
            }
            if (node.level == ncross) {
                const float area = poly_area(node.poly);
                if (area > 0.0f) {
                    emit(node.poly, node.signs, area);
                }
                continue;
            }
            const Plane& plane = planes[crossing[node.level]];
            Poly half[2];
            clip3(node.poly, plane, true, &half[0]);
            clip3(node.poly, plane, false, &half[1]);
            if (half[0].over || half[1].over) {
                return false;
            }
            const float part[2] = {half[0].n == 0 ? 0.0f : poly_area(half[0]),
                                   half[1].n == 0 ? 0.0f : poly_area(half[1])};
            const std::uint64_t bit = std::uint64_t(1) << node.level;
            if (part[0] <= sliver || part[1] <= sliver) {
                Node next;
                next.poly = node.poly;
                next.signs = node.signs | (part[0] >= part[1] ? bit : std::uint64_t(0));
                next.level = node.level + 1;
                stack[top++] = next;
                continue;
            }
            // The half below goes on the stack first, so that the half above is made first.
            Node below, above;
            below.poly = half[1];
            below.signs = node.signs;
            below.level = node.level + 1;
            above.poly = half[0];
            above.signs = node.signs | bit;
            above.level = node.level + 1;
            stack[top++] = below;
            stack[top++] = above;
        }
        return true;
    }

    // ---- a surface lying in a face: the triangle's polygon in the face's (s, t) cut by an entry piece's polygon ----

    BPC_HD inline float signed_area2(const Poly2& p) {
        if (p.n < 3) {
            return 0.0f;
        }
        float s = 0.0f;
        const V2 o = p.v[0];
        for (int i = 1; i + 1 < p.n; ++i) {
            const V2 a{p.v[i].x - o.x, p.v[i].y - o.y}, b{p.v[i + 1].x - o.x, p.v[i + 1].y - o.y};
            s += a.x * b.y - a.y * b.x;
        }
        return 0.5f * s;
    }
    BPC_HD inline float area2(const Poly2& p) {
        return ::fabsf(signed_area2(p));
    }

    // counter_clockwise.
    BPC_HD inline void counter_clockwise(Poly2* p) {
        if (signed_area2(*p) < 0.0f) {
            for (int i = 0, j = p->n - 1; i < j; ++i, --j) {
                const V2 t = p->v[i];
                p->v[i] = p->v[j];
                p->v[j] = t;
            }
        }
    }

    // tidy: corners that coincide within `merge` of the extent are one; under 3 corners none.
    BPC_HD inline void tidy2(Poly2* p, float merge) {
        if (p->n < 3) {
            p->n = 0;
            return;
        }
        V2 lo = p->v[0], hi = p->v[0];
        for (int i = 0; i < p->n; ++i) {
            lo = {fmin_(lo.x, p->v[i].x), fmin_(lo.y, p->v[i].y)};
            hi = {fmax_(hi.x, p->v[i].x), fmax_(hi.y, p->v[i].y)};
        }
        const float tol = merge * fmax_(hi.x - lo.x, hi.y - lo.y);
        Poly2 out;
        out.n = 0;
        out.over = p->over;
        for (int i = 0; i < p->n; ++i) {
            const V2 v = p->v[i];
            const bool close =
                out.n > 0 && ::fabsf(out.v[out.n - 1].x - v.x) <= tol && ::fabsf(out.v[out.n - 1].y - v.y) <= tol;
            if (out.n == 0 || !close) {
                out.v[out.n++] = v;
            }
        }
        while (out.n > 1 && ::fabsf(out.v[out.n - 1].x - out.v[0].x) <= tol &&
               ::fabsf(out.v[out.n - 1].y - out.v[0].y) <= tol) {
            --out.n;
        }
        if (out.n < 3) {
            out.n = 0;
        }
        *p = out;
    }

    // clip by the half-plane left of the edge a -> b (left_of, clip).
    BPC_HD inline void clip_left_of(const Poly2& p, V2 a, V2 b, float merge, Poly2* out) {
        out->n = 0;
        out->over = p.over;
        const int n = p.n;
        if (n == 0) {
            return;
        }
        const V2 e{b.x - a.x, b.y - a.y};
        const V2 hn{-e.y, e.x};
        for (int i = 0; i < n; ++i) {
            const V2 pa = p.v[i], pb = p.v[(i + 1) % n];
            const float fa = hn.x * (pa.x - a.x) + hn.y * (pa.y - a.y), fb = hn.x * (pb.x - a.x) + hn.y * (pb.y - a.y);
            if (fa >= 0.0f) {
                if (out->n < MAX_CORNERS_2D) {
                    out->v[out->n++] = pa;
                } else {
                    out->over = true;
                }
            }
            if ((fa >= 0.0f) != (fb >= 0.0f)) {
                const float t = fa / (fa - fb);
                if (out->n < MAX_CORNERS_2D) {
                    out->v[out->n++] = {pa.x + t * (pb.x - pa.x), pa.y + t * (pb.y - pa.y)};
                } else {
                    out->over = true;
                }
            }
        }
        tidy2(out, merge);
    }

    // intersect_convex(a, b): a clipped by every edge of b, none where the area is not positive.
    BPC_HD inline void intersect_convex2(const Poly2& a, const V2* b, int nb, float merge, Poly2* out) {
        Poly2 cur = a, next;
        for (int i = 0; i < nb && cur.n > 0; ++i) {
            clip_left_of(cur, b[i], b[(i + 1) % nb], merge, &next);
            cur = next;
        }
        if (signed_area2(cur) <= 0.0f) {
            cur.n = 0;
        }
        *out = cur;
    }

}  // namespace bolt::patch_clip
