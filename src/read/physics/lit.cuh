// The geometry of a light map's emitter bin seen from an event (backend/read/lights.cpp, the anonymous namespace): the bin clipped by
// the opaque support (lit_pieces), the first moment of a polygon (bin_moment), the area base and points (area_base, area_point), the
// separation of an excluded ball (separated) and the strict half-space test (wholly_positive). Polygons live in small fixed lists; a
// list that would overflow is reported (LIT_OVERFLOW), never cut.
#pragma once
#include <cfloat>
#include "src/read/physics/scene.cuh"
#include "src/read/physics/math.cuh"
#include "src/read/physics/walk_counters.cuh"

namespace bcu {

    // std::isnormal: finite, not zero, not subnormal.
    BCU_FN bool is_normal(float x) { return isfinite(x) && fabsf(x) >= FLT_MIN; }

    // The capacities of a pair's own lists of polygons lit_pieces keeps: pieces of the bin, their corners; and the corners of one piece (any list).
    constexpr int LIT_POLYS = 24, LIT_VERTS = 160, LIT_POLY_MAX = 24;
    // The number of support triangles a box of the support holds (the CPU's RUN).
    constexpr int SUPPORT_RUN = 16;

    // The corners of a polygon list as one lane reads and writes them: a corner is a float4 (the fourth number unused), moved as one access, and the lanes of a warp keep
    // their lists interleaved (corner i of lane l at i * 32 + l: the lanes that read the same corner read one stretch of 512 bytes); a bin's three corners (float3 after float3)
    // are plain. `es`: floats from one corner to the next, `cs`: from one component to the next (0: a float4). A corner is a float3 by value (VertRef reads and writes it).
    struct VertRef {
        float* p;
        int cs;
        // (cs = 0: the corner is a float4 whose fourth number is not used, moved as one access)
        BCU_FN operator float3() const {
            if (cs == 0) {
                const float4 q = *reinterpret_cast<const float4*>(p);
                return make3(q.x, q.y, q.z);
            }
            return make3(p[0], p[cs], p[2 * cs]);
        }
        BCU_FN VertRef& operator=(float3 v) {
            if (cs == 0) {
                *reinterpret_cast<float4*>(p) = make_float4(v.x, v.y, v.z, 0.0f);
                return *this;
            }
            p[0] = v.x;
            p[cs] = v.y;
            p[2 * cs] = v.z;
            return *this;
        }
        BCU_FN VertRef& operator=(const VertRef& o) { return *this = static_cast<float3>(o); }
    };
    struct VertView {
        float* p;
        int es, cs;
        BCU_FN VertRef operator[](int i) const { return VertRef{p + i * es, cs}; }
        BCU_FN VertView operator+(int n) const { return VertView{p + n * es, es, cs}; }
    };
    BCU_FN VertView vert_view(const float3* v) { return VertView{const_cast<float*>(reinterpret_cast<const float*>(v)), 3, 1}; }
    // The integers of a list (the first corner of each piece), the same way: `stride` 1 or the lanes of the warp.
    struct IntView {
        int* p;
        int stride;
        BCU_FN int& operator[](int i) const { return p[i * stride]; }
    };
    BCU_FN IntView int_view(const int* v) { return IntView{const_cast<int*>(v), 1}; }

    // A list of convex polygons in memory the caller gives (the pieces' corners, the first corner of each piece, one more than the pieces): `polys` and `verts` are its capacities.
    // A pair's own lists hold LIT_POLYS and LIT_VERTS; the lists of a pair that overflowed them are as large as the lattice allows (the retry of direct.cu).
    struct PolyList {
        VertView v;
        IntView first;
        int count;
        int polys, verts;
    };

    // The arrays lit_pieces cuts a piece with (a piece, its lit part and its inside part: one more corner than a piece may have), kept by the caller outside the stack frame.
    struct CutArrays {
        VertView piece, lit, inside;
    };

    enum LitResult : int { LIT_REJECTED = 0, LIT_OK = 1, LIT_OVERFLOW = 2 };

    BCU_FN void poly_clear(PolyList* l) {
        l->count = 0;
        l->first[0] = 0;
    }

    BCU_FN int poly_size(const PolyList& l, int i) { return l.first[i + 1] - l.first[i]; }

    // Appends a polygon; false where the list has no room.
    template <class Corners>
    BCU_FN bool poly_push(PolyList* l, Corners p, int n) {
        if (l->count >= l->polys || l->first[l->count] + n > l->verts) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            l->v[l->first[l->count] + i] = p[i];
        }
        l->first[l->count + 1] = l->first[l->count] + n;
        ++l->count;
        return true;
    }

    // The part of the convex polygon on the side a >= 0 of the plane through `origin` with `normal` and `offset` (clip_bin); a polygon
    // gains at most one vertex.
    template <class In, class Out>
    BCU_FN int clip_polygon(In vertices, int count, float3 origin, float3 normal, float offset, Out out) {
        int n = 0;
        for (int i = 0; i < count; ++i) {
            const float3 p = vertices[i], q = vertices[(i + 1) % count];
            const float a = dot(p - origin, normal) + offset, b = dot(q - origin, normal) + offset;
            if (a >= 0.0f) {
                out[n++] = p;
            }
            if ((a < 0.0f && b > 0.0f) || (a > 0.0f && b < 0.0f)) {
                out[n++] = p + (a / (a - b)) * (q - p);
            }
        }
        return n;
    }

    // A support triangle the bin's shadow can reach: its corners, the slack of its plane and the four half-spaces of its cone from x
    // (lit_pieces: plane, then the three sides).
    struct Reaching {
        float3 t[3];
        float slack;
        float3 planes[4];
    };

    // The bounds of conv(x, bin) the support is tested against.
    BCU_FN void reach_bounds(const float3* bin, float3 x, float3* lo, float3* hi) {
        *lo = x;
        *hi = x;
        for (int i = 0; i < 3; ++i) {
            *lo = lower(*lo, bin[i]);
            *hi = upper(*hi, bin[i]);
        }
    }

    // The support triangles that survived a warp's joint filter (filter_support), in the support's order, and where the filter stopped: a lane goes through the list
    // and then, from `resume`, through the rest of the support as it always did. A lane with no list takes the whole support.
    struct Candidates {
        const int* list;
        int count, at, resume;
    };

    // Whether the support triangle `index` can matter to the bin seen from x (the gap, the plane and the cone tests of lit_pieces): true with it in *out. `count`: as next_reaching.
    BCU_FN bool triangle_reaches(const SceneView& s, const float3* bin, float3 x, float3 lo, float3 hi, int index, Reaching* out, int* count, bool clipping = false) {
        const float round = s.gather_in_face;
        const float* tp = s.light_support + 9 * index;
        walk_add(WC_CLIP_TESTED, clipping ? 1 : 0);
        if (count) {
            ++count[0];
        }
        const float3 t[3] = {make3(tp[0], tp[1], tp[2]), make3(tp[3], tp[4], tp[5]), make3(tp[6], tp[7], tp[8])};
        bool gap = false;
        for (int j = 0; j < 3 && !gap; ++j) {
            const float a = component(t[0], j), b = component(t[1], j), c = component(t[2], j);
            const float l = component(lo, j), h = component(hi, j);
            gap = (a < l && b < l && c < l) || (a > h && b > h && c > h);
        }
        if (gap) {
            return false;
        }
        const float3 n = cross(t[1] - t[0], t[2] - t[0]);
        const float h = dot(n, t[0] - x);
        const float slack = round * length(n) * (length(t[0] - x) + length(t[1] - t[0]) + length(t[2] - t[0]));
        if (fabsf(h) <= slack) {
            return false;
        }
        const float sign = h > 0.0f ? 1.0f : -1.0f;
        out->planes[0] = sign * n;
        out->planes[1] = sign * cross(t[0] - x, t[1] - x);
        out->planes[2] = sign * cross(t[1] - x, t[2] - x);
        out->planes[3] = sign * cross(t[2] - x, t[0] - x);
        bool outside = false;
        for (int i = 0; i < 4 && !outside; ++i) {
            const float3 origin = i == 0 ? t[0] : x;
            const float limit = i == 0 ? slack : 0.0f;
            bool any = false;
            for (int j = 0; j < 3; ++j) {
                any = any || dot(bin[j] - origin, out->planes[i]) > limit;
            }
            outside = !any;
        }
        if (outside) {
            return false;
        }
        out->t[0] = t[0];
        out->t[1] = t[1];
        out->t[2] = t[2];
        out->slack = slack;
        return true;
    }

    // The next support triangle that can matter from index `*next` on (boxes first, then the gap, the plane and the cone tests of
    // lit_pieces): true with it in *out and *next past it, false when the support is used up. `count`: the work (see lit_pieces); null: not counted.
    // `cand` (or null): the survivors of the warp's joint filter, taken first; a triangle outside the joint bounds is outside the lane's, so the same triangles are found.
    BCU_FN bool next_reaching(const SceneView& s, const float3* bin, float3 x, float3 lo, float3 hi, int* next, Reaching* out, int* count, Candidates* cand = nullptr, bool clipping = false) {
        const int support = s.support_triangles;
        for (;;) {
            if (cand != nullptr && cand->at < cand->count) {
                if (triangle_reaches(s, bin, x, lo, hi, cand->list[cand->at++], out, count, clipping)) {
                    return true;
                }
                continue;
            }
            if (cand != nullptr && *next < cand->resume) {
                *next = cand->resume;
            }
            break;
        }
        while (*next < support) {
            if (s.support_boxes > 0 && *next % SUPPORT_RUN == 0) {
                const float* box = s.light_boxes + 6 * (*next / SUPPORT_RUN);
                if (count) {
                    ++count[2];
                }
                if (box[3] < lo.x || box[0] > hi.x || box[4] < lo.y || box[1] > hi.y || box[5] < lo.z || box[2] > hi.z) {
                    const int skip = min(SUPPORT_RUN, support - *next);
                    walk_add(WC_CLIP_BOX_SKIPPED, clipping ? skip : 0);
                    if (count) {
                        count[3] += skip;
                    }
                    *next += skip;
                    continue;
                }
            }
            if (triangle_reaches(s, bin, x, lo, hi, (*next)++, out, count, clipping)) {
                return true;
            }
        }
        return false;
    }

#ifdef __CUDACC__
    // The joint filter of a warp (all 32 lanes call it): the support triangles whose box and own bounds meet the joint bounds of the lanes' conv(x, bin) (`active` lanes only; lo, hi
    // theirs), 32 at a time a lane each, their indices in `list` (SURVIVORS places) in the support's order. The lanes then make the exact tests on these alone. Where the list is full
    // the filter stops before that chunk (`resume`): the lanes go on with the rest of the support as they always did. *tally (or null): calls, support, survivors, stops.
    constexpr int SURVIVORS = 256;
    __device__ __forceinline__ Candidates filter_support(const SceneView& s, bool active, float3 lo, float3 hi, int* list, int* tally) {
        const unsigned all = 0xffffffffu;
        float3 jlo = active ? lo : make3(INF, INF, INF), jhi = active ? hi : make3(-INF, -INF, -INF);
        for (int o = 16; o > 0; o >>= 1) {
            jlo = lower(jlo, make3(__shfl_xor_sync(all, jlo.x, o), __shfl_xor_sync(all, jlo.y, o), __shfl_xor_sync(all, jlo.z, o)));
            jhi = upper(jhi, make3(__shfl_xor_sync(all, jhi.x, o), __shfl_xor_sync(all, jhi.y, o), __shfl_xor_sync(all, jhi.z, o)));
        }
        const int support = s.support_triangles, lane = static_cast<int>(threadIdx.x & 31u);
        int count = 0, resume = support;
        for (int base = 0; base < support; base += 32) {
            const int i = base + lane;
            bool keep = i < support;
            if (keep && s.support_boxes > 0) {
                const float* box = s.light_boxes + 6 * (i / SUPPORT_RUN);
                keep = !(box[3] < jlo.x || box[0] > jhi.x || box[4] < jlo.y || box[1] > jhi.y || box[5] < jlo.z || box[2] > jhi.z);
            }
            if (keep) {
                const float* tp = s.light_support + 9 * i;
                for (int j = 0; j < 3 && keep; ++j) {
                    const float a = tp[j], b = tp[3 + j], c = tp[6 + j];
                    const float l = component(jlo, j), h = component(jhi, j);
                    keep = !((a < l && b < l && c < l) || (a > h && b > h && c > h));
                }
            }
            const unsigned mask = __ballot_sync(all, keep);
            const int n = __popc(mask);
            if (count + n > SURVIVORS) {
                resume = base;
                break;
            }
            if (keep) {
                list[count + __popc(mask & ((1u << lane) - 1u))] = i;
            }
            count += n;
        }
        __syncwarp();
        if (tally != nullptr && lane == 0) {
            atomicAdd(tally, 1);
            atomicAdd(tally + 1, support);
            atomicAdd(tally + 2, count);
            atomicAdd(tally + 3, resume < support ? 1 : 0);
        }
        return Candidates{list, count, 0, resume};
    }
#endif

    // The bin minus the union of the opaque support's shadows (lit_pieces): false (LIT_REJECTED) where the certificate is not complete.
    // `count` (4 ints) takes the work: support triangles looked at, edges clipped, boxes tested, triangles skipped by boxes.
    BCU_FN LitResult lit_pieces(const SceneView& s, const float3* bin, float3 x, int budget, PolyList* pieces, PolyList* scratch, CutArrays* cut, int* count, Candidates* cand = nullptr) {
        poly_clear(pieces);
        if (s.support_triangles > budget) {
            return LIT_REJECTED;
        }
        long long vertices = 3LL * budget;
        float3 lo, hi;
        reach_bounds(bin, x, &lo, &hi);
        // The two lists' headers and the cut's arrays are kept here, by value (in registers), and the two lists take turns by two calls of the same step, not by a pointer that
        // is swapped; `pieces` and `scratch` get their counts back where the cut ends.
        PolyList a = *pieces, b = *scratch;
        const CutArrays cuts = *cut;
        poly_push(&a, bin, 3);
        int next = 0;
        Reaching r;
        walk_add(WC_CLIP_PAIRS, 1);
        walk_add(WC_CLIP_OFFERED, s.support_triangles);
        if (cand != nullptr) {
            walk_add(WC_CLIP_FILTERED, cand->count);
            walk_add(WC_CLIP_FILTER_PAIRS, 1);
        }
        // The pieces of `live` cut by the triangle in `r`, into `remaining`. The piece is read where it lies in the live list; only the part a cut leaves (the inside) is
        // written, into one of two arrays that take turns.
        const auto step = [&](const PolyList& live, PolyList& remaining) -> LitResult {
            walk_add(WC_CLIP_REACHING, 1);
            walk_add(WC_CLIP_PIECE_VISITS, live.count);
            bool cut_here = false;
            const float3* t = r.t;
            const float3* planes = r.planes;
            poly_clear(&remaining);
            for (int pi = 0; pi < live.count; ++pi) {
                VertView piece = live.v + live.first[pi];
                int turn = 0;
                int size = poly_size(live, pi);
                if (size > LIT_POLY_MAX) {
                    walk_add(WC_OVF_LIT_SIZE, 1);
                    return LIT_OVERFLOW;
                }
                if (size > vertices) {
                    return LIT_REJECTED;
                }
                vertices -= size;
                bool apart = false;
#pragma unroll
                for (int i = 1; i < 4; ++i) {
                    if (apart) {
                        break;
                    }
                    bool all = true;
                    for (int j = 0; j < size; ++j) {
                        all = all && dot(piece[j] - x, planes[i]) < 0.0f;
                    }
                    apart = all;
                }
                if (apart) {
                    if (!poly_push(&remaining, piece, size)) {
                        walk_add(WC_OVF_LIT_LIST_LIVE, 1);
                        return LIT_OVERFLOW;
                    }
                    if (remaining.count > budget) {
                        return LIT_REJECTED;
                    }
                    continue;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (size < 3) {
                        break;
                    }
                    const float3 origin = i == 0 ? t[0] : x;
                    bool negative = false, positive = false;
                    for (int j = 0; j < size; ++j) {
                        const float d = dot(piece[j] - origin, planes[i]);
                        negative = negative || d < 0.0f;
                        positive = positive || d > 0.0f;
                    }
                    if (!positive) {
                        if (!poly_push(&remaining, piece, size)) {
                            return LIT_OVERFLOW;
                        }
                        if (remaining.count > budget) {
                            return LIT_REJECTED;
                        }
                        break;
                    }
                    if (!negative) {
                        continue;
                    }
                    count[1] += 2 * size;
                    if (!cut_here) {
                        cut_here = true;
                        walk_add(WC_CLIP_CUTTING, 1);
                    }
                    const VertView inside = turn == 0 ? cuts.piece : cuts.inside;
                    if (size + 1 > LIT_POLY_MAX) {
                        walk_add(WC_OVF_LIT_SIZE, 1);
                        return LIT_OVERFLOW;
                    }
                    const int lit_n = clip_polygon(piece, size, origin, -1.0f * planes[i], 0.0f, cuts.lit);
                    const int inside_n = clip_polygon(piece, size, origin, planes[i], 0.0f, inside);
                    if (lit_n >= 3) {
                        if (!poly_push(&remaining, cuts.lit, lit_n)) {
                            walk_add(WC_OVF_LIT_LIST_CUT, 1);
                            return LIT_OVERFLOW;
                        }
                        if (remaining.count > budget) {
                            return LIT_REJECTED;
                        }
                    }
                    size = inside_n;
                    piece = inside;
                    turn ^= 1;
                }
            }
            return LIT_OK;
        };
        bool in_a = true;  // (the live list is a)
        for (;;) {
            if (!(a.count > 0 && next_reaching(s, bin, x, lo, hi, &next, &r, count, cand, true))) {
                break;
            }
            const LitResult first = step(a, b);
            if (first != LIT_OK) {
                pieces->count = a.count;
                scratch->count = b.count;
                return first;
            }
            in_a = false;
            if (!(b.count > 0 && next_reaching(s, bin, x, lo, hi, &next, &r, count, cand, true))) {
                break;
            }
            const LitResult second = step(b, a);
            if (second != LIT_OK) {
                pieces->count = a.count;
                scratch->count = b.count;
                return second;
            }
            in_a = true;
        }
        pieces->count = a.count;
        scratch->count = b.count;
        if (!in_a) {
            poly_clear(pieces);
            for (int i = 0; i < b.count; ++i) {
                if (!poly_push(pieces, b.v + b.first[i], poly_size(b, i))) {
                    return LIT_OVERFLOW;
                }
            }
        }
        return LIT_OK;
    }

    // The first solid-angle moment of the triangle `visible` (corners 3) on the side `normal` of the tangent plane through x (bin_moment).
    BCU_FN float3 bin_moment(const float3* visible, float3 x, float3 normal) {
        float3 relative[3], poly[5];
        for (int i = 0; i < 3; ++i) {
            relative[i] = visible[i] - x;
        }
        const int n = clip_polygon(relative, 3, make3(0.0f, 0.0f, 0.0f), normal, 0.0f, poly);
        if (n < 3) {
            return make3(0.0f, 0.0f, 0.0f);
        }
        float3 m = make3(0.0f, 0.0f, 0.0f);
        for (int i = 0; i < n; ++i) {
            const float3 p = poly[i], q = poly[(i + 1) % n];
            const float3 axis = cross(p, q);
            const float size = length(axis);
            if (size > 0.0f) {
                m = m + (0.5f * atan2f(size, dot(p, q)) / size) * axis;
            }
        }
        return dot(m, poly[0]) < 0.0f ? -1.0f * m : m;
    }

    // A rounded zero is not a half-space certificate: strict separation at all vertices (wholly_positive).
    BCU_FN bool wholly_positive(const float3* v, float3 x, float3 axis) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float scale = (length(v[i]) + length(x)) * length(axis);
            if (!(dot(axis, v[i] - x) > 32.0f * FLT_EPSILON * scale && scale >= FLT_MIN)) {
                return false;
            }
        }
        return true;
    }

    // Whether the excluded ball b (centre, radius) is apart from conv(x, bin) on a strict separating axis (LightMaps::separated, one bound).
    BCU_FN bool ball_apart(const SceneView& s, const float* ball, const float3* bin, float3 x) {
        const float3 c = make3(ball[0], ball[1], ball[2]);
        const float scale = ball[3] + fmaxf(fmaxf(length(c - x), length(c - bin[0])), fmaxf(length(c - bin[1]), length(c - bin[2])));
        const float radius = ball[3] + s.gather_in_face * scale;
        const auto apart = [&](float3 axis) {
            const float axis2 = dot(axis, axis);
            if (!is_normal(axis2)) {
                return false;
            }
            const float r = radius * sqrtf(axis2);
            if (!is_normal(r)) {
                return false;
            }
            if (dot(x - c, axis) < 0.0f) {
                axis = -1.0f * axis;
            }
            return dot(x - c, axis) > r && dot(bin[0] - c, axis) > r && dot(bin[1] - c, axis) > r && dot(bin[2] - c, axis) > r;
        };
        bool ok = apart(x - c) || apart(cross(bin[1] - bin[0], bin[2] - bin[0]));
        for (int j = 0; j < 3 && !ok; ++j) {
            const float3 edge = bin[j] - x;
            ok = apart(cross(edge, bin[(j + 1) % 3] - x)) || apart(cross(edge, cross(c - x, edge)));
        }
        return ok;
    }

    // The bin (or all of its pieces) apart from every excluded ball: LightMaps::separated.
    BCU_FN bool separated(const SceneView& s, const float3* bin, float3 x) {
        for (int b = 0; b < s.excluded_bounds; ++b) {
            if (!ball_apart(s, s.light_excluded + 4 * b, bin, x)) {
                return false;
            }
        }
        return true;
    }

    // The base of the area draw of a triangle seen from the origin of its corners (AreaBase): up to 3 pieces in reciprocal-distance
    // barycentrics. count 0: the triangle's own uniform draw.
    struct AreaBase {
        struct Piece {
            float3 direction[3];
            float3 inverse;
            float mass;
        };
        Piece pieces[3];
        int count;
        float total;
    };

    // The piece `piece` of the base (a member of base->pieces named by the caller, so that no array is indexed by a variable: the pieces stay in registers).
    BCU_FN bool area_add(AreaBase* base, AreaBase::Piece& piece, float3 p, float3 q, float3 r, float fraction) {
        const float3 distances = make3(length(p), length(q), length(r));
        if (!(distances.x > 0.0f && distances.y > 0.0f && distances.z > 0.0f)) {
            return false;
        }
        const float3 inv = make3(1.0f / distances.x, 1.0f / distances.y, 1.0f / distances.z);
        const float lo = fminf(fminf(inv.x, inv.y), inv.z), hi = fmaxf(fmaxf(inv.x, inv.y), inv.z);
        if (!(is_normal(lo * lo * lo) && is_normal(hi * hi * hi))) {
            return false;
        }
        const float mass = fraction * inv.x * inv.y * inv.z;
        base->total += mass;
        ++base->count;
        piece.direction[0] = inv.x * p;
        piece.direction[1] = inv.y * q;
        piece.direction[2] = inv.z * r;
        piece.inverse = inv;
        piece.mass = mass;
        return is_normal(mass) && isfinite(base->total);
    }

    // The corner i of the triangle v by selection (the index is not a constant), for the same reason.
    BCU_FN float3 corner_of(const float3* v, int i) { return i == 0 ? v[0] : (i == 1 ? v[1] : v[2]); }

    BCU_FN AreaBase area_base(const float3* v) {
        AreaBase base{};
        base.count = 0;
        base.total = 0.0f;
        float low = 0.0f;
        int a = 0, b = 1;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            const float product = length(v[i]) * length(v[j]);
            if (!(product > 0.0f)) {
                return AreaBase{};
            }
            const float cosine = dot(v[i], v[j]) / product;
            if (cosine < low) {
                low = cosine;
                a = i;
                b = j;
            }
        }
        const int c = 3 - a - b;
        if (low < 0.0f) {
            const float3 axis = corner_of(v, b) - corner_of(v, a);
            if (dot(axis, corner_of(v, c)) < 0.0f) {
                const int t = a;
                a = b;
                b = t;
            }
            const float3 va = corner_of(v, a), vb = corner_of(v, b), vc = corner_of(v, c);
            const float x = dot(axis, va), y = dot(axis, vb), z = dot(axis, vc);
            const float u = x / (x - y), w = x / (x - z);
            if (!(u > 0.0f && u < 1.0f && w > 0.0f && (w < 1.0f || z == 0.0f))) {
                return AreaBase{};
            }
            const float3 p = (1.0f - u) * va + u * vb, q = (1.0f - w) * va + w * vc;
            if (!area_add(&base, base.pieces[0], va, p, q, u * w) || !area_add(&base, base.pieces[1], p, vb, vc, 1.0f - u) ||
                (w < 1.0f && !area_add(&base, base.pieces[2], p, vc, q, u * (1.0f - w)))) {
                return AreaBase{};
            }
        } else if (!area_add(&base, base.pieces[0], corner_of(v, a), corner_of(v, b), corner_of(v, c), 1.0f)) {
            return AreaBase{};
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (j < base.count && base.pieces[j].mass / base.total < FLT_EPSILON) {
                return AreaBase{};
            }
        }
        return base;
    }

    struct AreaPoint {
        float3 delta;
        float relative_pdf;  // area density times the triangle's area
    };

    BCU_FN AreaPoint area_point(const float3* v, const AreaBase& base, float pick, float u, float t) {
        const float r = sqrtf(u);
        const float3 b = make3(1.0f - r, r * (1.0f - t), r * t);
        if (!base.count) {
            return AreaPoint{b.x * v[0] + b.y * v[1] + b.z * v[2], 1.0f};
        }
        pick *= base.total;
        // (the piece the pick falls in, by comparisons of the pieces in order: the same as walking the list)
        int j = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (j == i && i + 1 < base.count && pick >= base.pieces[i].mass) {
                pick -= base.pieces[i].mass;
                j = i + 1;
            }
        }
        // (the piece's fields by selection on the values: a reference to a member chosen at run time would put the base in memory)
        const auto of = [&](auto field) { return j == 0 ? field(base.pieces[0]) : (j == 1 ? field(base.pieces[1]) : field(base.pieces[2])); };
        const float3 z = b.x * of([](const AreaBase::Piece& q) { return q.direction[0]; }) + b.y * of([](const AreaBase::Piece& q) { return q.direction[1]; }) +
                         b.z * of([](const AreaBase::Piece& q) { return q.direction[2]; });
        const float d = dot(b, of([](const AreaBase::Piece& q) { return q.inverse; }));
        return AreaPoint{(1.0f / d) * z, d * d * d / base.total};
    }

}  // namespace bcu
