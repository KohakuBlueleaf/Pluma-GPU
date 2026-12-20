// The direct term of the light maps at one event (backend/read/lights.cpp LightMaps::direct), cut by (mapped cell, pencil) pair: the
// cheap rejection (pair_class), then one function a kind of work (the moments of a pair's pieces). The geometric part of the finite emitter bins is here: the bin minus the opaque support (lit_pieces), the moments of its pieces
// on both sides of the event's tangent plane, the kernel toward them and the area draw of what has no moment. What needs the maps'
// look-ups or a line is reported as pending, never approximated (docs/design.md 5).
#pragma once
#include "src/read/physics/event.cuh"
#include "src/read/physics/lobes.cuh"
#include "src/read/physics/lit.cuh"
#include "src/read/physics/projected.cuh"

namespace bcu {

    // The kind of kernel an event has toward a direction (surface_kernel): a Lambert surface's cosine law of its base colour, the
    // metallic-roughness law's diffuse base (plus its reflections where the lobe is wide), or none (a mirror, a glass, a frosted glass).
    enum DirectKind : int { DK_LAMBERT = 0, DK_ROUGH = 1, DK_ZERO = 2 };

    // An event of the direct stage: the surface (cell frame), its kernel and the weight the direct term is taken with.
    struct DirectEvent {
        MetSurface m;
        const RoughPrepared* law;  // the rough law prepared for the event (read for a rough kind only; always a place that exists)
        Placement place;  // the event's cell
        int cell;         // its number
        float3 xw;        // the event's world point
        float3 weight;
        std::uint64_t key, stream, sample;  // the event's key, its pixel's stream and the repetition
        int kind;
        bool certified;  // a certified diffuse surface point (Abilities::diffuse_point): one opaque Lambert surface with its patch
        WideSet wide;  // the lines whose kernel is the event's (lobes.cuh wide_set of the lines the directional stage found narrow or branch)
    };

    // The kernel of an event whose only wide line is the Lambert base (one opaque Lambert surface with no coat): the cosine law of its base colour. What a
    // term toward a point or a direction then needs of the event is its colour and two normals in the world.
    struct LambertEvent {
        float3 law_normal, side_normal, base;
        float cover;
        bool shaded;
    };

    BCU_FN LambertEvent lambert_event(const DirectEvent& e) {
        LambertEvent l;
        l.law_normal = to_world_direction(e.place, e.m.law.m);
        l.side_normal = to_world_direction(e.place, e.m.side.m);
        l.base = e.m.base;
        l.cover = e.m.cover;
        l.shaded = e.m.shaded;
        return l;
    }

    // The kernel of a Lambert event toward the unit world direction d (field_kernel: the cosine over pi of the base colour, the coverage on it; the direction
    // dropped by the shading rule gives none).
    BCU_FN float3 lambert_kernel(const LambertEvent& l, float3 d) {
        const float cosine = dot(d, l.law_normal);
        float3 value = make3(0.0f, 0.0f, 0.0f);
        if (cosine > 0.0f && !(l.shaded && !(dot(d, l.side_normal) > 0.0f))) {
            value = l.cover * ((cosine / PI) * l.base);
        }
        return value;
    }

    // What the direct stage's work of a lamp's pair needs of a Lambert event, as one small record (its point, weight, key and the certified flag with the kernel's
    // colour and normals): the fields have the DirectEvent's names, so the pair's functions (templates on the event's type) read either.
    struct LambertView {
        float3 xw, weight;
        std::uint64_t key;
        bool certified;
        LambertEvent l;
    };

    // The few things the pair's functions ask of an event, for each of its two forms: the event's side normal and law normal in the world, its base colour, and
    // its kernel toward a world direction or a world point.
    BCU_FN float3 event_horizon(const LambertView& e) { return e.l.side_normal; }
    BCU_FN float3 event_normal(const LambertView& e) { return e.l.law_normal; }
    BCU_FN float3 event_base(const LambertView& e) { return e.l.base; }
    BCU_FN float3 kernel_toward_direction(const SceneView&, const LambertView& e, float3 d) { return lambert_kernel(e.l, d); }
    BCU_FN float3 kernel_toward_point(const SceneView&, const LambertView& e, float3 y) { return lambert_kernel(e.l, normalize(y - e.xw)); }

    // The value of E.rays.kernel toward the unit direction w of the cell's frame (surface_kernel, wide_response).
    BCU_FN float3 event_kernel(const SceneView& s, const DirectEvent& e, float3 w) {
        if (e.kind == DK_ZERO) {
            return make3(0.0f, 0.0f, 0.0f);
        }
        return wide_kernel(s, e.m, *e.law, e.wide, w).value;  // (the law is read only where the law is a rough surface's: a rough kind)
    }

    // The kernel toward a world direction / a world point.
    BCU_FN float3 kernel_toward_direction(const SceneView& s, const DirectEvent& e, float3 d) {
        return event_kernel(s, e, to_local_direction(e.place, d));
    }

    BCU_FN float3 kernel_toward_point(const SceneView& s, const DirectEvent& e, float3 y) {
        return event_kernel(s, e, normalize(to_local(e.place, y) - e.m.point));
    }

    BCU_FN float3 event_horizon(const DirectEvent& e) { return to_world_direction(e.place, e.m.side.m); }
    BCU_FN float3 event_normal(const DirectEvent& e) { return to_world_direction(e.place, e.m.law.m); }
    BCU_FN float3 event_base(const DirectEvent& e) { return e.m.base; }

    BCU_FN bool all_dark(float3 c) { return c.x <= 0.0f && c.y <= 0.0f && c.z <= 0.0f; }

    // What became of a pair: its value is in the sum, it needs a look-up or a line, or the device's capacity does not hold it.
    enum PairStatus : int {
        PAIR_DONE = 0,
        PAIR_PENDING = 1,   // needs the patch's states or the map's look-up (not read yet)
        PAIR_OVERFLOW = 2,  // not read (counted)
        PAIR_TAIL = 3,      // a pencil pair whose ramp needs the receiver's own shadows (value.x: the map's answer), done where the room is
        PAIR_WALK = 4       // a pencil pair whose ramp is a walk of the map's levels, made by a kernel of its own
    };

    // The pencil's fields (pencil.i / pencil.f).
    struct PencilRow {
        int shape, law_is_spot;
        float3 origin, axis, strength, centre;
        float radius, law_inner, law_outer, width, spacing;
    };

    BCU_FN PencilRow load_pencil(const SceneView& s, int row) {
        const int* pi = s.pencil_i + 3 * row;
        const float* pf = s.pencil_f + 21 * row;
        PencilRow p;
        p.shape = pi[0];
        p.law_is_spot = pi[2];
        p.origin = make3(pf[0], pf[1], pf[2]);
        p.axis = make3(pf[3], pf[4], pf[5]);
        p.strength = make3(pf[7], pf[8], pf[9]);
        p.centre = make3(pf[10], pf[11], pf[12]);
        p.radius = pf[13];
        p.width = pf[17];
        p.spacing = pf[18];
        p.law_inner = pf[19];
        p.law_outer = pf[20];
        return p;
    }

    // spot_attenuation of a cone's angular law at the cosine to its axis (frontend/empty/items.cpp).
    BCU_FN float spot_attenuation(const PencilRow& p, float cosine) {
        const float inner = cos_of(p.law_inner), outer = cos_of(p.law_outer);
        if (cosine >= inner) {
            return 1.0f;
        }
        if (!(cosine > outer)) {
            return 0.0f;
        }
        const float t = (cosine - outer) / (inner - outer);
        return t * t;
    }

    // The map (s, k)'s row in lmap.i, -1 where the pair has none.
    BCU_FN int map_row(const SceneView& s, int cell, int k) {
        for (int r = s.lmap_i_first[cell]; r < s.lmap_i_first[cell + 1]; ++r) {
            if (s.lmap_i[4 * r] == k) {
                return r;
            }
        }
        return -1;
    }

    // The pairs of a scene: the pencils of the mapped cells in the order the direct term visits them (light.mapped_cells). Pair t is the
    // pencil *k of the cell returned.
    BCU_FN int pair_cell(const SceneView& s, int t, int* k) {
        for (int c = 0; c < s.light_mapped_count; ++c) {
            const int cell = s.light_mapped_cells[c];
            const int n = s.pencil_i_first[cell + 1] - s.pencil_i_first[cell];
            if (t < n) {
                *k = t;
                return cell;
            }
            t -= n;
        }
        *k = -1;
        return -1;
    }

    // What one pair is, seen from the event's point: the pencil and the bin of the lamp, and the radiance it sends there.
    struct PairGeometry {
        PencilRow sp;
        float3 bin[3];
        float3 radiance, axis;  // axis: the pencil's, in the world
        bool finite, dark;
    };

    // The statistics a pair counts (the CPU's twelve, see pair_class and pair_pieces): the caller's array of them.
    constexpr int PAIR_WORK = 12;

    // The kinds of work a pair needs (pair_class).
    enum PairClass : int {
        PC_SKIP = 0,         // nothing to add (the pencil is dark there, or the event has no kernel)
        PC_UNREAD = 1,       // something the device does not read (counted, never approximated)
        PC_PENCIL = 2,       // a parallel pencil or a cone: the patch's states and the map's look-up (not read yet)
        PC_UNCERTIFIED = 3,  // a finite bin whose support certificate is rejected for every point: the plain area draw with a line
        PC_WHOLE = 4,        // a finite bin nothing of the support reaches: the moment of the whole bin
        PC_CLIP = 5,         // a finite bin to be clipped by the support triangles that reach it
        PC_UNAPART = 6       // a finite bin nothing reaches, but a ball of the excluded cell is not apart from it: unresolved with its piece
    };

    // Whether the pencil k of the cell is a finite bin (a shaped hemisphere): the pairs of a bin are clipped or whole, never pencil pairs. A function of the scene alone.
    BCU_FN bool pencil_is_finite(const SceneView& s, int cell, int k, const PencilRow& sp) {
        return s.bin_i[5 * (s.bin_i_first[cell] + k) + 4] != 0 && sp.shape == 3;
    }

    BCU_FN PairGeometry pair_geometry(const SceneView& s, float3 xw, int cell, int k, PairClass* klass) {
        PairGeometry g;
        *klass = PC_SKIP;
        g.sp = load_pencil(s, s.pencil_i_first[cell] + k);
        const int brow = s.bin_i_first[cell] + k;
        for (int j = 0; j < 3; ++j) {
            const float* v = s.bin_f + 9 * brow + 3 * j;
            g.bin[j] = make3(v[0], v[1], v[2]);
        }
        const bool hemisphere = g.sp.shape == 3;
        g.finite = pencil_is_finite(s, cell, k, g.sp);
        // edge_ramp (light.i) is 1: the host refuses the other, so every finite bin is `recover`.
        if (hemisphere && g.sp.law_is_spot) {
            *klass = PC_UNREAD;
            return g;
        }
        const Placement S = load_placement(s, cell);
        const float3 xl = to_local(S, xw);
        g.radiance = make3(0.0f, 0.0f, 0.0f);
        if (g.sp.shape == 2) {
            g.radiance = g.sp.strength;
        } else {
            const float3 d = g.sp.origin - xl;
            const float r2 = dot(d, d);
            if (!(r2 > 0.0f) && !g.finite) {
                return g;
            }
            float law = 1.0f;
            if (g.sp.shape == 1 && g.sp.law_is_spot) {
                law = spot_attenuation(g.sp, dot(g.sp.axis, (-1.0f / sqrtf(r2)) * d));
            } else if (hemisphere && r2 > 0.0f) {
                const float cosine = dot(g.sp.axis, (-1.0f / sqrtf(r2)) * d);
                law = cosine > 0.0f ? cosine : 0.0f;
            }
            g.radiance = r2 > 0.0f ? (law / r2) * g.sp.strength : make3(0.0f, 0.0f, 0.0f);
        }
        g.dark = all_dark(g.radiance);
        g.axis = to_world_direction(S, g.sp.axis);
        if (g.dark && (!g.finite || wholly_positive(g.bin, xw, g.axis))) {
            return g;
        }
        *klass = g.finite ? PC_CLIP : PC_PENCIL;
        return g;
    }

    // Whether a finite bin's support certificate can hold at all (the part of the CPU's `clipped` that does not depend on the point):
    // complete support and few enough triangles for the map's lattice. *budget: the lattice's cells.
    BCU_FN bool support_certified(const SceneView& s, int cell, int k, int* budget) {
        const int mrow = map_row(s, cell, k);
        if (mrow < 0) {
            *budget = 0;
            return false;
        }
        const int view0 = s.lview_f_first[mrow];
        *budget = s.lview_i[5 * view0 + 1] * s.lview_i[5 * view0 + 2];
        return s.light_i[2] != 0 && s.support_triangles + s.excluded_bounds <= *budget;
    }

    // The cheap part of a pair (the first kernel): its class, up to the scan of the support. PC_CLIP here means "the support must be scanned" (pair_class_scan decides it).
    BCU_FN PairClass pair_class_first(const SceneView& s, float3 xw, int cell, int k, PairGeometry* g, int* count) {
        PairClass klass;
        *g = pair_geometry(s, xw, cell, k, &klass);
        if (klass != PC_CLIP) {
            return klass;
        }
        int budget;
        if (!support_certified(s, cell, k, &budget)) {
            if (count) {
                count[4] += 1;
            }
            return PC_UNCERTIFIED;
        }
        return PC_CLIP;
    }

    // The scan: a finite bin is WHOLE where no support triangle reaches it (the scan of lit_pieces finds none: the bin is its own piece), else CLIP. `count` (12 ints of the
    // caller, added to) takes the work the scan did where it is final (the whole bin), and the support requests. `cand`: the survivors of the warp's joint filter, or null.
    BCU_FN PairClass pair_class_scan(const SceneView& s, float3 xw, int cell, int k, const PairGeometry& g, int* count, Candidates* cand = nullptr) {
        float3 lo, hi;
        reach_bounds(g.bin, xw, &lo, &hi);
        int scan[4] = {};
        int next = 0;
        Reaching r;
        if (next_reaching(s, g.bin, xw, lo, hi, &next, &r, scan, cand)) {
            return PC_CLIP;
        }
        // The whole bin is its piece; a ball of the excluded cell that is not apart from it rejects the certificate.
        const bool apart = s.excluded_bounds == 0 || separated(s, g.bin, xw);
        if (count) {
            count[0] += scan[0];
            count[2] += scan[2];
            count[3] += scan[3];
            count[4] += 1;
            count[5] += apart ? 1 : 0;
        }
        return apart ? PC_WHOLE : PC_UNAPART;
    }

    BCU_FN PairClass pair_class(const SceneView& s, float3 xw, int cell, int k, PairGeometry* g, int* count) {
        const PairClass first = pair_class_first(s, xw, cell, k, g, count);
        return first == PC_CLIP ? pair_class_scan(s, xw, cell, k, *g, count) : first;
    }

    // The key of the draw j of a pair's area term (the key `dq`: the draws of a clipped bin, LightMaps::direct's `averaged`): the first with the event's key, each other with a key of its own.
    BCU_FN std::uint64_t query_key(std::uint64_t key, int j) { return j == 0 ? key : mix64(key ^ (0x445241570000ULL + static_cast<std::uint64_t>(j))); }

    // The pieces of a bin as a set of convex polygons (corners in v, polygon i from first[i] to first[i + 1]).
    struct PieceSet {
        VertView v;
        IntView first;
        int count;
    };

    // The part of a finite pair whose bin is certified (the pieces are given): the moments of the pieces on both sides of the event's
    // tangent plane, the kernel toward them, and the area pair for what has no moment. `value` is the pair's part of the direct term (weight
    // applied); `count` (12 ints of the caller, added to) takes the area draw's work. PAIR_OVERFLOW: a degenerate bin, not read.
    template <class Event>
    BCU_FN PairStatus pair_pieces(const SceneView& s, const Event& e, int cell, int k, const PairGeometry& g, PieceSet pieces,
                                  int* count, float3* value) {
        const int queries = s.direct_queries;
        *value = make3(0.0f, 0.0f, 0.0f);
        const float3 xw = e.xw;
        const float3* bin = g.bin;
        const float area = 0.5f * length(cross(bin[1] - bin[0], bin[2] - bin[0]));
        if (!(area > 0.0f)) {
            return PAIR_OVERFLOW;
        }
        float3 missing0 = make3(0.0f, 0.0f, 0.0f), missing1 = make3(0.0f, 0.0f, 0.0f);  // (what each side's moment did not give; named, not an array indexed by the side)
        bool needs_draw = false;
        float3 term = make3(0.0f, 0.0f, 0.0f);
        const float3 horizon = event_horizon(e);
        const int sides = length(horizon) > 0.0f ? 2 : 1;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            if (side >= sides) {
                break;
            }
            const float3 ns = side == 0 ? horizon : -1.0f * horizon;
            float3 m = make3(0.0f, 0.0f, 0.0f);
            for (int pi = 0; pi < pieces.count; ++pi) {
                const VertView poly = pieces.v + pieces.first[pi];
                for (int j = 2; j < pieces.first[pi + 1] - pieces.first[pi]; ++j) {
                    const float3 tri[3] = {poly[0], poly[j - 1], poly[j]};
                    m = m + bin_moment(tri, xw, ns);
                }
            }
            const float measure = length(m);
            float3 part = make3(0.0f, 0.0f, 0.0f);
            if (measure > 0.0f && !g.dark) {
                const float3 d = (1.0f / measure) * m;
                const float cosine = -dot(g.axis, d);
                if (cosine > 0.0f) {
                    const float3 scaled = (measure / area) * g.sp.strength;
                    const float3 kernel = kernel_toward_direction(s, e, d);
                    part = make3(scaled.x * kernel.x, scaled.y * kernel.y, scaled.z * kernel.z);
                    term = term + part;
                }
            }
            if (part.x != 0.0f && part.y != 0.0f && part.z != 0.0f) {
                continue;
            }
            if (sides == 2 && wholly_positive(bin, xw, -1.0f * ns)) {
                continue;
            }
            // The rho of the cell's kernel (ANALYTIC_KERNEL: none for a triangle cell): 1.
            const auto absent = [&](float p, float strength, float weight) { return (p == 0.0f && strength != 0.0f && weight != 0.0f) ? 1.0f : 0.0f; };
            const float3 lack = make3(absent(part.x, g.sp.strength.x, e.weight.x), absent(part.y, g.sp.strength.y, e.weight.y), absent(part.z, g.sp.strength.z, e.weight.z));
            (side == 0 ? missing0 : missing1) = lack;
            needs_draw = needs_draw || lack.x != 0.0f || lack.y != 0.0f || lack.z != 0.0f;
        }

        // The residual: one pair of area points over a fan triangle chosen by area, the unproven part's mask on the points that fall on
        // its side (sample, with no line: the pair is averaged).
        float3 residual = make3(0.0f, 0.0f, 0.0f);
        for (int query = 0; needs_draw && query < queries; ++query) {
            const std::uint64_t key = query_key(e.key, query);  // (the key dq: the draw is made `queries` times, each with a key of its own, and averaged)
            float3 residual_here = make3(0.0f, 0.0f, 0.0f);
            float3 selected[3] = {make3(0.0f, 0.0f, 0.0f), make3(0.0f, 0.0f, 0.0f), make3(0.0f, 0.0f, 0.0f)};
            float fan_area = 0.0f;
            std::uint64_t index = 0;
            for (int pi = 0; pi < pieces.count; ++pi) {
                const VertView poly = pieces.v + pieces.first[pi];
                for (int j = 2; j < pieces.first[pi + 1] - pieces.first[pi]; ++j) {
                    const float3 n = cross(poly[j - 1] - poly[0], poly[j] - poly[0]);
                    const float part = sqrtf(dot(n, n));
                    if (!(part > 0.0f)) {
                        continue;
                    }
                    fan_area += part;
                    if (keyed_uniform(key, cell, k, 0x5a45524f0000ULL + index++) * fan_area < part) {
                        selected[0] = poly[0];
                        selected[1] = poly[j - 1];
                        selected[2] = poly[j];
                    }
                }
            }
            if (fan_area > 0.0f) {
                if (count) {
                    count[6] += 1;
                    count[7] += 2;
                }
                const float3 bn = cross(bin[1] - bin[0], bin[2] - bin[0]);
                const float share = fan_area / sqrtf(dot(bn, bn));
                const float3 v[3] = {selected[0] - xw, selected[1] - xw, selected[2] - xw};
                const AreaBase base = area_base(v);
                constexpr std::uint64_t tag = 0x4152454100ULL;
                float3 values[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    values[i] = make3(0.0f, 0.0f, 0.0f);
                    const std::uint64_t at = tag + 3 * i;
                    const AreaPoint draw = area_point(v, base, keyed_uniform(key, cell, k, at), keyed_uniform(key, cell, k, at + 1),
                                                      keyed_uniform(key, cell, k, at + 2));
                    const float3 y = xw + draw.delta;
                    const float3 delta = y - xw;
                    const float r2 = dot(delta, delta);
                    if (!(r2 > 0.0f)) {
                        continue;
                    }
                    const float cosine = -dot(g.axis, (1.0f / sqrtf(r2)) * delta);
                    if (!(cosine > 0.0f)) {
                        continue;
                    }
                    const float3 mask = dot(horizon, delta) < 0.0f ? missing1 : missing0;
                    const float scale = share * cosine / r2 / draw.relative_pdf;
                    const float3 kernel = kernel_toward_point(s, e, y);
                    values[i] = make3(scale * (mask.x * g.sp.strength.x) * kernel.x, scale * (mask.y * g.sp.strength.y) * kernel.y,
                                      scale * (mask.z * g.sp.strength.z) * kernel.z);
                }
                residual_here = 0.5f * values[0] + 0.5f * values[1];
            }
            residual = residual + residual_here;
        }
        if (queries > 1) {
            residual = (1.0f / static_cast<float>(queries)) * residual;
        }
        const float3 total = all_dark(term) ? residual : term + residual;
        *value = make3(e.weight.x * total.x, e.weight.y * total.y, e.weight.z * total.z);
        return PAIR_DONE;
    }

    // A visibility line a pair asks for: the segment from the event's point to a point of the bin, and what it adds where it passes.
    struct LineRequest {
        float3 start, target, contribution;
    };

    // `sample` of LightMaps::direct: the pair of area points of the triangle v (corners relative to the event's point) with the keyed
    // uniforms of `seed`, the kernel of each and the pencil's law; `share` scales both. With a line asked (query) one of the two is chosen by a
    // probability proportional to |weight * value| and *line asks for its transmission; else the pair is averaged into *value (weight not applied).
    // Returns true where *line is to be traced. `count`: the proposals and, with a line, the line.
    template <class Event>
    BCU_FN bool area_sample(const SceneView& s, const Event& e, int cell, int k, const PairGeometry& g, const float3* v, float share,
                            std::uint64_t seed, bool query, int* count, float3* value, LineRequest* line) {
        const float3 xw = e.xw;
        const AreaBase base = area_base(v);
        constexpr std::uint64_t tag = 0x4152454100ULL;
        // The two draws (points and values), each its own variables: no array is indexed by the draw that is chosen.
        const auto draw_of = [&](int i, float3* point) {
            float3 value = make3(0.0f, 0.0f, 0.0f);
            const std::uint64_t at = tag + 3 * i;
            const AreaPoint draw = area_point(v, base, keyed_uniform(seed, cell, k, at), keyed_uniform(seed, cell, k, at + 1), keyed_uniform(seed, cell, k, at + 2));
            const float3 y = xw + draw.delta;
            *point = y;
            const float3 delta = y - xw;
            const float r2 = dot(delta, delta);
            if (r2 > 0.0f) {
                const float cosine = -dot(g.axis, (1.0f / sqrtf(r2)) * delta);
                if (cosine > 0.0f) {
                    const float scale = share * cosine / r2 / draw.relative_pdf;
                    const float3 kernel = kernel_toward_point(s, e, y);
                    value = make3(scale * g.sp.strength.x * kernel.x, scale * g.sp.strength.y * kernel.y, scale * g.sp.strength.z * kernel.z);
                }
            }
            return value;
        };
        float3 point0, point1;
        const float3 value0 = draw_of(0, &point0), value1 = draw_of(1, &point1);
        count[7] += 2;
        *value = make3(0.0f, 0.0f, 0.0f);
        if (!query) {
            *value = 0.5f * value0 + 0.5f * value1;
            return false;
        }
        // Conditional on the pair, probabilities proportional to |weight * value| minimise the second moment of the transmitted value.
        const auto score = [&](float3 value3) {
            const float3 z = make3(e.weight.x * value3.x, e.weight.y * value3.y, e.weight.z * value3.z);
            return sqrtf(dot(z, z));
        };
        const float first = score(value0), second = score(value1);
        if (first == 0.0f && second == 0.0f) {
            return false;
        }
        const int small = first < second ? 0 : 1;
        const float ratio = fminf(first, second) / fmaxf(first, second);
        // The key has a discrete uniform grid: the smaller probability is rounded up to whole grid points and used in the denominator.
        const float step = FLT_EPSILON / 2.0f;
        const float p = ceilf((ratio / (1.0f + ratio)) / step) * step;
        const int chosen = keyed_uniform(seed, cell, k, tag + 6) < p ? small : 1 - small;
        const float probability = chosen == small ? p : 1.0f - p;
        const float3 w = (0.5f / probability) * (chosen == 0 ? value0 : value1);
        line->start = xw;
        line->target = chosen == 0 ? point0 : point1;
        line->contribution = make3(e.weight.x * w.x, e.weight.y * w.y, e.weight.z * w.z);
        count[11] += 1;
        return true;
    }

    // What a pair of a finite bin with no certificate adds: its direct part (*value, weight applied) and a line to trace or none (*line).
    // PAIR_OVERFLOW: a list of the device is full (not read, counted).
    struct Unresolved {
        float3 value;
        LineRequest line;
        bool has_line;
    };

    // The plain area draw of a whole bin with a line (the end of the unresolved bin's cases; the bin of a pair with no certificate at all is this alone): the pair of
    // area points over the bin, one of them asked as a line. `count` takes the draw's work (not the pair itself).
    template <class Event>
    BCU_FN PairStatus plain_draw(const SceneView& s, const Event& e, int cell, int k, const PairGeometry& g, int* count, Unresolved* out, std::uint64_t key) {
        out->value = make3(0.0f, 0.0f, 0.0f);
        const float3 v[3] = {g.bin[0] - e.xw, g.bin[1] - e.xw, g.bin[2] - e.xw};
        float3 unused;
        out->has_line = area_sample(s, e, cell, k, g, v, 1.0f, key, true, count, &unused, &out->line);
        return PAIR_DONE;
    }

    // The unresolved bin (`recover && !resolved`): where the support was cleared (`clipped`, with `pieces`) and one cell is excluded, the Lambert
    // point's projected draw, else the split support; else the plain area sample of the whole bin with a line.
    template <class Event>
    BCU_FN PairStatus pair_unresolved(const SceneView& s, const Event& e, int cell, int k, const PairGeometry& g, PieceSet pieces,
                                      bool clipped, int budget, FanList* fans, int* count, Unresolved* out, std::uint64_t key, DrawCache* cache = nullptr) {
        out->value = make3(0.0f, 0.0f, 0.0f);
        out->has_line = false;
        const float3 xw = e.xw;
        count[6] += 1;
        const float3 v_world[3] = {g.bin[0], g.bin[1], g.bin[2]};
        if (clipped && s.excluded_bounds == 1) {
            if (e.certified && wholly_positive(v_world, xw, -1.0f * g.axis)) {
                const float3 n = event_normal(e);
                const float3 geometric = event_horizon(e);
                const float* ball = s.light_excluded;
                const float3 centre = make3(ball[0], ball[1], ball[2]);
                const float3 d = centre - xw;
                const float scale = fmaxf(fmaxf(length(d), length(g.bin[0] - xw)), fmaxf(length(g.bin[1] - xw), length(g.bin[2] - xw)));
                const float slack = s.gather_in_face * (scale + length(xw));
                const float3 face = cross(g.bin[1] - g.bin[0], g.bin[2] - g.bin[0]);
                const float full = length(face);
                const float span = fmaxf(fmaxf(length(g.bin[1] - g.bin[0]), length(g.bin[2] - g.bin[0])), length(g.bin[2] - g.bin[1]));
                const float precision = sqrtf(FLT_EPSILON);
                const bool stable = is_normal(dot(face, face)) && span > 0.0f && full / span > precision * fmaxf(scale, length(xw)) &&
                                    fabsf(dot(face, g.bin[0] - xw)) > full * slack;
                if (stable) {
                    float3 planes[8];
                    const int plane_count = cone_planes(d, ball[3], slack, g.axis, planes);
                    ProjectedDraw draw;
                    DrawResult r;
                    ProjectedDomain meta;
                    if (cache != nullptr && cache->proj_state != 0 && (cache->proj_state == 2 || cache->proj_resident)) {
                        // The domain of an earlier draw of this pair (its work counted again).
                        count[1] += cache->proj_clips;
                        meta = cache->meta;
                        r = cache->proj_state == 2 ? DRAW_NONE : DRAW_OK;
                        if (r == DRAW_OK) {
                            fans[0].count = cache->proj_count;
                            fans[0].area = cache->proj_area;
                        }
                    } else {
                        const int clips_before = count[1];
                        r = projected_domain(pieces.v, pieces.first, pieces.count, xw, n, geometric, g.axis, planes, plane_count, &fans[0], count, &meta);
                        if (cache != nullptr) {
                            cache->split_resident = false;  // (the lists' first holds the projected domain, or what a full list left)
                            cache->proj_clips = count[1] - clips_before;
                            cache->meta = meta;
                            cache->proj_state = r == DRAW_OK ? 1 : (r == DRAW_NONE ? 2 : 0);
                            cache->proj_resident = r == DRAW_OK;
                            cache->proj_count = fans[0].count;
                            cache->proj_area = fans[0].area;
                        }
                    }
                    if (r == DRAW_OK) {
                        r = projected_sample(&fans[0], meta, xw, n, geometric, g.axis, key, cell, k, budget, count, &draw);
                    }
                    if (r == DRAW_OVERFLOW) {
                        return PAIR_OVERFLOW;
                    }
                    if (r == DRAW_OK) {
                        const float f = 2.0f / (PI * full);
                        const float3 base = make3(f * g.sp.strength.x * event_base(e).x, f * g.sp.strength.y * event_base(e).y, f * g.sp.strength.z * event_base(e).z);
                        const float3 clear = draw.clear * base, measure = draw.measure * base;
                        out->value = make3(e.weight.x * clear.x, e.weight.y * clear.y, e.weight.z * clear.z);
                        out->line.start = xw;
                        out->line.target = draw.point;
                        out->line.contribution = make3(e.weight.x * measure.x, e.weight.y * measure.y, e.weight.z * measure.z);
                        out->has_line = true;
                        count[11] += 1;
                        return PAIR_DONE;
                    }
                }
            }
            bool overflow = false, applicable;
            if (cache != nullptr && cache->split_state != 0 && (cache->split_state == 2 || cache->split_resident)) {
                count[1] += cache->split_clips;
                applicable = cache->split_state == 1;
                if (applicable) {
                    for (int j = 0; j < 2; ++j) {
                        fans[j].count = cache->split_count[j];
                        fans[j].area = cache->split_area[j];
                    }
                }
            } else {
                const int clips_before = count[1];
                applicable = split_support(g.bin, xw, make3(s.light_excluded[0], s.light_excluded[1], s.light_excluded[2]), s.light_excluded[3], pieces.v, pieces.first, pieces.count, budget,
                                           s.gather_in_face, &fans[0], &fans[1], count, &overflow);
                if (cache != nullptr) {
                    if (fans[0].count > 0 || fans[1].count > 0) {
                        cache->proj_resident = false;  // (the lists were written)
                    }
                    cache->split_clips = count[1] - clips_before;
                    cache->split_state = overflow ? 0 : (applicable ? 1 : 2);
                    cache->split_resident = applicable;
                    for (int j = 0; j < 2; ++j) {
                        cache->split_count[j] = fans[j].count;
                        cache->split_area[j] = fans[j].area;
                    }
                }
            }
            if (applicable) {
                const Fan& p = fan_choose(fans[0], keyed_uniform(key, cell, k, 0x434c454152ULL));
                const Fan& q = fan_choose(fans[1], keyed_uniform(key, cell, k, 0x52455354ULL));
                float3 lit, unused;
                area_sample(s, e, cell, k, g, p.v, fans[0].area, mix64(key ^ 0x434c454152ULL), false, count, &lit, &out->line);
                out->has_line = area_sample(s, e, cell, k, g, q.v, fans[1].area, key, true, count, &unused, &out->line);
                out->value = make3(e.weight.x * lit.x, e.weight.y * lit.y, e.weight.z * lit.z);
                return PAIR_DONE;
            }
            if (overflow) {
                return PAIR_OVERFLOW;
            }
        }
        return plain_draw(s, e, cell, k, g, count, out, key);
    }

    // The pair whose bin is clipped by the support, the first part: lit_pieces, the separation of the excluded balls, then the pieces' moments. Where the certificate is
    // rejected the pair is left to pair_clipped_rest (`*unresolved`, with `*budget` and whether the pieces are the clipped bin's in `*clipped`), which needs the fans.
    // `lists`: the two lists the clipping works in, `cut` its arrays. `count`: as pair_pieces, with the clipping's work (the first four).
    template <class Event>
    BCU_FN PairStatus pair_clipped_first(const SceneView& s, const Event& e, int cell, int k, const PairGeometry& g, PolyList* lists, CutArrays* cut, int* count,
                                         Unresolved* out, bool* unresolved, int* budget, bool* clipped, Candidates* cand = nullptr) {
        out->value = make3(0.0f, 0.0f, 0.0f);
        out->has_line = false;
        *unresolved = false;
        support_certified(s, cell, k, budget);
        const LitResult lit = lit_pieces(s, g.bin, e.xw, *budget, &lists[0], &lists[1], cut, count, cand);
        if (lit == LIT_OVERFLOW) {
            return PAIR_OVERFLOW;
        }
        bool resolved = lit == LIT_OK;
        const PolyList& pieces = lists[0];
        if (lit == LIT_OK) {
            walk_add(WC_CLIP_LISTED, 1);
            walk_add(WC_CLIP_PIECES, pieces.count);
            walk_add(WC_CLIP_CORNERS, pieces.first[pieces.count]);
            walk_add(WC_CLIP_EMPTY, pieces.count == 0 ? 1 : 0);
        } else {
            walk_add(WC_CLIP_LIT_REJECTED, 1);
        }
        if (resolved && pieces.count > 0 && !separated(s, g.bin, e.xw)) {
            int budget_left = *budget;
            for (int pi = 0; pi < pieces.count && resolved; ++pi) {
                const VertView poly = pieces.v + pieces.first[pi];
                for (int j = 2; j < poly_size(pieces, pi); ++j) {
                    const float3 tri[3] = {poly[0], poly[j - 1], poly[j]};
                    if (s.excluded_bounds > budget_left || !separated(s, tri, e.xw)) {
                        resolved = false;
                        break;
                    }
                    budget_left -= s.excluded_bounds;
                }
            }
        }
        if (count) {
            count[4] += 1;
            count[5] += resolved ? 1 : 0;
        }
        if (!resolved) {
            walk_add(WC_CLIP_UNRESOLVED, 1);
            *unresolved = true;
            *clipped = lit == LIT_OK;
            return PAIR_DONE;
        }
        if (pieces.count == 0) {
            return PAIR_DONE;
        }
        return pair_pieces(s, e, cell, k, g, PieceSet{pieces.v, pieces.first, pieces.count}, count, &out->value);
    }

    // The second part of a clipped pair that was left unresolved: the unresolved bin's draw and line, with the fans (two lists of the draws) of the caller.
    template <class Event>
    BCU_FN PairStatus pair_clipped_rest(const SceneView& s, const Event& e, int cell, int k, const PairGeometry& g, const PolyList* lists, int budget, bool clipped, FanList* fans,
                                        int* count, Unresolved* out, std::uint64_t key, DrawCache* cache = nullptr) {
        const PolyList& pieces = lists[0];
        return pair_unresolved(s, e, cell, k, g, PieceSet{pieces.v, pieces.first, clipped ? pieces.count : 0}, clipped, budget, fans, count, out, key, cache);
    }

}  // namespace bcu
