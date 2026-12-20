// The two ways a finite bin that is clipped but meets one excluded cell is integrated with a visibility line (backend/read/lights.cpp):
// the projected draw of a Lambert point (the density of its own contribution on the surviving polygons, the transmission the only random
// part) and the split support (the part of the bin outside the cone of the excluded cell is clear, the rest a general query). Fans live in
// fixed lists; a list that would overflow is reported (false with *overflow), never cut.
#pragma once
#include "src/read/physics/lit.cuh"

namespace bcu {

    // A triangle of a fan (relative to the event's point) and the end of its share of the area (cumulative).
    struct Fan {
        float3 v[3];
        float end;
    };
    constexpr int FAN_MAX = 192;
    // The corners one polygon can have while it is clipped by the event's planes and the cone's eight.
    constexpr int CLIP_CORNERS = LIT_POLY_MAX + 16;

    // A list of fans in memory the caller gives (`cap` places: FAN_MAX in a pair's own, larger in the retry's).
    struct FanList {
        Fan* fan;
        int count, cap;
        float area;  // twice the physical area until normalised by the bin
    };

    // The fan triangle a uniform u in [0, 1) picks (AreaPartition::choose).
    BCU_FN const Fan& fan_choose(const FanList& l, float u) {
        for (int i = 0; i < l.count; ++i) {
            if (u * l.area < l.fan[i].end) {
                return l.fan[i];
            }
        }
        return l.fan[l.count - 1];
    }

    // The half-spaces that bound the cone from the event's point to the excluded ball (cone_planes): at most 8, 0 when the ball is not
    // strictly apart. c: the ball's centre relative to the point, axis: the emitter's.
    BCU_FN int cone_planes(float3 c, float radius, float slack, float3 axis, float3* planes) {
        const float d = length(c);
        const float enlarged = radius + 2.0f * slack;
        if (!(d > enlarged && slack > 0.0f)) {
            return 0;
        }
        const float3 unit = (1.0f / d) * c;
        const float3 across = cross(unit, axis);
        if (!(length(across) > 0.0f)) {
            return 0;
        }
        const float3 u = normalize(across), v = cross(unit, u);
        const float sine = enlarged / d;
        const float3 axes[4] = {u, v, u + v, u - v};
        int n = 0;
        for (int i = 0; i < 4; ++i) {
            for (int sign = -1; sign <= 1; sign += 2) {
                const float3 p = (static_cast<float>(sign) * sqrtf(1.0f - sine * sine)) * normalize(axes[i]) - sine * unit;
                if (dot(c, p) + (radius + slack) * length(p) < 0.0f) {
                    planes[n++] = p;
                }
            }
        }
        return n;
    }

    // Whether the draw with probability p succeeds, comparing the successive blocks of the binary expansion only where the current block
    // straddles p (projected_pick).
    BCU_FN bool projected_pick(float p, std::uint64_t seed, int cell, int k, std::uint64_t purpose) {
        constexpr int bits = 24;
        while (p > 0.0f) {
            const float u = keyed_uniform(seed, cell, k, purpose);
            if (u >= p) {
                return false;
            }
            p = ldexpf(p - u, bits);
            if (p >= 1.0f) {
                return true;
            }
            seed = mix64(seed);
        }
        return false;
    }

    // What a projected draw gives: the point, the measure of the part drawn and the clear complement.
    struct ProjectedDraw {
        float3 point;
        float measure, clear;
    };

    enum DrawResult : int { DRAW_NONE = 0, DRAW_OK = 1, DRAW_OVERFLOW = 2 };

    // What a projected domain keeps besides its fans: the measure of the part to draw from, the whole and the height of the fans over the cone's axis.
    struct ProjectedDomain {
        float measure, full, height;
    };

    // projected_domain: the pieces (world) are cut to the two hemispheres of the Lambert point and by the cone's planes into the fans of the domain, sorted and with their
    // shares (it depends on the pair only, not on the key of a draw). DRAW_OK: the domain is in `domain` and `meta`; DRAW_NONE: there is none (the same for every key).
    // count[1]: clip edges.
    BCU_FN DrawResult projected_domain(VertView pieces_v, IntView pieces_first, int pieces_count, float3 x, float3 normal, float3 geometric, float3 axis,
                                       const float3* planes, int plane_count, FanList* domain, int* count, ProjectedDomain* meta) {
        domain->count = 0;
        domain->area = 0.0f;
        float3 whole = make3(0.0f, 0.0f, 0.0f), moment = make3(0.0f, 0.0f, 0.0f);
        float height = FLT_MAX;
        float3 live[CLIP_CORNERS], next[CLIP_CORNERS];
        const float3 zero = make3(0.0f, 0.0f, 0.0f);
        for (int pi = 0; pi < pieces_count; ++pi) {
            int n = pieces_first[pi + 1] - pieces_first[pi];
            for (int i = 0; i < n; ++i) {
                live[i] = pieces_v[pieces_first[pi] + i] - x;
            }
            const auto keep_positive = [&](float3 plane) {
                count[1] += n;
                const int m = clip_polygon(live, n, zero, plane, 0.0f, next);
                for (int i = 0; i < m; ++i) {
                    live[i] = next[i];
                }
                n = m;
            };
            keep_positive(normal);
            if (geometric.x != normal.x || geometric.y != normal.y || geometric.z != normal.z) {
                keep_positive(geometric);
            }
            if (n < 3) {
                continue;
            }
            for (int j = 2; j < n; ++j) {
                const float3 tri[3] = {live[0], live[j - 1], live[j]};
                whole = whole + bin_moment(tri, zero, normal);
            }
            for (int pl = 0; pl < plane_count; ++pl) {
                if (n < 3) {
                    break;
                }
                keep_positive(-1.0f * planes[pl]);
            }
            for (int j = 2; j < n; ++j) {
                const float3 tri[3] = {live[0], live[j - 1], live[j]};
                const float3 a = cross(tri[1] - tri[0], tri[2] - tri[0]);
                const float area = sqrtf(dot(a, a));
                if (!is_normal(area)) {
                    const auto same = [](float3 p, float3 q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
                    if (same(tri[0], tri[1]) || same(tri[1], tri[2]) || same(tri[2], tri[0])) {
                        continue;
                    }
                    return DRAW_NONE;
                }
                if (domain->count >= domain->cap) {
                    walk_add(WC_OVF_FAN_PROJECTED, 1);
                    return DRAW_OVERFLOW;
                }
                Fan& f = domain->fan[domain->count++];
                f.v[0] = tri[0];
                f.v[1] = tri[1];
                f.v[2] = tri[2];
                f.end = area;
                moment = moment + bin_moment(tri, zero, normal);
                for (int c = 0; c < 3; ++c) {
                    height = fminf(height, -dot(axis, tri[c]));
                }
            }
        }
        const float measure = dot(normal, moment), full = dot(normal, whole);
        if (!(full > 0.0f && isfinite(full)) || domain->count == 0) {
            return DRAW_NONE;
        }
        if (!(is_normal(measure) && measure > 0.0f && height > 0.0f && full >= measure)) {
            return DRAW_NONE;
        }
        // Reservoir probabilities: the larger fans first, so that a smaller fan's own probability is the explicit one (a stable insertion sort).
        for (int i = 1; i < domain->count; ++i) {
            const Fan f = domain->fan[i];
            int j = i - 1;
            while (j >= 0 && domain->fan[j].end < f.end) {
                domain->fan[j + 1] = domain->fan[j];
                --j;
            }
            domain->fan[j + 1] = f;
        }
        for (int i = 0; i < domain->count; ++i) {
            domain->area += domain->fan[i].end;
            domain->fan[i].end /= domain->area;
            if (!(domain->fan[i].end > 0.0f)) {
                return DRAW_NONE;
            }
        }
        meta->measure = measure;
        meta->full = full;
        meta->height = height;
        return DRAW_OK;
    }

    // projected_sample: a fan point is drawn by area from the domain and accepted by its density until `budget` proposals (the key's part of a draw). count[7]: proposals.
    BCU_FN DrawResult projected_sample(const FanList* domain, const ProjectedDomain& meta, float3 x, float3 normal, float3 geometric, float3 axis, std::uint64_t key, int cell,
                                       int k, int budget, int* count, ProjectedDraw* out) {
        const float measure = meta.measure, full = meta.full, height = meta.height;
        constexpr std::uint64_t tag = 0x50524f4a00000000ULL;
        for (int j = 0; j < budget; ++j) {
            const std::uint64_t offset = tag + 4 * static_cast<std::uint64_t>(j);
            int index = domain->count - 1;
            const std::uint64_t seed = mix64(key ^ offset);
            while (index > 0 && !projected_pick(domain->fan[index].end, seed, cell, k, static_cast<std::uint64_t>(index))) {
                --index;
            }
            const float3* t = domain->fan[index].v;
            const float u = sqrtf(keyed_uniform(key, cell, k, offset + 1));
            const float v = keyed_uniform(key, cell, k, offset + 2);
            const float3 delta = (1.0f - u) * t[0] + (u * (1.0f - v)) * t[1] + (u * v) * t[2];
            const float r = length(delta);
            const float ratio = height / r;
            const float accept = (dot(normal, delta) / r) * ratio * ratio * ratio;
            count[7] += 1;
            const float3 point = x + delta;
            const float3 ray = point - x;
            if (dot(geometric, delta) > 0.0f && dot(normal, ray) > 0.0f && dot(geometric, ray) > 0.0f && dot(axis, ray) < 0.0f &&
                projected_pick(accept, key, cell, k, offset + 3)) {
                out->point = point;
                out->measure = measure;
                out->clear = full - measure;
                return DRAW_OK;
            }
        }
        return DRAW_NONE;
    }

    // What a pair's draws keep of the domains they made: the facts and the work of the clipping (count[1]) that making a domain cost, so that a later draw of the pair, with the fans
    // still in the caller's lists, takes them as they are (the work is counted again as if it was made, the statistics do not change). A draw that wrote the lists other than its
    // own domain, or one whose lists were full, takes what it wrote out of `resident`. The caller's lists must be the same ones from one draw to the next.
    struct DrawCache {
        // projected domain: 0 not made, 1 made (OK: in the lists while `proj_resident`), 2 none
        int proj_state, split_state;  // split support: 0 not made, 1 made (in the lists while `split_resident`), 2 not applicable
        bool proj_resident, split_resident;
        int proj_clips, split_clips;
        int proj_count, split_count[2];  // the lists' counts and areas of each domain
        float proj_area, split_area[2];
        ProjectedDomain meta;
    };
    BCU_FN void cache_reset(DrawCache* c) {
        c->proj_state = c->split_state = 0;
        c->proj_resident = c->split_resident = false;
        c->proj_clips = c->split_clips = 0;
    }

    // projected_draw: the domain and a draw from it (a pair's one draw; the pair's several draws make the domain once, see DrawCache).
    BCU_FN DrawResult projected_draw(VertView pieces_v, IntView pieces_first, int pieces_count, float3 x, float3 normal, float3 geometric,
                                     float3 axis, std::uint64_t key, int cell, int k, int budget, const float3* planes, int plane_count,
                                     FanList* domain, int* count, ProjectedDraw* out) {
        ProjectedDomain meta;
        const DrawResult made = projected_domain(pieces_v, pieces_first, pieces_count, x, normal, geometric, axis, planes, plane_count, domain, count, &meta);
        if (made != DRAW_OK) {
            return made;
        }
        return projected_sample(domain, meta, x, normal, geometric, axis, key, cell, k, budget, count, out);
    }

    // split_support: the pieces (world) cut by the tangent plane of the ball's cone through x into the clear part and the rest, as fans
    // relative to x with the shares of the bin's area. false: not applicable (nothing of the work is kept); *overflow: a list is full.
    BCU_FN bool split_support(const float3* bin, float3 x, float3 centre, float radius, VertView pieces_v, IntView pieces_first,
                              int pieces_count, int budget, float gather_in_face, FanList* clear, FanList* rest, int* count, bool* overflow) {
        clear->count = rest->count = 0;
        clear->area = rest->area = 0.0f;
        const float3 c = centre - x;
        const float d = length(c);
        const float scale = fmaxf(fmaxf(d, length(bin[0] - x)), fmaxf(length(bin[1] - x), length(bin[2] - x)));
        const float slack = gather_in_face * (scale + length(x));
        const float enlarged = radius + 2.0f * slack;
        if (!(d > enlarged && slack > 0.0f)) {
            return false;
        }
        const float3 axis = (1.0f / d) * c;
        const float3 middle = (1.0f / 3.0f) * ((bin[0] - x) + (bin[1] - x) + (bin[2] - x));
        const float3 ortho = middle - dot(middle, axis) * axis;
        const float ratio = enlarged / d;
        if (!(length(ortho) > slack && ratio < 1.0f)) {
            return false;
        }
        const float3 normal = sqrtf(1.0f - ratio * ratio) * normalize(ortho) - ratio * axis;
        if (!(dot(c, normal) + (radius + slack) * length(normal) < 0.0f)) {
            return false;
        }
        const float3 face = cross(bin[1] - bin[0], bin[2] - bin[0]);
        const float full = length(face);
        const float span = fmaxf(fmaxf(length(bin[1] - bin[0]), length(bin[2] - bin[0])), length(bin[2] - bin[1]));
        const float precision = sqrtf(FLT_EPSILON);
        if (!(span > 0.0f && is_normal(dot(face, face)) && full / span > precision * fmaxf(scale, length(x)) &&
              fabsf(dot(face, bin[0] - x)) > full * slack)) {
            return false;
        }
        float3 relative[LIT_POLY_MAX], cut[LIT_POLY_MAX + 1];
        for (int pi = 0; pi < pieces_count; ++pi) {
            const int n = pieces_first[pi + 1] - pieces_first[pi];
            for (int i = 0; i < n; ++i) {
                relative[i] = pieces_v[pieces_first[pi] + i] - x;
            }
            count[1] += 2 * n;
            for (int side = 0; side < 2; ++side) {
                FanList* part = side == 0 ? clear : rest;
                const int m = clip_polygon(relative, n, make3(0.0f, 0.0f, 0.0f), side == 0 ? normal : -1.0f * normal, 0.0f, cut);
                for (int i = 2; i < m; ++i) {
                    const float3 a = cross(cut[i - 1] - cut[0], cut[i] - cut[0]);
                    const float area = length(a);
                    if (!(is_normal(dot(a, a)) && area > FLT_EPSILON * full) || budget == 0) {
                        return false;
                    }
                    if (side == 0) {
                        const float3 tri[3] = {cut[0], cut[i - 1], cut[i]};
                        for (int q = 0; q < 3; ++q) {
                            if (!(dot(tri[q] - c, normal) > (radius + slack) * length(normal))) {
                                return false;
                            }
                        }
                    }
                    if (part->count >= part->cap) {
                        walk_add(WC_OVF_FAN_SPLIT, 1);
                        *overflow = true;
                        return false;
                    }
                    --budget;
                    part->area += area;
                    Fan& f = part->fan[part->count++];
                    f.v[0] = cut[0];
                    f.v[1] = cut[i - 1];
                    f.v[2] = cut[i];
                    f.end = part->area;
                }
            }
        }
        if (!(clear->area > 0.0f && rest->area > 0.0f && clear->area + rest->area <= (1.0f + gather_in_face) * full)) {
            return false;
        }
        clear->area /= full;
        rest->area /= full;
        for (int i = 0; i < clear->count; ++i) {
            clear->fan[i].end /= full;
        }
        for (int i = 0; i < rest->count; ++i) {
            rest->fan[i].end /= full;
        }
        return true;
    }

}  // namespace bcu
