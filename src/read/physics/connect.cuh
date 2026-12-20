// The direct light by connection (backend/read/connect.cpp): from an event to a point of a source that has a `toward` and no light map, the
// event's kernel toward it over the density in the source's measure. The sources of the six scenes are lists of emitter triangles (the region
// emitters: a point of a triangle by the solid angle it subtends). The transmittance of the segment is a line of the caller's. Compiles for the
// host and the device.
#pragma once
#include "src/read/physics/direct.cuh"

namespace bcu {

    // The point of the triangle p seen from x, uniform in the solid angle the triangle subtends, at the square point u (triangle_point_seen:
    // Arvo's map). False, with *omega 0, when x is not strictly in front of the front side.
    BCU_FN bool triangle_point_seen(const float3* p, float3 x, float2 u, float3* point, float* omega) {
        *omega = 0.0f;
        const float3 n = cross(p[1] - p[0], p[2] - p[0]);
        const float h = dot(n, x - p[0]);
        if (!(h > 0.0f)) {
            return false;
        }
        const float3 to[3] = {p[0] - x, p[1] - x, p[2] - x};
        const float len[3] = {length(to[0]), length(to[1]), length(to[2])};
        const float3 v[3] = {(1.0f / len[0]) * to[0], (1.0f / len[1]) * to[1], (1.0f / len[2]) * to[2]};
        int k = 0;
        float least = dot(v[1], v[2]);
        for (int i = 1; i < 3; ++i) {
            const float d = dot(v[(i + 1) % 3], v[(i + 2) % 3]);
            if (d < least) {
                least = d;
                k = i;
            }
        }
        const float3 A = v[k];
        const float3 B = v[(k + 2) % 3], C = v[(k + 1) % 3];
        const float triple = h / len[0] / len[1] / len[2];
        const auto one_plus = [](float3 X, float3 Y) { return 0.5f * dot(X + Y, X + Y); };
        const float area = 2.0f * atan2f(triple, one_plus(A, B) + one_plus(B, C) + one_plus(C, A) - 2.0f);
        if (!(area > 0.0f)) {
            return false;
        }
        const float3 T = normalize(C - dot(C, A) * A);
        const float half = 0.5f * u.x * area;
        float sh, ch;
        cos_sin(half, &ch, &sh);
        const float theta = 2.0f * atan2f(sh * one_plus(A, B), ch * dot(A, cross(B, T)) - sh * dot(B, T));
        float ctheta, stheta;
        cos_sin(theta, &ctheta, &stheta);
        const float3 c_hat = ctheta * A + stheta * T;
        const float z = 1.0f - u.y * (1.0f - dot(c_hat, B));
        const float3 bperp = normalize(c_hat - dot(c_hat, B) * B);
        const float3 dir = z * B + sqrtf(fmaxf(0.0f, 1.0f - z * z)) * bperp;
        const float along = -dot(n, dir);
        if (!(along > 0.0f)) {
            return false;
        }
        *point = x + (h / along) * dir;
        *omega = area;
        return true;
    }

    // What a source's `toward` gives at the point x (the source cell's frame) for the square point u: the point, the radiance and the density
    // (SourceToward of the region emitters: reachable, per solid angle). ok = false: no point.
    struct Toward {
        bool ok;
        float3 point, radiance;
        float density;
    };

    BCU_FN Toward emitter_toward(const SceneView& s, int cell, float3 x, float2 u) {
        Toward t{};
        const int first = s.emitter_first[cell], count = s.emitter_first[cell + 1] - first;
        const float* cum = s.emitter_cumulative + s.emitter_cum_first[cell];
        // upper_bound(cum, u.x), clamped to the last emitter.
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (cum[mid] > u.x) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        const int k = min(lo, count - 1);
        const float lower = k == 0 ? 0.0f : cum[k - 1];
        const float within = (u.x - lower) / (cum[k] - lower);
        const float share = k == 0 ? cum[0] : cum[k] - cum[k - 1];
        const float* e = s.emitter_f + 16 * (first + k);
        const float3 p[3] = {make3(e[4], e[5], e[6]), make3(e[7], e[8], e[9]), make3(e[10], e[11], e[12])};
        float omega;
        if (!triangle_point_seen(p, x, make2(within, u.y), &t.point, &omega)) {
            return t;
        }
        t.radiance = make3(e[0], e[1], e[2]);
        t.density = share / omega;
        t.ok = true;
        return t;
    }

    // The empty space's `toward` for the part no line reaches (the empty-space source's toward, items.cpp): one item by u.x with equal probability
    // (density over the number of items), and where it is a delta (a point, a spot, a sun with no disc) its point and the irradiance it gives there.
    // ok = false: the item is reachable (a sun's disc, a sky), or nothing.
    BCU_FN Toward empty_discrete_toward(const SceneView& s, float3 x, float2 u) {
        Toward t{};
        const int m = s.empty_items;
        if (m <= 0) {
            return t;
        }
        const int k = min(m - 1, static_cast<int>(floorf(u.x * static_cast<float>(m))));
        const int kind = s.empty_item_i[3 * k];
        const float* f = s.empty_item_f + 16 * k;
        const float3 position = make3(f[0], f[1], f[2]), colour = make3(f[6], f[7], f[8]);
        if (kind == 0 || kind == 1) {
            const float3 d = position - x;
            const float r2 = dot(d, d);
            float attenuation = 1.0f;
            if (kind == 1) {
                const float cosine = dot(make3(f[3], f[4], f[5]), (-1.0f / sqrtf(r2)) * d);
                const float inner = cos_of(f[9]), outer = cos_of(f[10]);
                if (cosine >= inner) {
                    attenuation = 1.0f;
                } else if (!(cosine > outer)) {
                    attenuation = 0.0f;
                } else {
                    const float v = (cosine - outer) / (inner - outer);
                    attenuation = v * v;
                }
            }
            t.point = position;
            t.radiance = (attenuation / r2) * colour;
        } else if (kind == 2 && !(f[11] > 0.0f)) {
            // A point beyond the scene's sphere from x in the direction the light comes from.
            const float3 direction = -1.0f * make3(f[3], f[4], f[5]);
            const float3 centre = make3(s.empty_sphere[0], s.empty_sphere[1], s.empty_sphere[2]);
            const float3 c = x - centre;
            t.point = x + (2.0f * s.empty_sphere[3] + sqrtf(dot(c, c))) * direction;
            t.radiance = colour;
        } else {
            return t;
        }
        t.density = 1.0f / static_cast<float>(m);
        t.ok = true;
        return t;
    }

    // A lower bound of the density with which `toward` of the source cell proposes a point seen from x, in the cell's frame
    // (EmitterSet::density_lower): the least of the emitters' share / solid angle where they are few (32 at most), else the tree's bounds
    // refined 48 times from the least; 0: no bound proved.
    // The heap's room (one search at most holds 1 + its 48 refinements): the caller's, `value` and `node` of this many places each (a lane's slice of a warp's shared
    // memory, so that no frame holds it).
    constexpr int DENSITY_HEAP = 64;

#ifdef BCU_FLOOR_STATS
    // The counting build of round 26 (spawn.cu only): [0] searches, [1] searches of the branch of 32 emitters or fewer, [2] searches that end at the first test (no emitters, x not finite),
    // [3] exact() calls, [4] cycles of the searches (sum), [5] the longest search's cycles, [8 + k] searches that made k refinements (k = 0 to 48).
    __device__ unsigned long long g_floor_stats[64];
#ifdef __CUDA_ARCH__
#define FLOOR_STAT(i, n) atomicAdd(&g_floor_stats[(i)], static_cast<unsigned long long>(n))
#else
#define FLOOR_STAT(i, n) ((void)0)
#endif
#else
#define FLOOR_STAT(i, n) ((void)0)
#endif

    // The pieces of the search, one copy for the thread's form below and the warp's after it.
    constexpr float DENSITY_KEEP_EPS = FLT_EPSILON;

    // Lowers *least to emitter k of the cell's reported density; false when x is in front of it and it has no draw (not proved). `shares`: the cell's emitter shares.
    BCU_FN bool density_exact(const SceneView& s, int first, const float* shares, int k, float3 x, float* least) {
        FLOOR_STAT(3, 1);
        const float* e = s.emitter_f + 16 * (first + k);
        const float3 p[3] = {make3(e[4], e[5], e[6]), make3(e[7], e[8], e[9]), make3(e[10], e[11], e[12])};
        float3 point;
        float omega;
        if (triangle_point_seen(p, x, make2(0.5f, 0.5f), &point, &omega)) {
            *least = fminf(*least, shares[k] / omega);
        } else if (dot(cross(p[1] - p[0], p[2] - p[0]), x - p[0]) > 0.0f) {
            return false;
        }
        return true;
    }

    // The bound of the tree node `node` of the cell (node_first: the cell's first node) seen from x.
    BCU_FN float density_node_bound(const SceneView& s, int node_first, int node, float3 x) {
        const float eps = DENSITY_KEEP_EPS;
        const float rel = 1.0f + 8.0f * eps, absolute = 0.01f * eps;
        const float* f = s.emitter_node_f + 8 * (node_first + node);
        const float dx = fmaxf(fmaxf(f[0] - x.x, x.x - f[3]), 0.0f);
        const float dy = fmaxf(fmaxf(f[1] - x.y, x.y - f[4]), 0.0f);
        const float dz = fmaxf(fmaxf(f[2] - x.z, x.z - f[5]), 0.0f);
        float b = f[6] / (2.0f * PI * rel + absolute);
        const float near = f[7] * (dx * dx + dy * dy + dz * dz);
        if (near > 0.0f) {
            b = fmaxf(b, 1.0f / (rel / near + absolute / f[6]));
        }
        return b;
    }

    BCU_FN float emitter_density_lower(const SceneView& s, int cell, float3 x, float* value, int* node) {
        const float eps = DENSITY_KEEP_EPS;
        const int first = s.emitter_first[cell], count = s.emitter_first[cell + 1] - first;
        FLOOR_STAT(0, 1);
        if (count <= 0 || !isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z)) {
            FLOOR_STAT(2, 1);
            return 0.0f;
        }
        const float* shares = s.emitter_share + s.emitter_share_first[cell];
        const float keep = 1.0f - 64.0f * eps;
        constexpr float inf = INFINITY;
        if (count <= 32) {
            FLOOR_STAT(1, 1);
            float least = inf;
            for (int k = 0; k < count; ++k) {
                if (!density_exact(s, first, shares, k, x, &least)) {
                    return 0.0f;
                }
            }
            return isfinite(least) ? keep * least : 0.0f;
        }
        const int node_first = s.emitter_node_first[cell];
        const int* order = s.emitter_order + s.emitter_order_first[cell];
        const auto node_bound = [&](int n) { return density_node_bound(s, node_first, n, x); };
        const auto exact = [&](int k, float* least) { return density_exact(s, first, shares, k, x, least); };
        // The heap of (value, node), the least value first; node -1: an emitters' exact value.
        int size = 0;
        const auto push = [&](float v, int n) {
            int i = size++;
            while (i > 0) {
                const int up = (i - 1) / 2;
                if (!(value[up] > v)) {
                    break;
                }
                value[i] = value[up];
                node[i] = node[up];
                i = up;
            }
            value[i] = v;
            node[i] = n;
        };
        const auto pop = [&](float* v, int* n) {
            *v = value[0];
            *n = node[0];
            --size;
            const float lv = value[size];
            const int ln = node[size];
            int i = 0;
            while (true) {
                int c = 2 * i + 1;
                if (c >= size) {
                    break;
                }
                if (c + 1 < size && value[c + 1] < value[c]) {
                    ++c;
                }
                if (!(value[c] < lv)) {
                    break;
                }
                value[i] = value[c];
                node[i] = node[c];
                i = c;
            }
            value[i] = lv;
            node[i] = ln;
        };
        push(node_bound(0), 0);
        for (int step = 0; step < 48; ++step) {
            float top;
            int at;
            pop(&top, &at);
            if (at < 0) {
                FLOOR_STAT(8 + step, 1);
                return isfinite(top) ? keep * top : 0.0f;
            }
            const int* n = s.emitter_node_i + 4 * (node_first + at);
            if (n[0] < 0) {
                float least = inf;
                for (int t = n[2]; t < n[2] + n[3]; ++t) {
                    if (!exact(order[t], &least)) {
                        return 0.0f;
                    }
                }
                push(least, -1);
            } else {
                push(node_bound(n[0]), n[0]);
                push(node_bound(n[1]), n[1]);
            }
        }
        FLOOR_STAT(8 + 48, 1);
        const float least = value[0];
        return isfinite(least) ? keep * least : 0.0f;
    }

    // The same search made by a group of G lanes (G a power of two, 4 to 32; a warp holds 32 / G searches): every lane of the warp calls it, a lane with `valid` false makes no search. The
    // frontier of 49 at most is held P places a lane (slot s is place s / G of lane s % G of the group), the least is taken by a reduction over the group (ties go to the lower slot), the
    // popped node's two children are bounded by every lane of the group at once (the same loads, one transaction) and a leaf's emitters are tested a lane each. The refinements are the
    // thread's form's, in the same order of values; only a tie between two equal values may be refined in the other order, which cannot change the least (a child's bound is not
    // below its parent's). The groups of a warp meet at the collectives (full mask): every part with one is entered by the warp when any group wants it, and all 48 steps are made by all.
    template <int G>
    __device__ inline float emitter_density_lower_group(const SceneView& s, int cell, float3 x, bool valid) {
        static_assert(G >= 4 && G <= 32 && (G & (G - 1)) == 0, "a group is a power of two lanes of a warp");
        constexpr unsigned FULL = 0xffffffffu, GROUP_BITS = G == 32 ? 0xffffffffu : (1u << G) - 1u;
        constexpr int P = (49 + G - 1) / G, NONE = 1 << 20;
        const int lane = static_cast<int>(threadIdx.x & 31u), gl = lane & (G - 1), base = lane - gl;
        const auto group_any = [&](bool p) { return ((__ballot_sync(FULL, p) >> base) & GROUP_BITS) != 0u; };
        const float eps = DENSITY_KEEP_EPS;
        const float keep = 1.0f - 64.0f * eps;
        constexpr float inf = INFINITY;
        const int first = valid ? s.emitter_first[cell] : 0, count = valid ? s.emitter_first[cell + 1] - first : 0;
        const bool live = valid && count > 0 && isfinite(x.x) && isfinite(x.y) && isfinite(x.z);
        const bool few = live && count <= 32, tree = live && count > 32;
        const float* shares = live ? s.emitter_share + s.emitter_share_first[cell] : nullptr;
        float result = 0.0f;
        if (__any_sync(FULL, few)) {
            float least = inf;
            bool proved = true;
            for (int k = gl; few && k < count; k += G) {
                proved = density_exact(s, first, shares, k, x, &least) && proved;
            }
            const bool failed = group_any(!proved);
            for (int o = G / 2; o > 0; o >>= 1) {
                least = fminf(least, __shfl_xor_sync(FULL, least, o));
            }
            if (few) {
                result = !failed && isfinite(least) ? keep * least : 0.0f;
            }
        }
        if (__any_sync(FULL, tree)) {
            const int node_first = tree ? s.emitter_node_first[cell] : 0;
            const int* order = tree ? s.emitter_order + s.emitter_order_first[cell] : nullptr;
            float v[P];
            int nd[P];
            unsigned occupied = 0u;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                v[p] = inf;
                nd[p] = -2;
            }
            if (tree && gl == 0) {
                v[0] = density_node_bound(s, node_first, 0, x);
                nd[0] = 0;
                occupied = 1u;
            }
            int next = 1;
            bool done = !tree;
            // The least of the occupied places: its value and slot, the same in every lane of the group.
            const auto least_of = [&](float* value, int* slot) {
                float bv = inf;
                int bs = NONE;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    if (((occupied >> p) & 1u) != 0u && (bs == NONE || v[p] < bv)) {
                        bv = v[p];
                        bs = p * G + gl;
                    }
                }
                for (int o = G / 2; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(FULL, bv, o);
                    const int os = __shfl_xor_sync(FULL, bs, o);
                    if (os != NONE && (bs == NONE || ov < bv || (ov == bv && os < bs))) {
                        bv = ov;
                        bs = os;
                    }
                }
                *value = bv;
                *slot = bs;
            };
            const auto put = [&](bool on, int slot, float value, int n) {
                if (on && gl == slot % G) {
#pragma unroll
                    for (int p = 0; p < P; ++p) {
                        if (p == slot / G) {
                            v[p] = value;
                            nd[p] = n;
                            occupied |= 1u << p;
                        }
                    }
                }
            };
            for (int step = 0; step < 48; ++step) {
                float top;
                int slot;
                least_of(&top, &slot);
                int mine = -2;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    mine = p == slot / G ? nd[p] : mine;
                }
                const int at = __shfl_sync(FULL, mine, base + (slot % G));
                if (!done && at < 0) {
                    result = isfinite(top) ? keep * top : 0.0f;
                    done = true;
                }
                const int* n = s.emitter_node_i + 4 * (node_first + (done ? 0 : at));
                const int4 node = done ? make_int4(0, 0, 0, 0) : make_int4(n[0], n[1], n[2], n[3]);
                const bool leaf = !done && node.x < 0, inner = !done && node.x >= 0;
                if (__any_sync(FULL, leaf)) {
                    float least = inf;
                    bool proved = true;
                    for (int t = node.z + gl; leaf && t < node.z + node.w; t += G) {
                        proved = density_exact(s, first, shares, order[t], x, &least) && proved;
                    }
                    const bool failed = group_any(!proved);
                    for (int o = G / 2; o > 0; o >>= 1) {
                        least = fminf(least, __shfl_xor_sync(FULL, least, o));
                    }
                    if (leaf && failed) {
                        result = 0.0f;
                        done = true;
                    }
                    put(leaf && !failed, slot, least, -1);
                }
                if (__any_sync(FULL, inner)) {
                    const float b0 = density_node_bound(s, node_first, inner ? node.x : 0, x), b1 = density_node_bound(s, node_first, inner ? node.y : 0, x);
                    put(inner, slot, b0, node.x);
                    put(inner, next, b1, node.y);
                    next += inner ? 1 : 0;
                }
            }
            float least;
            int slot;
            least_of(&least, &slot);
            if (!done) {
                result = isfinite(least) ? keep * least : 0.0f;
            }
        }
        return result;
    }

    // The lattice point a of g of the offset o, wrapped into [0, 1) (shifted of reader.cpp).
    BCU_FN float shifted(int a, int g, float o) {
        const float x = (static_cast<float>(a) + 0.5f) / static_cast<float>(g) + o;
        return x - floorf(x);
    }

    // The point j of a lattice of the unit square turned by `shift` on the torus: j steps of the pair (1/rho, 1/rho^2), rho the plastic number, the steps whole numbers modulo
    // 2^32 (lattice_point of reader.cpp; the source's connections of a camera event, gd x gd points, point 0 the shift itself).
    BCU_FN float2 lattice_point(int j, float2 shift) {
        const unsigned n = static_cast<unsigned>(j);
        const float scale = 1.0f / 4294967296.0f;
        const float x = static_cast<float>(n * 3242174889u) * scale + shift.x, y = static_cast<float>(n * 2447445414u) * scale + shift.y;
        return make2(x - floorf(x), y - floorf(y));
    }

    // Whether the source cell has a light map (its light is the map's, whole).
    BCU_FN bool source_mapped(const SceneView& s, int cell) {
        for (int m = 0; m < s.light_mapped_count; ++m) {
            if (s.light_mapped_cells[m] == cell) {
                return true;
            }
        }
        return false;
    }

    // One connection of the event e to source cell `source` at the square point u (Connector::connection with weight 1): the line to ask (its
    // contribution is the jacobian times the kernel times the radiance, the transmittance still to come). False: nothing to add.
    template <class Event>
    BCU_FN bool connection(const SceneView& s, const Event& e, int source, float2 u, LineRequest* line) {
        const Placement S = load_placement(s, source);
        const Toward t = emitter_toward(s, source, to_local(S, e.xw), u);
        if (!t.ok || !(t.density > 0.0f)) {
            return false;
        }
        const float3 pw = to_world(S, t.point);
        const float3 to_light = pw - e.xw;
        if (!(dot(to_light, to_light) > 0.0f)) {
            return false;
        }
        // The region emitters' measure is the solid angle and they are reachable: no cosine, no 1 / r^2 left.
        const float jacobian = 1.0f / t.density;
        const float3 kernel = kernel_toward_point(s, e, pw);
        if (all_dark(kernel)) {
            return false;
        }
        line->start = e.xw;
        line->target = pw;
        line->contribution = jacobian * make3(e.weight.x * kernel.x * t.radiance.x, e.weight.y * kernel.y * t.radiance.y,
                                              e.weight.z * kernel.z * t.radiance.z);
        return true;
    }

}  // namespace bcu
