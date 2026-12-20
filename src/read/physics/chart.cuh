// The directional read of the Flight reader (frontend/formula/directional_projection.hpp observation::Chart): the arriving and leaving light
// of a chart's nodes by direction, read at a point by the four nodes of its simplex and a wide response's directions. The container holds
// a chart as a hash from the lattice index to a node (docs/format.md dir.*). Compiles for the host and the device; one thread a call.
#pragma once
#include "src/read/physics/fit.cuh"
#include "src/read/physics/squares.cuh"

namespace bcu {

    // The chart of a cell by its id, read from the container's lists.
    struct alignas(16) ChartView {
        int list;         // the chart's number in dir.chart.i
        float pitch;
        float3 t1, t2, m, offset;
        int k, n, normal_axis, nodes, directions;  // native squares a side, octahedron size (0: native), the axis of the normal (-1: none), nodes, axes
        const float* axes;       // directions x 3
        const int* index;        // octahedron: lattice index to axis
        const float* knots[3];
        int knot_count[3];
        const int* node_key;     // nodes x 3, ascending
        const float* bin_in;     // (nodes x directions) rows of 4: the light arriving (3) and the mass
        const float* bin_out;    // the same rows: the light leaving (3) and 0
    };

    // The view of the chart c of the container's list (dir.chart.i row c): made once for every chart when the scene is loaded (build_chart_views) and read from there by a
    // warp's lanes together (load_record).
    BCU_FN void chart_record(const SceneView& s, int c, ChartView* v) {
        const float* f = s.dir_chart_f + 13 * c;
        v->list = c;
        v->k = s.dir_chart_i[5 * c + 1];
        v->n = s.dir_chart_i[5 * c + 2];
        v->normal_axis = s.dir_chart_i[5 * c + 3];
        v->nodes = s.dir_chart_i[5 * c + 4];
        v->pitch = f[0];
        v->t1 = make3(f[1], f[2], f[3]);
        v->t2 = make3(f[4], f[5], f[6]);
        v->m = make3(f[7], f[8], f[9]);
        v->offset = make3(f[10], f[11], f[12]);
        v->axes = s.dir_axes + 3 * s.dir_axes_first[c];
        v->directions = s.dir_axes_first[c + 1] - s.dir_axes_first[c];
        v->index = s.dir_index + s.dir_index_first[c];
        const float* knots[3] = {s.dir_knots0, s.dir_knots1, s.dir_knots2};
        const int* first[3] = {s.dir_knots0_first, s.dir_knots1_first, s.dir_knots2_first};
        for (int a = 0; a < 3; ++a) {
            v->knots[a] = knots[a] + 2 * first[a][c];
            v->knot_count[a] = first[a][c + 1] - first[a][c];
        }
        v->node_key = s.dir_node_key + 3 * s.dir_node_key_first[c];
        v->bin_in = s.dir_bin_in + 4 * s.dir_bin_in_first[c];
        v->bin_out = s.dir_bin_out + 4 * s.dir_bin_in_first[c];
    }

    // The number (in dir.chart.i) of the chart of the cell with the id `id`; -1 where the cell has none. Asked once a patch, at load (build_chart_views).
    BCU_FN int chart_number(const SceneView& s, int cell, int id) {
        for (int c = s.dir_chart_i_first[cell]; c < s.dir_chart_i_first[cell + 1]; ++c) {
            if (s.dir_chart_i[5 * c] == id) {
                return c;
            }
        }
        return -1;
    }

    // The lattice coordinates of a point of the cell less the chart's offset (Chart::coordinates).
    BCU_FN float3 chart_coordinates(const ChartView& v, float3 x) {
        float qx, qy, qz;
        if (v.n == 0 && v.normal_axis < 0) {
            qx = dot(x, v.t1) / v.pitch;
            qy = dot(x, v.t2) / v.pitch;
            qz = 0.0f;
        } else {
            qx = lattice_of(v.knots[0], v.knot_count[0], x.x, v.pitch);
            qy = lattice_of(v.knots[1], v.knot_count[1], x.y, v.pitch);
            qz = lattice_of(v.knots[2], v.knot_count[2], x.z, v.pitch);
            qx = v.normal_axis == 0 ? 0.0f : qx;
            qy = v.normal_axis == 1 ? 0.0f : qy;
            qz = v.normal_axis == 2 ? 0.0f : qz;
        }
        return make3(qx - v.offset.x, qy - v.offset.y, qz - v.offset.z);
    }

    // The nodes of the simplex that holds a point (observation::simplex) that the chart has: the node, its weight; `used` of them. False where
    // a coordinate is not a finite lattice index.
    struct Corners {
        int node[4];
        float weight[4];
        int used;
    };

    // The next node of the simplex (constant places, so that a Corners lives in registers).
    BCU_FN void corners_put(Corners* c, int node, float weight) {
        const int u = c->used;
        c->node[0] = u == 0 ? node : c->node[0];
        c->weight[0] = u == 0 ? weight : c->weight[0];
        c->node[1] = u == 1 ? node : c->node[1];
        c->weight[1] = u == 1 ? weight : c->weight[1];
        c->node[2] = u == 2 ? node : c->node[2];
        c->weight[2] = u == 2 ? weight : c->weight[2];
        c->node[3] = u == 3 ? node : c->node[3];
        c->weight[3] = u == 3 ? weight : c->weight[3];
        c->used = u + 1;
    }

    // The node of the lattice index (a, b, c), -1 where the chart has none (binary search of the ascending keys).
    BCU_FN int chart_node(const ChartView& v, int a, int b, int c) {
        int lo = 0, hi = v.nodes;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            const int* k = v.node_key + 3 * mid;
            const bool less = k[0] != a ? k[0] < a : (k[1] != b ? k[1] < b : k[2] < c);
            if (less) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < v.nodes) {
            const int* k = v.node_key + 3 * lo;
            if (k[0] == a && k[1] == b && k[2] == c) {
                return lo;
            }
        }
        return -1;
    }

    BCU_FN bool chart_corners(const ChartView& v, float3 x, Corners* out) {
        if (!isfinite(x.x) || fabsf(x.x) >= 1.0e9f || !isfinite(x.y) || fabsf(x.y) >= 1.0e9f || !isfinite(x.z) || fabsf(x.z) >= 1.0e9f) {
            return false;
        }
        int qa = static_cast<int>(floorf(x.x)), qb = static_cast<int>(floorf(x.y)), qc = static_cast<int>(floorf(x.z));
        // The fractions in descending order (the simplex's vertices walk from the largest): (fraction, axis) in three places, a sorting network.
        float fa = x.x - static_cast<float>(qa), fb = x.y - static_cast<float>(qb), fc = x.z - static_cast<float>(qc);
        int ia = 0, ib = 1, ic = 2;
        const auto order = [](float& f0, int& i0, float& f1, int& i1) {
            if (f0 < f1) {
                const float tf = f0;
                const int ti = i0;
                f0 = f1;
                i0 = i1;
                f1 = tf;
                i1 = ti;
            }
        };
        order(fa, ia, fb, ib);
        order(fb, ib, fc, ic);
        order(fa, ia, fb, ib);
        out->used = 0;
        float last = 1.0f;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            // (the vertices walk from the cell's lowest corner by the axes in descending order of their fractions; the last has the weight that is left)
            const int axis_now = step == 0 ? ia : (step == 1 ? ib : ic);
            const float next = step == 0 ? fa : (step == 1 ? fb : (step == 2 ? fc : 0.0f));
            if (last > next) {
                const int node = chart_node(v, qa, qb, qc);
                if (node >= 0) {
                    corners_put(out, node, last - next);
                }
            }
            last = next;
            if (step < 3) {
                qa += axis_now == 0 ? 1 : 0;
                qb += axis_now == 1 ? 1 : 0;
                qc += axis_now == 2 ? 1 : 0;
            }
        }
        return true;
    }

    // The bins a direction falls on (Chart::interpolate) and their weights, in order: up to 4 for the native squares, 3 for the octahedron.
    struct Bins {
        int bin[4];
        float weight[4];
        int count;
    };

    BCU_FN void bins_add(Bins* b, int bin, float weight) {
        const int u = b->count;
        b->bin[0] = u == 0 ? bin : b->bin[0];
        b->weight[0] = u == 0 ? weight : b->weight[0];
        b->bin[1] = u == 1 ? bin : b->bin[1];
        b->weight[1] = u == 1 ? weight : b->weight[1];
        b->bin[2] = u == 2 ? bin : b->bin[2];
        b->weight[2] = u == 2 ? weight : b->weight[2];
        b->bin[3] = u == 3 ? bin : b->bin[3];
        b->weight[3] = u == 3 ? weight : b->weight[3];
        b->count = u + 1;
    }

    // The place n of the bins (a select, not an index: the bins live in registers).
    BCU_FN void bins_at(const Bins& b, int n, int* bin, float* weight) {
        *bin = n == 0 ? b.bin[0] : (n == 1 ? b.bin[1] : (n == 2 ? b.bin[2] : b.bin[3]));
        *weight = n == 0 ? b.weight[0] : (n == 1 ? b.weight[1] : (n == 2 ? b.weight[2] : b.weight[3]));
    }

    BCU_FN void octahedron_bin(const ChartView& v, float3 w, Bins* b, int x, int y, float weight) {
        const int n = v.n, z = n - x - y;
        if (!(weight > 0.0f) || z < 0) {
            return;
        }
        const int sx = w.x < 0.0f ? -x : x, sy = w.y < 0.0f ? -y : y, sz = w.z < 0.0f ? -z : z;
        bins_add(b, v.index[((sx + n) * (2 * n + 1) + sy + n) * 2 + (sz < 0 ? 1 : 0)], weight);
    }

    BCU_FN Bins bins_of(const ChartView& v, float3 w) {
        Bins b{};
        if (v.n == 0) {
            if (!(dot(w, v.m) > 0.0f)) {
                return b;
            }
            const float2 t = disc_to_square(make2(dot(w, v.t1), dot(w, v.t2)));
            const float kf = static_cast<float>(v.k);
            const float u = fminf(fmaxf(t.x * kf - 0.5f, 0.0f), kf - 1.0f);
            const float vv = fminf(fmaxf(t.y * kf - 0.5f, 0.0f), kf - 1.0f);
            const int i = static_cast<int>(u), j = static_cast<int>(vv);
            const float a = u - static_cast<float>(i), c = vv - static_cast<float>(j);
            bins_add(&b, i + v.k * j, 1.0f - fmaxf(a, c));
            if (a > c) {
                bins_add(&b, i + 1 + v.k * j, a - c);
            }
            if (c > a) {
                bins_add(&b, i + v.k * (j + 1), c - a);
            }
            if (fminf(a, c) > 0.0f) {
                bins_add(&b, i + 1 + v.k * (j + 1), fminf(a, c));
            }
            return b;
        }
        const float l = fabsf(w.x) + fabsf(w.y) + fabsf(w.z);
        if (!(l > 0.0f)) {
            return b;
        }
        const int n = v.n;
        const float nf = static_cast<float>(n);
        const float u = fminf(nf, nf * fabsf(w.x) / l);
        const float vv = fminf(nf - u, nf * fabsf(w.y) / l);
        const int i = static_cast<int>(u), j = static_cast<int>(vv);
        const float a = u - static_cast<float>(i), c = vv - static_cast<float>(j);
        // The three vertices of the triangle the point is in, as x, y, weight (a vertex of no weight, or past the equator by round-off, adds nothing).
        if (a + c <= 1.0f || i + j + 1 >= n) {
            octahedron_bin(v, w, &b, i, j, 1.0f - a - c);
            octahedron_bin(v, w, &b, i + 1, j, a);
            octahedron_bin(v, w, &b, i, j + 1, c);
        } else {
            octahedron_bin(v, w, &b, i + 1, j + 1, a + c - 1.0f);
            octahedron_bin(v, w, &b, i + 1, j, 1.0f - c);
            octahedron_bin(v, w, &b, i, j + 1, 1.0f - a);
        }
        return b;
    }

    // What the chart reads for a set of bins, by one loop and one copy of the blend of Chart::query: for each bin the sum over the simplex's nodes of weight x the light of the
    // bin (the arriving rows, or the leaving rows) and the weight of the nodes that have mass in it, then (weight of the bin / mass) times the light. `scale` is the term's weight
    // of an arriving direction (its light is also scaled by it) or 1 for the leaving one. `any` is set where a bin had mass and the term's weight is not zero (arriving), `total`
    // takes the weights of the bins that had mass (leaving).
    struct ChartRead {
        float3 sum;
        float total;
        bool any;
    };

    BCU_FN ChartRead chart_read(const ChartView& v, const Corners& c, float3 direction, float3 term_weight, bool leaving, ChartRead r) {
        if (!leaving && term_weight.x == 0.0f && term_weight.y == 0.0f && term_weight.z == 0.0f) {
            return r;
        }
        const Bins bins = bins_of(v, direction);
        const float* rows = leaving ? v.bin_out : v.bin_in;
        float3 sum = make3(0.0f, 0.0f, 0.0f);
        float total = 0.0f;
        bool any = false;
        #pragma unroll 1
        for (int n = 0; n < bins.count; ++n) {
            int bin;
            float bin_weight;
            bins_at(bins, n, &bin, &bin_weight);
            float3 f = make3(0.0f, 0.0f, 0.0f);
            float mass = 0.0f;
            #pragma unroll 1
            for (int i = 0; i < c.used; ++i) {
                const long long at = 4 * (static_cast<long long>(c.node[i]) * v.directions + bin);
                if (!(v.bin_in[at + 3] > 0.0f)) {
                    continue;
                }
                const float w = c.weight[i];
                mass += w;
                const float* b = rows + at;
                if (b[0] != 0.0f || b[1] != 0.0f || b[2] != 0.0f) {
                    f = f + w * make3(b[0], b[1], b[2]);
                }
            }
            if (mass > 0.0f) {
                const float s = bin_weight / mass;
                if (leaving) {
                    sum = sum + s * f;
                    total += bin_weight;
                } else {
                    sum = sum + make3(s * term_weight.x * f.x, s * term_weight.y * f.y, s * term_weight.z * f.z);
                    any = true;
                }
            }
        }
        r.sum = r.sum + sum;
        r.total += total;
        r.any = r.any || any;
        return r;
    }

}  // namespace bcu
