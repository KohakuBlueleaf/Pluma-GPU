// The Field reader's surface value (backend/read/spatial/project.inc SurfaceTable::Fit::value, spatial/fit.cpp Grid::visit):
// the quadratic B-spline blend of the nodes' local affine fits at a point, cut at zero, read from a surface table (`surf.field.*`, `surf.*`).
#pragma once
#include "src/read/physics/scene.cuh"

namespace bcu {

    namespace fit_col {
        // surf.field.node.f: mass centre(3) mean(3) limit(3) gradient(3x3 [i][channel])
        constexpr int MASS = 0, CENTRE = 1, MEAN = 4, LIMIT = 7, GRADIENT = 10, NODE = 19;
        constexpr int INDEX_LIMIT = 10000000;
    }  // namespace fit_col

    // The fit of the term (cell, arrival j); -1 where the table has none (terms are sorted by cell, then arrival).
    BCU_FN int fit_of_term(const FitTable& s, int cell, int j) {
        int lo = 0, hi = s.terms;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            const int c = s.term_i[2 * mid], a = s.term_i[2 * mid + 1];
            if (c < cell || (c == cell && a < j)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < s.terms && s.term_i[2 * lo] == cell && s.term_i[2 * lo + 1] == j) {
            return s.term_fit[lo];
        }
        return -1;
    }

    // The lattice coordinate of x along an axis: piecewise linear through the knots (x, lattice), x / pitch with fewer than two.
    BCU_FN float lattice_of(const float* knots, int count, float x, float pitch) {
        if (count < 2) {
            return x / pitch;
        }
        int j = 1;
        while (j + 1 < count && knots[2 * j] < x) {
            ++j;
        }
        const float a = knots[2 * (j - 1)], b = knots[2 * (j - 1) + 1], c = knots[2 * j], d = knots[2 * j + 1];
        return b + (x - a) * ((d - b) / (c - a));
    }

    // The value of fit `fit` at the point q of the cell's frame; false where the fit holds no mass there.
    BCU_FN bool surface_value(const FitTable& s, int fit, float3 q, float3* value) {
        const float pitch = s.f[4 * fit];
        const float3 origin = make3(s.f[4 * fit + 1], s.f[4 * fit + 2], s.f[4 * fit + 3]);
        const float3 x = make3((q.x - origin.x) / pitch, (q.y - origin.y) / pitch, (q.z - origin.z) / pitch);
        const float qs[3] = {q.x, q.y, q.z}, xs[3] = {x.x, x.y, x.z};
        const int* header = s.i + 8 * fit;
        const int low[3] = {header[2], header[3], header[4]}, size[3] = {header[5], header[6], header[7]};
        float u[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float* knots = k == 0 ? s.knots0 : (k == 1 ? s.knots1 : s.knots2);
            const int* first = k == 0 ? s.knots0_first : (k == 1 ? s.knots1_first : s.knots2_first);
            u[k] = lattice_of(knots + 2 * first[fit], first[fit + 1] - first[fit], qs[k], pitch);
            if (!(fabsf(u[k]) <= static_cast<float>(fit_col::INDEX_LIMIT))) {
                return false;
            }
        }
        int base[3];
        float w[3][3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int b = static_cast<int>(floorf(u[k] + 0.5f));
            const float d = u[k] - static_cast<float>(b);
            base[k] = b - low[k];
            w[k][0] = 0.5f * (0.5f - d) * (0.5f - d);
            w[k][1] = 0.75f - d * d;
            w[k][2] = 0.5f * (0.5f + d) * (0.5f + d);
        }
        const float* nodes = s.node + fit_col::NODE * s.node_first[fit];
        float sum[3] = {0.0f, 0.0f, 0.0f};
        float mass = 0.0f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const float weight = w[0][i] * w[1][j] * w[2][k];
                    if (weight == 0.0f) {
                        continue;
                    }
                    if (base[0] + i < 0 || base[1] + j < 0 || base[2] + k < 0 || base[0] + i >= size[0] ||
                        base[1] + j >= size[1] || base[2] + k >= size[2]) {
                        continue;
                    }
                    const float* n = nodes + fit_col::NODE * (((base[0] + i) * size[1] + base[1] + j) * size[2] + base[2] + k);
                    if (!(n[fit_col::MASS] > 0.0f)) {
                        continue;
                    }
                    mass += weight;
                    for (int c = 0; c < 3; ++c) {
                        float delta = 0.0f;
                        for (int a = 0; a < 3; ++a) {
                            delta += (xs[a] - n[fit_col::CENTRE + a]) * n[fit_col::GRADIENT + 3 * a + c];
                        }
                        sum[c] += weight * fmaxf(0.0f, n[fit_col::MEAN + c] + n[fit_col::LIMIT + c] * delta);
                    }
                }
            }
        }
        if (!(mass > 0.0f)) {
            return false;
        }
        *value = make3(sum[0] / mass, sum[1] / mass, sum[2] / mass);
        return isfinite(value->x + value->y + value->z);
    }

}  // namespace bcu
