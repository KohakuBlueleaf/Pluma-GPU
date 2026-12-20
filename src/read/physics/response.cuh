// The response row of an event on a patch of squares (frontend/formula/formula_cell.cpp, the density lines; formula_law.cpp
// stored_weights; frontend/formula/formula_patches.cpp tent): the lobes' lattices of draws with the weights stored for the
// law's budgets, each put by the tent of its direction on the arriving squares of the patch it leaves to. The row is read at once:
// the weight of an item times the solved product, never stored.
#pragma once
#include "src/read/physics/event.cuh"
#include "src/read/physics/read_products.cuh"

namespace bcu {

    // The albedos of the law's two parts at cos_o (rough_budgets): the reflections' (specular and multiple scattering) and the diffuse base's.
    struct RoughBudgets {
        float3 reflected, diffuse;
    };

    BCU_FN RoughBudgets rough_budgets(const SceneView& s, const MetSurface& m, float cos_o) {
        if (m.lambert) {
            // A Lambert surface keeps rho of what arrives (cover 1, no coat) in its one lobe.
            return RoughBudgets{m.base, make3(0.0f, 0.0f, 0.0f)};
        }
        const RoughLayers l = layers_of(s, m.metallic, m.roughness, m.base);
        const TermAlbedos t = term_albedos(l, layer_albedo(s, cos_o, l.roughness));
        return RoughBudgets{t.specular + t.scatter, t.diffuse};
    }

    // The trilinear value of a coat table at the axes' coordinates (material/gltf.cpp trilinear): index (coat roughness * N + roughness) * N + cosine.
    BCU_FN float table_trilinear(const float* t, float x, float y, float z) {
        const int i = min(LAW_NODES - 2, static_cast<int>(x)), j = min(LAW_NODES - 2, static_cast<int>(y)), k = min(LAW_NODES - 2, static_cast<int>(z));
        const float fx = x - static_cast<float>(i), fy = y - static_cast<float>(j), fz = z - static_cast<float>(k);
        const auto at = [&](int a, int b, int c) { return t[(c * LAW_NODES + b) * LAW_NODES + a]; };
        float v = 0.0f;
        for (int c = 0; c < 2; ++c) {
            const float wc = c == 0 ? 1.0f - fz : fz;
            for (int b = 0; b < 2; ++b) {
                const float wb = b == 0 ? 1.0f - fy : fy;
                v += wc * wb * ((1.0f - fx) * at(i, j + b, k + c) + fx * at(i + 1, j + b, k + c));
            }
        }
        return v;
    }

    // The albedos of the law's two parts under a clear coat of factor k and roughness rc (rough_budgets_coated): the tables' means of what the coat leaves.
    BCU_FN RoughBudgets rough_budgets_coated(const SceneView& s, float metallic, float roughness, float3 base, float cos_o, float k, float rc) {
        const RoughLayers l = layers_of(s, metallic, roughness, base);
        const LayerAlbedo a = layer_albedo(s, cos_o, l.roughness);
        const TermAlbedos t = term_albedos(l, a);
        if (!(k > 0.0f)) {
            return RoughBudgets{t.specular + t.scatter, t.diffuse};
        }
        const float x = table_axis(cos_o), y = table_axis(l.roughness), z = table_axis(rc);
        const float a1 = a.a1 - k * table_trilinear(s.coat_m1, x, y, z), a5 = a.a5 - k * table_trilinear(s.coat_m5, x, y, z);
        const float3 metal_ss = (a1 - a5) * l.base + make3(a5, a5, a5);
        const float3 dielectric_ss = (a1 - a5) * l.f0_dielectric + make3(a5, a5, a5);
        const float3 specular = l.metallic * metal_ss + (1.0f - l.metallic) * dielectric_ss;
        const float scatter_kept = 1.0f - k * table_trilinear(s.coat_scatter, x, y, z);
        const float diffuse_kept = 1.0f - k * table_trilinear(s.coat_diffuse, x, y, z);
        RoughBudgets out{specular + scatter_kept * t.scatter, diffuse_kept * t.diffuse};
        // The law passes at most all it receives: the coat's lobe k E_c and the base's two budgets add to at most 1 in every channel.
        const float coat = k * coat_lobe_albedo(s, rc, cos_o);
        float* r[3] = {&out.reflected.x, &out.reflected.y, &out.reflected.z};
        float* d[3] = {&out.diffuse.x, &out.diffuse.y, &out.diffuse.z};
        for (int c = 0; c < 3; ++c) {
            const float room = fmaxf(0.0f, 1.0f - coat), sum = *r[c] + *d[c];
            if (sum > room && sum > 0.0f) {
                *r[c] *= room / sum;
                *d[c] *= room / sum;
            }
        }
        return out;
    }

    // What a Lambert base keeps under the coat (lambert_coated_retained): 1 - k times the table's mean over the cosine and the coat roughness.
    BCU_FN float lambert_coated_retained(const SceneView& s, float cos_o, float k, float rc) {
        if (!(k > 0.0f)) {
            return 1.0f;
        }
        const float x = table_axis(cos_o), z = table_axis(rc);
        const int i = min(LAW_NODES - 2, static_cast<int>(x)), j = min(LAW_NODES - 2, static_cast<int>(z));
        const float fx = x - static_cast<float>(i), fz = z - static_cast<float>(j);
        const auto at = [&](int a, int b) { return s.coat_lambert[b * LAW_NODES + a]; };
        const float mean = (1.0f - fz) * ((1.0f - fx) * at(i, j) + fx * at(i + 1, j)) + fz * ((1.0f - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
        return 1.0f - k * mean;
    }

    // The bilinear tent of the direction over the squares of the patch (PatchSet::tent for an arriving state): `body(state, weight)` for each state with a positive weight,
    // in the order of the squares (rows, then columns); a uniform patch has its one state.
    template <class F>
    BCU_FN void for_each_tent(const SceneView& s, int cell, int patch, float3 away, F&& body) {
        const int row = s.patch_first[cell] + patch;
        const int* pi = s.patch_i + patch_col::I * row;
        const int first = pi[patch_col::ARRIVING_FIRST];
        if (pi[patch_col::UNIFORM] != 0) {
            body(first, 1.0f);
            return;
        }
        const float* pf = s.patch_f + patch_col::F * row;
        const float3 t1 = make3(pf[patch_col::T1], pf[patch_col::T1 + 1], pf[patch_col::T1 + 2]);
        const float3 t2 = make3(pf[patch_col::T2], pf[patch_col::T2 + 1], pf[patch_col::T2 + 2]);
        const float3 m = make3(pf[patch_col::M], pf[patch_col::M + 1], pf[patch_col::M + 2]);
        if (!(dot(away, m) > 0.0f)) {
            return;
        }
        const int K = s.patchset_i[5 * cell + 1];
        const float2 sq = disc_to_square(make2(dot(away, t1), dot(away, t2)));
        // The two squares an axis's coordinate lies between and their weights.
        const auto axis = [&](float coordinate, int* i0, int* i1, float* w0, float* w1) {
            const float x = coordinate * static_cast<float>(K) - 0.5f;
            const int j0 = static_cast<int>(floorf(x));
            const float f = x - static_cast<float>(j0);
            *i0 = min(max(j0, 0), K - 1);
            *i1 = min(max(j0 + 1, 0), K - 1);
            if (j0 < 0) {
                *w0 = 0.0f;
                *w1 = 1.0f;
            } else if (j0 + 1 > K - 1) {
                *w0 = 1.0f;
                *w1 = 0.0f;
            } else {
                *w0 = 1.0f - f;
                *w1 = f;
            }
        };
        int ix0, ix1, iy0, iy1;
        float wx0, wx1, wy0, wy1;
        axis(sq.x, &ix0, &ix1, &wx0, &wx1);
        axis(sq.y, &iy0, &iy1, &wy0, &wy1);
        const auto corner = [&](int ix, int iy, float w) {
            if (w > 0.0f) {
                body(first + ix + K * iy, w);
            }
        };
        corner(ix0, iy0, wx0 * wy0);
        corner(ix1, iy0, wx1 * wy0);
        corner(ix0, iy1, wx0 * wy1);
        corner(ix1, iy1, wx1 * wy1);
    }

    // The scale that makes a lobe's lattice carry its budget, channel by channel: a / total where both are positive, else 0
    // (formula_law.cpp stored_weights).
    BCU_FN float3 budget_scale(float3 budget, float3 total) {
        return make3(budget.x > 0.0f && total.x > 0.0f ? budget.x / total.x : 0.0f, budget.y > 0.0f && total.y > 0.0f ? budget.y / total.y : 0.0f,
                     budget.z > 0.0f && total.z > 0.0f ? budget.z / total.z : 0.0f);
    }

    // What a stored draw adds to the arrival (`arrival`: the cell's arriving states, 3 floats a state): its weight times the tent's weights times the arriving field of the squares of the patch
    // the direction leaves to (the patch itself, or the one found on the other side of the piece).
    BCU_FN float3 draw_arrival(const SceneView& s, int cell, int piece, int side, int patch, float3 front_m, float3 point, int K,
                               const float* arrival, int arrival_count, float3 direction, float3 stored, int* items) {
        float3 sum = make3(0.0f, 0.0f, 0.0f);
        if (!(stored.x > 0.0f || stored.y > 0.0f || stored.z > 0.0f)) {
            return sum;
        }
        const int out_side = dot(direction, front_m) >= 0.0f ? 1 : -1;
        const int q = out_side == side ? patch : find_patch(SoloTeam{}, s, cell, piece, out_side, point, -1);
        if (q < 0) {
            return sum;
        }
        const bool uniform = s.patch_i[patch_col::I * (s.patch_first[cell] + q) + patch_col::UNIFORM] != 0;
        const float unit = static_cast<float>(K * K) / PI;
        for_each_tent(s, cell, q, direction, [&](int state, float weight) {
            // `items` counts the row's arriving items (-1 000 000 once one names a state the vector does not hold: the complement row is refused).
            if (state >= arrival_count) {
                *items -= 1000000;
                return;
            }
            *items += 1;
            const float factor = weight * (uniform ? 1.0f / PI : unit);
            const float3 v = make3(arrival[3 * state], arrival[3 * state + 1], arrival[3 * state + 2]);
            sum = sum + make3(factor * stored.x * v.x, factor * stored.y * v.y, factor * stored.z * v.z);
        });
        return sum;
    }

}  // namespace bcu
