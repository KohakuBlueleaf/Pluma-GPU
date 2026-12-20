// The lines of a surface event as one list (surface_event.cpp surface_line, surface_lobe, surface_kernel, surface_line_kernel; formula_cell.cpp
// wide_response, wide_set, rays.line; formula_law.cpp split_law). The lines are numbered as the layout says: the base's, the coat's lobe, the straight
// pass, then the field-law line n. A line is a BRANCH (its direction does not depend on its numbers: the straight pass, a mirror's or a glass's lines, a
// lobe too narrow to have a density), a NARROW lobe (a lattice of public slots goes on as lines) or WIDE (the field's: the kernel and the field-law line
// stand for it). The directional stage finds which; every other stage reads the list through the functions here. Compiles for the host and the device.
#pragma once
#include "src/read/physics/response.cuh"

namespace bcu {

    // What the directional stage found for an event: bit i of the narrow part is the line i narrow, bit i of the branch part (8 up) a line that is a branch
    // although it has a density (the field-law line is bit n of the narrow part).
    BCU_FN int lines_mask(int narrow, int branch) { return narrow | (branch << 8); }
    BCU_FN bool line_narrow(int mask, int i) { return ((mask >> i) & 1) != 0; }
    BCU_FN bool line_branch_found(int mask, int i) { return ((mask >> (8 + i)) & 1) != 0; }

    // Whether the base gives the line i a density (a lobe): the coat's lobe and a rough surface's reflections. Every other line of the base is a branch.
    BCU_FN bool line_has_density(const LineLayoutD& layout, int kind, int i) {
        return (layout.coat && i == layout.coat_index) || (kind == SK_ROUGH && i == 0);
    }
    BCU_FN bool line_has_density(const MetSurface& m, int i) { return line_has_density(m.layout, m.kind, i); }

    // Whether the density line i answers a continuous response toward a direction (surface_line_connectable): a rough surface's reflected lobe, the
    // coat's lobe where it is wider than the narrowest one; the straight pass and the field-law line never.
    BCU_FN bool line_connectable(const SceneView& s, const MetSurface& m, int i) {
        if (i < 0 || i >= m.layout.n || (m.layout.straight && i == m.layout.straight_index)) {
            return false;
        }
        if (m.layout.coat && i == m.layout.coat_index) {
            return alpha_of(s, m.coat.roughness) > s.rough_alpha_min;
        }
        return m.kind == SK_ROUGH && i == 0;
    }

    // The line i (< n) is a branch of the event, the field-law line never.
    BCU_FN bool line_is_branch_of(const MetSurface& m, int mask, int i) { return i < m.layout.n && (!line_has_density(m, i) || line_branch_found(mask, i)); }

    // The density lines in order (split_law: the lines that are no branch, then the field-law line n): the k-th, or -1 past the last.
    BCU_FN int density_line(const MetSurface& m, int mask, int k) {
        int seen = 0;
        for (int i = 0; i <= m.layout.n; ++i) {
            if (i == m.layout.n || !line_is_branch_of(m, mask, i)) {
                if (seen == k) {
                    return i;
                }
                ++seen;
            }
        }
        return -1;
    }

    // The number of branches (the public slots before the lattices) and of the narrow lobes' lines in all (per slots a narrow lobe).
    BCU_FN int branch_count(const MetSurface& m, int mask) {
        int count = 0;
        for (int i = 0; i < m.layout.n; ++i) {
            count += line_is_branch_of(m, mask, i) ? 1 : 0;
        }
        return count;
    }

    BCU_FN int narrow_lobes(const MetSurface& m, int mask) {
        int count = 0;
        for (int i = 0; i <= m.layout.n; ++i) {
            if ((i == m.layout.n || !line_is_branch_of(m, mask, i)) && line_narrow(mask, i)) {
                ++count;
            }
        }
        return count;
    }

    // The coverage and the coat's attenuation a base line's weight and value take toward the direction w (the coat's own lobe takes the coverage only).
    BCU_FN float base_scale(const SceneView& s, const MetSurface& m, float3 w) {
        float scale = m.cover;
        const float cosine = dot(w, m.law.m);
        if (m.layout.coat && cosine > 0.0f) {
            scale *= coat_attenuation(s, m.coat, dot(-1.0f * m.along, m.law.m), cosine);
        }
        return scale;
    }

    // 13.4's rule: a direction the law's normal puts on the other side of the geometric surface than its own side is dropped.
    BCU_FN bool direction_dropped(const MetSurface& m, float3 w) { return m.shaded && !same_side(m.side.m, m.law.m, w); }

    // The line's draw scaled as the budgets count it (surface_lobe's raw weight: coverage and coat, no shading rule) and as the line carries it
    // (surface_line: with the shading rule).
    BCU_FN float3 lobe_raw_weight(const SceneView& s, const MetSurface& m, int i, const LobeDraw& d) {
        if (m.layout.coat && i == m.layout.coat_index) {
            return m.cover * d.weight;
        }
        return base_scale(s, m, d.direction) * d.weight;
    }

    BCU_FN float3 lobe_line_weight(const SceneView& s, const MetSurface& m, int i, const LobeDraw& d) {
        if (direction_dropped(m, d.direction)) {
            return make3(0.0f, 0.0f, 0.0f);
        }
        return lobe_raw_weight(s, m, i, d);
    }

    // The flux of the line i by the law's integral of its part of f cos (surface_lobe's budget), the coverage in it.
    BCU_FN float3 lobe_budget(const SceneView& s, const MetSurface& m, int i) {
        const float cos_o = dot(-1.0f * m.along, m.law.m);
        const bool coat = m.layout.coat;
        if (coat && i == m.layout.coat_index) {
            const float flux = cos_o > 0.0f ? m.coat.factor * coat_lobe_albedo(s, m.coat.roughness, cos_o) : 0.0f;
            return make3(m.cover * flux, m.cover * flux, m.cover * flux);
        }
        if (m.lambert) {
            const float kept = coat ? lambert_coated_retained(s, fmaxf(cos_o, 0.0f), m.coat.factor, m.coat.roughness) : 1.0f;
            return (m.cover * kept) * m.base;
        }
        RoughBudgets b{make3(0.0f, 0.0f, 0.0f), make3(0.0f, 0.0f, 0.0f)};
        if (cos_o > 0.0f) {
            b = coat ? rough_budgets_coated(s, m.metallic, m.roughness, m.base, cos_o, m.coat.factor, m.coat.roughness) : rough_budgets(s, m, cos_o);
        }
        return m.cover * (i == m.layout.n ? b.diffuse : b.reflected);
    }

    struct LobeKernel {
        float3 value;
        float density;
    };

    // The field-law line's kernel toward w (surface_kernel): the Lambert surface's, the rough surface's diffuse base; the coverage and the coat's attenuation
    // in the value, the density the cosine's.
    BCU_FN LobeKernel field_kernel(const SceneView& s, const MetSurface& m, const RoughPrepared& law, float3 w) {
        LobeKernel k{make3(0.0f, 0.0f, 0.0f), 0.0f};
        const float cosine = dot(w, m.law.m);
        if (cosine > 0.0f && !direction_dropped(m, w)) {
            if (m.lambert) {
                k.value = (cosine / PI) * m.base;
            } else {
                k.value = cosine * rough_response(s, law, m.law, -1.0f * m.along, w).diffuse;
            }
            k.density = cosine / PI;
        }
        k.value = base_scale(s, m, w) * k.value;
        return k;
    }

    // The continuous response of a density line i < n toward w (surface_line_kernel): the coat's lobe, the rough surface's reflections. The density
    // stays where the value is dropped by the shading rule.
    BCU_FN LobeKernel line_kernel(const SceneView& s, const MetSurface& m, const RoughPrepared& law, int i, float3 w) {
        LobeKernel k{make3(0.0f, 0.0f, 0.0f), 0.0f};
        const float cosine = dot(w, m.law.m);
        const bool dropped = direction_dropped(m, w);
        if (m.layout.coat && i == m.layout.coat_index) {
            const LawResponse r = coat_lobe(s, m.coat, m.law, -1.0f * m.along, w);
            k.density = r.pdf;
            if (r.pdf > 0.0f && !dropped) {
                k.value = (m.cover * cosine) * r.f;
            }
            return k;
        }
        const LawResponse r = rough_response(s, law, m.law, -1.0f * m.along, w);
        k.density = r.pdf;
        if (r.pdf > 0.0f && !dropped) {
            k.value = (base_scale(s, m, w) * cosine) * r.reflected;
        }
        return k;
    }

    // The wide lines of the event (wide_set): the density lines that are not narrow; where there are several, the field-law line stands for nothing
    // (and is left out) when its budget is zero in every channel.
    struct WideSet {
        int line[3];
        int count;
    };

    BCU_FN WideSet wide_set(const SceneView& s, const MetSurface& m, int mask) {
        // (the lines are named one by one, not by an index that depends on the count: a thread keeps them in registers, no array in local memory)
        int line0 = -1, line1 = -1, line2 = -1, count = 0;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = density_line(m, mask, k);
            if (i >= 0 && !line_narrow(mask, i)) {
                line0 = count == 0 ? i : line0;
                line1 = count == 1 ? i : line1;
                line2 = count == 2 ? i : line2;
                ++count;
            }
        }
        if (count > 1) {
            const float3 b = lobe_budget(s, m, m.layout.n);
            if (!(b.x > 0.0f || b.y > 0.0f || b.z > 0.0f)) {
                // (the field-law line, n, is the last of the lines)
                if (count == 3 && line2 == m.layout.n) {
                    line2 = -1;
                    count = 2;
                } else if (count == 2 && line1 == m.layout.n) {
                    line1 = -1;
                    count = 1;
                }
            }
        }
        WideSet w;
        w.line[0] = line0;
        w.line[1] = line1;
        w.line[2] = line2;
        w.count = count;
        return w;
    }

    // The kernel of the wide part (wide_response): the sum of the wide lines' responses toward w, and the mean of their densities.
    BCU_FN LobeKernel wide_kernel(const SceneView& s, const MetSurface& m, const RoughPrepared& law, const WideSet& wide, float3 w) {
        LobeKernel out{make3(0.0f, 0.0f, 0.0f), 0.0f};
        for (int k = 0; k < wide.count; ++k) {
            const LobeKernel t = wide.line[k] == m.layout.n ? field_kernel(s, m, law, w) : line_kernel(s, m, law, wide.line[k], w);
            out.value = out.value + t.value;
            out.density += t.density;
        }
        if (wide.count > 0) {
            out.density /= static_cast<float>(wide.count);
        }
        return out;
    }

}  // namespace bcu
