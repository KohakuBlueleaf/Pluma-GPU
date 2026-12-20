// The ray lines an event gives that are branches (surface_event.cpp line_layout, own_line, surface_line): the mirror's reflection, the glass's
// reflection and refraction, the straight pass of a partly covered surface. A branch is a line whose direction does not depend on its numbers; the
// lobes (density lines) are the field's, or lattices of lines where narrow. Compiles for the host and the device.
#pragma once
#include "src/read/physics/event.cuh"

namespace bcu {

    // What a line draw is (LineDraw): the direction and the weight; the density is 1 for a branch.
    struct BranchDraw {
        float3 direction, weight;
    };

    // The event the lines are drawn for: the surface (event.cuh) and what its material adds.
    struct SharpEvent {
        MetSurface m;
        LineLayoutD layout;
        int kind, material;
        float pass, ior;
        float3 rho, attenuation;
        float inside_length;
    };

    BCU_FN SharpEvent sharp_event(const SceneView& s, int cell, int piece, bool back, float3 point, float3 world, float3 direction,
                                  float3 base, float inside_length) {
        SharpEvent e{};
        const int prow = s.piece_first[cell] + piece;
        e.material = s.piece_mat[prow];
        e.m = met_surface(s, cell, piece, back, point, world, direction, base);
        e.layout = sharp_layout(s, e.material);
        e.kind = sharp_kind(s, e.material);
        const float* mf = s.material_f + material_col::F * e.material;
        e.rho = base;
        e.ior = mf[material_col::IOR];
        e.attenuation = make3(mf[10], mf[11], mf[12]);
        e.inside_length = inside_length;
        const float coverage = coverage_at(s, s.piece_tri[prow], e.material, world);
        e.pass = e.layout.straight ? 1.0f - coverage : 0.0f;
        return e;
    }

    // The exact unpolarised Fresnel term at cos_i from index n_i into n_t (dielectric.cpp).
    BCU_FN float fresnel_dielectric(float cos_i, float n_i, float n_t) {
        const float sin_t2 = (1.0f - cos_i * cos_i) * (n_i * n_i) / (n_t * n_t);
        if (sin_t2 > 1.0f) {
            return 1.0f;
        }
        const float cos_t = sqrtf(1.0f - sin_t2);
        const float rs = (n_i * cos_i - n_t * cos_t) / (n_i * cos_i + n_t * cos_t);
        const float rp = (n_t * cos_i - n_i * cos_t) / (n_t * cos_i + n_i * cos_t);
        return 0.5f * (rs * rs + rp * rp);
    }

    struct DielectricInterfaceD {
        float fresnel;
        bool total;
        float3 reflected, refracted;
    };

    BCU_FN DielectricInterfaceD dielectric_interface(float3 d, float3 n, float n_i, float n_t) {
        DielectricInterfaceD out{};
        const float cos_i = -dot(d, n);
        out.reflected = d + (2.0f * cos_i) * n;
        const float eta = n_t / n_i;
        const float sin_t2 = (1.0f - cos_i * cos_i) / (eta * eta);
        if (sin_t2 > 1.0f) {
            out.total = true;
            out.fresnel = 1.0f;
            return out;
        }
        const float cos_t = sqrtf(1.0f - sin_t2);
        out.fresnel = fresnel_dielectric(cos_i, n_i, n_t);
        out.refracted = normalize((1.0f / eta) * d + (cos_i / eta - cos_t) * n);
        return out;
    }

    BCU_FN float3 volume_factor(float3 attenuation, float length) {
        return make3(expf(-attenuation.x * length), expf(-attenuation.y * length), expf(-attenuation.z * length));
    }

    // The line i of the event's layout when it is a branch (own_line, surface_line): false for a line that is a lobe (a density line), which this
    // function does not draw.
    BCU_FN bool branch_draw(const SharpEvent& e, int i, BranchDraw* out) {
        const LineLayoutD& L = e.layout;
        const float3 n = e.m.law.m;
        float3 d = make3(0.0f, 0.0f, 0.0f), w = make3(0.0f, 0.0f, 0.0f);
        if (L.straight && i == L.straight_index) {
            out->direction = e.m.along;
            out->weight = make3(e.pass, e.pass, e.pass);
            return true;
        }
        if (L.coat && i == L.coat_index) {
            return false;
        }
        if (e.kind == SK_MIRROR && i == 0) {
            d = e.m.along - (2.0f * dot(e.m.along, n)) * n;
            w = e.rho;
        } else if (e.kind == SK_GLASS && i < 2) {
            const bool inside = e.m.back;
            const DielectricInterfaceD di = dielectric_interface(e.m.along, n, inside ? e.ior : 1.0f, inside ? 1.0f : e.ior);
            const float3 volume = inside ? volume_factor(e.attenuation, e.inside_length) : make3(1.0f, 1.0f, 1.0f);
            if (i == 0) {
                d = di.reflected;
                w = di.fresnel * volume;
            } else {
                d = di.total ? di.reflected : di.refracted;
                if (!di.total) {
                    // The line carries radiance: the refraction's factor of the indices is in its weight.
                    const float n_i = inside ? e.ior : 1.0f, n_t = inside ? 1.0f : e.ior;
                    const float k = (n_i / n_t) * (n_i / n_t);
                    const float3 through = make3(k * sqrtf(e.rho.x), k * sqrtf(e.rho.y), k * sqrtf(e.rho.z));
                    w = (1.0f - di.fresnel) * mul3(through, volume);
                }
            }
        } else {
            return false;
        }
        float scale = e.m.cover;
        // 13.4's rule: a direction the law's normal puts on the other side of the geometric surface than its own is dropped.
        if (e.m.shaded && !same_side(e.m.side.m, e.m.law.m, d)) {
            scale = 0.0f;
        }
        out->direction = d;
        out->weight = scale * w;
        return true;
    }

}  // namespace bcu
