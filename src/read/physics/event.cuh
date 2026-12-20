// The camera event of a rough surface as the cell's answer builds it (frontend/triangles/surface_event.cpp met_surface and
// own_line, frontend/formula/formula_law.cpp respond_by_scale): the law's frame, the lattice of draws of each lobe and
// the lobes that are narrow (the lines the sharp part carries). A keyed number is the CPU's (core/keyed.hpp).
#pragma once
#include "src/read/physics/coat.cuh"
#include "src/read/physics/law.cuh"
#include "src/read/physics/layout.cuh"
#include "src/read/physics/material.cuh"
#include "src/read/physics/normal_map.cuh"
#include "src/read/physics/patch.cuh"

namespace bcu {

    // The uniform number in [0, 1) of the key (stream, sample, event, purpose): the top bits of the hash, 24 of them.
    BCU_FN float keyed_uniform(std::uint64_t stream, std::uint64_t sample, std::uint64_t event, std::uint64_t purpose) {
        std::uint64_t h = mix64(stream);
        h = mix64(h ^ sample);
        h = mix64(h ^ event);
        h = mix64(h ^ purpose);
        return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
    }

    constexpr std::uint64_t PURPOSE_LOBE = 7;
    // What a number of the read decides (reader.cpp), with the event's key.
    constexpr std::uint64_t PURPOSE_LINE = 100;           // + 2 i
    constexpr std::uint64_t PURPOSE_CONNECTION = 1000;    // + 2 k
    constexpr std::uint64_t PURPOSE_POINTS = 2000;        // + 2 k
    constexpr std::uint64_t PURPOSE_LATTICE = 3000;       // + 0, 1
    constexpr std::uint64_t PURPOSE_LATTICE_U = 41, PURPOSE_LATTICE_V = 42;  // the shift of a narrow lobe's lattice
    constexpr std::uint64_t PURPOSE_LATTICE_PICK = 3100;  // which line of a lobe's lattice goes on

    // The bits of a float as the CPU's `bits(Real)` makes them: the low 32 bits of a word.
    BCU_FN std::uint64_t float_bits(float r) {
        std::uint32_t w;
        __builtin_memcpy(&w, &r, sizeof w);
        return static_cast<std::uint64_t>(w);
    }

    // The point k of the lattice of a lobe's draws (formula_law.cpp lattice_numbers), shifted by NUMBER_SHIFT.
    BCU_FN float2 lattice_numbers(int k, int lattice, float2 shift) {
        const int a = k % lattice, b = k / lattice;
        return make2((static_cast<float>(a) + shift.x) / static_cast<float>(lattice), (static_cast<float>(b) + shift.y) / static_cast<float>(lattice));
    }

    BCU_FN float2 lattice_numbers(int k, int lattice) { return lattice_numbers(k, lattice, make2(0.6180339887498949f, 0.4142135623730951f)); }

    // The surface the camera line met, as the cell's answer holds it.
    struct MetSurface {
        Frame front, side, law;
        float3 point, along;
        bool back, shaded;
        bool lambert;  // the cosine law of weight rho (material not glTF, not a mirror): one lobe
        float cover;   // the coverage the surface's own lines are scaled by (0 at the back of a one-sided surface)
        float metallic, roughness;
        float3 base;
        int material;          // the piece's material
        int kind;              // SurfaceKindD
        LineLayoutD layout;    // the event's ray lines
        Coat coat;             // the clear coat at the point (factor 0 where the material has none)
        std::uint64_t word;  // the handle's word 0: the piece, the side, the flag of a radiance line of a two-sided piece
    };

    // The shading normal at the point (surface_event.cpp shading_normal_at): the interpolated vertex normal of a smooth triangle,
    // then the normal map's; false where there is neither or the result is the front normal itself.
    BCU_FN bool shading_normal_at(const SceneView& s, int triangle, int material, float3 world, float3 front, float3* out) {
        const float* nn = s.tri_normal + 9 * triangle;
        const bool smooth = nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2] > 0.0f;
        const int map = s.material_i[material_col::I * material + material_col::NORMAL_TEXTURE];
        if (!smooth && map < 0) {
            return false;
        }
        const float2 b = triangle_barycentric(s.tri_p + 9 * triangle, world);
        const float w0 = 1.0f - b.x - b.y;
        float3 n = front;
        if (smooth) {
            n = normalize(w0 * make3(nn[0], nn[1], nn[2]) + b.x * make3(nn[3], nn[4], nn[5]) + b.y * make3(nn[6], nn[7], nn[8]));
        }
        if (map >= 0) {
            const float* uv = s.tri_uv + 6 * triangle;
            const float* tg = s.tri_tangent + 9 * triangle;
            const float* tw = s.tri_tangent_w + 3 * triangle;
            const float2 q = make2(w0 * uv[0] + b.x * uv[2] + b.y * uv[4], w0 * uv[1] + b.x * uv[3] + b.y * uv[5]);
            const float3 tangent = w0 * make3(tg[0], tg[1], tg[2]) + b.x * make3(tg[3], tg[4], tg[5]) + b.y * make3(tg[6], tg[7], tg[8]);
            const float sign = w0 * tw[0] + b.x * tw[1] + b.y * tw[2];
            const float3 texel = texture_colour(s, map, q, false);
            n = mapped_normal(tangent_frame(n, tangent, sign, s.tri_p + 9 * triangle, uv), texel,
                              s.material_f[material_col::F * material + material_col::NORMAL_SCALE]);
        }
        *out = n;
        return n.x != front.x || n.y != front.y || n.z != front.z;
    }

    BCU_FN MetSurface met_surface(const SceneView& s, int cell, int piece, bool back, float3 point, float3 world, float3 direction,
                                  float3 base) {
        MetSurface m{};
        const int prow = s.piece_first[cell] + piece;
        const float* fr = s.piece_frame + 9 * prow;
        m.front = Frame{make3(fr[0], fr[1], fr[2]), make3(fr[3], fr[4], fr[5]), make3(fr[6], fr[7], fr[8])};
        m.back = back;
        m.point = point;
        m.along = direction;
        m.side = side_frame(m.front, back);
        const int material = s.piece_mat[prow];
        const float* mf = s.material_f + material_col::F * material;
        m.metallic = mf[material_col::METALLIC];
        m.roughness = mf[material_col::ROUGHNESS];
        m.base = base;
        m.lambert = s.material_i[material_col::I * material + material_col::GLTF] == 0;
        m.material = material;
        m.kind = sharp_kind(s, material);
        m.layout = sharp_layout(s, material);
        // The coverage the surface's lines are scaled by (surface_cover): 0 at the back of a one-sided surface that does not transmit.
        m.cover = surface_cover(s, prow, material, back, m.kind == SK_GLASS || m.kind == SK_FROSTED, world);
        m.coat = m.layout.coat ? coat_at(s, s.piece_tri[prow], material, world) : Coat{0.0f, 0.0f};
        m.law = m.side;
        float3 shading;
        if (shading_normal_at(s, s.piece_tri[prow], material, world, m.front.m, &shading)) {
            const ShadingNormals sn = shading_normals(s, m.side.m, shading, -1.0f * m.along);
            m.shaded = true;
            // The diffuse normal is a Lambert surface's with no coat (a mirror's law is a glossy one: surface_event.cpp met_surface).
            const bool mirror = m.lambert && s.material_i[material_col::I * material + material_col::MIRROR] != 0;
            m.law = frame_about_normal(m.lambert && !mirror && !m.layout.coat ? sn.diffuse : sn.glossy);
        }
        const bool two_sided = s.piece_i[5 * prow + col::PIECE_TWO_SIDED] != 0;
        m.word = static_cast<std::uint64_t>(piece) | (back ? (std::uint64_t(1) << 32) : 0) | (two_sided ? (std::uint64_t(1) << 33) : 0);
        return m;
    }

    // The direction and density of the lobe i of the metallic-roughness law at the lattice point u (own_line, ROUGH). `weigh` false: the weight of a draw of the
    // field-law line is not made (it is zero where line_weight_is_zero says so; the other lines' weights are always made).
    struct LobeDraw {
        float3 direction;
        float density;
        float3 weight;  // the law's own weight of the draw (own_line), before the shading rule and the budget
    };

    // The draw of the line i of the event at the lattice point u (surface_event.cpp own_line and the coat's line of surface_line), before the scale of
    // the coverage, the coat and the shading rule: the coat's lobe (i = coat_index), the base's reflections (i = 0 of a rough surface), or the field-law
    // line (i = n: the Lambert surface's cosine draw of weight rho, the rough surface's diffuse base).
    BCU_FN LobeDraw lobe_draw(const SceneView& s, const MetSurface& m, const RoughPrepared& law, int i, float2 u, bool weigh = true) {
        LobeDraw d;
        const LineLayoutD& L = m.layout;
        if (L.coat && i == L.coat_index) {
            const LawSample draw = coat_lobe_sample(s, m.coat, m.law, -1.0f * m.along, u);
            d.direction = draw.direction;
            d.density = draw.pdf;
            d.weight = draw.weight;
        } else if (m.lambert) {
            // The Lambert surface's one line: the cosine draw of weight rho (surface_event.cpp own_line, LAMBERT).
            d.direction = m.shaded ? lambert_direction(m.law, false, u) : lambert_direction(m.front, m.back, u);
            d.density = dot(d.direction, m.law.m) / PI;
            d.weight = m.base;
        } else if (i != L.n) {
            const float lobe = keyed_uniform(m.word, float_bits(u.x), float_bits(u.y), PURPOSE_LOBE);
            const LawSample draw = rough_sample(s, law, m.law, -1.0f * m.along, lobe, u);
            d.direction = draw.direction;
            d.density = draw.pdf;
            d.weight = make3(0.0f, 0.0f, 0.0f);
            if (draw.pdf > 0.0f) {
                // The ray line carries the law's reflected part, f - f_d, made as a sum of its own terms (the sample's response, made once).
                const float cosine = dot(draw.direction, m.law.m);
                d.weight = (cosine / draw.pdf) * draw.reflected;
            }
        } else {
            d.direction = m.shaded ? lambert_direction(m.law, false, u) : lambert_direction(m.front, m.back, u);
            d.density = dot(d.direction, m.law.m) / PI;
            d.weight = make3(0.0f, 0.0f, 0.0f);
            if (weigh && dot(d.direction, m.law.m) > 0.0f) {
                d.weight = PI * rough_response(s, law, m.law, -1.0f * m.along, d.direction).diffuse;
            }
        }
        return d;
    }

    // What the lattice of a lobe's draws projects (formula_law.cpp lobe_projected_angle): the sums over the draws that have a density.
    struct LobeSums {
        float sum, weighted_cosine;
        int count;
    };

    BCU_FN void add_draw(LobeSums* l, const LobeDraw& d, float3 axis) {
        if (!(d.density > 0.0f)) {
            return;
        }
        const bool along = dot(axis, axis) > 0.0f;
        l->sum += d.density;
        l->weighted_cosine += d.density * (along ? fabsf(dot(d.direction, axis)) : 1.0f);
        l->count += 1;
    }

    // The solid angle the draws project on the axis: 0 where no draw has a density.
    BCU_FN float projected_angle(const LobeSums& l) {
        if (l.count == 0 || !(l.sum > 0.0f)) {
            return 0.0f;
        }
        const float solid_angle = static_cast<float>(l.count) / l.sum;
        return solid_angle * (l.weighted_cosine / l.sum);
    }

    // A lobe whose lattice of draws spans less than one direction square of the cell's K x K.
    BCU_FN bool is_narrow(const LobeSums& l, int K) {
        const float projected = projected_angle(l);
        return projected > 0.0f && projected < PI / static_cast<float>(K * K);
    }

    // Whether the line i is a branch: its draws at two numbers are one direction (no density).
    BCU_FN bool line_is_branch(const SceneView& s, const MetSurface& m, const RoughPrepared& law, int i) {
        const LobeDraw a = lobe_draw(s, m, law, i, make2(0.3f, 0.7f)), b = lobe_draw(s, m, law, i, make2(0.8f, 0.2f));
        return a.direction.x == b.direction.x && a.direction.y == b.direction.y && a.direction.z == b.direction.z;
    }

}  // namespace bcu
