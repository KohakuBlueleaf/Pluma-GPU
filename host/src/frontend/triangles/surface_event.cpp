#include "surface_event.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/common/triangle_barycentric.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/material/clearcoat.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/ggx.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/material/normal_map.hpp"
#include "bolt/material/shading.hpp"
#include "bolt/scene/base_colour.hpp"
#include "texture_channel.hpp"

namespace bolt {

    namespace detail {

        namespace {

            // The fixed point of the handle's direction components: [-1, 1] on 32 bits (2^31 steps).
            constexpr Real FIXED_ONE = 2147483648.0;

            std::uint64_t quantise(Real x) {
                const Real clamped = std::clamp<Real>(x, -1.0, 1.0);
                return static_cast<std::uint64_t>(std::llround((clamped + 1.0) * 0.5 * FIXED_ONE));
            }
            // A barycentric coordinate lies in [0, 1] up to rounding: [-1, 2] on 32 bits.
            std::uint64_t quantise_barycentric(Real b) {
                const Real clamped = std::clamp<Real>(b, -1.0, 2.0);
                return static_cast<std::uint64_t>(std::llround((clamped + 1.0) / 3.0 * FIXED_ONE));
            }
            Real dequantise_barycentric(std::uint64_t q) {
                return static_cast<Real>(q) / FIXED_ONE * 3.0 - 1.0;
            }

            Real dequantise(std::uint64_t q) {
                return static_cast<Real>(q) / FIXED_ONE * 2.0 - 1.0;
            }

            std::uint64_t bits(Real r) {
                std::uint64_t w = 0;
                std::memcpy(&w, &r, sizeof(Real));
                return w;
            }

            // The barycentric weights (of corners 1 and 2) of the point x of the plane of
            // the triangle p.
            Vec2 barycentric(const std::array<Vec3, 3>& p, Vec3 x) {
                return triangle_barycentric(p, x);
            }

            // The material's base colour at the point (the scene's texture where it has
            // one): the one place the kind asks it.
            Colour base_of(const Scene& scene, const RegionContent& content, const Piece& pc, Vec3 point) {
                const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                if (m.base_texture < 0) {
                    return m.rho;
                }
                const Triangle& t = scene.triangles[static_cast<std::size_t>(pc.triangle)];
                const Vec2 b = barycentric(t.p, point + content.origin());
                return base_colour(scene, pc.triangle, {Real(1.0 - b.x - b.y), b.x, b.y});
            }

            // The diffuse base f_d(wo, wi) of the metallic-roughness law (the header): the law's
            // own diffuse term (13.1), made as a term and never as a difference of two
            // evaluations.
            Colour diffuse_base(const Material& m, const Frame& side, Vec3 wo, Vec3 wi) {
                return rough_response(m, side, wo, wi).diffuse;
            }
            Colour diffuse_base(const RoughPrepared& law, const Frame& side, Vec3 wo, Vec3 wi) {
                return rough_response(law, side, wo, wi).diffuse;
            }

        }  // namespace

        SurfaceKind surface_kind(const Material& m) {
            if (m.gltf && m.transmission > 0.0) {
                if (is_smooth_dielectric(m)) {
                    return SurfaceKind::GLASS;
                }
                if (is_rough_dielectric(m)) {
                    return SurfaceKind::FROSTED;
                }
                throw std::invalid_argument("a transmitting surface that is neither the smooth nor the frosted "
                                            "dielectric is not built");
            }
            return m.gltf ? SurfaceKind::ROUGH : (m.mirror ? SurfaceKind::MIRROR : SurfaceKind::LAMBERT);
        }

        bool transmits(SurfaceKind kind) {
            return kind == SurfaceKind::GLASS || kind == SurfaceKind::FROSTED;
        }

        int ray_line_count(SurfaceKind kind) {
            switch (kind) {
                case SurfaceKind::LAMBERT:
                    return 0;
                case SurfaceKind::GLASS:
                    return 2;
                default:
                    return 1;
            }
        }

        LineLayout line_layout(const Material& m) {
            LineLayout l;
            const SurfaceKind kind = surface_kind(m);
            if (m.coat.present() && kind != SurfaceKind::LAMBERT && kind != SurfaceKind::ROUGH) {
                throw std::invalid_argument("a clear coat over a mirror or a dielectric is not built");
            }
            l.base = ray_line_count(kind);
            l.coat = m.coat.present();
            l.straight = m.opacity.partial();
            int next = l.base;
            if (l.coat) {
                l.coat_index = next++;
            }
            if (l.straight) {
                l.straight_index = next++;
            }
            l.n = next;
            return l;
        }

        int event_lines(const Material& m) {
            return line_layout(m).n;
        }

        namespace {

            // The texture coordinates of the point of a piece (the parent's, by its barycentrics).
            Vec2 uv_at(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point) {
                const Triangle& t = scene.triangles[static_cast<std::size_t>(pc.triangle)];
                const Vec2 b = barycentric(t.p, point + origin);
                return (1.0 - b.x - b.y) * t.uv[0] + b.x * t.uv[1] + b.y * t.uv[2];
            }

            // The clear coat of a material at a point: its factor and roughness, each times
            // its texture's channel there.
            Coat coat_of(const Scene& scene, const Material& m, const Piece& pc, Vec3 origin, Vec3 point) {
                Coat c{m.coat.factor, m.coat.roughness};
                if (m.coat.factor_texture >= 0 || m.coat.roughness_texture >= 0) {
                    const Vec2 uv = uv_at(scene, pc, origin, point);
                    if (m.coat.factor_texture >= 0) {
                        c.factor *= texture_channel(scene.textures[static_cast<std::size_t>(m.coat.factor_texture)], uv,
                                                    Channel::RED);
                    }
                    if (m.coat.roughness_texture >= 0) {
                        c.roughness *= texture_channel(
                            scene.textures[static_cast<std::size_t>(m.coat.roughness_texture)], uv, Channel::GREEN);
                    }
                }
                return c;
            }

            // The shading normal of a point (13.4, 13.7), in the front's orientation: the
            // interpolated vertex normal where the triangle is smooth, carried through the
            // material's normal map where it has one. `front` the triangle's front normal. False
            // where the triangle is flat and has no map, or where the result is the front
            // normal itself (a flat map, no frame): the point has no shading normal and its
            // event is the unshaded one, bit for bit.
            bool shading_normal_at(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point, Vec3 front,
                                   Vec3* out) {
                const Triangle& t = scene.triangles[static_cast<std::size_t>(pc.triangle)];
                const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
                if (!t.smooth() && !m.normal.present()) {
                    return false;
                }
                const Vec2 b = barycentric(t.p, point + origin);
                const Real w0 = 1.0 - b.x - b.y;
                Vec3 n = front;
                if (t.smooth()) {
                    n = normalize(w0 * t.normal[0] + b.x * t.normal[1] + b.y * t.normal[2]);
                }
                if (m.normal.present()) {
                    const Vec2 uv = w0 * t.uv[0] + b.x * t.uv[1] + b.y * t.uv[2];
                    const Vec3 tangent = w0 * t.tangent[0] + b.x * t.tangent[1] + b.y * t.tangent[2];
                    const Real sign = w0 * t.tangent_w[0] + b.x * t.tangent_w[1] + b.y * t.tangent_w[2];
                    const Texture& tex = scene.textures[static_cast<std::size_t>(m.normal.texture)];
                    const Colour texel{texture_channel(tex, uv, Channel::RED), texture_channel(tex, uv, Channel::GREEN),
                                       texture_channel(tex, uv, Channel::BLUE)};
                    n = mapped_normal(tangent_frame(n, tangent, sign, t.p, t.uv), texel, m.normal.scale);
                }
                *out = n;
                return n.x != front.x || n.y != front.y || n.z != front.z;
            }

        }  // namespace

        Real surface_cover(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point, bool back) {
            const Material& m = scene.materials[static_cast<std::size_t>(pc.material)];
            const bool dead = back && !scene.triangles[static_cast<std::size_t>(pc.triangle)].two_sided &&
                              !transmits(surface_kind(m));
            return dead ? 0.0 : coverage_at(scene, pc, origin, point);
        }

        Real coverage_at(const Scene& scene, const Piece& pc, Vec3 origin, Vec3 point) {
            const OpacityLaw& law = scene.materials[static_cast<std::size_t>(pc.material)].opacity;
            if (!law.partial()) {
                return 1.0;
            }
            Real alpha = law.factor;
            if (law.texture >= 0) {
                alpha = surface_alpha(law, texture_channel(scene.textures[static_cast<std::size_t>(law.texture)],
                                                           uv_at(scene, pc, origin, point), Channel::ALPHA));
            }
            return coverage(law, alpha);
        }

        namespace {
            // The chain lives in bits 40 to 62 of word 0 (the top bit tells a medium's handle).
            constexpr int CHAIN_SHIFT = 40;
            // Bit 34 of word 0: the handle holds the arriving direction WHOLE (pack_surface).
            constexpr std::uint64_t EXACT_ARRIVAL = std::uint64_t(1) << 34;
            constexpr std::uint64_t CHAIN_MASK = (std::uint64_t(1) << 23) - 1;
            // The layout of such a handle: word 0 holds the piece in its low 24 bits, the side in bit 32,
            // the flag in bit 34 and the two barycentric coordinates on 18 bits each (the low 8 bits of
            // the first in bits 24 to 31, its high 10 in bits 35 to 44, the second in bits 45 to 62; bit
            // 63, the medium's flag, stays 0); words 1 to 3 hold the three components of the arriving
            // direction as the Reals they were given. The coordinates lie in [-1/16, 17/16].
            constexpr std::uint64_t EXACT_PIECE_MASK = (std::uint64_t(1) << 24) - 1;
            constexpr std::uint64_t BARY_STEPS = (std::uint64_t(1) << 18) - 1;
            constexpr Real BARY_LOW = -0.0625, BARY_SPAN = 1.125;
            std::uint64_t quantise_bary18(Real b) {
                const Real clamped = std::clamp<Real>(b, BARY_LOW, BARY_LOW + BARY_SPAN);
                return static_cast<std::uint64_t>(
                    std::llround((clamped - BARY_LOW) / BARY_SPAN * static_cast<Real>(BARY_STEPS)));
            }
            Real dequantise_bary18(std::uint64_t q) {
                return BARY_LOW + static_cast<Real>(q) / static_cast<Real>(BARY_STEPS) * BARY_SPAN;
            }
        }  // namespace

        int chain_of(const Handle& handle) {
            if ((handle.word[0] & EXACT_ARRIVAL) != 0) {
                return 0;  // a surface that passes straight is no body: the chain bits are the coordinates'
            }
            return static_cast<int>((handle.word[0] >> CHAIN_SHIFT) & CHAIN_MASK);
        }

        Handle pack_surface(const Piece& pc, int piece, bool back, Vec3 point, Vec3 along, bool radiance,
                            Real inside_length, int chain, bool exact_arrival) {
            const Vec2 b = barycentric(pc.p, point);
            Handle h;
            h.word[0] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(piece)) |
                        (back ? (std::uint64_t(1) << 32) : 0) |
                        ((static_cast<std::uint64_t>(std::max(chain, 0)) & CHAIN_MASK) << CHAIN_SHIFT);
            // A surface that lets a line pass straight (a partly covered surface) hands the line on
            // in the direction it was GIVEN: the three components, bit for bit (the pass contract:
            // the walk takes a continuation for a pass only if its three components equal the
            // arriving line's). The handle then keeps the arriving direction WHOLE, as the three
            // Reals it was given (words 1 to 3), never quantised and rebuilt from a frame; the
            // piece and the point (barycentric coordinates on 18 bits each: 4e-6 of the triangle,
            // in its plane) share word 0.
            if (exact_arrival && chain <= 0 && static_cast<std::uint64_t>(piece) <= EXACT_PIECE_MASK) {
                const std::uint64_t qx = quantise_bary18(b.x), qy = quantise_bary18(b.y);
                h.word[0] = (static_cast<std::uint64_t>(piece) & EXACT_PIECE_MASK) | ((qx & 0xffu) << 24) |
                            (back ? (std::uint64_t(1) << 32) : 0) | EXACT_ARRIVAL | ((qx >> 8) << 35) | (qy << 45);
                std::memcpy(&h.word[1], &along.x, sizeof(Real));
                std::memcpy(&h.word[2], &along.y, sizeof(Real));
                std::memcpy(&h.word[3], &along.z, sizeof(Real));
                return h;
            }
            const std::uint64_t arrival = (quantise(dot(along, pc.frame.t1)) << 32) | quantise(dot(along, pc.frame.t2));
            if (!pc.two_sided) {
                std::memcpy(&h.word[1], &b.x, sizeof(Real));
                std::memcpy(&h.word[2], &b.y, sizeof(Real));
                h.word[3] = arrival;
                return h;
            }
            h.word[0] |= radiance ? (std::uint64_t(1) << 33) : 0;
            h.word[1] = (quantise_barycentric(b.x) << 32) | quantise_barycentric(b.y);
            h.word[2] = arrival;
            std::memcpy(&h.word[3], &inside_length, sizeof(Real));
            return h;
        }

        int piece_of(const Handle& handle) {
            if ((handle.word[0] & EXACT_ARRIVAL) != 0) {
                return static_cast<int>(handle.word[0] & EXACT_PIECE_MASK);
            }
            return static_cast<int>(static_cast<std::uint32_t>(handle.word[0]));
        }

        MetSurface met_surface(const Scene& scene, const RegionContent& content, const Handle& handle) {
            MetSurface s;
            s.piece = piece_of(handle);
            s.back = ((handle.word[0] >> 32) & 1u) != 0;
            const Piece& pc = content.pieces()[static_cast<std::size_t>(s.piece)];
            Vec2 b;
            std::uint64_t arrival = handle.word[3];
            const bool exact = (handle.word[0] & EXACT_ARRIVAL) != 0;
            Vec3 given{};
            if (exact) {
                const std::uint64_t w0 = handle.word[0];
                b = {dequantise_bary18(((w0 >> 24) & 0xffu) | (((w0 >> 35) & 0x3ffu) << 8)),
                     dequantise_bary18((w0 >> 45) & BARY_STEPS)};
                std::memcpy(&given.x, &handle.word[1], sizeof(Real));
                std::memcpy(&given.y, &handle.word[2], sizeof(Real));
                std::memcpy(&given.z, &handle.word[3], sizeof(Real));
            } else if (!pc.two_sided) {
                std::memcpy(&b.x, &handle.word[1], sizeof(Real));
                std::memcpy(&b.y, &handle.word[2], sizeof(Real));
            } else {
                b = {dequantise_barycentric(handle.word[1] >> 32),
                     dequantise_barycentric(handle.word[1] & 0xffffffffu)};
                arrival = handle.word[2];
                s.radiance = ((handle.word[0] >> 33) & 1u) != 0;
                std::memcpy(&s.inside_length, &handle.word[3], sizeof(Real));
            }
            s.point = pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]);
            s.front = pc.frame;
            if (exact) {
                s.along = given;  // the direction the line arrived in, as it was given
            } else {
                const Real a = dequantise(arrival >> 32), c = dequantise(arrival & 0xffffffffu);
                const Real z = std::sqrt(std::max<Real>(0.0, 1.0 - a * a - c * c));
                s.along = a * pc.frame.t1 + c * pc.frame.t2 + (s.back ? z : -z) * pc.frame.m;
            }
            s.side = side_frame(pc.frame, s.back);
            s.material = scene.materials[static_cast<std::size_t>(pc.material)];
            s.material.rho = base_of(scene, content, pc, s.point);
            s.kind = surface_kind(s.material);
            s.layout = line_layout(s.material);
            const Real cover = coverage_at(scene, pc, content.origin(), s.point);
            const bool dead =
                s.back && !scene.triangles[static_cast<std::size_t>(pc.triangle)].two_sided && !transmits(s.kind);
            s.cover = dead ? 0.0 : cover;
            s.pass = s.layout.straight ? 1.0 - cover : 0.0;
            if (s.layout.coat) {
                s.coat = coat_of(scene, scene.materials[static_cast<std::size_t>(pc.material)], pc, content.origin(),
                                 s.point);
            }
            // A shading normal (smooth triangle, normal map) gives the law its frame (13.4): the
            // diffuse normal for a Lambert surface with no coat, the glossy one for every other
            // law and the clear coat's lobe (one normal for the law).
            s.law = s.side;
            Vec3 shading;
            if (shading_normal_at(scene, pc, content.origin(), s.point, pc.frame.m, &shading)) {
                const ShadingNormals sn = shading_normals(s.side.m, shading, -1.0 * s.along);
                s.shaded = true;
                s.law = frame_about_normal(s.kind == SurfaceKind::LAMBERT && !s.layout.coat ? sn.diffuse : sn.glossy);
            }
            return s;
        }

        namespace {

            // The surface's own line i (< the base's ray lines, else its field-law line), in the frame
            // of the law's normal.
            // `prepared`: the metallic-roughness law prepared for this event's viewer (rough_prepare), when the caller
            // draws several lines of the same event; none: made here, once for the draw.
            LineDraw own_line(const MetSurface& s, const Handle& handle, int i, Vec2 u,
                              const RoughPrepared* prepared = nullptr) {
                LineDraw d;
                d.origin = s.point;
                const Vec3 n = s.law.m;
                const auto cosine_draw = [&] {
                    d.direction = s.shaded ? lambert_direction(s.law, false, u) : lambert_direction(s.front, s.back, u);
                    d.density = dot(d.direction, n) / PI;
                };
                switch (s.kind) {
                    case SurfaceKind::LAMBERT:
                        cosine_draw();
                        d.weight = s.material.rho;
                        return d;
                    case SurfaceKind::MIRROR:
                        if (i == 0) {
                            d.direction = s.along - (2.0 * dot(s.along, n)) * n;
                            d.weight = s.material.rho;
                            d.density = 1.0;
                        } else {
                            cosine_draw();
                        }
                        return d;
                    case SurfaceKind::GLASS: {
                        const bool inside = s.back;
                        const Real ior = s.material.ior;
                        const DielectricInterface di =
                            dielectric_interface(s.along, n, inside ? ior : 1.0, inside ? 1.0 : ior);
                        const Colour volume =
                            inside ? volume_factor(s.material, s.inside_length) : Colour{1.0, 1.0, 1.0};
                        d.density = 1.0;
                        if (i == 0) {
                            d.direction = di.reflected;
                            d.weight = di.fresnel * volume;
                        } else if (i == 1) {
                            d.direction = di.total ? di.reflected : di.refracted;
                            if (!di.total) {
                                d.weight = ((1.0 - di.fresnel) * refraction_weight(s.material, inside ? ior : 1.0,
                                                                                   inside ? 1.0 : ior, s.radiance)) *
                                           volume;
                            }
                        } else {
                            cosine_draw();
                        }
                        return d;
                    }
                    case SurfaceKind::FROSTED: {
                        if (i != 0) {
                            cosine_draw();
                            return d;
                        }
                        const Real branch = keyed_uniform(handle.word[0], bits(u.x), bits(u.y), PURPOSE_LOBE);
                        const LawSample draw =
                            rough_dielectric_sample(s.material, s.law, s.back, -1.0 * s.along, branch, u, s.radiance);
                        d.direction = draw.direction;
                        d.density = draw.pdf;
                        d.weight =
                            draw.weight * (s.back ? volume_factor(s.material, s.inside_length) : Colour{1.0, 1.0, 1.0});
                        return d;
                    }
                    case SurfaceKind::ROUGH: {
                        const Vec3 wo = -1.0 * s.along;
                        const RoughPrepared made =
                            prepared != nullptr ? RoughPrepared{} : rough_prepare(s.material, s.law, wo);
                        const RoughPrepared& law = prepared != nullptr ? *prepared : made;
                        if (i == 0) {
                            const Real lobe = keyed_uniform(handle.word[0], bits(u.x), bits(u.y), PURPOSE_LOBE);
                            const LawSample draw = rough_sample(law, s.law, wo, lobe, u);
                            d.direction = draw.direction;
                            d.density = draw.pdf;
                            if (draw.pdf > 0.0) {
                                // The ray line carries the law's reflected part, f - f_d, made as a
                                // sum of its own terms (each non-negative): never a difference, so
                                // no rounding clip and no energy added.
                                const Real cosine = dot(draw.direction, n);
                                d.weight =
                                    (cosine / draw.pdf) * rough_response(law, s.law, wo, draw.direction).reflected;
                            }
                            return d;
                        }
                        cosine_draw();
                        if (dot(d.direction, n) > 0.0) {
                            d.weight = PI * diffuse_base(law, s.law, wo, d.direction);
                        }
                        return d;
                    }
                }
                return d;
            }

        }  // namespace

        namespace {
            // Flat textured patches often have identical cosine directions and table coordinates
            // across events. The base colour, viewer and coverage still apply separately at every hit.
            struct CosineGrid {
                Frame frame{};
                Real roughness = 0;
                std::array<Vec2, 16> numbers{};
                std::array<Vec3, 16> directions{};
                std::array<Real, 16> cosines{};
                std::array<LayerAlbedo, 16> albedos{};
                bool valid = false;
            };

            const CosineGrid& cosine_grid(const Frame& frame, Real roughness, std::span<const Vec2> us) {
                static thread_local CosineGrid grid;
                if (!grid.valid || std::memcmp(&grid.frame, &frame, sizeof frame) != 0 ||
                    std::memcmp(&grid.roughness, &roughness, sizeof roughness) != 0 ||
                    std::memcmp(grid.numbers.data(), us.data(), us.size_bytes()) != 0) {
                    grid.frame = frame;
                    grid.roughness = roughness;
                    for (std::size_t k = 0; k < us.size(); ++k) {
                        grid.numbers[k] = us[k];
                        grid.directions[k] = lambert_direction(frame, false, us[k]);
                        grid.cosines[k] = dot(grid.directions[k], frame.m);
                        grid.albedos[k] = layer_albedo(grid.cosines[k], roughness);
                    }
                    grid.valid = true;
                }
                return grid;
            }
        }  // namespace

        bool surface_lattice(const MetSurface& s, const Handle& h, int i, std::span<const Vec2> us,
                             std::span<LineDraw> draws, Colour* budget, std::span<Colour> raw,
                             const RoughPrepared* law) {
            const bool field = i == s.layout.n;
            if (s.layout.coat || (s.layout.straight && i == s.layout.straight_index) ||
                (!law && (s.kind != SurfaceKind::LAMBERT || !field))) {
                return false;
            }
            if (law) {
                const RoughBudgets b = rough_budgets(*law);
                *budget = s.cover * (field ? b.diffuse : b.reflected);
            } else {
                *budget = s.cover * s.material.rho;
            }
            const Vec3 wo = -1.0 * s.along;
            const CosineGrid* grid =
                field && law && !s.shaded && us.size() == 16 ? &cosine_grid(s.law, law->l.roughness, us) : nullptr;
            for (std::size_t k = 0; k < us.size(); ++k) {
                LineDraw& d = draws[k];
                d.origin = s.point;
                Colour weight;
                if (field) {
                    // An unshaded law's frame already is side_frame(front, back).
                    d.direction = grid ? grid->directions[k] : lambert_direction(s.law, false, us[k]);
                    const Real ci = grid ? grid->cosines[k] : dot(d.direction, s.law.m);
                    d.density = ci / PI;
                    if (!law) {
                        weight = s.material.rho;
                    } else if (law->above && ci > 0.0) {
                        const auto ai = grid ? grid->albedos[k] : layer_albedo(ci, law->l.roughness);
                        weight = PI * rough_diffuse(*law, ai);
                    } else {
                        weight = {};
                    }
                } else {
                    const Real u = keyed_uniform(h.word[0], bits(us[k].x), bits(us[k].y), PURPOSE_LOBE);
                    const LawSample draw = rough_reflected_sample(*law, s.law, wo, u, us[k]);
                    d.direction = draw.direction;
                    d.density = draw.pdf;
                    weight = draw.weight;
                }
                // surface_lobe counts even the directions surface_line drops. Scale the original
                // weight by zero on a drop, preserving even the sign of a zero channel.
                raw[k] = s.cover * weight;
                d.weight = s.shaded && !same_side(s.side.m, s.law.m, d.direction) ? Real(0) * weight : raw[k];
            }
            return true;
        }

        LineDraw surface_line(const MetSurface& s, const Handle& handle, int i, Vec2 u, const RoughPrepared* law) {
            const LineLayout& L = s.layout;
            const Vec3 wo = -1.0 * s.along;
            if (L.straight && i == L.straight_index) {
                // The pass: the line goes on, untouched, with the share the surface leaves.
                LineDraw d;
                d.origin = s.point;
                d.direction = s.along;
                d.weight = Colour{s.pass, s.pass, s.pass};
                d.density = 1.0;
                return d;
            }
            if (L.coat && i == L.coat_index) {
                // The coat's lobe about the law's (glossy) normal (13.4).
                LineDraw d;
                d.origin = s.point;
                const LawSample draw = coat_lobe_sample(s.coat, s.law, wo, u);
                d.direction = draw.direction;
                d.density = draw.pdf;
                d.weight = s.cover * draw.weight;
                if (s.shaded && !same_side(s.side.m, s.law.m, d.direction)) {
                    d.weight = Colour{};
                }
                return d;
            }
            LineDraw d = own_line(s, handle, i == L.n ? L.base : i, u, law);
            Real scale = s.cover;
            if (L.coat && dot(d.direction, s.law.m) > 0.0) {
                scale *= coat_attenuation(s.coat, dot(wo, s.law.m), dot(d.direction, s.law.m));
            }
            // 13.4's rule for a direction: one the law's normal puts on the other side of the
            // geometric surface than its own side is dropped (the line is absorbed).
            if (s.shaded && !same_side(s.side.m, s.law.m, d.direction)) {
                scale = 0.0;
            }
            d.weight = scale * d.weight;
            return d;
        }

        namespace {

            // The fine reference of a lobe for the accounts: made for the first two arrivals each thread meets of
            // one material and line (it is slow), else left negative.
            void fill_reference(const MetSurface& s, int i, Colour* reference, int fine) {
                if (reference == nullptr) {
                    return;
                }
                *reference = Colour{-1.0, -1.0, -1.0};
                if (fine <= 0) {
                    return;
                }
                // (the material's own numbers, never the point's: a coat's factor or roughness may be a texture)
                using Key = std::tuple<int, Real, Real, Real, int, int, int>;
                static thread_local std::map<Key, int> made;
                const Key key{static_cast<int>(s.kind),
                              s.material.roughness,
                              s.material.metallic,
                              s.material.ior,
                              s.layout.coat ? 1 : 0,
                              s.back ? 1 : 0,
                              i};
                int& count = made[key];
                if (count >= 2) {
                    return;
                }
                ++count;
                *reference = surface_lobe_reference(s, i, fine);
            }

        }  // namespace

        bool surface_lobe(const MetSurface& s, const Handle& handle, int i, const std::vector<Vec2>& us, Colour* budget,
                          std::vector<Colour>* raw, Colour* reference, int fine, const RoughPrepared* law) {
            fill_reference(s, i, reference, fine);
            const LineLayout& L = s.layout;
            if (L.straight && i == L.straight_index) {
                return false;
            }
            const Vec3 wo = -1.0 * s.along;
            const Real cos_o = dot(wo, s.law.m);
            // The budget of a lobe is the law's integral of its part of f cos over the directions (docs 13.6):
            // the clear coat's lobe has the flux k E_c(mu_o) (E_c the lobe's albedo for factor 1, the tables'
            // 0.04 A1 + 0.96 A5), and each lobe of the base under it the integral of its terms times the coat's
            // attenuation 1 - k max(E_c(mu_o), E_c(mu_i)) (`rough_budgets_coated`, `lambert_coated_retained`:
            // the attenuation stays inside the integral). The frosted dielectric's draw has the tables of its
            // reflections and refractions (`rough_dielectric_budget`).
            if (L.coat && i == L.coat_index) {
                const Real coat_flux =
                    cos_o > 0.0 ? s.coat.factor * coat_lobe_albedo(s.coat.roughness, cos_o) : Real(0.0);
                *budget = Colour{s.cover * coat_flux, s.cover * coat_flux, s.cover * coat_flux};
                raw->resize(us.size());
                for (std::size_t k = 0; k < us.size(); ++k) {
                    const LawSample draw = coat_lobe_sample(s.coat, s.law, wo, us[k]);
                    (*raw)[k] = s.cover * draw.weight;
                }
                return true;
            }
            const bool field_line = i == L.n;
            int which = -1;  // the base line the lobe is
            switch (s.kind) {
                case SurfaceKind::LAMBERT: {
                    // The cosine draw of weight rho: the lobe's flux is the surface's coverage times rho, times what
                    // the coat leaves of it.
                    const Real kept =
                        L.coat ? lambert_coated_retained(std::max<Real>(cos_o, 0.0), s.coat.factor, s.coat.roughness)
                               : Real(1.0);
                    *budget = (s.cover * kept) * s.material.rho;
                    which = L.base;
                    break;
                }
                case SurfaceKind::ROUGH: {
                    RoughBudgets b{};
                    if (cos_o > 0.0) {
                        b = L.coat ? rough_budgets_coated(s.material, cos_o, s.coat.factor, s.coat.roughness)
                                   : rough_budgets(s.material, cos_o);
                    }
                    *budget = s.cover * (field_line ? b.diffuse : b.reflected);
                    which = field_line ? L.base : i;
                    break;
                }
                case SurfaceKind::FROSTED: {
                    if (i != 0) {
                        // The line after the lobe (the field-law line) has weight 0: a line of weight 0 has a known
                        // budget, 0, so that the arrival is known whole and under the passivity test.
                        *budget = Colour{};
                        raw->assign(us.size(), Colour{});
                        return true;
                    }
                    Colour b{};
                    if (cos_o > 0.0) {
                        const FrostedBudget fb = rough_dielectric_budget(s.material, s.back, cos_o);
                        const Real eta_o = s.back ? s.material.ior : Real(1.0),
                                   eta_t = s.back ? Real(1.0) : s.material.ior;
                        const Real form = s.radiance ? (eta_o / eta_t) * (eta_o / eta_t) : Real(1.0);
                        const Colour volume =
                            s.back ? volume_factor(s.material, s.inside_length) : Colour{1.0, 1.0, 1.0};
                        const Colour through{form * std::sqrt(s.material.rho.x), form * std::sqrt(s.material.rho.y),
                                             form * std::sqrt(s.material.rho.z)};
                        b = Colour{volume.x * (fb.reflected + fb.transmitted * through.x),
                                   volume.y * (fb.reflected + fb.transmitted * through.y),
                                   volume.z * (fb.reflected + fb.transmitted * through.z)};
                    }
                    *budget = s.cover * b;
                    which = 0;
                    break;
                }
                default:
                    // A mirror's and a glass's field-law line has weight 0 (their response is their branches): a line
                    // of weight 0 has a known budget, 0, so the arrival is known whole; a branch is no lobe.
                    if (field_line) {
                        *budget = Colour{};
                        raw->assign(us.size(), Colour{});
                        return true;
                    }
                    return false;
            }
            raw->resize(us.size());
            // The metallic-roughness law prepared once for the arrival, whatever number of draws.
            RoughPrepared law_prepared;
            const RoughPrepared* prepared = law;
            if (prepared == nullptr && s.kind == SurfaceKind::ROUGH) {
                law_prepared = rough_prepare(s.material, s.law, -1.0 * s.along);
                prepared = &law_prepared;
            }
            for (std::size_t k = 0; k < us.size(); ++k) {
                const LineDraw d = own_line(s, handle, which, us[k], prepared);
                Real scale = s.cover;
                if (L.coat && dot(d.direction, s.law.m) > 0.0) {
                    scale *= coat_attenuation(s.coat, cos_o, dot(d.direction, s.law.m));
                }
                (*raw)[k] = scale * d.weight;
            }
            return true;
        }

        namespace {

            // The segment of a connection from the event at p along the unit w (to the target point, infinite for a
            // direction) and where it leaves the cell: by the face it reaches, unless the target lies strictly
            // inside the region.
            void fill_leaving(KernelValue* k, const RegionContent& content, Vec3 p, Vec3 w, const Toward& to) {
                k->leaving.origin = p;
                k->leaving.direction = w;
                if (to.is_point) {
                    k->leaving.length = length(to.where - p);
                }
                RayExit exit;
                if (ray_exit(content.geometry(), p, w, exit) && !(k->leaving.length < exit.distance)) {
                    k->leaving.face = exit.face;
                    k->leaving.st = exit.st;
                }
            }

        }  // namespace

        KernelValue surface_kernel(const MetSurface& s, const RegionContent& content, const Toward& to,
                                   const RoughPrepared* law) {
            KernelValue k;
            const Vec3 p = s.point;
            const Vec3 w = to.is_point ? normalize(to.where - p) : to.where;
            // The cosine against the law's normal (13.4), for a direction above the geometric
            // surface as well; a direction on the other side of the geometric surface than the
            // normal's has no kernel.
            const Real cosine = dot(w, s.law.m);
            Real scale = s.cover;
            if (s.layout.coat && cosine > 0.0) {
                scale *= coat_attenuation(s.coat, dot(-1.0 * s.along, s.law.m), cosine);
            }
            if (cosine > 0.0 && (!s.shaded || same_side(s.side.m, s.law.m, w))) {
                switch (s.kind) {
                    case SurfaceKind::LAMBERT:
                        k.value = (cosine / PI) * s.material.rho;
                        k.density = cosine / PI;
                        break;
                    case SurfaceKind::MIRROR:
                    case SurfaceKind::GLASS:
                    case SurfaceKind::FROSTED:
                        break;
                    case SurfaceKind::ROUGH:
                        k.value = cosine * (law != nullptr ? diffuse_base(*law, s.law, -1.0 * s.along, w)
                                                           : diffuse_base(s.material, s.law, -1.0 * s.along, w));
                        k.density = cosine / PI;
                        break;
                }
            }
            k.value = scale * k.value;
            fill_leaving(&k, content, p, w, to);
            return k;
        }

        bool surface_line_connectable(const MetSurface& s, int i) {
            const LineLayout& L = s.layout;
            // Only a ray line is asked: the field-law line (i = n) is the kernel's, already connected.
            if (i < 0 || i >= L.n) {
                return false;
            }
            // The straight pass of a partly covering surface goes on in the arrival's direction: a branch.
            if (L.straight && i == L.straight_index) {
                return false;
            }
            // The clear coat's lobe is a density over directions where its GGX lobe is wider than the model's
            // narrowest one (numerics' rough_alpha_min: a narrower lobe is the sharp law, a mirror).
            if (L.coat && i == L.coat_index) {
                return ggx::alpha_of(s.coat.roughness) > numerics().rough_alpha_min;
            }
            // The base's ray lines: the metallic-roughness law's reflected lobe and the frosted dielectric's draw
            // (a density each); a mirror's reflection and a smooth dielectric's two branches are sharp.
            switch (s.kind) {
                case SurfaceKind::ROUGH:
                case SurfaceKind::FROSTED:
                    return i == 0;
                default:
                    return false;
            }
        }

        // The bound of the density of the metallic-roughness law's line 0 (docs/implementation.md 13.1): the density
        // surface_line_kernel returns there is `rough_response(material, law, wo, wi).pdf`, the law's whole mixture
        // as `rough_sample` draws it: p(wi) = s_r G1(mu_o) D(h) / (4 mu_o) + s_m (1 - A1(mu_i)) mu_i / (pi N) +
        // s_d mu_i / pi, the shares s of the three techniques at mu_o = law_normal . wo (an event's own numbers).
        // Each term has its supremum over wi: the reflections' at h = n, where D = 1 / (pi alpha^2) and the direction
        // exists whenever mu_o > 0; the multiple-scattering technique's over its table (a cubic on each interval);
        // the cosine technique's 1 / pi at mu_i = 1. The sum of the suprema is at least the supremum of the sum.
        // `rough_density_bound` computes it in the type; it is then multiplied by 1 + 64 eps (eps the type's machine
        // epsilon: 7.6e-6 in single and 1.4e-14 in double precision), above the rounding of the evaluation of the
        // density that it bounds. Fixed by (the event, i): the law's normal and the viewer, never a direction.
        std::optional<LineDensityBound> surface_line_density_bound(const MetSurface& s, int i,
                                                                   const RoughPrepared* law) {
            if (i != 0 || s.kind != SurfaceKind::ROUGH || !surface_line_connectable(s, i)) {
                return std::nullopt;
            }
            const Real mu_o = dot(-1.0 * s.along, s.law.m);
            if (!(mu_o > 0.0)) {
                return std::nullopt;
            }
            const Real bound = law != nullptr ? rough_density_bound(*law) : rough_density_bound(s.material, mu_o);
            const Real slack = 1.0 + 64.0 * std::numeric_limits<Real>::epsilon();
            if (!(bound > 0.0) || !std::isfinite(bound)) {
                return std::nullopt;
            }
            return LineDensityBound{bound * slack, 1};
        }

        std::optional<KernelValue> surface_line_kernel(const MetSurface& s, const RegionContent& content, const Handle&,
                                                       int i, const Toward& to, const RoughPrepared* law) {
            const LineLayout& L = s.layout;
            // Whether the slot is supported depends on the event and the slot alone, never on the direction.
            if (!surface_line_connectable(s, i)) {
                return std::nullopt;
            }
            KernelValue k;
            const Vec3 p = s.point;
            const Vec3 w = to.is_point ? normalize(to.where - p) : to.where;
            fill_leaving(&k, content, p, w, to);
            const Vec3 wo = -1.0 * s.along;
            const Vec3 n = s.law.m;
            // The same scales as surface_line: the coverage, the coat's attenuation of a base lobe for a direction
            // above the law's normal, and 13.4's rule for a direction (one the law's normal puts on the other side
            // of the geometric surface than its own side is dropped: the value is 0, the density stays the one the
            // line would draw it with, as surface_line's LineDraw::density does). A draw the law gives no density
            // (a direction below the law's side, or one of the wrong side for the draw's microfacet) has density 0
            // and value 0 here as there.
            const Real cosine = dot(w, n);
            bool dropped = s.shaded && !same_side(s.side.m, n, w);
            if (L.coat && i == L.coat_index) {
                const LawResponse r = coat_lobe(s.coat, s.law, wo, w);
                k.density = r.pdf;
                if (r.pdf > 0.0 && !dropped) {
                    k.value = (s.cover * cosine) * r.f;
                }
                return k;
            }
            Real scale = s.cover;
            if (L.coat && cosine > 0.0) {
                scale *= coat_attenuation(s.coat, dot(wo, n), cosine);
            }
            if (s.kind == SurfaceKind::ROUGH) {
                const LawResponse r =
                    law != nullptr ? rough_response(*law, s.law, wo, w) : rough_response(s.material, s.law, wo, w);
                k.density = r.pdf;
                if (r.pdf > 0.0 && !dropped) {
                    k.value = (scale * cosine) * r.reflected;
                }
            } else {
                // FROSTED, line 0: the law's reflection above the side and transmission below it, times the body's
                // volume over the length travelled when the back (the inside) is met; |cos| against the law's normal.
                const LawResponse r = rough_dielectric_response(s.material, s.law, s.back, wo, w, s.radiance);
                k.density = r.pdf;
                if (r.pdf > 0.0 && !dropped) {
                    const Colour volume = s.back ? volume_factor(s.material, s.inside_length) : Colour{1.0, 1.0, 1.0};
                    k.value = (scale * std::abs(cosine)) * (volume * r.f);
                }
            }
            return k;
        }

    }  // namespace detail

}  // namespace bolt
