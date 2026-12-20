// Included after the answer kernel's geometry operations. Decode exactly the event
// the triangle law sees, including the quantized direction and the clipped piece.
#pragma once
#include "bolt/unified/answer_law.hpp"

namespace bolt::answer_kernel {
    namespace plain_law {
        BOLT_HD inline Real unpack(std::uint64_t w) {
            if constexpr (sizeof(Real) == 4) {
                union {
                    std::uint32_t i;
                    float f;
                } b;
                b.i = static_cast<std::uint32_t>(w);
                return b.f;
            } else {
                union {
                    std::uint64_t i;
                    double f;
                } b;
                b.i = w;
                return b.f;
            }
        }
        BOLT_HD inline Real fixed(std::uint64_t q, Real width) {
            return static_cast<Real>(q) / Real(2147483648.0f) * width - 1.0f;
        }

        // The untextured path supports smooth geometry even without the optional
        // texture tables. The viewer and the interpolated normal are both local.
        BOLT_HD inline Frame shading(const law::View& v, Vec3 ng, Vec3 n, Vec3 wo, bool glossy) {
            if (dot(n, ng) < 0) {
                n = -1.0f * n;
            }
            const Real co = dot(wo, n);
            if (co < 0) {
                const Vec3 q = normalize(n - co * wo);
                n = normalize(v.bend * wo + std::sqrt(1.0f - v.bend * v.bend) * q);
            }
            const Real iz = dot(wo, ng), t = min_real(v.raise_fraction * iz, v.raise_height);
            if (glossy && dot((2.0f * dot(n, wo)) * n - wo, ng) < t) {
                const Vec3 across = n - dot(n, ng) * ng;
                const Real len = length(across);
                if (len > 0) {
                    const Vec3 x = (1.0f / len) * across;
                    const Real ix = dot(wo, x), a = ix * ix + iz * iz, b = 2.0f * (a + iz * t), c = (iz + t) * (iz + t);
                    const Real root = rsqrt_exact(max_real(0, b * b - 4.0f * a * c));
                    const Real nz2 = ix >= 0 ? (b - root) / (4.0f * a) : (b + root) / (4.0f * a);
                    n = normalize(rsqrt_exact(max_real(0, 1.0f - nz2)) * x + rsqrt_exact(max_real(0, nz2)) * ng);
                }
            }
            const Vec3 helper = std::abs(n.x) < 0.5f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
            const Vec3 t1 = normalize(cross(helper, n));
            return {t1, cross(n, t1), n};
        }

        BOLT_HD inline bool event(const View& v, int piece, const std::uint64_t* w, law::Event& s) {
            if (!v.laws.materials) {
                return false;
            }
            s.material = v.laws.materials[piece];
            const auto& m = s.material;
            if (m.kind == law::MaterialData::NONE) {
                return false;
            }
            const auto& pc = v.pieces[piece];
            const bool back = ((w[0] >> 32) & 1) != 0, two = (pc.flags & AnswerTables::TWO_SIDED) != 0;
            const std::uint64_t packed = two ? w[2] : w[3];
            const Real a = fixed(packed >> 32, 2.0f), c = fixed(packed & 0xffffffffu, 2.0f);
            const Real z = rsqrt_exact(max_real(0, 1.0f - a * a - c * c));
            const Frame& f = pc.frame;
            s.along = a * f.t1 + c * f.t2 + (back ? z : -z) * f.m;
            s.geometric = back ? -1.0f * f.m : f.m;
            s.frame = back ? Frame{f.t1, -1.0f * f.t2, s.geometric} : f;
            s.cover = back && !m.two_sided ? 0 : 1;
            s.shaded = false;
            if (m.smooth >= 0) {
                const auto& t = v.laws.smooth[m.smooth];
                const Vec2 b = two ? Vec2{fixed(w[1] >> 32, 3.0f), fixed(w[1] & 0xffffffffu, 3.0f)}
                                   : Vec2{unpack(w[1]), unpack(w[2])};
                const Vec3 point = pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]);
                const Vec2 uv = triangle_barycentric(t.p, point + v.laws.origin);
                const Real w0 = 1.0f - uv.x - uv.y;
                const Vec3 n = normalize(w0 * t.normal[0] + uv.x * t.normal[1] + uv.y * t.normal[2]);
                s.shaded = n.x != f.m.x || n.y != f.m.y || n.z != f.m.z;
                if (s.shaded) {
                    s.frame = shading(v.laws, s.geometric, n, -1.0f * s.along,
                                      m.kind != law::MaterialData::LAMBERT || m.coated);
                }
            }
            return true;
        }
    }  // namespace plain_law

    // Prefer the optional surface input provider when present. Its piece and
    // triangle tables already include the smooth data, so only one copy is needed.
    template <class V, class Output = Out>
    BOLT_HD inline bool law_event(const V& v, int piece, const std::uint64_t* w, law::Event& s,
                                  const Output* out = nullptr, int i = 0, int patch = -1,
                                  const Meeting* meeting = nullptr) {
        if (!v.laws.numbers || (w[0] & (std::uint64_t(1) << 34)) ||
            (v.pieces[piece].flags & AnswerTables::HOST_MEETING)) {
            return false;
        }
        s.key = w[0];
        if constexpr (requires { v.surface.pieces; }) {
            if (v.surface.pieces) {
                const auto& pc = v.surface.pieces[piece];
                const auto event = surface_inputs(v, piece, w);
                if (out && out->surface.stride && meeting) {
                    store_surface(*out, i, patch, *meeting, w, v.pieces[piece].lines, event);
                }
                s.material.kind = pc.gltf     ? law::MaterialData::ROUGH
                                  : pc.mirror ? law::MaterialData::MIRROR
                                              : law::MaterialData::LAMBERT;
                s.material.metallic = pc.metallic;
                s.material.roughness = pc.roughness;
                s.material.coated = pc.coated;
                s.material.rho = event.rho;
                s.material.factor = event.coat_factor;
                s.material.coat_roughness = event.coat_roughness;
                s.frame = event.law;
                s.geometric = ((w[0] >> 32) & 1) ? -1.0f * v.pieces[piece].frame.m : v.pieces[piece].frame.m;
                s.cover = event.cover;
                s.along = event.along;
                s.shaded = event.shaded;
                return true;
            }
        }
        return plain_law::event(v, piece, w, s);
    }
}  // namespace bolt::answer_kernel
