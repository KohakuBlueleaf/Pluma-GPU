// Included by answer_kernel.hpp after its vector, barycentric and packing operations.
#pragma once

namespace bolt::answer_kernel {

    namespace surface {
        using Tables = AnswerSurfaceTables;

        BOLT_HD inline long wrapped(long i, long n, Wrap mode) {
            if (mode == Wrap::CLAMP) {
                return i < 0 ? 0 : i >= n ? n - 1 : i;
            }
            if (mode == Wrap::MIRROR) {
                const long m = ((i % (2 * n)) + 2 * n) % (2 * n);
                return m < n ? m : 2 * n - 1 - m;
            }
            return ((i % n) + n) % n;
        }

        template <bool colour>
        BOLT_HD inline Colour texel(const Tables::View& v, const Tables::Texture& t, long i, long j) {
            const std::size_t x = wrapped(i, t.width, t.wrap_u), y = wrapped(j, t.height, t.wrap_v);
            const std::uint8_t* p = v.bytes + t.first + (y * t.width + x) * t.channels;
            const int r = p[0], g = t.channels < 3 ? r : p[1], b = t.channels < 3 ? r : p[2];
            if constexpr (colour) {
                return {v.srgb[r], v.srgb[g], v.srgb[b]};
            }
            return {Real(r / 255.0f), Real(g / 255.0f), Real(b / 255.0f)};
        }

        // texture_channel.cpp interpolates a scalar in two stages, in Real. The base
        // colour in scene/texture.cpp rounds four coefficients to Real before scaling each vector.
        BOLT_HD inline Real channel(Real ax, Real ay, Real a, Real b, Real c, Real d) {
            return (1.0f - ay) * ((1.0f - ax) * a + ax * b) + ay * ((1.0f - ax) * c + ax * d);
        }
        template <bool colour> BOLT_HD inline Colour sample(const Tables::View& v, int index, Vec2 uv) {
            const auto& t = v.textures[index];
            const Real x = uv.x * static_cast<Real>(t.width), y = uv.y * static_cast<Real>(t.height);
            if (t.nearest) {
                return texel<colour>(v, t, static_cast<long>(floor_real(x)), static_cast<long>(floor_real(y)));
            }
            const Real fx = x - 0.5f, fy = y - 0.5f;
            const long i = static_cast<long>(floor_real(fx)), j = static_cast<long>(floor_real(fy));
            const Real ax = fx - static_cast<Real>(i), ay = fy - static_cast<Real>(j);
            const Colour a = texel<colour>(v, t, i, j), b = texel<colour>(v, t, i + 1, j);
            const Colour c = texel<colour>(v, t, i, j + 1), d = texel<colour>(v, t, i + 1, j + 1);
            if constexpr (colour) {
                return k_add(k_add(k_add(k_mul((1.0f - ay) * (1.0f - ax), a), k_mul((1.0f - ay) * ax, b)),
                                   k_mul(ay * (1.0f - ax), c)),
                             k_mul(ay * ax, d));
            }
            return {channel(ax, ay, a.x, b.x, c.x, d.x), channel(ax, ay, a.y, b.y, c.y, d.y),
                    channel(ax, ay, a.z, b.z, c.z, d.z)};
        }

        BOLT_HD inline Vec3 weights(const Tables::View& v, const Tables::Triangle& t, Vec3 point) {
            const Vec2 b = triangle_barycentric(t.p, k_add(point, v.params.origin));
            return {Real(1.0f - b.x - b.y), b.x, b.y};
        }
        BOLT_HD inline Vec2 uv_at(const Tables::Triangle& t, Vec3 w) {
            return {w.x * t.uv[0].x + w.y * t.uv[1].x + w.z * t.uv[2].x,
                    w.x * t.uv[0].y + w.y * t.uv[1].y + w.z * t.uv[2].y};
        }
        BOLT_HD inline Vec3 interpolate(const Vec3* v, Vec3 w) {
            return k_add(k_add(k_mul(w.x, v[0]), k_mul(w.y, v[1])), k_mul(w.z, v[2]));
        }
        BOLT_HD inline Vec3 unit(Vec3 v) {
            return k_mul(1.0f / k_length(v), v);
        }

        // material/normal_map.cpp, including the UV-derived tangent when TANGENT was absent.
        BOLT_HD inline Vec3 mapped(const Tables::Triangle& t, Vec3 w, Vec3 n, Colour tex, Real scale) {
            Vec3 tangent = interpolate(t.tangent, w);
            Real handed;
            if (k_dot(tangent, tangent) > 0.0) {
                const Real sign = w.x * t.tangent_w[0] + w.y * t.tangent_w[1] + w.z * t.tangent_w[2];
                handed = sign < 0.0 ? -1.0f : 1.0f;
            } else {
                const Vec3 e1 = k_sub(t.p[1], t.p[0]), e2 = k_sub(t.p[2], t.p[0]);
                const Vec2 d1 = sub2(t.uv[1], t.uv[0]), d2 = sub2(t.uv[2], t.uv[0]);
                const Real det = d1.x * d2.y - d2.x * d1.y;
                if (det == 0.0) {
                    return n;
                }
                tangent = k_mul(1.0f / det, k_sub(k_mul(d2.y, e1), k_mul(d1.y, e2)));
                const Vec3 up = k_mul(-1.0f / det, k_add(k_mul(-d2.x, e1), k_mul(d1.x, e2)));
                const Vec3 across = k_cross(n, k_sub(tangent, k_mul(k_dot(n, tangent), n)));
                handed = k_dot(across, up) < 0.0 ? -1.0f : 1.0f;
            }
            const Vec3 along = k_sub(tangent, k_mul(k_dot(n, tangent), n));
            const Real l2 = k_dot(along, along);
            if (!(l2 > 0.0)) {
                return n;
            }
            const Vec3 u = k_mul(1.0f / rsqrt_exact(l2), along), b = k_mul(handed, k_cross(n, u));
            const Real x = (2.0f * tex.x - 1.0f) * scale, y = (2.0f * tex.y - 1.0f) * scale, z = 2.0f * tex.z - 1.0f;
            if (x == 0.0 && y == 0.0) {
                return z < 0.0 ? k_mul(-1.0f, n) : n;
            }
            const Vec3 v = k_add(k_add(k_mul(x, u), k_mul(y, b)), k_mul(z, n));
            const Real vv = k_dot(v, v);
            return vv > 0.0 ? k_mul(1.0f / rsqrt_exact(vv), v) : n;
        }

        // material/shading.cpp. Preserve the exact min/max argument conversions and round the bend argument to Real.
        BOLT_HD inline Vec3 raised(const Tables::Parameters& p, Vec3 ng, Vec3 n, Vec3 wo) {
            const Real iz = k_dot(wo, ng);
            const Real t = min_real(p.raise_fraction * iz, p.raise_height);
            const Vec3 r = k_sub(k_mul(2.0f * k_dot(n, wo), n), wo);
            if (k_dot(r, ng) >= t) {
                return n;
            }
            const Vec3 across = k_sub(n, k_mul(k_dot(n, ng), ng));
            const Real len = k_length(across);
            if (!(len > 0.0)) {
                return n;
            }
            const Vec3 x = k_mul(1.0f / len, across);
            const Real ix = k_dot(wo, x);
            const Real a = ix * ix + iz * iz, b = 2.0f * (a + iz * t), c = (iz + t) * (iz + t);
            const Real root = rsqrt_exact(max_real(0.0, b * b - 4.0f * a * c));
            const Real nz2 = ix >= 0.0 ? (b - root) / (4.0f * a) : (b + root) / (4.0f * a);
            const Real nz = rsqrt_exact(max_real(0.0, nz2)), nx = rsqrt_exact(max_real(0.0, 1.0f - nz2));
            return unit(k_add(k_mul(nx, x), k_mul(nz, ng)));
        }
        BOLT_HD inline Frame shading_frame(const Tables::Parameters& p, Vec3 ng, Vec3 ns, Vec3 wo, bool glossy) {
            Vec3 n = k_dot(ns, ng) < 0.0 ? k_mul(-1.0f, ns) : ns;
            const Real co = k_dot(wo, n);
            if (co < 0.0) {
                const Vec3 q = unit(k_sub(n, k_mul(co, wo)));
#ifdef __CUDA_ARCH__
                const Real along = ::sqrt(1.0f - p.bend * p.bend);
#else
                const Real along = std::sqrt(1.0f - p.bend * p.bend);
#endif
                n = unit(k_add(k_mul(p.bend, wo), k_mul(along, q)));
            }
            if (glossy) {
                n = raised(p, ng, n, wo);
            }
            const Vec3 helper = n.x > -0.5f && n.x < 0.5f ? Vec3{1.0f, 0.0, 0.0} : Vec3{0.0, 1.0f, 0.0};
            const Vec3 t1 = unit(k_cross(helper, n));
            return {t1, k_cross(n, t1), n};
        }

        BOLT_HD inline Real unpack(std::uint64_t w) {
            if constexpr (sizeof(Real) == 4) {
                union {
                    std::uint32_t u;
                    float f;
                } c;
                c.u = static_cast<std::uint32_t>(w);
                return c.f;
            } else {
                union {
                    std::uint64_t u;
                    double f;
                } c;
                c.u = w;
                return c.f;
            }
        }
        BOLT_HD inline Real dequantise(std::uint64_t q, Real span) {
            return static_cast<Real>(q) / Real(2147483648.0f) * span - 1.0f;
        }
    }  // namespace surface

    // The uniform formula row uses the actual meeting point, not the event's reconstructed point.
    BOLT_HD inline Colour surface_colour(const View& v, int piece, Vec3 point) {
        const Colour rho = v.pieces[piece].rho;
        const auto& s = v.surface;
        if (!s.pieces || s.pieces[piece].base_texture < 0) {
            return rho;
        }
        const auto& p = s.pieces[piece];
        const auto& t = s.triangles[p.triangle];
        return hadamard(rho,
                        surface::sample<true>(s, p.base_texture, surface::uv_at(t, surface::weights(s, t, point))));
    }

    // surface_event.cpp met_surface for opaque pieces. Use the packed handle exactly as the law's first
    // draw does, even on a one-sided piece. Reusing the incoming direction or hit point changes bits.
    BOLT_HD inline AnswerSurfaceInputs surface_inputs(const View& v, int piece, const std::uint64_t* w) {
        const auto& pc = v.pieces[piece];
        const auto& s = v.surface;
        const auto& p = s.pieces[piece];
        const bool back = ((w[0] >> 32) & 1u) != 0;
        const bool two = (pc.flags & AnswerTables::TWO_SIDED) != 0;
        const Vec2 b = two ? Vec2{surface::dequantise(w[1] >> 32, 3.0f), surface::dequantise(w[1] & 0xffffffffu, 3.0f)}
                           : Vec2{surface::unpack(w[1]), surface::unpack(w[2])};
        const std::uint64_t arrival = two ? w[2] : w[3];
        const Real a = surface::dequantise(arrival >> 32, 2.0f), c = surface::dequantise(arrival & 0xffffffffu, 2.0f);
        const Real z = rsqrt_exact(max_real(0.0, 1.0f - a * a - c * c));
        AnswerSurfaceInputs out;
        out.point = k_add(k_add(pc.p[0], k_mul(b.x, k_sub(pc.p[1], pc.p[0]))), k_mul(b.y, k_sub(pc.p[2], pc.p[0])));
        out.along = k_add(k_add(k_mul(a, pc.frame.t1), k_mul(c, pc.frame.t2)), k_mul(back ? z : -z, pc.frame.m));
        out.law = back ? Frame{pc.frame.t1, k_mul(-1.0f, pc.frame.t2), k_mul(-1.0f, pc.frame.m)} : pc.frame;
        out.cover = back && !p.two_sided ? 0.0 : 1.0f;
        out.rho = p.textured ? pc.rho : p.rho;
        out.coat_factor = p.coat_factor;
        out.coat_roughness = p.coat_roughness;
        if (p.triangle < 0) {
            return out;
        }
        const auto& t = s.triangles[p.triangle];
        const Vec3 weight = surface::weights(s, t, out.point);
        const Vec2 uv = surface::uv_at(t, weight);
        if (p.textured && p.base_texture >= 0) {
            out.rho = hadamard(pc.rho, surface::sample<true>(s, p.base_texture, uv));
        }
        if (p.factor_texture >= 0) {
            out.coat_factor *= surface::sample<false>(s, p.factor_texture, uv).x;
        }
        if (p.roughness_texture >= 0) {
            out.coat_roughness *= surface::sample<false>(s, p.roughness_texture, uv).y;
        }
        const Vec3 front = pc.frame.m;
        Vec3 n = t.smooth ? surface::unit(surface::interpolate(t.normal, weight)) : front;
        if (p.normal_texture >= 0) {
            n = surface::mapped(t, weight, n, surface::sample<false>(s, p.normal_texture, uv), p.normal_scale);
        }
        if (n.x != front.x || n.y != front.y || n.z != front.z) {
            out.shaded = true;
            out.law =
                surface::shading_frame(s.params, out.law.m, n, k_mul(-1.0f, out.along), p.gltf || p.mirror || p.coated);
        }
        return out;
    }

    BOLT_HD inline void store_surface_vec(AnswerSurfaceBatch::View s, int i, int column, Vec3 v) {
        s.values[column * s.stride + i] = v.x;
        s.values[(column + 1) * s.stride + i] = v.y;
        s.values[(column + 2) * s.stride + i] = v.z;
    }
    BOLT_HD inline Vec3 load_surface_vec(AnswerSurfaceBatch::View s, int i, int column) {
        return {s.values[column * s.stride + i], s.values[(column + 1) * s.stride + i],
                s.values[(column + 2) * s.stride + i]};
    }
    BOLT_HD inline void store_surface(const Out& o, int i, int patch, const Meeting& m, const std::uint64_t* w,
                                      int lines, const AnswerSurfaceInputs& a) {
        // Carry the base event through to the law even if the law itself returns HOST.
        o.key[i] = m.piece;
        o.side[i] = m.back ? -1 : 1;
        o.word0[i] = w[0];
        o.word1[i] = w[1];
        o.word2[i] = w[2];
        o.word3[i] = w[3];
        o.handle_lines[i] = lines;
        o.point_x[i] = m.point.x;
        o.point_y[i] = m.point.y;
        o.point_z[i] = m.point.z;
        using B = AnswerSurfaceBatch;
        const B::View s = o.surface;
        s.patch[i] = patch;
        s.shaded[i] = a.shaded;
        store_surface_vec(s, i, B::POINT, a.point);
        store_surface_vec(s, i, B::ALONG, a.along);
        store_surface_vec(s, i, B::T1, a.law.t1);
        store_surface_vec(s, i, B::T2, a.law.t2);
        store_surface_vec(s, i, B::NORMAL, a.law.m);
        store_surface_vec(s, i, B::RHO, a.rho);
        s.values[B::COVER * s.stride + i] = a.cover;
        s.values[B::COAT_FACTOR * s.stride + i] = a.coat_factor;
        s.values[B::COAT_ROUGHNESS * s.stride + i] = a.coat_roughness;
    }
    BOLT_HD inline AnswerSurfaceInputs load_surface(AnswerSurfaceBatch::View s, int i) {
        using B = AnswerSurfaceBatch;
        return {load_surface_vec(s, i, B::POINT),
                load_surface_vec(s, i, B::ALONG),
                {load_surface_vec(s, i, B::T1), load_surface_vec(s, i, B::T2), load_surface_vec(s, i, B::NORMAL)},
                load_surface_vec(s, i, B::RHO),
                s.values[B::COVER * s.stride + i],
                s.values[B::COAT_FACTOR * s.stride + i],
                s.values[B::COAT_ROUGHNESS * s.stride + i],
                s.shaded[i] != 0};
    }
}  // namespace bolt::answer_kernel
