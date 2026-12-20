// The law at the arrivals of the formula kind on the device (formula_law.cpp respond_by_scale, stored_weights,
// lobe_projected_angle, the arrival lambda of formula_tau.cpp 733 to 924, event_at, and the triangle kind's event for a
// Lambert surface, a mirror, a smooth glass and the metallic- roughness law, with the shading normal of a smooth
// triangle or a normal map and the base colour's texture: frontend/triangles/surface_event.cpp met_surface, own_line,
// surface_line, surface_lobe; the rough law itself is tau_rough.cuh, copied from our read's law.cuh). What it assumes
// without testing: the arrival direction and the point are the walk's, not the handle's quantised ones; a glass has no
// attenuation and the chain of glass events is 0 (refused / not modelled). What it refuses by name (tau_host.cpp):
// clear coats, frosted dielectrics, glass with an attenuation, partly covered surfaces, a medium. The first-meeting
// test of event_at (A2): the line is traced again from the host's own start (the face point of an entering line, the
// piece a line leaves, the middle of the gap) with the cell's flat tree, the nearest member by the host's ray_triangle
// (skipping the plane of the piece a line leaves), and the arrival is made only where that is the piece at that
// distance (and not the back of a one-sided piece). The stage is a flat batch: one launch over the tasks to make the
// events, one over (task, lobe, draw) for the lattices' draws, one over the tasks for the stored weights and the
// response's accounts, one over (task, law line) to place the lines on states, one over the tasks for the sums and the
// kind's tests of the response; the lines' records are compacted, sorted by key and summed.
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "frontend/formula/formula_exp_log.hpp"
#include "tau_buffer.hpp"
#include "tau_law_run.hpp"
#include "tau_math.cuh"
#include "tau_rough.cuh"
#include "tau_texture.cuh"
#include "tau_walk.cuh"

namespace bolt::tau {

    namespace {

        constexpr int MAXD = 64; // the most draws of a lattice (l_u <= 8)
        constexpr float NUMBER_SHIFT_X = 0.6180339887498949f,
                        NUMBER_SHIFT_Y = 0.4142135623730951f; // formula_law.hpp NUMBER_SHIFT
        constexpr int MAX_BRANCHES = 3;
        constexpr int MAX_LOBES = 3;
        constexpr float ULPS_PER_TERM = 8.0f; // formula_constants TEST_ULPS_PER_TERM
        constexpr float EPS = 1.1920929e-7f;  // numeric_limits<float>::epsilon()

        struct LawEv {
            float3 point, along;
            F3Frame front, side, law;
            int kind, back, shaded, nl, present;
            float cover;
            float3 rho;
            float ior, metallic, roughness;
            // the layout of the event's lines (surface_event.cpp line_layout): base lines, the coat's, the straight
            // pass's, then the field-law line nl
            int base_lines, has_coat, coat_index, straight, straight_index, branch_lines;
            float coat_factor, coat_roughness, pass;
            float3 volume; // the glass body's volume factor over the inside length (1 outside a body)
            int nbr, nd, lobe_line[MAX_LOBES];
            float3 branch_dir[MAX_BRANCHES], branch_w[MAX_BRANCHES];
            std::uint64_t word0;
            rough::RoughPrepared rp;
        };

        struct LawDraw {
            float3 dir;
            float density;
            float3 raw;    // the lobe's raw weight of the draw (surface_lobe: no shading rule)
            float3 w;      // the draw's own weight (surface_line)
            float3 stored; // what it is stored with (stored_weights)
        };

        struct LawResp {
            int narrow[MAX_LOBES];
            float3 budget, raw_mean[MAX_LOBES], stored_sum[MAX_LOBES], loss, dropped, excess, shortfall, branch_sum;
            float3 lobe_budget[MAX_LOBES], lobe_loss[MAX_LOBES], lobe_dropped[MAX_LOBES];
            int n_positive; // density and narrow lines kept
        };

        struct PlaceOut {
            int l;    // GLOBAL leaving state or -1
            int code; // see LC_*
        };
        constexpr int LC_NONE = 0, LC_RAY = 1, LC_RAY_NO_PATCH = 5, LC_RAY_NO_SQUARE = 6, LC_PLACED = 2,
                      LC_LOST_NO_PATCH = 3, LC_LOST_NO_SQUARE = 4;

        __device__ inline bool positive(float3 c) {
            return c.x > 0.0f || c.y > 0.0f || c.z > 0.0f;
        }
        __device__ inline float mean3(float3 c) {
            return (c.x + c.y + c.z) / 3.0f;
        }

        // shading.cpp frame_about_normal, same_side, shading_normals, raised_normal
        __device__ inline F3Frame frame_about_normal(float3 n) {
            const float3 helper = fabsf(n.x) < 0.5f ? make3(1.0f, 0.0f, 0.0f) : make3(0.0f, 1.0f, 0.0f);
            const float3 t1 = normalize(cross(helper, n));
            return F3Frame{t1, cross(n, t1), n};
        }
        __device__ inline bool same_side(float3 n_g, float3 n_lobe, float3 w) {
            return (dot(w, n_g) > 0.0f) == (dot(w, n_lobe) > 0.0f);
        }
        __device__ inline float3 raised_normal(const TauLawConst& K, float3 n_g, float3 n, float3 wo) {
            const float iz = dot(wo, n_g);
            const float a0 = K.raise_fraction * iz;
            const float t = a0 < K.raise_height ? a0 : K.raise_height;
            const float3 r = (2.0f * dot(n, wo)) * n - wo;
            if (dot(r, n_g) >= t) {
                return n;
            }
            const float3 across = n - dot(n, n_g) * n_g;
            const float len = length(across);
            if (!(len > 0.0f)) {
                return n;
            }
            const float3 x = (1.0f / len) * across;
            const float ix = dot(wo, x);
            const float a = ix * ix + iz * iz, b = 2.0f * (a + iz * t), c = (iz + t) * (iz + t);
            const float disc = b * b - 4.0f * a * c;
            const float root = sqrtf(disc > 0.0f ? disc : 0.0f);
            const float nz2 = ix >= 0.0f ? (b - root) / (4.0f * a) : (b + root) / (4.0f * a);
            const float nz = sqrtf(nz2 > 0.0f ? nz2 : 0.0f);
            const float q = 1.0f - nz2;
            const float nx = sqrtf(q > 0.0f ? q : 0.0f);
            return normalize(nx * x + nz * n_g);
        }

        // material/normal_map.cpp tangent_frame, mapped_normal (read's normal_map.cuh)
        struct TangentFrame {
            float3 t, b, n;
            bool valid;
        };
        __device__ inline TangentFrame tangent_frame(float3 n, float3 tangent, float sign, const float3* p,
                                                     const float2* uv) {
            TangentFrame f{make3(0.0f, 0.0f, 0.0f), make3(0.0f, 0.0f, 0.0f), n, false};
            float3 t;
            float handed = 1.0f;
            if (dot(tangent, tangent) > 0.0f) {
                t = tangent;
                handed = sign < 0.0f ? -1.0f : 1.0f;
            } else {
                const float3 e1 = p[1] - p[0], e2 = p[2] - p[0];
                const float2 d1 = uv[1] - uv[0], d2 = uv[2] - uv[0];
                const float det = d1.x * d2.y - d2.x * d1.y;
                if (det == 0.0f) {
                    return f;
                }
                t = (1.0f / det) * (d2.y * e1 - d1.y * e2);
                const float3 up = (-1.0f / det) * (-d2.x * e1 + d1.x * e2);
                const float3 across = cross(n, t - dot(n, t) * n);
                handed = dot(across, up) < 0.0f ? -1.0f : 1.0f;
            }
            const float3 along = t - dot(n, t) * n;
            const float l2 = dot(along, along);
            if (!(l2 > 0.0f)) {
                return f;
            }
            f.t = (1.0f / sqrtf(l2)) * along;
            f.b = handed * cross(n, f.t);
            f.valid = true;
            return f;
        }
        __device__ inline float3 mapped_normal(const TangentFrame& frame, float3 texel, float scale) {
            if (!frame.valid) {
                return frame.n;
            }
            const float x = (2.0f * texel.x - 1.0f) * scale, y = (2.0f * texel.y - 1.0f) * scale,
                        z = 2.0f * texel.z - 1.0f;
            if (x == 0.0f && y == 0.0f) {
                return z > 0.0f ? frame.n : (z < 0.0f ? -1.0f * frame.n : frame.n);
            }
            const float3 v = x * frame.t + y * frame.b + z * frame.n;
            const float l2 = dot(v, v);
            return l2 > 0.0f ? (1.0f / sqrtf(l2)) * v : frame.n;
        }

        __device__ inline float3 square_direction(const F3Frame& f, float2 s) {
            const float2 d = square_to_disc(s);
            const float q = 1.0f - d.x * d.x - d.y * d.y;
            const float z = sqrtf(q > 0.0f ? q : 0.0f);
            return d.x * f.t1 + d.y * f.t2 + z * f.m;
        }
        __device__ inline float3 lambert_direction(const F3Frame& f, bool back, float2 u) {
            return square_direction(back ? F3Frame{f.t1, -1.0f * f.t2, -1.0f * f.m} : f, u);
        }

        // The numbers of the k-th draw of the lattice shifted by `shift` (formula_law.cpp lattice_numbers).
        __device__ inline float2 lattice_numbers(int k, int lattice, float2 shift) {
            const int a = k % lattice, b = k / lattice;
            return make2((static_cast<float>(a) + shift.x) / static_cast<float>(lattice),
                         (static_cast<float>(b) + shift.y) / static_cast<float>(lattice));
        }

        // core/keyed.hpp keyed_uniform, PURPOSE_LOBE
        __device__ inline std::uint64_t mix64(std::uint64_t z) {
            z += 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }
        __device__ inline float keyed_lobe(std::uint64_t stream, float ux, float uy) {
            std::uint64_t h = mix64(stream);
            h = mix64(h ^ static_cast<std::uint64_t>(__float_as_uint(ux)));
            h = mix64(h ^ static_cast<std::uint64_t>(__float_as_uint(uy)));
            h = mix64(h ^ 7ULL);
            return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
        }

        // The surface's own line `i` of the event (surface_event.cpp own_line and surface_line without a coat or a
        // pass), at u; its weight already times the coverage and the shading rule. The field-law line is index nl.
        struct Line {
            float3 dir;
            float density;
            float3 weight; // surface_line: the draw's weight (times the coverage, the coat and the shading rule)
            float3 raw;    // surface_lobe: the same without the shading rule
        };

        // material/clearcoat.cpp, read's coat.cuh
        __device__ inline float coat_fresnel(float x) {
            const float m = 1.0f - fminf(1.0f, fmaxf(0.0f, x));
            const float m2 = m * m;
            return 0.04f + 0.96f * m2 * m2 * m;
        }
        __device__ inline float coat_lobe_albedo(const TauStatic& S, float roughness, float mu) {
            const rough::LayerAlbedo a = rough::layer_albedo(S, mu, roughness);
            return 0.04f * a.a1 + 0.96f * a.a5;
        }
        __device__ inline float coat_attenuation(const TauStatic& S, float factor, float roughness, float cos_o,
                                                 float cos_i) {
            return 1.0f - factor * fmaxf(coat_lobe_albedo(S, roughness, cos_o), coat_lobe_albedo(S, roughness, cos_i));
        }
        // the coat's lobe alone (coat_lobe) and its draw (coat_lobe_sample): weight k F_c G2 / G1, the density of the
        // lobe's visible normals
        __device__ inline rough::LawSample coat_lobe_sample(const TauStatic& S, const LawEv& e, float3 wo, float2 u) {
            rough::LawSample out;
            out.direction = make3(0.0f, 0.0f, 0.0f);
            out.weight = make3(0.0f, 0.0f, 0.0f);
            out.pdf = 0.0f;
            out.reflected = make3(0.0f, 0.0f, 0.0f);
            const float co = dot(e.law.m, wo);
            if (!(co > 0.0f) || !(e.coat_factor > 0.0f)) {
                return out;
            }
            const float alpha = rough::alpha_of(S, e.coat_roughness);
            const float3 h = rough::to_world(e.law, rough::visible_normal(alpha, rough::to_local(e.law, wo), u));
            const float3 wi = (2.0f * dot(wo, h)) * h - wo;
            out.direction = wi;
            const float ci = dot(e.law.m, wi);
            if (!(ci > 0.0f)) {
                return out;
            }
            const float a2 = alpha * alpha;
            const float3 hh = normalize(wo + wi);
            const float oh = dot(wo, hh);
            const float D = rough::ggx_d(e.law.m, hh, a2);
            const float f = e.coat_factor * coat_fresnel(oh) * D * rough::smith_v(co, ci, a2);
            out.pdf = rough::smith_g1(co, a2) * D / (4.0f * co);
            if (out.pdf > 0.0f) {
                const float c = dot(e.law.m, wi) / out.pdf;
                out.weight = make3(c * f, c * f, c * f);
            }
            return out;
        }

        // The surface's own line `i` of the event (surface_event.cpp surface_line): the straight pass, the coat's lobe
        // or the base's own line (own_line).
        __device__ inline Line event_line(const TauStatic& S, const LawEv& e, int i, float2 u) {
            Line d;
            d.dir = make3(0.0f, 0.0f, 0.0f);
            d.density = 0.0f;
            d.weight = make3(0.0f, 0.0f, 0.0f);
            d.raw = make3(0.0f, 0.0f, 0.0f);
            const float3 n = e.law.m;
            const float3 wo = -1.0f * e.along;
            if (e.straight && i == e.straight_index) {
                d.dir = e.along;
                d.weight = make3(e.pass, e.pass, e.pass);
                d.raw = d.weight;
                d.density = 1.0f;
                return d;
            }
            if (e.has_coat && i == e.coat_index) {
                const rough::LawSample draw = coat_lobe_sample(S, e, wo, u);
                d.dir = draw.direction;
                d.density = draw.pdf;
                d.raw = e.cover * draw.weight;
                d.weight = d.raw;
                if (e.shaded && !same_side(e.side.m, e.law.m, d.dir)) {
                    d.weight = make3(0.0f, 0.0f, 0.0f);
                }
                return d;
            }
            const int line = i == e.nl ? e.base_lines : i;
            if (e.kind == LAW_ROUGH) {
                if (line == 0) {
                    const float lobe = keyed_lobe(e.word0, u.x, u.y);
                    const rough::LawSample draw = rough::rough_sample(S, e.rp, e.law, wo, lobe, u);
                    d.dir = draw.direction;
                    d.density = draw.pdf;
                    if (draw.pdf > 0.0f) {
                        const float cosine = dot(draw.direction, n);
                        d.weight =
                            (cosine / draw.pdf) * rough::rough_response(S, e.rp, e.law, wo, draw.direction).reflected;
                    }
                } else {
                    d.dir = e.shaded ? lambert_direction(e.law, false, u) : lambert_direction(e.front, e.back != 0, u);
                    d.density = dot(d.dir, n) / TAU_PI;
                    if (dot(d.dir, n) > 0.0f) {
                        d.weight = TAU_PI * rough::rough_response(S, e.rp, e.law, wo, d.dir).diffuse;
                    }
                }
            } else if (e.kind == LAW_LAMBERT) {
                d.dir = e.shaded ? lambert_direction(e.law, false, u) : lambert_direction(e.front, e.back != 0, u);
                d.density = dot(d.dir, n) / TAU_PI;
                d.weight = e.rho;
            } else if (e.kind == LAW_MIRROR) {
                if (line == 0) {
                    d.dir = e.along - (2.0f * dot(e.along, n)) * n;
                    d.weight = e.rho;
                    d.density = 1.0f;
                } else {
                    d.dir = e.shaded ? lambert_direction(e.law, false, u) : lambert_direction(e.front, e.back != 0, u);
                    d.density = dot(d.dir, n) / TAU_PI;
                }
            } else {
                const bool inside = e.back != 0;
                const float ni = inside ? e.ior : 1.0f, nt = inside ? 1.0f : e.ior;
                // dielectric_interface(along, n, ni, nt)
                const float cos_i = -dot(e.along, n);
                const float3 reflected = e.along + (2.0f * cos_i) * n;
                const float eta = nt / ni;
                const float sin_t2 = (1.0f - cos_i * cos_i) / (eta * eta);
                bool total = false;
                float fresnel = 1.0f;
                float3 refracted = make3(0.0f, 0.0f, 0.0f);
                if (sin_t2 > 1.0f) {
                    total = true;
                } else {
                    const float cos_t = sqrtf(1.0f - sin_t2);
                    const float s2 = (1.0f - cos_i * cos_i) * (ni * ni) / (nt * nt);
                    if (s2 > 1.0f) {
                        fresnel = 1.0f;
                    } else {
                        const float ct = sqrtf(1.0f - s2);
                        const float rs = (ni * cos_i - nt * ct) / (ni * cos_i + nt * ct);
                        const float rp = (nt * cos_i - ni * ct) / (nt * cos_i + ni * ct);
                        fresnel = 0.5f * (rs * rs + rp * rp);
                    }
                    refracted = normalize((1.0f / eta) * e.along + (cos_i / eta - cos_t) * n);
                }
                d.density = 1.0f;
                if (line == 0) {
                    d.dir = reflected;
                    d.weight = fresnel * e.volume;
                } else if (line == 1) {
                    d.dir = total ? reflected : refracted;
                    if (!total) {
                        const float3 w =
                            make3(sqrtf(e.rho.x), sqrtf(e.rho.y), sqrtf(e.rho.z)); // refraction_weight, LIGHT
                        d.weight = ((1.0f - fresnel) * w) * e.volume;
                    }
                } else {
                    d.dir = e.shaded ? lambert_direction(e.law, false, u) : lambert_direction(e.front, e.back != 0, u);
                    d.density = dot(d.dir, n) / TAU_PI;
                }
            }
            float scale = e.cover;
            if (e.has_coat && dot(d.dir, n) > 0.0f) {
                scale = scale * coat_attenuation(S, e.coat_factor, e.coat_roughness, dot(wo, n), dot(d.dir, n));
            }
            d.raw = scale * d.weight;
            if (e.shaded && !same_side(e.side.m, e.law.m, d.dir)) {
                scale = 0.0f;
            }
            d.weight = scale * d.weight;
            return d;
        }

        // coat tables: material/gltf.cpp trilinear, lambert_coated_retained, rough_budgets_coated (read's response.cuh)
        __device__ inline float coat_trilinear(const float* t, float x, float y, float z) {
            const int i = min(rough::LAW_NODES - 2, static_cast<int>(x)),
                      j = min(rough::LAW_NODES - 2, static_cast<int>(y)),
                      k = min(rough::LAW_NODES - 2, static_cast<int>(z));
            const float fx = x - static_cast<float>(i), fy = y - static_cast<float>(j), fz = z - static_cast<float>(k);
            float v = 0.0f;
            for (int c = 0; c < 2; ++c) {
                const float wc = c == 0 ? 1.0f - fz : fz;
                for (int b = 0; b < 2; ++b) {
                    const float wb = b == 0 ? 1.0f - fy : fy;
                    const float* base = t + ((k + c) * rough::LAW_NODES + (j + b)) * rough::LAW_NODES;
                    v += wc * wb * ((1.0f - fx) * base[i] + fx * base[i + 1]);
                }
            }
            return v;
        }
        __device__ inline float lambert_coated_retained(const TauStatic& S, float cos_o, float k, float rc) {
            if (!(k > 0.0f)) {
                return 1.0f;
            }
            const float x = rough::table_axis(cos_o), z = rough::table_axis(rc);
            const int i = min(rough::LAW_NODES - 2, static_cast<int>(x)),
                      j = min(rough::LAW_NODES - 2, static_cast<int>(z));
            const float fx = x - static_cast<float>(i), fz = z - static_cast<float>(j);
            const auto at = [&](int a, int b) { return S.coat_lambert[b * rough::LAW_NODES + a]; };
            const float mean = (1.0f - fz) * ((1.0f - fx) * at(i, j) + fx * at(i + 1, j)) +
                               fz * ((1.0f - fx) * at(i, j + 1) + fx * at(i + 1, j + 1));
            return 1.0f - k * mean;
        }
        __device__ inline rough::RoughBudgets rough_budgets_coated(const TauStatic& S, float metallic, float roughness,
                                                                   float3 base, float cos_o, float k, float rc) {
            const rough::RoughLayers l = rough::layers_of(S, metallic, roughness, base);
            const rough::LayerAlbedo a = rough::layer_albedo(S, cos_o, l.roughness);
            const rough::TermAlbedos t = rough::term_albedos(l, a);
            if (!(k > 0.0f)) {
                return rough::RoughBudgets{t.specular + t.scatter, t.diffuse};
            }
            const float x = rough::table_axis(cos_o), y = rough::table_axis(l.roughness), z = rough::table_axis(rc);
            const float a1 = a.a1 - k * coat_trilinear(S.coat_m1, x, y, z),
                        a5 = a.a5 - k * coat_trilinear(S.coat_m5, x, y, z);
            const float3 metal_ss = (a1 - a5) * l.base + make3(a5, a5, a5);
            const float3 dielectric_ss = (a1 - a5) * l.f0_dielectric + make3(a5, a5, a5);
            const float3 specular = l.metallic * metal_ss + (1.0f - l.metallic) * dielectric_ss;
            const float scatter_kept = 1.0f - k * coat_trilinear(S.coat_scatter, x, y, z);
            const float diffuse_kept = 1.0f - k * coat_trilinear(S.coat_diffuse, x, y, z);
            rough::RoughBudgets out{specular + scatter_kept * t.scatter, diffuse_kept * t.diffuse};
            const float coat = k * coat_lobe_albedo(S, rc, cos_o);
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

        // The budget of the density lobe on line `line` (surface_event.cpp surface_lobe).
        __device__ inline float3 lobe_budget(const TauStatic& S, const LawEv& e, int line) {
            const float cos_o = dot(-1.0f * e.along, e.law.m);
            if (e.has_coat && line == e.coat_index) {
                const float flux = cos_o > 0.0f ? e.coat_factor * coat_lobe_albedo(S, e.coat_roughness, cos_o) : 0.0f;
                return (e.cover * flux) * make3(1.0f, 1.0f, 1.0f);
            }
            if (e.kind == LAW_LAMBERT) {
                const float kept =
                    e.has_coat ? lambert_coated_retained(S, fmaxf(cos_o, 0.0f), e.coat_factor, e.coat_roughness) : 1.0f;
                return (e.cover * kept) * e.rho;
            }
            if (e.kind == LAW_ROUGH) {
                rough::RoughBudgets b;
                b.reflected = b.diffuse = make3(0.0f, 0.0f, 0.0f);
                if (cos_o > 0.0f) {
                    b = e.has_coat ? rough_budgets_coated(S, e.metallic, e.roughness, e.rho, cos_o, e.coat_factor,
                                                          e.coat_roughness)
                                   : rough::rough_budgets(S, e.metallic, e.roughness, e.rho, cos_o);
                }
                return e.cover * (line == e.nl ? b.diffuse : b.reflected);
            }
            return make3(0.0f, 0.0f, 0.0f);
        }

        // ---------------------------------------------------------------------------------------------------------------------------------------------
        // kernels

        // The event of every task (met_surface) and its branch lines; present = what the host's event_at would say.
        // One thread an arrival, the arrivals of a warp taken in the order of `perm` (the chunk sorted by the piece
        // they meet: the arrivals of a warp then walk the same tree to the same kind of surface); the tree's node stack
        // lives in shared memory, the record is written where it is made.
        constexpr int EVENT_BLOCK = 128;
        __global__ void k_event(WalkIn X, const TauArrival* tasks, long long n, const int* perm, LawEv* ev) {
            __shared__ int node_stack[NODE_STACK * EVENT_BLOCK];
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            const long long t = perm[i];
            const TauStatic& S = X.S;
            const TauArrival& a = tasks[t];
            const TauPiece& pc = S.piece[a.piece];
            LawEv& e = ev[t];
            Meeting meet;
            float expected_distance = 0.0f;
            int why = 0;
            e.present =
                event_present(X, a, &meet, &expected_distance, &why, StackRef{node_stack + threadIdx.x, EVENT_BLOCK})
                    ? 1
                    : 0;
            e.nbr = 0;
            e.nd = 1;
            e.nl = 0;
            if (!e.present) {
                if (X.W.rejected != nullptr) {
                    const int slot = atomicAdd(X.W.rejected_count, 1);
                    if (slot < X.W.rejected_room) {
                        TauRejected r;
                        r.cell = a.cell;
                        r.piece = a.piece;
                        r.side = a.side;
                        r.face = pc.face;
                        r.met_piece = meet.piece;
                        r.kind = why;
                        r.point = a.point;
                        r.travel = a.travel;
                        r.distance = meet.distance;
                        r.expected = expected_distance;
                        X.W.rejected[slot] = r;
                    }
                }
                return;
            }
            const float3 world_origin = S.cell[a.cell].world_origin;
            // The event as the host's handle holds it (surface_event.cpp pack_surface, met_surface): the side by the
            // geometry, the point from its barycentric coordinates and the arrival direction (a partly covered surface
            // hands the line on in the direction it was given, whole, and keeps the point on 18 bits; another surface
            // keeps the point exactly (one-sided) or on 32 bits (two-sided) and the direction by two components on 31
            // bits).
            e.back = meet.back;
            e.straight = pc.opacity_mode != 0 ? 1 : 0;
            const float FIXED_ONE = 2147483648.0f;
            float2 b = triangle_barycentric(pc.p, meet.point, S.law.eps);
            e.word0 = static_cast<std::uint64_t>(static_cast<std::uint32_t>(a.piece - S.cell[a.cell].piece_base)) |
                      (e.back ? (1ULL << 32) : 0ULL);
            if (e.straight) {
                const float LOW = -0.0625f, SPAN = 1.125f, STEPS = 262143.0f;
                const auto q18 = [&](float v) {
                    const float c = fminf(fmaxf(v, LOW), LOW + SPAN);
                    return static_cast<float>(llroundf((c - LOW) / SPAN * STEPS));
                };
                b = make2(LOW + q18(b.x) / STEPS * SPAN, LOW + q18(b.y) / STEPS * SPAN);
                e.along = a.travel;
                const std::uint64_t qx = static_cast<std::uint64_t>(
                                        q18(triangle_barycentric(pc.p, meet.point, S.law.eps).x)),
                                    qy = static_cast<std::uint64_t>(
                                        q18(triangle_barycentric(pc.p, meet.point, S.law.eps).y));
                e.word0 = (static_cast<std::uint64_t>(a.piece - S.cell[a.cell].piece_base) & ((1ULL << 24) - 1)) |
                          ((qx & 0xffULL) << 24) | (e.back ? (1ULL << 32) : 0ULL) | (1ULL << 34) | ((qx >> 8) << 35) |
                          (qy << 45);
            } else {
                if (pc.flags & PIECE_TWO_SIDED) {
                    const auto qb = [&](float v) {
                        const float c = fminf(fmaxf(v, -1.0f), 2.0f);
                        return static_cast<float>(llroundf((c + 1.0f) / 3.0f * FIXED_ONE));
                    };
                    b = make2(qb(b.x) / FIXED_ONE * 3.0f - 1.0f, qb(b.y) / FIXED_ONE * 3.0f - 1.0f);
                }
                const auto q = [&](float x) {
                    const float c = fminf(fmaxf(x, -1.0f), 1.0f);
                    return static_cast<float>(llroundf((c + 1.0f) * 0.5f * FIXED_ONE));
                };
                const float ca = q(dot(a.travel, pc.t1)) / FIXED_ONE * 2.0f - 1.0f,
                            cc = q(dot(a.travel, pc.t2)) / FIXED_ONE * 2.0f - 1.0f;
                const float zq = 1.0f - ca * ca - cc * cc;
                const float z = sqrtf(zq > 0.0f ? zq : 0.0f);
                e.along = ca * pc.t1 + cc * pc.t2 + (e.back ? z : -z) * pc.m;
            }
            e.point = pc.p[0] + b.x * (pc.p[1] - pc.p[0]) + b.y * (pc.p[2] - pc.p[0]);
            e.front = F3Frame{pc.t1, pc.t2, pc.m};
            e.side = e.back ? F3Frame{pc.t1, -1.0f * pc.t2, -1.0f * pc.m} : e.front;
            e.kind = pc.law_kind;
            e.ior = pc.ior;
            e.metallic = pc.metallic;
            e.roughness = pc.roughness;
            e.rho = base_colour_at(S, pc, world_origin, e.point);
            e.base_lines = e.kind == LAW_LAMBERT ? 0 : (e.kind == LAW_GLASS ? 2 : 1);
            e.has_coat = pc.has_coat;
            int next = e.base_lines;
            e.coat_index = -1;
            e.straight_index = -1;
            if (e.has_coat) {
                e.coat_index = next++;
            }
            if (e.straight) {
                e.straight_index = next++;
            }
            e.nl = next;
            const bool transmits = e.kind == LAW_GLASS;
            const float coverage = coverage_at(S, pc, world_origin, e.point);
            e.cover = (e.back && !pc.tri_two_sided && !transmits) ? 0.0f : coverage;
            e.pass = e.straight ? 1.0f - coverage : 0.0f;
            e.coat_factor = pc.coat_factor;
            e.coat_roughness = pc.coat_roughness;
            if (e.has_coat && (pc.coat_factor_texture >= 0 || pc.coat_roughness_texture >= 0)) {
                const float3 wb = make3(0.0f, 0.0f, 0.0f);
                (void)wb;
                const float2 bb = triangle_barycentric(pc.tp, e.point + world_origin, S.law.eps);
                const float2 uv = (1.0f - bb.x - bb.y) * pc.tuv[0] + bb.x * pc.tuv[1] + bb.y * pc.tuv[2];
                if (pc.coat_factor_texture >= 0) {
                    e.coat_factor *= texture_channel(S, pc.coat_factor_texture, uv, 0);
                }
                if (pc.coat_roughness_texture >= 0) {
                    e.coat_roughness *= texture_channel(S, pc.coat_roughness_texture, uv, 1);
                }
            }
            // the glass body's volume over the path of the line inside it (the handle's inside length: the meeting's
            // distance)
            e.volume = make3(1.0f, 1.0f, 1.0f);
            if (e.kind == LAW_GLASS && e.back) {
                e.volume = make3(bolt::exp_log::exp_f(-pc.attenuation.x * meet.distance),
                                 bolt::exp_log::exp_f(-pc.attenuation.y * meet.distance),
                                 bolt::exp_log::exp_f(-pc.attenuation.z * meet.distance));
            }
            e.law = e.side;
            e.shaded = 0;
            if (pc.smooth || pc.normal_texture >= 0) {
                // shading_normal_at (surface_event.cpp)
                const float3 world = e.point + world_origin;
                const float2 bn = triangle_barycentric(pc.tp, world, S.law.eps);
                const float w0 = 1.0f - bn.x - bn.y;
                float3 shading = pc.m;
                if (pc.smooth) {
                    shading = normalize(w0 * pc.tn[0] + bn.x * pc.tn[1] + bn.y * pc.tn[2]);
                }
                if (pc.normal_texture >= 0) {
                    const float2 uv = w0 * pc.tuv[0] + bn.x * pc.tuv[1] + bn.y * pc.tuv[2];
                    const float3 tangent = w0 * pc.ttan[0] + bn.x * pc.ttan[1] + bn.y * pc.ttan[2];
                    const float sign = w0 * pc.ttan_w[0] + bn.x * pc.ttan_w[1] + bn.y * pc.ttan_w[2];
                    const float3 texel = make3(texture_channel(S, pc.normal_texture, uv, 0),
                                               texture_channel(S, pc.normal_texture, uv, 1),
                                               texture_channel(S, pc.normal_texture, uv, 2));
                    shading =
                        mapped_normal(tangent_frame(shading, tangent, sign, pc.tp, pc.tuv), texel, pc.normal_scale);
                }
                if (shading.x != pc.m.x || shading.y != pc.m.y || shading.z != pc.m.z) {
                    const float3 wo = -1.0f * e.along;
                    float3 nn = dot(shading, e.side.m) < 0.0f ? -1.0f * shading : shading;
                    const float cos_o = dot(wo, nn);
                    if (cos_o < 0.0f) {
                        const float3 q = normalize(nn - cos_o * wo);
                        nn = normalize(S.law.bend * wo + sqrtf(1.0f - S.law.bend * S.law.bend) * q);
                    }
                    const float3 glossy = raised_normal(S.law, e.side.m, nn, wo);
                    e.shaded = 1;
                    e.law = frame_about_normal(e.kind == LAW_LAMBERT && !e.has_coat ? nn : glossy);
                }
            }
            if (e.kind == LAW_ROUGH) {
                e.rp = rough::rough_prepare(S, e.metallic, e.roughness, e.rho, e.law, -1.0f * e.along);
            }
            // split_law (formula_law.cpp): a line whose two probe draws give one direction is a branch, else a density
            // lobe; the field-law line (index nl) is the last density lobe
            e.nd = 0;
            for (int i = 0; i < e.nl; ++i) {
                const Line p = event_line(S, e, i, make2(0.3f, 0.7f));
                const Line q = event_line(S, e, i, make2(0.8f, 0.2f));
                if (p.dir.x == q.dir.x && p.dir.y == q.dir.y && p.dir.z == q.dir.z) {
                    const Line d = event_line(S, e, i, make2(0.5f, 0.5f));
                    if (positive(d.weight) && e.nbr < MAX_BRANCHES) {
                        e.branch_dir[e.nbr] = d.dir;
                        e.branch_w[e.nbr] = d.weight;
                        ++e.nbr;
                    }
                } else if (e.nd < MAX_LOBES - 1) {
                    e.lobe_line[e.nd++] = i;
                }
            }
            e.lobe_line[e.nd++] = e.nl;
            e.branch_lines = e.nl - (e.nd - 1);
        }

        // ============================================================================================================
        // The law's draws, lobes and lines of a chunk. The draws are a STRUCTURE OF ARRAYS (13 fields; the index of a
        // word is field * stride + draw * nt + th, th = lobe * m + arrival): at a draw the 32 lanes of a (arrival,
        // lobe) warp read 32 consecutive words, and a lobe is a thread; the draws are made by the same thread (a loop
        // over the draws), which writes consecutive words too. The lines are placed where they are drawn (a thread a
        // slot, the empty ones return after reading the stored weight), the arrival's own record (`ArrInfo`) holding
        // what a placing thread needs of the arrival.

        enum { F_DX = 0, F_DY, F_DZ, F_DEN, F_RX, F_RY, F_RZ, F_WX, F_WY, F_WZ, F_SX, F_SY, F_SZ, F_COUNT };
        struct DrawSoA {
            float* p;
            long long stride; // the words of one field
            int nt;           // arrivals * MAX_LOBES of the chunk
            int m;            // the arrivals of the chunk
            int dmax;         // the most draws of a lobe
        };
        __device__ inline float& ds_at(const DrawSoA& d, int f, int k, int th) {
            return d.p[static_cast<long long>(f) * d.stride + static_cast<long long>(k) * d.nt + th];
        }
        // The slots of the placed lines, ARRIVAL by arrival (the host's order of the lines of an arrival: the branches,
        // then each lobe's draws): the records of the chunk are compacted in this order, and the sums by key of B add
        // the lines of a key in it, as the host does; a sum that decides keeps the host's order.
        __host__ __device__ inline long long slots_of_arrival(int dmax) {
            return MAX_BRANCHES + static_cast<long long>(MAX_LOBES) * dmax;
        }
        __device__ inline long long branch_slot(const DrawSoA& d, long long t, int j) {
            return t * slots_of_arrival(d.dmax) + j;
        }
        __device__ inline long long draw_slot(const DrawSoA& d, long long t, int lobe, int k) {
            return t * slots_of_arrival(d.dmax) + MAX_BRANCHES + static_cast<long long>(lobe) * d.dmax + k;
        }

        // What the placing threads need of an arrival (made by k_resp): the piece's normal, the arrival's weight and
        // state, its own patch and the far side's, the counts of its lines (zero where the law was not asked).
        struct alignas(16) ArrInfo {
            float3 pm;
            float w;
            int side, patch, far, a, cell, from_entry, nbr, nd, D, narrow, pad0, pad1;
        };

        // What a (arrival, lobe) thread leaves for the arrival's thread.
        struct LobeOut {
            float3 budget, loss, excess, shortfall, dropped, raw_mean, stored;
            int narrow, npos, other; // other: a draw with a stored weight leaves to the other side of the piece
        };
        // A term of the six accounts of a lobe (summed by key, cell * stride + material * 16 + line).
        struct LobeTerm {
            float v[6];
        };
        struct Sum6 {
            __host__ __device__ LobeTerm operator()(const LobeTerm& x, const LobeTerm& y) const {
                LobeTerm r;
                for (int i = 0; i < 6; ++i) {
                    r.v[i] = x.v[i] + y.v[i];
                }
                return r;
            }
        };

        // One thread a draw (the lanes of a warp are the draws of two (arrival, lobe) pairs: the event record is read
        // once for them); a block makes P pairs, P * dmax threads, and writes their draws to the arrays of the
        // structure through shared memory, so that at a draw the P pairs' words are consecutive (P = 32 for 16 draws:
        // 128 bytes a row).
        __global__ void k_draw(TauStatic S, const TauArrival* tasks, long long m, const LawEv* ev, int dmax, int pairs,
                               DrawSoA ds) {
            extern __shared__ float sh_draw[];
            const int row = dmax + 1; // (a padded row: the lanes of a warp read different banks)
            const int p = threadIdx.x / dmax, k = threadIdx.x % dmax;
            const int th = blockIdx.x * pairs + p;
            float v[F_COUNT];
            for (int f = 0; f < F_COUNT; ++f) {
                v[f] = 0.0f;
            }
            if (th < ds.nt) {
                const int lobe = th / ds.m, t = th % ds.m;
                const LawEv& e = ev[t];
                if (e.present && lobe < e.nd) {
                    const int lu = S.cell[tasks[t].cell].l_u;
                    if (k < lu * lu) {
                        const Line d = event_line(S, e, e.lobe_line[lobe],
                                                  lattice_numbers(k, lu, make2(NUMBER_SHIFT_X, NUMBER_SHIFT_Y)));
                        v[F_DX] = d.dir.x;
                        v[F_DY] = d.dir.y;
                        v[F_DZ] = d.dir.z;
                        v[F_DEN] = d.density;
                        v[F_RX] = d.raw.x;
                        v[F_RY] = d.raw.y;
                        v[F_RZ] = d.raw.z;
                        v[F_WX] = d.weight.x;
                        v[F_WY] = d.weight.y;
                        v[F_WZ] = d.weight.z;
                    }
                }
            }
            for (int f = 0; f < F_COUNT; ++f) {
                sh_draw[f * pairs * row + p * row + k] = v[f];
            }
            __syncthreads();
            // out: a thread a (draw, pair) with the pair fastest
            const int pp = threadIdx.x % pairs, kk = threadIdx.x / pairs;
            const int th_out = blockIdx.x * pairs + pp;
            if (th_out < ds.nt && kk < dmax) {
                for (int f = 0; f < F_COUNT; ++f) {
                    ds_at(ds, f, kk, th_out) = sh_draw[f * pairs * row + pp * row + kk];
                }
            }
        }

        // formula_law.cpp lobe_projected_angle: the projected solid angle of the lobe of the draws about axis.
        __device__ inline float projected_angle(const LawDraw* dr0, int count_draws, float3 axis, long long ds = 1) {
            float sum = 0.0f, weighted_cosine = 0.0f;
            int count = 0;
            const bool along = dot(axis, axis) > 0.0f;
            for (int k = 0; k < count_draws; ++k) {
                if (!(dr0[k * ds].density > 0.0f)) {
                    continue;
                }
                sum += dr0[k * ds].density;
                weighted_cosine += dr0[k * ds].density * (along ? fabsf(dot(dr0[k * ds].dir, axis)) : 1.0f);
                ++count;
            }
            if (count == 0 || !(sum > 0.0f)) {
                return 0.0f;
            }
            const float solid_angle = static_cast<float>(count) / sum;
            return solid_angle * (weighted_cosine / sum);
        }

        // stored_weights with a budget (formula_law.cpp), the lobe of surface_lobe for this event; fills `stored` of
        // the draws.
        struct Account {
            float3 budget, loss, excess, shortfall, dropped, raw_mean, stored;
        };
        __device__ inline Account stored_weights(const TauStatic& S, const LawEv& e, int line, LawDraw* dr0, int count,
                                                 long long ds = 1) {
            Account acc;
            const float3 budget = lobe_budget(S, e, line);
            float3 total = make3(0.0f, 0.0f, 0.0f);
            for (int k = 0; k < count; ++k) {
                total = total + dr0[k * ds].raw;
            }
            float3 kept = make3(0.0f, 0.0f, 0.0f);
            for (int k = 0; k < count; ++k) {
                kept = kept + dr0[k * ds].w;
            }
            const float n = static_cast<float>(count);
            const float a[3] = {budget.x, budget.y, budget.z}, t[3] = {total.x, total.y, total.z},
                        w_total[3] = {kept.x, kept.y, kept.z};
            float loss[3] = {0.0f, 0.0f, 0.0f}, excess[3] = {0.0f, 0.0f, 0.0f}, shortfall[3] = {0.0f, 0.0f, 0.0f},
                  scale[3] = {0.0f, 0.0f, 0.0f}, dropped[3] = {0.0f, 0.0f, 0.0f};
            for (int c = 0; c < 3; ++c) {
                const float mean_raw = t[c] / n;
                const float ex = mean_raw - a[c], sh = a[c] - mean_raw;
                excess[c] = ex > 0.0f ? ex : 0.0f;
                shortfall[c] = sh > 0.0f ? sh : 0.0f;
                if (a[c] > 0.0f) {
                    if (t[c] > 0.0f) {
                        scale[c] = a[c] / t[c];
                        const float dr_ = a[c] * (1.0f - w_total[c] / t[c]);
                        dropped[c] = dr_ > 0.0f ? dr_ : 0.0f;
                    } else {
                        loss[c] = a[c];
                    }
                }
            }
            float3 sum_stored = make3(0.0f, 0.0f, 0.0f);
            for (int k = 0; k < count; ++k) {
                dr0[k * ds].stored =
                    make3(dr0[k * ds].w.x * scale[0], dr0[k * ds].w.y * scale[1], dr0[k * ds].w.z * scale[2]);
            }
            for (int k = 0; k < count; ++k) {
                sum_stored = sum_stored + dr0[k * ds].stored;
            }
            acc.budget = budget;
            acc.raw_mean = make3(t[0] / n, t[1] / n, t[2] / n);
            acc.stored = sum_stored;
            acc.loss = make3(loss[0], loss[1], loss[2]);
            acc.dropped = make3(dropped[0], dropped[1], dropped[2]);
            acc.excess = make3(excess[0], excess[1], excess[2]);
            acc.shortfall = make3(shortfall[0], shortfall[1], shortfall[2]);
            return acc;
        }

        // projected_angle and stored_weights on the arrays of the structure: the same operations in the same order.
        __device__ inline float projected_angle_soa(const DrawSoA& ds, int th, int count_draws, float3 axis) {
            float sum = 0.0f, weighted_cosine = 0.0f;
            int count = 0;
            const bool along = dot(axis, axis) > 0.0f;
            for (int k = 0; k < count_draws; ++k) {
                const float density = ds_at(ds, F_DEN, k, th);
                if (!(density > 0.0f)) {
                    continue;
                }
                const float3 dir = make3(ds_at(ds, F_DX, k, th), ds_at(ds, F_DY, k, th), ds_at(ds, F_DZ, k, th));
                sum += density;
                weighted_cosine += density * (along ? fabsf(dot(dir, axis)) : 1.0f);
                ++count;
            }
            if (count == 0 || !(sum > 0.0f)) {
                return 0.0f;
            }
            const float solid_angle = static_cast<float>(count) / sum;
            return solid_angle * (weighted_cosine / sum);
        }
        __device__ inline Account stored_weights_soa(const TauStatic& S, const LawEv& e, int line, const DrawSoA& ds,
                                                     int th, int count) {
            Account acc;
            const float3 budget = lobe_budget(S, e, line);
            float3 total = make3(0.0f, 0.0f, 0.0f);
            for (int k = 0; k < count; ++k) {
                total = total + make3(ds_at(ds, F_RX, k, th), ds_at(ds, F_RY, k, th), ds_at(ds, F_RZ, k, th));
            }
            float3 kept = make3(0.0f, 0.0f, 0.0f);
            for (int k = 0; k < count; ++k) {
                kept = kept + make3(ds_at(ds, F_WX, k, th), ds_at(ds, F_WY, k, th), ds_at(ds, F_WZ, k, th));
            }
            const float n = static_cast<float>(count);
            const float a[3] = {budget.x, budget.y, budget.z}, t[3] = {total.x, total.y, total.z},
                        w_total[3] = {kept.x, kept.y, kept.z};
            float loss[3] = {0.0f, 0.0f, 0.0f}, excess[3] = {0.0f, 0.0f, 0.0f}, shortfall[3] = {0.0f, 0.0f, 0.0f},
                  scale[3] = {0.0f, 0.0f, 0.0f}, dropped[3] = {0.0f, 0.0f, 0.0f};
            for (int c = 0; c < 3; ++c) {
                const float mean_raw = t[c] / n;
                const float ex = mean_raw - a[c], sh = a[c] - mean_raw;
                excess[c] = ex > 0.0f ? ex : 0.0f;
                shortfall[c] = sh > 0.0f ? sh : 0.0f;
                if (a[c] > 0.0f) {
                    if (t[c] > 0.0f) {
                        scale[c] = a[c] / t[c];
                        const float dr_ = a[c] * (1.0f - w_total[c] / t[c]);
                        dropped[c] = dr_ > 0.0f ? dr_ : 0.0f;
                    } else {
                        loss[c] = a[c];
                    }
                }
            }
            float3 sum_stored = make3(0.0f, 0.0f, 0.0f);
            for (int k = 0; k < count; ++k) {
                const float sx = ds_at(ds, F_WX, k, th) * scale[0], sy = ds_at(ds, F_WY, k, th) * scale[1],
                            sz = ds_at(ds, F_WZ, k, th) * scale[2];
                ds_at(ds, F_SX, k, th) = sx;
                ds_at(ds, F_SY, k, th) = sy;
                ds_at(ds, F_SZ, k, th) = sz;
                sum_stored = sum_stored + make3(sx, sy, sz);
            }
            acc.budget = budget;
            acc.raw_mean = make3(t[0] / n, t[1] / n, t[2] / n);
            acc.stored = sum_stored;
            acc.loss = make3(loss[0], loss[1], loss[2]);
            acc.dropped = make3(dropped[0], dropped[1], dropped[2]);
            acc.excess = make3(excess[0], excess[1], excess[2]);
            acc.shortfall = make3(shortfall[0], shortfall[1], shortfall[2]);
            return acc;
        }

        // One thread a (arrival, lobe): the narrow rule, the stored weights, the six account terms (written to the
        // lobe's own place, no atomic), the number of draws with a stored weight.
        __global__ void k_stored(TauStatic S, const TauArrival* tasks, long long m, const LawEv* ev, int dmax,
                                 DrawSoA ds, LobeOut* lo, int* lkey, LobeTerm* lval, long long lobe_stride,
                                 int sentinel) {
            const int th = static_cast<int>(static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x);
            if (th >= ds.nt) {
                return;
            }
            const int j = th / ds.m, t = th % ds.m;
            const LawEv& e = ev[t];
            LobeOut out;
            out.budget = out.loss = out.excess = out.shortfall = out.dropped = out.raw_mean = out.stored =
                make3(0.0f, 0.0f, 0.0f);
            out.narrow = out.npos = out.other = 0;
            lkey[th] = sentinel;
            if (!e.present || j >= e.nd) {
                lo[th] = out;
                return;
            }
            const TauArrival& a = tasks[t];
            const TauCellDesc& cd = S.cell[a.cell];
            const int D = cd.l_u * cd.l_u;
            const TauPatch& P = S.patch[a.patch];
            const TauPiece& pc = S.piece[a.piece];
            const float square = TAU_PI / static_cast<float>(cd.K * cd.K);
            const float projected = projected_angle_soa(ds, th, D, P.m);
            out.narrow = (projected > 0.0f && projected < square && e.lobe_line[j] < 32) ? 1 : 0;
            const Account acc = stored_weights_soa(S, e, e.lobe_line[j], ds, th, D);
            out.budget = acc.budget;
            out.loss = acc.loss;
            out.excess = acc.excess;
            out.shortfall = acc.shortfall;
            out.dropped = acc.dropped;
            out.raw_mean = acc.raw_mean;
            out.stored = acc.stored;
            for (int k = 0; k < D; ++k) {
                const float3 st = make3(ds_at(ds, F_SX, k, th), ds_at(ds, F_SY, k, th), ds_at(ds, F_SZ, k, th));
                if (positive(st)) {
                    ++out.npos;
                    const float3 dir = make3(ds_at(ds, F_DX, k, th), ds_at(ds, F_DY, k, th), ds_at(ds, F_DZ, k, th));
                    const int side = dot(dir, pc.m) >= 0.0f ? 1 : -1;
                    out.other |= side != a.side ? 1 : 0;
                }
            }
            lo[th] = out;
            // the lobe's account by material and line (the arrival's own weight w): a term, summed by key afterwards
            LobeTerm term;
            term.v[0] = a.w;
            term.v[1] = a.w * mean3(acc.budget);
            term.v[2] = a.w * mean3(acc.raw_mean);
            term.v[3] = a.w * mean3(acc.stored);
            term.v[4] = a.w * mean3(acc.dropped);
            term.v[5] = a.w * mean3(acc.loss);
            lval[th] = term;
            lkey[th] = static_cast<int>(static_cast<long long>(a.cell) * lobe_stride + pc.material * 16 +
                                        (e.lobe_line[j] < 15 ? e.lobe_line[j] : 15));
        }

        // One thread an arrival: the response's sums over its lobes in lobe order (they feed the decisions), and the
        // far side's patch, found once (the patch of a line depends on the direction only through its side of the
        // piece).
        __global__ void k_resp(TauStatic S, const TauArrival* tasks, long long m, const LawEv* ev, const LobeOut* lo,
                               LawResp* rs, ArrInfo* ai, TauLedger* ledger) {
            const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= m) {
                return;
            }
            const LawEv& e = ev[t];
            ArrInfo info;
            info.pm = make3(0.0f, 0.0f, 0.0f);
            info.w = 0.0f;
            info.side = info.patch = info.far = info.a = info.cell = info.from_entry = 0;
            info.nbr = info.nd = info.D = info.narrow = info.pad0 = info.pad1 = 0;
            info.far = -2;
            if (!e.present) {
                ai[t] = info;
                return;
            }
            const TauArrival& a = tasks[t];
            LawResp r;
            r.budget = r.loss = r.dropped = r.excess = r.shortfall = r.branch_sum = make3(0.0f, 0.0f, 0.0f);
            const TauPiece& pc = S.piece[a.piece];
            bool other = false;
            for (int i = 0; i < e.nbr; ++i) {
                r.branch_sum = r.branch_sum + e.branch_w[i];
                other = other || ((dot(e.branch_dir[i], pc.m) >= 0.0f ? 1 : -1) != a.side);
            }
            int npos = 0, nn = 0;
            for (int j = 0; j < MAX_LOBES; ++j) {
                r.narrow[j] = 0;
                r.raw_mean[j] = r.stored_sum[j] = r.lobe_budget[j] = r.lobe_loss[j] = r.lobe_dropped[j] =
                    make3(0.0f, 0.0f, 0.0f);
                if (j >= e.nd) {
                    continue;
                }
                const LobeOut& l = lo[j * m + t];
                r.narrow[j] = l.narrow;
                r.budget = r.budget + l.budget;
                r.loss = r.loss + l.loss;
                r.excess = r.excess + l.excess;
                r.shortfall = r.shortfall + l.shortfall;
                r.dropped = r.dropped + l.dropped;
                r.raw_mean[j] = l.raw_mean;
                r.stored_sum[j] = l.stored;
                r.lobe_budget[j] = l.budget;
                r.lobe_loss[j] = l.loss;
                r.lobe_dropped[j] = l.dropped;
                npos += l.npos;
                nn += l.narrow;
                other = other || l.other != 0;
            }
            r.n_positive = npos;
            rs[t] = r;
            if (nn > 0) {
                add_ll(&ledger[a.cell].narrow_lobes, static_cast<long long>(nn));
                add_ll(&ledger[a.cell].narrow_arrivals, 1LL);
            }
            if (other) {
                info.far = tau_find(S, a.piece, -a.side, a.point);
            }
            info.pm = pc.m;
            info.w = a.w;
            info.side = a.side;
            info.patch = a.patch;
            info.a = a.a;
            info.cell = a.cell;
            info.from_entry = (a.flags & ARRIVAL_FROM_ENTRY) != 0 ? 1 : 0;
            info.nbr = e.nbr;
            info.nd = e.nd;
            info.D = S.cell[a.cell].l_u * S.cell[a.cell].l_u;
            for (int j = 0; j < MAX_LOBES; ++j) {
                info.narrow |= (j < e.nd && r.narrow[j] != 0) ? (1 << j) : 0;
            }
            ai[t] = info;
        }

        // The placement of one line (formula_tau.cpp 783 to 835): the square of its direction on the patch it goes out
        // on.
        __device__ inline void place_line(const TauStatic& S, const ArrInfo& in, float3 dir, float3 weight, bool ray,
                                          TauLedger* ledger, int* lcode, TauLawRec* lrec) {
            const int out_side = dot(dir, in.pm) >= 0.0f ? 1 : -1;
            const int q = out_side == in.side ? in.patch : in.far;
            TauLawRec rec;
            rec.l = -1;
            rec.a = in.a;
            rec.from_entry = in.from_entry;
            rec.v[0] = rec.v[1] = rec.v[2] = 0.0f;
            int code;
            if (ray) {
                // R leaves by ray, not a patch state
                if (q < 0) {
                    code = LC_RAY_NO_PATCH;
                } else if (tau_leaving_state(S, q, dir) < 0) {
                    code = LC_RAY_NO_SQUARE;
                } else {
                    code = LC_RAY;
                }
            } else {
                const int l = q >= 0 ? tau_leaving_state(S, q, dir) : -1;
                if (l >= 0) {
                    code = LC_PLACED;
                    rec.l = l;
                    rec.v[0] = in.w * weight.x;
                    rec.v[1] = in.w * weight.y;
                    rec.v[2] = in.w * weight.z;
                } else {
                    add_ll(&ledger[in.cell].law_lost, 1LL);
                    code = q < 0 ? LC_LOST_NO_PATCH : LC_LOST_NO_SQUARE;
                }
            }
            *lcode = code;
            *lrec = rec;
        }

        // The branches: a thread a (arrival, branch), the empty ones return at the arrival's record.
        __global__ void k_place_branch(TauStatic S, const ArrInfo* ai, const LawEv* ev, long long m, long long slots,
                                       TauLedger* ledger, int* lcode, TauLawRec* lrec) {
            const long long id = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (id >= m * MAX_BRANCHES) {
                return;
            }
            const int t = static_cast<int>(id / MAX_BRANCHES), j = static_cast<int>(id % MAX_BRANCHES);
            const ArrInfo in = ai[t];
            if (j >= in.nbr) {
                return;
            }
            const LawEv& e = ev[t];
            place_line(S, in, e.branch_dir[j], e.branch_w[j], in.from_entry != 0, ledger, lcode + t * slots + j,
                       lrec + t * slots + j);
        }
        // The draws: a thread a (draw, arrival, lobe), the lanes consecutive (arrival, lobe) of one draw; a draw
        // without a stored weight returns after reading it. Outputs at the draw's place of the structure.
        __global__ void k_place_draw(TauStatic S, const ArrInfo* ai, DrawSoA ds, TauLedger* ledger, int* lcode,
                                     TauLawRec* lrec) {
            const long long id = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (id >= static_cast<long long>(ds.nt) * ds.dmax) {
                return;
            }
            const int k = static_cast<int>(id / ds.nt), th = static_cast<int>(id % ds.nt);
            const int lobe = th / ds.m, t = th % ds.m;
            const ArrInfo in = ai[t];
            if (lobe >= in.nd || k >= in.D) {
                return;
            }
            const float3 st = make3(ds_at(ds, F_SX, k, th), ds_at(ds, F_SY, k, th), ds_at(ds, F_SZ, k, th));
            if (!positive(st)) {
                return;
            }
            const float3 dir = make3(ds_at(ds, F_DX, k, th), ds_at(ds, F_DY, k, th), ds_at(ds, F_DZ, k, th));
            const bool narrow = ((in.narrow >> lobe) & 1) != 0;
            const long long at = draw_slot(ds, t, lobe, k);
            place_line(S, in, dir, st, in.from_entry != 0 && narrow, ledger, lcode + at, lrec + at);
        }

        // One thread an arrival, after the placement: the sums of the response, the arrival's record, the ledger's
        // terms and the passivity test (formula_tau.cpp 836 to 923). The second lattice's invariance test is a kernel
        // of its own (k_shift). No array lives on the stack: the sums are scalars, the trace's list is written where it
        // goes.
        __global__ void k_final(TauStatic S, const TauArrival* tasks, long long n, const LawEv* ev, const LawResp* rs,
                                DrawSoA ds, const int* lcode, const TauLawRec* lrec, unsigned char* sflag,
                                TauLedger* ledger, TauArrivalRec* arr) {
            const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= n) {
                return;
            }
            const TauArrival& a = tasks[t];
            const TauCellDesc& cd = S.cell[a.cell];
            const LawEv& e = ev[t];
            TauLedger* L = ledger + a.cell;
            TauArrivalRec rec;
            rec.a = a.a;
            rec.phase = a.phase;
            rec.flags = a.flags & ARRIVAL_FROM_ENTRY;
            rec.w = a.w;
            rec.albedo[0] = rec.albedo[1] = rec.albedo[2] = 0.0f;
            rec.rays[0] = rec.rays[1] = rec.rays[2] = 0.0f;
            rec.x_num_terms = rec.z_num_terms = 0;
            rec.allowance = 0.0f;
            sflag[t] = 0;
            add_ll(&L->arrivals, 1LL);
            if (S.terms != nullptr) {
                S.terms[t].cell = -1;
            }
            if (!e.present) {
                // the host's event_at refused it: no response, the arrival is not booked
                add_ll(&L->law_lost, 1LL);
                if (a.entry_key == 0) {
                    add_ll(&L->probes,
                           1LL); // the arrival's own second event_at (a crossing's known event failed first)
                }
                rec.a = -1;
                arr[t] = rec;
                return;
            }
            const LawResp& r = rs[t];
            const bool from_entry = (a.flags & ARRIVAL_FROM_ENTRY) != 0;
            const int D = cd.l_u * cd.l_u;
            // sums in the host's order: the branches, the wide lines (lobe by lobe), the narrow lines
            float3 represented = make3(0.0f, 0.0f, 0.0f), unrepresented = make3(0.0f, 0.0f, 0.0f),
                   rays = make3(0.0f, 0.0f, 0.0f);
            int rays_terms = 0, placed_terms = 0;
            int tn0 = 0, tn1 = 0, tn2 = 0, trace_np = 0;
            float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f;
            unsigned trace_hash = 2166136261u;
            // the ledger's terms (formula_tau.hpp ArrivalTerm): masses of the three sets, weights to states and lost by
            // the side of the entry, the first rays and the lines placed on no patch or square
            float mass0 = 0.0f, mass1 = 0.0f, mass2 = 0.0f, to_x = 0.0f, to_z = 0.0f, lost_x = 0.0f, lost_z = 0.0f,
                  ray_np = 0.0f, ray_ns = 0.0f, unrep_np = 0.0f, unrep_ns = 0.0f;
            const auto take = [&](int set, int code, int placed, float3 weight) {
                {
                    const int placed_l = (code == LC_RAY || code == LC_RAY_NO_PATCH || code == LC_RAY_NO_SQUARE)
                                             ? -3
                                             : (placed >= 0 ? placed - cd.leave_base : placed);
                    if (S.trace != nullptr && trace_np < 6) {
                        S.trace[t].placed[trace_np] = placed_l;
                    }
                    ++trace_np;
                    trace_hash = (trace_hash ^ static_cast<unsigned>(placed_l + 7)) * 16777619u;
                }
                const float mean = mean3(weight);
                if (set == 0) {
                    ++tn0;
                    ts0 += mean;
                } else if (set == 1) {
                    ++tn1;
                    ts1 += mean;
                } else {
                    ++tn2;
                    ts2 += mean;
                }
                // the ledger's terms, as the host adds them (formula_tau.cpp arrival): w (x + y + z) / 3 for a
                // mass, w times the mean for the weights to states and lost
                const float mass_term = (a.w * (weight.x + weight.y + weight.z)) / 3.0f;
                const float line_mean = (weight.x + weight.y + weight.z) / 3.0f;
                if (set == 0) {
                    mass0 += mass_term;
                } else if (set == 1) {
                    mass1 += mass_term;
                } else {
                    mass2 += mass_term;
                }
                if (code == LC_RAY_NO_PATCH) {
                    ray_np += mass_term;
                } else if (code == LC_RAY_NO_SQUARE) {
                    ray_ns += mass_term;
                } else if (code == LC_PLACED) {
                    (from_entry ? to_x : to_z) += a.w * line_mean;
                } else if (code == LC_LOST_NO_PATCH || code == LC_LOST_NO_SQUARE) {
                    (from_entry ? lost_x : lost_z) += a.w * line_mean;
                    (code == LC_LOST_NO_PATCH ? unrep_np : unrep_ns) += mass_term;
                }
                if (code == LC_RAY || code == LC_RAY_NO_PATCH || code == LC_RAY_NO_SQUARE) {
                    rays = rays + a.w * weight;
                    ++rays_terms;
                    represented = represented + weight;
                } else if (code == LC_PLACED) {
                    represented = represented + weight;
                    ++placed_terms;
                } else {
                    unrepresented = unrepresented + weight;
                }
            };
            for (int j = 0; j < e.nbr; ++j) {
                const long long i = branch_slot(ds, t, j);
                take(0, lcode[i], lrec[i].l, e.branch_w[j]);
            }
            for (int set = 1; set < 3; ++set) {
                for (int lobe = 0; lobe < e.nd; ++lobe) {
                    if ((set == 2) != (r.narrow[lobe] != 0)) {
                        continue;
                    }
                    const int th = lobe * ds.m + static_cast<int>(t);
                    for (int k = 0; k < D; ++k) {
                        const long long i = draw_slot(ds, t, lobe, k);
                        const int code = lcode[i];
                        if (code == LC_NONE) {
                            continue;
                        }
                        take(set, code, lrec[i].l,
                             make3(ds_at(ds, F_SX, k, th), ds_at(ds, F_SY, k, th), ds_at(ds, F_SZ, k, th)));
                    }
                }
            }
            if (S.trace != nullptr) {
                TauTraceRec& tr = S.trace[t];
                tr.cell = a.cell;
                tr.piece = a.piece - cd.piece_base;
                tr.side = a.side;
                tr.state = a.a - cd.arrive_base;
                tr.from_entry = from_entry ? 1 : 0;
                tr.w = a.w;
                tr.nbranch = tn0;
                tr.nwide = tn1;
                tr.nnarrow = tn2;
                tr.narrow_bits = 0;
                for (int j = 0; j < e.nd; ++j) {
                    if (r.narrow[j] != 0 && e.lobe_line[j] < 32) {
                        tr.narrow_bits |= 1u << e.lobe_line[j];
                    }
                }
                tr.point = a.point;
                tr.travel = a.travel;
                tr.sum_branch = ts0;
                tr.sum_wide = ts1;
                tr.sum_narrow = ts2;
                for (int q = trace_np < 6 ? trace_np : 6; q < 6; ++q) {
                    tr.placed[q] = -9;
                }
                tr.placed_hash = trace_hash;
                tr.nplaced = trace_np;
            }
            // law_draws: the lines the law was asked for (2 per ray line in the split, then the branches and the
            // lattices)
            const int branch_lines = e.branch_lines;
            add_ll(&L->law_draws, 2LL * e.nl + branch_lines + static_cast<long long>(e.nd) * D);
            rec.rays[0] = rays.x;
            rec.rays[1] = rays.y;
            rec.rays[2] = rays.z;
            rec.x_num_terms = from_entry ? rays_terms + placed_terms : 0;
            rec.z_num_terms = from_entry ? 0 : placed_terms;
            // the account and the tests, where every lobe has a budget
            const int count_lines = e.nbr + r.n_positive;
            const float lobe_mean_excess = (r.excess.x + r.excess.y + r.excess.z) / 3.0f;
            const float lobe_mean_shortfall = (r.shortfall.x + r.shortfall.y + r.shortfall.z) / 3.0f;
            const float3 lost = unrepresented + r.loss;
            const bool whole = !(r.dropped.x > 0.0f || r.dropped.y > 0.0f || r.dropped.z > 0.0f || lost.x > 0.0f ||
                                 lost.y > 0.0f || lost.z > 0.0f);
            const float3 expected = r.branch_sum + r.budget;
            const float tol = ULPS_PER_TERM * static_cast<float>(count_lines + 4) * EPS;
            // (a share of the arrivals is asked the second lattice's test, by k_shift)
            sflag[t] = (whole && (a.order % 8) == 7) ? 1 : 0;
            rec.allowance = tol;
            if (S.terms != nullptr) {
                float* v = S.terms[t].v;
                S.terms[t].cell = a.cell;
                v[0] = mass0;
                v[1] = mass1;
                v[2] = mass2;
                v[3] = to_z;
                v[4] = lost_z;
                v[5] = to_x;
                v[6] = lost_x;
                v[7] = ray_np;
                v[8] = ray_ns;
                v[9] = unrep_np;
                v[10] = unrep_ns;
                v[11] = a.w;
                v[12] = a.w * lobe_mean_excess;
                v[13] = a.w * lobe_mean_shortfall;
                v[14] = (a.w * (lost.x + lost.y + lost.z)) / 3.0f;
            }
            {
                const float top = fmaxf(fmaxf(expected.x, expected.y), expected.z);
                atomicMax(reinterpret_cast<unsigned int*>(&L->response_top), __float_as_uint(top > 0.0f ? top : 0.0f));
                const float3 gap = represented + lost + r.dropped - expected;
                if (!(top <= 1.0f + tol) || !(expected.x >= 0.0f && expected.y >= 0.0f && expected.z >= 0.0f)) {
                    atomicCAS(&L->response_fault, 0, 1);
                    L->fault_a = top;
                    L->fault_b = static_cast<float>(e.kind) + 0.001f * static_cast<float>(e.nbr) +
                                 1000.0f * (expected.x < 0.0f || expected.y < 0.0f || expected.z < 0.0f ? 1.0f : 0.0f);
                    L->fault_state = a.a;
                } else if (!(fabsf(gap.x) <= tol && fabsf(gap.y) <= tol && fabsf(gap.z) <= tol)) {
                    atomicCAS(&L->response_fault, 0, 2);
                }
            }
            arr[t] = rec;
        }

        // The second lattice's invariance test (formula_tau.cpp: a share of the arrivals whose response is represented
        // whole has the same stored total whatever the lattice's shift): a kernel of its own, over the flagged
        // arrivals, so that the lines it draws again do not weigh on k_final's registers.
        __global__ void k_shift(TauStatic S, const TauArrival* tasks, const int* flagged, const int* nflagged,
                                const LawEv* ev, const LawResp* rs, TauLedger* ledger, LawDraw* scratch, int cap) {
            const int at = static_cast<int>(static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x);
            if (at >= *nflagged) {
                return;
            }
            const int t = flagged[at];
            const TauArrival& a = tasks[t];
            const TauCellDesc& cd = S.cell[a.cell];
            const LawEv& e = ev[t];
            const LawResp& r = rs[t];
            TauLedger* L = ledger + a.cell;
            const int D = cd.l_u * cd.l_u;
            const float3 expected = r.branch_sum + r.budget;
            if (L->response_fault == 0) {
                // the second lattice's shift: the complement of the law's
                const float2 other = make2(1.0f - NUMBER_SHIFT_X, 1.0f - NUMBER_SHIFT_Y);
                const int count = D < MAXD ? D : MAXD;
                float3 wide = make3(0.0f, 0.0f, 0.0f), narrow_sum = make3(0.0f, 0.0f, 0.0f),
                       total_second = make3(0.0f, 0.0f, 0.0f);
                int terms2 = 4;
                bool second_whole = true;
                for (int i = 0; i < e.nbr; ++i) {
                    total_second = total_second + e.branch_w[i];
                    ++terms2;
                }
                // the lobes' lines, in the host's order: the wide lobes' lines in lobe order, then the narrow lobes'
                float3 acc_wide = make3(0.0f, 0.0f, 0.0f), acc_narrow = make3(0.0f, 0.0f, 0.0f);
                for (int pass = 0; pass < 2; ++pass) {
                    for (int j = 0; j < e.nd; ++j) {
                        LawDraw* second =
                            scratch +
                            at; // (a buffer, not the stack; draw k of flagged arrival `at` is second[k * cap])
                        for (int k = 0; k < count; ++k) {
                            const Line d = event_line(S, e, e.lobe_line[j], lattice_numbers(k, cd.l_u, other));
                            second[static_cast<long long>(k) * cap].dir = d.dir;
                            second[static_cast<long long>(k) * cap].density = d.density;
                            second[static_cast<long long>(k) * cap].raw = d.raw;
                            second[static_cast<long long>(k) * cap].w = d.weight;
                            second[static_cast<long long>(k) * cap].stored = make3(0.0f, 0.0f, 0.0f);
                        }
                        const float projected = projected_angle(second, count, S.patch[a.patch].m, cap);
                        const bool narrow2 = projected > 0.0f && projected < TAU_PI / static_cast<float>(cd.K * cd.K) &&
                                             e.lobe_line[j] < 32;
                        const Account acc2 = stored_weights(S, e, e.lobe_line[j], second, count, cap);
                        if (pass == 0) {
                            second_whole = second_whole &&
                                           !(acc2.dropped.x > 0.0f || acc2.dropped.y > 0.0f || acc2.dropped.z > 0.0f ||
                                             acc2.loss.x > 0.0f || acc2.loss.y > 0.0f || acc2.loss.z > 0.0f);
                        }
                        if ((pass == 1) != narrow2) {
                            continue;
                        }
                        for (int k = 0; k < count; ++k) {
                            if (positive(second[static_cast<long long>(k) * cap].stored)) {
                                total_second = total_second + second[static_cast<long long>(k) * cap].stored;
                                ++terms2;
                            }
                        }
                    }
                }
                (void)wide;
                (void)narrow_sum;
                (void)acc_wide;
                (void)acc_narrow;
                const float tol_shift = ULPS_PER_TERM * static_cast<float>(terms2) * EPS;
                if (second_whole && !(fabsf(total_second.x - expected.x) <= tol_shift &&
                                      fabsf(total_second.y - expected.y) <= tol_shift &&
                                      fabsf(total_second.z - expected.z) <= tol_shift)) {
                    atomicCAS(&L->response_fault, 0, 3);
                    L->fault_state = a.a;
                }
            }
        }

        // THE MEASUREMENT of the order (formula-tau-6): the former layout of the draws (an array of structures indexed
        // [arrival][lobe][draw], a thread an arrival) with the six accounts added by atomics, and the same with each
        // term written to a place of its own; both are timed in the first chunk when TAU_STORED_MEASURE is set, on
        // scratch outputs. The difference is what the atomics cost.
        __global__ void k_draw_aos(TauStatic S, const TauArrival* tasks, long long n, const LawEv* ev, int dmax,
                                   LawDraw* dr) {
            const long long id = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            const long long t = id / (MAX_LOBES * dmax);
            const int rem = static_cast<int>(id % (MAX_LOBES * dmax));
            const int lobe = rem / dmax, k = rem % dmax;
            if (t >= n) {
                return;
            }
            const LawEv& e = ev[t];
            if (!e.present || lobe >= e.nd) {
                return;
            }
            const int lu = S.cell[tasks[t].cell].l_u;
            if (k >= lu * lu) {
                return;
            }
            const Line d =
                event_line(S, e, e.lobe_line[lobe], lattice_numbers(k, lu, make2(NUMBER_SHIFT_X, NUMBER_SHIFT_Y)));
            LawDraw out;
            out.dir = d.dir;
            out.density = d.density;
            out.raw = d.raw;
            out.w = d.weight;
            out.stored = make3(0.0f, 0.0f, 0.0f);
            dr[(t * MAX_LOBES + lobe) * dmax + k] = out;
        }

        // The stored weights of the response and its split by scale; the lobes' accounts (one thread a task).
        template <bool ATOMICS>
        __global__ void k_stored_aos(TauStatic S, const TauArrival* tasks, long long n, const LawEv* ev, int dmax,
                                     LawDraw* dr, LawResp* rs, TauLedger* ledger, TauLobeAcc* lobe,
                                     long long lobe_stride, float* private_terms) {
            const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= n) {
                return;
            }
            const LawEv& e = ev[t];
            if (!e.present) {
                return;
            }
            const TauArrival& a = tasks[t];
            const TauCellDesc& cd = S.cell[a.cell];
            const int D = cd.l_u * cd.l_u;
            LawResp r;
            r.budget = r.loss = r.dropped = r.excess = r.shortfall = r.branch_sum = make3(0.0f, 0.0f, 0.0f);
            for (int i = 0; i < e.nbr; ++i) {
                r.branch_sum = r.branch_sum + e.branch_w[i];
            }
            const TauPatch& P = S.patch[a.patch];
            const float square = TAU_PI / static_cast<float>(cd.K * cd.K);
            int npos = 0;
            for (int j = 0; j < MAX_LOBES; ++j) {
                r.narrow[j] = 0;
                r.raw_mean[j] = r.stored_sum[j] = r.lobe_budget[j] = r.lobe_loss[j] = r.lobe_dropped[j] =
                    make3(0.0f, 0.0f, 0.0f);
                if (j >= e.nd) {
                    continue;
                }
                LawDraw* d = dr + (t * MAX_LOBES + j) * dmax;
                const float projected = projected_angle(d, D, P.m);
                r.narrow[j] = (projected > 0.0f && projected < square && e.lobe_line[j] < 32) ? 1 : 0;
                const Account acc = stored_weights(S, e, e.lobe_line[j], d, D);
                r.budget = r.budget + acc.budget;
                r.loss = r.loss + acc.loss;
                r.excess = r.excess + acc.excess;
                r.shortfall = r.shortfall + acc.shortfall;
                r.dropped = r.dropped + acc.dropped;
                r.raw_mean[j] = acc.raw_mean;
                r.stored_sum[j] = acc.stored;
                r.lobe_budget[j] = acc.budget;
                r.lobe_loss[j] = acc.loss;
                r.lobe_dropped[j] = acc.dropped;
                for (int k = 0; k < D; ++k) {
                    npos += positive(d[k].stored) ? 1 : 0;
                }
                // the lobe's account by material and line (the arrival's own weight w)
                TauLobeAcc* acc_l = lobe + static_cast<long long>(a.cell) * lobe_stride +
                                    S.piece[a.piece].material * 16 + (e.lobe_line[j] < 15 ? e.lobe_line[j] : 15);
                if (ATOMICS) {
                    atomicAdd(&acc_l->weight, a.w);
                    atomicAdd(&acc_l->budget, a.w * mean3(acc.budget));
                    atomicAdd(&acc_l->raw, a.w * mean3(acc.raw_mean));
                    atomicAdd(&acc_l->stored, a.w * mean3(acc.stored));
                    atomicAdd(&acc_l->dropped, a.w * mean3(acc.dropped));
                    atomicAdd(&acc_l->loss, a.w * mean3(acc.loss));
                } else {
                    float* o = private_terms + (t * MAX_LOBES + j) * 6;
                    o[0] = a.w;
                    o[1] = a.w * mean3(acc.budget);
                    o[2] = a.w * mean3(acc.raw_mean);
                    o[3] = a.w * mean3(acc.stored);
                    o[4] = a.w * mean3(acc.dropped);
                    o[5] = a.w * mean3(acc.loss);
                }
            }
            r.n_positive = npos;
            rs[t] = r;
            {
                int nn = 0;
                for (int j = 0; j < e.nd; ++j) {
                    nn += r.narrow[j];
                }
                if (nn > 0) {
                    add_ll(&ledger[a.cell].narrow_lobes, static_cast<long long>(nn));
                    add_ll(&ledger[a.cell].narrow_arrivals, 1LL);
                }
            }
        }

        __global__ void k_lobe_add(const int* unique, const LobeTerm* sum, const int* nruns, TauLobeAcc* lobe,
                                   int sentinel) {
            const int r = static_cast<int>(static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x);
            if (r >= *nruns || unique[r] >= sentinel) {
                return;
            }
            TauLobeAcc* acc = lobe + unique[r];
            acc->weight += sum[r].v[0];
            acc->budget += sum[r].v[1];
            acc->raw += sum[r].v[2];
            acc->stored += sum[r].v[3];
            acc->dropped += sum[r].v[4];
            acc->loss += sum[r].v[5];
        }

        __global__ void k_perm_keys(const TauArrival* tasks, long long n, int* key, int* idx) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                key[i] = tasks[i].piece;
                idx[i] = static_cast<int>(i);
            }
        }

        struct IsTerm {
            __host__ __device__ bool operator()(const TauTerm& t) const {
                return t.cell >= 0;
            }
        };
        __global__ void k_term_keys(const TauTerm* ct, long long n, int* key, int* idx) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                key[i] = ct[i].cell;
                idx[i] = static_cast<int>(i);
            }
        }
        __global__ void k_term_gather(const TauTerm* ct, const int* idx, long long n, TauTerm* out) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                out[i] = ct[idx[i]];
            }
        }
        __global__ void k_term_first(const TauTerm* ct, long long n, int* first, int* bad) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            if (i == 0 || ct[i - 1].cell != ct[i].cell) {
                first[ct[i].cell] = static_cast<int>(i);
            }
            if (i > 0 && ct[i - 1].cell > ct[i].cell) {
                *bad = 1;
            }
        }
        __global__ void k_term_leaves(const TauTerm* ct, const int* leaf_first, const int* leaf_count, int nleaf,
                                      float* out) {
            const int l = blockIdx.x * blockDim.x + threadIdx.x;
            if (l >= nleaf) {
                return;
            }
            float s[TAU_TERM_FIELDS_DEV];
            for (int f = 0; f < TAU_TERM_FIELDS_DEV; ++f) {
                s[f] = 0.0f;
            }
            for (int i = leaf_first[l]; i < leaf_first[l] + leaf_count[l]; ++i) {
                for (int f = 0; f < TAU_TERM_FIELDS_DEV; ++f) {
                    s[f] += ct[i].v[f];
                }
            }
            for (int f = 0; f < TAU_TERM_FIELDS_DEV; ++f) {
                out[static_cast<long long>(l) * TAU_TERM_FIELDS_DEV + f] = s[f];
            }
        }

        struct IsPlaced {
            __host__ __device__ bool operator()(const TauLawRec& r) const {
                return r.l >= 0;
            }
        };

        __global__ void k_law_keys(const TauLawRec* r, long long n, std::uint64_t* key, std::uint32_t* idx) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                key[i] = (static_cast<std::uint64_t>(r[i].from_entry) << 62) |
                         (static_cast<std::uint64_t>(static_cast<std::uint32_t>(r[i].a)) << 31) |
                         static_cast<std::uint32_t>(r[i].l);
                idx[i] = static_cast<std::uint32_t>(i);
            }
        }
        __global__ void k_law_heads(const std::uint64_t* key, int* flag, long long n) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                flag[i] = (i == 0 || key[i] != key[i - 1]) ? 1 : 0;
            }
        }
        __global__ void k_law_first(const int* flag, const int* scan, int* first, long long n) {
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n && flag[i]) {
                first[scan[i]] = static_cast<int>(i);
            }
        }
        __global__ void k_law_sum(const TauLawRec* r, const std::uint32_t* idx, const int* first, int nseg, long long n,
                                  TauLawRec* out) {
            const int s = blockIdx.x * blockDim.x + threadIdx.x;
            if (s >= nseg) {
                return;
            }
            const int begin = first[s], end = s + 1 < nseg ? first[s + 1] : static_cast<int>(n);
            TauLawRec o = r[idx[begin]];
            float v[3] = {0.0f, 0.0f, 0.0f};
            for (int i = begin; i < end; ++i) {
                for (int q = 0; q < 3; ++q) {
                    v[q] += r[idx[i]].v[q];
                }
            }
            o.v[0] = v[0];
            o.v[1] = v[1];
            o.v[2] = v[2];
            out[s] = o;
        }

        // Sort by key (stable) and sum the terms of a key in order; returns the reduced records in `out`.
        // The scratch of the reduction of the law's records by key, kept between the chunks (a cudaMalloc and cudaFree
        // of a big block is a synchronisation and, on the 3090, 10 ms and more each).
        struct LawScratch {
            DeviceBuf<std::uint64_t> key_in, key_out;
            DeviceBuf<std::uint32_t> idx_in, idx_out;
            DeviceBuf<int> flag, scan, first;
            DeviceBuf<char> temp, temp2;
            template <class T> static void ensure(DeviceBuf<T>& b, std::size_t n) {
                if (b.size() < n) {
                    b.allocate(n + n / 2); // (a half more: a later chunk of a few more records does not ask again)
                }
            }
        };

        void reduce_laws(const DeviceBuf<TauLawRec>& in, long long n, DeviceBuf<TauLawRec>* out, long long* nout,
                         LawScratch& sc) {
            if (n == 0) {
                out->allocate(0);
                *nout = 0;
                return;
            }
            LawScratch::ensure(sc.key_in, static_cast<std::size_t>(n));
            LawScratch::ensure(sc.key_out, static_cast<std::size_t>(n));
            LawScratch::ensure(sc.idx_in, static_cast<std::size_t>(n));
            LawScratch::ensure(sc.idx_out, static_cast<std::size_t>(n));
            DeviceBuf<std::uint64_t>& key_in = sc.key_in;
            DeviceBuf<std::uint64_t>& key_out = sc.key_out;
            DeviceBuf<std::uint32_t>& idx_in = sc.idx_in;
            DeviceBuf<std::uint32_t>& idx_out = sc.idx_out;
            const int block = 128;
            const auto grid = [&](long long m) { return static_cast<int>((m + block - 1) / block); };
            k_law_keys<<<grid(n), block>>>(in.get(), n, key_in.get(), idx_in.get());
            std::size_t bytes = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, bytes, key_in.get(), key_out.get(), idx_in.get(), idx_out.get(),
                                            static_cast<int>(n), 0, 63);
            LawScratch::ensure(sc.temp, bytes);
            DeviceBuf<char>& temp = sc.temp;
            cub::DeviceRadixSort::SortPairs(temp.get(), bytes, key_in.get(), key_out.get(), idx_in.get(), idx_out.get(),
                                            static_cast<int>(n), 0, 63);
            LawScratch::ensure(sc.flag, static_cast<std::size_t>(n));
            LawScratch::ensure(sc.scan, static_cast<std::size_t>(n));
            LawScratch::ensure(sc.first, static_cast<std::size_t>(n));
            DeviceBuf<int>& flag = sc.flag;
            DeviceBuf<int>& scan = sc.scan;
            DeviceBuf<int>& first = sc.first;
            k_law_heads<<<grid(n), block>>>(key_out.get(), flag.get(), n);
            std::size_t bytes2 = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, bytes2, flag.get(), scan.get(), static_cast<int>(n));
            LawScratch::ensure(sc.temp2, bytes2);
            DeviceBuf<char>& temp2 = sc.temp2;
            cub::DeviceScan::ExclusiveSum(temp2.get(), bytes2, flag.get(), scan.get(), static_cast<int>(n));
            int last_flag = 0, last_scan = 0;
            check(cudaMemcpy(&last_flag, flag.get() + (n - 1), sizeof(int), cudaMemcpyDeviceToHost), "law segments");
            check(cudaMemcpy(&last_scan, scan.get() + (n - 1), sizeof(int), cudaMemcpyDeviceToHost), "law segments");
            const int nseg = last_scan + last_flag;
            k_law_first<<<grid(n), block>>>(flag.get(), scan.get(), first.get(), n);
            out->allocate(static_cast<std::size_t>(nseg));
            k_law_sum<<<grid(nseg), block>>>(in.get(), idx_out.get(), first.get(), nseg, n, out->get());
            *nout = nseg;
        }

    } // namespace

    void run_law(const WalkIn& X, const TauArrival* d_tasks, long long n_tasks, int max_l_u, TauLedger* d_ledger,
                 TauLobeAcc* d_lobe, long long lobe_stride, LawRecords* out) {
        out->arr.allocate(static_cast<std::size_t>(n_tasks));
        out->n_arr = n_tasks;
        out->n_law = 0;
        if (n_tasks == 0) {
            out->laws.allocate(0);
            return;
        }
        const int dmax = max_l_u * max_l_u;
        const long long chunk = 131072;
        const int block = 128;
        const auto grid = [&](long long m) { return static_cast<int>((m + block - 1) / block); };
        DeviceBuf<TauTerm> terms(static_cast<std::size_t>(n_tasks));
        std::vector<DeviceBuf<TauLawRec>> parts;
        std::vector<long long> part_n;
        long long total = 0;
        {
            // the chunk's fixed-size buffers, made once; the lists (the size of the valid lines) a chunk, from the pool
            const long long fc = std::min(chunk, n_tasks);
            const std::size_t nt_max = static_cast<std::size_t>(fc) * MAX_LOBES;
            const long long cells_n = X.S.cells;
            const int sentinel = static_cast<int>(cells_n * lobe_stride);
            int kbits = 1;
            while ((1LL << kbits) <= sentinel) {
                ++kbits;
            }
            // the arrivals of a chunk in the order of the piece they meet (a radix sort of (piece, place)): the lanes
            // of a warp of k_event then meet one piece's surface
            DeviceBuf<int> pkey(static_cast<std::size_t>(fc)), pkey_sorted(static_cast<std::size_t>(fc)),
                pidx(static_cast<std::size_t>(fc)), perm(static_cast<std::size_t>(fc));
            DeviceBuf<char> perm_temp;
            DeviceBuf<LawEv> ev(static_cast<std::size_t>(fc));
            DeviceBuf<float> dsoa(static_cast<std::size_t>(F_COUNT) * nt_max * static_cast<std::size_t>(dmax));
            DeviceBuf<LobeOut> lo(nt_max);
            DeviceBuf<int> lkey(nt_max), lkey_sorted(nt_max), lkey_unique(nt_max), nruns(1);
            DeviceBuf<LobeTerm> lval(nt_max), lval_sorted(nt_max), lval_sum(nt_max);
            DeviceBuf<char> sort_temp, reduce_temp;
            DeviceBuf<LawResp> rs(static_cast<std::size_t>(fc));
            DeviceBuf<ArrInfo> ai(static_cast<std::size_t>(fc));
            // the placed lines: the branches' slots (fc x MAX_BRANCHES), then the draws' (nt_max x dmax), the empty
            // ones -1
            const std::size_t lines_max =
                static_cast<std::size_t>(fc) * static_cast<std::size_t>(slots_of_arrival(dmax));
            DeviceBuf<TauLawRec> lrec(lines_max), kept_lines(lines_max);
            DeviceBuf<int> lcode(lines_max);
            DeviceBuf<unsigned char> sflag(static_cast<std::size_t>(fc));
            DeviceBuf<int> flagged(static_cast<std::size_t>(fc)), nflagged(1);
            DeviceBuf<LawDraw> shift_scratch((static_cast<std::size_t>(fc) / 8 + 2) * static_cast<std::size_t>(dmax));
            DeviceBuf<char> flag_temp;
            DeviceBuf<long long> nsel(1);
            DeviceBuf<char> select_temp;
            LawScratch scratch;
            for (long long first = 0; first < n_tasks; first += chunk) {
                const long long m = std::min(chunk, n_tasks - first);
                const int nt = static_cast<int>(m * MAX_LOBES);
                const TauArrival* tasks = d_tasks + first;
                DrawSoA ds{dsoa.get(), static_cast<long long>(nt) * dmax, nt, static_cast<int>(m), dmax};
                {
                    TauClock clock("law: events of the arrivals (sorted by the piece they meet)");
                    k_perm_keys<<<grid(m), block>>>(tasks, m, pkey.get(), pidx.get());
                    std::size_t perm_bytes = 0;
                    cub::DeviceRadixSort::SortPairs(nullptr, perm_bytes, pkey.get(), pkey_sorted.get(), pidx.get(),
                                                    perm.get(), static_cast<int>(m));
                    LawScratch::ensure(perm_temp, perm_bytes);
                    cub::DeviceRadixSort::SortPairs(perm_temp.get(), perm_bytes, pkey.get(), pkey_sorted.get(),
                                                    pidx.get(), perm.get(), static_cast<int>(m));
                    k_event<<<grid(m), EVENT_BLOCK>>>(X, tasks, m, perm.get(), ev.get());
                    clock.stop();
                }
                {
                    TauClock clock("law: the lattice's draws (a thread a lobe, structure of arrays)");
                    const int pairs = std::max(1, 512 / dmax);
                    k_draw<<<(nt + pairs - 1) / pairs, pairs * dmax,
                             static_cast<std::size_t>(F_COUNT) * pairs*(dmax + 1) * sizeof(float)>>>(
                        X.S, tasks, m, ev.get(), dmax, pairs, ds);
                    clock.stop();
                }
                if (first == 0 && std::getenv("TAU_STORED_MEASURE") != nullptr) {
                    // the measurement of the formula-tau-6 order: the former layout and kernel, six atomics or private
                    // writes, on scratch outputs
                    DeviceBuf<LawDraw> dra(static_cast<std::size_t>(m) * MAX_LOBES * static_cast<std::size_t>(dmax));
                    DeviceBuf<LawResp> rsa(static_cast<std::size_t>(m));
                    DeviceBuf<TauLedger> led(static_cast<std::size_t>(cells_n));
                    DeviceBuf<TauLobeAcc> lob(static_cast<std::size_t>(cells_n * lobe_stride));
                    DeviceBuf<float> pt(static_cast<std::size_t>(m) * MAX_LOBES * 6);
                    led.zero();
                    lob.zero();
                    {
                        TauClock clock("measure: draws, former layout (a thread a draw)");
                        k_draw_aos<<<grid(m * MAX_LOBES * dmax), block>>>(X.S, tasks, m, ev.get(), dmax, dra.get());
                        clock.stop();
                    }
                    for (int rep = 0; rep < 4; ++rep) {
                        {
                            TauClock clock("measure: k_stored, former layout, six atomicAdd (a thread an arrival)");
                            k_stored_aos<true><<<grid(m), block>>>(X.S, tasks, m, ev.get(), dmax, dra.get(), rsa.get(),
                                                                   led.get(), lob.get(), lobe_stride, pt.get());
                            clock.stop();
                        }
                        {
                            TauClock clock("measure: k_stored, former layout, private writes (a thread an arrival)");
                            k_stored_aos<false><<<grid(m), block>>>(X.S, tasks, m, ev.get(), dmax, dra.get(), rsa.get(),
                                                                    led.get(), lob.get(), lobe_stride, pt.get());
                            clock.stop();
                        }
                    }
                }
                {
                    TauClock clock("law: stored weights, split by scale (a thread a lobe, structure of arrays)");
                    k_stored<<<grid(nt), block>>>(X.S, tasks, m, ev.get(), dmax, ds, lo.get(), lkey.get(), lval.get(),
                                                  lobe_stride, sentinel);
                    clock.stop();
                }
                {
                    // the six accounts of the lobes, summed by key (cell, material, line): sorted (stable), reduced by
                    // key
                    TauClock clock("law: the lobes' accounts summed by key");
                    std::size_t sort_bytes = 0, reduce_bytes = 0;
                    cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, lkey.get(), lkey_sorted.get(), lval.get(),
                                                    lval_sorted.get(), nt, 0, kbits);
                    LawScratch::ensure(sort_temp, sort_bytes);
                    cub::DeviceRadixSort::SortPairs(sort_temp.get(), sort_bytes, lkey.get(), lkey_sorted.get(),
                                                    lval.get(), lval_sorted.get(), nt, 0, kbits);
                    cub::DeviceReduce::ReduceByKey(nullptr, reduce_bytes, lkey_sorted.get(), lkey_unique.get(),
                                                   lval_sorted.get(), lval_sum.get(), nruns.get(), Sum6(), nt);
                    LawScratch::ensure(reduce_temp, reduce_bytes);
                    cub::DeviceReduce::ReduceByKey(reduce_temp.get(), reduce_bytes, lkey_sorted.get(),
                                                   lkey_unique.get(), lval_sorted.get(), lval_sum.get(), nruns.get(),
                                                   Sum6(), nt);
                    k_lobe_add<<<grid(nt), block>>>(lkey_unique.get(), lval_sum.get(), nruns.get(), d_lobe, sentinel);
                    clock.stop();
                }
                {
                    TauClock clock("law: the response's sums and the far side's patch (a thread an arrival)");
                    k_resp<<<grid(m), block>>>(X.S, tasks, m, ev.get(), lo.get(), rs.get(), ai.get(), d_ledger);
                    clock.stop();
                }
                {
                    // the lines, placed where they are (a thread a slot; the empty slots have l = -1 from the fill)
                    TauClock clock("law: place the law lines on states (a thread a slot)");
                    check(cudaMemsetAsync(lrec.get(), 0xff, lines_max * sizeof(TauLawRec)), "fill");
                    check(cudaMemsetAsync(lcode.get(), 0, lines_max * sizeof(int)), "fill");
                    k_place_branch<<<grid(m * MAX_BRANCHES), block>>>(
                        X.S, ai.get(), ev.get(), m, slots_of_arrival(dmax), d_ledger, lcode.get(), lrec.get());
                    k_place_draw<<<grid(static_cast<long long>(nt) * dmax), block>>>(X.S, ai.get(), ds, d_ledger,
                                                                                     lcode.get(), lrec.get());
                    clock.stop();
                }
                {
                    TauClock clock("law: sums and tests of each response");
                    TauStatic S_chunk = X.S;
                    S_chunk.terms = terms.get();
                    if (S_chunk.trace != nullptr) {
                        S_chunk.trace += first;
                    }
                    S_chunk.terms += first;
                    k_final<<<grid(m), block>>>(S_chunk, tasks, m, ev.get(), rs.get(), ds, lcode.get(), lrec.get(),
                                                sflag.get(), d_ledger, out->arr.get() + first);
                    clock.stop();
                }
                {
                    TauClock clock("law: the second lattice's test (the flagged arrivals)");
                    // the flagged arrivals (an eighth) in a list, so that the warps of the test are full
                    std::size_t flag_bytes = 0;
                    cub::DeviceSelect::Flagged(nullptr, flag_bytes, thrust::counting_iterator<int>(0), sflag.get(),
                                               flagged.get(), nflagged.get(), static_cast<int>(m));
                    LawScratch::ensure(flag_temp, flag_bytes);
                    cub::DeviceSelect::Flagged(flag_temp.get(), flag_bytes, thrust::counting_iterator<int>(0),
                                               sflag.get(), flagged.get(), nflagged.get(), static_cast<int>(m));
                    k_shift<<<grid(m / 4 + 1), block>>>(X.S, tasks, flagged.get(), nflagged.get(), ev.get(), rs.get(),
                                                        d_ledger, shift_scratch.get(), static_cast<int>(fc / 8 + 2));
                    clock.stop();
                }
                // the placed lines, compacted and summed by key within the chunk
                {
                    TauClock clock("law: compact, sort and sum the records of a chunk");
                    DeviceBuf<TauLawRec>& kept = kept_lines;
                    std::size_t bytes = 0;
                    cub::DeviceSelect::If(nullptr, bytes, lrec.get(), kept.get(), nsel.get(),
                                          static_cast<int>(lines_max), IsPlaced());
                    LawScratch::ensure(select_temp, bytes);
                    cub::DeviceSelect::If(select_temp.get(), bytes, lrec.get(), kept.get(), nsel.get(),
                                          static_cast<int>(lines_max), IsPlaced());
                    long long selected = 0;
                    check(cudaMemcpy(&selected, nsel.get(), sizeof(long long), cudaMemcpyDeviceToHost), "selected");
                    out->law_lines += selected;
                    DeviceBuf<TauLawRec> reduced;
                    long long nred = 0;
                    reduce_laws(kept, selected, &reduced, &nred, scratch);
                    parts.push_back(std::move(reduced));
                    part_n.push_back(nred);
                    total += nred;
                    clock.stop();
                }
            }
        } // (the chunk's buffers and the reduction's scratch are freed here, before the sums that follow)
        // the ledger's ordered sums: the arrivals' terms of the cells in order, in leaves
        {
            TauClock clock("law: the ledger's ordered sums");
            DeviceBuf<TauTerm> kept(static_cast<std::size_t>(n_tasks));
            DeviceBuf<long long> nsel(1);
            std::size_t bytes = 0;
            cub::DeviceSelect::If(nullptr, bytes, terms.get(), kept.get(), nsel.get(), static_cast<int>(n_tasks),
                                  IsTerm());
            DeviceBuf<char> temp(bytes);
            cub::DeviceSelect::If(temp.get(), bytes, terms.get(), kept.get(), nsel.get(), static_cast<int>(n_tasks),
                                  IsTerm());
            long long n_ct = 0;
            check(cudaMemcpy(&n_ct, nsel.get(), sizeof(long long), cudaMemcpyDeviceToHost), "terms");
            const int cells = X.S.cells;
            // by cell, the order of the tasks kept within a cell (the radix sort is stable)
            DeviceBuf<TauTerm> by_cell(static_cast<std::size_t>(n_ct > 0 ? n_ct : 1));
            if (n_ct > 0) {
                DeviceBuf<int> key_in(static_cast<std::size_t>(n_ct)), idx_in(static_cast<std::size_t>(n_ct)),
                    key_out(static_cast<std::size_t>(n_ct)), idx_out(static_cast<std::size_t>(n_ct));
                k_term_keys<<<grid(n_ct), block>>>(kept.get(), n_ct, key_in.get(), idx_in.get());
                std::size_t sort_bytes = 0;
                cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, key_in.get(), key_out.get(), idx_in.get(),
                                                idx_out.get(), static_cast<int>(n_ct));
                DeviceBuf<char> sort_temp(sort_bytes);
                cub::DeviceRadixSort::SortPairs(sort_temp.get(), sort_bytes, key_in.get(), key_out.get(), idx_in.get(),
                                                idx_out.get(), static_cast<int>(n_ct));
                k_term_gather<<<grid(n_ct), block>>>(kept.get(), idx_out.get(), n_ct, by_cell.get());
            }
            DeviceBuf<int> first(static_cast<std::size_t>(cells)), bad(1);
            check(cudaMemset(first.get(), 0xff, static_cast<std::size_t>(cells) * sizeof(int)), "first");
            bad.zero();
            if (n_ct > 0) {
                k_term_first<<<grid(n_ct), block>>>(by_cell.get(), n_ct, first.get(), bad.get());
            }
            const std::vector<int> h_first = first.download();
            const std::vector<int> h_bad = bad.download();
            if (h_bad[0] != 0) {
                throw std::runtime_error(
                    "formula tau on the device: the law's tasks are not in the order of the cells");
            }
            std::vector<int> lf, lc;
            for (int c = 0; c < cells; ++c) {
                if (h_first[static_cast<std::size_t>(c)] < 0) {
                    continue;
                }
                int next = static_cast<int>(n_ct);
                for (int d = c + 1; d < cells; ++d) {
                    if (h_first[static_cast<std::size_t>(d)] >= 0) {
                        next = h_first[static_cast<std::size_t>(d)];
                        break;
                    }
                }
                const int begin = h_first[static_cast<std::size_t>(c)], count = next - begin;
                for (int at = 0; at < count; at += TAU_TERM_LEAF_DEV) {
                    lf.push_back(begin + at);
                    lc.push_back(std::min(TAU_TERM_LEAF_DEV, count - at));
                    out->leaf_cell.push_back(c);
                }
            }
            const int nleaf = static_cast<int>(lf.size());
            if (nleaf > 0) {
                DeviceBuf<int> d_lf, d_lc;
                d_lf.upload(lf);
                d_lc.upload(lc);
                DeviceBuf<float> d_out(static_cast<std::size_t>(nleaf) * TAU_TERM_FIELDS_DEV);
                k_term_leaves<<<(nleaf + 127) / 128, 128>>>(by_cell.get(), d_lf.get(), d_lc.get(), nleaf, d_out.get());
                out->leaf_sums = d_out.download();
            }
            clock.stop();
        }
        // the chunks together, in chunk order, then once more by key
        DeviceBuf<TauLawRec> all(static_cast<std::size_t>(total));
        long long at = 0;
        for (std::size_t k = 0; k < parts.size(); ++k) {
            if (part_n[k] > 0) {
                check(cudaMemcpy(all.get() + at, parts[k].get(),
                                 static_cast<std::size_t>(part_n[k]) * sizeof(TauLawRec), cudaMemcpyDeviceToDevice),
                      "law parts");
            }
            at += part_n[k];
        }
        parts.clear();
        TauClock clock("law: the chunks' records summed by key");
        LawScratch final_scratch;
        reduce_laws(all, total, &out->laws, &out->n_law, final_scratch);
        clock.stop();
    }

} // namespace bolt::tau
