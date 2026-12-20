// The parts the kit's complex scenes are built from (private to the scene module): the builder that
// places assets and the curved meshes, the materials, the textures and the sky map.
#pragma once

#include "kit_complex.hpp"
#include "load_normals.hpp"
#include <cmath>
#include "bolt/scene/vertex_normals.hpp"
#include "kit.hpp"
#include "props.hpp"

namespace bolt {

    namespace kit_complex_detail {

        using namespace kit_detail;

        // The kit and the curved meshes that get vertex normals when the scene is done.
        class Builder {
        public:
            Builder(const std::string& name) : k(name) {}
            Kit k;
            std::vector<int> curved;

            // One part of an asset: a shape and its material.
            struct Part {
                Shape shape;
                int material;
            };
            struct Asset {
                std::vector<Part> parts;
                bool exact = false;  // the region is the kit's own box (lo, hi), no margin
                Vec3 lo{}, hi{};
                Real margin = 0.02;
                bool standing = true;
            };

            // The asset placed at `at`, turned by `quarter` quarter turns about the vertical,
            // its region named `name`. `edges` are bounds of the region (world coordinates) the scene
            // writes itself: a face the region shares with another (the rule at the head of kit.hpp).
            void place(const Asset& a, Vec3 at, int quarter, const std::string& name,
                       std::initializer_list<Edge> edges = {}) {
                static const Real C[4] = {1, 0, -1, 0}, S[4] = {0, 1, 0, -1};
                const Real c = C[((quarter % 4) + 4) % 4], s = S[((quarter % 4) + 4) % 4];
                auto place_point = [&](Vec3 p) {
                    return Vec3{Real(c * p.x + s * p.z + at.x), Real(p.y + at.y), Real(-s * p.x + c * p.z + at.z)};
                };
                Vec3 lo = a.lo, hi = a.hi;
                if (!a.exact) {
                    bool first = true;
                    for (const Part& part : a.parts) {
                        for (const Shell& sh : part.shape.shells) {
                            for (const auto& t : sh.p) {
                                for (const Vec3& p : t) {
                                    if (first) {
                                        lo = hi = p;
                                        first = false;
                                    }
                                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                                }
                            }
                        }
                    }
                    lo = {lo.x - a.margin, a.standing ? lo.y : lo.y - a.margin, lo.z - a.margin};
                    hi = hi + Vec3{a.margin, a.margin, a.margin};
                }
                Vec3 rlo = place_point(lo), rhi = rlo;
                for (int m = 1; m < 8; ++m) {
                    const Vec3 corner{(m & 1) ? hi.x : lo.x, (m & 2) ? hi.y : lo.y, (m & 4) ? hi.z : lo.z};
                    const Vec3 q = place_point(corner);
                    rlo = {std::min(rlo.x, q.x), std::min(rlo.y, q.y), std::min(rlo.z, q.z)};
                    rhi = {std::max(rhi.x, q.x), std::max(rhi.y, q.y), std::max(rhi.z, q.z)};
                }
                for (const Part& part : a.parts) {
                    for (const Shell& sh : part.shape.shells) {
                        const int mesh = k.meshes++;
                        if (sh.curved) {
                            curved.push_back(mesh);
                        }
                        for (std::size_t i = 0; i < sh.p.size(); ++i) {
                            k.scene.triangles.push_back(
                                {{place_point(sh.p[i][0]), place_point(sh.p[i][1]), place_point(sh.p[i][2])},
                                 part.material,
                                 false,
                                 mesh,
                                 sh.uv[i]});
                        }
                    }
                }
                for (const Edge& e : edges) {
                    set_bound(rlo, rhi, e);
                }
                k.region(name, rlo, rhi);
            }

            Scene done() {
                // The meshes' vertex normals by one job a mesh (load::shade), the same numbers as smooth_shade in any case (BOLT_FAST_LOAD_CHECK compares them).
                if (true) {
                    load::shade(k.scene, curved);
                    return std::move(k.scene);
                }
                for (const int m : curved) {
                    smooth_shade(k.scene, m, 45.0);
                }
                return k.scene;
            }
        };

        // A texture and the base colour factor that goes with it: the picture is the kit's colour
        // divided by its largest value in each channel and the factor is that value, so that the
        // product is the kit's colour and a material's albedo bound is the colour's, not 1.
        struct Tex {
            int index;
            Rgb factor;
        };

        // The kit's material names over the repository's laws.
        struct Materials {
            Kit& k;
            int diffuse(Rgb c) { return k.diffuse(c); }
            int textured(const Tex& t) { return k.diffuse_textured(t.factor, t.index); }
            int plastic(Rgb c, Real roughness) { return k.rough(c, 0.0, roughness); }
            int plastic(Real roughness, const Tex& t) { return k.rough(t.factor, 0.0, roughness, t.index); }
            int metal(Rgb c, Real roughness) { return k.rough(c, 1.0, roughness); }
            // A base of roughness `base` under a coat of factor 1 and roughness `coat`.
            int coated(Rgb c, Real base, Real coat) {
                const int m = k.rough(c, 0.0, base);
                k.scene.materials[static_cast<std::size_t>(m)].coat.factor = 1.0;
                k.scene.materials[static_cast<std::size_t>(m)].coat.roughness = coat;
                return m;
            }
            int glass(Rgb tint, Rgb attenuation = {1, 1, 1}, Real distance = 0.0) {
                Colour sigma{};
                if (distance > 0.0) {
                    sigma = {Real(-std::log(attenuation.r) / distance), Real(-std::log(attenuation.g) / distance),
                             Real(-std::log(attenuation.b) / distance)};
                }
                return k.glass(tint, 1.5, sigma);
            }
            int emissive(Rgb c, Real strength) { return k.emissive(c, strength); }
            int with_normal(int material, int tex, Real scale) {
                k.scene.materials[static_cast<std::size_t>(material)].normal.texture = tex;
                k.scene.materials[static_cast<std::size_t>(material)].normal.scale = scale;
                return material;
            }
        };

        template <class F> Tex make_texture(Kit& k, int size, F colour) {
            std::vector<Rgb> c;
            Rgb top{0.0, 0.0, 0.0};
            // The texels by the threads, a row each (a texel is a function of its place alone: the same numbers as the serial loop, which BOLT_FAST_LOAD_CHECK compares).
            if (true) {
                c.resize(size * size);
#pragma omp parallel for schedule(static)
                for (int y = 0; y < size; ++y) {
                    for (int x = 0; x < size; ++x) {
                        c[y * size + x] = colour((x + 0.5) / size, (y + 0.5) / size);
                    }
                }
                for (const Rgb v : c)
                    top = {std::max(top.r, v.r), std::max(top.g, v.g), std::max(top.b, v.b)};
                if (load::checking()) {
                    for (int y = 0; y < size; ++y)
                        for (int x = 0; x < size; ++x) {
                            const Rgb v = colour((x + 0.5) / size, (y + 0.5) / size);
                            if (std::memcmp(&v, &c[y * size + x], sizeof v))
                                throw std::runtime_error("texture mismatch");
                        }
                }
            } else {
                for (int y = 0; y < size; ++y) {
                    for (int x = 0; x < size; ++x) {
                        c.push_back(colour((x + 0.5) / size, (y + 0.5) / size));
                        top = {std::max(top.r, c.back().r), std::max(top.g, c.back().g), std::max(top.b, c.back().b)};
                    }
                }
            }
            auto cap = [](Real v) { return v < 0.99 ? v : Real(0.99); };
            const Rgb factor{cap(top.r), cap(top.g), cap(top.b)};
            auto at = [&](int x, int y) {
                const Rgb v = c[static_cast<std::size_t>(y * size + x)];
                return Rgb{factor.r > 0.0 ? Real(v.r / factor.r) : Real(0.0),
                           factor.g > 0.0 ? Real(v.g / factor.g) : Real(0.0),
                           factor.b > 0.0 ? Real(v.b / factor.b) : Real(0.0)};
            };
            return {k.texture(image_of(size, false,
                                       [&](Real u, Real v) {
                                           return at(std::min(size - 1, static_cast<int>(u * size)),
                                                     std::min(size - 1, static_cast<int>(v * size)));
                                       })),
                    factor};
        }

        // The textures: this repository's own patterns, the kit's colours and scales.
        Tex noise_texture(Kit& k, int size, Real scale, Rgb a, Rgb b, int seed);

        Tex wood_texture(Kit& k, int size, Rgb light, Rgb dark, int planks, int seed);

        // A tangent-space normal map (linear bytes) of the slopes `sx`, `sy` at (u, v): the
        // normal (-sx, -sy, 1) normalised.
        template <class F> int normal_texture(Kit& k, int size, F slopes) {
            Texture t;
            t.image.width = t.image.height = size;
            t.image.channels = 3;
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const Vec2 s = slopes((x + 0.5) / size, (y + 0.5) / size);
                    const Vec3 n = normalize(Vec3{Real(-s.x), Real(-s.y), 1.0});
                    for (const Real c : {n.x, n.y, n.z}) {
                        t.image.bytes.push_back(static_cast<std::uint8_t>(std::lround((0.5 * c + 0.5) * 255.0)));
                    }
                }
            }
            return k.texture(t);
        }

        // A sky map of W x H pixels: a gradient from the horizon to the zenith, the ground
        // below it, a glow of radius `radius` about `toward_sun`, everything times `scale`.
        void sky_map(Scene& s, int W, int H, Rgb zenith, Rgb horizon, Rgb ground, Vec3 toward_sun, Real radius,
                     Rgb glow, Real scale);

        Builder::Asset one(const Shape& shape, int material);

        Builder::Asset exact(Builder::Asset a, Vec3 lo, Vec3 hi);

        Builder::Asset margin(Builder::Asset a, Real m);

        Shape box_shape(Vec3 lo, Vec3 hi, Real upm = 0.0);

        constexpr Real T = 0.15, H = 2.8;

    }  // namespace kit_complex_detail

}  // namespace bolt
