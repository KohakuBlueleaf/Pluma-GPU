// The workshop of the scene kit (docs/implementation.md 10.1), in the kit's cutting.
#include "kit_complex.hpp"
#include <cmath>
#include "bolt/scene/vertex_normals.hpp"
#include "kit.hpp"
#include "props.hpp"
#include "kit_complex_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace kit_complex_detail;

    namespace {

        // An RGBA picture of a leaf-green board with round holes (alpha 0) on a lattice of
        // `holes` a row.
        Tex holes_texture(Kit& k, int size, int holes, Rgb colour) {
            Texture t;
            t.image.width = t.image.height = size;
            t.image.channels = 4;
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const Real u = (x + 0.5) / size * holes, v = (y + 0.5) / size * holes;
                    const Real du = u - std::floor(u) - 0.5, dv = v - std::floor(v) - 0.5;
                    t.image.bytes.insert(t.image.bytes.end(), {255, 255, 255});
                    t.image.bytes.push_back(du * du + dv * dv < 0.09 ? 0 : 255);
                }
            }
            return {k.texture(t), colour};
        }

        // Grooves between tiles (the lattice of `tiles` a side, a groove of `groove` of a
        // tile) and planks (columns with a groove at each edge): slopes of strength `strength`.
        int tiles_normal(Kit& k, int size, int tiles, Real groove, Real strength) {
            return normal_texture(k, size, [=](Real u, Real v) {
                const Real fu = u * tiles - std::floor(u * tiles), fv = v * tiles - std::floor(v * tiles);
                const Real sx = fu < groove ? -1.0 : fu > 1.0 - groove ? 1.0 : 0.0;
                const Real sy = fv < groove ? -1.0 : fv > 1.0 - groove ? 1.0 : 0.0;
                return Vec2{Real(0.5 * strength * sx), Real(0.5 * strength * sy)};
            });
        }

    }  // namespace

    Scene kit_workshop(int w, int h) {
        constexpr Real T2 = 0.15, H2 = 3.0;
        Builder b("workshop");
        Kit& k = b.k;
        // Reserve space for the repeated high-resolution lathed shells.
        if (load::enabled())
            k.scene.triangles.reserve(270000);
        Materials m{k};
        const int concrete = m.plastic(0.8, noise_texture(k, 256, 12.0, {0.35, 0.35, 0.34}, {0.5, 0.5, 0.48}, 61));
        const int brick =
            m.with_normal(m.textured(noise_texture(k, 256, 16.0, {0.45, 0.22, 0.15}, {0.6, 0.33, 0.22}, 62)),
                          tiles_normal(k, 512, 8, 0.05, 5.0), 1.0);
        const int white = m.diffuse({0.75, 0.75, 0.73});
        const int oak = m.plastic(0.5, wood_texture(k, 256, {0.7, 0.5, 0.3}, {0.4, 0.26, 0.13}, 4, 63));
        const int steel = m.metal({0.6, 0.6, 0.62}, 0.3);
        const int chrome = m.metal({0.9, 0.9, 0.9}, 0.05);

        // The shell.
        k.slab("floor", vec(-2.5 - T2, -T2, -2.0 - T2), vec(2.5 + T2, 0.0, 2.0 + T2), concrete, 0.7);
        k.slab("ceiling", vec(-2.5 - T2, H2, -2.0 - T2), vec(2.5 + T2, H2 + T2, 2.0 + T2), white);
        k.wall("back", vec(-2.5 - T2, 0.0, -2.0 - T2), vec(2.5 + T2, H2, -2.0), 0, {}, brick, 0.5);
        k.wall("front", vec(-2.5 - T2, 0.0, 2.0), vec(2.5 + T2, H2, 2.0 + T2), 0, {}, brick, 0.5);
        k.wall("left", vec(-2.5 - T2, 0.0, -2.0), vec(-2.5, H2, 2.0), 2, {}, brick, 0.5);
        k.wall("right", vec(2.5, 0.0, -2.0), vec(2.5 + T2, H2, 2.0), 2, {}, white);

        // The bench against the back wall, the tools on it.
        const TableParts bench = kit_detail::table(2.0, 0.8, 0.9, 0.05, 0.03);
        Builder::Asset bench_a;
        bench_a.parts = {{bench.top, oak}, {bench.legs, steel}};
        b.place(exact(bench_a, vec(-1.0, 0.0, -0.4), vec(1.0, 0.9, 0.4)), vec(-0.6, 0.0, -1.6), 0, "bench");
        const Real top = 0.9;
        Builder::Asset hammer_a;
        hammer_a.parts = {{hammer_head(), steel}, {hammer_handle(), oak}};
        b.place(margin(hammer_a, 0.005), vec(-1.5, top, -1.45), 0, "hammer");
        const Builder::Asset spanner_a = margin(one(spanner(0.22), chrome), 0.004);
        for (int i = 0; i < 3; ++i) {
            b.place(spanner_a, vec(-1.15, top, -1.35 - 0.07 * i), 0, "spanner_" + std::to_string(i));
        }
        Shape vice;
        vice.add(box_shell(vec(-0.12, 0.0, -0.08), vec(0.12, 0.14, 0.08)));
        vice.add(box_shell(vec(-0.03, 0.14, -0.08), vec(0.03, 0.2, 0.08)));
        b.place(margin(one(vice, m.metal({0.25, 0.35, 0.3}, 0.45)), 0.005), vec(0.2, top, -1.4), 0, "vice");
        b.place(margin(one(pot(0.12, 0.16, 192), m.metal({0.95, 0.64, 0.54}, 0.25)), 0.005), vec(-0.15, top, -1.7), 0,
                "copper_pot");
        const int green_glass = m.glass({0.6, 0.85, 0.6}, {0.35, 0.8, 0.4}, 0.1);
        const Builder::Asset bottle_a = margin(one(bottle(0.28, 0.04, 128), green_glass), 0.005);
        for (int i = 0; i < 3; ++i) {
            b.place(bottle_a, vec(-0.55 + 0.1 * i, top, -1.75), 0, "bottle_" + std::to_string(i));
        }

        // The pegboard over the bench, cut out by the alpha of its texture.
        const Tex holes = holes_texture(k, 256, 16, {0.62, 0.5, 0.35});
        const int peg = k.diffuse_textured(holes.factor, holes.index);
        k.scene.materials[static_cast<std::size_t>(peg)].opacity.mode = AlphaMode::MASK;
        k.scene.materials[static_cast<std::size_t>(peg)].opacity.texture = holes.index;
        b.place(exact(one(box_shape(vec(-0.9, 0.0, 0.0), vec(0.9, 0.9, 0.012), 0.9), peg), vec(-0.9, 0.0, 0.0),
                      vec(0.9, 0.9, 0.012)),
                vec(-0.6, 1.15, -2.0), 0, "pegboard");

        // A wall shelf on the left wall with jars and bottles, a glowing strip under it.
        b.place(exact(one(box_shape(vec(0.0, 0.0, -0.8), vec(0.3, 0.03, 0.8), 1.0), oak), vec(0.0, 0.0, -0.8),
                      vec(0.3, 0.03, 0.8)),
                vec(-2.5, 1.5, 0.0), 0, "wall_shelf");
        b.place(exact(one(box_shape(vec(0.0, 0.0, -0.7), vec(0.03, 0.02, 0.7)), m.emissive({1.0, 0.75, 0.45}, 15.0)),
                      vec(0.0, 0.0, -0.7), vec(0.03, 0.02, 0.7)),
                vec(-2.45, 1.48, 0.0), 0, "light_strip");
        const Builder::Asset jar_a = margin(one(pot(0.06, 0.12, 128), m.coated({0.8, 0.75, 0.6}, 0.6, 0.05)), 0.005);
        for (int i = 0; i < 4; ++i) {
            b.place(jar_a, vec(-2.33, 1.53, -0.6 + 0.18 * i), 0, "jar_" + std::to_string(i));
            b.place(bottle_a, vec(-2.33, 1.53, 0.15 + 0.12 * i), 0, "shelf_bottle_" + std::to_string(i));
        }

        // Crates against the right wall: three in a row, two stacked on them.
        const int crate_wood = m.plastic(0.6, wood_texture(k, 128, {0.75, 0.6, 0.4}, {0.55, 0.42, 0.27}, 2, 64));
        const Builder::Asset crate_a =
            exact(one(crate(0.5, 0.35, 0.4), crate_wood), vec(-0.25, 0.0, -0.2), vec(0.25, 0.35, 0.2));
        for (int i = 0; i < 3; ++i) {
            b.place(crate_a, vec(2.25, 0.0, -1.2 + 0.4 * i), 0, "crate_" + std::to_string(i));
        }
        b.place(crate_a, vec(2.25, 0.35, -1.2), 0, "crate_3");
        b.place(crate_a, vec(2.25, 0.35, -0.8), 0, "crate_4");

        // Two stools.
        const Builder::Asset stool_a = margin(one(stool(0.65, 0.17), m.plastic({0.65, 0.12, 0.08}, 0.35)), 0.01);
        b.place(stool_a, vec(-0.9, 0.0, -0.7), 0, "stool_0");
        b.place(stool_a, vec(0.1, 0.0, -0.55), 0, "stool_1");

        // A pendant shade over the bench (its cell hangs from the ceiling); the spot shines from
        // just below it; the skylight is an area lamp under the ceiling.
        Shape pendant;
        pendant.add(cylinder_shell(0.006, 0.25, 0.8, 16));
        pendant.add(lathe_shell({{0.2, 0.0}, {0.06, 0.2}, {0.0, 0.25}, {0.054, 0.2}, {0.194, 0.0}, {0.2, 0.0}}, 128));
        b.place(exact(one(pendant, m.metal({0.15, 0.3, 0.25}, 0.4)), vec(-0.2, 0.0, -0.2), vec(0.2, 0.8, 0.2)),
                vec(-0.6, H2 - 0.8, -1.4), 0, "pendant");
        k.scene.spots.push_back({vec(-0.6, H2 - 0.82, -1.4), -1.0 * Y, 0.45, 0.65, {30.0, 25.5, 19.5}});
        k.quad(vec(0.8 - 0.6, H2 - 0.05, 0.4 - 0.4), 1.2 * X, 0.8 * Z, -1.0 * Y, k.emissive({0.85, 0.92, 1.0}, 8.0),
               -1);
        k.region("skylight", vec(0.2, H2 - 0.07, 0.0), vec(1.4, H2 - 0.03, 0.8));
        k.camera({1.9, 1.7, 1.75}, {-0.8, 0.9, -1.6}, 55.0, w, h);
        return b.done();
    }

}  // namespace bolt
