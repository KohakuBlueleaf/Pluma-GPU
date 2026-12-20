// The scene as the program holds it: meta text, materials, triangles, textures, camera, tables.
#include "walk.hpp"

#include <stdexcept>

#include "bolt/material/gltf.hpp"

namespace exporter {

    void walk_meta(Sink& s, const Ctx& c) {
        s.text("meta.scene", c.scene_name, D("text", "the scene's name", "", "", "scene/scenes.hpp"));
        s.text("meta.keys", c.keys_text, D("text", "the effective keys of the run that made the container (counts: line)", "", "",
                                           "apps/common/read_frame.hpp ReadFrame::effective"));
        s.text("meta.numerics", c.numerics_text,
               D("text", "the numerics file of the run, name = value per line (core/numerics.hpp)", "", "",
                 "configs/numerics_fp32.txt"));
        s.text("meta.options", c.options_text,
               D("text", "the reader's options (ReadOptions) and flags as name value per line", "", "",
                 "backend/read/reader.hpp ReadOptions, apps/common/read_keys.hpp make_read_options"));
        Buf& b = s.sec("meta.counts", Type::I32, 1,
                       D("5 values: cells, empty-space cell, entries, unknowns, camera tan_half_y is in camera.f",
                         "counts the other sections are sized by", "", "", "backend/assembly/assembled.hpp EntryNumbering"));
        b.i(c.cells());
        b.i(c.empty_cell);
        b.i(c.assembled->numbering.entry_count);
        b.i(c.assembled->numbering.unknown_count);
        b.i(c.reader_view.flight_no_turns);
    }

    // The scene is five walks (the sections of each are its own, in the order of the container): the materials; the triangles' corners and texture coordinates; their normals and tangents; their
    // handedness and indices; the textures, the camera and the tables.
    void walk_scene_materials(Sink& s, const Ctx& c) {
        const bolt::Scene& sc = *c.scene;
        Buf& mf = s.sec("material.f", Type::F32, 18,
                        D("[materials]",
                          "rho(3) emitted(3) metallic roughness transmission ior attenuation(3) opacity_cutoff opacity_factor "
                          "coat_factor coat_roughness normal_scale",
                          "reflectance 0..1, emitted radiance W/(sr m^2), attenuation 1/m", "", "scene/types.hpp Material"));
        Buf& mi = s.sec("material.i", Type::I32, 8,
                        D("[materials]",
                          "mirror gltf base_texture opacity_mode(0 opaque,1 mask,2 blend) opacity_texture coat_factor_texture "
                          "coat_roughness_texture normal_texture (textures: -1 none)",
                          "", "", "scene/types.hpp Material, material/opacity.hpp OpacityLaw"));
        for (const bolt::Material& m : sc.materials) {
            if (m.transmission > 0 && m.roughness > 0) {
                // The frosted-glass budget tables are built by the CPU on demand and are not in the container.
                throw std::runtime_error("a rough transmitting material (frosted glass) is not read yet");
            }
            mf.v3(m.rho);
            mf.v3(m.emitted);
            mf.f(m.metallic);
            mf.f(m.roughness);
            mf.f(m.transmission);
            mf.f(m.ior);
            mf.v3(m.attenuation);
            mf.f(m.opacity.cutoff);
            mf.f(m.opacity.factor);
            mf.f(m.coat.factor);
            mf.f(m.coat.roughness);
            mf.f(m.normal.scale);
            mi.i(m.mirror ? 1 : 0);
            mi.i(m.gltf ? 1 : 0);
            mi.i(m.base_texture);
            mi.i(static_cast<int>(m.opacity.mode));
            mi.i(m.opacity.texture);
            mi.i(m.coat.factor_texture);
            mi.i(m.coat.roughness_texture);
            mi.i(m.normal.texture);
        }
    }

    void walk_scene_triangles_a(Sink& s, const Ctx& c) {
        const bolt::Scene& sc = *c.scene;
        Buf& tp = s.sec("tri.p", Type::F32, 9, D("[triangles]", "the three corners", "m", "world", "scene/types.hpp Triangle::p"));
        Buf& tuv = s.sec("tri.uv", Type::F32, 6, D("[triangles]", "texture coordinates of the three corners (u v each)", "", "texture", "scene/types.hpp Triangle::uv"));
        static_assert(sizeof(bolt::Vec3) == 3 * sizeof(float) && sizeof(bolt::Vec2) == 2 * sizeof(float));
        tp.reserve_elements(sc.triangles.size() * 9);
        tuv.reserve_elements(sc.triangles.size() * 6);
        for (const bolt::Triangle& t : sc.triangles) {
            tp.append_v3(t.p.data(), 3);
            tuv.append_f32(reinterpret_cast<const float*>(t.uv.data()), 6);
        }
    }

    void walk_scene_triangles_b(Sink& s, const Ctx& c) {
        const bolt::Scene& sc = *c.scene;
        Buf& tn = s.sec("tri.normal", Type::F32, 9, D("[triangles]", "the shading normals of the three corners (all 0: flat)", "", "world", "scene/types.hpp Triangle::normal"));
        Buf& tt = s.sec("tri.tangent", Type::F32, 9, D("[triangles]", "the tangents of the three corners (all 0: none)", "", "world", "scene/types.hpp Triangle::tangent"));
        tn.reserve_elements(sc.triangles.size() * 9);
        tt.reserve_elements(sc.triangles.size() * 9);
        for (const bolt::Triangle& t : sc.triangles) {
            tn.append_v3(t.normal.data(), 3);
            tt.append_v3(t.tangent.data(), 3);
        }
    }

    void walk_scene_triangles_c(Sink& s, const Ctx& c) {
        const bolt::Scene& sc = *c.scene;
        Buf& tw = s.sec("tri.tangent_w", Type::F32, 3, D("[triangles]", "the handedness of the three tangents", "", "", "scene/types.hpp Triangle::tangent_w"));
        Buf& ti = s.sec("tri.i", Type::I32, 3,
                        D("[triangles]", "material, two_sided, mesh (-1: not of a closed mesh)", "", "", "scene/types.hpp Triangle",
                          Ref::NONE));
        tw.reserve_elements(sc.triangles.size() * 3);
        ti.reserve_elements(sc.triangles.size() * 3);
        for (const bolt::Triangle& t : sc.triangles) {
            tw.append_f32(t.tangent_w.data(), 3);
            const int row[3] = {t.material, t.two_sided ? 1 : 0, t.mesh};
            ti.append_int(row, 3);
        }
    }

    void walk_scene_textures(Sink& s, const Ctx& c) {
        const bolt::Scene& sc = *c.scene;
        Buf& xi = s.sec("texture.i", Type::I64, 7,
                        D("[textures]", "width height channels wrap_u wrap_v(0 repeat,1 clamp,2 mirror) nearest byte_offset", "", "",
                          "scene/texture.hpp Texture"));
        Buf& xb = s.sec("texture.bytes", Type::U8, 1,
                        D("all texels, texture after texture, row-major from the top, channels interleaved, 8-bit sRGB code",
                          "texel bytes", "", "texture", "scene/image.hpp Image::bytes"));
        for (const bolt::Texture& t : sc.textures) {
            xi.i(t.image.width);
            xi.i(t.image.height);
            xi.i(t.image.channels);
            xi.i(static_cast<int>(t.wrap_u));
            xi.i(static_cast<int>(t.wrap_v));
            xi.i(t.nearest ? 1 : 0);
            xi.i(static_cast<long long>(xb.elements()));
            for (const std::uint8_t byte : t.image.bytes) {
                xb.i(byte);  // (texels: a byte at a time)
            }
        }
        // The camera: the vertical field is the scene's, the horizontal one follows from the picture's size.
        const bolt::Camera& cam = sc.camera;
        Buf& cf = s.sec("camera.f", Type::F32, 13,
                        D("1", "eye(3) forward(3) right(3) up(3) tan_half_y(1) of the scene's camera; tan_half_x = tan_half_y * width / height "
                          "of the picture asked for",
                          "m, tangent", "world", "scene/types.hpp Camera; scene/kit/kit.hpp"));
        cf.v3(cam.eye);
        cf.v3(cam.forward);
        cf.v3(cam.right);
        cf.v3(cam.up);
        cf.f(cam.tan_half_y);
        // The empty-space radius for the camera's bounding: none. The sky lies in sources.
        if (c.has_coat) {
            const bolt::xport::CoatTablesV& t = c.coat;
            const Doc d = D("48 x 48 x 48", "the coat's budget table, node (i, j, k): cosine (i/47)^2, roughness (j/47)^2, coat roughness (k/47)^2",
                            "", "", "material/gltf.cpp CoatTables");
            Buf& m1 = s.sec("table.coat_m1", Type::F32, 1, d);
            Buf& m5 = s.sec("table.coat_m5", Type::F32, 1, d);
            Buf& sc2 = s.sec("table.coat_scatter", Type::F32, 1, d);
            Buf& df = s.sec("table.coat_diffuse", Type::F32, 1, d);
            Buf& lb = s.sec("table.coat_lambert", Type::F32, 1,
                            D("48 x 48", "the Lambert base's retained mean, index jc * 48 + i", "", "", "material/gltf.cpp CoatTables::lambert"));
            for (const auto v : t.m1) m1.f(v);
            for (const auto v : t.m5) m5.f(v);
            for (const auto v : t.scatter) sc2.f(v);
            for (const auto v : t.diffuse) df.f(v);
            for (const auto v : t.lambert) lb.f(v);
        }
        const bolt::RoughTableData rt = bolt::rough_table_data();
        const int n = rt.nodes;
        const Doc dr = D("48 x 48", "A1 / A5 albedo table, row j roughness node (j/47)^2, column i cosine node (i/47)^2", "", "",
                         "material/gltf.cpp Tables, rough_table_data()");
        Buf& a1 = s.sec("table.rough_a1", Type::F32, 1, dr);
        Buf& a5 = s.sec("table.rough_a5", Type::F32, 1, dr);
        Buf& cu = s.sec("table.rough_cumulative", Type::F32, 1,
                        D("48 x 48", "the scatter density's cumulative by roughness node", "", "", "material/gltf.cpp Tables::cumulative"));
        Buf& m1b = s.sec("table.rough_mean1", Type::F32, 1, D("48", "A1 mean over the cosine by roughness node", "", "", "material/gltf.cpp Tables::mean1"));
        Buf& m5b = s.sec("table.rough_mean5", Type::F32, 1, D("48", "A5 mean over the cosine by roughness node", "", "", "material/gltf.cpp Tables::mean5"));
        Buf& tot = s.sec("table.rough_total", Type::F32, 1, D("48", "the scatter density's total by roughness node", "", "", "material/gltf.cpp Tables::total"));
        for (int i = 0; i < n * n; ++i) {
            a1.f(rt.a1[i]);
            a5.f(rt.a5[i]);
            cu.f(rt.cumulative[i]);
        }
        for (int i = 0; i < n; ++i) {
            m1b.f(rt.mean1[i]);
            m5b.f(rt.mean5[i]);
            tot.f(rt.total[i]);
        }
    }

    void walk_scene(Sink& s, const Ctx& c) {
        walk_scene_materials(s, c);
        walk_scene_triangles_a(s, c);
        walk_scene_triangles_b(s, c);
        walk_scene_triangles_c(s, c);
        walk_scene_textures(s, c);
    }

}  // namespace exporter
