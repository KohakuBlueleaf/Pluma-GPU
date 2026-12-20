// What the walks of the exporter share: the CPU objects of one scene (all read-only), and the helpers that put
// values into sections. Every walk declares its sections where it first puts to them.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "src/read/bcu/sink.hpp"
#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/solution.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/xport/views.hpp"

namespace exporter {

    using bcu::Buf;
    using bcu::Doc;
    using bcu::Ref;
    using bcu::Sink;
    using bcu::Type;

    // One view's map on the card (lamp_device::ViewResident's arrays), with what owns them.
    struct ViewOnCard {
        int points = 0, planes = 0, groups = 0;
        const int *hit_cell = nullptr, *hit_i = nullptr, *cell_i = nullptr, *plane_first = nullptr, *plane_i = nullptr, *group_first = nullptr, *group_i = nullptr;
        const std::uint64_t* hit_key = nullptr;
        const float *hit_f = nullptr, *plane_f = nullptr, *group_f = nullptr;
        std::shared_ptr<void> owner;
    };

    // The scene's data as the program holds it after the frame and the reader's set-up.
    struct Ctx {
        std::string scene_name;
        std::string keys_text;      // the effective keys
        std::string numerics_text;  // the numerics file
        std::string options_text;   // the reader's options, name value per line
        const bolt::Scene* scene = nullptr;
        const bolt::Carrier* carrier = nullptr;
        const bolt::AssembledScene* assembled = nullptr;
        const bolt::FieldSolution* solution = nullptr;
        const bolt::Reader* reader = nullptr;
        const bolt::CarryCamera* camera = nullptr;
        std::vector<bolt::xport::CellView> views;   // by cell
        bolt::xport::EmptyV empty;
        int empty_cell = -1;
        bolt::xport::CarrierV carrier_view;
        std::vector<bolt::xport::CellEntryV> entry_views;  // by cell
        bolt::xport::LightsV lights;
        bolt::xport::ReaderV reader_view;
        bolt::xport::SurfaceV surface, surface_field;
        std::vector<std::vector<bolt::xport::DirChartV>> directional;  // by cell
        bolt::xport::CoatTablesV coat;
        bool has_coat = false;
        // The read's light maps that live on the card in the container's layout, by (cell, pencil) in the order of the maps' views: empty where the lamp end did not keep
        // them (or the build has no lamp stage on the card); the walk of the lamps' lattice cells and hits then hands them over as device pieces.
        struct DeviceMapViews {
            int cell = -1, pencil = -1;
            std::vector<ViewOnCard> views;
        };
        std::vector<DeviceMapViews> device_maps;
        std::vector<std::vector<std::string>> product_names;
        int cells() const { return carrier->count(); }
    };

    inline Doc D(const std::string& shape, const std::string& meaning, const std::string& unit, const std::string& frame,
                 const std::string& source, Ref ref = Ref::NONE, const std::string& target = "",
                 const std::string& owner = "") {
        Doc d;
        d.shape = shape;
        d.meaning = meaning;
        d.unit = unit;
        d.frame = frame;
        d.source = source;
        d.ref = ref;
        d.target = target;
        d.owner = owner;
        return d;
    }

    // A list of lists: `first` has one more value than there are lists, from 0, each the row count of `list` so far.
    class Ragged {
    public:
        // `lists`: the list is itself a first array (its first value 0 is not a list).
        Ragged(Buf& first, Buf& list, bool lists = false) : first_(first), list_(list), lists_(lists) { first_.i(0); }
        void end() {
            first_.i(static_cast<long long>(list_.elements() / static_cast<std::uint64_t>(list_.cols)) - (lists_ ? 1 : 0));
        }

    private:
        Buf& first_;
        Buf& list_;
        bool lists_;
    };



    // One list per cell: sections `prefix` (the items) and `prefix.first` (the first item of each cell).
    class Flat {
    public:
        Flat(Sink& s, const std::string& prefix, Type type, int cols, const std::string& shape, const std::string& meaning,
             const std::string& unit, const std::string& frame, const std::string& source, Ref ref = Ref::NONE,
             const std::string& target = "")
            : items_(s.sec(prefix, type, cols, D(shape, meaning, unit, frame, source, ref, target))),
              first_(s.sec(prefix + ".first", Type::I32, 1,
                           D("[cells] + 1", "first item of each cell in " + prefix, "", "", source, Ref::FIRST, prefix, "cell.i"))),
              rows_(first_, items_) {}
        Buf& items() { return items_; }
        void end_cell() { rows_.end(); }

    private:
        Buf& items_;
        Buf& first_;
        Ragged rows_;
    };

    // A list per row of `owner` (patches, pieces, ...), the lists by cell: `prefix`, `prefix.first`, `prefix.cell_first`.
    class Nested {
    public:
        Nested(Sink& s, const std::string& prefix, Type type, int cols, const std::string& owner, const std::string& shape,
               const std::string& meaning, const std::string& unit, const std::string& frame, const std::string& source,
               Ref ref = Ref::NONE, const std::string& target = "")
            : items_(s.sec(prefix, type, cols, D(shape, meaning, unit, frame, source, ref, target))),
              first_(s.sec(prefix + ".first", Type::I32, 1,
                           D("[lists] + 1", "first item of each list in " + prefix, "", "", source, Ref::FIRST, prefix, owner))),
              cell_first_(s.sec(prefix + ".cell_first", Type::I32, 1,
                                D("[cells] + 1", "first list of each cell in " + prefix, "", "", source, Ref::FIRST_LISTS, prefix + ".first",
                                  "cell.i"))),
              lists_(first_, items_),
              cells_(cell_first_, first_, true) {}
        Buf& items() { return items_; }
        void end_list() { lists_.end(); }
        void end_cell() { cells_.end(); }

    private:
        Buf& items_;
        Buf& first_;
        Buf& cell_first_;
        Ragged lists_;
        Ragged cells_;
    };


    // One list per row of `owner`: sections `prefix` (the items) and `prefix.first`.
    class Lists {
    public:
        Lists(Sink& s, const std::string& prefix, Type type, int cols, const std::string& owner, const std::string& shape,
              const std::string& meaning, const std::string& unit, const std::string& frame, const std::string& source,
              Ref ref = Ref::NONE, const std::string& target = "")
            : items_(s.sec(prefix, type, cols, D(shape, meaning, unit, frame, source, ref, target))),
              first_(s.sec(prefix + ".first", Type::I32, 1,
                           D("[lists] + 1", "first item of each list in " + prefix, "", "", source, Ref::FIRST, prefix, owner))),
              rows_(first_, items_) {}
        Buf& items() { return items_; }
        Buf& first() { return first_; }
        void end() { rows_.end(); }

    private:
        Buf& items_;
        Buf& first_;
        Ragged rows_;
    };

    // A convex set (a list of polygons) per owner row, as sections under `prefix`: `.first` polygons by owner,
    // `.polys` the vertex count of each polygon, `.poly_first` the vertices by polygon, `.v` the vertices.
    struct SetSections {
        Buf *owner_first, *poly_first, *vertices, *polys;
    };

    inline SetSections declare_set(Sink& s, const std::string& prefix, const std::string& owner, const std::string& what,
                                   const std::string& source) {
        SetSections out;
        out.vertices = &s.sec(prefix + ".v", Type::F32, 2, D("[vertices of all polygons]", "polygon vertices (s t)", "face units", "face s,t", source));
        out.polys = &s.sec(prefix + ".polys", Type::I32, 1, D("[polygons]", "vertex count of each polygon", "", "", source));
        out.poly_first = &s.sec(prefix + ".poly_first", Type::I32, 1,
                                D("[polygons] + 1", "first vertex of each polygon", "", "", source, Ref::FIRST, prefix + ".v", prefix + ".polys"));
        out.owner_first = &s.sec(prefix + ".first", Type::I32, 1,
                                 D("[owners] + 1", "first polygon of each " + what, "", "", source, Ref::FIRST, prefix + ".polys", owner));
        return out;
    }

    // The walks (one file each).
    void walk_meta(Sink&, const Ctx&);
    void walk_scene(Sink&, const Ctx&);  // the five below, one after the other
    void walk_scene_materials(Sink&, const Ctx&);
    void walk_scene_triangles_a(Sink&, const Ctx&);
    void walk_scene_triangles_b(Sink&, const Ctx&);
    void walk_scene_triangles_c(Sink&, const Ctx&);
    void walk_scene_textures(Sink&, const Ctx&);
    void walk_cells(Sink&, const Ctx&);
    void walk_entries(Sink&, const Ctx&);
    void walk_pieces(Sink&, const Ctx&);  // the three below, one after the other
    void walk_pieces_corners(Sink&, const Ctx&);
    void walk_pieces_rest(Sink&, const Ctx&);
    void walk_pieces_lists(Sink&, const Ctx&);
    void walk_patches(Sink&, const Ctx&);  // the four below, one after the other
    void walk_patches_fragments(Sink&, const Ctx&);
    void walk_patches_polygons(Sink&, const Ctx&);
    void walk_patches_patches(Sink&, const Ctx&);
    void walk_patches_lookups(Sink&, const Ctx&);
    void walk_solution(Sink&, const Ctx&);
    void walk_sources(Sink&, const Ctx&);
    void walk_lights(Sink&, const Ctx&);  // the four below, one after the other
    void walk_lights_bins(Sink&, const Ctx&);
    void walk_lights_maps(Sink&, const Ctx&);
    void walk_lights_cells(Sink&, const Ctx&);
    void walk_lights_edges(Sink&, const Ctx&);
    void walk_surface(Sink&, const Ctx&);

    inline void walk_all(Sink& s, const Ctx& c) {
        walk_meta(s, c);
        walk_scene(s, c);
        walk_cells(s, c);
        walk_entries(s, c);
        walk_pieces(s, c);
        walk_patches(s, c);
        walk_solution(s, c);
        walk_sources(s, c);
        walk_lights(s, c);
        walk_surface(s, c);
    }

}  // namespace exporter
