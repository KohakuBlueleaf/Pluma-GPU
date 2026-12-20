// Plain copies of the data a cell keeps in private (export access, docs/format.md of the GPU read).
// The classes that hold the data name `xport::Access` a friend or fill a view through a hook; nothing here
// is read by the program itself, and no result depends on it.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "bolt/core/colour.hpp"
#include "bolt/core/frame.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {
    class Carrier;
    class Reader;
    class EnvironmentMap;
    namespace xport {

        // The one place that reads private members; its functions are defined in the translation unit of the class.
        struct Access;

        struct TreeNodeV {
            Vec3 lo, hi;
            int first = 0, count = 0, second = 0;
        };

        struct EmitterV {
            int piece = -1;
            Colour radiance{};
            Real area = 0.0;
            int back = 0;
            std::array<Vec3, 3> p{};
            Vec3 normal{};
        };

        struct EmitterNodeV {
            Vec3 lo, hi;
            Real share_min = 0.0, per_area_min = 0.0;
            int left = -1, right = -1, first = 0, count = 0;
        };

        struct BodyV {
            int material = 0;
            std::vector<Polygon> section;
        };

        // The triangle cell: the pieces' tree, the faces' piece lists, the emitters, the glass bodies.
        struct BaseV {
            bool present = false;
            Vec3 origin{};
            Real tolerance = 0.0;
            std::vector<Piece> pieces;
            std::vector<std::vector<int>> in_face;
            std::vector<char> partial;
            std::vector<int> tree_members;
            std::vector<TreeNodeV> tree_nodes;
            std::vector<EmitterV> emitters;
            std::vector<Real> cumulative, share;
            Real total = 0.0;
            std::vector<EmitterNodeV> emitter_nodes;
            std::vector<int> emitter_order;
            std::vector<std::vector<BodyV>> bodies;
            int has_medium = 0;
            std::string toward_gap;
        };

        struct FragmentV {
            int piece = -1, entry_piece = -1;
            Polygon st;
            std::vector<Vec3> poly;
            Real area = 0.0;
            Vec3 centroid{}, normal{};
            int patch[2] = {-1, -1};
        };

        struct PatchV {
            int side = 1, material = 0, face = -1;
            Real area = 0.0;
            Frame frame{};
            Vec3 normal{};
            int uniform = 0, diffuse_average = 0;
            Colour rho{}, emitted{};
            Real measure = 0.0;
            std::vector<int> fragments;
            int surface = -1, chart = -1;
            Vec3 centroid{};
            Real radius = 0.0;
            std::vector<Vec3> hull;
            Vec2 half{};
            std::vector<int> neighbours, row_neighbours;
            int box = 0;
            Real volume = 0.0;
            Vec3 extent{};
            int leaving_first = 0, arriving_first = 0;
            int dark = 0;
        };

        struct EntryKeyV {
            int piece = 0, entry = 0;
            std::vector<int> fragments;
        };

        struct PatchSetV {
            bool present = false;
            int K = 1, leaving_count = 0, arriving_count = 0, first_box = 0;
            std::vector<std::pair<Vec3, Real>> planes;
            std::vector<FragmentV> fragments;
            std::vector<PatchV> patches;
            std::vector<std::vector<int>> adjacent, crossing, piece_fragments;
            std::vector<std::vector<char>> signs;
            std::vector<int> by_signs;
            std::vector<EntryKeyV> by_entry, by_piece;
        };

        struct SolidV {
            bool present = false;
            std::vector<std::array<Vec3, 3>> triangles;
            std::vector<int> plane, members;
            std::vector<TreeNodeV> nodes;
        };

        struct FormulaV {
            bool present = false;
            std::vector<Piece> pieces;
            std::vector<char> solid_piece;
            SolidV solid;
            PatchSetV patches;
            int l_p = 0, l_d = 0, l_u = 0, emitter_points = 0, order = 0, direction_tent = 0;
        };

        struct CellView {
            BaseV base;
            FormulaV formula;
        };

        // The empty space's sources, in the order of the cell's list.
        struct SourceItemV {
            int kind = 0;  // 0 point, 1 spot, 2 directional, 3 constant, 4 map
            Vec3 position{}, axis{};
            Colour colour{};
            Real inner = 0.0, outer = 0.0, half_angle = 0.0;
            int width = 0, height = 0;
            std::vector<Real> rgb;
            std::vector<Real> row_cdf, column_cdf, row_weight;
            Colour integral{};
            Real luminance_integral = 0.0;
        };

        struct EmptyV {
            bool present = false;
            Vec3 centre{};
            Real radius = 0.0;
            int sky_d = 0, as_rays = 0;
            std::vector<SourceItemV> items;
        };

        // The directional projection of one cell (formula/directional_projection.hpp).
        struct DirBinV {
            Colour in{}, out{};
            Real mass = 0.0;
        };
        struct DirChartV {
            int id = 0;
            Real pitch = 0.0;
            std::array<std::vector<std::pair<Real, Real>>, 3> knots;
            int k = 0, n = 0, normal_axis = -1;
            Frame frame{};
            std::vector<Vec3> axes;
            Vec3 offset{};
            std::vector<int> index;
            std::vector<std::array<int, 3>> node_keys;
            std::vector<DirBinV> node_bins;
        };

        // The surface table's fits (backend/read/spatial/project.inc).
        struct SurfaceNodeV {
            Real mass = 0, centre[3] = {}, mean[3] = {}, limit[3] = {}, gradient[3][3] = {};
        };
        struct SurfaceFitV {
            int cell = 0, chart = 0;
            int low[3] = {}, size[3] = {};
            Real pitch = 0.0;
            // The chart's low end the nodes' polynomials are taken from (Fit::origin).
            Real origin[3] = {};
            std::array<std::vector<std::pair<Real, Real>>, 3> knots;
            std::vector<SurfaceNodeV> nodes;
        };
        struct SurfaceTermV {
            int cell = 0, arrival = 0, fit = -1;
        };
        struct SurfaceV {
            std::vector<SurfaceFitV> fits;
            std::vector<SurfaceTermV> terms;
        };

        // The coat's tables (material/gltf.cpp), 48 x 48 x 48 each (lambert 48 x 48).
        struct CoatTablesV {
            int nodes = 0;
            std::vector<Real> m1, m5, scatter, diffuse, lambert;
        };

        // The carrier (backend/carry/carrier.hpp): by cell the world faces and what lies across each.
        struct WorldFaceV {
            Vec3 point{}, normal{}, lo{}, hi{};
            std::vector<std::pair<int, int>> across;
        };
        struct WorldCellV {
            std::vector<WorldFaceV> faces;
            Vec3 lo{}, hi{};
            Real scale = 0.0;
        };
        struct CarrierNodeV {
            Vec3 lo{}, hi{};
            int first = 0, count = 0, left = -1, right = -1;
        };
        struct CarrierV {
            std::vector<WorldCellV> cells;
            std::vector<int> order;
            std::vector<CarrierNodeV> nodes;
        };

        // The entry locator and the reconstruction of one cell.
        struct LocatorFaceV {
            Vec2 lo, hi;
            Frame frame{};
            std::vector<std::vector<int>> pieces;
        };
        struct AxisV {
            int lo[2] = {-1, -1}, hi[2] = {-1, -1};
            Real d_lo[2] = {0, 0}, d_hi[2] = {0, 0};
            Vec2 centre{}, extent{};
            Real reach = 0.0;
        };
        struct LinkV {
            int piece = 0;
            Real length = 0.0;
        };
        struct CellEntryV {
            std::vector<LocatorFaceV> locator;
            std::vector<AxisV> axes[2];
            std::vector<std::vector<LinkV>> link[2];
        };

        // The light maps of the reader (backend/read/lights.hpp).
        struct EdgeFieldV {
            int width = 0, height = 0;
            std::vector<std::int16_t> dx, dy;
            std::vector<int> partner;
        };
        struct BinV {
            int group = -1;
            std::array<int, 3> neighbour{-1, -1, -1};
            int shaped = 0;
            std::array<Vec3, 3> vertex{};
        };
        struct LightsV {
            std::vector<int> mapped_cells;
            std::vector<char> mapped;
            // By cell, by pencil of the cell's source: the map (null: none) and its edge fields by view.
            std::vector<std::vector<const void*>> maps;
            std::vector<std::vector<std::vector<EdgeFieldV>>> edges;
            std::vector<std::vector<BinV>> bins;
            std::vector<std::array<Vec3, 3>> opaque_support;
            std::vector<std::array<Vec3, 2>> support_boxes;
            std::vector<std::pair<Vec3, Real>> excluded;
            std::vector<std::vector<std::pair<std::uint64_t, int>>> triangle_of;
            std::vector<std::size_t> pencil_base;
            std::size_t pencil_total = 0;
            int complete_support = 1, edge_ramp = 1, patch_split = 0;
        };

        struct ReaderV {
            std::vector<int> surface_sources;
            int empty_cell = -1, flight_no_turns = 0, connectable = 1;
            std::vector<std::vector<std::string>> product_names;
            std::vector<int> connector_sources;
        };

        // Defined where the class is: its translation unit (the file that holds the member's class).
        struct Access {
            static void carrier(const Carrier&, CarrierV*);
            static void cell_entry(const Reader&, int cell, CellEntryV*);
            static void lights(const Reader&, LightsV*);
            static void reader(const Reader&, ReaderV*);
            static void surface(const Reader&, SurfaceV*);
            static void directional(const Reader&, int cell, std::vector<DirChartV>*);
            static void coat_data(CoatTablesV*);
            // Defined in the translation unit that names the class (the argument is its private state).
            template <class Parts> static void base(const Parts&, BaseV*);
            template <class State> static void formula(const State&, FormulaV*);
            static void map(const EnvironmentMap&, SourceItemV*);
        };

    }  // namespace xport
}  // namespace bolt
