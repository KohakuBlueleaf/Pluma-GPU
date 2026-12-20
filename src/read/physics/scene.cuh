// Views of the container's sections (docs/format.md) as the device reads them: pointers into the one allocation. The
// host fills a SceneView from the loaded container (src/host/scene_view.cpp) and passes it to every launch by value.
#pragma once
#include <cstdint>

#include "src/read/physics/math.cuh"

namespace bcu {

    // The sections of the camera's walk and the cells' ray part, by member: X(member, "section name", type).
#define BCU_WALK_SECTIONS(X)                                                                                         \
    X(camera, "camera.f", float)                                                                                     \
    X(cell_i, "cell.i", int)                                                                                         \
    X(source_i, "source.i", int)                                                                                     \
    X(sol_u, "sol.u", float)                                                                                         \
    X(sol_xu, "sol.xu", float)                                                                                       \
    X(sol_d_pos, "sol.d_pos", float)                                                                                 \
    X(sol_d_dir, "sol.d_dir", float)                                                                                 \
    X(num_in_global_first, "num.in_global.first", int)                                                               \
    X(num_in_global, "num.in_global", int)                                                                           \
    X(num_out_global_first, "num.out_global.first", int)                                                             \
    X(num_out_global, "num.out_global", int)                                                                         \
    X(entry_in_measure_first, "entry.in_measure.first", int)                                                         \
    X(entry_in_measure, "entry.in_measure", float)                                                                   \
    X(entry_out_measure_first, "entry.out_measure.first", int)                                                       \
    X(entry_out_measure, "entry.out_measure", float)                                                                 \
    X(emitter_first, "emitter.first", int)                                                                           \
    X(emitter_f, "emitter.f", float)                                                                                 \
    X(emitter_cum_first, "emitter.cum_first", int)                                                                   \
    X(emitter_cumulative, "emitter.cumulative", float)                                                               \
    X(connector_sources, "reader.connector_sources", int)                                                            \
    X(surface_sources, "reader.surface_sources", int)                                                               \
    X(emitter_share_first, "emitter.share_first", int)                                                              \
    X(emitter_share, "emitter.share", float)                                                                        \
    X(emitter_node_first, "emitter.node_first", int)                                                                \
    X(emitter_node_i, "emitter.node_i", int)                                                                        \
    X(emitter_node_f, "emitter.node_f", float)                                                                      \
    X(emitter_order_first, "emitter.order_first", int)                                                              \
    X(emitter_order, "emitter.order", int)                                                                          \
    X(cell_flags, "cell.flags", std::uint32_t)                                                                       \
    X(cell_placement, "cell.placement", float)                                                                       \
    X(face_first, "face.first", int)                                                                                 \
    X(face_f, "face.f", float)                                                                                       \
    X(face_i, "face.i", int)                                                                                         \
    X(world_cell, "world.cell.f", float)                                                                             \
    X(world_face_first, "world.face.first", int)                                                                     \
    X(world_face, "world.face.f", float)                                                                             \
    X(cell_tolerance, "cell.tolerance", float)                                                                       \
    X(piece_first, "piece.first", int)                                                                               \
    X(piece_p, "piece.p", float)                                                                                     \
    X(piece_frame, "piece.frame", float)                                                                             \
    X(piece_st, "piece.st", float)                                                                                   \
    X(piece_face, "piece.face", int)                                                                                 \
    X(piece_i, "piece.i", int)                                                                                       \
    X(piece_partial, "piece.partial", std::uint8_t)

    // The sections of a camera event's row: the entry locator, the patches, the triangles, the materials and the solved
    // products, and the Field reader's surface fits.
#define BCU_ROW_SECTIONS(X)                                                                                          \
    X(entry_poly_first, "entry.piece.poly_first", int)                                                               \
    X(entry_poly_count, "entry.poly.v_count", int)                                                                   \
    X(entry_poly_vfirst, "entry.poly.v_first", int)                                                                  \
    X(entry_poly_v, "entry.poly.v", float)                                                                           \
    X(entry_piece_first, "entry.piece.first", int)                                                                   \
    X(entry_in_group_first, "entry.in_group.first", int)                                                             \
    X(entry_in_group, "entry.in_group", int)                                                                         \
    X(entry_out_group_first, "entry.out_group.first", int)                                                           \
    X(entry_out_group, "entry.out_group", int)                                                                       \
    X(entry_in_ref_first, "entry.in_ref.first", int)                                                                 \
    X(entry_in_ref, "entry.in_ref", int)                                                                             \
    X(entry_out_ref_first, "entry.out_ref.first", int)                                                               \
    X(entry_out_ref, "entry.out_ref", int)                                                                           \
    X(loc_face_first, "loc.face.first", int)                                                                         \
    X(loc_face, "loc.face.f", float)                                                                                 \
    X(loc_grid_first, "loc.grid.first", int)                                                                         \
    X(loc_list_first, "loc.list.first", int)                                                                         \
    X(loc_grid_count, "loc.grid.count", int)                                                                         \
    X(loc_list, "loc.list", int)                                                                                     \
    X(by_entry_key, "patchset.by_entry.key", int)                                                                    \
    X(by_entry_key_first, "patchset.by_entry.key.first", int)                                                        \
    X(by_entry_frag, "patchset.by_entry.frag", int)                                                                  \
    X(by_entry_frag_first, "patchset.by_entry.frag.first", int)                                                      \
    X(by_entry_frag_cell_first, "patchset.by_entry.frag.cell_first", int)                                            \
    X(piece_frag, "patchset.piece_fragments", int)                                                                   \
    X(piece_frag_first, "patchset.piece_fragments.first", int)                                                       \
    X(piece_frag_cell_first, "patchset.piece_fragments.cell_first", int)                                             \
    X(crossing, "patchset.crossing", int)                                                                            \
    X(crossing_first, "patchset.crossing.first", int)                                                                \
    X(crossing_cell_first, "patchset.crossing.cell_first", int)                                                      \
    X(signs, "patchset.signs", std::int8_t)                                                                          \
    X(signs_first, "patchset.signs.first", int)                                                                      \
    X(signs_cell_first, "patchset.signs.cell_first", int)                                                            \
    X(plane, "plane.f", float)                                                                                       \
    X(plane_first, "plane.f.first", int)                                                                             \
    X(frag_piece_first, "frag.piece.first", int)                                                                     \
    X(frag_i, "frag.i", int)                                                                                         \
    X(frag_f, "frag.f", float)                                                                                       \
    X(frag_st, "frag.st", float)                                                                                     \
    X(frag_st_first, "frag.st.first", int)                                                                           \
    X(frag_st_cell_first, "frag.st.cell_first", int)                                                                 \
    X(patch_first, "patch.mat.first", int)                                                                           \
    X(patch_i, "patch.i", int)                                                                                       \
    X(patch_f, "patch.f", float)                                                                                     \
    X(piece_tri, "piece.tri", int)                                                                                   \
    X(piece_mat, "piece.mat", int)                                                                                   \
    X(tri_p, "tri.p", float)                                                                                         \
    X(tri_i, "tri.i", int)                                                                                           \
    X(tri_uv, "tri.uv", float)                                                                                       \
    X(material_f, "material.f", float)                                                                               \
    X(material_i, "material.i", int)                                                                                 \
    X(texture_i, "texture.i", std::int64_t)                                                                          \
    X(texture_bytes, "texture.bytes", std::uint8_t)                                                                  \
    X(product_set, "product.set", int)                                                                               \
    X(product_set_first, "product.set.first", int)                                                                   \
    X(product_value, "product.value", float)                                                                         \
    X(product_value_first, "product.value.first", int)                                                               \
    X(product_value_cell_first, "product.value.cell_first", int)                                                     \
    X(empty_sphere, "empty.f", float)                                                                                \
    X(empty_item_i, "empty.item.i", int)                                                                             \
    X(empty_item_f, "empty.item.f", float)                                                                           \
    X(empty_rgb, "empty.rgb", float)                                                                                 \
    X(empty_rgb_first, "empty.rgb.first", int)                                                                       \
    X(empty_i, "empty.i", int)                                                                                       \
    X(empty_row_cdf, "empty.row_cdf", float)                                                                         \
    X(empty_row_cdf_first, "empty.row_cdf.first", int)                                                               \
    X(empty_column_cdf, "empty.column_cdf", float)                                                                   \
    X(empty_column_cdf_first, "empty.column_cdf.first", int)                                                         \
    X(rough_a1, "table.rough_a1", float)                                                                             \
    X(rough_a5, "table.rough_a5", float)                                                                             \
    X(rough_cumulative, "table.rough_cumulative", float)                                                             \
    X(rough_mean1, "table.rough_mean1", float)                                                                       \
    X(rough_mean5, "table.rough_mean5", float)                                                                       \
    X(rough_total, "table.rough_total", float)                                                                       \
    X(tri_normal, "tri.normal", float)                                                                               \
    X(tri_tangent, "tri.tangent", float)                                                                             \
    X(tri_tangent_w, "tri.tangent_w", float)                                                                         \
    X(cell_counts, "cell.counts", int)                                                                               \
    X(patchset_i, "patchset.i", int)

// The sections the Flight reader reads besides (docs/format.md dir.*, sol.flight_local, reader.flags): the directional charts of the cells, the
// arriving and leaving vectors of the complement, and the faces' polygons the calibration's pitch is made of.
#define BCU_FLIGHT_SECTIONS(X)                                                                                       \
    X(dir_chart_i, "dir.chart.i", int)                                                                               \
    X(dir_chart_i_first, "dir.chart.i.first", int)                                                                   \
    X(dir_chart_f, "dir.chart.f", float)                                                                             \
    X(dir_axes, "dir.axes", float)                                                                                   \
    X(dir_axes_first, "dir.axes.first", int)                                                                         \
    X(dir_index, "dir.index", int)                                                                                   \
    X(dir_index_first, "dir.index.first", int)                                                                       \
    X(dir_knots0, "dir.knots0", float)                                                                               \
    X(dir_knots0_first, "dir.knots0.first", int)                                                                     \
    X(dir_knots1, "dir.knots1", float)                                                                               \
    X(dir_knots1_first, "dir.knots1.first", int)                                                                     \
    X(dir_knots2, "dir.knots2", float)                                                                               \
    X(dir_knots2_first, "dir.knots2.first", int)                                                                     \
    X(dir_node_key, "dir.node_key", int)                                                                             \
    X(dir_node_key_first, "dir.node_key.first", int)                                                                 \
    X(dir_bin_in, "dir.bin.in", float)                                                                               \
    X(dir_bin_in_first, "dir.bin.in.first", int)                                                                     \
    X(dir_bin_out, "dir.bin.out", float)                                                                             \
    X(dir_arriving, "dir.arriving", float)                                                                           \
    X(dir_arriving_first, "dir.arriving.first", int)                                                                 \
    X(dir_leaving, "dir.leaving", float)                                                                             \
    X(dir_leaving_first, "dir.leaving.first", int)                                                                   \
    X(barrier_i, "barrier.i", int)                                                                                   \
    X(barrier_knots0, "barrier.knots0", float)                                                                       \
    X(barrier_knots0_first, "barrier.knots0.first", int)                                                             \
    X(barrier_knots1, "barrier.knots1", float)                                                                       \
    X(barrier_knots1_first, "barrier.knots1.first", int)                                                             \
    X(barrier_knots2, "barrier.knots2", float)                                                                       \
    X(barrier_knots2_first, "barrier.knots2.first", int)                                                             \
    X(reader_flags, "reader.flags", int)

    // A surface table (the Field reader's `surf.field.*`, the Flight reader's `surf.*`): the fits' grids and the terms they answer.
    struct FitTable {
        const int *i, *node_first, *knots0_first, *knots1_first, *knots2_first, *term_i, *term_fit;
        const float *f, *node, *knots0, *knots1, *knots2;
        int terms;  // the rows of term_i (sorted by cell, then arrival)
    };

// The sections the direct term of the light maps reads (docs/format.md light.*, pencil.*, bin.*, lmap.*, lview.*).
#define BCU_DIRECT_SECTIONS(X)                                                                                       \
    X(light_i, "light.i", int)                                                                                       \
    X(light_mapped_cells, "light.mapped_cells", int)                                                                 \
    X(light_support, "light.opaque_support", float)                                                                  \
    X(light_boxes, "light.support_boxes", float)                                                                     \
    X(light_excluded, "light.excluded", float)                                                                       \
    X(pencil_i, "pencil.i", int)                                                                                     \
    X(pencil_i_first, "pencil.i.first", int)                                                                         \
    X(pencil_f, "pencil.f", float)                                                                                   \
    X(bin_i, "bin.i", int)                                                                                           \
    X(bin_i_first, "bin.i.first", int)                                                                               \
    X(bin_f, "bin.f", float)                                                                                         \
    X(lmap_i, "lmap.i", int)                                                                                         \
    X(lmap_i_first, "lmap.i.first", int)                                                                             \
    X(lview_f_first, "lview.f.first", int)                                                                           \
    X(lview_i, "lview.i", int)                                                                                       \
    X(lview_f, "lview.f", float)                                                                                     \
    X(lview_component_of, "lview.component.of", int)                                                                 \
    X(lview_component, "lview.component", int)                                                                       \
    X(lview_component_first, "lview.component.first", int)                                                           \
    X(lmap_unlent, "lmap.unlent", int)                                                                               \
    X(lmap_unlent_first, "lmap.unlent.first", int)                                                                   \
    X(ltri_index, "ltri.index", int)                                                                                 \
    X(ltri_index_first, "ltri.index.first", int)                                                                     \
    X(ltri_cell, "ltri.cell", int)                                                                                   \
    X(ltri_key, "ltri.key", std::uint64_t)                                                                           \
    X(lhit_cell_first, "lhit.cell.first", int)                                                                       \
    X(lhit_cell, "lhit.cell", int)                                                                                   \
    X(lhit_i, "lhit.i", int)                                                                                         \
    X(lhit_key, "lhit.key", std::uint64_t)                                                                           \
    X(lhit_f, "lhit.f", float)                                                                                       \
    X(lcell_i, "lcell.i", int)                                                                                       \
    X(lcell_i_first, "lcell.i.first", int)                                                                           \
    X(lcell_plane_f, "lcell.plane.f", float)                                                                         \
    X(lcell_plane_f_first, "lcell.plane.f.first", int)                                                               \
    X(lcell_plane_i, "lcell.plane.i", int)                                                                           \
    X(lcell_group_f, "lcell.group.f", float)                                                                         \
    X(lcell_group_f_first, "lcell.group.f.first", int)                                                               \
    X(lcell_group_i, "lcell.group.i", int)                                                                           \
    X(ledge_key, "ledge.key", int)                                                                                   \
    X(ledge_dx, "ledge.dx", std::int16_t)                                                                            \
    X(ledge_dy, "ledge.dy", std::int16_t)                                                                            \
    X(ledge_dx_first, "ledge.dx.first", int)                                                                         \
    X(ledge_partner, "ledge.partner", int)

    struct BeamRow;   // the table of the parallel beams (device/beams.cuh), made once per scene
    struct BeamView;
    struct ChartView;  // a chart of the directional read (device/chart.cuh)
    struct FaceGrid;  // a face's fine table (device/face_tables.cuh)

    struct SceneView {
#define BCU_MEMBER(member, name, type) const type* member;
        BCU_WALK_SECTIONS(BCU_MEMBER)
        BCU_ROW_SECTIONS(BCU_MEMBER)
        BCU_DIRECT_SECTIONS(BCU_MEMBER)
        BCU_FLIGHT_SECTIONS(BCU_MEMBER)
#undef BCU_MEMBER
        FitTable field_fit, flight_fit;
        const int *ctree_first, *ctree_node, *ctree_order_first, *ctree_order;  // the box tree of each cell's triangles (src/host/cell_tree.hpp)
        const float* ctree_box;
        // The maps' distances as a plain array and their levels of least and largest distance (src/stages/distance_levels.cu, device/edge_walk.cuh).
        const float* ldist;
        const float2* lmm;
        const int* lmm_first;
        const float* cell_pitch;  // the calibration's step of each cell (transport.cpp spacing)
        int barriers;             // the rows of barrier.i: the charts whose lattice a dark strip stretches (transport.cpp BroadLayout)
        int cells;
        int empty_cell;
        // The thresholds the walk reads (core/numerics.hpp): a point lies inside a cell when it is this far inside it.
        float camera_inside;
        // The law's and the shading normal's constants (core/numerics.hpp).
        float spatial_min_cosine;  // the calibration's smallest cosine of a sample's normal with its view (core/numerics.hpp)
        float rough_alpha_min, shading_bend_cosine, shading_raise_height, shading_raise_fraction;
        // The margin within which a point of a face is settled into the nearest entry piece (core/numerics.hpp).
        float entry_settle;
        // The relative rounding the direct term's geometry allows (core/numerics.hpp gather_in_face), the support triangles and
        // excluded bounds the maps have, and the light maps' direct form (0 point, 1 ramp, ...).
        float gather_in_face;
        // The thresholds of the pencil maps' look-up and edge ramp (core/numerics.hpp).
        float pencil_distance_round, edge_normal_usable, edge_depth_tolerance, edge_first_order;
        int ledge_fields;  // the rows of ledge.key
        // The walk's cuts and the sharp branches' roulette (core/numerics.hpp, the read's options).
        float walk_cut_weight, glass_chain_budget, branch_target;
        int max_events, max_steps_option, reader_g, reader_push, lobes, shell, lattice_u, direction_squares;
        int shell_data;  // the solution holds the offsets (sol.d_pos, sol.d_dir) and the entries' light the shell control reads (device/shell.cuh)
        const float *coat_m1, *coat_m5, *coat_scatter, *coat_diffuse, *coat_lambert;  // the clear coat's budget tables (null where no material has a coat)
        int connector_count, surface_count, g_direct;  // the sources a connection is made to; the lattice of points a camera event takes of each (g_direct, the key gd)
        int g_surface, direct_queries;  // the keys gs (the points a surface source takes at a line that goes on, g_surface x g_surface) and dq (the draws of a clipped bin's area term)
        int support_triangles, support_boxes, excluded_bounds, direct_form, light_mapped_count, light_pairs;
        int largest_draw_side;  // the most draws a side a cell's lobe lattice has (cell_counts, column 2)
        int largest_lattice;  // the most cells a light map's lattice has (the budget of a clipped bin's certificate is at most this)
        const BeamRow* beam_rows;    // a row a pair of the scene (the pencils of the mapped cells in the order the direct term visits them)
        const BeamView* beam_views;  // the views of the parallel beams, at their number in the scene
        const int *beam_parallel, *beam_general;  // the pairs that are parallel beams with a radiance, and those of the other kinds (a dark parallel beam is in neither)
        int beam_parallel_count, beam_general_count;
        const ChartView* chart_views;  // the view of every chart of dir.chart.i, made once at load (build_chart_views)
        const int* patch_chart;        // a patch row's chart as its number in dir.chart.i (-1: none), made at the same time

        // What the scene can have, decided once at load (src/stages/needs.cu): a stage the scene cannot have is not launched. Pencil pairs (the ramp walks, the look-ups of the general
        // beams), a class of the directional queue (lobes' masks at the steps, the directional paths), the spawns of smooth events and of the events a warp spawns.
        int pencil_beams, pencil_general_beams, directional_possible, lobe_mask_possible, smooth_possible, warp_spawn_possible;
        // The sky's broad part sampled at the receiver (device/sky_draws.cuh): whether the scene has one (the empty space has environments and no lattice of sky pencils, and is a
        // source of the connections), the connection's number of that source, the environments' count, the draws an event takes and the stride of the lattice's second coordinate.
        int sky_broad, sky_k, sky_envs, sky_draws, sky_stride;
        // The guide tables of the sky maps' cdfs (made at load, src/stages/needs.cu: sky_guide_size(n) + 1 ints a cdf, the first index whose cdf is above g / size): a map item's row cdf's table at
        // empty_guide_first[2 item] and its column cdfs' (a table a row) at empty_guide_first[2 item + 1]; null where the scene has no sky map.
        const int *empty_guide_row, *empty_guide_column, *empty_guide_first;
        // The fine tables of the faces (src/host/face_tables.cpp, device/face_tables.cuh): the pieces lying in a face by a grid, and the entry locator's finer lists.
        const FaceGrid* ft_loc_grid;
        const int *ft_loc_first, *ft_loc_list;
        const int* piece_key_first;  // the first fragment key of each piece row (src/host/piece_keys.hpp)
        // What the world's acceleration structure holds (src/host/optix_walk.cpp): the pieces with a plane, the opaque ones first and the partly covering ones from primitive
        // gas_partial_first on. Primitive p is the piece row gas_row[p], lying in the plane gas_plane[p].
        const int *gas_row, *gas_plane;
        int gas_partial_first;
        float gas_offset;  // how far inside its cell a piece lying in a face is put in the structure
        int finite_bins_possible;  // some pair of the scene is a finite bin (a shaped hemisphere): only those are clipped or unapart, so only a scene with one has the clip arena
        int fixed_direct_possible;  // the CPU's `fixed_direct` (every cell empty or of a key-free transmission, every mapped pencil parallel), decided at load: a repetition may keep the mapped light of a first event
        int ramp_walks_possible;  // the ramp is on and some beam has an edge field: a pair may have a ramp that is a walk of the map's levels (0: none of the walk's kernels is launched)
        int ramp_tails_possible;  // some pencil can have a ramp that is a walk of the map's levels and a cell can lend its triangles to it (decided once from the beam table; 0: no tail pool, none of the tail's passes)
        int ramp_tail_cells;  // the cells that lend their triangles to the ramp's second part (none: no pair of the scene has such a part)
        // The name numbers of `arrival_field` and `slopes` (lines of product.names), the number of terms of the Field
        // reader's surface table (sorted by cell, arrival) and the order of the slopes (the read key `order`).
        int product_arrival, product_slopes, product_landed, slope_order;
        int reader_flight, flight_no_turns;  // the reader is Flight; the frame has no turned light (the scene's flag: no line goes on from a complement row)
        // The sources of the empty space (empty.item.i).
        int empty_items;
    };

    // The columns of the sections above, named where they are read.
    namespace col {
        constexpr int CELL_KIND = 0, CELL_FACES = 2, CELL_K = 5;
        constexpr int PIECE_TWO_SIDED = 1, PIECE_PLANE = 3, PIECE_BACK_ACROSS = 4;
    }  // namespace col

}  // namespace bcu
