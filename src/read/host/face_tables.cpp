#include "src/read/host/face_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "src/read/physics/face_tables.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/host/scene_view.hpp"

namespace bcu {

    namespace {

        struct Box {
            float lo_x, lo_y, hi_x, hi_y;
        };

        // A list of at most this many pieces is scanned whole: its grid would cost more than it saves.
        constexpr int SHORT_LIST = 4;
        // Each box is grown by this part of its grid's box, so a point the full comparison counts inside (it rounds) is in its cell's list.
        constexpr float PAD = 1.0e-3f;

        template <class T>
        T* upload_array(const std::vector<T>& v) {
            T* d = device_array<T>(std::max<std::size_t>(1, v.size()));
            cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
            return d;
        }

        // The cells a box touches in a grid of nu x nv cells over `lo` with scales sx, sy (cells to the unit).
        struct CellRange {
            int u0, u1, v0, v1;
        };
        CellRange cells_of(const Box& b, float lo_x, float lo_y, float sx, float sy, int nu, int nv) {
            const auto index = [](float t, int n) { return std::clamp(static_cast<int>(std::floor(t)), 0, n - 1); };
            return {index((b.lo_x - lo_x) * sx, nu), index((b.hi_x - lo_x) * sx, nu), index((b.lo_y - lo_y) * sy, nv), index((b.hi_y - lo_y) * sy, nv)};
        }

        struct Lists {
            std::vector<FaceGrid> grids;
            std::vector<int> first, list;
        };

    }  // namespace

    void build_face_tables(const DeviceContainer& c, SceneView* scene) {
        // ---- The entry locator: each row's coarse lists (loc.grid.*) cut again by r x r finer cells.
        const auto face_first = download_ints(c, "face.first"), face_i = download_ints(c, "face.i");
        const auto loc_face_first = download_ints(c, "loc.face.first"), loc_grid_first = download_ints(c, "loc.grid.first"), loc_list_first = download_ints(c, "loc.list.first"),
                   loc_grid_count = download_ints(c, "loc.grid.count"), loc_list = download_ints(c, "loc.list");
        const auto loc_face = download_floats(c, "loc.face.f");
        const auto entry_piece_first = download_ints(c, "entry.piece.first"), entry_poly_first = download_ints(c, "entry.piece.poly_first"),
                   poly_count = download_ints(c, "entry.poly.v_count"), poly_vfirst = download_ints(c, "entry.poly.v_first");
        const auto poly_v = download_floats(c, "entry.poly.v");
        Lists loc;
        const std::size_t rows = loc_face.size() / 13;
        loc.grids.assign(rows, FaceGrid{0.0f, 0.0f, 0.0f, 0.0f, 0, 0, 0, 0});
        int loc_refined = 0, longest_before = 0, longest_after = 0, polys_before = 0, polys_after = 0;
        const auto polygons_of = [&](int cell, int pid) { const std::size_t e = static_cast<std::size_t>(entry_piece_first[static_cast<std::size_t>(cell)] + pid); return entry_poly_first[e + 1] - entry_poly_first[e]; };
        long long loc_cells = 0;
        for (std::size_t cell = 0; cell + 1 < loc_face_first.size(); ++cell) {
            for (int face = 0; face < loc_face_first[cell + 1] - loc_face_first[cell]; ++face) {
                const std::size_t row = static_cast<std::size_t>(loc_face_first[cell] + face);
                const std::size_t frow = static_cast<std::size_t>(face_first[cell] + face);
                const int nu = face_i[3 * frow + 1], nv = face_i[3 * frow + 2];
                const float* f = &loc_face[13 * row];
                int longest = 0, row_polys = 0;
                for (int g = 0; g < nu * nv; ++g) {
                    const int at = loc_grid_first[row] + g;
                    longest = std::max(longest, loc_grid_count[static_cast<std::size_t>(at)]);
                    int sum = 0;
                    for (int k = 0; k < loc_grid_count[static_cast<std::size_t>(at)]; ++k) {
                        sum += polygons_of(static_cast<int>(cell), loc_list[static_cast<std::size_t>(loc_list_first[static_cast<std::size_t>(at)] + k)]);
                    }
                    row_polys = std::max(row_polys, sum);
                }
                longest_before = std::max(longest_before, longest);
                polys_before = std::max(polys_before, row_polys);
                // The work of a lookup is its pieces and their polygons: a row with few pieces of many polygons is cut as well.
                const int weight = std::max(longest, row_polys / 4);
                if (weight <= SHORT_LIST || !(f[2] > f[0]) || !(f[3] > f[1])) {
                    longest_after = std::max(longest_after, longest);
                    polys_after = std::max(polys_after, row_polys);
                    continue;
                }
                const int r = std::clamp(static_cast<int>(std::ceil(std::sqrt(0.5f * static_cast<float>(weight)))), 2, 16);
                // The box of each piece of the row (all its polygons).
                const int fu = nu * r, fv = nv * r;
                const float wx = f[2] - f[0], wy = f[3] - f[1];
                loc.grids[row] = FaceGrid{f[0], f[1], 0.0f, 0.0f, fu, fv, static_cast<int>(loc.first.size()), r};
                std::vector<int> cells_list;
                std::vector<int> cell_first_local;
                for (int iv = 0; iv < nv; ++iv) {
                    for (int sv = 0; sv < r; ++sv) {
                        for (int iu = 0; iu < nu; ++iu) {
                            const int grid = loc_grid_first[row] + iu + nu * iv;
                            const int begin = loc_list_first[static_cast<std::size_t>(grid)], count = loc_grid_count[static_cast<std::size_t>(grid)];
                            for (int su = 0; su < r; ++su) {
                                cell_first_local.push_back(static_cast<int>(cells_list.size()));
                                // The fine cell's extent in the face's coordinates, grown by the pad.
                                const float cx0 = f[0] + wx * (static_cast<float>(iu) + static_cast<float>(su) / static_cast<float>(r)) / static_cast<float>(nu),
                                            cx1 = f[0] + wx * (static_cast<float>(iu) + static_cast<float>(su + 1) / static_cast<float>(r)) / static_cast<float>(nu),
                                            cy0 = f[1] + wy * (static_cast<float>(iv) + static_cast<float>(sv) / static_cast<float>(r)) / static_cast<float>(nv),
                                            cy1 = f[1] + wy * (static_cast<float>(iv) + static_cast<float>(sv + 1) / static_cast<float>(r)) / static_cast<float>(nv);
                                const float px = PAD * (cx1 - cx0), py = PAD * (cy1 - cy0);
                                int pieces_here = 0, polygons_here = 0;
                                for (int k = 0; k < count; ++k) {
                                    const int pid = loc_list[static_cast<std::size_t>(begin + k)];
                                    const int entry = entry_piece_first[cell] + pid;
                                    const std::size_t record = cells_list.size();
                                    cells_list.push_back(pid);
                                    cells_list.push_back(0);
                                    for (int poly = entry_poly_first[static_cast<std::size_t>(entry)]; poly < entry_poly_first[static_cast<std::size_t>(entry) + 1]; ++poly) {
                                        const float* v = &poly_v[2 * static_cast<std::size_t>(poly_vfirst[static_cast<std::size_t>(poly)])];
                                        Box b{1.0e30f, 1.0e30f, -1.0e30f, -1.0e30f};
                                        for (int q = 0; q < poly_count[static_cast<std::size_t>(poly)]; ++q) {
                                            b = {std::min(b.lo_x, v[2 * q]), std::min(b.lo_y, v[2 * q + 1]), std::max(b.hi_x, v[2 * q]), std::max(b.hi_y, v[2 * q + 1])};
                                        }
                                        if (b.hi_x + px >= cx0 && b.lo_x - px <= cx1 && b.hi_y + py >= cy0 && b.lo_y - py <= cy1) {
                                            cells_list.push_back(poly);
                                            ++cells_list[record + 1];
                                        }
                                    }
                                    if (cells_list[record + 1] == 0) {
                                        cells_list.resize(record);
                                    } else {
                                        ++pieces_here;
                                        polygons_here += cells_list[record + 1];
                                    }
                                }
                                longest_after = std::max(longest_after, pieces_here);
                                polys_after = std::max(polys_after, polygons_here);
                            }
                        }
                    }
                }
                const int base = static_cast<int>(loc.list.size());
                for (int v : cell_first_local) {
                    loc.first.push_back(base + v);
                }
                loc.first.push_back(base + static_cast<int>(cells_list.size()));
                loc.list.insert(loc.list.end(), cells_list.begin(), cells_list.end());
                ++loc_refined;
                loc_cells += static_cast<long long>(fu) * fv;
            }
        }

        std::vector<FaceGrid> loc_grids_v = loc.grids;
        scene->ft_loc_grid = upload_array(loc_grids_v);
        scene->ft_loc_first = upload_array(loc.first);
        scene->ft_loc_list = upload_array(loc.list);
        std::printf("face tables: %d of %zu locator rows refined (%lld cells, %zu entries, longest list %d to %d, polygons in a list %d to %d)\n",
                    loc_refined, rows, loc_cells, loc.list.size(), longest_before, longest_after, polys_before, polys_after);
    }

}  // namespace bcu
