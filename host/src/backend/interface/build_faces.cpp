#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "../assembly_parallel.hpp"
#include "build_stages.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt {

    std::array<int, 3> axis_counts(const Region& r, int n) {
        const Real largest = std::max({r.half.x, r.half.y, r.half.z});
        std::array<int, 3> out{};
        for (int a = 0; a < 3; ++a) {
            out[a] = std::max(1, static_cast<int>(std::lround(n * r.half[a] / largest)));
        }
        return out;
    }

    Region place_region(const Region& r, const AssemblyPose& pose) {
        if (pose.identity()) {
            return r;
        }
        Region out = r;
        out.centre = pose.point(r.centre);
        for (int a = 0; a < 3; ++a) {
            out.axis[a] = pose.direction(r.axis[a]);
        }
        for (RegionPlane& p : out.planes) {
            p = {pose.direction(p.normal), pose.point(p.point), pose.direction(p.u), p.own_v,
                 p.own_v ? pose.direction(p.v) : p.v};
        }
        for (std::vector<Vec3>& poly : out.polygons) {
            for (Vec3& v : poly) {
                v = pose.point(v);
            }
        }
        for (RegionFace& f : out.rectangles) {
            f = {pose.point(f.origin), pose.direction(f.eu), pose.direction(f.ev), pose.direction(f.normal)};
        }
        return out;
    }

}  // namespace bolt

namespace bolt::interface_build {

    void place_cells(Interface& itf, const std::vector<AssemblyCell>& cells) {
        const int R = static_cast<int>(cells.size());
        for (int c = 0; c < R; ++c) {
            const AssemblyCell& cell = cells[c];
            if (cell.K <= 0 || (cell.grid_counts.empty() && cell.n <= 0)) {
                throw std::invalid_argument("assembly: a cell's counts n (or its grid) and K "
                                            "must be positive");
            }
            if (!cell.face_polygons.empty() &&
                static_cast<int>(cell.face_polygons.size()) != cell.region.face_count()) {
                throw std::invalid_argument("assembly: a polygon for every face or none");
            }
            if (!cell.grid_counts.empty()) {
                bool all = static_cast<int>(cell.grid_counts.size()) == cell.region.face_count();
                for (const std::array<int, 2>& g : cell.grid_counts) {
                    all = all && g[0] > 0 && g[1] > 0;
                }
                if (!all) {
                    throw std::invalid_argument("assembly: a positive grid for every face");
                }
            }
            if (!cell.footprint.empty() && static_cast<int>(cell.footprint.size()) != cell.region.face_count()) {
                throw std::invalid_argument("assembly: a footprint for every face or none");
            }
            if (!cell.blocked.empty() && static_cast<int>(cell.blocked.size()) != cell.region.face_count()) {
                throw std::invalid_argument("assembly: a blocked set for every face or none");
            }
            itf.regions.push_back(place_region(cell.region, cell.pose));
            itf.cell_n.push_back(cell.n);
            itf.cell_K.push_back(cell.K);
        }
        itf.face_start.assign(1, 0);
        for (int c = 0; c < R; ++c) {
            itf.face_start.push_back(itf.face_start.back() + itf.regions[c].face_count());
        }
    }

    void grids(Interface& itf, const std::vector<AssemblyCell>& cells) {
        const int R = static_cast<int>(cells.size());
        const int NF = itf.face_total();
        itf.face_parts.assign(NF, {});
        itf.face_nu.assign(NF, 0);
        itf.face_nv.assign(NF, 0);
        itf.grid.assign(NF, {});
        assembly_parallel::run(R, [&](int c) {
            const Region& r = itf.regions[c];
            if (!cells[c].grid_counts.empty()) {
                for (int f = 0; f < itf.face_count(c); ++f) {
                    itf.face_nu[itf.face_index(c, f)] = cells[c].grid_counts[f][0];
                    itf.face_nv[itf.face_index(c, f)] = cells[c].grid_counts[f][1];
                }
            } else if (r.is_box()) {
                const std::array<int, 3> axis = axis_counts(r, itf.cell_n[c]);
                for (int f = 0; f < itf.face_count(c); ++f) {
                    // Face f's own axes are axis[(a + 1) % 3] (s) and axis[(a + 2) % 3] (t).
                    const int a = f / 2, fi = itf.face_index(c, f);
                    itf.face_nu[fi] = axis[(a + 1) % 3];
                    itf.face_nv[fi] = axis[(a + 2) % 3];
                }
            } else {
                // One grid cell side s for the region: the largest extent of any of its
                // faces along either of that face's axes, over n; a face's counts
                // max(1, round(extent / s)) on its bounding rectangle.
                Real largest = 0.0;
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const RegionFace rf = r.face(f);
                    largest = std::max({largest, length(rf.eu), length(rf.ev)});
                }
                const Real side = largest / itf.cell_n[c];
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const RegionFace rf = r.face(f);
                    const int fi = itf.face_index(c, f);
                    itf.face_nu[fi] = std::max(1, static_cast<int>(std::lround(length(rf.eu) / side)));
                    itf.face_nv[fi] = std::max(1, static_cast<int>(std::lround(length(rf.ev) / side)));
                }
            }
            for (int f = 0; f < itf.face_count(c); ++f) {
                const int fi = itf.face_index(c, f);
                itf.grid[fi].assign(itf.face_nu[fi] * itf.face_nv[fi], {});
            }
        });
    }

}  // namespace bolt::interface_build
