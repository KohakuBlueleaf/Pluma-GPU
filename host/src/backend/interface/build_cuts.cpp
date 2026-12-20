#include <algorithm>
#include <cmath>

#include "../assembly_parallel.hpp"
#include "build_stages.hpp"
#include "plane_sets.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt::interface_build {

    std::vector<std::vector<FaceCut>> cut_lines(const Interface& itf) {
        const int R = static_cast<int>(itf.regions.size());
        // The cut lines by face: for every touching cell (a shared part's other cell), the
        // planes of its faces that run along its contact (to 1e-9 of the face's (s, t), which
        // are relative); the contacts of all cells on one line taken together, the line cut
        // from the first contact to the last (the openings between them included), measured
        // where the contacts lie on the line.
        std::vector<std::vector<FaceCut>> cuts(itf.face_total());
        {
            assembly_parallel::run(R, [&](int c) {
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const int fi = itf.face_index(c, f);
                    const PlaneCoords pc = itf.plane(c, f);
                    struct Line {
                        Vec2 n;
                        Real c;  // n . st + c = 0, |n| = 1
                        Real lo, hi;
                        Vec2 dir, base;
                    };
                    std::vector<Line> lines;
                    for (const int pid : itf.face_parts[fi]) {
                        const Part& p = itf.parts[pid];
                        if (!p.shared) {
                            continue;
                        }
                        const int other = p.cell_a == c ? p.cell_b : p.cell_a;
                        const ConvexSet contact = (p.cell_a == c && p.face_a == f)
                                                      ? p.region
                                                      : carry(p.region, itf.plane(p.cell_a, p.face_a), pc);
                        for (int g = 0; g < itf.face_count(other); ++g) {
                            const RegionFace rg = itf.regions[other].face(g);
                            // n_g . (origin + s eu + t ev - o_g) = 0 in face coordinates.
                            Vec2 n{dot(pc.eu, rg.normal), dot(pc.ev, rg.normal)};
                            Real cc = dot(pc.origin - rg.origin, rg.normal);
                            const Real len = std::sqrt(dot(n, n));
                            if (len <= numerics().cut_plane_parallel) {
                                continue;  // parallel to the face
                            }
                            n = (1.0 / len) * n;
                            cc /= len;
                            const Vec2 dir{-n.y, n.x}, base = (-cc) * n;
                            // The contact's points on the line: its vertices there.
                            Real lo = INFINITY, hi = -INFINITY;
                            for (const Polygon& poly : contact) {
                                for (const Vec2 v : poly) {
                                    if (std::fabs(dot(n, v) + cc) <= numerics().cut_on_contact) {
                                        lo = std::min(lo, dot(dir, v - base));
                                        hi = std::max(hi, dot(dir, v - base));
                                    }
                                }
                            }
                            if (!(hi - lo > numerics().cut_stretch_length)) {
                                continue;  // the plane does not run along this contact
                            }
                            bool merged = false;
                            for (Line& l : lines) {
                                if (std::fabs(l.n.x - n.x) + std::fabs(l.n.y - n.y) < numerics().cut_same_line &&
                                    std::fabs(l.c - cc) < numerics().cut_same_line) {
                                    l.lo = std::min(l.lo, lo);
                                    l.hi = std::max(l.hi, hi);
                                    merged = true;
                                } else if (std::fabs(l.n.x + n.x) + std::fabs(l.n.y + n.y) < numerics().cut_same_line &&
                                           std::fabs(l.c + cc) < numerics().cut_same_line) {
                                    // the same line, the other orientation
                                    l.lo = std::min(l.lo, -hi);
                                    l.hi = std::max(l.hi, -lo);
                                    merged = true;
                                }
                            }
                            if (!merged) {
                                lines.push_back({n, cc, lo, hi, dir, base});
                            }
                        }
                    }
                    for (const Line& l : lines) {
                        cuts[fi].push_back({{l.n, l.base}, l.base + l.lo * l.dir, l.base + l.hi * l.dir});
                    }
                }
            });
        }
        return cuts;
    }

}  // namespace bolt::interface_build
