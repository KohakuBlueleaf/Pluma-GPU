// Export access: plain copies of the reader's private data (xport/views.hpp). Nothing here is used by the read.
#include "bolt/xport/views.hpp"

#include <algorithm>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/read/lights.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/read/reconstruct.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {
    namespace xport {

        void Access::carrier(const Carrier& c, CarrierV* out) {
            out->cells.clear();
            for (const auto& w : c.world_) {
                WorldCellV cv;
                cv.lo = w.lo;
                cv.hi = w.hi;
                cv.scale = w.scale;
                for (const auto& f : w.faces) {
                    WorldFaceV fv;
                    fv.point = f.point;
                    fv.normal = f.normal;
                    fv.lo = f.lo;
                    fv.hi = f.hi;
                    fv.across = f.across;
                    cv.faces.push_back(std::move(fv));
                }
                out->cells.push_back(std::move(cv));
            }
            out->order = c.order_;
            out->nodes.clear();
            for (const auto& n : c.nodes_) {
                out->nodes.push_back({n.lo, n.hi, n.first, n.count, n.left, n.right});
            }
        }

        void Access::cell_entry(const Reader& r, int cell, CellEntryV* out) {
            *out = CellEntryV{};
            if (static_cast<std::size_t>(cell) < r.locators_.size() && r.locators_[static_cast<std::size_t>(cell)]) {
                for (const auto& f : r.locators_[static_cast<std::size_t>(cell)]->faces_) {
                    out->locator.push_back({f.lo, f.hi, f.frame, f.pieces});
                }
            }
            if (static_cast<std::size_t>(cell) < r.recon_.size() && r.recon_[static_cast<std::size_t>(cell)]) {
                const Reconstruction& rc = *r.recon_[static_cast<std::size_t>(cell)];
                for (int s = 0; s < 2; ++s) {
                    for (const auto& a : rc.axes_[s]) {
                        AxisV v;
                        for (int k = 0; k < 2; ++k) {
                            v.lo[k] = a.lo[k];
                            v.hi[k] = a.hi[k];
                            v.d_lo[k] = a.d_lo[k];
                            v.d_hi[k] = a.d_hi[k];
                        }
                        v.centre = a.centre;
                        v.extent = a.extent;
                        v.reach = a.reach;
                        out->axes[s].push_back(v);
                    }
                    for (const auto& list : rc.link_[s]) {
                        std::vector<LinkV> l;
                        for (const auto& n : list) {
                            l.push_back({n.piece, n.length});
                        }
                        out->link[s].push_back(std::move(l));
                    }
                }
            }
        }

        void Access::lights(const Reader& r, LightsV* out) {
            const LightMaps& m = r.lights_;
            out->mapped_cells = m.cells_;
            out->mapped = m.mapped_;
            out->maps.clear();
            for (const auto& per_cell : m.maps_) {
                std::vector<const void*> v;
                for (const PencilMap* p : per_cell) {
                    v.push_back(p);
                }
                out->maps.push_back(std::move(v));
            }
            out->edges.clear();
            for (const auto& per_cell : m.edges_) {
                std::vector<std::vector<EdgeFieldV>> pc;
                for (const auto& per_pencil : per_cell) {
                    std::vector<EdgeFieldV> pv;
                    for (const auto& e : per_pencil) {
                        pv.push_back({e.width, e.height, e.dx, e.dy, e.partner});
                    }
                    pc.push_back(std::move(pv));
                }
                out->edges.push_back(std::move(pc));
            }
            out->bins.clear();
            for (const auto& per_cell : m.bins_) {
                std::vector<BinV> v;
                for (const auto& b : per_cell) {
                    v.push_back({b.group, b.neighbour, b.shaped ? 1 : 0, b.vertex});
                }
                out->bins.push_back(std::move(v));
            }
            out->opaque_support = m.opaque_support_;
            out->support_boxes = m.support_boxes_;
            out->excluded.clear();
            for (const auto& b : m.excluded_) {
                out->excluded.push_back({b.centre, b.radius});
            }
            out->triangle_of.clear();
            for (const auto& per_cell : m.triangle_of_) {
                std::vector<std::pair<std::uint64_t, int>> v(per_cell.begin(), per_cell.end());
                std::sort(v.begin(), v.end());
                out->triangle_of.push_back(std::move(v));
            }
            out->pencil_base = m.pencil_base_;
            out->pencil_total = m.pencil_total_;
            out->complete_support = m.complete_support_ ? 1 : 0;
            out->edge_ramp = m.edge_ramp_ ? 1 : 0;
            out->patch_split = m.patch_split_;
        }

        void Access::reader(const Reader& r, ReaderV* out) {
            out->surface_sources = r.surface_sources_;
            out->empty_cell = r.empty_;
            out->flight_no_turns = r.flight_no_turns_ ? 1 : 0;
            out->connectable = r.connectable_ ? 1 : 0;
            out->product_names = r.product_names_;
            out->connector_sources = r.connector_.sources();
        }

    }  // namespace xport
}  // namespace bolt
