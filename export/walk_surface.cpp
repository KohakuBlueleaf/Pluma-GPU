// The flight's surface projections: the fits of the surface table and the directional charts of each cell.
#include "walk.hpp"
#include "backend/read/spatial/transport.hpp"

namespace exporter {

    // The surface table of one reader: `prefix` "surf." for the Flight reader's (the complement of the first flight), "surf.field."
    // for the Field reader's (the whole arrival).
    void walk_surface_table(Sink& s, const std::string& prefix, const bolt::xport::SurfaceV& surface) {
        const std::string ss = "backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node";
        Buf& fi = s.sec(prefix + "fit.i", Type::I32, 8, D("[fits]", "cell chart low(3) size(3): the grid of quadratic B-spline nodes, node (a, b, c) counted from low at (a * size1 + b) * size2 + c (fit.cpp Grid)", "", "", ss + " Fit, Grid"));
        Buf& ff = s.sec(prefix + "fit.f", Type::F32, 4, D("[fits]", "pitch(1) origin(3) of the chart's lattice: a node's polynomial is in the offset from the origin, in pitches", "m", "cell", ss + " Fit::pitch, Fit::origin"));
        Lists nodes(s, prefix + "node.f", Type::F32, 19, prefix + "fit.i", "[nodes]", "mass centre(3) mean(3) limit(3) gradient(3x3, [i][channel]): single precision as the CPU holds them", "", "lattice units", ss + " Node");
        Lists knots[3] = {
            Lists(s, prefix + "knots0", Type::F32, 2, prefix + "fit.i", "[knots]", "the chart metric's piecewise-linear knots along axis 0 (x, lattice); fewer than 2: x / pitch", "m", "cell", "unified/abilities.hpp SurfaceMetric"),
            Lists(s, prefix + "knots1", Type::F32, 2, prefix + "fit.i", "[knots]", "knots along axis 1", "m", "cell", "unified/abilities.hpp SurfaceMetric"),
            Lists(s, prefix + "knots2", Type::F32, 2, prefix + "fit.i", "[knots]", "knots along axis 2", "m", "cell", "unified/abilities.hpp SurfaceMetric")};
        Buf& ti = s.sec(prefix + "term.i", Type::I32, 2, D("[terms]", "cell arrival (the term's number; negative -1-j: whole reflected radiance of the diffuse leaving row j)", "", "", ss + " terms"));
        Buf& tf = s.sec(prefix + "term.fit", Type::I32, 1, D("[terms]", "the fit that answers the term", "", "", ss + " terms", Ref::INDEX, prefix + "fit.i"));
        for (const auto& f : surface.fits) {
            fi.i(f.cell);
            fi.i(f.chart);
            for (int k = 0; k < 3; ++k) fi.i(f.low[k]);
            for (int k = 0; k < 3; ++k) fi.i(f.size[k]);
            ff.f(f.pitch);
            for (int k = 0; k < 3; ++k) ff.f(f.origin[k]);
            for (const auto& n : f.nodes) {
                nodes.items().f(n.mass);
                for (int i = 0; i < 3; ++i) nodes.items().f(n.centre[i]);
                for (int i = 0; i < 3; ++i) nodes.items().f(n.mean[i]);
                for (int i = 0; i < 3; ++i) nodes.items().f(n.limit[i]);
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) nodes.items().f(n.gradient[i][j]);
                }
            }
            nodes.end();
            for (int a = 0; a < 3; ++a) {
                for (const auto& kn : f.knots[static_cast<std::size_t>(a)]) {
                    knots[a].items().f(kn.first);
                    knots[a].items().f(kn.second);
                }
                knots[a].end();
            }
        }
        for (const auto& t : surface.terms) {
            ti.i(t.cell);
            ti.i(t.arrival);
            tf.i(t.fit);
        }

    }

    // The barriers of the broad correction (transport.cpp BroadLayout): the charts whose nodes a dark strip stretches, by cell and chart, with the metric's knots.
    void walk_barriers(Sink& s, const Ctx& c) {
        const std::string bs = "backend/read/spatial/transport.hpp BroadLayout::barriers, unified/abilities.hpp SurfaceMetric";
        Buf& bi = s.sec("barrier.i", Type::I32, 2, D("[barriers]", "cell chart: a chart whose lattice a dark strip stretches, by the calibration's nodes (ascending by cell, then chart)", "", "", bs));
        Lists knots[3] = {
            Lists(s, "barrier.knots0", Type::F32, 2, "barrier.i", "[knots]", "the barrier metric's piecewise-linear knots along axis 0 (x, lattice); fewer than 2: x / pitch", "m", "cell", bs),
            Lists(s, "barrier.knots1", Type::F32, 2, "barrier.i", "[knots]", "knots along axis 1", "m", "cell", bs),
            Lists(s, "barrier.knots2", Type::F32, 2, "barrier.i", "[knots]", "knots along axis 2", "m", "cell", bs)};
        const bolt::BroadLayout layout(*c.carrier);
        for (std::size_t cell = 0; cell < layout.barriers.size(); ++cell) {
            for (const auto& [chart, metric] : layout.barriers[cell]) {
                bi.i(static_cast<int>(cell));
                bi.i(chart);
                for (int a = 0; a < 3; ++a) {
                    for (const auto& kn : metric.coordinates[static_cast<std::size_t>(a)]) {
                        knots[a].items().f(kn.first);
                        knots[a].items().f(kn.second);
                    }
                    knots[a].end();
                }
            }
        }
    }

    void walk_surface(Sink& s, const Ctx& c) {
        walk_surface_table(s, "surf.", c.surface);
        walk_surface_table(s, "surf.field.", c.surface_field);
        walk_barriers(s, c);
        // The directional charts by cell and the reader's arriving / leaving vectors.
        const std::string ds = "frontend/formula/directional_projection.hpp observation::Chart";
        Flat ci(s, "dir.chart.i", Type::I32, 5, "[charts]", "id k n normal_axis nodes (k: native square count per side; n: octahedron size, 0 = native; normal_axis -1 none)", "", "", ds);
        Buf& cf = s.sec("dir.chart.f", Type::F32, 13, D("[charts]", "pitch frame t1(3) t2(3) m(3) offset(3) of the chart's directions; offset: the lattice index the chart counts from", "m", "cell", ds));
        Lists axes(s, "dir.axes", Type::F32, 3, "dir.chart.f", "[axes]", "the angular basis directions", "", "cell", ds + "::directions::axes");
        Lists index(s, "dir.index", Type::I32, 1, "dir.chart.f", "[values]", "octahedron lattice index to axis (-1 none), (i + n)(2n + 1) + j + n) * 2 + (z < 0)", "", "", ds + "::directions::index");
        Lists dk[3] = {Lists(s, "dir.knots0", Type::F32, 2, "dir.chart.f", "[knots]", "the chart metric's knots along axis 0", "m", "cell", ds + "::metric"),
                       Lists(s, "dir.knots1", Type::F32, 2, "dir.chart.f", "[knots]", "knots along axis 1", "m", "cell", ds + "::metric"),
                       Lists(s, "dir.knots2", Type::F32, 2, "dir.chart.f", "[knots]", "knots along axis 2", "m", "cell", ds + "::metric")};
        Lists nk(s, "dir.node_key", Type::I32, 3, "dir.chart.f", "[nodes]", "the lattice index (i, j, k) of each node, ascending lexicographically (the CPU map's order): a node is found by binary search of its index, the directions of node n are rows n * D .. n * D + D - 1 of dir.bin.in / dir.bin.out in the chart's list", "", "", ds + "::nodes");
        // D = axes.size() directions per node, nodes in the order of dir.node_key: node n's direction d is row n * D + d of a chart's list.
        Lists bins(s, "dir.bin.in", Type::F32, 4, "dir.chart.f", "[node directions]", "the light arriving along the direction (3) and the node's mass of the direction: one float4 a direction", "radiance", "cell", ds + "::Bin::in, mass");
        Buf& bins_out = s.sec("dir.bin.out", Type::F32, 4, D("[node directions]", "the light leaving along the direction (3) and 0 (the fourth float pads the row; same rows as dir.bin.in)", "radiance", "cell", ds + "::Bin::out"));
        Flat arr(s, "dir.arriving", Type::F32, 3, "[arriving states]", "the cell's arriving directional vector (Reader::directional_)", "radiance", "", "backend/read/reader.hpp DirectionalRow::arriving");
        Flat lea(s, "dir.leaving", Type::F32, 3, "[leaving states]", "the cell's leaving directional vector", "radiance", "", "backend/read/reader.hpp DirectionalRow::leaving");
        for (int k = 0; k < c.cells(); ++k) {
            for (const auto& ch : c.directional[static_cast<std::size_t>(k)]) {
                ci.items().i(ch.id);
                ci.items().i(ch.k);
                ci.items().i(ch.n);
                ci.items().i(ch.normal_axis);
                ci.items().i(static_cast<long long>(ch.node_keys.size()));
                cf.f(ch.pitch);
                cf.v3(ch.frame.t1);
                cf.v3(ch.frame.t2);
                cf.v3(ch.frame.m);
                cf.v3(ch.offset);
                for (const auto& a : ch.axes) axes.items().v3(a);
                axes.end();
                for (const int x : ch.index) index.items().i(x);
                index.end();
                for (int a = 0; a < 3; ++a) {
                    for (const auto& kn : ch.knots[static_cast<std::size_t>(a)]) {
                        dk[a].items().f(kn.first);
                        dk[a].items().f(kn.second);
                    }
                    dk[a].end();
                }
                for (const auto& key : ch.node_keys) {
                    for (const int x : key) nk.items().i(x);
                }
                nk.end();
                for (const auto& b : ch.node_bins) {
                    bins.items().v3(b.in);
                    bins.items().f(b.mass);
                    bins_out.v3(b.out);
                    bins_out.f(0.0f);
                }
                bins.end();
            }
            ci.end_cell();
            if (static_cast<std::size_t>(k) < c.reader->directional_.size()) {
                for (const auto& x : c.reader->directional_[static_cast<std::size_t>(k)].arriving) arr.items().v3(x);
                for (const auto& x : c.reader->directional_[static_cast<std::size_t>(k)].leaving) lea.items().v3(x);
            }
            arr.end_cell();
            lea.end_cell();
        }
    }

}  // namespace exporter
