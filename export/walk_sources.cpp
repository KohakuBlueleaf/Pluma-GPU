// The light sources: each cell's source record, the lamp pencils the light maps are made for, the empty space's
// lamps and sky, and the reader's own lists.
#include "walk.hpp"

namespace exporter {

    void walk_sources(Sink& s, const Ctx& c) {
        const int N = c.cells();
        const std::string us = "unified/source.hpp";
        Buf& si = s.sec("source.i", Type::I32, 6, D("[cells]", "present toward_complete toward_density_lower(has the bound: the emitter tree gives it) sky(has a sky function) analytic_count toward_gap(1: the certificate is withdrawn)", "", "", us + " Source"));
        Buf& sf = s.sec("source.f", Type::F32, 19, D("[cells]", "bounds: box_lo(3) box_hi(3) cone_axis(3) cone_cosine power(3); rays_power(3) rest_power(3)", "m, W", "world", us + " SourceBounds, Source::rays_power, rest_power"));
        Flat pi(s, "pencil.i", Type::I32, 3, "[pencils]", "shape(0 sphere,1 cone,2 parallel,3 hemisphere) in_field law_is_spot (a cone's angular law is the spot's: spot_attenuation of law_inner, law_outer)", "", "", us + " SourcePencil");
        Buf& pf = s.sec("pencil.f", Type::F32, 21, D("[pencils]", "origin(3) axis(3) cone_angle strength(3) centre(3) radius power(3) width spacing law_inner law_outer", "m, rad, W/sr", "world", us + " SourcePencil, items.cpp Spot::pencil"));
        Flat gi(s, "pencil.group.i", Type::I32, 2, "[emitter groups]", "first count: the group's pencils (local to the cell's pencil list)", "", "", us + " EmitterGroup");
        Buf& gf = s.sec("pencil.group.f", Type::F32, 7, D("[emitter groups]", "longest centre(3) axis(3) (the group's points are made by `points(p)`: a lattice of p*p points in the emitter piece, see format.md)", "m", "cell", us + " EmitterGroup"));
        // The reader's own lists.
        Buf& rf = s.sec("reader.flags", Type::I32, 4, D("1", "empty_cell flight_no_turns connectable has_medium(0: media are refused)", "", "", "backend/read/reader.hpp Reader::empty_, flight_no_turns_, connectable_"));
        Buf& rs = s.sec("reader.surface_sources", Type::I32, 1, D("[cells with surface sources]", "cells whose source certificate holds (toward_complete and a density bound)", "", "", "reader.hpp Reader::surface_sources_", Ref::INDEX, "cell.i"));
        Buf& rc = s.sec("reader.connector_sources", Type::I32, 1, D("[source cells]", "cells that have a `toward` source, in the carrier's order (Connector::sources)", "", "", "backend/read/connect.hpp Connector::sources_", Ref::INDEX, "cell.i"));
        for (int k = 0; k < N; ++k) {
            const bolt::UnifiedCell& cell = c.carrier->cell(k);
            const bolt::Source& src = cell.source;
            si.i(src.present() ? 1 : 0);
            si.i(src.toward_complete ? 1 : 0);
            si.i(src.toward_density_lower ? 1 : 0);
            si.i(src.sky ? 1 : 0);
            si.i(src.analytic_count);
            si.i(c.views[static_cast<std::size_t>(k)].base.toward_gap.empty() ? 0 : 1);
            sf.v3(src.bounds.box_lo);
            sf.v3(src.bounds.box_hi);
            sf.v3(src.bounds.cone_axis);
            sf.f(src.bounds.cone_cosine);
            sf.v3(src.bounds.power);
            sf.v3(src.rays_power);
            sf.v3(src.rest_power);
            for (const bolt::SourcePencil& p : src.pencils) {
                pi.items().i(static_cast<int>(p.shape));
                pi.items().i(p.in_field ? 1 : 0);
                pi.items().i(p.law_is_spot ? 1 : 0);
                pf.v3(p.origin);
                pf.v3(p.axis);
                pf.f(p.cone_angle);
                pf.v3(p.strength);
                pf.v3(p.centre);
                pf.f(p.radius);
                pf.v3(p.power);
                pf.f(p.width);
                pf.f(p.spacing);
                pf.f(p.law_inner);
                pf.f(p.law_outer);
            }
            pi.end_cell();
            for (const bolt::EmitterGroup& g : src.emitter_groups) {
                gi.items().i(static_cast<long long>(g.first));
                gi.items().i(static_cast<long long>(g.count));
                gf.f(g.longest);
                gf.v3(g.centre);
                gf.v3(g.axis);
            }
            gi.end_cell();
        }
        rf.i(c.reader_view.empty_cell);
        rf.i(c.reader_view.flight_no_turns);
        rf.i(c.reader_view.connectable);
        rf.i(0);
        for (const int x : c.reader_view.surface_sources) {
            rs.i(x);
        }
        for (const int x : c.reader_view.connector_sources) {
            rc.i(x);
        }

        // The empty space.
        const bolt::xport::EmptyV& e = c.empty;
        const std::string es = "frontend/empty/items.cpp, empty_space.cpp";
        Buf& ei = s.sec("empty.i", Type::I32, 3, D("1", "present sky_d(the sky lattice of 2 d^2 pencils) as_rays", "", "", es));
        Buf& ef = s.sec("empty.f", Type::F32, 4, D("1", "centre(3) radius of the scene's bounding sphere", "m", "world", es));
        Buf& ii = s.sec("empty.item.i", Type::I32, 3, D("[sources, in the cell's list order]", "kind(0 point,1 spot,2 directional,3 constant sky,4 mapped sky) width height (maps)", "", "", es));
        Buf& iff = s.sec("empty.item.f", Type::F32, 16, D("[sources]", "position(3) axis(3) colour(3: intensity, irradiance or radiance) inner outer half_angle integral(3) luminance_integral; a directional's axis is its direction", "W/sr, rad", "world", es));
        const auto list = [&](const std::string& name, Type t, const std::string& meaning) {
            Buf& v = s.sec(name, t, 1, D("[values]", meaning, "", "", "frontend/empty/environment_map.hpp EnvironmentMap"));
            Buf& f = s.sec(name + ".first", Type::I32, 1, D("[sources] + 1", "first value of each source", "", "", "environment_map.hpp", Ref::FIRST, name, "empty.item.i"));
            return std::make_pair(&v, &f);
        };
        const auto rgb = list("empty.rgb", Type::F32, "map pixels r g b, row-major from the top (row j: polar angle pi j / height from +y; column i: azimuth 2 pi i / width, atan2(z, x))");
        const auto rcdf = list("empty.row_cdf", Type::F32, "the map's marginal cumulative over rows");
        const auto ccdf = list("empty.column_cdf", Type::F32, "the map's conditional cumulative over columns by row");
        const auto rw = list("empty.row_weight", Type::F32, "the map's row weights");
        Ragged a(*rgb.second, *rgb.first), b(*rcdf.second, *rcdf.first), d(*ccdf.second, *ccdf.first), f2(*rw.second, *rw.first);
        ei.i(e.present ? 1 : 0);
        ei.i(e.sky_d);
        ei.i(e.as_rays);
        ef.v3(e.centre);
        ef.f(e.radius);
        for (const auto& item : e.items) {
            ii.i(item.kind);
            ii.i(item.width);
            ii.i(item.height);
            iff.v3(item.position);
            iff.v3(item.axis);
            iff.v3(item.colour);
            iff.f(item.inner);
            iff.f(item.outer);
            iff.f(item.half_angle);
            iff.v3(item.integral);
            iff.f(item.luminance_integral);
            for (const bolt::Real x : item.rgb) {
                rgb.first->f(x);
            }
            a.end();
            for (const bolt::Real x : item.row_cdf) {
                rcdf.first->f(x);
            }
            b.end();
            for (const bolt::Real x : item.column_cdf) {
                ccdf.first->f(x);
            }
            d.end();
            for (const bolt::Real x : item.row_weight) {
                rw.first->f(x);
            }
            f2.end();
        }
    }

}  // namespace exporter
