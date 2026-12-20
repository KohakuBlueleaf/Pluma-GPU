// The operator stage of the formula kind's cells (S8c to S8e: formula_operator.cpp, formula_correction.cpp, the
// neighbour table and the entry locator) made by the host and by the device, cell by cell, compared, and timed. The
// scene is cut into cells, assembled and its formula cells expressed on the host as the frame does (S0 to S7, the
// patches and tau of S8a and S8b), the tables of every cell are taken at the end of its correction (the tap of
// formula_correction.hpp) and the stage is made from them on the host and, for all the cells in batches, on the device.
// Printed by cell and in all: the blocks (count, kinds, patterns, stored values: the largest absolute and relative
// difference, the values that differ by more than 1e-4 relative, the sums of the columns on both sides), the first
// rays, the arrival tables, the declared measure, the sources, the correction (its stencils, widths, reaches, fits,
// residual, moments with the sums of their columns), the neighbour table, the locator (by queries at the faces' points,
// the pieces' corners and edges and the in-plane directions), the kind's own tests of the device's product, and the
// times. Exit 0 when every cell is equal in pattern, within 1e-4 in value and passes its tests; 1 when not; 77 when no
// device is present. Usage: formula_operator_gpu [--numerics=FILE] SCENE [key=value ...]   keys: n K lp ld cells
// queries repeat par quiet maxrec.
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "src/front/cells/formula/operator/operator_device.hpp"

#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;
using namespace bolt::detail;
using namespace bolt::detail::op_device;

namespace {

    using Clock = std::chrono::steady_clock;

    float seconds_since(Clock::time_point t) {
        return std::chrono::duration<float>(Clock::now() - t).count();
    }

    // A sum in single precision with the error carried (Kahan).
    struct Sum {
        float s = 0.0f, c = 0.0f;
        void add(float x) {
            const float y = x - c;
            const float t = s + y;
            c = (t - s) - y;
            s = t;
        }
    };

    // One compared quantity: how many, how many bit-equal, the largest absolute and relative difference, how many
    // differ by more than 1e-4 relative.
    struct Stat {
        long n = 0, equal = 0, over = 0;
        float max_abs = 0.0f, max_rel = 0.0f;
        void add(float a, float b) {
            ++n;
            if (a == b || (a != a && b != b)) {
                ++equal;
                return;
            }
            const float d = std::fabs(a - b);
            const float m = std::max(std::fabs(a), std::fabs(b));
            const float r = m > 0.0f ? d / m : 0.0f;
            max_abs = std::max(max_abs, d);
            max_rel = std::max(max_rel, r);
            if (!(r <= 1.0e-4f)) {
                ++over;
            }
        }
        void merge(const Stat& o) {
            n += o.n;
            equal += o.equal;
            over += o.over;
            max_abs = std::max(max_abs, o.max_abs);
            max_rel = std::max(max_rel, o.max_rel);
        }
    };

    // What of a cell is captured at the end of its correction.
    struct Capture {
        std::string name;
        int nin = 0, nl = 0, npatch = 0;
        CellEntries entries;
        CellGeometry geometry;
        Operator host_op;
        std::shared_ptr<const Correction> host_corr;
        std::vector<Colour> host_nb;
        std::shared_ptr<EntryLocator> host_locator;
        std::vector<LocateQuery> queries;
        std::vector<int> host_found;
        std::vector<char> host_outs;
        std::shared_ptr<const Tau> tau;
        std::shared_ptr<const PatchSet> patches;
        float s_express = 0.0, s_operator = 0.0, s_correction = 0.0, s_neighbours = 0.0, s_locator = 0.0,
              s_queries = 0.0;
    };

    struct TapState {
        Capture* current = nullptr;
        int queries = 2000;
    };

    // The queries of a cell: points of the faces (random, and the corners and edge middles of the pieces' polygons)
    // with random directions, some exactly along a face's normal or in its plane.
    std::vector<LocateQuery> make_queries(const CellGeometry& geometry, const CellEntries& entries, int count) {
        std::vector<LocateQuery> out;
        if (count <= 0 || geometry.faces.empty()) {
            return out;
        }
        std::uint64_t state = 0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(entries.pieces.size());
        const auto next = [&]() {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<std::uint32_t>(state >> 32);
        };
        const auto unit = [&]() { return static_cast<float>(next() >> 8) / 16777216.0f; };
        for (int q = 0; q < count; ++q) {
            LocateQuery lq;
            Vec2 st{};
            int face = static_cast<int>(next() % geometry.faces.size());
            if (q % 3 != 2 || entries.pieces.empty()) {
                const FaceGeometry& g = geometry.faces[static_cast<std::size_t>(face)];
                Vec2 lo, hi;
                bounds(g.polygon, lo, hi);
                st = {lo.x + (hi.x - lo.x) * (1.04f * unit() - 0.02f), lo.y + (hi.y - lo.y) * (1.04f * unit() - 0.02f)};
            } else {
                const EntryPiece& pc = entries.pieces[next() % entries.pieces.size()];
                face = pc.face;
                if (!pc.polygons.empty() && !pc.polygons[0].empty()) {
                    const Polygon& poly = pc.polygons[0];
                    const std::size_t v = next() % poly.size();
                    const Vec2 a = poly[v], b = poly[(v + 1) % poly.size()];
                    st = (q % 2 == 0) ? a : Vec2{0.5f * (a.x + b.x), 0.5f * (a.y + b.y)};
                }
            }
            const Frame f = geometry.faces[static_cast<std::size_t>(face)].frame();
            Vec3 w{2.0f * unit() - 1.0f, 2.0f * unit() - 1.0f, 2.0f * unit() - 1.0f};
            if (q % 7 == 0) {
                w = (q % 2 == 0 ? 1.0f : -1.0f) * f.m;
            } else if (q % 11 == 0) {
                w = f.t1;
            } else if (!(dot(w, w) > 0.0f)) {
                w = f.m;
            }
            w = (1.0f / length(w)) * w;
            lq.face = face;
            lq.s = st.x;
            lq.t = st.y;
            lq.w[0] = w.x;
            lq.w[1] = w.y;
            lq.w[2] = w.z;
            out.push_back(lq);
        }
        return out;
    }

    void tap(void* user, const Tau& tau, const PatchSet& patches, const CellEntries& entries,
             const CellGeometry& geometry, const Correction&) {
        TapState* ts = static_cast<TapState*>(user);
        Capture* cap = ts->current;
        if (cap == nullptr) {
            return;
        }
        ts->current = nullptr;  // the correction made here, for the host's time, is not taken again
        cap->entries = entries;
        cap->geometry = geometry;
        cap->nin = entries.in_count();
        cap->nl = patches.leaving_count();
        cap->npatch = patches.count();
        auto t0 = Clock::now();
        t0 = Clock::now();
        cap->host_op = form_operator(tau, patches, entries);
        cap->s_operator = seconds_since(t0);
        t0 = Clock::now();
        cap->host_corr = std::make_shared<const Correction>(tau, patches, entries, geometry);
        cap->s_correction = seconds_since(t0);
        t0 = Clock::now();
        patches.neighbour_table(&cap->host_nb);
        cap->s_neighbours = seconds_since(t0);
        t0 = Clock::now();
        cap->host_locator = std::make_shared<EntryLocator>(cap->geometry, cap->entries);
        cap->s_locator = seconds_since(t0);
        cap->queries = make_queries(cap->geometry, cap->entries, ts->queries);
        t0 = Clock::now();
        for (const LocateQuery& q : cap->queries) {
            bool out = false;
            cap->host_found.push_back(
                cap->host_locator->find(q.face, Vec2{q.s, q.t}, Vec3{q.w[0], q.w[1], q.w[2]}, &out));
            cap->host_outs.push_back(out ? 1 : 0);
        }
        cap->s_queries = seconds_since(t0);
        cap->tau = std::make_shared<const Tau>(tau);
        cap->patches = std::make_shared<const PatchSet>(patches);
    }

    // The sum of each column of a table's values (the three channels together), by column.
    std::vector<float> column_sums(const SparseBlock& b, int columns) {
        std::vector<Sum> sums(static_cast<std::size_t>(columns));
        for (std::size_t k = 0; k < b.vals.size(); ++k) {
            sums[static_cast<std::size_t>(b.cols[k])].add(b.vals[k].x);
            sums[static_cast<std::size_t>(b.cols[k])].add(b.vals[k].y);
            sums[static_cast<std::size_t>(b.cols[k])].add(b.vals[k].z);
        }
        std::vector<float> out;
        for (const Sum& s : sums) {
            out.push_back(s.s);
        }
        return out;
    }

    float total_of(const std::vector<float>& v) {
        Sum s;
        for (const float x : v) {
            s.add(x);
        }
        return s.s;
    }

    // Everything the comparison of one cell found.
    struct CellTally {
        bool blocks_pattern = true, blocks_kinds = true, aux_equal = true, correction_pattern = true,
             neighbours_equal = true, locator_equal = true, tests_pass = true;
        Stat values[4], column_sum[4], first_rays, measure, sources, arrival_values;
        Stat width, reach, nu, stencil_d, fit_values, moments[4], moment_sums[4], residual;
        long rows_cols_differ[4] = {0, 0, 0, 0};
        long group_begin_differ[4] = {0, 0, 0, 0};
        float sums_host[4] = {0, 0, 0, 0}, sums_device[4] = {0, 0, 0, 0};
        float moment_total_host[4] = {0, 0, 0, 0}, moment_total_device[4] = {0, 0, 0, 0};
        long block_count_host = 0, block_count_device = 0, counts_differ = 0;
        long stencils = 0, stencils_equal = 0, fit_lists = 0, fit_lists_equal = 0, nb_entries = 0, nb_differ = 0,
             queries = 0, queries_differ = 0;
        std::string where, test_note;
        std::uint64_t run_hash_host = 0, run_hash_device = 0;
        bool equal() const {
            return blocks_pattern && blocks_kinds && aux_equal && correction_pattern && neighbours_equal &&
                   locator_equal && tests_pass;
        }
    };

    bool same_vec(const std::vector<int>& a, const std::vector<int>& b) {
        return a == b;
    }

    // A hash (FNV-1a over the bytes) of what `Correction::run` gives for fluxes made from the correction's own
    // measures: a number that says whether two corrections act alike (and, between two builds of the code, whether the
    // action changed).
    std::uint64_t run_hash(const Correction& corr) {
        const CorrectionFlat f = flatten(corr);
        std::vector<Colour> in_flux(static_cast<std::size_t>(f.nin)), z(static_cast<std::size_t>(f.nl));
        for (int i = 0; i < f.nin; ++i) {
            const float m = f.nu_in[static_cast<std::size_t>(i)] * (0.5f + 0.1f * static_cast<float>((i * 7) % 11));
            in_flux[static_cast<std::size_t>(i)] = Colour{m, 0.9f * m, 0.8f * m};
        }
        for (int l = 0; l < f.nl; ++l) {
            const float m = f.nu_l[static_cast<std::size_t>(l)] * (0.37f + 0.011f * static_cast<float>((l * 3) % 17));
            z[static_cast<std::size_t>(l)] = Colour{m, 1.1f * m, 0.7f * m};
        }
        Correction::Result result;
        corr.run(in_flux, z, &result);
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&](const std::vector<Colour>& v) {
            for (const Colour& c : v) {
                const float x[3] = {c.x, c.y, c.z};
                const unsigned char* bytes = reinterpret_cast<const unsigned char*>(x);
                for (std::size_t k = 0; k < sizeof x; ++k) {
                    h = (h ^ bytes[k]) * 1099511628211ULL;
                }
            }
        };
        mix(result.priv);
        mix(result.out);
        mix(result.out_private);
        mix(result.arrival_x);
        mix(result.arrival_z);
        mix(result.first_rays);
        return h;
    }

    // The correction's run and fit lists against the tables they were made from (the flat lists of B and of the fit,
    // which replaced the nested ones): B applied to the arrivals' correction as `tau.matrix_x` and `matrix_z` say, in
    // the same order; the fit lists as `PatchSet::slope_fit` and `neighbour_state` say. Returns the number of
    // differences.
    long reference_differences(const Capture& cap, const Correction& corr) {
        const CorrectionFlat f = flatten(corr);
        long bad = 0;
        std::vector<Colour> in_flux(static_cast<std::size_t>(f.nin)), z(static_cast<std::size_t>(f.nl));
        for (int i = 0; i < f.nin; ++i) {
            const float m = f.nu_in[static_cast<std::size_t>(i)] * (0.5f + 0.1f * static_cast<float>((i * 7) % 11));
            in_flux[static_cast<std::size_t>(i)] = Colour{m, 0.9f * m, 0.8f * m};
        }
        for (int l = 0; l < f.nl; ++l) {
            const float m = f.nu_l[static_cast<std::size_t>(l)] * (0.37f + 0.011f * static_cast<float>((l * 3) % 17));
            z[static_cast<std::size_t>(l)] = Colour{m, 1.1f * m, 0.7f * m};
        }
        Correction::Result result;
        corr.run(in_flux, z, &result);
        std::vector<Colour> priv(static_cast<std::size_t>(f.nl));
        for (int a = 0; a < f.na; ++a) {
            for (const auto& [l, b] : cap.tau->matrix_x[static_cast<std::size_t>(a)]) {
                const Colour& c = result.arrival_x[static_cast<std::size_t>(a)];
                priv[static_cast<std::size_t>(l)] =
                    priv[static_cast<std::size_t>(l)] + Colour{b.x * c.x, b.y * c.y, b.z * c.z};
            }
            for (const auto& [l, b] : cap.tau->matrix_z[static_cast<std::size_t>(a)]) {
                const Colour& c = result.arrival_z[static_cast<std::size_t>(a)];
                priv[static_cast<std::size_t>(l)] =
                    priv[static_cast<std::size_t>(l)] + Colour{b.x * c.x, b.y * c.y, b.z * c.z};
            }
        }
        for (int l = 0; l < f.nl; ++l) {
            const Colour& x = priv[static_cast<std::size_t>(l)];
            const Colour& y = result.priv[static_cast<std::size_t>(l)];
            if (!(x.x == y.x && x.y == y.y && x.z == y.z)) {
                ++bad;
            }
        }
        // the fit lists
        std::size_t at = 0, member = 0;
        for (int p = 0; p < cap.patches->count(); ++p) {
            const Patch& P = cap.patches->patch(p);
            if (P.box) {
                const int states = P.uniform ? 1 : 2 * (cap.geometry.K * cap.geometry.K);
                at += static_cast<std::size_t>(states);
                continue;
            }
            const int states = P.uniform ? 1 : cap.geometry.K * cap.geometry.K;
            std::vector<PatchSet::Fit> fit;
            cap.patches->slope_fit(p, &fit);
            for (int s = 0; s < states; ++s, ++at) {
                std::size_t expected = 0;
                for (const PatchSet::Fit& g : fit) {
                    const int q = cap.patches->neighbour_state(p, s, g.patch);
                    if (q < 0) {
                        continue;
                    }
                    if (member >= f.fit_q.size() || f.fit_q[member] != q || f.fit_c[4 * member] != g.c[0] ||
                        f.fit_c[4 * member + 1] != g.c[1] || f.fit_c[4 * member + 2] != g.d[0] ||
                        f.fit_c[4 * member + 3] != g.d[1]) {
                        ++bad;
                    }
                    ++member;
                    ++expected;
                }
                if (static_cast<std::size_t>(f.fit_count[at]) != expected) {
                    ++bad;
                }
            }
        }
        if (member != f.fit_q.size()) {
            ++bad;
        }
        return bad;
    }

    void compare_cell(const Capture& cap, const CellProduct& dev, CellTally* t) {
        const FieldPart& hp = cap.host_op.part;
        const FieldPart& dp = dev.op.part;
        const int nin = cap.nin, nl = cap.nl;
        // blocks: count, kinds, patterns, values
        t->block_count_host = static_cast<long>(hp.blocks.size());
        t->block_count_device = static_cast<long>(dp.blocks.size());
        if (hp.blocks.size() != dp.blocks.size()) {
            t->blocks_kinds = false;
            t->where += " [the number of blocks]";
        } else {
            for (std::size_t b = 0; b < hp.blocks.size(); ++b) {
                const Block& x = hp.blocks[b];
                const Block& y = dp.blocks[b];
                if (!(x.from == y.from && x.to == y.to && x.arrival == y.arrival && x.format() == y.format())) {
                    t->blocks_kinds = false;
                    t->where += " [the kind of block " + std::to_string(b) + "]";
                    continue;
                }
                const SparseBlock& s = std::get<SparseBlock>(x.payload);
                const SparseBlock& d = std::get<SparseBlock>(y.payload);
                if (b >= 4) {
                    continue;
                }
                if (!same_vec(s.rows, d.rows) || !same_vec(s.cols, d.cols)) {
                    t->blocks_pattern = false;
                    t->rows_cols_differ[b] = 1;
                    t->where += " [the rows or columns of block " + std::to_string(b) + "]";
                }
                if (!same_vec(s.group_begin, d.group_begin)) {
                    t->blocks_pattern = false;
                    t->group_begin_differ[b] = 1;
                    t->where += " [the groups of block " + std::to_string(b) + "]";
                }
                if (s.vals.size() == d.vals.size()) {
                    for (std::size_t k = 0; k < s.vals.size(); ++k) {
                        t->values[b].add(s.vals[k].x, d.vals[k].x);
                        t->values[b].add(s.vals[k].y, d.vals[k].y);
                        t->values[b].add(s.vals[k].z, d.vals[k].z);
                    }
                    const int columns = (b == 0 || b == 1) ? nin : nl;
                    const std::vector<float> a = column_sums(s, columns), c = column_sums(d, columns);
                    for (std::size_t k = 0; k < a.size(); ++k) {
                        t->column_sum[b].add(a[k], c[k]);
                    }
                    t->sums_host[b] = total_of(a);
                    t->sums_device[b] = total_of(c);
                } else {
                    t->blocks_pattern = false;
                    t->where += " [the number of values of block " + std::to_string(b) + "]";
                }
            }
        }
        // what else the operator holds
        const auto& hq = *hp.quadrature;
        const auto& dq = *dp.quadrature;
        bool aux = hp.sets.size() == dp.sets.size() && hq.in.size() == dq.in.size() &&
                   hq.sets.size() == dq.sets.size() && hq.private_blocks_by_law == dq.private_blocks_by_law &&
                   hp.first_rays->size() == dp.first_rays->size() && cap.host_op.source.size() == dev.op.source.size();
        if (aux) {
            aux = hp.sets[0].count == dp.sets[0].count && hp.sets[0].group == dp.sets[0].group &&
                  hp.sets[0].name == dp.sets[0].name;
            for (std::size_t i = 0; i < hq.in.size(); ++i) {
                t->measure.add(hq.in[i], dq.in[i]);
            }
            for (std::size_t s = 0; s < hq.sets.size(); ++s) {
                aux = aux && hq.sets[s].size() == dq.sets[s].size();
                for (std::size_t i = 0; aux && i < hq.sets[s].size(); ++i) {
                    t->measure.add(hq.sets[s][i].x, dq.sets[s][i].x);
                    t->measure.add(hq.sets[s][i].y, dq.sets[s][i].y);
                    t->measure.add(hq.sets[s][i].z, dq.sets[s][i].z);
                }
            }
            for (std::size_t i = 0; i < hp.first_rays->size(); ++i) {
                t->first_rays.add((*hp.first_rays)[i].x, (*dp.first_rays)[i].x);
                t->first_rays.add((*hp.first_rays)[i].y, (*dp.first_rays)[i].y);
                t->first_rays.add((*hp.first_rays)[i].z, (*dp.first_rays)[i].z);
            }
            for (std::size_t s = 0; s < cap.host_op.source.size(); ++s) {
                const SourceVector& x = cap.host_op.source[s];
                const SourceVector& y = dev.op.source[s];
                aux = aux && x.set == y.set && x.arrival_class == y.arrival_class && x.values.size() == y.values.size();
                for (std::size_t i = 0; aux && i < x.values.size(); ++i) {
                    t->sources.add(x.values[i].x, y.values[i].x);
                    t->sources.add(x.values[i].y, y.values[i].y);
                    t->sources.add(x.values[i].z, y.values[i].z);
                }
            }
        }
        const ArrivalTables& ha = *cap.host_op.arrival;
        const ArrivalTables& da = *dev.op.arrival;
        aux = aux && ha.arriving == da.arriving && ha.leaving == da.leaving && ha.in_count == da.in_count &&
              ha.sx_row == da.sx_row && ha.sx_col == da.sx_col && ha.sz_row == da.sz_row && ha.sz_col == da.sz_col &&
              ha.uniform == da.uniform && ha.leaving_of == da.leaving_of && ha.sx_val.size() == da.sx_val.size() &&
              ha.sz_val.size() == da.sz_val.size() && ha.area.size() == da.area.size() &&
              ha.albedo.size() == da.albedo.size();
        if (aux) {
            for (std::size_t k = 0; k < ha.sx_val.size(); ++k) {
                t->arrival_values.add(ha.sx_val[k], da.sx_val[k]);
            }
            for (std::size_t k = 0; k < ha.sz_val.size(); ++k) {
                t->arrival_values.add(ha.sz_val[k], da.sz_val[k]);
            }
            for (std::size_t k = 0; k < ha.area.size(); ++k) {
                t->arrival_values.add(ha.area[k], da.area[k]);
                t->arrival_values.add(ha.albedo[k].x, da.albedo[k].x);
                t->arrival_values.add(ha.albedo[k].y, da.albedo[k].y);
                t->arrival_values.add(ha.albedo[k].z, da.albedo[k].z);
            }
        }
        aux = aux && cap.host_op.stored == dev.op.stored && cap.host_op.sx == dev.op.sx &&
              cap.host_op.sz == dev.op.sz && cap.host_op.ex == dev.op.ex && cap.host_op.ez == dev.op.ez &&
              cap.host_op.matrix == dev.op.matrix;
        t->measure.add(cap.host_op.measure_gap, dev.op.measure_gap);
        t->measure.add(cap.host_op.measure_gap_mean, dev.op.measure_gap_mean);
        t->aux_equal = aux;
        if (!aux) {
            t->where += " [the arrival tables, measures, sources or counts]";
        }
        // the correction
        const CorrectionFlat h = flatten(*cap.host_corr), d = flatten(*dev.correction);
        bool pattern = h.nin == d.nin && h.nl == d.nl && h.na == d.na && h.nout == d.nout && h.stored == d.stored &&
                       h.l_fitted == d.l_fitted && h.fit_count == d.fit_count && h.fit_q == d.fit_q &&
                       h.in_stencil.size() == d.in_stencil.size() && h.l_stencil.size() == d.l_stencil.size() &&
                       h.nu_l.size() == d.nu_l.size() && h.first_rays.size() == d.first_rays.size() &&
                       h.fit_c.size() == d.fit_c.size() && h.nu_in.size() == d.nu_in.size();
        if (pattern) {
            for (std::size_t k = 0; k < h.in_stencil.size(); ++k) {
                ++t->stencils;
                const bool same = h.in_stencil[k].lo == d.in_stencil[k].lo && h.in_stencil[k].hi == d.in_stencil[k].hi;
                t->stencils_equal += same ? 1 : 0;
                pattern = pattern && same;
                t->stencil_d.add(h.in_stencil[k].d_lo, d.in_stencil[k].d_lo);
                t->stencil_d.add(h.in_stencil[k].d_hi, d.in_stencil[k].d_hi);
            }
            for (std::size_t k = 0; k < h.l_stencil.size(); ++k) {
                ++t->stencils;
                const bool same = h.l_stencil[k].lo == d.l_stencil[k].lo && h.l_stencil[k].hi == d.l_stencil[k].hi;
                t->stencils_equal += same ? 1 : 0;
                pattern = pattern && same;
                t->stencil_d.add(h.l_stencil[k].d_lo, d.l_stencil[k].d_lo);
                t->stencil_d.add(h.l_stencil[k].d_hi, d.l_stencil[k].d_hi);
            }
            for (std::size_t k = 0; k < h.in_width.size(); ++k) {
                t->width.add(h.in_width[k], d.in_width[k]);
                t->reach.add(h.in_reach[k], d.in_reach[k]);
            }
            for (std::size_t k = 0; k < h.l_width.size(); ++k) {
                t->width.add(h.l_width[k], d.l_width[k]);
                t->reach.add(h.l_reach[k], d.l_reach[k]);
            }
            for (std::size_t k = 0; k < h.nu_l.size(); ++k) {
                t->nu.add(h.nu_l[k], d.nu_l[k]);
                t->nu.add(h.nu_l_hat[k], d.nu_l_hat[k]);
            }
            for (std::size_t k = 0; k < h.nu_in.size(); ++k) {
                t->nu.add(h.nu_in[k], d.nu_in[k]);
                t->nu.add(h.nu_in_hat[k], d.nu_in_hat[k]);
            }
            for (std::size_t k = 0; k < h.first_rays.size(); ++k) {
                t->first_rays.add(h.first_rays[k], d.first_rays[k]);
            }
            for (std::size_t k = 0; k < h.fit_c.size(); ++k) {
                t->fit_values.add(h.fit_c[k], d.fit_c[k]);
            }
            t->fit_lists += static_cast<long>(h.fit_count.size());
            t->fit_lists_equal += (h.fit_q == d.fit_q) ? static_cast<long>(h.fit_count.size()) : 0;
            t->residual.add(h.residual, d.residual);
        }
        for (int q = 0; q < 4; ++q) {
            if (h.row[q] != d.row[q] || h.col[q] != d.col[q]) {
                pattern = false;
                t->where += " [the moments' entries of table " + std::to_string(q) + "]";
                continue;
            }
            for (std::size_t k = 0; k < h.mom[q].size(); ++k) {
                t->moments[q].add(h.mom[q][k], d.mom[q][k]);
            }
            // the sum of each column's moments (the five components together), host and device
            const std::size_t columns = static_cast<std::size_t>((q == 0 || q == 1) ? nin : nl);
            std::vector<Sum> sh(columns), sd(columns);
            for (std::size_t k = 0; k < h.row[q].size(); ++k) {
                for (std::size_t c = 0; c < 5; ++c) {
                    sh[static_cast<std::size_t>(h.col[q][k])].add(h.mom[q][5 * k + c]);
                    sd[static_cast<std::size_t>(d.col[q][k])].add(d.mom[q][5 * k + c]);
                }
            }
            Sum th, td;
            for (std::size_t c = 0; c < columns; ++c) {
                t->moment_sums[q].add(sh[c].s, sd[c].s);
                th.add(sh[c].s);
                td.add(sd[c].s);
            }
            t->moment_total_host[q] = th.s;
            t->moment_total_device[q] = td.s;
        }
        t->correction_pattern = pattern;
        if (!pattern) {
            t->where += " [the correction's stencils, fits or counts]";
        }
        // the neighbour table
        t->nb_entries = static_cast<long>(cap.host_nb.size());
        if (cap.host_nb.size() != dev.neighbours.size()) {
            t->neighbours_equal = false;
            t->where += " [the size of the neighbour table]";
        } else {
            for (std::size_t k = 0; k < cap.host_nb.size(); ++k) {
                const Colour& x = cap.host_nb[k];
                const Colour& y = dev.neighbours[k];
                if (!(x.x == y.x && x.y == y.y && x.z == y.z)) {
                    ++t->nb_differ;
                }
            }
            t->neighbours_equal = t->nb_differ == 0;
            if (!t->neighbours_equal) {
                t->where += " [the neighbour table]";
            }
        }
        // the locator
        t->queries = static_cast<long>(cap.queries.size());
        if (dev.found.size() != cap.host_found.size()) {
            t->locator_equal = false;
            t->where += " [the locator's answers]";
        } else {
            for (std::size_t k = 0; k < dev.found.size(); ++k) {
                if (dev.found[k] != cap.host_found[k] || (cap.host_found[k] >= 0 && dev.outs[k] != cap.host_outs[k])) {
                    ++t->queries_differ;
                }
            }
            t->locator_equal = t->queries_differ == 0;
            if (!t->locator_equal) {
                t->where += " [the locator]";
            }
        }
        // what the correction does with fluxes (its run), host's and device's
        {
            const std::uint64_t hh = run_hash(*cap.host_corr), hd = run_hash(*dev.correction);
            t->run_hash_host ^= hh;
            t->run_hash_device ^= hd;
            if (hh != hd) {
                t->tests_pass = false;
                t->test_note += " the correction's run differs";
            }
            const long bad = reference_differences(cap, *cap.host_corr) + reference_differences(cap, *dev.correction);
            if (bad != 0) {
                t->tests_pass = false;
                t->test_note += " the correction's B or fit lists differ from the tables they were made from (" +
                                std::to_string(bad) + ")";
            }
        }
        // the kind's own tests on the device's product
        const std::string bad = first_non_finite_product(dev.op);
        if (!bad.empty()) {
            t->tests_pass = false;
            t->test_note = "a number is not finite: " + bad;
        }
        try {
            check_first_rays(dp, nin);
        } catch (const std::exception& e) {
            t->tests_pass = false;
            t->test_note += std::string(" first rays: ") + e.what();
        }
        if (!(dev.op.measure_gap == dev.op.measure_gap)) {
            t->tests_pass = false;
            t->test_note += " measure gap is not a number";
        }
    }

    void print_stat(const char* what, const Stat& s) {
        std::printf("    %-34s %10ld values, bit-equal %10ld, largest absolute %.3e, relative %.3e, over 1e-4: %ld\n",
                    what, s.n, s.equal, s.max_abs, s.max_rel, s.over);
    }

    float median(std::vector<float> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    }

    int program_main(int argc, char** argv) {
        // Every kernel loaded when the device starts, as the taken-in front end does (set before the first call of
        // CUDA).
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
        bolt::numerics_from_args(argc, argv);
        setup::Arguments taken;
        if (!setup::take_arguments(argc, argv,
                                   {"SCENE [key=value ...]",
                                    1,
                                    {"n", "K", "lp", "ld", "cells", "queries", "repeat", "quiet", "maxrec", "reserve",
                                     "cross", "oneshot", "pin", "pinmin", "bench", "bounds"}},
                                   &taken)) {
            return 2;
        }
        if (taken.positional.size() != 1) {
            std::fprintf(stderr, "usage: formula_operator_gpu [--numerics=FILE] SCENE [key=value ...]\n");
            return 2;
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("formula_operator_gpu: no device: skipped\n");
            return 77;
        }
        const auto integer = [&](const char* k, long fallback) {
            const auto it = taken.keys.find(k);
            return it == taken.keys.end() ? fallback : std::stol(it->second);
        };
        const std::string name = taken.positional[0];
        const int n = static_cast<int>(integer("n", 8)), K = static_cast<int>(integer("K", 4));
        const bool quiet = integer("quiet", 0) != 0;
        const long repeat = std::max(1L, integer("repeat", 5));
        const long limit = integer("cells", 0);
        const long max_records = integer("maxrec", 24000000);
        // which host arrays are page-locked: the maker's default (none), or pin=all|none|bulk (pinmin=MB for bulk)
        const auto pin_word = taken.keys.find("pin");
        const PinMode pin_mode = pin_word == taken.keys.end() || pin_word->second == "none" ? PinMode::NONE
                                 : pin_word->second == "all"                                ? PinMode::ALL
                                                                                            : PinMode::BULK;
        const std::size_t pin_bulk = static_cast<std::size_t>(integer("pinmin", 32)) << 20;
        if (integer("bench", 0) != 0) {
            // What a page-locked block costs and gives on this card: taking it, giving it back, a plain block's first
            // touch, and the copies' rates.
            const std::size_t bytes = std::size_t{256} << 20;
            void* device = nullptr;
            cudaMalloc(&device, bytes);
            const auto lap = [&](auto&& fn) {
                const auto a = Clock::now();
                fn();
                return seconds_since(a);
            };
            void* pinned = nullptr;
            const float take = lap([&]() { cudaMallocHost(&pinned, bytes); });
            const float touch_pinned = lap([&]() { std::memset(pinned, 1, bytes); });
            void* plain = std::malloc(bytes);
            const float touch_plain = lap([&]() { std::memset(plain, 1, bytes); });
            const float up_pinned = lap([&]() { cudaMemcpy(device, pinned, bytes, cudaMemcpyHostToDevice); });
            const float down_pinned = lap([&]() { cudaMemcpy(pinned, device, bytes, cudaMemcpyDeviceToHost); });
            const float up_plain = lap([&]() { cudaMemcpy(device, plain, bytes, cudaMemcpyHostToDevice); });
            const float down_plain = lap([&]() { cudaMemcpy(plain, device, bytes, cudaMemcpyDeviceToHost); });
            const float give = lap([&]() { cudaFreeHost(pinned); });
            const float free_plain = lap([&]() { std::free(plain); });
            const float mb = 256.0f;
            std::printf(
                "BENCH 256 MB: page-locked taken %.3f s (%.0f MB/s), first touch %.3f s, given back %.3f s (%.0f "
                "MB/s); plain first touch %.3f s, freed %.3f s; "
                "up from page-locked %.0f MB/s, down to it %.0f MB/s; up from plain %.0f MB/s, down to it %.0f MB/s\n",
                take, mb / take, touch_pinned, give, mb / give, touch_plain, free_plain, mb / up_pinned,
                mb / down_pinned, mb / up_plain, mb / down_plain);
            cudaFree(device);
            return 0;
        }

        // S0 to S7 on the host as the frame does.
        auto t0 = Clock::now();
        Scene loaded = load_scene(name, 480, 270);
        const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(std::move(loaded));
        KindChoice kind;
        kind.formula = true;
        kind.lattice.l_p = static_cast<int>(integer("lp", 1));
        kind.lattice.l_d = static_cast<int>(integer("ld", 1));
        kind.lattice.order = 2;
        UnifiedScene unified = unified_scene(scene, n, K, {}, kind);
        const float seconds_cells = seconds_since(t0);
        t0 = Clock::now();
        AssembledScene assembled = assemble(unified.cells, 8, 8, 0.5f, false);
        const float seconds_assemble = seconds_since(t0);
        std::vector<std::size_t> index;
        for (std::size_t u = 0; u < unified.cells.size() && u < assembled.cell_entries.size(); ++u) {
            if (unified.cells[u].callbacks.express && unified.cells[u].geometry.has_region()) {
                index.push_back(u);
            }
        }
        if (limit > 0 && static_cast<long>(index.size()) > limit) {
            index.resize(static_cast<std::size_t>(limit));
        }
        const std::size_t cells = index.size();
        std::printf("scene %s: %zu regions, %zu triangles, %zu formula cells (cells and assembly on the host %.2f s + "
                    "%.2f s)\n",
                    name.c_str(), scene->regions.size(), scene->triangles.size(), cells, seconds_cells,
                    seconds_assemble);
        const auto cell_name = [&](std::size_t i) {
            const std::size_t u = index[i];
            return u < scene->regions.size() ? scene->regions[u].name : std::string("cell ") + std::to_string(u);
        };

        // The host's S8 for every cell (the patches, tau, the operator, the correction), the tables taken at the end of
        // each correction.
        std::vector<Capture> captured(cells);
        TapState ts;
        ts.queries = static_cast<int>(integer("queries", 2000));
        set_correction_tap(&tap, &ts);
        float seconds_express = 0.0;
        for (std::size_t i = 0; i < cells; ++i) {
            captured[i].name = cell_name(i);
            ts.current = &captured[i];
            t0 = Clock::now();
            const FieldPart part = unified.cells[index[i]].callbacks.express(assembled.cell_entries[index[i]]);
            captured[i].s_express = seconds_since(t0);
            seconds_express += captured[i].s_express;
            (void)part;
            if (ts.current != nullptr) {
                std::fprintf(stderr, "formula_operator_gpu: cell %s made no correction (order 0?)\n",
                             captured[i].name.c_str());
                return 1;
            }
        }
        set_correction_tap(nullptr, nullptr);
        std::printf("host S8 of all the cells, one after another with 24 threads inside: %.2f s\n", seconds_express);

        // Both entries: the first call of each with the locator's queries (compared), then timed calls without.
        std::vector<HostCell> with_queries(cells), plain(cells);
        for (std::size_t i = 0; i < cells; ++i) {
            with_queries[i] = {captured[i].tau.get(), captured[i].patches.get(), &captured[i].entries,
                               &captured[i].geometry, &captured[i].queries};
            plain[i] = {captured[i].tau.get(), captured[i].patches.get(), &captured[i].entries, &captured[i].geometry,
                        nullptr};
        }
        const bool reserve_first = integer("reserve", 1) != 0;
        struct EntryRun {
            std::vector<CellProduct> first;
            DeviceReport first_report, last, reserve_report;
            std::vector<float> walls;
            float first_wall = 0.0f, reserve_wall = 0.0f, after_release_wall = 0.0f;
            bool reserved = false;
            DeviceHeld held_before, held_after;
        };
        const auto run_entry = [&](bool device_fed) {
            EntryRun er;
            std::unique_ptr<EmulatedTau> emulated;
            if (device_fed) {
                emulated = std::make_unique<EmulatedTau>(plain);
            }
            OperatorMaker maker(max_records, pin_mode, pin_bulk);
            const auto call = [&](const std::vector<HostCell>& in, DeviceReport* rep) {
                return device_fed ? maker.make_from_device(in, emulated->product(), rep)
                                  : maker.make_from_host(in, rep);
            };
            auto t1 = Clock::now();
            if (reserve_first) {
                // the room, as a frame takes it beside the scene's loading: from the cells' counts (host-fed: tau's
                // columns counted; device-fed: tau's tables bounded by the counts of its product)
                TauBounds bounds;
                if (device_fed) {
                    bounds = {emulated->product().nslots, emulated->product().nstates, emulated->product().nlaw};
                }
                const Room room = maker.room_for(plain, !device_fed, device_fed ? &bounds : nullptr);
                maker.reserve(room, !device_fed, &er.reserve_report);
                er.reserve_wall = seconds_since(t1);
                er.reserved = true;
            }
            t1 = Clock::now();
            er.first = call(with_queries, &er.first_report);
            er.first_wall = seconds_since(t1);
            for (long r = 0; r < repeat; ++r) {
                DeviceReport rep;
                t1 = Clock::now();
                const std::vector<CellProduct> again = call(plain, &rep);
                er.walls.push_back(seconds_since(t1));
                er.last = rep;
            }
            er.held_before = maker.held();
            maker.release();
            er.held_after = maker.held();
            DeviceReport rep;
            t1 = Clock::now();
            const std::vector<CellProduct> after_release = call(plain, &rep);
            er.after_release_wall = seconds_since(t1);
            return er;
        };
        if (integer("oneshot", 0) != 0) {
            // The frame's way: ONE call in the process, the room reserved early on a thread of its own from tau's
            // bounds while tau works (here the stand-in for tau's arrays is built meanwhile on the main thread), the
            // call device-fed. Nothing else is run, so everything is cold, as in a frame.
            OperatorMaker maker(max_records, pin_mode, pin_bulk);
            TauBounds bounds;
            for (const Capture& c : captured) {
                for (const Column& col : c.tau->in_columns) {
                    bounds.nslots += static_cast<long>(col.arrive.size() + col.out.size());
                }
                for (const Column& col : c.tau->leave_columns) {
                    bounds.nslots += static_cast<long>(col.arrive.size() + col.out.size());
                }
                bounds.nstates += c.nl;
                for (const auto& m : c.tau->matrix_x) {
                    bounds.nlaw += static_cast<long>(m.size());
                }
                for (const auto& m : c.tau->matrix_z) {
                    bounds.nlaw += static_cast<long>(m.size());
                }
            }
            const Room room = maker.room_for(plain, false, integer("bounds", 0) != 0 ? &bounds : nullptr);
            DeviceReport reserved;
            float reserve_s = 0.0f;
            const auto t_start = Clock::now();
            std::thread reserving([&]() {
                const auto t = Clock::now();
                maker.reserve(room, false, &reserved);
                reserve_s = seconds_since(t);
            });
            const auto emulated = std::make_unique<EmulatedTau>(plain);
            const float built_s = seconds_since(t_start);
            reserving.join();
            const float joined_s = seconds_since(t_start);
            DeviceReport rep;
            const auto t_call = Clock::now();
            const std::vector<CellProduct> made = maker.make_from_device(plain, emulated->product(), &rep);
            const float call_s = seconds_since(t_call);
            float kernel_ms = 0.0f;
            for (const KernelStat& k : rep.kernels) {
                kernel_ms += k.ms;
            }
            const DeviceTimes& t = rep.times;
            std::printf("ONESHOT %s: the stand-in for tau built on the main thread %.3f s while the room was taken on "
                        "the other in %.3f s (context %.3f, "
                        "page-locked %.3f, device blocks %.3f); joined after %.3f s (waited %.3f s)\n",
                        name.c_str(), built_s, reserve_s, reserved.times.context, reserved.times.pinned_alloc,
                        reserved.times.device_alloc, joined_s, joined_s - built_s);
            std::printf("ONESHOT %s: the one call %.3f s: page-locked taken %.3f, device blocks taken %.3f, the host's "
                        "tables into the arrays %.3f, up and "
                        "wait %.3f, tau's tables %.3f, kernels %.3f, layout %.3f, wait for pieces %.3f, unpack %.3f "
                        "(thread-seconds: blocks %.3f, correction %.3f, locator %.3f); "
                        "room reserved %.1f MB, peak of "
                        "the call %.1f MB (%zu cells)\n",
                        name.c_str(), call_s, t.pinned_alloc, t.device_alloc, t.pack, t.upload, t.converter,
                        kernel_ms / 1000.0f, t.layout, t.download_wait, t.unpack, t.unpack_blocks, t.unpack_correction,
                        t.unpack_locator, static_cast<float>(maker.held().pool_reserved) / 1048576.0f,
                        static_cast<float>(rep.peak_bytes) / 1048576.0f, made.size());
            const DeviceCounts& dc = rep.counts;
            const float mb = 1.0f / 1048576.0f;
            std::printf("ONESHOT %s: the product down %.0f MB: blocks %.0f, moments %.0f, neighbour table %.0f, "
                        "locator %.1f, correction %.0f, rest %.0f; the layout "
                        "phase %.0f MB more (a device-fed call); held now: page-locked %.0f MB, plain %.0f MB\n",
                        name.c_str(),
                        static_cast<float>(dc.down_blocks + dc.down_moments + dc.down_neighbours + dc.down_locator +
                                           dc.down_correction + dc.down_rest) *
                            mb,
                        static_cast<float>(dc.down_blocks) * mb, static_cast<float>(dc.down_moments) * mb,
                        static_cast<float>(dc.down_neighbours) * mb, static_cast<float>(dc.down_locator) * mb,
                        static_cast<float>(dc.down_correction) * mb, static_cast<float>(dc.down_rest) * mb,
                        static_cast<float>(dc.down_layout) * mb, static_cast<float>(maker.held().pinned) * mb,
                        static_cast<float>(maker.held().plain) * mb);
            const auto t_give = Clock::now();
            maker.release();
            const float give_s = seconds_since(t_give);
            // what the process's wall sees: the call waits for the room only where it is not ready; the give-back runs
            // on a thread beside the read
            std::printf("ONESHOT %s: SUM variant %s: room on its thread %.3f s (waited %.3f s), the call %.3f s, given "
                        "back %.3f s (on a thread, not waited): "
                        "wall seen %.3f s, thread seconds %.3f s\n",
                        name.c_str(), pin_mode == PinMode::NONE ? "none" : (pin_mode == PinMode::ALL ? "all" : "bulk"),
                        reserve_s, joined_s - built_s, call_s, give_s, (joined_s - built_s) + call_s,
                        reserve_s + give_s);
            return 0;
        }
        if (integer("cross", 0) != 0) {
            // The frame's sequence for a host-fed call: the room reserved for the device-fed layout, from the cells and
            // no bounds, on a thread of its own, then the host-fed call.
            OperatorMaker maker(max_records, pin_mode, pin_bulk);
            const Room room = maker.room_for(plain, false, nullptr);
            DeviceReport reserved;
            std::thread reserving([&]() { maker.reserve(room, false, &reserved); });
            reserving.join();
            std::printf("CROSS: the room reserved for the device-fed layout from the cells alone: %.1f MB page-locked "
                        "held, narr %ld nst %ld ncol %ld\n",
                        static_cast<float>(maker.held().pinned) / 1048576.0f, room.narr, room.nst, room.ncol);
            try {
                DeviceReport rep;
                const std::vector<CellProduct> made = maker.make_from_host(with_queries, &rep);
                std::printf("CROSS: the host-fed call after it passed (%zu cells), page-locked held %.1f MB\n",
                            made.size(), static_cast<float>(maker.held().pinned) / 1048576.0f);
            } catch (const std::exception& e) {
                std::printf("CROSS: the host-fed call after it stopped: %s; page-locked held %.1f MB\n", e.what(),
                            static_cast<float>(maker.held().pinned) / 1048576.0f);
                return 1;
            }
            return 0;
        }
        EntryRun entry_host = run_entry(false);
        EntryRun entry_device = run_entry(true);
        long total_in = 0;
        for (const Capture& c : captured) {
            total_in += c.nin;
        }

        struct Verdict {
            bool equal = false;
            long cells_equal = 0, pattern_equal = 0;
            bool tests_pass = true;
        };
        const auto compare_entry = [&](const char* label, const std::vector<CellProduct>& products,
                                       const DeviceReport& first_report) {
            std::printf("=== ENTRY %s ===\n", label);
            CellTally all;
            long cells_equal = 0, pattern_equal = 0;
            long total_in_here = 0, total_leaving = 0, total_values = 0, total_moments = 0, total_patches = 0;
            std::vector<CellTally> tallies(cells);
            for (std::size_t i = 0; i < cells; ++i) {
                CellTally& t = tallies[i];
                compare_cell(captured[i], products[i], &t);
                const bool eq = t.equal();
                const bool close = t.values[0].over + t.values[1].over + t.values[2].over + t.values[3].over +
                                       t.moments[0].over + t.moments[1].over + t.moments[2].over + t.moments[3].over +
                                       t.first_rays.over + t.measure.over + t.arrival_values.over + t.width.over +
                                       t.reach.over + t.nu.over + t.fit_values.over + t.residual.over +
                                       t.stencil_d.over + t.sources.over ==
                                   0;
                cells_equal += eq && close ? 1 : 0;
                pattern_equal +=
                    t.blocks_pattern && t.blocks_kinds && t.correction_pattern && t.neighbours_equal && t.locator_equal
                        ? 1
                        : 0;
                total_in_here += captured[i].nin;
                total_leaving += captured[i].nl;
                total_patches += captured[i].npatch;
                for (int b = 0; b < 4; ++b) {
                    total_values += static_cast<long>(t.values[b].n / 3);
                    total_moments += t.moments[b].n / 5;
                    all.values[b].merge(t.values[b]);
                    all.column_sum[b].merge(t.column_sum[b]);
                    all.moments[b].merge(t.moments[b]);
                    all.moment_sums[b].merge(t.moment_sums[b]);
                    all.sums_host[b] += t.sums_host[b];
                    all.sums_device[b] += t.sums_device[b];
                    all.moment_total_host[b] += t.moment_total_host[b];
                    all.moment_total_device[b] += t.moment_total_device[b];
                    all.rows_cols_differ[b] += t.rows_cols_differ[b];
                    all.group_begin_differ[b] += t.group_begin_differ[b];
                }
                all.first_rays.merge(t.first_rays);
                all.measure.merge(t.measure);
                all.sources.merge(t.sources);
                all.arrival_values.merge(t.arrival_values);
                all.width.merge(t.width);
                all.reach.merge(t.reach);
                all.nu.merge(t.nu);
                all.stencil_d.merge(t.stencil_d);
                all.fit_values.merge(t.fit_values);
                all.residual.merge(t.residual);
                all.stencils += t.stencils;
                all.stencils_equal += t.stencils_equal;
                all.fit_lists += t.fit_lists;
                all.fit_lists_equal += t.fit_lists_equal;
                all.nb_entries += t.nb_entries;
                all.nb_differ += t.nb_differ;
                all.queries += t.queries;
                all.queries_differ += t.queries_differ;
                all.block_count_host += t.block_count_host;
                all.block_count_device += t.block_count_device;
                all.tests_pass = all.tests_pass && t.tests_pass;
                all.run_hash_host ^= t.run_hash_host;
                all.run_hash_device ^= t.run_hash_device;
                all.blocks_pattern = all.blocks_pattern && t.blocks_pattern;
                all.correction_pattern = all.correction_pattern && t.correction_pattern;
                if (!quiet || !eq) {
                    std::printf(
                        "  %-22s in %7d leaving %7d patches %6d | blocks %ld/%ld %s patterns %s | stored %ld | values "
                        "<=%.1e rel | moments %s | neighbours %s | "
                        "locator %s (%ld queries) | tests %s%s%s | host operator %.4f correction %.4f neighbours %.4f "
                        "locator %.4f s\n",
                        captured[i].name.c_str(), captured[i].nin, captured[i].nl, captured[i].npatch,
                        t.block_count_host, t.block_count_device, t.blocks_kinds ? "same kinds" : "KINDS DIFFER",
                        t.blocks_pattern ? "EQUAL" : "DIFFERENT", captured[i].host_op.stored,
                        std::max({t.values[0].max_rel, t.values[1].max_rel, t.values[2].max_rel, t.values[3].max_rel}),
                        t.correction_pattern ? "EQUAL" : "DIFFERENT", t.neighbours_equal ? "EQUAL" : "DIFFERENT",
                        t.locator_equal ? "EQUAL" : "DIFFERENT", t.queries, t.tests_pass ? "pass" : "FAIL",
                        t.where.c_str(), t.test_note.c_str(), captured[i].s_operator, captured[i].s_correction,
                        captured[i].s_neighbours, captured[i].s_locator);
                }
            }
            static const char* const block_names[4] = {"in -> out (E_x)", "in -> private (B S_x)",
                                                       "private -> private (B S_z)", "private -> out (E_z)"};
            static const char* const table_names[4] = {"S_x", "E_x", "S_z", "E_z"};
            std::printf("RUNHASH %s %016llx host, %016llx device (what Correction::run gives for fluxes made from the "
                        "measures)\n",
                        name.c_str(), static_cast<unsigned long long>(all.run_hash_host),
                        static_cast<unsigned long long>(all.run_hash_device));
            std::printf(
                "IN ALL: %zu cells, %ld in-entries, %ld leaving states, %ld patches, %ld stored values, %ld moment "
                "entries\n",
                cells, total_in_here, total_leaving, total_patches, total_values, total_moments);
            std::printf(
                "  blocks: %ld on the host, %ld on the device; patterns (rows, columns, group starts) differ in "
                "%ld %ld %ld %ld of the four kinds' cells; "
                "regrouped by the host's stable sort: %ld\n",
                all.block_count_host, all.block_count_device, all.rows_cols_differ[0] + all.group_begin_differ[0],
                all.rows_cols_differ[1] + all.group_begin_differ[1],
                all.rows_cols_differ[2] + all.group_begin_differ[2],
                all.rows_cols_differ[3] + all.group_begin_differ[3], first_report.regrouped);
            for (int b = 0; b < 4; ++b) {
                std::printf("  block %s:\n", block_names[b]);
                print_stat("stored values", all.values[b]);
                print_stat("sums of the columns", all.column_sum[b]);
                std::printf("    sum of all the columns: host %.9g device %.9g\n", all.sums_host[b],
                            all.sums_device[b]);
            }
            print_stat("first rays R", all.first_rays);
            print_stat("declared measure", all.measure);
            print_stat("emitters' sources", all.sources);
            print_stat("arrival tables (S_x, S_z, areas, albedo)", all.arrival_values);
            std::printf(
                "  correction: stencils %ld, equal in lo and hi %ld; fit lists %ld, equal %ld; neighbour table %ld "
                "entries, differ %ld; locator %ld queries, "
                "differ %ld\n",
                all.stencils, all.stencils_equal, all.fit_lists, all.fit_lists_equal, all.nb_entries, all.nb_differ,
                all.queries, all.queries_differ);
            print_stat("stencils' spacings", all.stencil_d);
            print_stat("widths", all.width);
            print_stat("reaches", all.reach);
            print_stat("measures nu and nu_hat", all.nu);
            print_stat("fit coefficients and offsets", all.fit_values);
            print_stat("residual of the first moments", all.residual);
            for (int q = 0; q < 4; ++q) {
                std::printf("  moments of %s:\n", table_names[q]);
                print_stat("values", all.moments[q]);
                print_stat("sums of the columns", all.moment_sums[q]);
                std::printf("    sum of all the columns: host %.9g device %.9g\n", all.moment_total_host[q],
                            all.moment_total_device[q]);
            }

            Verdict v;
            v.cells_equal = cells_equal;
            v.pattern_equal = pattern_equal;
            v.tests_pass = all.tests_pass;
            v.equal = cells_equal == static_cast<long>(cells) && all.tests_pass;
            std::printf("RESULT %s %s %s: %zu cells, %ld equal in every element and within 1e-4 in value, %ld equal in "
                        "pattern, tests %s\n",
                        name.c_str(), label, v.equal ? "EQUAL" : "DIFFERENT", cells, cells_equal, pattern_equal,
                        all.tests_pass ? "pass" : "FAIL");
            return v;
        };

        const Verdict verdict_host = compare_entry("host-fed", entry_host.first, entry_host.first_report);
        const Verdict verdict_device =
            compare_entry("device-fed (tau's layout, emulated)", entry_device.first, entry_device.first_report);

        // The times.
        float host_serial = 0.0, host_operator = 0.0, host_correction = 0.0, host_neighbours = 0.0, host_locator = 0.0,
              host_max = 0.0;
        for (const Capture& c : captured) {
            host_operator += c.s_operator;
            host_correction += c.s_correction;
            host_neighbours += c.s_neighbours;
            host_locator += c.s_locator;
            host_max = std::max(host_max, c.s_operator + c.s_correction + c.s_neighbours + c.s_locator);
        }
        host_serial = host_operator + host_correction + host_neighbours + host_locator;
        float host_parallel = 0.0;
        {
            long sink = 0;
            const long threads = std::max(1, omp_get_max_threads());
            std::vector<std::size_t> large, small;
            for (std::size_t i = 0; i < cells; ++i) {
                (static_cast<long>(captured[i].nin) * threads > total_in ? large : small).push_back(i);
            }
            const auto run_host = [&](std::size_t i) {
                const Capture& c = captured[i];
                const Operator op = form_operator(*c.tau, *c.patches, c.entries);
                const Correction corr(*c.tau, *c.patches, c.entries, c.geometry);
                std::vector<Colour> nb;
                c.patches->neighbour_table(&nb);
                const EntryLocator loc(c.geometry, c.entries);
                (void)loc;
                (void)corr;
                return static_cast<long>(op.stored) + static_cast<long>(nb.size());
            };
            t0 = Clock::now();
            for (const std::size_t i : large) {
                sink += run_host(i);
            }
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : sink)
            for (long k = 0; k < static_cast<long>(small.size()); ++k) {
                sink += run_host(small[static_cast<std::size_t>(k)]);
            }
            host_parallel = seconds_since(t0);
            (void)sink;
        }
        std::printf("TIMES (seconds): host, the four parts of the stage in one thread a cell, summed over the cells: "
                    "operator %.3f, correction %.3f, neighbour table "
                    "%.3f, locator %.3f = %.3f; the longest cell %.3f; the cells as prepare_operators schedules them "
                    "(large ones one after another, the rest "
                    "in parallel, %d threads): %.3f\n",
                    host_operator, host_correction, host_neighbours, host_locator, host_serial, host_max,
                    omp_get_max_threads(), host_parallel);
        const auto print_times = [&](const char* label, const EntryRun& er) {
            float kernel_ms = 0.0;
            for (const KernelStat& k : er.last.kernels) {
                kernel_ms += k.ms;
            }
            std::printf("  %s: whole call, median of %ld %.3f s (calls:", label, repeat, median(er.walls));
            for (const float w : er.walls) {
                std::printf(" %.3f", w);
            }
            std::printf("); the first call (with the %d queries a cell) %.3f s%s\n", ts.queries, er.first_wall,
                        er.reserved ? ", after the room was reserved" : ", nothing reserved");
            {
                float first_kernels = 0.0f;
                for (const KernelStat& k : er.first_report.kernels) {
                    first_kernels += k.ms;
                }
                const DeviceTimes& t = er.first_report.times;
                std::printf(
                    "    the first call split (s): the card's context started inside it %.3f, page-locked blocks taken "
                    "%.3f, device blocks taken %.3f, the host's tables into the arrays %.3f, up and wait %.3f, tau's "
                    "tables %.3f, kernels %.3f (events; the first launch of each kernel and its module included; "
                    "the last call's %.3f), layout %.3f, wait for pieces %.3f, unpack %.3f\n",
                    t.context, t.pinned_alloc, t.device_alloc, t.pack, t.upload, t.converter, first_kernels / 1000.0f,
                    kernel_ms / 1000.0f, t.layout, t.download_wait, t.unpack);
                if (er.reserved) {
                    const DeviceTimes& rt = er.reserve_report.times;
                    std::printf(
                        "    the room, taken beside the scene's loading: %.3f s (context %.3f, page-locked %.3f, "
                        "device blocks %.3f)\n",
                        er.reserve_wall, rt.context, rt.pinned_alloc, rt.device_alloc);
                }
                std::printf("    held by the maker (MB): pool reserved %.1f (the most it reserved %.1f), page-locked "
                            "%.1f; after release(): pool %.1f, page-locked %.1f; the next call after release() %.3f s; "
                            "peak of the stage's device blocks in a call %.1f MB; record chunks %d\n",
                            static_cast<float>(er.held_before.pool_reserved) / 1048576.0f,
                            static_cast<float>(er.held_before.pool_high) / 1048576.0f,
                            static_cast<float>(er.held_before.pinned) / 1048576.0f,
                            static_cast<float>(er.held_after.pool_reserved) / 1048576.0f,
                            static_cast<float>(er.held_after.pinned) / 1048576.0f, er.after_release_wall,
                            static_cast<float>(er.last.peak_bytes) / 1048576.0f, er.last.counts.record_chunks);
            }
            std::printf("    the last call: the host's tables into the page-locked arrays (counts and fill, parallel) "
                        "%.3f s, up and wait %.3f s, tau's tables on the device %.3f s, kernels %.3f s (the card's "
                        "events), layout down %.3f s, product down (the wait for a piece) %.3f s, unpack into the "
                        "host's containers (parallel, overlapped with the next piece) %.3f s; batches %d, records "
                        "%ld, segments %ld, peak device memory %.1f MB, regrouped %ld\n",
                        er.last.times.pack, er.last.times.upload, er.last.times.converter, kernel_ms / 1000.0,
                        er.last.times.layout, er.last.times.download_wait, er.last.times.unpack, er.last.chunks,
                        er.last.records, er.last.segments, static_cast<float>(er.last.peak_bytes) / 1048576.0f,
                        er.last.regrouped);
            std::printf("    kernels of the last call:\n");
            for (const KernelStat& k : er.last.kernels) {
                std::printf("      %-46s launches %3d  %9.3f ms\n", k.name.c_str(), k.launches, k.ms);
            }
        };
        print_times("host-fed", entry_host);
        print_times("device-fed (tau's arrays emulated, the upload of them is not in the call)", entry_device);
        const bool equal = verdict_host.equal && verdict_device.equal;
        std::printf("RESULT %s %s: both entries, %zu cells\n", name.c_str(), equal ? "EQUAL" : "DIFFERENT", cells);
        return equal ? 0 : 1;
    }

}  // namespace

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
