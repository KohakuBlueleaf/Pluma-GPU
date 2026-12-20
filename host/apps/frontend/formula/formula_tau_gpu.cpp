// Tau (formula_tau.cpp, S8b) of the formula kind's cells made by the host and
// by the device, cell by cell, compared in every field of its product, and
// timed (docs: formula-tau-1). The scene is cut into cells and assembled on the
// host as the frame does (S0 to S7); then for every formula cell the host's
// `detail::compute_tau` and, for all cells in one batch, the device's
// `tau::compute_tau_device`. Usage: formula_tau_gpu [--numerics=FILE] SCENE
// [key=value ...]   keys: n K lp ld (the cells' counts), cells (a limit),
// repeat (the device's timed calls), quiet. Exit 0 when the counts are equal in
// every cell and the kind's hard tests pass on the device's product, 1 when
// not, 77 when no device is present, 3 when the device refuses the content by
// name.
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/formula/formula_cell.hpp"
#include "bolt/frontend/triangles/blocked.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/frontend/triangles/triangle_region.hpp"
#include "bolt/geometry/slice.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "src/front/cells/formula/tau/tau_device.hpp"
#include "src/front/cells/formula/tau/tau_finite.hpp"
#ifdef TAU_HANDOVER_CHECK
#include "src/front/cells/formula/operator/operator_device.hpp"
#endif
#include "formula_tau.hpp"

#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;
using namespace bolt::detail;

#ifdef TAU_HANDOVER_CHECK
namespace {

    using bolt::detail::op_device::CellProduct;
    using bolt::detail::op_device::CorrectionFlat;

    template <class T, class A> bool bits_equal(const std::vector<T, A>& a, const std::vector<T, A>& b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }
    bool bits_equal(float a, float b) {
        return std::memcmp(&a, &b, sizeof(float)) == 0;
    }

    // The two products of one cell (the operator stage fed by the host's `Tau` and by tau's device arrays), bit for
    // bit. Returns what differs, or "".
    std::string products_differ(const CellProduct& x, const CellProduct& y) {
        std::string where;
        const auto note = [&](const char* what, bool equal) {
            if (!equal) {
                where += std::string(" [") + what + "]";
            }
        };
        const FieldPart& hp = x.op.part;
        const FieldPart& dp = y.op.part;
        bool blocks = hp.blocks.size() == dp.blocks.size();
        for (std::size_t b = 0; blocks && b < hp.blocks.size(); ++b) {
            const Block& p = hp.blocks[b];
            const Block& q = dp.blocks[b];
            blocks = blocks && p.from == q.from && p.to == q.to && p.arrival == q.arrival && p.format() == q.format();
            if (blocks) {
                const SparseBlock& s = std::get<SparseBlock>(p.payload);
                const SparseBlock& d = std::get<SparseBlock>(q.payload);
                blocks = blocks && s.rows == d.rows && s.cols == d.cols && s.group_begin == d.group_begin &&
                         bits_equal(s.vals, d.vals);
            }
        }
        note("the blocks", blocks);
        bool aux = hp.sets.size() == dp.sets.size() && hp.quadrature->in.size() == dp.quadrature->in.size() &&
                   hp.quadrature->sets.size() == dp.quadrature->sets.size() &&
                   hp.quadrature->private_blocks_by_law == dp.quadrature->private_blocks_by_law;
        if (aux) {
            aux = hp.sets[0].count == dp.sets[0].count && hp.sets[0].group == dp.sets[0].group &&
                  hp.sets[0].name == dp.sets[0].name && bits_equal(hp.quadrature->in, dp.quadrature->in);
            for (std::size_t s = 0; aux && s < hp.quadrature->sets.size(); ++s) {
                aux = bits_equal(hp.quadrature->sets[s], dp.quadrature->sets[s]);
            }
        }
        note("the quadrature", aux);
        note("the first rays", bits_equal(*hp.first_rays, *dp.first_rays));
        bool sources = x.op.source.size() == y.op.source.size();
        for (std::size_t s = 0; sources && s < x.op.source.size(); ++s) {
            sources = x.op.source[s].set == y.op.source[s].set &&
                      x.op.source[s].arrival_class == y.op.source[s].arrival_class &&
                      bits_equal(x.op.source[s].values, y.op.source[s].values);
        }
        note("the sources", sources);
        const ArrivalTables& ha = *x.op.arrival;
        const ArrivalTables& da = *y.op.arrival;
        note("the arrival tables",
             ha.arriving == da.arriving && ha.leaving == da.leaving && ha.in_count == da.in_count &&
                 ha.sx_row == da.sx_row && ha.sx_col == da.sx_col && ha.sz_row == da.sz_row && ha.sz_col == da.sz_col &&
                 ha.uniform == da.uniform && ha.leaving_of == da.leaving_of && bits_equal(ha.sx_val, da.sx_val) &&
                 bits_equal(ha.sz_val, da.sz_val) && bits_equal(ha.area, da.area) && bits_equal(ha.albedo, da.albedo));
        note("the counts", x.op.stored == y.op.stored && x.op.sx == y.op.sx && x.op.sz == y.op.sz &&
                               x.op.ex == y.op.ex && x.op.ez == y.op.ez && x.op.matrix == y.op.matrix);
        note("the measures",
             bits_equal(static_cast<float>(x.op.measure_gap), static_cast<float>(y.op.measure_gap)) &&
                 bits_equal(static_cast<float>(x.op.measure_gap_mean), static_cast<float>(y.op.measure_gap_mean)));
        const CorrectionFlat h = bolt::detail::op_device::flatten(*x.correction),
                             d = bolt::detail::op_device::flatten(*y.correction);
        bool corr = h.nin == d.nin && h.nl == d.nl && h.na == d.na && h.nout == d.nout && h.stored == d.stored &&
                    bits_equal(h.residual, d.residual) && bits_equal(h.nu_in, d.nu_in) &&
                    bits_equal(h.nu_in_hat, d.nu_in_hat) && bits_equal(h.nu_l, d.nu_l) &&
                    bits_equal(h.nu_l_hat, d.nu_l_hat) && bits_equal(h.first_rays, d.first_rays) &&
                    bits_equal(h.in_stencil, d.in_stencil) && bits_equal(h.l_stencil, d.l_stencil) &&
                    bits_equal(h.in_width, d.in_width) && bits_equal(h.in_reach, d.in_reach) &&
                    bits_equal(h.l_width, d.l_width) && bits_equal(h.l_reach, d.l_reach) && h.l_fitted == d.l_fitted &&
                    h.fit_count == d.fit_count && h.fit_q == d.fit_q && bits_equal(h.fit_c, d.fit_c);
        for (int q = 0; q < 4; ++q) {
            corr = corr && h.row[q] == d.row[q] && h.col[q] == d.col[q] && bits_equal(h.mom[q], d.mom[q]);
        }
        note("the correction", corr);
        note("the neighbour table", bits_equal(x.neighbours, y.neighbours));
        return where;
    }

} // namespace
#endif

namespace {

    using Clock = std::chrono::steady_clock;

    float seconds_since(Clock::time_point t) {
        return std::chrono::duration<float>(Clock::now() - t).count();
    }

    // The difference of two numbers: the largest absolute and relative (to the
    // larger magnitude, 0 of 0 and 0) and how many are above 1e-4 relative.
    struct Diff {
        long n = 0, over = 0;
        float abs = 0.0f, rel = 0.0f;
        std::string where;
        void add(float a, float b, const std::string& at) {
            ++n;
            const float d = std::fabs(a - b);
            const float m = std::max(std::fabs(a), std::fabs(b));
            const float r = (d == 0.0f || (std::isnan(a) && std::isnan(b))) ? 0.0f : (m > 0.0f ? d / m : 0.0f);
            if (std::isnan(a) != std::isnan(b)) {
                over += 1;
                rel = std::max(rel, 1.0f);
                where = at;
                return;
            }
            if (std::isnan(a) && std::isnan(b)) {
                return;
            }
            abs = std::max(abs, d);
            if (r > rel) {
                rel = r;
                where = at;
            }
            over += r > 1e-4f ? 1 : 0;
        }
        void merge(const Diff& o) {
            n += o.n;
            over += o.over;
            abs = std::max(abs, o.abs);
            if (o.rel > rel) {
                rel = o.rel;
                where = o.where;
            }
        }
    };

    struct Groups {
        Diff taus, moments, column_scalars, matrix, arrived, accounts, scalars;
        void merge(const Groups& o) {
            taus.merge(o.taus);
            moments.merge(o.moments);
            column_scalars.merge(o.column_scalars);
            matrix.merge(o.matrix);
            arrived.merge(o.arrived);
            accounts.merge(o.accounts);
            scalars.merge(o.scalars);
        }
        float worst() const {
            return std::max(
                {taus.rel, moments.rel, column_scalars.rel, matrix.rel, arrived.rel, accounts.rel, scalars.rel});
        }
        long over() const {
            return taus.over + moments.over + column_scalars.over + matrix.over + arrived.over + accounts.over +
                   scalars.over;
        }
    };

    // The counts of one cell, host and device, and whether each is equal.
    struct Counts {
        long lines = 0, probes = 0, crossings = 0, segments = 0, unplaced = 0, arrivals = 0, law_lost = 0,
             law_draws = 0, own_plane_hits = 0, matter_ends = 0, open_ends = 0, sweeps = 0, stop = 0, components = 0,
             components_raw = 0, components_unequal = 0, unscaled_entries = 0, unscaled_states = 0, unreached = 0,
             nonzeros = 0, matrix_nonzeros = 0, lobe_keys = 0, shape = 0, narrow_lobes = 0, narrow_arrivals = 0;
        bool operator==(const Counts& o) const {
            return lines == o.lines && probes == o.probes && crossings == o.crossings && segments == o.segments &&
                   unplaced == o.unplaced && arrivals == o.arrivals && law_lost == o.law_lost &&
                   law_draws == o.law_draws && own_plane_hits == o.own_plane_hits && matter_ends == o.matter_ends &&
                   open_ends == o.open_ends && sweeps == o.sweeps && stop == o.stop && components == o.components &&
                   components_raw == o.components_raw && components_unequal == o.components_unequal &&
                   unscaled_entries == o.unscaled_entries && unscaled_states == o.unscaled_states &&
                   unreached == o.unreached && nonzeros == o.nonzeros && matrix_nonzeros == o.matrix_nonzeros &&
                   lobe_keys == o.lobe_keys && shape == o.shape && narrow_lobes == o.narrow_lobes &&
                   narrow_arrivals == o.narrow_arrivals;
        }
    };

    Counts counts_of(const Tau& t) {
        Counts c;
        c.lines = t.lines;
        c.probes = t.probes;
        c.crossings = t.crossings;
        c.segments = t.segments;
        c.unplaced = t.unplaced;
        c.arrivals = t.arrivals;
        c.law_lost = t.law_lost;
        c.law_draws = t.law_draws;
        c.own_plane_hits = t.own_plane_hits;
        c.matter_ends = t.matter_ends;
        c.open_ends = t.open_ends;
        c.narrow_lobes = t.narrow_lobes;
        c.narrow_arrivals = t.narrow_arrivals;
        c.sweeps = t.balance_sweeps;
        c.stop = t.balance_stop;
        c.components = t.balance_components;
        c.components_raw = t.balance_components_raw;
        c.components_unequal = t.balance_components_unequal;
        c.unscaled_entries = t.balance_unscaled_entries;
        c.unscaled_states = t.balance_unscaled_states;
        c.unreached = t.unreached_states;
        c.lobe_keys = static_cast<long>(t.by_lobe.size());
        for (const auto* cols : {&t.in_columns, &t.leave_columns}) {
            for (const Column& col : *cols) {
                c.nonzeros += static_cast<long>(col.arrive.size() + col.out.size());
            }
        }
        for (const auto* m : {&t.matrix_x, &t.matrix_z}) {
            for (const auto& column : *m) {
                c.matrix_nonzeros += static_cast<long>(column.size());
            }
        }
        return c;
    }

    // the cell being compared and how many of its differing matrix entries were printed (the first ten of a cell)
    std::string g_cell_name;
    int g_entries_shown = 0, g_scalars_shown = 0;

    void compare_cell(const Tau& h, const Tau& d, Groups& g, bool* columns_same) {
        const auto compare_columns = [&](const std::vector<Column>& a, const std::vector<Column>& b, const char* what) {
            if (a.size() != b.size()) {
                *columns_same = false;
                return;
            }
            for (std::size_t i = 0; i < a.size(); ++i) {
                const Column& x = a[i];
                const Column& y = b[i];
                const std::string at = std::string(what) + " " + std::to_string(i);
                if (x.arrive != y.arrive || x.out != y.out) {
                    *columns_same = false;
                    continue;
                }
                for (std::size_t k = 0; k < x.arrive.size(); ++k) {
                    g.taus.add(x.arrive_tau[k], y.arrive_tau[k], at + " arrive " + std::to_string(x.arrive[k]));
                    for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                        g.moments.add(x.arrive_mom[k][q], y.arrive_mom[k][q],
                                      at + " arrive moment " + std::to_string(q));
                    }
                }
                for (std::size_t k = 0; k < x.out.size(); ++k) {
                    g.taus.add(x.out_tau[k], y.out_tau[k], at + " out " + std::to_string(x.out[k]));
                    for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                        g.moments.add(x.out_mom[k][q], y.out_mom[k][q], at + " out moment " + std::to_string(q));
                    }
                }
                for (std::size_t q = 0; q < MOMENT_COMPONENTS; ++q) {
                    g.moments.add(x.sink_mom[q], y.sink_mom[q], at + " sink moment");
                    g.moments.add(x.mean[q], y.mean[q], at + " mean");
                    g.moments.add(x.exact_mean[q], y.exact_mean[q], at + " exact mean");
                    g.moments.add(x.loss_mom[q], y.loss_mom[q], at + " loss moment");
                }
                g.column_scalars.add(x.nu, y.nu, at + " nu");
                g.column_scalars.add(x.sink, y.sink, at + " sink");
                g.column_scalars.add(x.loss, y.loss, at + " loss");
            }
        };
        compare_columns(h.in_columns, d.in_columns, "in-entry");
        compare_columns(h.leave_columns, d.leave_columns, "leaving state");
        const auto compare_matrix = [&](const auto& a, const auto& b, const char* what) {
            if (a.size() != b.size()) {
                *columns_same = false;
                return;
            }
            for (std::size_t s = 0; s < a.size(); ++s) {
                // the entries by leaving state; where the supports differ the missing
                // side counts as 0
                std::size_t i = 0, j = 0;
                const auto at = [&](int l) {
                    return std::string(what) + " column " + std::to_string(s) + " state " + std::to_string(l);
                };
                while (i < a[s].size() || j < b[s].size()) {
                    const int la = i < a[s].size() ? a[s][i].first : 1 << 30,
                              lb = j < b[s].size() ? b[s][j].first : 1 << 30;
                    const int l = std::min(la, lb);
                    Colour x{}, y{};
                    if (la == l) {
                        x = a[s][i++].second;
                    }
                    if (lb == l) {
                        y = b[s][j++].second;
                    }
                    if (g_entries_shown < 10 && (x.x != y.x || x.y != y.y || x.z != y.z) &&
                        (la != lb || std::fabs(x.x - y.x) > 1e-4f * std::max(std::fabs(x.x), std::fabs(y.x)) ||
                         std::fabs(x.y - y.y) > 1e-4f * std::max(std::fabs(x.y), std::fabs(y.y)) ||
                         std::fabs(x.z - y.z) > 1e-4f * std::max(std::fabs(x.z), std::fabs(y.z)))) {
                        std::printf(
                            "      B entry differs (%s): %s  host %s (%.9e %.9e %.9e)  device %s (%.9e %.9e %.9e)\n",
                            g_cell_name.c_str(), at(l).c_str(), la == l ? "present" : "absent", x.x, x.y, x.z,
                            lb == l ? "present" : "absent", y.x, y.y, y.z);
                        ++g_entries_shown;
                    }
                    g.matrix.add(x.x, y.x, at(l));
                    g.matrix.add(x.y, y.y, at(l));
                    g.matrix.add(x.z, y.z, at(l));
                }
            }
        };
        compare_matrix(h.matrix_x, d.matrix_x, "B_x");
        compare_matrix(h.matrix_z, d.matrix_z, "B_z");
        for (std::size_t a = 0; a < std::min(h.arrived.size(), d.arrived.size()); ++a) {
            g.arrived.add(h.arrived[a], d.arrived[a], "arrived " + std::to_string(a));
            g.arrived.add(h.first_rays[a].x, d.first_rays[a].x, "first rays " + std::to_string(a));
            g.arrived.add(h.first_rays[a].y, d.first_rays[a].y, "first rays " + std::to_string(a));
            g.arrived.add(h.first_rays[a].z, d.first_rays[a].z, "first rays " + std::to_string(a));
        }
        for (std::size_t i = 0; i < std::min(h.in_mixed.size(), d.in_mixed.size()); ++i) {
            g.arrived.add(h.in_mixed[i], d.in_mixed[i], "in_mixed " + std::to_string(i));
        }
        const auto sc = [&](const char* name, Real a, Real b) {
            g.scalars.add(a, b, name);
            if (std::fabs(a - b) > 1e-3f * std::max(std::fabs(a), std::fabs(b)) && g_scalars_shown < 12) {
                std::printf("      scalar differs (%s): %s host %.9e device %.9e (relative %.2e)\n",
                            g_cell_name.c_str(), name, static_cast<float>(a), static_cast<float>(b),
                            static_cast<float>(std::fabs(a - b) / std::max(std::fabs(a), std::fabs(b))));
                ++g_scalars_shown;
            }
        };
        sc("z_to_states", h.z_to_states, d.z_to_states);
        sc("z_lost", h.z_lost, d.z_lost);
        sc("x_to_states", h.x_to_states, d.x_to_states);
        sc("x_lost", h.x_lost, d.x_lost);
        sc("rays_mean", h.rays_mean, d.rays_mean);
        sc("rays_worst", h.rays_worst, d.rays_worst);
        sc("sent_worst", h.sent_worst, d.sent_worst);
        sc("mass_branches", h.mass_branches, d.mass_branches);
        sc("mass_wide", h.mass_wide, d.mass_wide);
        sc("mass_narrow", h.mass_narrow, d.mass_narrow);
        sc("balance_residual_weighted", h.balance_residual_weighted, d.balance_residual_weighted);
        sc("balance_residual_before", h.balance_residual_before, d.balance_residual_before);
        sc("balance_residual", h.balance_residual, d.balance_residual);
        sc("balance_factor_min", h.balance_factor_min, d.balance_factor_min);
        sc("balance_factor_max", h.balance_factor_max, d.balance_factor_max);
        sc("balance_unmatched_mass", h.balance_unmatched_mass, d.balance_unmatched_mass);
        sc("quad_loss", h.quad_loss, d.quad_loss);
        sc("quad_loss_worst", h.quad_loss_worst, d.quad_loss_worst);
        sc("quad_measure", h.quad_measure, d.quad_measure);
        sc("unrepresented_no_patch", h.unrepresented_no_patch, d.unrepresented_no_patch);
        sc("unrepresented_no_square", h.unrepresented_no_square, d.unrepresented_no_square);
        sc("first_rays_no_patch", h.first_rays_no_patch, d.first_rays_no_patch);
        sc("first_rays_no_square", h.first_rays_no_square, d.first_rays_no_square);
        sc("material_weight", h.material_weight, d.material_weight);
        sc("material_excess", h.material_excess, d.material_excess);
        sc("material_shortfall", h.material_shortfall, d.material_shortfall);
        sc("material_loss", h.material_loss, d.material_loss);
        sc("response_top", h.response_top, d.response_top);
        sc("b_x_worst", h.b_x_worst, d.b_x_worst);
        sc("b_z_worst", h.b_z_worst, d.b_z_worst);
        sc("matter_weight", h.matter_weight, d.matter_weight);
        sc("open_weight", h.open_weight, d.open_weight);
        sc("below_weight", h.below_weight, d.below_weight);
        for (const auto& [key, acc] : h.by_lobe) {
            const auto it = d.by_lobe.find(key);
            const LobeAccounts z{};
            const LobeAccounts& o = it == d.by_lobe.end() ? z : it->second;
            g.accounts.add(acc.weight, o.weight, "lobe weight");
            g.accounts.add(acc.budget, o.budget, "lobe budget");
            g.accounts.add(acc.raw, o.raw, "lobe raw");
            g.accounts.add(acc.stored, o.stored, "lobe stored");
            g.accounts.add(acc.dropped, o.dropped, "lobe dropped");
            g.accounts.add(acc.loss, o.loss, "lobe loss");
        }
    }

    float median(std::vector<float> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0f : v[v.size() / 2];
    }

    void print_diff(const char* name, const Diff& d) {
        std::printf("  %-28s compared %9ld  largest abs %.3e  largest rel %.3e  "
                    "above 1e-4 rel: %ld%s%s\n",
                    name, d.n, d.abs, d.rel, d.over, d.where.empty() ? "" : "  at ", d.where.c_str());
    }

    int program_main(int argc, char** argv) {
        bolt::numerics_from_args(argc, argv);
        setup::Arguments taken;
        if (!setup::take_arguments(
                argc, argv, {"SCENE [key=value ...]", 1, {"n", "K", "lp", "ld", "cells", "repeat", "quiet"}}, &taken)) {
            return 2;
        }
        if (taken.positional.size() != 1) {
            std::fprintf(stderr, "usage: formula_tau_gpu [--numerics=FILE] SCENE [key=value ...]\n");
            return 2;
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("formula_tau_gpu: no device: skipped\n");
            return 77;
        }
        const auto integer = [&](const char* k, long fallback) {
            const auto it = taken.keys.find(k);
            return it == taken.keys.end() ? fallback : std::stol(it->second);
        };
        const std::string name = taken.positional[0];
        const int n = static_cast<int>(integer("n", 8)), K = static_cast<int>(integer("K", 4));
        const bool quiet = integer("quiet", 0) != 0;
        const long repeat = std::max(1L, integer("repeat", 1));

        // S0 to S7 on the host as the frame does.
        const auto t_load = Clock::now();
        Scene loaded = load_scene(name, 480, 270);
        const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(std::move(loaded));
        KindChoice kind;
        kind.formula = true;
        kind.lattice.l_p = static_cast<int>(integer("lp", 1));
        kind.lattice.l_d = static_cast<int>(integer("ld", 1));
        kind.lattice.order = 2;
        UnifiedScene unified = unified_scene(scene, n, K, {}, kind);
        const float seconds_cells = seconds_since(t_load);
        const auto t_assemble = Clock::now();
        AssembledScene assembled = assemble(unified.cells, 8, 8, 0.5f, false);
        const float seconds_assemble = seconds_since(t_assemble);

        std::vector<detail::PrefillCell> list;
        std::vector<std::size_t> index;
        formula_patch_cells(unified.cells, assembled.cell_entries, &list, &index);
        const long limit = integer("cells", 0);
        if (limit > 0 && static_cast<long>(list.size()) > limit) {
            list.resize(static_cast<std::size_t>(limit));
            index.resize(static_cast<std::size_t>(limit));
        }
        const std::size_t cells = list.size();
        std::printf("scene %s: %zu regions, %zu triangles, %zu formula cells (cells "
                    "and assembly on the host %.2f s + %.2f s), host threads %d\n",
                    name.c_str(), scene->regions.size(), scene->triangles.size(), cells, seconds_cells,
                    seconds_assemble, omp_get_max_threads());
        const auto cell_name = [&](std::size_t i) {
            const std::size_t u = index[i];
            return u < scene->regions.size() ? scene->regions[u].name : std::string("cell ") + std::to_string(u);
        };

        // The host's inputs of every cell: the patch set made as State::make makes
        // it, the pieces of the state.
        std::vector<std::shared_ptr<PatchSet>> sets(cells);
        std::vector<tau::TauCellInput> inputs(cells);
        // The base (line-built) cell of every formula cell, with its lobe budgets and its event start, made as
        // unified_scene makes them (the formula cell's own state is private to formula_cell.cpp): the host's
        // compute_tau asks them for the law.
        std::vector<UnifiedCell> bases(cells);
        std::vector<LobeBudgetFn> lobes(cells);
        std::vector<EventStartFn> starts(cells);
        {
            const Ownership own = own_scene(*scene);
            const MeshIndex meshes = mesh_index(scene->triangles);
            Real size = 0.0;
            for (const Triangle& t : scene->triangles) {
                for (const Vec3& p : t.p) {
                    size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
                }
            }
            const Real tolerance = numerics().plane_group_distance * size;
            for (std::size_t i = 0; i < cells; ++i) {
                const std::size_t c = index[i];
                const Region& r = scene->regions[c];
                const int cell_n = r.n > 0 ? r.n : n, cell_K = r.K > 0 ? r.K : K;
                TriangleRegion region(scene, static_cast<int>(c), own.cells[c], cell_n, cell_K, blocked_sets(meshes, r),
                                      tolerance, nullptr, body_sections(*scene, meshes, r), own.kept);
                bases[i] = region.unified_cell();
                lobes[i] = region.lobe_of();
                starts[i] = region.event_start();
            }
        }
        for (std::size_t i = 0; i < cells; ++i) {
            const UnifiedCell& cell = unified.cells[index[i]];
            if (list[i].with_boxes) {
                std::printf("RESULT %s REFUSED: cell %s has a medium (the boxes' flights "
                            "are not on the device)\n",
                            name.c_str(), cell_name(i).c_str());
                return 3;
            }
            sets[i] = std::make_shared<PatchSet>(*scene, *list[i].pieces, cell.placement.origin, *list[i].geometry,
                                                 *list[i].entries, nullptr, false);
            tau::TauCellInput& in = inputs[i];
            in.lines = &bases[i];
            in.lobe = &lobes[i];
            in.start = &starts[i];
            in.scene = scene.get();
            in.world_origin = bases[i].placement.origin;
            in.patches = sets[i].get();
            in.pieces = list[i].pieces;
            in.entries = list[i].entries;
            in.counts = &kind.lattice;
        }

        // TAU_COLD_ONLY=1|early: nothing but the first call of the product entry in this process (the scene loaded, no
        // host tau made before it, as in the frame), timed, with its host laps; then exit.
        if (const char* cold = std::getenv("TAU_COLD_ONLY")) {
            tau::TauProductOptions options;
            tau::TauDeviceReport report;
            const auto t_cold = Clock::now();
            double room_seconds = 0.0;
            if (std::strcmp(cold, "early") == 0) {
                options.early = tau::tau_take_room(inputs, &room_seconds);
            }
            try {
                const tau::TauProduct made = tau::compute_tau_device_product(inputs, &report, options);
                (void)made;
            } catch (const std::invalid_argument& e) {
                std::printf("RESULT %s REFUSED by name: %s\n", name.c_str(), e.what());
                return 3;
            }
            const float whole = seconds_since(t_cold);
            float nested = 0.0f, wall = 0.0f;
            for (const auto& [part, ms] : report.host_ms) {
                if (part.rfind("flatten", 0) == 0) {
                    nested += ms;
                }
                if (part.rfind("WALL", 0) == 0) {
                    wall = ms;
                }
            }
            std::printf(
                "COLD %s: whole %.3f s (room taken first %.3f s), device wall %.1f ms, flattening WALL %.1f ms, "
                "sum of the laps named flatten (nested) %.1f ms\n",
                name.c_str(), whole, room_seconds, report.wall_ms, wall, nested);
            for (const auto& [part, ms] : report.host_ms) {
                std::printf("  %-90s %10.3f ms\n", part.c_str(), ms);
            }
            return 0;
        }

        // The host's tau, a cell after the cell before (24 threads inside each cell),
        // timed; kept for the comparison.
        std::vector<Tau> host(cells);
        std::vector<float> host_seconds(cells, 0.0f);
        const auto t_host = Clock::now();
        for (std::size_t i = 0; i < cells; ++i) {
            const auto t0 = Clock::now();
            host[i] =
                compute_tau(*inputs[i].lines, *scene, inputs[i].world_origin, *inputs[i].patches, *inputs[i].pieces,
                            *inputs[i].entries, *inputs[i].counts, inputs[i].lobe, inputs[i].start);
            host_seconds[i] = seconds_since(t0);
        }
        const float host_wall = seconds_since(t_host);

        // THE ENTRY THE FRAME TAKES (TAU_PRODUCT=1): the first device call of the process, cold, timed as the frame
        // calls it (the product on the device, the scalars, the finiteness flag, no table brought down; the counts by
        // callback). TAU_PRODUCT=early: the room taken first by tau_take_room, as the frame's reserve thread would take
        // it.
        tau::TauProduct product;
        tau::TauDeviceReport product_report;
        bool product_run = false;
        double product_seconds = 0.0, product_room_seconds = 0.0, product_callback_seconds = -1.0;
        tau::TauCounts product_callback_counts;
        if (const char* mode = std::getenv("TAU_PRODUCT")) {
            product_run = true;
            tau::TauProductOptions options;
            const auto t_product = Clock::now();
            options.on_counts = [&](const tau::TauCounts& counts) {
                product_callback_seconds = seconds_since(t_product);
                product_callback_counts = counts;
            };
            if (std::strcmp(mode, "early") == 0) {
                options.early = tau::tau_take_room(inputs, &product_room_seconds);
            }
            try {
                product = tau::compute_tau_device_product(inputs, &product_report, options);
            } catch (const std::invalid_argument& e) {
                std::printf("RESULT %s REFUSED by name: %s\n", name.c_str(), e.what());
                return 3;
            }
            product_seconds = seconds_since(t_product);
        }

        // The device's, all the cells in one batch.
        std::vector<Tau> device;
        std::vector<float> device_wall;
        tau::TauDeviceReport first_report, last_report;
        try {
            for (long r = 0; r < repeat; ++r) {
                const auto t0 = Clock::now();
                tau::TauDeviceReport rep;
                // TAU_OWN_KEPT=1: the entry the frame takes (the product kept on the device, then let go).
                if (std::getenv("TAU_OWN_KEPT") != nullptr) {
                    tau::TauKept kept;
                    device = tau::compute_tau_device_kept(inputs, &rep, &kept);
                } else {
                    device = tau::compute_tau_device(inputs, &rep);
                }
                device_wall.push_back(seconds_since(t0));
                if (r == 0) {
                    first_report = rep;
                }
                last_report = rep;
            }
        } catch (const std::invalid_argument& e) {
            std::printf("RESULT %s REFUSED by name: %s\n", name.c_str(), e.what());
            return 3;
        }

        // The product entry's numbers against the host-filled `Tau` of the device entry: every scalar the frame reads,
        // bit for bit, the counts against the kept product's, the flag against the host's own test over the tables, and
        // the flag with one number made not finite.
        std::string product_text = "not run";
        bool product_equal = true;
        if (product_run) {
            long differ = 0;
            float lobe_worst = 0.0f;
            std::string first;
            float ledger_worst = 0.0f;
            // whole numbers must be equal; a number with a fraction is a sum that the device adds in an order that
            // changes from run to run (atomic adds), so two calls differ in the last bits: relative 1e-5, the largest
            // counted
            const auto same = [&](const char* what, auto a, auto b, std::size_t cell) {
                bool equal;
                if constexpr (std::is_floating_point_v<decltype(a)>) {
                    const float scale = std::max(std::fabs(static_cast<float>(a)), std::fabs(static_cast<float>(b)));
                    const float rel =
                        scale > 0.0f ? std::fabs(static_cast<float>(a) - static_cast<float>(b)) / scale : 0.0f;
                    ledger_worst = std::max(ledger_worst, rel);
                    equal = rel <= 1.0e-5f || (std::isnan(a) && std::isnan(b));
                } else {
                    equal = a == b;
                }
                if (!equal && differ++ == 0) {
                    first = std::string(what) + " of " + cell_name(cell);
                }
            };
            for (std::size_t i = 0; i < cells; ++i) {
                const Tau& a = product.scalars[i];
                const Tau& b = device[i];
#define TAU_SAME(f) same(#f, a.f, b.f, i)
                TAU_SAME(lines);
                TAU_SAME(crossings);
                TAU_SAME(segments);
                TAU_SAME(unplaced);
                TAU_SAME(arrivals);
                TAU_SAME(matter_ends);
                TAU_SAME(open_ends);
                TAU_SAME(matter_weight);
                TAU_SAME(open_weight);
                TAU_SAME(below_weight);
                TAU_SAME(own_plane_hits);
                TAU_SAME(probes);
                TAU_SAME(law_lost);
                TAU_SAME(mass_branches);
                TAU_SAME(mass_wide);
                TAU_SAME(mass_narrow);
                TAU_SAME(z_to_states);
                TAU_SAME(z_lost);
                TAU_SAME(x_to_states);
                TAU_SAME(x_lost);
                TAU_SAME(first_rays_no_patch);
                TAU_SAME(first_rays_no_square);
                TAU_SAME(unrepresented_no_patch);
                TAU_SAME(unrepresented_no_square);
                TAU_SAME(material_weight);
                TAU_SAME(material_excess);
                TAU_SAME(material_shortfall);
                TAU_SAME(material_loss);
                TAU_SAME(narrow_lobes);
                TAU_SAME(narrow_arrivals);
                TAU_SAME(law_draws);
                TAU_SAME(response_top);
                TAU_SAME(balance_sweeps);
                TAU_SAME(balance_stop);
                TAU_SAME(balance_residual_before);
                TAU_SAME(balance_residual);
                TAU_SAME(balance_components);
                TAU_SAME(balance_components_raw);
                TAU_SAME(balance_components_unequal);
                TAU_SAME(balance_factor_min);
                TAU_SAME(balance_factor_max);
#undef TAU_SAME
                if (a.balance_note != b.balance_note || a.by_lobe.size() != b.by_lobe.size() ||
                    a.rejected.size() != b.rejected.size()) {
                    if (differ++ == 0) {
                        first = "note, lobes or rejected of " + cell_name(i);
                    }
                }
                // the lobes' accounts are sums added in an order that changes from run to run (atomic adds on the
                // device): two calls of the same entry differ in the last bits; compared to 1e-5 relative, and the
                // largest counted
                for (const auto& [key, acc] : a.by_lobe) {
                    const auto at = b.by_lobe.find(key);
                    if (at == b.by_lobe.end()) {
                        if (differ++ == 0) {
                            first = "lobe accounts of " + cell_name(i);
                        }
                        continue;
                    }
                    const Real xs[6] = {acc.weight, acc.budget, acc.raw, acc.stored, acc.dropped, acc.loss};
                    const Real ys[6] = {at->second.weight, at->second.budget,  at->second.raw,
                                        at->second.stored, at->second.dropped, at->second.loss};
                    for (int q = 0; q < 6; ++q) {
                        const float scale = std::max(std::fabs(xs[q]), std::fabs(ys[q]));
                        const float rel = scale > 0.0f ? std::fabs(xs[q] - ys[q]) / scale : 0.0f;
                        lobe_worst = std::max(lobe_worst, rel);
                        if (rel > 1.0e-5f && differ++ == 0) {
                            first = "lobe accounts of " + cell_name(i);
                        }
                    }
                }
                if (!a.in_columns.empty() || !a.matrix_x.empty()) {
                    if (differ++ == 0) {
                        first = "a table in the product entry's Tau of " + cell_name(i);
                    }
                }
                // the response's fault is the whole of the product entry's table_fault; the device entry's carries the
                // hard tests too: equal where the device entry has none or only the response's
                if (!a.table_fault.empty() && a.table_fault != b.table_fault) {
                    if (differ++ == 0) {
                        first = "fault of " + cell_name(i);
                    }
                }
            }
            // the counts: the callback's, the product's, the kept product's of the device entry
            tau::TauKept kept_now;
            tau::TauDeviceReport kept_report;
            (void)tau::compute_tau_device_kept(inputs, &kept_report, &kept_now);
            const auto& kp = kept_now.product;
            const bool counts_ok =
                product.counts.nodes == kp.nodes && product.counts.nslots == kp.nslots &&
                product.counts.nstates == kp.nstates && product.counts.nlaw == kp.nlaw &&
                product_callback_counts.nslots == kp.nslots && product_callback_counts.nlaw == kp.nlaw &&
                product_callback_counts.nstates == kp.nstates && product_callback_counts.nodes == kp.nodes;
            // the host's finiteness test over the tables of the device entry (the shared expression of tau_finite.hpp)
            bool host_finite = true;
            for (const Tau& t : device) {
                const auto fin = [&](Real v) { return tau::tau_finite(static_cast<float>(v)); };
                const auto fin3 = [&](const Colour& c) { return fin(c.x) && fin(c.y) && fin(c.z); };
                const auto column = [&](const Column& c) {
                    bool ok = fin(c.nu) && fin(c.sink) && fin(c.loss);
                    for (const Real v : c.arrive_tau)
                        ok = ok && fin(v);
                    for (const Real v : c.out_tau)
                        ok = ok && fin(v);
                    for (const auto& m : c.arrive_mom)
                        for (const Real v : m)
                            ok = ok && fin(v);
                    for (const auto& m : c.out_mom)
                        for (const Real v : m)
                            ok = ok && fin(v);
                    for (const Real v : c.sink_mom)
                        ok = ok && fin(v);
                    return ok;
                };
                for (const Column& c : t.in_columns)
                    host_finite = host_finite && column(c);
                for (const Column& c : t.leave_columns)
                    host_finite = host_finite && column(c);
                for (const auto* m : {&t.matrix_x, &t.matrix_z}) {
                    for (const auto& col : *m)
                        for (const auto& e : col)
                            host_finite = host_finite && fin3(e.second);
                }
            }
            bool injected_false = false;
            {
                tau::TauProductOptions inject;
                inject.inject_non_finite = true;
                const tau::TauProduct bad = tau::compute_tau_device_product(inputs, nullptr, inject);
                injected_false = !bad.finite;
            }
            product_equal =
                differ == 0 && counts_ok && product.finite == host_finite && product.finite && injected_false;
            char text[600];
            std::snprintf(text, sizeof text,
                          "%s: scalars of %zu cells (sums within %.1e / %.1e relative), %ld differ%s%s; counts %s "
                          "(callback at %.3f s of the call's %.3f s); "
                          "finiteness flag %s (host's test %s, one number made not finite gives %s)",
                          product_equal ? "EQUAL" : "DIFFERENT", cells, ledger_worst, lobe_worst, differ,
                          first.empty() ? "" : ", first: ", first.c_str(), counts_ok ? "equal" : "DIFFERENT",
                          product_callback_seconds, product_seconds, product.finite ? "true" : "false",
                          host_finite ? "true" : "false", injected_false ? "false" : "TRUE (not seen)");
            product_text = text;
            std::printf("PRODUCT %s\n", product_text.c_str());
            std::printf("PRODUCT COLD CALL %.3f s (room taken first by tau_take_room: %.3f s), device wall %.3f ms; "
                        "host parts:\n",
                        product_seconds, product_room_seconds, product_report.wall_ms);
            for (const auto& [part, ms] : product_report.host_ms) {
                std::printf("  %-72s %10.3f ms\n", part.c_str(), ms);
            }
        }

#ifdef TAU_HANDOVER_CHECK
        // THE HAND-OVER: tau's product kept on the device (compute_tau_device_kept), given to the operator stage's
        // device-fed entry as it stands, and the product compared, bit for bit, with the one the host-fed entry makes
        // from the `Tau` of the same call.
        std::string handover_text = "not checked";
        bool handover_equal = true;
        if (std::getenv("TAU_NO_HANDOVER") == nullptr) {
            try {
                tau::TauKept kept;
                tau::TauDeviceReport rep;
                const std::vector<Tau> from_kept = tau::compute_tau_device_kept(inputs, &rep, &kept);
                std::vector<bolt::detail::op_device::HostCell> hc(cells);
                for (std::size_t i = 0; i < cells; ++i) {
                    hc[i] = {&from_kept[i], inputs[i].patches, inputs[i].entries, &inputs[i].lines->geometry, nullptr};
                }
                bolt::detail::op_device::OperatorMaker maker;
                bolt::detail::op_device::DeviceReport report_host, report_device;
                const auto t_host_fed = Clock::now();
                const std::vector<bolt::detail::op_device::CellProduct> by_host =
                    maker.make_from_host(hc, &report_host);
                const float wall_host_fed = seconds_since(t_host_fed);
                const auto t_device_fed = Clock::now();
                const std::vector<bolt::detail::op_device::CellProduct> by_device =
                    maker.make_from_device(hc, kept.product, &report_device);
                const float wall_device_fed = seconds_since(t_device_fed);
                long differ = 0;
                std::string first;
                for (std::size_t i = 0; i < cells; ++i) {
                    const std::string where = products_differ(by_host[i], by_device[i]);
                    if (!where.empty()) {
                        if (differ++ == 0) {
                            first = cell_name(i) + where;
                        }
                    }
                }
                handover_equal = differ == 0;
                char text[400];
                std::snprintf(text, sizeof text,
                              "%s: %zu cells, %ld differ%s%s (operator stage host-fed %.3f s, device-fed from "
                              "tau's arrays %.3f s)",
                              handover_equal ? "EQUAL bit for bit" : "DIFFERENT", cells, differ,
                              first.empty() ? "" : ", first: ", first.c_str(), wall_host_fed, wall_device_fed);
                handover_text = text;
            } catch (const std::exception& e) {
                handover_equal = false;
                handover_text = std::string("FAILED: ") + e.what();
            }
            std::printf("HAND-OVER %s\n", handover_text.c_str());
        }
#endif

        // The comparison, cell by cell.
        Groups all;
        long cells_equal = 0, hard_host = 0, hard_device = 0;
        long choice_components = 0, choice_value_diffs = 0, choice_decision_diffs = 0, choice_shape = 0;
        long totals[3] = {0, 0, 0};
        float worst_cell = 0.0f;
        for (std::size_t i = 0; i < cells; ++i) {
            const Tau& h = host[i];
            const Tau& d = device[i];
            Groups g;
            bool columns_same = true;
            g_cell_name = cell_name(i);
            g_entries_shown = 0;
            g_scalars_shown = 0;
            compare_cell(h, d, g, &columns_same);
            {
                // The balance's choice: by component the losses offered, host and device; the decision is the
                // checkpoint that stays.
                const auto kept_at = [](const std::vector<std::pair<int, Real>>& l) {
                    int at = 0;
                    Real best = l.empty() ? Real(0.0) : l.front().second;
                    for (std::size_t k = 1; k < l.size(); ++k) {
                        if (l[k].second < best) {
                            best = l[k].second;
                            at = l[k].first;
                        }
                    }
                    return at;
                };
                long listed = 0;
                const std::size_t comps = std::min(h.balance_choice.size(), d.balance_choice.size());
                if (h.balance_choice.size() != d.balance_choice.size()) {
                    choice_shape += 1;
                }
                for (std::size_t k = 0; k < comps; ++k) {
                    const auto& hl = h.balance_choice[k];
                    const auto& dl = d.balance_choice[k];
                    bool values_differ = hl.size() != dl.size();
                    float margin = 1.0f;
                    for (std::size_t q = 0; q < std::min(hl.size(), dl.size()); ++q) {
                        values_differ = values_differ || hl[q].first != dl[q].first || hl[q].second != dl[q].second;
                        if (q > 0) {
                            const float m = std::fabs(hl[q].second - hl[0].second);
                            margin = std::min(margin, m > 0.0f ? m : margin);
                        }
                    }
                    ++choice_components;
                    choice_value_diffs += values_differ ? 1 : 0;
                    const bool decision_differs = kept_at(hl) != kept_at(dl);
                    choice_decision_diffs += decision_differs ? 1 : 0;
                    if ((decision_differs || (values_differ && !quiet)) && listed < 4) {
                        ++listed;
                        std::printf(
                            "      component %zu of %s: kept at sweep host %d device %d; losses (sweeps:loss) host", k,
                            cell_name(i).c_str(), kept_at(hl), kept_at(dl));
                        for (const auto& e : hl) {
                            std::printf(" %d:%.9e", e.first, e.second);
                        }
                        std::printf(" | device");
                        for (const auto& e : dl) {
                            std::printf(" %d:%.9e", e.first, e.second);
                        }
                        std::printf("\n");
                    }
                }
            }
            const Counts ch = counts_of(h), cd = counts_of(d);
            const bool equal = ch == cd && columns_same;
            cells_equal += equal ? 1 : 0;
            hard_host += h.table_fault.empty() ? 1 : 0;
            hard_device += d.table_fault.empty() ? 1 : 0;
            totals[0] += ch.crossings;
            totals[1] += ch.segments;
            totals[2] += ch.arrivals;
            all.merge(g);
            worst_cell = std::max(worst_cell, g.worst());
            const auto print_lobes = [&]() {
                // the lobe accounts of the cell by (material, line): host and device, with the material's law
                for (const auto& [key, acc] : h.by_lobe) {
                    const auto it = d.by_lobe.find(key);
                    const LobeAccounts z{};
                    const LobeAccounts& o = it == d.by_lobe.end() ? z : it->second;
                    const Material& mt = scene->materials[static_cast<std::size_t>(key / 16)];
                    std::printf("      lobe (material %d line %d; %s metallic %.2f roughness %.2f transmission %.2f "
                                "coat %.2f): weight %.7e|%.7e "
                                "budget %.7e|%.7e raw %.7e|%.7e stored %.7e|%.7e dropped %.7e|%.7e loss %.7e|%.7e "
                                "(host|device)\n",
                                key / 16, key % 16, mt.gltf ? "gltf" : "plain", static_cast<float>(mt.metallic),
                                static_cast<float>(mt.roughness), static_cast<float>(mt.transmission),
                                static_cast<float>(mt.coat.factor), static_cast<float>(acc.weight),
                                static_cast<float>(o.weight), static_cast<float>(acc.budget),
                                static_cast<float>(o.budget), static_cast<float>(acc.raw), static_cast<float>(o.raw),
                                static_cast<float>(acc.stored), static_cast<float>(o.stored),
                                static_cast<float>(acc.dropped), static_cast<float>(o.dropped),
                                static_cast<float>(acc.loss), static_cast<float>(o.loss));
                }
            };
            const auto print_trace = [&]() {
                // TAU_TRACE: the arrivals whose responses differ between host and device (the numbers of lines by set,
                // the narrow mask, the sums of the mean weights), the first ten by piece
                if (h.trace.empty() || d.trace.empty()) {
                    return;
                }
                using Key = std::array<std::uint32_t, 10>;
                const auto key_of = [](const Tau::ArrivalTrace& r) {
                    Key k;
                    k[0] = static_cast<std::uint32_t>(r.piece);
                    k[1] = 0;
                    std::memcpy(&k[2], r.point, sizeof(r.point));
                    std::memcpy(&k[5], r.travel, 3 * sizeof(float));
                    k[8] = static_cast<std::uint32_t>(r.state);
                    k[9] = static_cast<std::uint32_t>(r.from_entry);
                    return k;
                };
                std::map<Key, const Tau::ArrivalTrace*> dm;
                for (const auto& r : d.trace) {
                    dm[key_of(r)] = &r;
                }
                std::vector<std::pair<Key, const Tau::ArrivalTrace*>> parting;
                long unmatched = 0;
                for (const auto& r : h.trace) {
                    const auto it = dm.find(key_of(r));
                    if (it == dm.end()) {
                        ++unmatched;
                        continue;
                    }
                    const Tau::ArrivalTrace& q = *it->second;
                    if (std::fabs(q.w - r.w) > 1e-5f * std::max(std::fabs(q.w), std::fabs(r.w)) ||
                        q.nbranch != r.nbranch || q.nwide != r.nwide || q.nnarrow != r.nnarrow ||
                        q.narrow_bits != r.narrow_bits || q.placed_hash != r.placed_hash ||
                        std::fabs(q.sum_branch - r.sum_branch) >
                            1e-4f * std::max(std::fabs(q.sum_branch), std::fabs(r.sum_branch)) ||
                        std::fabs(q.sum_wide - r.sum_wide) >
                            1e-4f * std::max(std::fabs(q.sum_wide), std::fabs(r.sum_wide)) ||
                        std::fabs(q.sum_narrow - r.sum_narrow) >
                            1e-4f * std::max(std::fabs(q.sum_narrow), std::fabs(r.sum_narrow))) {
                        parting.push_back({key_of(r), &r});
                    }
                }
                std::sort(parting.begin(), parting.end(),
                          [](const auto& x, const auto& y) { return x.first < y.first; });
                float mass_host = 0.0f, mass_device = 0.0f;
                for (const auto& r : h.trace) {
                    mass_host += r.w * r.sum_wide;
                }
                for (const auto& r : d.trace) {
                    mass_device += r.w * r.sum_wide;
                }
                std::printf("      arrival trace: host %zu device %zu, host arrivals with no device record %ld, "
                            "responses that part %zu; sum of "
                            "weight x wide sums over the records: host %.9e device %.9e (the scalars: mass_wide host "
                            "%.9e device %.9e)\n",
                            h.trace.size(), d.trace.size(), unmatched, parting.size(), static_cast<float>(mass_host),
                            static_cast<float>(mass_device), static_cast<float>(h.mass_wide),
                            static_cast<float>(d.mass_wide));
                int shown = 0;
                for (const auto& p : parting) {
                    if (shown++ >= 10) {
                        break;
                    }
                    const Tau::ArrivalTrace& r = *p.second;
                    const Tau::ArrivalTrace& q = *dm[p.first];
                    std::printf("        piece %d side %+d point (%.9g %.9g %.9g) direction (%.9g %.9g %.9g): state %d "
                                "from entry %d, weight host %.9e device %.9e, lines branch/wide/narrow host %d/%d/%d "
                                "device %d/%d/%d, narrow mask host "
                                "%x device %x, placed on states host %d lines [%d %d %d %d %d %d] device %d lines [%d "
                                "%d %d %d %d %d], sums host %.9e/%.9e/%.9e device %.9e/%.9e/%.9e\n",
                                r.piece, r.side, r.point[0], r.point[1], r.point[2], r.travel[0], r.travel[1],
                                r.travel[2], r.state, r.from_entry, r.w, q.w, r.nbranch, r.nwide, r.nnarrow, q.nbranch,
                                q.nwide, q.nnarrow, r.narrow_bits, q.narrow_bits, r.nplaced, r.placed[0], r.placed[1],
                                r.placed[2], r.placed[3], r.placed[4], r.placed[5], q.nplaced, q.placed[0], q.placed[1],
                                q.placed[2], q.placed[3], q.placed[4], q.placed[5], r.sum_branch, r.sum_wide,
                                r.sum_narrow, q.sum_branch, q.sum_wide, q.sum_narrow);
                }
            };
            const auto print_meeting = [&]() {
                // the arrivals where the host's first-meeting test and the device's part: refused by one side only, by
                // (piece, side, the point's bits), the first ten in the order of the pieces
                using Key = std::tuple<int, int, std::uint32_t, std::uint32_t, std::uint32_t>;
                const auto key_of = [](const Tau::Rejected& r) {
                    std::uint32_t b[3];
                    std::memcpy(b, r.point, sizeof(b));
                    return Key{r.piece, 0, b[0], b[1], b[2]};
                };
                std::map<Key, const Tau::Rejected*> hm, dm;
                for (const auto& r : h.rejected) {
                    hm[key_of(r)] = &r;
                }
                for (const auto& r : d.rejected) {
                    dm[key_of(r)] = &r;
                }
                std::vector<std::pair<Key, int>> parting;
                for (const auto& e : hm) {
                    if (dm.find(e.first) == dm.end()) {
                        parting.push_back({e.first, 0});
                    }
                }
                for (const auto& e : dm) {
                    if (hm.find(e.first) == hm.end()) {
                        parting.push_back({e.first, 1});
                    }
                }
                std::sort(parting.begin(), parting.end());
                std::printf("      first-meeting test (%s): host refuses %zu arrivals, device refuses %zu, refused by "
                            "one side only %zu\n",
                            g_cell_name.c_str(), h.rejected.size(), d.rejected.size(), parting.size());
                int shown = 0;
                for (const auto& p : parting) {
                    if (shown++ >= 10) {
                        break;
                    }
                    const Tau::Rejected& r = p.second == 0 ? *hm[p.first] : *dm[p.first];
                    std::printf(
                        "        %s refuses: piece %d face %d side %+d  point (%.7g %.7g %.7g)  answer %s %d piece %d  "
                        "distance %.9g expected %.9g\n",
                        p.second == 0 ? "host  " : "device", r.piece, r.face, r.side, r.point[0], r.point[1],
                        r.point[2], p.second == 0 ? "kind" : "why", r.answer_kind, r.answer_piece, r.distance,
                        r.expected);
                }
            };
            if (ch.law_lost > 0 || cd.law_lost > 0) {
                print_meeting();
            }
            if (equal && g_scalars_shown > 0) {
                print_lobes();
                print_trace();
            }
            if (!quiet || !equal) {
                std::printf("  %-24s lines %9ld crossings %9ld segments %9ld arrivals "
                            "%9ld law draws %9ld non-zeros %9ld sweeps %4ld/%4ld | "
                            "counts %s | worst rel %.3e "
                            "| hard tests host %s device %s | host %.4f s\n",
                            cell_name(i).c_str(), ch.lines, ch.crossings, ch.segments, ch.arrivals, ch.law_draws,
                            ch.nonzeros, ch.sweeps, cd.sweeps, equal ? "EQUAL" : "DIFFERENT", g.worst(),
                            h.table_fault.empty() ? "pass" : "FAIL", d.table_fault.empty() ? "pass" : "FAIL",
                            host_seconds[i]);
                if (!equal) {
                    const auto line = [](const char* what, long a, long b) {
                        if (a != b) {
                            std::printf("      %s: host %ld device %ld\n", what, a, b);
                        }
                    };
                    line("lines", ch.lines, cd.lines);
                    line("probes", ch.probes, cd.probes);
                    line("crossings", ch.crossings, cd.crossings);
                    line("segments", ch.segments, cd.segments);
                    line("unplaced", ch.unplaced, cd.unplaced);
                    line("arrivals", ch.arrivals, cd.arrivals);
                    line("law_lost", ch.law_lost, cd.law_lost);
                    line("law_draws", ch.law_draws, cd.law_draws);
                    line("own_plane_hits", ch.own_plane_hits, cd.own_plane_hits);
                    line("matter_ends", ch.matter_ends, cd.matter_ends);
                    line("open_ends", ch.open_ends, cd.open_ends);
                    line("narrow lobes", ch.narrow_lobes, cd.narrow_lobes);
                    line("arrivals with a narrow lobe", ch.narrow_arrivals, cd.narrow_arrivals);
                    line("sweeps", ch.sweeps, cd.sweeps);
                    line("stop", ch.stop, cd.stop);
                    line("components", ch.components, cd.components);
                    line("components raw", ch.components_raw, cd.components_raw);
                    line("components unequal", ch.components_unequal, cd.components_unequal);
                    line("unscaled entries", ch.unscaled_entries, cd.unscaled_entries);
                    line("unscaled states", ch.unscaled_states, cd.unscaled_states);
                    line("unreached", ch.unreached, cd.unreached);
                    line("non-zeros", ch.nonzeros, cd.nonzeros);
                    line("matrix non-zeros", ch.matrix_nonzeros, cd.matrix_nonzeros);
                    print_lobes();
                    print_trace();
                    if (!columns_same) {
                        std::printf("      the columns' index lists differ\n");
                    }
                    if (!h.table_fault.empty()) {
                        std::printf("      host fault: %s\n", h.table_fault.c_str());
                    }
                    if (!d.table_fault.empty()) {
                        std::printf("      device fault: %s\n", d.table_fault.c_str());
                    }
                }
            }
        }
        std::printf("totals over %zu cells: crossings %ld, segments %ld, arrivals "
                    "%ld; cells with equal counts %ld of %zu\n",
                    cells, totals[0], totals[1], totals[2], cells_equal, cells);
        print_diff("transfers (tau)", all.taus);
        print_diff("moments", all.moments);
        print_diff("nu, sink, loss", all.column_scalars);
        print_diff("matrices B_x, B_z", all.matrix);
        print_diff("arrived, first rays, mixed", all.arrived);
        print_diff("lobe accounts", all.accounts);
        print_diff("scalars of the ledger", all.scalars);
        std::printf("balance choice: %ld components, losses offered differ in %ld (any bit), the checkpoint kept "
                    "differs in %ld, component lists of another size in %ld cells\n",
                    choice_components, choice_value_diffs, choice_decision_diffs, choice_shape);
        std::printf("hard tests: host passes %ld of %zu cells, device passes %ld of %zu\n", hard_host, cells,
                    hard_device, cells);
        std::printf("time: host compute_tau %.3f s (cells one after another, %d threads "
                    "inside each); device %ld call(s), wall median %.3f s (first %.3f s)\n",
                    host_wall, omp_get_max_threads(), repeat, median(device_wall),
                    device_wall.empty() ? 0.0f : device_wall.front());
        std::printf("device kernels (last call), launches and device ms:\n");
        for (const auto& k : last_report.kernels) {
            std::printf("  %-72s %6ld launches %10.3f ms\n", k.name.c_str(), k.launches, k.ms);
        }
        std::printf("host parts of the first device call (ms), wall %.3f ms:\n", first_report.wall_ms);
        for (const auto& [part, ms] : first_report.host_ms) {
            std::printf("  %-72s %10.3f ms\n", part.c_str(), ms);
        }
        {
            float kernel_ms = 0.0f;
            for (const auto& k : first_report.kernels) {
                kernel_ms += k.ms;
            }
            std::printf("  first call's device kernels in all %.3f ms, the pool's calls %.3f ms\n", kernel_ms,
                        first_report.allocation_ms);
        }
        std::printf("host parts of the device call (ms):\n");
        for (const auto& [part, ms] : last_report.host_ms) {
            std::printf("  %-72s %10.3f ms\n", part.c_str(), ms);
        }
        std::printf(
            "device pool: %ld allocations and %ld releases in the last call, %.3f ms of the host's time in them\n",
            last_report.allocations, last_report.releases, last_report.allocation_ms);
        std::printf("device call wall %.3f ms, peak device memory %.1f MB, lines "
                    "%lld, triples %lld reduced to %lld\n",
                    last_report.wall_ms, last_report.peak_device_bytes / 1048576.0, last_report.lines,
                    last_report.triples, last_report.reduced);
        const bool counts_equal = cells_equal == static_cast<long>(cells);
        const bool hard_ok = hard_device == static_cast<long>(cells);
        std::printf("RESULT %s COUNTS %s, VALUES max rel %.3e (>1e-4: %ld), HARD "
                    "TESTS host %s device %s%s%s\n",
                    name.c_str(), counts_equal ? "EQUAL" : "DIFFERENT", all.worst(), all.over(),
                    hard_host == static_cast<long>(cells) ? "pass" : "fail", hard_ok ? "pass" : "fail",
                    !product_run ? "" : (product_equal ? ", PRODUCT EQUAL" : ", PRODUCT DIFFERENT"),
#ifdef TAU_HANDOVER_CHECK
                    handover_equal ? (handover_text == "not checked" ? ", HAND-OVER not checked" : ", HAND-OVER EQUAL")
                                   : ", HAND-OVER DIFFERENT"
#else
                    ""
#endif
        );
#ifdef TAU_HANDOVER_CHECK
        return counts_equal && hard_ok && handover_equal && product_equal ? 0 : 1;
#else
        return counts_equal && hard_ok && product_equal ? 0 : 1;
#endif
    }

} // namespace

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
