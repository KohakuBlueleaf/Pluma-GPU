// One surface projection per reader, independent of the camera lattice.
#include "transport.hpp"
#include "../read2.hpp"
#include <exception>
#include "bolt/backend/solve/relation.hpp"
#include <map>
#include "bolt/xport/views.hpp"
namespace bolt {
    struct Reader::SurfaceTable {
        struct Fit {
            Grid grid;
            Real pitch;
            SurfaceMetric metric;
            // The chart's low end: the polynomial of a node is in the offset from it, in units of the pitch.
            Vec3 origin{};
            Triple physical(Vec3 p) const {
                return {(p.x - origin.x) / pitch, (p.y - origin.y) / pitch, (p.z - origin.z) / pitch};
            }
            bool build(const SurfaceChart& chart, FitWork& work) {
                pitch = chart.pitch;
                metric = chart.metric;
                if (!(pitch > 0) || chart.points.empty())
                    return false;
                origin = chart.points.front().position;
                for (const auto& p : chart.points)
                    origin = {std::min(origin.x, p.position.x), std::min(origin.y, p.position.y),
                              std::min(origin.z, p.position.z)};
                std::vector<FitSample> source;
                for (const auto& p : chart.points)
                    source.push_back({chart.map(p.position), p.area, p.irradiance});
                if (!grid.prepare(source, work))
                    return false;
                return fit_nodes(grid, source, work,
                                 [&](std::size_t i, const Triple&) { return physical(chart.points[i].position); });
            }
            bool value(Vec3 q, Colour& E, FitWork& work) const {
                Triple sum{};
                Real mass = 0;
                const auto u = metric.lattice(q, pitch);
                const auto x = physical(q);
                for (int j = 0; j < 3; j++)
                    if (!(std::abs(u[j]) <= INDEX_LIMIT))
                        return false;
                grid.visit(u, work, [&](const Node& n, const Triple&, Real w) {
                    if (!(n.mass > 0))
                        return;
                    mass += w;
                    work.operations += 43;
                    for (int c = 0; c < 3; c++)
                        sum[c] += w * std::max(Real(0), n.mean[c] + n.limit[c] * n.delta(x, c));
                });
                if (!(mass > 0))
                    return false;
                E = {Real(sum[0] / mass), Real(sum[1] / mass), Real(sum[2] / mass)};
                return std::isfinite(E.x + E.y + E.z);
            }
        };
        std::map<std::pair<int, int>, Fit> charts;
        std::map<std::pair<int, int>, const Fit*> terms;
        // Flight arrivals normally index the dense scattered field. Keep
        // exceptional indices in terms, including any negative exit keys.
        std::vector<std::vector<const Fit*>> by_arrival;
    };
    void Reader::prepare_surface() {
        auto table = std::make_shared<SurfaceTable>();
        FitWork work;
        // At zero event sharing, on tagged rows, the incident relation on the
        // unscattered solution consists of direct lines and turned line chains.
        // Remove only the latter from the complement. Reflections of light that
        // has already entered a field response are NOT in this subtraction.
        flight_no_turns_ = false;
        long long projection_mac = 0;
        std::vector<Colour> tail, residual_landed;
        directional_.clear();
        if (split_flight() && in_.flight_relation && in_.flight_relation->tagged && in_.solution) {
            const auto& sol = *in_.solution;
            const auto n = size_t(in_.flight_relation->unknowns);
            if (n && sol.first_in.size() == n && sol.first_z.size() == n && sol.first_rel.size() == n &&
                sol.after_first.size() == n) {
                const auto& incident = sol.first_relation_input;
                if (incident.size() != n)
                    throw std::logic_error("Flight: incomplete incidence provenance");
                tail.resize(n);
                // Before response the relation sees the full first-flight IN.
                // The post-response product below still excludes external IN.
                auto incidence = sol.first_z;
                for (const auto& group : in_.scene->numbering.in_global)
                    for (int j : group)
                        incidence[j] = sol.first_in[j];
                const auto mac = apply_relation_incident(*in_.flight_relation, incidence, tail);
                // At a directional receiver the deposits are OUTGOING already.
                // First-source lamp and straight/turned relation terms are handled
                // by Dp and the line walk. Keep only G/H on the other inputs.
                // Reuse untouched rows of the solution. For affected rows recompute
                // on rest in the original summation order, never subtract two large
                // almost equal radiance sums. The zero test is exact.
                const auto& rel = *in_.flight_relation;
                const bool reusable = sol.relation_landed.size() == n;
                residual_landed = sol.relation_landed;
                residual_landed.resize(n);
                long landing_mac = 0;
                std::vector<unsigned char> touched(n);
                for (size_t j = 0; j < n; ++j)
                    touched[j] = incident[j].x != 0 || incident[j].y != 0 || incident[j].z != 0;
                // Each output has its own ordered sum. Only the integer
                // count of active terms is reduced across the host team.
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : landing_mac) if(split_flight() && !std::getenv("BOLT_READ_SERIAL_PREP"))
                for (int o = rel.entries; o < rel.unknowns; ++o) {
                    const int start = rel.col_start[o], end = rel.col_start[o + 1];
                    if (reusable && std::none_of(rel.col_in.begin() + start, rel.col_in.begin() + end,
                                                 [&](int j) { return touched[j]; }))
                        continue;
                    Colour sum{};
                    for (int k = start; k < end; ++k) {
                        const int j = rel.col_in[k];
                        const Colour v = sol.u[j] + sol.xu[j] - incident[j];
                        if (v.x != 0 || v.y != 0 || v.z != 0) {
                            sum = sum + rel.col_weight[k] * v;
                            ++landing_mac;
                        }
                    }
                    residual_landed[o] = sum;
                }
                build_stats_.row_entries += mac + landing_mac;
                directional_.resize(carrier_.count());
                for (size_t j = 0; j < n; ++j) {
                    tail[j] = (tail[j] - sol.first_rel[j]) + sol.after_first[j];
                }
                // A zero sample sum alone does not exclude an unresolved caustic.
                flight_no_turns_ =
                    std::all_of(tail.begin(), tail.end(), [](Colour v) { return v.x == 0 && v.y == 0 && v.z == 0; });
                for (int c = 0; flight_no_turns_ && c < carrier_.count(); ++c) {
                    const auto& a = carrier_.cell(c).abilities;
                    flight_no_turns_ =
                        a.has(Ability::EMPTY) || (a.has(Ability::PASSES_UNCHANGED) && a.has(Ability::DIFFUSE_SUPPORT));
                }
            }
        }
        const bool concurrent = read2::enabled() && split_flight();
        if (concurrent)
            table->by_arrival.resize(carrier_.count());
        const auto prepare = [&](int c, SurfaceTable& dest, FitWork& local, long long& products) {
            const auto& ab = carrier_.cell(c).abilities;
            if (!ab.has(Ability::SURFACE_CUBATURE) || !ab.surface_cubature)
                return;
            if (!in_.solution || size_t(c) >= in_.solution->products.size())
                return;
            const auto& p = in_.solution->products.at(c);
            const bool complement = flight();
            if (complement && (!ab.has(Ability::FLIGHT_PARTITION) || size_t(c) >= in_.solution->flight_local.size() ||
                               !in_.solution->flight_local[c]))
                return;
            const auto field = p.find(complement ? "scattered_arrival" : ARRIVAL_FIELD);
            const auto slopes = p.find(complement ? "scattered_slopes" : "slopes");
            if (field == p.end() || slopes == p.end() || field->second.empty() ||
                slopes->second.size() != 2 * field->second.size())
                return;
            const std::vector<Colour> empty;
            const auto& mean = !complement && p.count("diffuse_exit_mean") ? p.at("diffuse_exit_mean") : empty;
            std::vector<Colour> base, grad;
            if (split_flight()) {
                const auto& priv = in_.scene->numbering.private_first.at(c);
                if (!ab.separate_tail || priv.size() != 1 || tail.empty() || size_t(priv.front()) > tail.size() ||
                    field->second.size() > tail.size() - size_t(priv.front()))
                    return;
                base = field->second;
                ab.separate_tail(std::span<const Colour>(tail).subspan(priv.front(), base.size()), base, grad);
                if (ab.directional_landed) {
                    auto& d = directional_[c];
                    d.leaving = ab.directional_landed(
                        std::span<const Colour>(residual_landed).subspan(priv.front(), base.size()));
                    if (!d.leaving.empty()) {
                        d.arriving = base;
                        if (ab.project_directions) {
                            d.projection = ab.project_directions(base, d.leaving);
                            products += d.projection.products;
                        }
                    }
                }
            }
            if (concurrent)
                table->by_arrival[c].resize(field->second.size());
            for (const auto& chart : ab.surface_cubature(split_flight() ? base : field->second,
                                                         split_flight() ? grad : slopes->second, mean)) {
                SurfaceTable::Fit fit;
                if (!fit.build(chart, local)) {
                    continue;
                }
                const auto& stored = dest.charts.emplace(std::make_pair(c, chart.id), std::move(fit)).first->second;
                for (auto j : chart.arrivals) {
                    if (concurrent && size_t(j) < table->by_arrival[c].size()) {
                        auto& slot = table->by_arrival[c][j];
                        if (!slot)
                            slot = &stored;
                    } else {
                        dest.terms.emplace(std::make_pair(c, j), &stored);
                    }
                }
            }
        };
        // The cells are independent (a cell writes its own directional slot, its charts and its terms, published in cell order below): the Flight reader makes
        // them on the host team whether or not the device read is on; the result is the serial loop's (BOLT_READ_SERIAL_PREP=1: one thread, for a comparison).
        const bool parallel_cells = concurrent || (split_flight() && !std::getenv("BOLT_READ_SERIAL_PREP"));
        if (parallel_cells) {
            // A cell writes its own directional slot. Publish chart nodes in cell order.
            // map::merge keeps the addresses stored in terms stable.
            struct Cell {
                SurfaceTable data;
                FitWork cost;
                long long products = 0;
                std::exception_ptr error;
            };
            std::vector<Cell> cells(carrier_.count());
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < carrier_.count(); ++c) {
                auto& x = cells[c];
                try {
                    prepare(c, x.data, x.cost, x.products);
                } catch (...) {
                    x.error = std::current_exception();
                }
            }
            for (auto& x : cells) {
                if (x.error) std::rethrow_exception(x.error);
                table->charts.merge(x.data.charts);
                table->terms.merge(x.data.terms);
                projection_mac += x.products;
                work.nodes += x.cost.nodes;
                work.links += x.cost.links;
                work.rotations += x.cost.rotations;
                work.operations += x.cost.operations;
            }
        } else {
            for (int c = 0; c < carrier_.count(); ++c)
                prepare(c, *table, work, projection_mac);
        }
        if (split_flight()) {
            build_stats_.row_entries += projection_mac;
        }
        build_stats_.spatial_nodes += work.nodes;
        build_stats_.spatial_links += work.links;
        build_stats_.spatial_rotations += work.rotations;
        build_stats_.spatial_operations += work.operations;
        surfaces_ = std::move(table);
    }
    Real Reader::surface_pitch(int c, int id) const {
        if (!surfaces_)
            return 0;
        auto it = surfaces_->charts.find({c, id});
        return it == surfaces_->charts.end() ? 0 : it->second.pitch;
    }
    bool Reader::surface_value(int cell, int j, Vec3 x, Colour& e, ReadStats& stats) const {
        if (!surfaces_)
            return false;
        const SurfaceTable::Fit* fit = nullptr;
        if (size_t(cell) < surfaces_->by_arrival.size() && size_t(j) < surfaces_->by_arrival[cell].size()) {
            fit = surfaces_->by_arrival[cell][j];
        } else {
            auto it = surfaces_->terms.find({cell, j});
            if (it != surfaces_->terms.end())
                fit = it->second;
        }
        if (!fit)
            return false;
        FitWork work;
        bool ok = fit->value(x, e, work);
        stats.spatial_operations += work.operations;
        if (!hybrid()) {
            ++stats.spatial_queries;
            if (ok)
                ++stats.spatial_field;
            else
                ++stats.spatial_rejected;
        }
        return ok;
    }
    namespace xport {
        void Access::surface(const Reader& reader, SurfaceV* out) {
            out->fits.clear();
            out->terms.clear();
            if (!reader.surfaces_) {
                return;
            }
            std::map<const Reader::SurfaceTable::Fit*, int> index;
            for (const auto& [key, fit] : reader.surfaces_->charts) {
                SurfaceFitV f;
                f.cell = key.first;
                f.chart = key.second;
                for (int k = 0; k < 3; ++k) {
                    f.low[k] = fit.grid.low[k];
                    f.size[k] = fit.grid.size[k];
                    f.knots[static_cast<std::size_t>(k)] = fit.metric.coordinates[static_cast<std::size_t>(k)];
                }
                f.pitch = fit.pitch;
                f.origin[0] = fit.origin.x;
                f.origin[1] = fit.origin.y;
                f.origin[2] = fit.origin.z;
                for (const auto& n : fit.grid.nodes) {
                    SurfaceNodeV v;
                    v.mass = n.mass;
                    for (int i = 0; i < 3; ++i) {
                        v.centre[i] = n.centre[i];
                        v.mean[i] = n.mean[i];
                        v.limit[i] = n.limit[i];
                        for (int j = 0; j < 3; ++j) {
                            v.gradient[i][j] = n.gradient[i][j];
                        }
                    }
                    f.nodes.push_back(v);
                }
                index[&fit] = static_cast<int>(out->fits.size());
                out->fits.push_back(std::move(f));
            }
            for (const auto& [key, fit] : reader.surfaces_->terms) {
                out->terms.push_back({key.first, key.second, index.at(fit)});
            }
            // (a Flight reader made by the cells side by side keeps the terms of the arrivals the scattered field indexes in by_arrival, the others in terms:
            // the container's table has both, by (cell, arrival), as the one table a serial reader makes)
            bool by_arrival_used = false;
            for (std::size_t c = 0; c < reader.surfaces_->by_arrival.size(); ++c) {
                for (std::size_t j = 0; j < reader.surfaces_->by_arrival[c].size(); ++j) {
                    if (const auto* fit = reader.surfaces_->by_arrival[c][j]) {
                        out->terms.push_back({static_cast<int>(c), static_cast<int>(j), index.at(fit)});
                        by_arrival_used = true;
                    }
                }
            }
            if (by_arrival_used) {
                std::sort(out->terms.begin(), out->terms.end(), [](const SurfaceTermV& a, const SurfaceTermV& b) {
                    return a.cell != b.cell ? a.cell < b.cell : a.arrival < b.arrival;
                });
            }
        }
    }  // namespace xport
}  // namespace bolt
