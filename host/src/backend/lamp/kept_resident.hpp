#pragma once
#include "kept_policy.hpp"
#include "bolt/core/gpu_fast.hpp"
#include <future>
#include <span>
#include <bit>
#include "kept_columns.hpp"
#include "bolt/backend/lamp/host_timeline.hpp"
#include "kept_wave.hpp"
#include "kept_replay.hpp"
#ifdef BOLT_KEPT_RESIDENT
#include "src/kept/relation/kept_wave_fast.hpp"
#include "src/kept/relation/sweep_publish.hpp"
#endif

namespace bolt::lamp_detail {
    inline bool split_requested() {
        const char* s = std::getenv("BOLT_GPU_KEPT4");
        return s && *s == '1';
    }

    inline bool resident_requested() {
        const char* s = gpu_setting("BOLT_GPU_KEPT3");
        return split_requested() || (s && (*s == '1' || std::strcmp(s, "pilot") == 0));
    }

#ifdef BOLT_KEPT_RESIDENT
    struct Resident {
        std::shared_ptr<resident::State> state;
        std::future<resident::Output> pilot_run;
        // A frontier pass starts before the caller has its retry map. Deliver
        // private records as soon as they are queued, and the estimator when
        // its active-origin mapping has been assembled.
        std::future<void> staged_sources;
        std::promise<resident::Estimate> resume_estimate;
        std::shared_ptr<resident::SourcePipeline> pipeline;
        std::vector<resident::ShareCell> share_cells;
        std::vector<int> base;
        void stage_sources(const Carrier& carrier, const AssembledScene& scene, const Operators& ops,
                           const std::vector<char>& selected, WaveTables& tables, std::uint64_t stream,
                           const std::vector<std::unique_ptr<SubCells>>& sub, std::shared_future<void> ready) {
            base.resize(carrier.count() + 1);
            for (int c = 0; c < carrier.count(); ++c) {
                const auto& part = ops.parts[c];
                base[c + 1] = base[c];
                if (selected[c] && carrier.cell(c).rays.leaving && !scene.numbering.private_first[c].empty() && part &&
                    !part->sets.empty())
                    base[c + 1] += part->sets[0].count;
            }
            tables.cell_ready = [this, &tables, &scene, &ops, &sub, ready, stream,
                                 cut = numerics().walk_cut_weight](int c, WaveTables::Cell& t) {
                const auto& h = t.support;
                const int count = base[c + 1] - base[c];
                const bool eligible =
                    count && t.device && !h.fog.sigma && !h.fog.sheet && !h.mask.factor && !h.leaving.empty();
                if (!eligible && !packing_scene)
                    return;
                if (ready.valid())
                    ready.get();
                const auto& outputs = scene.numbering.out_global[c];
                if ((!sub[c] || outputs.empty()) && !packing_scene)
                    return;
                std::vector<resident::SourceGrid> grid(scene.cell_entries[c].pieces.size());
                for (int i = 0; i < int(grid.size()); ++i) {
                    if (!sub[c])
                        continue;
                    grid[i].median = sub[c]->median(i);
                    if (packing_scene) {
                        const auto group = scene.cell_entries[c].out_group[i];
                        if (!group.count)
                            continue;
                        auto& g = grid[i];
                        for (int k = 0; k < group.count; ++k)
                            g.receiver += ops.spread[outputs[group.first + k]];
                        g.receiver /= Real(group.count);
                        const auto m = sub[c]->measure(true, group.first);
                        for (int k = 0; k < SUB_CELLS; ++k)
                            g.quarter[k % 4] += m[k];
                        const auto& cuts = sub[c]->grid(i, 2);
                        std::copy_n(cuts.measure.begin(), 4, g.measure);
                        continue;
                    }
                    const auto& q = sub[c]->quarters(i);
                    std::copy(q.begin(), q.end(), grid[i].measure);
                }
                std::vector<Real> receivers;
                receivers.reserve(outputs.size());
                for (int out : outputs)
                    receivers.push_back(ops.spread[out]);
                if (packing_scene) {
                    const auto prev = share_cells.empty() ? resident::ShareCell{} : share_cells.back();
                    share_cells.push_back({packing_scene->put(grid), packing_scene->put(receivers),
                                           prev.piece_base + prev.piece_count, prev.out_base + prev.out_count,
                                           int(grid.size()), int(outputs.size())});
                    if (!eligible || !sub[c] || outputs.empty())
                        return;
                }
                resident::stage_cell(pipeline, base.back(), base[c], std::min(count, int(h.leaving.size())), c,
                                     scene.numbering.private_first[c][0], stream,
                                     tables.geometry ? tables.geometry->view().cells : nullptr, *t.device, h, grid,
                                     outputs, receivers, cut, packing_scene ? &share_cells.back() : nullptr);
                // Keep support until binding selects the split path. Small
                // non-sweep scenes still need it for ordinary placement.
            };
        }
        resident::Publication publication;
        resident::EventBatch pilot_events;
        EventShares* retry_table = nullptr;
        std::function<void(resident::EventBatch&)> frontier;
        struct DevicePassHold {
            std::shared_ptr<resident::Entry> rows;
            std::shared_ptr<resident::Result> results;
            std::shared_ptr<int> active;
            int n = 0, folded_rows = 0;
            resident::sweep::PassDeviceOutput view() const {
                return {rows.get(), results.get(), active.get(), n, folded_rows};
            }
        };
        DevicePassHold pilot_hold, final_hold;
        const resident::Origin* dev_all_origins = nullptr;
        std::vector<char> dev_resolved;
        std::vector<char> dev_touched;
        // A single prepared sweep can enumerate the residue without walking
        // all public and private unknowns again after the device has finished.
        bool sparse_tail = false;
        std::vector<size_t> retries, staged, patches;
        KeptLedger staged_ledger;
        const Real* entry_measure = nullptr;
        const char* incoming_entries = nullptr;
        const int* column_start = nullptr;
        const resident::Entry* column_entries = nullptr;
        size_t column_count = 0;
        size_t device_unknowns = 0;
        void prepare_ledger(size_t n) {
            auto& l = staged_ledger;
            std::vector<Colour>* fields[] = {&l.emitted,    &l.dropped, &l.absorbed, &l.cut,
                                             &l.unresolved, &l.sink,    &l.lost,     &l.laid_in};
            for (auto* field : fields)
                field->resize(n);
        }
        void record_ledger(const Columns& output, size_t w, int g) {
            auto& l = staged_ledger;
            if (l.emitted.empty())
                return;
            l.emitted[g] = output.kept[w] + output.dropped[w];
            l.dropped[g] = output.dropped[w];
            l.absorbed[g] = output.absorbed[w];
            l.cut[g] = output.cut[w];
            l.unresolved[g] = output.unresolved[w];
            l.sink[g] = output.sink[w];
            l.lost[g] = output.lost[w];
            l.laid_in[g] = output.laid[w];
        }
        std::shared_ptr<kept_wave_fast::State> fast_state;
        std::vector<size_t> slots;
        std::vector<resident::Origin> tasks;
        std::vector<int> causes;
        std::vector<unsigned char> priority;
        long private_count = 0;
        int piece_count = 0;
        std::vector<int> piece_offset;
        std::vector<std::vector<ExitRecord>> leave;
        std::vector<std::vector<ExitRecord>> packets;
        std::vector<std::span<const ExitRecord>> spans;
        std::span<const ExitRecord> exits(size_t w) const {
            if (!spans.empty())
                return spans[w];
            return leave[w];
        }
        struct Loss {
            Colour dropped, absorbed, unresolved, lost;
        };
        std::vector<Loss> loss;
        std::vector<std::vector<Real>> shares;
        // A private source needs the front end's fragment polygons and surface probe.
        // Keep the one-time placement wave and its beam pool separate from tracing.
        template <class Origins, class Depart, class Share, class Finish, class Make>
        void sources(const Origins& origins, const std::vector<size_t>& first, Columns& output,
                     std::vector<std::vector<ExitRecord>>& records, std::vector<std::vector<Real>>& leaving,
                     Depart depart, Share share, bool batch, Finish finish, Make make, int per, long& lines,
                     long& answers, long long& issued, const Carrier& carrier, const AssembledScene& scene,
                     WaveTables& tables, std::uint64_t stream) {
            using Clock = std::chrono::steady_clock;
            auto start = Clock::now();
            std::vector<int> index(origins.size(), -1);
            resident::Places in;
            size_t sources = 0;
            in.views.resize(carrier.count());
            // Count by cell, then fill every cell's slice of the packed inputs in parallel.
            const int cells = carrier.count();
            std::vector<char> live(cells, 0), packed_cell(cells, 0);
            std::vector<size_t> point_at(cells + 1, 0), fragment_at(cells + 1, 0), source_at(cells + 1, 0);
            const auto placeable = [&](int c, const auto& t) {
                const auto& support = t.support;
                return t.device && !support.fog.sigma && !support.fog.sheet && per == 1 && !support.leaving.empty() &&
                       !support.mask.factor;
            };
            const auto accepted_patch = [&](int c, const auto& t, const auto& o) {
                const auto& support = t.support;
                if (o.set != 0 || !placeable(c, t) || o.local >= int(support.leaving.size()))
                    return -1;
                const int p = support.leaving[o.local];
                return p < 0 || p >= int(support.patches.size()) ? -1 : p;
            };
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : sources)
            for (int c = 0; c < cells; ++c) {
                if (first[c] == first[c + 1] || origins[first[c + 1] - 1].set < 0)
                    continue;
                live[c] = 1;
                const auto& t = tables.cells[c];
                if (placeable(c, t)) {
                    packed_cell[c] = 1;
                    point_at[c + 1] = t.support.points.size();
                    fragment_at[c + 1] = t.support.fragments.size();
                }
                size_t n = 0;
                for (size_t w = first[c]; w < first[c + 1]; ++w) {
                    if (origins[w].set < 0)
                        continue;
                    ++sources;
                    if (accepted_patch(c, t, origins[w]) >= 0)
                        ++n;
                }
                source_at[c + 1] = n;
            }
            for (int c = 0; c < cells; ++c) {
                point_at[c + 1] += point_at[c];
                fragment_at[c + 1] += fragment_at[c];
                source_at[c + 1] += source_at[c];
            }
            in.points.resize(point_at[cells]);
            in.fragments.resize(fragment_at[cells]);
            in.sources.resize(source_at[cells]);
#pragma omp parallel for schedule(dynamic, 16)
            for (int c = 0; c < cells; ++c) {
                if (!live[c])
                    continue;
                auto& t = tables.cells[c];
                auto& support = t.support;
                const int start = int(fragment_at[c]);
                if (packed_cell[c]) {
                    in.views[c] = answer_device_view(*t.device);
                    const int base = int(point_at[c]);
                    std::copy(support.points.begin(), support.points.end(), in.points.begin() + point_at[c]);
                    size_t k = fragment_at[c];
                    for (auto f : support.fragments) {
                        f.first += base;
                        f.last += base;
                        in.fragments[k++] = f;
                    }
                }
                size_t k = source_at[c];
                for (size_t w = first[c]; w < first[c + 1]; ++w) {
                    const auto& o = origins[w];
                    if (o.set < 0)
                        continue;
                    const int p = accepted_patch(c, t, o);
                    if (p < 0)
                        continue;
                    const auto& patch = support.patches[p];
                    index[w] = int(k);
                    in.sources[k++] = {c,          o.global,  o.local, p, start + patch.first, start + patch.last,
                                       patch.side, patch.area};
                }
                support.release_fragments();
            }
            const auto* projection = std::getenv("BOLT_KEPT4_PROJECT");
            const bool project = projection && *projection == '1';
            resident::Projections packed;
            const auto gathered = Clock::now();
            tables.await_tables();
            auto probes = resident::place(in, stream, tables.geometry->view().cells, project ? &packed : nullptr);
            const auto placed = Clock::now();
            long retried = 0;
            auto status = [&](size_t w) {
                if (index[w] < 0)
                    return int(resident::Retry);
                return project ? packed.status[index[w]] : probes[index[w]].kind;
            };
            auto projected = [&](size_t w) { return project && status(w) < 0; };
            std::vector<std::vector<ExitRecord>> pending(batch ? carrier.count() : 0);
            long accepted = 0;
            const auto* flatten = std::getenv("BOLT_KEPT4_FLAT_EXITS");
            const bool flat = flatten && *flatten == '1';
            if (flat) {
                packets.resize(carrier.count());
                spans.resize(origins.size());
            } else
                leave.resize(origins.size());
            loss.resize(origins.size());
            const auto distribute = [&](int c, std::vector<ExitRecord>& pool) {
                size_t i = 0, live = 0;
                for (size_t w = first[c]; w < first[c + 1]; ++w) {
                    const auto begin = live;
                    for (size_t j = 0, n = records[w].size() + size_t(projected(w)); j < n; ++j) {
                        auto& rec = pool[i++];
                        const Real r = leaving[c][rec.out_local];
                        if (r > 0) {
                            rec.p.weight = r * rec.p.weight;
                            if (flat) {
                                if (live != i - 1)
                                    pool[live] = std::move(rec);
                                ++live;
                            } else
                                leave[w].push_back(std::move(rec));
                        }
                    }
                    if (flat && live > begin)
                        spans[w] = {pool.data() + begin, live - begin};
                    std::vector<ExitRecord>().swap(records[w]);
                }
                if (flat) {
                    pool.resize(live);
                    packets[c] = std::move(pool);
                }
            };
            std::exception_ptr failure;
            double depart_ms = 0, make_ms = 0, first_ms = 0, pool_ms = 0;
#pragma omp parallel reduction(+ : lines, answers, issued, accepted, retried, depart_ms)                               \
    reduction(max : make_ms, first_ms, pool_ms)
            {
                const auto m0 = Clock::now();
                auto f = make();
                const auto m1 = Clock::now();
                make_ms = std::chrono::duration<double, std::milli>(m1 - m0).count();
#pragma omp for schedule(dynamic, 32)
                for (long w = 0; w < long(origins.size()); ++w) {
                    if (origins[w].set < 0)
                        continue;
                    try {
                        if (status(w) == resident::Retry) {
                            const auto t0 = Clock::now();
                            answers += depart(*f, w, issued);
                            depart_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                            ++retried;
                        } else {
                            const int kind = status(w);
                            const auto& o = origins[w];
                            ++accepted;
                            ++answers;
                            issued += 2;  // surface probe and the first LEAVE answer
                            if (kind == resident::Dropped)
                                output.dropped[w] = {1, 1, 1};
                            else if (kind == resident::Absorbed)
                                output.absorbed[w] = {1, 1, 1};
                            else if (!project) {
                                const auto& probe = probes[index[w]];
                                const auto& cell = carrier.cell(o.cell);
                                auto& rec = records[w].emplace_back();
                                auto& p = rec.p;
                                p.at = Packet::At::LEAVE;
                                p.cell = p.home = o.cell;
                                p.point = cell.placement.to_world(probe.point);
                                p.direction = cell.placement.to_world_direction(probe.direction);
                                p.weight = {1, 1, 1};
                                const auto key = mix64(mix64(0x4c4541564e47ULL ^ stream) ^ std::uint64_t(o.global));
                                p.key = mix64(key ^ 1ULL);
                                p.cut_at = numerics().walk_cut_weight;
                                p.history = PathHistory::STRAIGHT;
                                rec.face = probe.face;
                                rec.st = probe.st;
                                rec.out_local = probe.out;
                                rec.out = scene.numbering.out_global[o.cell][probe.out];
                                rec.local_direction = probe.direction;
                                rec.in_face = int(cell.geometry.faces.size());
                            }
                        }
                        lines += per;
                        loss[w] = {output.dropped[w], output.absorbed[w], output.unresolved[w], output.lost[w]};
                    } catch (...) {
#pragma omp critical(kept_source_error)
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
                const auto m2 = Clock::now();
                first_ms = std::chrono::duration<double, std::milli>(m2 - m1).count();
#pragma omp for schedule(dynamic, 1)
                for (int c = 0; c < int(first.size()) - 1; ++c) {
                    if (first[c + 1] == first[c] || origins[first[c + 1] - 1].set < 0)
                        continue;
                    try {
                        std::vector<ExitRecord> pool;
                        if (project) {
                            size_t n = 0;
                            for (size_t w = first[c]; w < first[c + 1]; ++w)
                                n += records[w].size() + size_t(projected(w));
                            pool.reserve(n);
                        }
                        for (size_t w = first[c]; w < first[c + 1]; ++w) {
                            if (projected(w)) {
                                const auto& x = packed.passed[~status(w)];
                                auto& rec = pool.emplace_back();
                                auto& p = rec.p;
                                p.at = Packet::At::LEAVE;
                                p.cell = p.home = c;
                                p.point = x.point;
                                p.direction = x.direction;
                                p.weight = {1, 1, 1};
                                p.key = x.key;
                                p.cut_at = numerics().walk_cut_weight;
                                p.history = PathHistory::STRAIGHT;
                                rec.face = x.face;
                                rec.st = x.st;
                                rec.out_local = x.out;
                                rec.out = scene.numbering.out_global[c][x.out];
                                rec.local_direction = x.local;
                                rec.in_face = int(carrier.cell(c).geometry.faces.size());
                            }
                            for (auto& x : records[w])
                                pool.push_back(std::move(x));
                        }
                        share(c, pool);
                        if (batch)
                            pending[c] = std::move(pool);
                        else
                            distribute(c, pool);
                    } catch (...) {
#pragma omp critical(kept_source_error)
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
                pool_ms = std::chrono::duration<double, std::milli>(Clock::now() - m2).count();
            }
            if (failure)
                std::rethrow_exception(failure);
            const auto looped = Clock::now();
            if (batch) {
                finish();
#pragma omp parallel for schedule(dynamic, 1)
                for (int c = 0; c < carrier.count(); ++c) {
                    if (first[c + 1] == first[c] || origins[first[c + 1] - 1].set < 0)
                        continue;
                    try {
                        distribute(c, pending[c]);
                    } catch (...) {
#pragma omp critical(kept_source_error)
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
                if (failure)
                    std::rethrow_exception(failure);
            }
            shares = leaving;
            auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
            std::printf("GPU_KEPT3 sources=%ld/%zu private_source_ms=%.3f\n", accepted, sources,
                        ms(Clock::now() - start));
            std::printf(
                "KEPT_SOURCE_PHASES gather_ms=%.3f place_ms=%.3f loop_ms=%.3f retried=%ld depart_thread_ms=%.3f "
                "batch_ms=%.3f make_max_ms=%.3f origins_max_ms=%.3f pools_max_ms=%.3f\n",
                ms(gathered - start), ms(placed - gathered), ms(looped - placed), retried, depart_ms,
                ms(Clock::now() - looped), make_ms, first_ms, pool_ms);
        }
        std::vector<char> field_only;
        // GPU roots are already complete. Retain only live exits for the
        // final pass and for the host's uncommon continuation fallback.
        template <class Origins>
        void collect_roots(const Origins& origins, const std::vector<size_t>& first, Columns& output,
                           std::vector<std::vector<Real>>& leaving, const Carrier& carrier, const AssembledScene& scene,
                           long& lines, long& answers, long long& issued) {
            std::vector<int> status;
            if (staged_sources.valid())
                staged_sources.get();
            auto roots = resident::finish_cells(*state, std::move(pipeline), status);
            field_only.resize(origins.size());
            spans.resize(origins.size());
            packets.resize(1);
            packets[0].reserve(roots.size());
            std::vector<resident::Departure> departures;
            std::vector<size_t> start(carrier.count());
            for (int c = 0; c < carrier.count(); ++c)
                start[c] = first[c] + scene.cell_entries[c].in_count();
            for (const auto& root : roots) {
                const auto& x = root.exit;
                const int c = root.cell;
                const size_t w = start[c] + root.local;
                const auto& o = origins.at(w);
                if (o.cell != c || o.set != 0 || o.local != root.local)
                    throw std::logic_error("private root numbering");
                if (leaving[c].empty())
                    leaving[c].resize(scene.numbering.out_global[c].size());
                leaving[c][x.out] = root.share;
                auto& rec = packets[0].emplace_back();
                auto& p = rec.p;
                p.at = Packet::At::LEAVE;
                p.cell = p.home = c;
                p.point = x.point;
                p.direction = x.direction;
                p.weight = {root.share, root.share, root.share};
                p.key = x.key;
                p.cut_at = numerics().walk_cut_weight;
                p.history = PathHistory::STRAIGHT;
                rec.face = x.face;
                rec.st = x.st;
                rec.out_local = x.out;
                rec.out = scene.numbering.out_global[c][x.out];
                rec.local_direction = x.local;
                rec.in_face = int(carrier.cell(c).geometry.faces.size());
                spans[w] = {&rec, 1};
                append(w, o, tasks, departures);
            }
            long inactive = 0;
#pragma omp parallel for reduction(+ : inactive)
            for (long w = 0; w < long(origins.size()); ++w) {
                const auto& o = origins[w];
                if (o.set < 0 || !spans[w].empty())
                    continue;
                field_only[w] = output.complete[w] = true;
                ++inactive;
                const int kind = o.set == 0 && o.local < base[o.cell + 1] - base[o.cell]
                                     ? status[base[o.cell] + o.local]
                                     : resident::Retry;
                if (kind == resident::Dropped)
                    output.dropped[w] = {1, 1, 1};
                if (kind == resident::Absorbed)
                    output.absorbed[w] = {1, 1, 1};
                record_ledger(output, w, o.global);
            }
            private_count += inactive;
            lines += private_count;
            answers += private_count;
            issued += 2 * private_count;
            shares = leaving;
            if (!pilot_run.valid())
                resident::append_private(*state, tasks, departures);
        }
        void restore(Columns& c, std::vector<std::vector<Real>>& leaving) {
            leaving = std::move(shares);
            for (size_t w = 0; w < loss.size(); ++w)
                if (!c.complete[w]) {
                    c.dropped[w] = loss[w].dropped;
                    c.absorbed[w] = loss[w].absorbed;
                    c.unresolved[w] = loss[w].unresolved;
                    c.lost[w] = loss[w].lost;
                }
        }
        template <class O>
        void append(size_t w, const O& o, std::vector<resident::Origin>& target,
                    std::vector<resident::Departure>& departures) {
            ++private_count;
            resident::Origin t{o.cell, o.global, -2, int(departures.size()), 0, {}, {}};
            for (const auto& rec : exits(w)) {
                const auto& p = rec.p;
                departures.push_back(
                    {p.point, p.direction, p.weight, rec.st, p.key, p.cut_at, rec.face, rec.out, p.turned});
                t.mass = t.mass + p.weight;
            }
            t.end = int(departures.size());
            slots.push_back(w);
            target.push_back(t);
        }
        template <class Origins> void finish_private(const Origins& origins) {
            std::vector<resident::Departure> departures;
            for (size_t w = 0; w < origins.size(); ++w)
                if (origins[w].set >= 0)
                    append(w, origins[w], tasks, departures);
            resident::append_private(*state, tasks, departures);
        }
        template <class Origins, class Exits, class Generate>
        void prepare(const Carrier& carrier, const AssembledScene& scene, const Operators& ops, const Origins& origins,
                     const Exits& columns, Generate seeds, const KeptCounts& counts, WaveTables& tables,
                     std::future<void>* binding = nullptr) {
            using namespace resident;
            Input in;
            if (binding) {
                slots.reserve(origins.size());
                in.origins.reserve(origins.size());
            }
            in.cfg = {
                counts.stream,      numerics().walk_cut_weight, counts.max_steps, counts.max_events,
                counts.event_depth, counts.want_flight,         counts.l_d,       int(numerics().glass_chain_budget)};

            in.entry_count = scene.numbering.entry_count;
            const auto& num = scene.numbering;
            int pieces = 0;
            for (int c = 0; c < carrier.count(); ++c) {
                Meta m{};
                m.in = int(in.map.size());
                in.map.insert(in.map.end(), num.in_global[c].begin(), num.in_global[c].end());
                m.out = int(in.map.size());
                in.map.insert(in.map.end(), num.out_global[c].begin(), num.out_global[c].end());
                m.base =
                    c < int(num.private_first.size()) && !num.private_first[c].empty() ? num.private_first[c][0] : -1;
                m.pieces = pieces;
                piece_offset.push_back(pieces);
                pieces += int(scene.cell_entries[c].pieces.size());
                in.cells.push_back(m);
            }
            piece_count = pieces;
            prepare_part("  gpu.prepare: cells, map");
            std::vector<std::pair<int, int>> ranges(pieces, {-1, -1});
            for (size_t w = 0; w < origins.size(); ++w) {
                const auto& o = origins[w];
                if (o.set >= 0) {
                    if (!binding && !packing_scene)
                        append(w, o, in.origins, in.departures);
                    continue;
                }
                if (ops.built[o.cell] || columns[o.cell].empty() || !ops.parts[o.cell]->first_rays) {
                    if (packing_scene)
                        retries.push_back(w);
                    continue;
                }
                resident::Origin t{
                    o.cell, o.global, -1, int(in.seeds.size()), 0, {}, ops.parts[o.cell]->first_rays->at(o.local)};
                const auto& column = columns[o.cell][o.local];
                for (const auto& e : column)
                    t.mass = t.mass + e.second;
                if (!column.empty() || t.rays.x != 0 || t.rays.y != 0 || t.rays.z != 0) {
                    auto ref = scene.cell_entries[o.cell].in_ref[o.local];
                    t.face = scene.cell_entries[o.cell].pieces[ref.piece].face;
                    t.square = ref.square;
                    auto& range = ranges[in.cells[o.cell].pieces + ref.piece];
                    if (range.first < 0) {
                        range.first = int(in.seeds.size());
                        seeds(o.cell, ref.piece, in);
                        range.second = int(in.seeds.size());
                    }
                    t.begin = range.first;
                    t.end = range.second;
                } else
                    t.begin = t.end = 0;
                slots.push_back(w);
                in.origins.push_back(t);
            }
            prepare_part("  gpu.prepare: origins, seeds");
            if (binding)
                binding->get();
            if (packing_scene) {
                auto& image = *packing_scene;
                const auto* packed_route = std::getenv("BOLT_KEPT_PACKED_ROUTE");
                in.packed_route = packed_route && *packed_route == '1';
                std::vector<answer_kernel::LeafCandidate> route_leaves;
                std::vector<answer_kernel::FaceCandidate> route_faces;
                std::vector<std::array<size_t, 2>> route_start;
                if (in.packed_route) {
                    size_t leaves = 0, faces = 0;
                    for (const auto& cell : tables.cells) {
                        if (cell.host) {
                            leaves += cell.host->members.size();
                            faces += cell.host->in_face.size();
                        }
                    }
                    route_leaves.reserve(leaves);
                    route_faces.reserve(faces);
                    route_start.reserve(tables.cells.size());
                    for (const auto& cell : tables.cells) {
                        route_start.push_back({route_leaves.size(), route_faces.size()});
                        if (!cell.host)
                            continue;
                        for (const int id : cell.host->members) {
                            const auto& pc = cell.host->pieces[id];
                            route_leaves.push_back({pc.p, id, pc.plane});
                        }
                        for (const int id : cell.host->in_face) {
                            const auto& pc = cell.host->pieces[id];
                            route_faces.push_back({pc.st, id, pc.flags});
                        }
                    }
                    image.plan_vectors(route_leaves, route_faces);
                }
                const auto* device_tail = std::getenv("BOLT_KEPT_SWEEP_DEVICE_T3");
                const bool measure = device_tail && *device_tail == '1';
                const auto* patch_device = std::getenv("BOLT_KEPT_T3_PATCH_DEVICE");
                const bool prepare_patches = measure && patch_device && *patch_device == '1';
                std::vector<int> column_offsets;
                std::vector<Entry> column_rows;
                if (measure)
                    image.plan(num.entry_count * sizeof(Real));
                if (prepare_patches) {
                    image.plan(num.unknown_count * sizeof(char));
                    column_offsets.resize(num.entry_count + 1);
                    std::vector<std::pair<int, Colour>> sorted;
                    for (int g = 0; g < num.entry_count; ++g) {
                        column_offsets[g] = int(column_rows.size());
                        const int c = num.cell_of[g];
                        if (num.side_of[g] != SIDE_IN || columns[c].empty())
                            continue;
                        sorted = columns[c][num.local_of[g]];
                        std::stable_sort(sorted.begin(), sorted.end(),
                                         [](const auto& a, const auto& b) { return a.first < b.first; });
                        for (const auto& [out, weight] : sorted) {
                            if (int(column_rows.size()) > column_offsets[g] && column_rows.back().key() == out)
                                column_rows.back().weight = column_rows.back().weight + weight;
                            else
                                column_rows.push_back({unsigned(out), weight});
                        }
                    }
                    column_offsets.back() = int(column_rows.size());
                    image.plan_vectors(column_offsets, column_rows);
                    if (std::getenv("BOLT_KEPT_SWEEP_LOG"))
                        std::printf("T3_COLUMN_WIRE bytes=%zu offsets=%zu entries=%zu\n",
                                    column_offsets.size() * sizeof(int) + column_rows.size() * sizeof(Entry),
                                    column_offsets.size(), column_rows.size());
                }
                image.plan_vectors(in.cells, in.map, in.seeds, in.origins, in.fan);
                image.plan(in.origins.size() * sizeof(int));
                image.plan(carrier.count() * sizeof(answer_detail::Fog));
                image.plan(carrier.count() * sizeof(resident::ShareCell));
                for (int c = 0; c < carrier.count(); ++c) {
                    const auto& h = tables.cells[c].support;
                    image.plan_vectors(h.fragments, h.points, h.leaving, h.patches, h.boxes, num.out_global[c]);
                    image.plan(scene.cell_entries[c].pieces.size() * sizeof(resident::SourceGrid));
                    image.plan(num.out_global[c].size() * sizeof(Real));
                }
                prepare_part("  gpu.prepare: plan image");
                resident::plan_probes(carrier.count(), base.back());
                tables.pack_scene();
                prepare_part("  gpu.prepare: pack_scene");
                if (in.packed_route) {
                    const auto* leaves = image.put(route_leaves);
                    const auto* faces = image.put(route_faces);
                    for (size_t c = 0; c < in.cells.size(); ++c) {
                        if (leaves)
                            in.cells[c].route_leaves = leaves + route_start[c][0];
                        if (faces)
                            in.cells[c].route_faces = faces + route_start[c][1];
                    }
                    if (std::getenv("BOLT_KEPT_SWEEP_LOG"))
                        std::printf("KEPT_PACKED_ROUTE leaf_records=%zu face_records=%zu payload_bytes=%zu\n",
                                    route_leaves.size(), route_faces.size(),
                                    route_leaves.size() * sizeof(answer_kernel::LeafCandidate) +
                                        route_faces.size() * sizeof(answer_kernel::FaceCandidate));
                }
                if (measure) {
                    std::vector<Real> weights(num.entry_count);
                    for (const auto& o : origins)
                        if (o.set < 0)
                            weights[o.global] = scene.measure(o.global);
                    entry_measure = image.put(weights);
                }
                if (prepare_patches) {
                    std::vector<char> incoming(num.unknown_count);
                    for (const auto& cell : num.in_global)
                        for (int g : cell)
                            incoming[g] = 1;
                    incoming_entries = image.put(incoming);
                    column_start = image.put(column_offsets);
                    column_entries = image.put(column_rows);
                    column_count = column_rows.size();
                }
            } else
                in.geometry = tables.geometry->view();
            for (int c = 0; c < carrier.count(); ++c) {
                auto& m = in.cells[c];
                const auto& cell = carrier.cell(c);
                if (tables.cells[c].device && cell.declaration.gives != Gives::FIELD_ONLY)
                    m.answer = answer_device_view(*tables.cells[c].device);
                if (tables.cells[c].host && std::getenv("BOLT_GPU_KEPT3_CHECK")) {
                    const auto& pc = tables.cells[c].host->pieces;
                    int flagged = 0;
                    for (const auto& t : pc)
                        flagged += (t.flags & AnswerTables::HOST_MEETING) != 0;
                    if (flagged) {
                        const Vec3 x = cell.placement.to_world(Vec3{});
                        std::printf("GPU_KEPT3 cell=%d origin=%g,%g,%g host_pieces=%d/%zu\n", c, x.x, x.y, x.z, flagged,
                                    pc.size());
                    }
                }
                m.draws = bool(cell.rays.line);
                const auto& support = tables.cells[c].support;
                if (support.fog.sigma > 0 || support.fog.sheet) {
                    in.fogs.resize(carrier.count());
                    in.fogs[c] = support.fog;
                    in.fogs[c].first = int(in.boxes.size());
                    in.boxes.insert(in.boxes.end(), support.boxes.begin(), support.boxes.end());
                }
                m.glass = support.glass;
                m.mask = tables.cells[c].support.mask;
                // Glass has two discrete branches and no field-law row.
                // Specialize the immutable answer view once, before upload.
                m.traceable = m.answer.covered && m.answer.formula;
                if (m.glass.ior > 0 || support.fog.sheet)
                    m.answer.formula = false;
            }
            prepare_part("  gpu.prepare: image puts, views");
            tables.await_tables();
            prepare_part("  gpu.prepare: await tables");
            in.split = split_walk_for(origins.size());
            std::printf("KEPT_POLICY origins=%zu threshold=%zu split=%d\n", origins.size(), split_threshold(),
                        int(in.split));
            if (kept_wave_fast::requested())
                fast_state = kept_wave_fast::upload(in);
            else
                state = upload(in);
            prepare_part("  gpu.prepare: upload (Input)");
            tasks = std::move(in.origins);
            if (binding || packing_scene) {
                // Keep all public slots first. The pilot active list below
                // will have exactly this prefix, followed by private exits.
                std::vector<int> active;
                for (int i = 0; i < int(tasks.size()); ++i)
                    if (tasks[i].face >= 0 || tasks[i].begin != tasks[i].end)
                        active.push_back(i);
                if (packing_scene) {
                    if (!pipeline || active.empty())
                        throw std::runtime_error("no eligible pilot sources");
                    resident::prepare_pilot(*state, active, int(tasks.size()), pipeline, share_cells);
                } else
                    resident::start_public(*state, active);
            }
        }

        template <class Origins, class Exits>
        void scatter(const Origins& origins, const Exits& columns, const KeptCounts& counts, Columns& output,
                     std::vector<std::vector<EventRecord>>* pilot, std::vector<char>& done, long& lines, long& answers,
                     long long& dispatches, std::vector<std::vector<ExitRecord>>& records, const EventShares* table,
                     StageReplay& replay, std::promise<void>& ready, int workers,
                     const std::function<void()>& publish_base) {
            using namespace resident;
            using Clock = std::chrono::steady_clock;
            auto start = Clock::now();
            std::vector<int> active;
            active.reserve(slots.size());
            if (field_only.empty())
                done.resize(origins.size());
            else
                done = field_only;

            int pilot_stride = 1;
            if (pilot) {
                if (const char* ps = std::getenv("BOLT_KEPT_PILOT_STRIDE"); ps && ps[0] != '\0')
                    pilot_stride = std::max(1, std::atoi(ps));
            }
            int pilot_seen = 0;
            for (int i = 0; i < int(slots.size()); ++i) {
                auto w = slots[i];
                if (!pilot && output.complete[w])
                    continue;
                const auto& t = tasks[i];
                if (t.begin == t.end && t.face < 0) {
                    // No departure and no public incident mass. Placement
                    // already recorded the private source's loss ledger.
                    done[w] = output.complete[w] = true;
                    if (t.face == -1)
                        output.dropped[w] = {1, 1, 1};
                    record_ledger(output, w, origins[w].global);
                } else {
                    if (pilot && pilot_stride > 1 && (pilot_seen++ % pilot_stride) != 0) {
                        done[w] = true;  // Skip in pilot without CPU retry; final will trace on GPU.
                        continue;
                    }
                    active.push_back(i);
                }
            }
            // Pilot lengths are already available in the result headers.
            // Start the likely stragglers first so later refills have work
            // while they finish. Stable within each octave for cell locality.
            if (pilot) {
                const char* order = std::getenv("BOLT_KEPT3_PRIORITY");
                if (order && *order == '1')
                    priority.resize(slots.size());
            } else if (!priority.empty()) {
                size_t offsets[33]{};
                for (int i : active)
                    ++offsets[32 - priority[i]];
                size_t first = 0;
                for (auto& x : offsets) {
                    const size_t n = x;
                    x = first;
                    first += n;
                }
                std::vector<int> ordered(active.size());
                for (int i : active)
                    ordered[offsets[32 - priority[i]]++] = i;
                active.swap(ordered);
            }
            std::vector<Real> shares;
            auto flatten = [&] {
                shares.resize(piece_count);
                for (int i = 0; i < int(piece_offset.size()); ++i) {
                    int end = i + 1 < int(piece_offset.size()) ? piece_offset[i + 1] : piece_count;
                    for (int j = piece_offset[i]; j < end; ++j)
                        shares[j] = table->at(i, j - piece_offset[i]);
                }
                if (std::getenv("BOLT_KEPT_SWEEP_SHARE_LOG")) {
                    std::printf("SWEEP_SHARES count=%zu\n", shares.size());
                    for (int i = 0; i < piece_count; ++i)
                        if (shares[i] > 0)
                            std::printf("SWEEP_SHARE %d %.9g\n", i, double(shares[i]));
                }
            };
            Estimate estimate;
            if (frontier) {
                if (pilot || fast_state)
                    throw std::runtime_error("Deferred survey requires a single sweep");
                shares.resize(piece_count);
                estimate = [&](EventBatch& batch) {
                    batch.ranges.resize(active.size());
                    for (size_t z = 0; z < active.size(); ++z)
                        batch.ranges[z].bundle = origins[slots[active[z]]].global;
                    frontier(batch);
                    flatten();
                    return shares;
                };
            } else if (!pilot)
                flatten();
            std::future<void> prep[4];
            auto on_ready = [&](const auto& results) {
                for (size_t z = 0; z < active.size(); ++z)
                    done[slots[active[z]]] = results[z].reason == Done;
                ready.set_value();
                const auto* early = std::getenv("BOLT_KEPT4_EARLY_MIRROR");
                if (!pilot && early && *early == '1' && publication.pilot) {
                    // Final headers give the exact payload including auxiliary
                    // groups. This is only a capacity estimate for the CPU mirror.
                    size_t count = 0;
                    for (const auto& r : results)
                        if (!r.reason)
                            count += r.count;
                    auto m = publication.mirrors = std::make_shared<Mirrors>();
                    prep[0] = std::async(std::launch::async, [m, count] { m->row_out.resize(count); });
                    prep[1] = std::async(std::launch::async, [m, count] { m->col_in.resize(count); });
                    prep[2] = std::async(std::launch::async, [m, count] { m->row_weight.resize(count); });
                    prep[3] = std::async(std::launch::async, [m, count] { m->col_weight.resize(count); });
                }
            };
            const bool direct = pilot_run.valid();
            if (direct && frontier)
                resume_estimate.set_value(estimate);
            auto result = direct       ? pilot_run.get()
                          : fast_state ? kept_wave_fast::run(*fast_state, active, shares, on_ready)
                                       : resident::run(*state, active, shares, on_ready, estimate);
            const bool device_patches = result.device_tail && column_start;
            if (direct) {
                if (!result.device_tail && result.results.size() != active.size())
                    throw std::logic_error("pilot active origin count");
                if (!result.retry_shares.empty()) {
                    // CPU retry workers wake only after the complete table is visible.
                    auto& table = retry_table->r;
                    table.resize(piece_offset.size());
                    for (size_t c = 0; c < piece_offset.size(); ++c) {
                        const int end = c + 1 < piece_offset.size() ? piece_offset[c + 1] : piece_count;
                        table[c].assign(result.retry_shares.begin() + piece_offset[c],
                                        result.retry_shares.begin() + end);
                    }
                }
                sparse_tail = result.compact_exceptions;
                if (sparse_tail) {
                    const auto count = result.device_tail ? result.delivery.size() : result.exceptions.size();
                    for (size_t j = 0; j < count; ++j) {
                        const int z = result.device_tail ? result.delivery[j].slot : result.exceptions[j];
                        const auto w = slots[active[z]];
                        const auto& r = result.device_tail ? result.delivery[j].result : result.results[z];
                        if (r.reason)
                            retries.push_back(w);
                        else if (r.stopped)
                            staged.push_back(w);
                        else
                            patches.push_back(w);
                    }
                    std::sort(retries.begin(), retries.end());
                    staged.insert(staged.end(), retries.begin(), retries.end());
                    std::sort(staged.begin(), staged.end());
                    if (!device_patches)
                        patches.insert(patches.end(), staged.begin(), staged.end());
                    std::sort(patches.begin(), patches.end());
                    ready.set_value();
                } else
                    on_ready(result.results);
            }
            auto received = Clock::now();
            host_trace::Span delivery_span("result_view_and_vectors");
            if (std::getenv("BOLT_KEPT4_TIMELINE"))
                std::printf("KEPT_MARK %s %lld\n", pilot ? "pilot_scatter" : "final_scatter",
                            (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(received.time_since_epoch())
                                .count());
            const char* dev_pub_env = std::getenv("BOLT_KEPT_DEVICE_PUBLISH");
            const char* sw_env = std::getenv("BOLT_KEPT_SWEEP");
            const bool dev_pub = ((dev_pub_env && *dev_pub_env == '1') || (sw_env && *sw_env == '1')) &&
                                 state && resident::accepts_device_rows(*state) && result.device_rows && result.device_results &&
                                 result.device_active;
            if (dev_pub) {
                auto& hold = pilot ? pilot_hold : final_hold;
                hold.rows = result.device_rows;
                hold.results = result.device_results;
                hold.active = result.device_active;
                hold.n = int(active.size());
                hold.folded_rows = result.folded_rows;
                dev_all_origins = result.device_all_origins;
                if (device_patches && sparse_tail && publish_base)
                    publish_base();
                if (!device_patches) {
                    if (dev_resolved.size() != origins.size())
                        dev_resolved.assign(origins.size(), 0);
                    if (dev_touched.size() != origins.size())
                        dev_touched.assign(origins.size(), 0);
                }
            } else if (result.device_rows) {
                (pilot ? publication.pilot : publication.final) = result.device_rows;
                publication.segments.resize(origins.size());
                const char* aux = std::getenv("BOLT_KEPT4_AUX");
                if (aux && *aux == '1') {
                    publication.crossings.resize(origins.size());
                    publication.incidents.resize(origins.size());
                }
            }
            if (std::getenv("BOLT_GPU_KEPT3_CHECK")) {
                std::vector<int> faults(piece_offset.size());
                for (const auto& r : result.results)
                    if (r.reason == HostPiece)
                        ++faults[r.first];
                for (int cell = 0; cell < int(faults.size()); ++cell)
                    if (faults[cell] >= 100)
                        std::printf("GPU_KEPT3 host_piece cell=%d origins=%d\n", cell, faults[cell]);
            }
            if (pilot && result.event_view) {
                pilot_events.data = result.event_view;
                pilot_events.ranges.resize(origins.size());
            }
            long long reasons[Reasons]{}, seeds[Reasons]{}, total = 0, success = 0;
            const auto& completed = result.counts;
            // Device counts public position samples and private exits separately.
            const long long public_lines = 1LL * completed.lines * counts.l_d * counts.l_d;
            lines += public_lines;
            answers += completed.answers;
            dispatches += completed.dispatches;
            reasons[Done] = completed.completed;
            total = success = seeds[Done] = completed.seeds - completed.lines + public_lines;
            const long deliveries = long(result.device_tail ? result.delivery.size() : active.size());
            delivery_span.next("omp_result_iteration_and_ledger");
            if (std::getenv("BOLT_KEPT3_PROFILE"))
                causes.assign(origins.size(), Unsupported);
#pragma omp parallel for schedule(static) num_threads(workers)                                                         \
    reduction(+ : lines, answers, dispatches, reasons[ : Reasons], seeds[ : Reasons], total, success)
            for (long j = 0; j < deliveries; ++j) {
                const int z = result.device_tail ? result.delivery[j].slot : int(j);
                long k = active[z];
                auto w = slots[k];
                const auto& o = origins[w];
                const auto& t = tasks[k];
                const auto& r = result.device_tail ? result.delivery[j].result : result.results[z];
                if (dev_pub) {
                    if (!device_patches) {
                        dev_resolved[w] = 0;
                        dev_touched[w] = 1;
                    }
                } else {
                    if (result.device_rows)
                        publication.segments[w] = {};
                    if (!publication.crossings.empty()) {
                        publication.crossings[w] = {};
                        publication.incidents[w] = {};
                    }
                }
                if (pilot && !priority.empty())
                    priority[k] = std::bit_width(unsigned(r.steps));
                if (!causes.empty())
                    causes[w] = r.reason;
                ++reasons[r.reason];
                const auto n = (t.end - t.begin) * (o.set >= 0 ? 1 : counts.l_d * counts.l_d);
                seeds[r.reason] += n;
                total += n;
                if (r.reason)
                    continue;
                success += n;
                if (o.set < 0)
                    lines += n;
                dispatches += r.dispatched;
                answers += r.steps;
                output.complete[w] = r.stopped == 0;
                output.kept[w] = t.mass + t.rays;
                if (o.set < 0)
                    output.dropped[w] = Colour{1, 1, 1} - output.kept[w];
                output.absorbed[w] = output.absorbed[w] + r.absorbed;
                output.cut[w] = r.cut;
                output.unresolved[w] = output.unresolved[w] + r.unresolved;
                output.sink[w] = r.sink;
                const bool missing =
                    t.face != -2 && ((t.mass.x > 0 && !(r.sample.x > 0)) || (t.mass.y > 0 && !(r.sample.y > 0)) ||
                                     (t.mass.z > 0 && !(r.sample.z > 0)));
                if (sparse_tail && !r.stopped && !missing) {
                    record_ledger(output, w, o.global);
                    if (!device_patches)
                        dev_resolved[w] = 1;
                    continue;
                }
                const bool device_additive = device_patches && !r.stopped;
                if (o.set < 0 && (!device_additive || counts.want_flight))
                    for (const auto& [out, v] : columns[o.cell][o.local]) {
                        const Colour missing{r.sample.x > 0 ? 0 : v.x, r.sample.y > 0 ? 0 : v.y,
                                             r.sample.z > 0 ? 0 : v.z};
                        if (missing.x != 0 || missing.y != 0 || missing.z != 0) {
                            if (!device_additive)
                                output.rows[w].emplace_back(out, missing);
                            if (counts.want_flight)
                                output.straight_out[w].emplace_back(out, missing);
                        }
                    }
                auto* groups = &output.rows[w];
                std::vector<std::pair<int, Colour>>* by_group[] = {groups, &output.crossings[w], &output.incidents[w],
                                                                   &output.straight[w]};
                const auto slice = result.device_tail ? HostSlice{result.delivery[j].start, r.stopped ? 0 : r.count}
                                   : result.slices.empty() ? HostSlice{r.first, 0}
                                                           : result.slices[z];
                if (dev_pub) {
                    if (r.stopped == 0 && !device_patches) {
                        dev_resolved[w] = missing ? 2 : 1;
                    }
                } else {
                    if (slice.rows)
                        publication.segments[w] = {result.device_rows.get() + r.first, slice.rows};
                    if (slice.crossings)
                        publication.crossings[w] = {result.device_rows.get() + r.first + slice.rows, slice.crossings};
                    if (slice.incidents)
                        publication.incidents[w] = {
                            result.device_rows.get() + r.first + slice.skipped - slice.incidents, slice.incidents};
                }
                const int host_count = r.count - slice.skipped;
                for (int i = 0; i < host_count;) {
                    const auto* segment = result.rows.data() + slice.start;
                    int group = segment[i].group(), end = i + 1;
                    while (end < host_count && segment[end].group() == group)
                        ++end;
                    auto& dest = *by_group[group];
                    if (!dev_pub && result.device_rows && group == Row && !r.stopped && dest.empty()) {
                        publication.segments[w] = {result.device_rows.get() + r.first + i, end - i};
                        i = end;
                        continue;
                    }
                    dest.reserve(dest.size() + end - i);
                    for (; i < end; ++i)
                        dest.emplace_back(segment[i].key(), segment[i].weight);
                }
                for (int i = 0; i < r.stopped; ++i) {
                    const auto& s = result.stopped[r.stop + i];
                    auto& rec = records[w].emplace_back();
                    const auto& x = s.exit;
                    auto& p = rec.p;
                    p.at = Packet::At::LEAVE;
                    p.cell = s.cell;
                    p.home = o.cell;
                    p.direction = x.d;
                    p.point = x.point;
                    p.weight = x.weight;
                    p.key = x.key;
                    p.cut_at = x.cut;
                    p.turned = x.turned;
                    p.held = p.mixed = p.visit_mixed = true;
                    p.one_line = s.one;
                    p.steps = s.steps;
                    p.events = s.events;
                    rec.face = x.face;
                    rec.st = x.st;
                    rec.out = x.out;
                    rec.out_local = s.out_local;
                    rec.in_face = s.in_face;
                    rec.local_direction = s.local;
                }
                if (pilot)
                    replay.save(w, output, records[w], result.event_view ? 0 : r.events);
                if (pilot && result.event_view)
                    pilot_events.ranges[w] = {r.start, r.events, o.global, 0, 0, 0};
                else if (pilot)
                    for (int i = 0; i < r.events; ++i) {
                        const auto& e = result.events[r.start + i];
                        (*pilot)[w].push_back({e.cell, e.piece, o.global, e.st, e.weight});
                    }
            }
            if (std::getenv("BOLT_KEPT4_TIMELINE"))
                std::printf(
                    "KEPT_MARK %s %lld\n", pilot ? "pilot_finish" : "final_finish",
                    (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
                        .count());
            delivery_span.finish();
            for (auto& f : prep)
                if (f.valid())
                    f.get();
            auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
            for (int i = GlassShape; i < Tail; ++i) {
                const auto bucket = i == EventLimit ? Space : i == FogRetry ? Unsupported : Draw;
                reasons[bucket] += reasons[i];
                seeds[bucket] += seeds[i];
            }
            std::printf("GPU_KEPT3 pass=%s origins=%zu private=%ld tasks=%zu lines=%lld/%lld done=%lld "
                        "unsupported=%lld piece=%lld law=%lld channel=%lld draw=%lld wide=%lld space=%lld shared=%lld "
                        "tail=%lld "
                        "host_answer_lines=%lld geometry_lines=%lld draw_lines=%lld capacity_lines=%lld "
                        "rows=%zu events=%zu stops=%zu prepare_ms=%.3f kernel_ms=%.3f sort_ms=%.3f receive_ms=%.3f "
                        "trace_copy_ms=%.3f scatter_ms=%.3f\n",
                        pilot ? "pilot" : "final", origins.size(), private_count, active.size(), success, total,
                        reasons[Done], reasons[Unsupported], reasons[HostPiece], reasons[HostLaw], reasons[Channel],
                        reasons[Draw], reasons[Wide], reasons[Space], reasons[Shared], reasons[Tail],
                        seeds[Unsupported] + seeds[HostPiece] + seeds[HostLaw], seeds[Channel],
                        seeds[Draw] + seeds[Wide] + seeds[Shared], seeds[Space], result.rows.size(),
                        result.events.size(), result.stopped.size(), result.prepare_ms, result.kernel_ms,
                        result.sort_ms, result.receive_ms, ms(received - start), ms(Clock::now() - received));
        }
    };
#endif
}  // namespace bolt::lamp_detail
