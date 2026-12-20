#pragma once
#include "kept_columns.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include <chrono>
#include <cstdlib>
#include <exception>
#include <future>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef BOLT_KEPT_RESIDENT
namespace bolt::lamp_detail {
    // The solve needs both sparse orientations. The walk returns one segment
    // per source. Build CSR directly and transpose into disjoint contiguous
    // source ranges, preserving make_relation's insertion order in each column.
    template <class Origins, class Gather>
    EntryRelation publish(const AssembledScene& scene, const Origins& origins, Columns& c,
                          const std::vector<char>& by_lines, const RelationMaking& made, KeptLedger* ledger,
                          bool flight, const std::vector<std::vector<Real>>& leaving, Gather gather,
                          const resident::Publication& publication) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        EntryRelation r;
        const bool device = !publication.segments.empty();
        const bool auxiliary = !publication.crossings.empty();
        const char* account_setting = std::getenv("BOLT_KEPT4_ACCOUNT");
        const bool handles = device && accept_device_relation;
        const bool account = handles || auxiliary || (device && account_setting && *account_setting == '1');
        const auto& num = scene.numbering;
        const int n = num.unknown_count;
        r.entries = num.entry_count;
        r.unknowns = n;
        r.made = made;
        r.by_lines = by_lines;
        r.tagged = flight;
        std::vector<int> origin(n, -1);
#pragma omp parallel for schedule(static)
        for (int w = 0; w < int(origins.size()); ++w)
            origin[origins[w].global] = w;
        int shards = 1;
#ifdef _OPENMP
        shards = std::min({32, omp_get_max_threads(), std::max(1, (16 << 20) / std::max(1, n))});
#endif
        struct Count {
            int row = 0, incident = 0;
        };
        std::vector<Count> offsets(auxiliary ? 0 : size_t(shards) * n);
        if (ledger) {
            *ledger = {};
            ledger->lines = made.lines;
            ledger->answers = made.answers;
        }
        {
            // Every per-unknown vector is zeroed by its own thread.
            std::vector<std::vector<int>*> starts{&r.row_start, &r.col_start, &r.cross_start, &r.inc_start};
            std::vector<std::vector<Colour>*> colours{&r.kept, &r.lost};
            if (ledger)
                for (auto* p :
                     {&ledger->emitted, &ledger->dropped, &ledger->absorbed, &ledger->cut, &ledger->unresolved,
                      &ledger->sink, &ledger->lost, &ledger->laid_in, &ledger->landed, &ledger->kept})
                    colours.push_back(p);
            const int jobs = int(starts.size() + colours.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (int j = 0; j < jobs; ++j) {
                if (j < int(starts.size()))
                    starts[j]->resize(n + 1);
                else
                    colours[j - starts.size()]->resize(n);
            }
        }
        // Already unique device rows need no second sort. Repeated entries
        // from different beam stages must keep the host gather's tie order.
        auto merge = [&](auto& row) {
            for (size_t i = 1; i < row.size(); ++i)
                if (row[i - 1].first >= row[i].first) {
                    gather(row);
                    break;
                }
        };
        // Contiguous ranges preserve column insertion order. Weight long
        // sparse rows more heavily than empty origins when balancing shards.
        std::vector<int> cuts(shards + 1);
        const char* stage = std::getenv("BOLT_KEPT3_STAGE");
        if (stage && *stage == '1' && shards > 1) {
            std::vector<size_t> work(n + 1);
            for (int g = 0; g < n; ++g) {
                int w = origin[g];
                work[g + 1] = work[g] + 1;
                if (w >= 0)
                    work[g + 1] += 2 * c.rows[w].size() + c.crossings[w].size() + c.incidents[w].size();
            }
            for (int i = 1; i < shards; ++i)
                cuts[i] = int(std::lower_bound(work.begin(), work.end(), work.back() * i / shards) - work.begin());
            cuts[shards] = n;
        } else {
            for (int i = 0; i <= shards; ++i)
                cuts[i] = int(size_t(n) * i / shards);
        }
        auto split = [&](int i) { return cuts[i]; };
#pragma omp parallel for schedule(static)
        for (int j = 0; j < shards; ++j) {
            auto* bins = auxiliary ? nullptr : offsets.data() + size_t(j) * n;
            for (int g = split(j); g < split(j + 1); ++g) {
                int w = origin[g];
                if (w < 0)
                    continue;
                merge(c.rows[w]);
                merge(c.crossings[w]);
                merge(c.incidents[w]);
                merge(c.straight[w]);
                merge(c.straight_out[w]);
                r.row_start[g + 1] = int(c.rows[w].size()) + (device ? publication.segments[w].count : 0);
                r.cross_start[g + 1] = int(c.crossings[w].size());
                if (auxiliary) {
                    r.cross_start[g + 1] += publication.crossings[w].count;
                    r.inc_start[g + 1] = publication.incidents[w].count;
                }
                Colour landed{}, returned{};
                if (!account)
                    for (const auto& [target, value] : c.rows[w]) {
                        if (!device)
                            ++bins[target].row;
                        if (target < num.entry_count && scene.faces.entry_side(target) == SIDE_IN)
                            returned = returned + value;
                        else
                            landed = landed + value;
                    }
                for (const auto& e : c.incidents[w])
                    if (e.first >= num.entry_count) {
                        if (auxiliary)
                            ++r.inc_start[g + 1];
                        else
                            ++bins[e.first].incident;
                    }
                r.kept[g] = c.kept[w];
                r.lost[g] = c.kept[w] - (landed + returned);
                if (ledger) {
                    ledger->emitted[g] = c.kept[w] + c.dropped[w];
                    ledger->dropped[g] = c.dropped[w];
                    ledger->absorbed[g] = c.absorbed[w];
                    ledger->cut[g] = c.cut[w];
                    ledger->unresolved[g] = c.unresolved[w];
                    ledger->sink[g] = c.sink[w];
                    ledger->lost[g] = c.lost[w];
                    ledger->laid_in[g] = c.laid[w];
                    ledger->landed[g] = landed;
                    ledger->kept[g] = c.kept[w];
                }
            }
        }
        const auto shards_done = Clock::now();
        if (auxiliary) {
            for (auto* p : {&r.row_start, &r.cross_start, &r.inc_start})
                std::partial_sum(p->begin(), p->end(), p->begin());
        } else {
#pragma omp parallel for
            for (int g = 0; g < n; ++g) {
                for (int j = 0; j < shards; ++j) {
                    auto b = offsets[size_t(j) * n + g];
                    r.col_start[g + 1] += b.row;
                    r.inc_start[g + 1] += b.incident;
                }
            }
            for (auto* p : {&r.row_start, &r.col_start, &r.cross_start, &r.inc_start}) {
                std::partial_sum(p->begin(), p->end(), p->begin());
            }
        }
        if (device) {
            // Most sources point directly at the pilot or final GPU fold.
            // Replayed or beam-extended sources have complete host segments.
            const auto packed_begin = Clock::now();
            const int nnz = r.row_start.back();
            const char* setting = std::getenv("BOLT_KEPT4_OVERLAP");
            const bool overlap = !handles && setting && *setting == '1';
            // Independent backing storage for the legacy CPU consumers.
            // These tasks never access the segment descriptors or each other.
            if (auto m = publication.mirrors; m && !handles) {
                r.row_out.swap(m->row_out);
                r.row_weight.swap(m->row_weight);
                r.col_in.swap(m->col_in);
                r.col_weight.swap(m->col_weight);
                std::printf("KEPT_MIRROR prepared=%zu actual=%d\n", r.row_out.size(), nnz);
            }
            std::future<void> mirrors[4];
            if (overlap) {
                mirrors[0] = std::async(std::launch::async, [&] { r.row_weight.resize(nnz); });
                mirrors[1] = std::async(std::launch::async, [&] { r.col_weight.resize(nnz); });
                mirrors[2] = std::async(std::launch::async, [&] { r.row_out.resize(nnz); });
                mirrors[3] = std::async(std::launch::async, [&] { r.col_in.resize(nnz); });
            }
            std::vector<char> incoming;
            if (account) {
                incoming.resize(n);
                for (const auto& cell : num.in_global)
                    for (int g : cell)
                        incoming[g] = 1;
            }
            std::vector<resident::SegmentView> segments(n);
            std::vector<size_t> patch_at(n + 1, 0);
            bool modified = false;
#pragma omp parallel for schedule(static) reduction(|| : modified)
            for (int g = 0; g < n; ++g) {
                const int w = origin[g];
                if (w < 0)
                    continue;
                if (publication.segments[w].data)
                    modified = modified || !c.rows[w].empty();
                else
                    patch_at[g + 1] = c.rows[w].size();
            }
            if (modified)
                throw std::logic_error("kept: modified an immutable device segment");
            std::partial_sum(patch_at.begin(), patch_at.end(), patch_at.begin());
            std::vector<resident::Entry> patches(patch_at[n]);
#pragma omp parallel for schedule(static)
            for (int g = 0; g < n; ++g) {
                const int w = origin[g];
                if (w < 0)
                    continue;
                if (const auto view = publication.segments[w]; view.data) {
                    segments[g] = view;
                } else if (!c.rows[w].empty()) {
                    segments[g] = {nullptr, int(patch_at[g])};
                    size_t k = patch_at[g];
                    for (const auto& [target, weight] : c.rows[w])
                        patches[k++] = {unsigned(target), weight};
                }
            }
            if (overlap) {
                for (auto& job : mirrors)
                    job.get();
            } else if (!handles) {
                r.row_out.resize(nnz);
                r.row_weight.resize(nnz);
                r.col_in.resize(nnz);
                r.col_weight.resize(nnz);
            }
            const auto packed_end = Clock::now();
            r.device_g = resident::publish_g(segments, patches, r.row_start, r.row_out.data(), r.row_weight.data(),
                                             r.col_start.data(), r.col_in.data(), r.col_weight.data(), incoming, r.kept,
                                             r.lost.data(), ledger ? ledger->landed.data() : nullptr);
            const auto published = Clock::now();
            if (!account) {
#pragma omp parallel for schedule(static)
                for (int g = 0; g < n; ++g) {
                    if (origin[g] < 0 || !publication.segments[origin[g]].data)
                        continue;
                    Colour landed{}, returned{};
                    for (int i = r.row_start[g]; i < r.row_start[g + 1]; ++i) {
                        int target = r.row_out[i];
                        if (target < num.entry_count && scene.faces.entry_side(target) == SIDE_IN)
                            returned = returned + r.row_weight[i];
                        else
                            landed = landed + r.row_weight[i];
                    }
                    r.lost[g] = r.kept[g] - (landed + returned);
                    if (ledger)
                        ledger->landed[g] = landed;
                }
            }
            auto elapsed = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
            std::printf("KEPT_PUBLISH overlap=%d account=%d prepare_ms=%.3f shards_ms=%.3f mirrors_ms=%.3f "
                        "gpu_and_copy_ms=%.3f totals_ms=%.3f\n",
                        int(overlap), int(account), elapsed(packed_begin - start), elapsed(shards_done - start),
                        elapsed(packed_end - packed_begin), elapsed(published - packed_end),
                        elapsed(Clock::now() - published));
        }
        const auto counted = Clock::now();
        // Each vector owns its allocation. First-touch both orientations
        // concurrently instead of zero-filling all large buffers on one core.
        std::exception_ptr failure;
#pragma omp parallel for schedule(static, 1) if (r.row_start.back() > 65536)
        for (int i = 0; i < 8; ++i) {
            if (handles && (auxiliary || i == 0 || i == 1 || i == 4 || i == 5))
                continue;
            try {
                switch (i) {
                    case 0:
                        r.row_weight.resize(r.row_start.back());
                        break;
                    case 1:
                        r.col_weight.resize(r.col_start.back());
                        break;
                    case 2:
                        r.cross_weight.resize(r.cross_start.back());
                        break;
                    case 3:
                        r.inc_weight.resize(r.inc_start.back());
                        break;
                    case 4:
                        r.row_out.resize(r.row_start.back());
                        break;
                    case 5:
                        r.col_in.resize(r.col_start.back());
                        break;
                    case 6:
                        r.cross_entry.resize(r.cross_start.back());
                        break;
                    case 7:
                        r.inc_in.resize(r.inc_start.back());
                        break;
                }
            } catch (...) {
#pragma omp critical(kept_publish_error)
                if (!failure)
                    failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
        const auto allocated = Clock::now();
        if (auxiliary) {
            // Only host retries and stopped beams supply patches. All regular
            // groups remain in the same immutable pilot/final allocations.
            auto pack = [&](bool incident) {
                const auto& views = incident ? publication.incidents : publication.crossings;
                const auto& host = incident ? c.incidents : c.crossings;
                std::vector<resident::SegmentView> segments(n);
                std::vector<size_t> patch_at(n + 1, 0);
                bool modified = false;
                const auto kept_entry = [&](int key) { return !incident || key >= num.entry_count; };
#pragma omp parallel for schedule(static) reduction(|| : modified)
                for (int g = 0; g < n; ++g) {
                    const int w = origin[g];
                    if (w < 0)
                        continue;
                    if (views[w].data) {
                        modified = modified || !host[w].empty();
                    } else {
                        size_t k = 0;
                        for (const auto& e : host[w])
                            k += kept_entry(e.first);
                        patch_at[g + 1] = k;
                    }
                }
                if (modified)
                    throw std::logic_error("kept: modified auxiliary segment");
                std::partial_sum(patch_at.begin(), patch_at.end(), patch_at.begin());
                std::vector<resident::Entry> patches(patch_at[n]);
#pragma omp parallel for schedule(static)
                for (int g = 0; g < n; ++g) {
                    const int w = origin[g];
                    if (w < 0)
                        continue;
                    if (views[w].data) {
                        segments[g] = views[w];
                    } else if (!host[w].empty()) {
                        segments[g] = {nullptr, int(patch_at[g])};
                        size_t k = patch_at[g];
                        for (auto [key, value] : host[w])
                            if (kept_entry(key))
                                patches[k++] = {unsigned(key), value};
                    }
                }
                // Only the picture reads these groups: with device handles they are
                // published when the picture asks, keeping the row allocations alive.
                auto send = [incident, n, segments = std::move(segments), patches = std::move(patches),
                             rows = std::make_pair(publication.pilot, publication.final)](EntryRelation& r) {
                    if (!incident)
                        r.device_crossings = resident::publish_g(segments, patches, r.cross_start, r.cross_entry.data(),
                                                                 r.cross_weight.data(), nullptr, nullptr, nullptr, {},
                                                                 {}, nullptr, nullptr);
                    else {
                        auto by_source = std::move(r.inc_start);
                        r.inc_start.resize(n + 1);
                        r.device_incidents =
                            resident::publish_g(segments, patches, by_source, nullptr, nullptr, r.inc_start.data(),
                                                r.inc_in.data(), r.inc_weight.data(), {}, {}, nullptr, nullptr);
                    }
                };
                if (!handles) {
                    send(r);
                    return;
                }
                auto before = std::move(r.publish_auxiliary);
                r.publish_auxiliary = [before = std::move(before), send = std::move(send)](EntryRelation& r) mutable {
                    if (before)
                        before(r);
                    send(r);
                };
            };
            const auto p0 = Clock::now();
            if (r.cross_start.back())
                pack(false);
            const auto p1 = Clock::now();
            if (r.inc_start.back())
                pack(true);
            else
                r.inc_start.clear();
            std::printf("KEPT_AUX_PACK crossings=%d incidents=%d cross_ms=%.3f inc_ms=%.3f\n", r.cross_start.back(),
                        r.inc_start.empty() ? 0 : r.inc_start.back(),
                        std::chrono::duration<double, std::milli>(p1 - p0).count(),
                        std::chrono::duration<double, std::milli>(Clock::now() - p1).count());
            std::printf("KEPT_AUX crossings=%zu incidents=%zu\n", r.cross_entry.size(), r.inc_in.size());
        } else {
            if (r.inc_in.empty())
                r.inc_start.clear();
#pragma omp parallel for
            for (int g = 0; g < n; ++g) {
                int row = r.col_start[g], inc = r.inc_in.empty() ? 0 : r.inc_start[g];
                for (int j = 0; j < shards; ++j) {
                    auto& b = offsets[size_t(j) * n + g];
                    const Count here{row, inc};
                    row += b.row;
                    inc += b.incident;
                    b = here;
                }
            }
#pragma omp parallel for schedule(static)
            for (int j = 0; j < shards; ++j) {
                auto* bins = auxiliary ? nullptr : offsets.data() + size_t(j) * n;
                for (int g = split(j); g < split(j + 1); ++g) {
                    int w = origin[g];
                    if (w < 0)
                        continue;
                    int i = r.row_start[g];
                    if (!device)
                        for (const auto& [target, value] : c.rows[w]) {
                            int k = bins[target].row++;
                            r.row_out[i] = target;
                            r.row_weight[i++] = value;
                            r.col_in[k] = g;
                            r.col_weight[k] = value;
                        }
                    i = r.cross_start[g];
                    for (const auto& [target, value] : c.crossings[w]) {
                        r.cross_entry[i] = target;
                        r.cross_weight[i++] = value;
                    }
                    for (const auto& [target, value] : c.incidents[w])
                        if (target >= num.entry_count) {
                            int k = bins[target].incident++;
                            r.inc_in[k] = g;
                            r.inc_weight[k] = value;
                        }
                }
            }
        }
        {
            // Straight entries in origin order, packed by per-origin offsets.
            const size_t m = origins.size();
            std::vector<size_t> in_at(m + 1, 0), out_at(m + 1, 0);
#pragma omp parallel for schedule(static)
            for (long w = 0; w < long(m); ++w) {
                in_at[w + 1] = c.straight[w].size();
                out_at[w + 1] = c.straight_out[w].size();
            }
            std::partial_sum(in_at.begin(), in_at.end(), in_at.begin());
            std::partial_sum(out_at.begin(), out_at.end(), out_at.begin());
            r.straight_inc.resize(in_at[m]);
            r.straight_out.resize(out_at[m]);
            bool scaled = false;
            for (const auto& l : leaving)
                scaled = scaled || !l.empty();
            if (scaled)
                r.exit_scale.assign(num.entry_count, 1);
#pragma omp parallel
            {
#pragma omp for schedule(static) nowait
                for (long w = 0; w < long(m); ++w) {
                    size_t i = in_at[w], o = out_at[w];
                    for (auto [g, v] : c.straight[w])
                        r.straight_inc[i++] = {origins[w].global, g, v};
                    for (auto [g, v] : c.straight_out[w])
                        r.straight_out[o++] = {origins[w].global, g, v};
                }
                // Each out-entry belongs to one cell, so the writes are disjoint.
#pragma omp for schedule(dynamic, 64)
                for (long cell = 0; cell < long(leaving.size()); ++cell)
                    for (size_t o = 0; o < leaving[cell].size(); ++o)
                        r.exit_scale[num.out_global[cell][o]] = 1 - leaving[cell][o];
            }
        }
        auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
        std::printf("GPU_KEPT3 count_ms=%.3f first_touch_ms=%.3f transpose_ms=%.3f\n", ms(counted - start),
                    ms(allocated - counted), ms(Clock::now() - allocated));
        return r;
    }
}  // namespace bolt::lamp_detail
#endif
