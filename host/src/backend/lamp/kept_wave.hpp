#pragma once

#include <atomic>
#include <chrono>
#include <stdexcept>
#include "follow.hpp"
#include "bolt/unified/answer_batch.hpp"
#include "bolt/unified/kept_arena.hpp"
#include "bolt/unified/answer_export.hpp"
#include <mutex>
#include <functional>
#include <condition_variable>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "bolt/unified/answer_light.hpp"
#include "bolt/unified/answer_tap.hpp"
#include <exception>
#include <future>
#include <cstdlib>
#ifdef BOLT_CUDA_KEPT
#include "src/kept/relation/batch.hpp"
#endif

#ifdef BOLT_KEPT_RESIDENT
namespace bolt {
    bool kept_answer_upload(const std::vector<const AnswerTables*>& tables,
                            std::vector<std::shared_ptr<DeviceAnswerTables>>& views, std::future<void>& pending,
                            std::string* error);
}
#endif
namespace bolt::lamp_detail {
    // One table per cell after chart assignment. The device API accepts a
    // single cell per batch, so both frontiers stop at the home boundary.
    struct WaveTables {
        struct Cell {
            std::shared_ptr<const AnswerTables> host;
            std::shared_ptr<DeviceAnswerTables> device;
            answer_detail::Support support;
        };
        std::vector<Cell> cells;
        // Destroy the submission future before releasing the host tables it reads.
        std::future<void> pending_tables;
        void await_tables() {
            if (pending_tables.valid())
                pending_tables.get();
        }
        std::atomic<long long> submitted{}, done{}, batches{}, batch_ns{}, reused{};
        std::atomic<long long> channels{};
#ifdef BOLT_CUDA_KEPT
        std::unique_ptr<kept_gpu::Context> geometry;
#endif
        bool device = false;
#ifdef BOLT_KEPT_RESIDENT
        std::function<void(int, Cell&)> cell_ready;
        void export_cell(const Carrier& carrier, int i) {
            const auto& rays = carrier.cell(i).rays;
            auto& cell = cells[i];
            if (rays.tables) {
                const char* extended = std::getenv("BOLT_KEPT3_COVERAGE");
                cell.support.extended = !extended || *extended != '0';
                answer_detail::LightExport light(cell.support);
                answer_detail::AnswerExport draft;
                cell.host = rays.tables();
                if (cell.host && !cell.host->covered)
                    cell.host.reset();
            }
        }
        void export_scene(const Carrier& carrier) {
            device = true;
            cells.resize(carrier.count());
            std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < carrier.count(); ++i) {
                try {
                    export_cell(carrier, i);
                } catch (...) {
#pragma omp critical(kept_scene_error)
                    if (!failure)
                        failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
        }
        void pack_scene() {
            std::vector<const AnswerTables*> tables;
            for (const auto& cell : cells)
                tables.push_back(cell.host.get());
            std::vector<std::shared_ptr<DeviceAnswerTables>> views;
            std::string error;
            if (!kept_answer_upload(tables, views, pending_tables, &error))
                throw std::runtime_error("kept scene image " + error);
            for (size_t i = 0; i < cells.size(); ++i) {
                cells[i].device = std::move(views[i]);
                if (cell_ready)
                    cell_ready(int(i), cells[i]);
            }
            cell_ready = {};
        }
        // Exporters own disjoint host cells. The caller drains ready cells on
        // its original CUDA device without waiting for the slowest callback.
        void stream_answers(const Carrier& carrier, const Channels& paths) {
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            auto elapsed = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
            KeptArenaScope session(answer_detail::AnswerBinding::staging);
            std::atomic<int> next{};
            const int n = carrier.count();
            std::vector<int> order(n);
            std::mutex mutex;
            std::condition_variable changed;
            int finished = 0, consumed = 0, batches = 0;
            std::exception_ptr failure;
            double first = -1, last = 0, longest = 0, geometry_ms = 0;
            int slowest = -1;
            size_t pieces = 0, fragments = 0, patches = 0, vertices = 0;
            auto produce = [&](int i) {
                const auto begin = elapsed();
                export_cell(carrier, i);
                {
                    std::lock_guard guard(mutex);
                    last = elapsed();
                    if (last - begin > longest) {
                        longest = last - begin;
                        slowest = i;
                    }
                    order[finished++] = i;
                }
                changed.notify_one();
            };
            auto drain = [&] {
                int end;
                {
                    std::unique_lock guard(mutex);
                    changed.wait(guard, [&] { return finished > consumed || failure; });
                    if (failure)
                        return false;
                    end = finished;
                }
                std::vector<const AnswerTables*> batch;
                for (int j = consumed; j < end; ++j) {
                    const auto* t = cells[order[j]].host.get();
                    batch.push_back(t);
                    if (!t)
                        continue;
                    pieces += t->pieces.size();
                    fragments += t->fragments.size();
                    patches += t->patches.size();
                    vertices += t->vertices.size();
                }
                std::vector<std::shared_ptr<DeviceAnswerTables>> views;
                std::string error;
                if (!batches++)
                    first = elapsed();
                if (!kept_answer_upload(batch, views, pending_tables, &error))
                    throw std::runtime_error("streamed answer upload failed " + error);
                for (int j = consumed; j < end; ++j)
                    cells[order[j]].device = std::move(views[j - consumed]);
                if (cell_ready)
                    for (int j = consumed; j < end; ++j)
                        cell_ready(order[j], cells[order[j]]);
                consumed = end;
                return true;
            };
#pragma omp parallel
            {
                try {
#ifdef _OPENMP
                    const bool caller = omp_get_thread_num() == 0;
                    const bool serial = omp_get_num_threads() == 1;
#else
                    const bool caller = true, serial = true;
#endif
                    if (caller) {
                        geometry = std::make_unique<kept_gpu::Context>(carrier, paths, true);
                        geometry_ms = elapsed();
                    }
                    if (caller && !serial) {
                        while (consumed < n && drain()) {
                        }
                    } else {
                        for (int i = next++; i < n; i = next++) {
                            produce(i);
                            if (serial)
                                drain();
                        }
                    }
                } catch (...) {
                    {
                        std::lock_guard guard(mutex);
                        if (!failure)
                            failure = std::current_exception();
                    }
                    changed.notify_one();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
            std::printf("KEPT_EXPORT cells=%d batches=%d pieces=%zu fragments=%zu patches=%zu vertices=%zu "
                        "geometry_ms=%.3f first_ms=%.3f last_ms=%.3f slowest=%d longest_ms=%.3f submitted_ms=%.3f\n",
                        n, batches, pieces, fragments, patches, vertices, geometry_ms, first, last, slowest, longest,
                        elapsed());
        }
#endif
        void bind(const Carrier& carrier, const Channels& paths, bool resident = false) {
            (void)paths;
            const auto* cpu = std::getenv("BOLT_GPU_KEPT2_HOST_BATCH");
            const bool emulate = cpu && *cpu == '1';
            // Keep the direct callbacks for host continuations unless the
            // caller explicitly requests round trips through the CUDA batch.
            const auto* gpu = std::getenv("BOLT_GPU_KEPT2_DEVICE");
            device = resident || (gpu && *gpu == '1' && !emulate);
            if (device && !answer_device_built())
                throw std::runtime_error("GPU_KEPT2_DEVICE requires BOLT_WITH_CUDA_ANSWER");
            if (!device && !emulate)
                return;
#ifdef BOLT_CUDA_KEPT
            if (device && !resident)
                geometry = std::make_unique<kept_gpu::Context>(carrier, paths, false);
#endif
            using Clock = std::chrono::steady_clock;
            const bool report = resident && std::getenv("BOLT_KEPT3_PROFILE");
            const auto start = report ? Clock::now() : Clock::time_point{};
            auto geometry_ready = start;
            cells.resize(carrier.count());
#ifdef BOLT_KEPT_RESIDENT
            if (resident && answer_detail::AnswerBinding::staging && !answer_tap()) {
                stream_answers(carrier, paths);
                return;
            }
#endif
            if (resident) {
                // Export cells independently. Keep the uploads on the caller's
                // CUDA device, even when a host worker has a different default.
                std::exception_ptr failure;
                const bool parallel = !answer_tap();
#pragma omp parallel if (parallel)
                {
#ifdef BOLT_CUDA_KEPT
                    // Only the caller owns the selected CUDA device. Other
                    // workers can export independent tables during first use.
#pragma omp master
                    {
                        try {
                            geometry = std::make_unique<kept_gpu::Context>(carrier, paths, true);
                            if (report)
                                geometry_ready = Clock::now();
                        } catch (...) {
#pragma omp critical(kept_export_error)
                            failure = std::current_exception();
                        }
                    }
#endif
#pragma omp for schedule(dynamic, 1)
                    for (int i = 0; i < carrier.count(); ++i) {
                        const auto& rays = carrier.cell(i).rays;
                        if (!rays.tables)
                            continue;
                        try {
                            const char* extended = std::getenv("BOLT_KEPT3_COVERAGE");
                            cells[i].support.extended = !extended || *extended != '0';
                            answer_detail::LightExport scope(cells[i].support);
                            cells[i].host = rays.tables();
                        } catch (...) {
#pragma omp critical(kept_export_error)
                            if (!failure)
                                failure = std::current_exception();
                        }
                    }
                }
                if (failure)
                    std::rethrow_exception(failure);
            }
            const auto exported = report ? Clock::now() : start;
#ifdef BOLT_KEPT_RESIDENT
            const auto* pack = std::getenv("BOLT_KEPT4_ARENA");
            if (resident && (kept_arena || (pack && *pack == '1'))) {
                std::vector<const AnswerTables*> tables(cells.size());
                for (size_t i = 0; i < cells.size(); ++i) {
                    if (cells[i].host && cells[i].host->covered)
                        tables[i] = cells[i].host.get();
                    else
                        cells[i].host.reset();
                }
                std::vector<std::shared_ptr<DeviceAnswerTables>> views;
                std::string error;
                if (!kept_answer_upload(tables, views, pending_tables, &error))
                    throw std::runtime_error("kept answer upload failed " + error);
                for (size_t i = 0; i < cells.size(); ++i)
                    cells[i].device = std::move(views[i]);
            } else
#endif
                for (int i = 0; i < carrier.count(); ++i) {
                    const auto& rays = carrier.cell(i).rays;
                    if (!rays.tables)
                        continue;
                    auto& cell = cells[i];
                    if (!resident)
                        cell.host = rays.tables();
                    if (!cell.host || !cell.host->covered) {
                        cell.host.reset();
                        continue;
                    }
                    if (device) {
                        std::string error;
                        cell.device = answer_tables_upload(*cell.host, &error);
                        if (!cell.device)
                            throw std::runtime_error("GPU_KEPT2 upload: " + error);
                    }
                }
            if (report) {
                const auto ms = [](auto dt) { return std::chrono::duration<double, std::milli>(dt).count(); };
                std::printf("GPU_KEPT3 geometry_ms=%.3f geometry_export_ms=%.3f table_upload_ms=%.3f\n",
                            ms(geometry_ready - start), ms(exported - start), ms(Clock::now() - exported));
            }
        }
    };

    struct Seed {
        int face;
        Vec2 st;
        Vec3 direction;
        Colour weight;
        std::uint64_t key;
    };

    // Each worker owns a tile. Origin order, then seed order within an
    // origin, is also the replay order. Only the first response is prepared.
    class Wave {
        WaveTables& tables;
        AnswerBatchIn input;
        AnswerBatchOut output;
        int count = 0;
        int cell = -1;
        long long hits = 0;
        using Clock = std::chrono::steady_clock;

    public:
        explicit Wave(WaveTables& t) : tables(t) {}
        bool enabled(int c) const { return !tables.cells.empty() && tables.cells[c].host; }
        template <class MakeLine> void fill(int c, int n, MakeLine make) {
            cell = c;
            count = n;
            hits = 0;
            if (!n)
                return;
            const auto& table = tables.cells[c];
            input.resize(n);
            for (int i = 0; i < n; ++i)
                input.set(i, make(i));
            const auto t = Clock::now();
            if (table.device) {
                std::string error;
                if (!answer_batch(*table.device, input, &output, &error))
                    throw std::runtime_error("GPU_KEPT2 answer: " + error);
            } else {
                answer_batch(*table.host, input, &output);
            }
            tables.batch_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
            ++tables.batches;
            tables.submitted += n;
        }
#ifdef BOLT_CUDA_KEPT
        void trace(const UnifiedCell& c, size_t first, const std::vector<const Packet*>& children,
                   kept_gpu::Batch& batch, std::vector<kept_gpu::Hit>& hits, std::vector<int>& slots) {
            slots.assign(count, -1);
            for (int i = 0; i < count; ++i) {
                if (output.status[i] != static_cast<std::uint8_t>(AnswerStatus::DONE) ||
                    output.kind[i] != static_cast<std::uint8_t>(Answer::Kind::PASS))
                    continue;
                const auto& p = *children[first + i];
                if (p.held)
                    continue;
                const Vec3 local{output.dir_x[i], output.dir_y[i], output.dir_z[i]};
                const bool straight =
                    local.x == input.dir_x[i] && local.y == input.dir_y[i] && local.z == input.dir_z[i];
                const auto d = straight ? p.direction : c.placement.to_world_direction(local);
                const auto point = c.placement.to_world({output.point_x[i], output.point_y[i], output.point_z[i]});
                slots[i] = static_cast<int>(batch.size());
                batch.channel(p.cell, output.face[i], {output.st_x[i], output.st_y[i]}, point, d, p.key);
            }
            batch.run(hits);
        }
#endif
        void select(Follower& follower, int i) {
            follower.prepared = nullptr;
            if (i < 0 || i >= count)
                return;
            if (output.status[i] == static_cast<std::uint8_t>(AnswerStatus::DONE)) {
                follower.prepared = &output;
                follower.prepared_index = i;
                follower.prepared_key = input.line_key[i];
                follower.prepared_cell = cell;
                ++hits;
            }
        }
        void finish(Follower& follower) {
            follower.prepared = nullptr;
            tables.done += hits;
            hits = 0;
        }
    };
}  // namespace bolt::lamp_detail
