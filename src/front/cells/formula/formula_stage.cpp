#include "formula_stage.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <optional>
#include <memory>
#include <thread>
#include <stdexcept>

#include "src/front/cells/formula/operator/operator_device.hpp"
#include "src/front/cells/formula/patch_device.hpp"
#include "src/front/cells/formula/tau/tau_device.hpp"
#include "frontend/formula/formula_correction.hpp"
#include "frontend/formula/formula_operator.hpp"
#include "frontend/formula/formula_patches.hpp"
#include "frontend/formula/formula_tau.hpp"

namespace bolt {

    namespace {

        using Clock = std::chrono::steady_clock;

        Real since(Clock::time_point t0) {
            return std::chrono::duration<Real>(Clock::now() - t0).count();
        }

        // How the operator stage's room is reserved (BOLT_STAGE_RESERVE; the orders are there to be measured against
        // each other): "early", the default: on a thread beside tau's flattening for what the cells fix, the call
        // growing the rest (page-locking a block holds every other call of the CUDA API, so it is done where the host
        // has none: in the flattening); "counts": that, and again on the same thread for what tau's counts fix, when
        // tau's `on_counts` gives them (inside tau's device phase: tau waits); "bounds": the first, and the second from
        // the counts before the call; "late": all of it from the counts just before the call, nothing beside tau.
        enum class ReserveMode { LATE, EARLY, BOUNDS, COUNTS };
        ReserveMode reserve_mode_from_environment(std::string* name) {
            const char* e = std::getenv("BOLT_STAGE_RESERVE");
            const std::string w = e != nullptr ? e : "early";
            if (w == "late") {
                *name = w;
                return ReserveMode::LATE;
            }
            if (w == "bounds") {
                *name = w;
                return ReserveMode::BOUNDS;
            }
            if (w == "counts") {
                *name = w;
                return ReserveMode::COUNTS;
            }
            *name = "early";
            return ReserveMode::EARLY;
        }

        // BOLT_STAGE_TAU_ROOM=first: tau's own room taken first (tau_take_room) and handed to its call; by default the
        // call takes it beside its flattening.
        bool tau_room_early_from_environment() {
            const char* e = std::getenv("BOLT_STAGE_TAU_ROOM");
            return e != nullptr && std::string(e) == "first";
        }

        // The cells with the most in-entries one after another (what is parallel inside their calls has the threads),
        // the others in parallel: the schedule prepare_operators gives the cells' own calls, here for what the host
        // makes.
        template <class Fn> void by_the_builders_schedule(const std::vector<detail::StageView>& views, Fn&& fn) {
            long total = 0;
            for (const detail::StageView& v : views) {
                total += v.entries->in_count();
            }
            const long threads = std::max(1, omp_get_max_threads());
            std::vector<std::size_t> large, small;
            for (std::size_t i = 0; i < views.size(); ++i) {
                (static_cast<long>(views[i].entries->in_count()) * threads > total ? large : small).push_back(i);
            }
            for (const std::size_t i : large) {
                fn(i);
            }
            std::exception_ptr failure;
            const long count = static_cast<long>(small.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (long k = 0; k < count; ++k) {
                try {
                    fn(small[static_cast<std::size_t>(k)]);
                } catch (...) {
#pragma omp critical(bolt_formula_stage_failure)
                    if (!failure) {
                        failure = std::current_exception();
                    }
                }
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
        }

        // What the caller keeps until it has no more use of the stage: the patches' shapes (until prepare_operators has
        // returned), and the operator stage's page-locked memory being given back on a thread of its own (joined when
        // the hold is let go).
        struct Hold {
            std::shared_ptr<detail::PatchPrefill> prefill;
            std::unique_ptr<detail::op_device::OperatorMaker> maker;
            std::thread releasing;
            ~Hold() {
                if (releasing.joinable()) {
                    releasing.join();
                }
            }
        };

    }  // namespace

    bool parse_formula_stage_parts(const std::string& text, FormulaStageParts* parts, std::string* error) {
        *parts = FormulaStageParts{};
        if (text == "host" || text.empty()) {
            return true;
        }
        if (text == "device") {
            parts->patches = parts->tau = parts->op = true;
            return true;
        }
        std::size_t at = 0;
        while (at <= text.size()) {
            const std::size_t comma = text.find(',', at);
            const std::string word = text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            if (word == "patches") {
                parts->patches = true;
            } else if (word == "tau") {
                parts->tau = true;
            } else if (word == "operator") {
                parts->op = true;
            } else {
                *error = "formula is host, device, or a list of patches, tau, operator separated by commas (not '" +
                         word + "')";
                return false;
            }
            if (comma == std::string::npos) {
                break;
            }
            at = comma + 1;
        }
        return true;
    }

    std::shared_ptr<void> formula_stage(const std::vector<UnifiedCell>& cells, const std::vector<CellEntries>& entries,
                                        const FormulaStageParts& parts, FormulaStageTimes* times) {
        FormulaStageTimes local;
        FormulaStageTimes& t = times != nullptr ? *times : local;
        t = FormulaStageTimes{};
        const auto t_all = Clock::now();
        auto hold = std::make_shared<Hold>();
        if (!parts.any()) {
            return hold;
        }
        // The cells.
        std::vector<detail::StageView> views;
        const auto t_patches = Clock::now();
        std::shared_ptr<const Scene> scene;
        if (parts.patches) {
            // The shapes of all the cells at once, by the device's maker, into the shape cache.
            const auto t_made = Clock::now();
            const auto maker = detail::make_device_patch_maker(nullptr);
            t.laps.push_back({"patches.maker_made", since(t_made)});
            hold->prefill = formula_prefill_patches(cells, entries, *maker);
            t.patches_by = "device";
            const auto& pr = hold->prefill->report;
            t.laps.push_back({"patches.keys", pr.seconds_keys});
            t.laps.push_back({"patches.dedupe", pr.seconds_dedupe});
            t.laps.push_back({"patches.requests", pr.seconds_requests});
            t.laps.push_back({"patches.maker", pr.seconds_maker});
            t.laps.push_back({"patches.finish", pr.seconds_finish});
            t.laps.push_back({"patches.put", pr.seconds_put});
        }
        t.patches = since(t_patches);
        t.laps.push_back({"patches.prefill_wall", t.patches});
        if (!parts.tau && !parts.op) {
            t.total = since(t_all);
            return hold;
        }
        const auto t_views = Clock::now();
        scene = formula_stage_views(cells, entries, &views);
        t.laps.push_back({"stage.views", since(t_views)});
        t.cells = static_cast<int>(views.size());
        if (views.empty()) {
            t.total = since(t_all);
            return hold;
        }
        // The patch sets (the shapes come from the cache the prefill filled, or are made here by the host).
        const auto t_sets = Clock::now();
        std::vector<std::shared_ptr<detail::PatchSet>> sets(views.size());
        by_the_builders_schedule(views, [&](std::size_t i) {
            const detail::StageView& v = views[i];
            sets[i] = std::make_shared<detail::PatchSet>(*v.scene, *v.pieces, v.world_origin, *v.geometry, *v.entries,
                                                         v.medium, v.weights);
        });
        t.laps.push_back({"patches.sets_host", since(t_sets)});
        t.patches += since(t_sets);

        // The operator stage's room, on a thread of its own beside tau. What the patches, the entries and the geometry
        // fix is reserved at once; the arrays that tau's counts fix are reserved when tau's `on_counts` gives them
        // (about 0.3 s before its call ends), the call finding its room taken. See ReserveMode for the other orders.
        const ReserveMode mode = reserve_mode_from_environment(&t.reserve_mode);
        const bool orders =
            std::all_of(views.begin(), views.end(), [](const detail::StageView& v) { return v.counts->order > 0; });
        std::vector<detail::op_device::HostCell> hcells(views.size());
        for (std::size_t i = 0; i < views.size(); ++i) {
            hcells[i].patches = sets[i].get();
            hcells[i].entries = views[i].entries;
            hcells[i].geometry = views[i].geometry;
        }
        cudaMemPool_t pool = nullptr;
        {
            int device = 0;
            cudaGetDevice(&device);
            cudaDeviceGetDefaultMemPool(&pool, device);
            std::uint64_t zero = 0;
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero);
        }
        std::unique_ptr<detail::op_device::OperatorMaker> maker;
        detail::op_device::DeviceReport report, reserve_report, counts_report;
        std::thread reserving;
        std::exception_ptr reserve_error;
        Real reserve_seconds = 0.0, counts_reserve_seconds = 0.0;
        // The counts of tau's product for the reserve thread (nullopt: none came).
        std::promise<std::optional<detail::op_device::TauBounds>> counts_promise;
        std::future<std::optional<detail::op_device::TauBounds>> counts_future = counts_promise.get_future();
        bool counts_answered = false;
        const auto answer_counts = [&](std::optional<detail::op_device::TauBounds> bounds) {
            if (!counts_answered) {
                counts_answered = true;
                counts_promise.set_value(bounds);
            }
        };
        // Whatever leaves this function (an exception included) answers the thread that waits for the counts and joins
        // it.
        struct ThreadGuard {
            std::function<void()> done;
            ~ThreadGuard() { done(); }
        } thread_guard{[&]() {
            answer_counts(std::nullopt);
            if (reserving.joinable()) {
                reserving.join();
            }
        }};
        if (parts.op && orders) {
            maker = std::make_unique<detail::op_device::OperatorMaker>();
        }
        if (maker && mode != ReserveMode::LATE) {
            const auto t_room = Clock::now();
            const detail::op_device::Room room = maker->room_for(hcells, false, nullptr);
            t.laps.push_back({"stage.room_for", since(t_room)});
            const bool wait_for_counts = mode == ReserveMode::COUNTS && parts.tau;
            // `room` is copied into the thread: it is a local of this block, which ends before the thread reads it.
            reserving = std::thread([&, room, wait_for_counts]() {
                const auto t0 = Clock::now();
                try {
                    maker->reserve(room, false, &reserve_report);
                } catch (...) {
                    reserve_error = std::current_exception();
                }
                reserve_seconds = since(t0);
                if (wait_for_counts) {
                    const std::optional<detail::op_device::TauBounds> bounds = counts_future.get();
                    if (bounds && !reserve_error) {
                        const auto t1 = Clock::now();
                        try {
                            const detail::op_device::Room exact = maker->room_for(hcells, false, &*bounds);
                            maker->reserve(exact, false, &counts_report);
                        } catch (...) {
                            reserve_error = std::current_exception();
                        }
                        counts_reserve_seconds = since(t1);
                    }
                }
            });
        }
        // Waits for the reserve thread (once, before the operator stage is called).
        const auto join_reserve = [&]() {
            answer_counts(std::nullopt);
            if (reserving.joinable()) {
                const auto t0 = Clock::now();
                reserving.join();
                t.reserve_wait += since(t0);
                t.reserve = reserve_seconds + counts_reserve_seconds;
            }
            if (reserve_error) {
                std::rethrow_exception(reserve_error);
            }
        };

        // Tau: the device's for all the cells (its product kept on the device for the operator stage when that runs on
        // the device too, and no table brought down), or, where it refuses by name (or is not asked for), the host's.
        const auto t_tau = Clock::now();
        std::vector<std::shared_ptr<const detail::Tau>> taus(views.size());
        tau::TauKept kept;
        tau::TauDeviceReport tau_report;
        bool tau_done = false, kept_given = false;
        if (parts.tau) {
            std::vector<tau::TauCellInput> inputs(views.size());
            for (std::size_t i = 0; i < views.size(); ++i) {
                const detail::StageView& v = views[i];
                inputs[i].lines = v.lines;
                inputs[i].scene = v.scene;
                inputs[i].world_origin = v.world_origin;
                inputs[i].patches = sets[i].get();
                inputs[i].pieces = v.pieces;
                inputs[i].entries = v.entries;
                inputs[i].counts = v.counts;
                inputs[i].lobe = v.lobe;
                inputs[i].start = v.start;
            }
            try {
                const bool keep = parts.op && orders;
                if (keep) {
                    tau::TauProductOptions options;
                    options.on_counts = [&](const tau::TauCounts& c) {
                        answer_counts(detail::op_device::TauBounds{
                            static_cast<long>(c.nslots), static_cast<long>(c.nstates), static_cast<long>(c.nlaw)});
                    };
                    std::thread taking_room;
                    std::exception_ptr room_error;
                    double room_seconds = 0.0;
                    if (tau_room_early_from_environment()) {
                        // Tau's own room taken first, on a thread of its own (the call waits for it): measured against
                        // the call taking it beside its flattening.
                        taking_room = std::thread([&]() {
                            try {
                                options.early = tau::tau_take_room(inputs, &room_seconds);
                            } catch (...) {
                                room_error = std::current_exception();
                            }
                        });
                        taking_room.join();
                        t.laps.push_back({"tau.room_taken_first", static_cast<Real>(room_seconds)});
                        if (room_error) {
                            std::rethrow_exception(room_error);
                        }
                    }
                    tau::TauProduct product = tau::compute_tau_device_product(inputs, &tau_report, options);
                    answer_counts(std::nullopt);
                    const auto t_move = Clock::now();
                    kept = std::move(product.kept);
                    for (std::size_t i = 0; i < views.size(); ++i) {
                        taus[i] = std::make_shared<const detail::Tau>(std::move(product.scalars[i]));
                    }
                    t.laps.push_back({"stage.tau_moved", since(t_move)});
                    t.laps.push_back({"tau.counts_at", product.counts_ms * 1.0e-3f});
                    if (!product.finite) {
                        throw std::runtime_error(
                            "formula stage: a number of tau's tables that the operator reads is not finite (the "
                            "device's flag)");
                    }
                    std::fprintf(stdout,
                                 "FORMULA STAGE: the kind's hard tests over tau's tables are not run on the device "
                                 "path\n");
                } else {
                    std::vector<detail::Tau> made = tau::compute_tau_device(inputs, &tau_report);
                    const auto t_move = Clock::now();
                    for (std::size_t i = 0; i < views.size(); ++i) {
                        taus[i] = std::make_shared<const detail::Tau>(std::move(made[i]));
                    }
                    t.laps.push_back({"stage.tau_moved", since(t_move)});
                }
                tau_done = true;
                kept_given = keep;
                t.tau_by = "device";
            } catch (const std::invalid_argument& e) {
                t.refusal = std::string("formula tau on the device refuses this scene by name: ") + e.what() +
                            "; the host makes tau";
                std::fprintf(stdout, "FORMULA STAGE: %s\n", t.refusal.c_str());
            }
        }
        answer_counts(std::nullopt);
        if (!tau_done && parts.op) {
            // The operator stage needs tau: the host's, made as `express` would make it.
            by_the_builders_schedule(views, [&](std::size_t i) {
                const detail::StageView& v = views[i];
                taus[i] = std::make_shared<const detail::Tau>(detail::compute_tau(
                    *v.lines, *v.scene, v.world_origin, *sets[i], *v.pieces, *v.entries, *v.counts, v.lobe, v.start,
                    v.joint));
            });
        }
        t.tau = since(t_tau);
        if (tau_done) {
            // Tau's own report: the wall of the call, the host's parts of it, the device's kernels, the pool's calls.
            t.laps.push_back({"tau.wall", tau_report.wall_ms * 1.0e-3f});
            for (const auto& [part, ms] : tau_report.host_ms) {
                t.laps.push_back({"tau.host." + part, ms * 1.0e-3f});
            }
            float kernel_ms = 0.0f;
            for (const auto& k : tau_report.kernels) {
                kernel_ms += k.ms;
            }
            t.laps.push_back({"tau.kernels", kernel_ms * 1.0e-3f});
            t.laps.push_back({"tau.pool_calls", tau_report.allocation_ms * 1.0e-3f});
        }
        if (maker && parts.tau && !kept_given && reserving.joinable()) {
            // Tau came from the host after all (the device refused it): the reserve was made for the device-fed layout.
            join_reserve();
            maker->release();
            maker = std::make_unique<detail::op_device::OperatorMaker>();
        }

        // The operator stage: the device's for all the cells, from tau's kept arrays when it has them.
        const auto t_op = Clock::now();
        std::vector<detail::op_device::CellProduct> products;
        bool op_done = false;
        if (parts.op) {
            if (!orders) {
                t.refusal += (t.refusal.empty() ? "" : "; ");
                t.refusal += "the operator stage on the device makes the first-moment correction: the host makes the "
                             "operator (order 0)";
                std::fprintf(stdout, "FORMULA STAGE: %s\n", t.refusal.c_str());
            } else {
                join_reserve();
                for (std::size_t i = 0; i < views.size(); ++i) {
                    hcells[i].tau = taus[i].get();
                }
                try {
                    if (kept_given && (mode == ReserveMode::LATE || mode == ReserveMode::BOUNDS)) {
                        // The room from the counts of tau's product, before the call: the call finds its arrays.
                        const auto t_room = Clock::now();
                        const detail::op_device::TauBounds bounds{kept.product.nslots, kept.product.nstates,
                                                                  kept.product.nlaw};
                        const detail::op_device::Room room = maker->room_for(hcells, false, &bounds);
                        t.laps.push_back({"stage.room_for_bounds", since(t_room)});
                        const auto t_reserve = Clock::now();
                        maker->reserve(room, false, &reserve_report);
                        t.laps.push_back({"stage.reserve_before_call", since(t_reserve)});
                        t.laps.push_back({"stage.reserve.pinned", reserve_report.times.pinned_alloc});
                        t.laps.push_back({"stage.reserve.device", reserve_report.times.device_alloc});
                        t.laps.push_back({"stage.reserve.context", reserve_report.times.context});
                    }
                    const auto t_call = Clock::now();
                    products = kept_given ? maker->make_from_device(hcells, kept.product, &report)
                                          : maker->make_from_host(hcells, &report);
                    t.laps.push_back({"op.call", since(t_call)});
                    op_done = true;
                    t.op_by = kept_given ? "device (from tau's arrays)" : "device (from the host's tau)";
                } catch (const std::invalid_argument& e) {
                    t.refusal += (t.refusal.empty() ? "" : "; ");
                    t.refusal += std::string("the operator stage on the device refuses this scene by name: ") +
                                 e.what() + "; the host makes the operator";
                    std::fprintf(stdout, "FORMULA STAGE: %s\n", t.refusal.c_str());
                }
            }
        }
        join_reserve();
        t.op = since(t_op);
        if (op_done) {
            const detail::op_device::DeviceTimes& dt = report.times;
            t.laps.push_back({"op.context", dt.context});
            t.laps.push_back({"op.pinned_alloc", dt.pinned_alloc});
            t.laps.push_back({"op.device_alloc", dt.device_alloc});
            t.laps.push_back({"op.pack", dt.pack});
            t.laps.push_back({"op.upload", dt.upload});
            t.laps.push_back({"op.converter", dt.converter});
            float kernel_ms = 0.0f;
            for (const auto& k : report.kernels) {
                kernel_ms += k.ms;
            }
            t.laps.push_back({"op.kernels", kernel_ms * 1.0e-3f});
            t.laps.push_back({"op.layout", dt.layout});
            t.laps.push_back({"op.download_wait", dt.download_wait});
            t.laps.push_back({"op.unpack", dt.unpack});
            t.laps.push_back({"op.wall", static_cast<Real>(report.wall)});
        }
        if (reserve_seconds > 0.0f) {
            t.laps.push_back({"stage.reserve_thread", reserve_seconds});
            t.laps.push_back({"stage.reserve_thread.pinned", reserve_report.times.pinned_alloc});
            t.laps.push_back({"stage.reserve_counts", counts_reserve_seconds});
            t.laps.push_back({"stage.reserve_counts.pinned", counts_report.times.pinned_alloc});
        }
        {
            // The device's pool as the stages used it (the high marks since the stage began), then given back once.
            std::uint64_t used = 0, reserved = 0;
            cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used);
            cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &reserved);
            t.pool_used_high = static_cast<Real>(used) / 1048576.0f;
            t.pool_reserved_high = static_cast<Real>(reserved) / 1048576.0f;
        }

        const auto t_give = Clock::now();
        for (std::size_t i = 0; i < views.size(); ++i) {
            detail::StageGiven given;
            given.set = sets[i];
            given.tau = taus[i];
            if (op_done) {
                given.op = std::make_shared<detail::Operator>(std::move(products[i].op));
                given.correction = products[i].correction;
                given.neighbours = std::move(products[i].neighbours);
                given.locator = products[i].locator;
            }
            formula_stage_give(cells[views[i].cell], std::move(given));
        }
        t.laps.push_back({"stage.give", since(t_give)});
        // What the stage held on the device is given back now (the read takes its own device memory next); its
        // page-locked arrays (the operator stage's, taken beside tau and by the call) are given back on a thread of
        // its own, which the hold joins when it is let go: the frame keeps it until its read has ended.
        const auto t_release = Clock::now();
        kept = tau::TauKept{};
        cudaDeviceSynchronize();
        cudaMemPoolTrimTo(pool, 0);
        t.release = since(t_release);
        t.laps.push_back({"stage.release_device", t.release});
        t.release_wall = std::make_shared<Real>(0.0f);
        hold->maker = std::move(maker);
        hold->releasing = std::thread([h = hold.get(), wall = t.release_wall]() {
            const auto t0 = Clock::now();
            h->maker.reset();
            *wall = since(t0);
        });
        t.total = since(t_all);
        return hold;
    }

}  // namespace bolt
