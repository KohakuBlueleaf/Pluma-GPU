// read_scene only. Measure the whole sequence of solves from the frame's
// bound inputs. Only the ordinary frame builds products for the reader.
#pragma once

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bolt/backend/frame/correction.hpp"
#include "bolt/backend/frame/frame.hpp"
#ifdef BOLT_CUDA_SOLVE
#include "bolt/backend/solve/cuda_solver.hpp"
#endif

namespace bolt::setup {

    inline int solve_repetitions() {
        const char* value = std::getenv("BOLT_SOLVE_REPEAT");
        if (!value || !*value) {
            return 1;
        }
        int count = 0;
        const char* end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, count);
        if (parsed.ec != std::errc{} || parsed.ptr != end || count < 1) {
            throw std::invalid_argument("BOLT_SOLVE_REPEAT must be a positive integer");
        }
        if (count > 1) {
            const char* dump = std::getenv("BOLT_GPU_DUMP");
            const char* check = std::getenv("BOLT_SOLVE_CACHE_CHECK");
            if ((dump && *dump) || (check && *check && std::strcmp(check, "0") != 0)) {
                throw std::invalid_argument("unset BOLT_GPU_DUMP and BOLT_SOLVE_CACHE_CHECK for solve repeats");
            }
        }
        return count;
    }

    inline void repeat_solves(const FrameResult& frame, const FrameCounts& counts, int repetitions) {
        const auto& p = frame.products;
        const auto& source = p.get<std::vector<Colour>>(product::S);
        const auto& laid = p.get<std::vector<Colour>>(product::LAID_IN);
        const auto* relation = p.has(product::KEPT_RELATION) ? &p.get<EntryRelation>(product::KEPT_RELATION) : nullptr;
        Real lamp_crossings = 0;
        if (p.has(product::LAMP_CROSSINGS)) {
            for (const auto& c : p.get<std::vector<Colour>>(product::LAMP_CROSSINGS)) {
                lamp_crossings += (c.x + c.y + c.z) / 3.0;
            }
        }

        // run_frame has returned. Its private SolveCache (including its GPU
        // solver) is gone. So is the preceding iteration's at each boundary.
        for (int i = 1; i < repetitions; ++i) {
            std::printf("SOLVE_REPEAT sample=%d of=%d\n", i + 1, repetitions);
            std::fflush(stdout);
#ifdef BOLT_CUDA_SOLVE
            cuda::reset_for_solve_repeat();
#endif
            std::vector<std::shared_ptr<void>> guards;
            for (const auto& cell : frame.cells()) {
                for (const auto& [name, item] : cell.callbacks.items) {
                    if (item.isolate_solve_cache) {
                        guards.push_back(item.isolate_solve_cache());
                    }
                }
            }
            SolveStageTimes timing;
            SolveOptions options = counts.solve;
            options.cache = make_solve_cache();
            // A null mask starts a fresh asynchronous dark_graph in solve().
            // Its future and graph die in that call. Only the correction trials
            // get a mask and a starting iterate from the current sequence.
            options.dark = nullptr;
            options.initial = nullptr;
            std::vector<Colour> emission;
            std::vector<char> local;
            bind_solve_sources(frame, counts, options, emission, local);
            // A correction starts with this sample's u and shares its cache,
            // including the uncorrected RHS. Run even the trials it rejects.
            auto mark = timing.start;
            timing.charge(timing.bind, mark);
            auto solution = solve(frame.cells(), frame.operators(), frame.scene(), source, laid, options, relation);
            timing.charge(timing.solve, mark);
            ++timing.calls;
            timing.print("loop");
            if (counts.order > 0) {
                timing = SolveStageTimes{};
                StageCost cost;
                OutSlopes slopes;
                solution = corrected_solution(frame.cells(), frame.operators(), frame.scene(), source, laid, options,
                                              relation, std::move(solution), counts.order, &cost,
                                              counts.retain_paths ? &slopes : nullptr, &timing);
                timing.print("correction");
            }
            solution.block_rr += lamp_crossings;
            check_repeated_solution(frame.solution(), solution);
        }
    }

}  // namespace bolt::setup
