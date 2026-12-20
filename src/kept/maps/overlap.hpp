#pragma once
#include "backend/read/read2.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/core/query_counts.hpp"
#include <future>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef BOLT_READ2_CUDA
#include "src/kept/field_read/read2_buffer.cuh"
#endif

namespace bolt::read2 {
    // The two standard stages own disjoint products. Give maps only its two
    // inputs so neither thread can see an insertion into the other registry.
    // With a process-wide query ledger the caller needs a stage barrier at
    // every snapshot, so use the ordinary serial path in that diagnostic.
    template <class Run>
    bool overlap(const Stage& maps, const Stage& kept, StageContext& ctx, std::vector<StageCost>& costs,
                 const FrameCounts& counts, Run run) {
        if (!enabled() || !gpu_default_on("BOLT_READ2_OVERLAP") || QueryLedger::active || maps.name != "read maps" ||
            kept.name != "kept relation" || maps.makes != std::vector<std::string>{product::LIGHT_MAPS} ||
            maps.needs != std::vector<std::string>{product::LAMP_MAPS, product::SOURCE_CARRIERS} ||
            kept.makes != std::vector<std::string>{product::KEPT_RELATION})
            return false;
        for (const auto& need : kept.needs)
            if (need == product::LIGHT_MAPS || need == product::LAMP_MAPS)
                return false;
        using Maps = std::vector<LampSide::LightMap>;
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        if (counts.on_begin)
            counts.on_begin(maps.name);
        Products private_products;
        private_products.make(product::LAMP_MAPS, std::move(ctx.products.get<Maps>(product::LAMP_MAPS)), "lamp end");
        private_products.make(product::SOURCE_CARRIERS,
                              ctx.products.get<std::vector<SourceCarrier>>(product::SOURCE_CARRIERS), "lamp end");
        StageContext local{ctx.cells, ctx.scene, ctx.ops, ctx.carrier, private_products};
        FrameCounts quiet;
        std::vector<StageCost> map_cost, kept_cost;
#ifdef BOLT_READ2_CUDA
        int device = -1;
        if (!flag("BOLT_READ2_HOST"))
            check(cudaGetDevice(&device));
#endif
        // Destruction of this future also joins on an exception from kept.
        auto task = std::async(std::launch::async, [&]() {
#ifdef _OPENMP
            omp_set_num_threads(1);
#endif
#ifdef BOLT_READ2_CUDA
            if (device >= 0)
                check(cudaSetDevice(device));
#endif
            run(maps, local, map_cost, quiet);
        });
        const auto start = Clock::now();
        run(kept, ctx, kept_cost, counts);
        const auto done = Clock::now();
        task.get();
        ctx.products.make(product::LIGHT_MAPS, std::move(private_products.get<Maps>(product::LIGHT_MAPS)), maps.name);
        costs.push_back(std::move(map_cost.front()));
        costs.push_back(std::move(kept_cost.front()));
        const auto end = Clock::now();
        using Ms = std::chrono::duration<double, std::milli>;
        const double exposed = Ms(start - begin).count() + Ms(end - done).count();
        std::printf("READ2_OVERLAP_MS maps=%.3f kept=%.3f pair_wall=%.3f exposed=%.3f join=%.3f\n",
                    1000.0 * costs[costs.size() - 2].seconds, 1000.0 * costs.back().seconds, Ms(end - begin).count(),
                    exposed, Ms(end - done).count());
        return true;
    }
}  // namespace bolt::read2
