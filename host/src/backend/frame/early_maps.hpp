#pragma once
#include "bolt/backend/frame/stage.hpp"
#include "src/kept/maps/overlap.hpp"

namespace bolt::frame_detail {
    // The frame owns its copy of this callable. A custom stage with the same
    // name never opts in, nor does a second frame reuse the first one's maps.
    struct ReadMaps {
        LampCounts counts;
        bool maps;
        std::vector<LampSide::LightMap> ready;
        PencilCounts work{};
        double seconds = 0;
        void operator()(StageContext&, StageCost&);
    };

    inline std::future<void> start_maps(ReadMaps* job, const Carrier& carrier, const AssembledScene& scene,
                                        const FrameCounts& counts, FrameResult& frame) {
#ifdef BOLT_READ2_CUDA
        if (!job || !job->maps || !read2::enabled() || !gpu_default_on("BOLT_FRAME_OVERLAP") ||
            !gpu_default_on("BOLT_READ2_OVERLAP") || read2::flag("BOLT_READ2_HOST") ||
            (std::getenv("BOLT_FRAME_EARLY_MAPS") && !read2::flag("BOLT_FRAME_EARLY_MAPS")) || counts.emitter.pilot ||
            QueryLedger::active)
            return {};
        bool work = false;
        for (int c = 0; c < carrier.count(); ++c) {
            const auto& cell = carrier.cell(c);
            // Visibility of unlent cells can call a ray implementation that
            // is installed after the builder. Refinement can renumber pencils.
            if (holds_unlent_content(cell)) {
                std::printf("FRAME_MAPS skipped=unlent cell=%d\n", c);
                return {};
            }
            work |= !cell.source.emitter_groups.empty();
            for (const auto& p : cell.source.pencils)
                work |= p.in_field;
        }
        if (!work) {
            std::printf("FRAME_MAPS skipped=empty\n");
            return {};
        }
        // With no pilot this uses only emitter geometry and replaces each
        // group by its centroid. prepare_operators never reads these pencils.
        frame.emitter_report = refine_emitter_points(frame.cells(), counts.emitter);
        int device;
        read2::check(cudaGetDevice(&device));
        return std::async(std::launch::async, [job, &carrier, &scene, device] {
            auto start = std::chrono::steady_clock::now();
#ifdef _OPENMP
            omp_set_num_threads(1);
#endif
            read2::check(cudaSetDevice(device));
            // Only immutable faces, geometry, placement, triangle abilities
            // and source pencils are read. No field, transport, or private IDs.
            std::vector<SourceCarrier> candidates(carrier.count(), SourceCarrier::FIELD);
            job->ready = read_light_maps(carrier, scene, job->counts, candidates, {}, &job->work, true);
            job->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        });
#else
        (void)job;
        (void)carrier;
        (void)scene;
        (void)counts;
        (void)frame;
        return {};
#endif
    }
}  // namespace bolt::frame_detail
