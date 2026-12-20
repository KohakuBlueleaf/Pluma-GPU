#pragma once
#include <limits>
#include "bolt/backend/frame/correction.hpp"
#include "bolt/backend/solve/cuda_solver.hpp"

namespace bolt::probe {
    // This diagnostic runs outside the measured interval after all setup
    // futures and device work have joined. Use the same operators and G.
    struct CpuSolve {
        bool set = std::getenv("BOLT_GPU_SOLVE") != nullptr;
        std::string value = set ? std::getenv("BOLT_GPU_SOLVE") : "";
        CpuSolve() { setenv("BOLT_GPU_SOLVE", "0", 1); }
        ~CpuSolve() {
            if (set)
                setenv("BOLT_GPU_SOLVE", value.c_str(), 1);
            else
                unsetenv("BOLT_GPU_SOLVE");
        }
    };

    // Isolate precision from differences in the starting iterate, stopping
    // rule and coarse acceleration. Re-evaluate the same fine recurrence.
    inline void fine_trial(const Operators& ops, const AssembledScene& scene, const EntryRelation& relation,
                           const std::vector<Colour>& initial, CorrectionProbe& trial, int steps) {
        const auto transport = make_transport(scene, ops.mode);
        auto rhs = apply(ops, scene, trial.laid, FORMAT_ALL, &relation);
        for (size_t i = 0; i < rhs.size(); ++i)
            rhs[i] = rhs[i] + trial.source[i];
        trial.u = initial;
        for (int k = 0; k < steps; ++k) {
            apply_transport(transport, trial.u, trial.xu);
            for (size_t i = 0; i < rhs.size(); ++i)
                trial.xu[i] = trial.xu[i] + trial.u[i];
            trial.u = apply(ops, scene, trial.xu, FORMAT_ALL, &relation);
            for (size_t i = 0; i < rhs.size(); ++i)
                trial.u[i] = trial.u[i] + rhs[i];
        }
        apply_transport(transport, trial.u, trial.xu);
        for (int i = 0; i < scene.numbering.unknown_count; ++i) {
            trial.in_field[i] = trial.xu[i] + trial.laid[i];
            if (i < scene.numbering.entry_count && scene.numbering.side_of[i] == SIDE_IN) {
                trial.in_field[i] = trial.in_field[i] + trial.u[i];
                trial.u[i] = {};
            }
        }
    }

    inline void compare(const char* label, const CorrectionProbe& cpu, const CorrectionProbe& gpu,
                        const EntryNumbering& num, const std::vector<Colour>& source) {
        auto check = [&](const char* name, const auto& ref, const auto& trial, int first, int end, bool delta) {
            double ss = 0, rr = 0, worst = 0, minimum = 0, paired = 0;
            int index = 0, channel = 0, ng = 0, nh = 0;
            for (int i = first; i < end; ++i)
                for (int c = 0; c < 3; ++c) {
                    double h = ref.at(i)[c], v = trial.at(i)[c];
                    if (!std::isfinite(h) || !std::isfinite(v))
                        throw std::runtime_error("nonfinite probe");
                    double d = v - h;
                    ss += d * d;
                    if (delta) {
                        h -= source[i][c];
                        v -= source[i][c];
                    }
                    rr += h * h;
                    worst = std::max(worst, std::abs(d));
                    ng += v < 0;
                    nh += h < 0;
                    if (h < minimum) {
                        minimum = h;
                        paired = v;
                        index = i;
                        channel = c;
                    }
                }
            std::printf("TRIAL_COMPARE ref=%s field=%s n=%d max=%.10g relL2=%.10g cpu_neg=%d gpu_neg=%d "
                        "index=%d channel=%d cpu_min=%.10g gpu_same=%.10g\n",
                        label, name, end - first, worst,
                        std::sqrt(ss / std::max(rr, std::numeric_limits<double>::min())), nh, ng, index, channel,
                        minimum, paired);
        };
        check("exit_delta", cpu.source, gpu.source, 0, num.entry_count, true);
        check("private_delta", cpu.source, gpu.source, num.entry_count, num.unknown_count, true);
        check("laid", cpu.laid, gpu.laid, 0, num.unknown_count, false);
        check("u", cpu.u, gpu.u, 0, num.unknown_count, false);
        check("xu", cpu.xu, gpu.xu, 0, num.unknown_count, false);
        check("in", cpu.in_field, gpu.in_field, 0, num.unknown_count, false);
    }
}  // namespace bolt::probe
