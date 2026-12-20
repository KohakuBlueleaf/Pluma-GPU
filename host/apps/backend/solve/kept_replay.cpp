// kept_replay DIR OUTPUT.bin [REPS]. Rebind once, repeat only the kept walk.
#include "../../common/entry.hpp"
#include "../../common/stage_replay.hpp"

#include <chrono>
#include <cstring>
#ifdef BOLT_KEPT4_COUNTERS
#include "kept_counters.hpp"
#endif

using namespace bolt;
using namespace bolt::setup;

static int program_main(int argc, char** argv) {
    replay::Replay run(replay::StageId::KEPT, argc, argv);
    const FrameResult& frame = *run.rf.frame;
    const auto& channels = frame.products.get<Channels>(product::CHANNELS);
#ifdef BOLT_KEPT4_COUNTERS
    // Reuse the same binding for diagnostic comparisons. Each digit
    // selects row cooperation (1), launch bounds (2), counters (4).
    const char* sweep = std::getenv("BOLT_KEPT4_SWEEP");
    const char* trial = std::getenv("BOLT_KEPT4_TRIAL_SWEEP");
    if (trial && std::strlen(trial) != run.outputs.size())
        throw std::invalid_argument("one trial digit per replay");
    if (sweep && std::strlen(sweep) != run.outputs.size())
        throw std::invalid_argument("one sweep digit per replay");
#endif
    for (const auto& output : run.outputs) {
#ifdef BOLT_KEPT4_COUNTERS
        if (trial) {
            int mode = *trial++ - '0';
            setenv("BOLT_KEPT4_POOL", mode & 1 ? "1" : "0", 1);
            setenv("BOLT_KEPT4_TOUCH", mode & 2 ? "1" : "0", 1);
            setenv("BOLT_KEPT4_TILE", mode & 4 ? "1" : "2", 1);
            std::printf("KEPT4_TRIAL mode=%d\n", mode);
        }
        if (sweep) {
            int flags = (*sweep++) - '0';
            if (flags < 0 || flags > 7)
                throw std::invalid_argument("invalid sweep digit");
            setenv("BOLT_KEPT4_ROWS", flags & 1 ? "1" : "0", 1);
            setenv("BOLT_KEPT4_OCC", flags & 2 ? "1" : "0", 1);
            setenv("BOLT_KEPT4_HW", flags & 4 ? "1" : "0", 1);
            std::printf("KEPT4_SWEEP flags=%d\n", flags);
        }
#endif
        say_begin("the frame's stage kept relation");
        KeptLedger ledger;
        const char* setting = std::getenv("BOLT_KEPT4_REPLAY");
        const bool timed = setting && *setting == '1';
#ifdef BOLT_KEPT4_COUNTERS
        const char* mode = std::getenv("BOLT_KEPT4_HW");
        bool hw = timed && mode && *mode == '1';
        if (hw)
            kept_counters::start();
#endif
        auto epoch =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
                .count();
        auto begin = std::chrono::steady_clock::now();
        const auto relation = exit_relation(frame.carrier(), frame.scene(), frame.operators(), run.chosen, run.counts,
                                            &ledger, &channels);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        if (timed)
            std::printf("KEPT_REPLAY_TIMES epoch_ms=%lld stage_ms=%.3f\n", static_cast<long long>(epoch), ms);
#ifdef BOLT_KEPT4_COUNTERS
        if (hw)
            kept_counters::report(ms);
#endif
        say_begin("write G");
        replay::write_g(output, relation);
        std::printf("KEPT_REPLAY rows=%d nnz=%zu file=%s\n", relation.unknowns, relation.col_in.size(),
                    output.string().c_str());
    }
    return 0;
}

int main(int argc, char** argv) {
    return run_program(program_main, argc, argv);
}
