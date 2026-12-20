// read_scene snapshots and the two stage replays. A recipe reconstructs the
// non-serializable cell bindings and maps. The solved field comes from disk.
#pragma once

#include <filesystem>

#include "read_frame.hpp"

namespace bolt::setup::replay {
    namespace fs = std::filesystem;

    enum class StageId { KEPT, READ };

    // Empty if disabled. Reserve a fresh subdirectory before starting a long run.
    fs::path begin_dump(StageId stage, const ReadKeys& keys);
    void capture(const fs::path& dir, StageId stage, const std::string& scene, const ReadKeys& keys,
                 const ReadFrame& rf, const std::vector<Real>& picture = {});

    void write_g(const fs::path& path, const EntryRelation& g);
    void write_mean(const fs::path& path, const CarryCamera& camera, const std::vector<Real>& mean);

    struct Replay {
        ReadFrame rf;
        ReadKeys keys;
        KeptCounts counts;
        std::vector<char> chosen;
        std::vector<fs::path> outputs;

        // Usage: {kept,read}_replay SNAPSHOT_DIR OUTPUT [REPS]
        Replay(StageId stage, int argc, char** argv);
    };
}  // namespace bolt::setup::replay
