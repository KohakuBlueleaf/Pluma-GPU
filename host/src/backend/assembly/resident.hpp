#pragma once
#include "src/kept/assembly/rows.cuh"
#include <memory>
#include "wave.hpp"

namespace bolt::assembly2 {
    struct Resident {
        std::vector<Pattern> patterns;
        std::vector<Sample> samples;
        std::vector<Frame> frames;
        std::vector<Sender> senders;
        std::vector<Target> targets;
        std::vector<Candidate> faces;
        std::vector<Run> lists;
        std::vector<Answer> answers;
        std::vector<Line> lines;
        std::shared_ptr<Line> ordered;
        int orderedCount = 0;
        Real boundary;
        int batches = 0;
        View view(const Wave& w, const std::vector<int>& offsets) const {
            return {senders.data(), targets.data(), frames.data(),     patterns.data(), samples.data(), lists.data(),
                    faces.data(),   offsets.data(), w.frontier.data(), w.roots.data(),  boundary};
        }
    };
    void rows(Device*, const Wave&, const std::vector<int>&, Resident&);
}  // namespace bolt::assembly2
