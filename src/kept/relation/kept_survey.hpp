#pragma once
#include "bolt/core/colour.hpp"
#include <vector>

namespace bolt::resident {
    struct Event {
        int cell, piece;
        Vec2 st;
        Colour weight;
    };
    struct EventRange {
        int start, count, bundle, offset, host_start, host_count;
    };
    struct EventBatch {
        const Event* data = nullptr;
        std::vector<EventRange> ranges;
        std::vector<char> invalidate;
        int size = 0;
    };
    struct SurveySample {
        int piece, bundle;
        Vec2 st;
        Colour weight;
    };
    struct SurveyGrid {
        Vec2 median;
        Real receiver, quarter[4], measure[4];
    };
    struct SurveyValue {
        Real share;
        int adaptive;
    };
    std::vector<SurveyValue> survey_gpu(const std::vector<SurveyGrid>& grids, std::vector<SurveySample>& input,
                                        EventBatch& batch, const std::vector<int>& base);
}  // namespace bolt::resident

namespace bolt::resident {
    // Private LEAVE probe per source (unit weight by default; arbitrary Colour weight under BOLT_KEPT_SWEEP=1).
    struct BeamSample {
        int beam, sub, bin;
        Colour w = {1, 1, 1};
    };
    struct BeamGrid {
        int offset, size;
    };
    struct BeamEntry {
        int grid;
        Real receiver, measure[16];
    };
    std::vector<Real> source_shares_gpu(const std::vector<BeamSample>& samples, const std::vector<BeamEntry>& beams,
                                        const std::vector<BeamGrid>& grids, const std::vector<Real>& measure,
                                        bool weighted = false);
}  // namespace bolt::resident
