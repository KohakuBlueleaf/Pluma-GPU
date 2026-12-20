// A tap on the answers of the cells that offer one (the formula kind): a program may install one to see each
// answer, its line and its receiver calls (the answer check). None is installed by default; a cell asks
// `answer_tap()` once a call and answers by itself when it is null.
#pragma once

#include <functional>

#include "bolt/unified/ray_part.hpp"

namespace bolt {

    struct AnswerSurfaceTables;
    struct AnswerSurfaceInputs;

    class AnswerTap {
    public:
        virtual ~AnswerTap() = default;
        // The answer of the cell `id` (AnswerTables::id) to `line`: the tap calls `answer` and returns its result.
        // `expressed`: the cell's field form exists (its tables then hold what this answer reads).
        virtual Answer call(const void* id, bool expressed, bool charts_ready, const Line& line, Receiver& row,
                            const std::function<Answer(const Line&, Receiver&)>& answer) = 0;
        // During table export only, let the check ask the original triangle callback about a recorded
        // handle. The callback stays with the tap, outside the plain host and device tables.
        using SurfaceReference = std::function<AnswerSurfaceInputs(const Handle&)>;
        virtual void surface_reference(const AnswerSurfaceTables*, SurfaceReference) {}
    };

    // The installed tap, or null.
    AnswerTap* answer_tap();
    void set_answer_tap(AnswerTap* tap);

}  // namespace bolt
