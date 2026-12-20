// The fixed part of a repeated Flight read (reader.hpp FlightPrefix): the row of a camera line's first event is a function of the solved field and of where the line starts,
// none of a draw, so the first repetition keeps it and a later one takes it instead of reading the event again.
#pragma once
#include "src/read/physics/lines.cuh"

namespace bcu {

    // Whether the camera line q of slot q is the first event of its pixel and a repetition may keep or take its row: a camera line, no reader's, no event before it.
    __device__ __forceinline__ bool keepable_line(const Lines& lines, int q) { return lines.mode[q] == LINE_CAMERA && (lines.flags[q] & PF_READER) == 0 && lines.events[q] == 0; }

    // A line of a later repetition: whether the first one kept the row of the event of line q (nothing is read of it: no surface is prepared, no lobes' mask made).
    __device__ __forceinline__ bool holds_kept(const Kept& kept, const Lines& lines, int q) {
        return kept.reuse != 0 && lines.rep[q] > 0 && keepable_line(lines, q) && __float_as_int(kept.field[lines.pixel[q]].w) != 0;
    }

    // The row, class, readiness and chart of the event of line q from what the first repetition kept; false where it kept nothing (the event is read).
    __device__ __forceinline__ bool take_kept(const Kept& kept, const Lines& lines, const Events& events, const Picture& picture, int q) {
        if (!holds_kept(kept, lines, q)) {
            return false;
        }
        const int pixel = lines.pixel[q];
        const float4 f = kept.field[pixel];
        picture.value[q] = make_float4(f.x, f.y, f.z, 0.0f);
        picture.klass[q] = ROW_COMPLEMENT;
        events.ready[q] = __float_as_int(f.w);
        events.chart[q] = kept.chart[pixel];
        return true;
    }

}  // namespace bcu
