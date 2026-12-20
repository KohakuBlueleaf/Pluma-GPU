// The strips of the receiver's own shadows against the cones (SkyCone, ramp.cuh): which sides of a cone are lines of a strip, and the lines' form. Against a
// strip each side of a cone is off it (the cone is not on the strip), holds on all of it (the side is dropped) or is a line of the strip; a strip with no cone on
// it is open, one with a cone that has no line left is dark, any other is cut by the lines of its cones, and its open area is found by strip_warp.cuh (the
// integral over its height of the open length, linear in y between the heights where two lines cross). Coordinates are relative to the strip's centre.
// Compiles for the host and the device; no trace call inside.
#pragma once
#include "src/read/physics/ramp.cuh"

namespace bcu {

    // The classes of strips by their number of lines (the work of the area grows with it): the lines a class holds at most.
    constexpr int STRIP_CLASSES = 8;
    constexpr float STRIP_BREAK_GAP = 8.0f * FLT_EPSILON;  // the least separation of two break heights, in the strip's half height

    // (the lines a class holds at most: 4, 8, 16, 32, 64, 128, 256, then more)
    BCU_FN int strip_class(int lines) {
        int c = 0;
        for (int most = 4; c < STRIP_CLASSES - 1 && lines > most; most *= 2) {
            ++c;
        }
        return c;
    }

    enum StripKind : int { STRIP_OPEN = 0, STRIP_DARK = 1, STRIP_CUT = 2 };

    // One cone against a strip (centre cx, cy, half sizes hx, hy): `off` where the cone is not on the strip, else which sides hold on all of it and how many
    // sides stay as lines.
    struct ConeAgainst {
        bool off;
        bool hold[4];
        int kept;
    };

    BCU_FN ConeAgainst strip_cone_against(const SkyCone& cone, float cx, float cy, float hx, float hy) {
        ConeAgainst r{false, {true, true, true, true}, 0};
        for (int side = 0; side < 4; ++side) {
            const float3 p = cone.p[side];
            const float mid = p.x * cx + p.y * cy + p.z, ext = fabsf(p.x) * hx + fabsf(p.y) * hy;
            r.off = r.off || mid + ext <= 0.0f;
            r.hold[side] = mid - ext >= 0.0f;
            r.kept += r.hold[side] ? 0 : 1;
        }
        return r;
    }

    // A side of a cone as a line of the strip: of kind 0 (a lower bound) or 1 (an upper bound) the bound at the height y is x = a y + b; of kind 2 (no x in it)
    // the side holds where a y + b >= 0.
    BCU_FN void strip_line(const float3& p, float cx, float cy, signed char* kind, float* a, float* b) {
        const float mid = p.x * cx + p.y * cy + p.z;
        if (p.x == 0.0f) {
            *kind = 2;
            *a = p.y;
            *b = mid;
        } else {
            *kind = p.x > 0.0f ? 0 : 1;
            *a = -p.y / p.x;
            *b = -mid / p.x;
        }
    }

    // The strip against the cones: STRIP_OPEN where no cone is on it, STRIP_DARK where a cone covers it, else STRIP_CUT with the number of its lines in *lines.
    BCU_FN int strip_kind(const SkyCone* cones, int count, float cx, float cy, float hx, float hy, int* lines) {
        int n = 0;
        for (int c = 0; c < count; ++c) {
            const ConeAgainst r = strip_cone_against(cones[c], cx, cy, hx, hy);
            if (r.off) {
                continue;
            }
            if (r.kept == 0) {
                *lines = 0;
                return STRIP_DARK;
            }
            n += r.kept;
        }
        *lines = n;
        return n > 0 ? STRIP_CUT : STRIP_OPEN;
    }

}  // namespace bcu
