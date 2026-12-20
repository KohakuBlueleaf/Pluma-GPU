// The rounding of the world's coordinates, and what comes of it. How far inside its cell a piece lying in a face of the cell is put in the world's acceleration structure. Where the pieces of two cells lie on one surface
// (a body standing on a table), the line meets the piece of the cell it comes from first, as the CPU program's march from cell to cell does; in one structure the two
// are at one distance and the hardware returns either, so each is put inside its own cell by a few last places of the scene's largest coordinate, more than the
// rounding of the distance a trace returns. A hit on such a piece is moved back along the line to the true face.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

    // The rounding of a world coordinate: a line that starts on a surface may find its neighbouring triangle (another plane) a few such units ahead, which is the surface
    // it starts on and not a surface it meets. A line leaving a surface starts START_CLEARANCE_ULPS of the origin's largest coordinate ahead; the offset of the pieces in
    // the faces is larger than the largest clearance, so that a line going out through a face still meets the piece of the cell across.
    constexpr float FACE_OFFSET_ULPS = 8.0f, START_CLEARANCE_ULPS = 4.0f;
    constexpr float FACE_OFFSET_ULP = 1.1920929e-7f;  // the spacing of single precision numbers about 1

    BCU_FN float face_offset(float extent) { return FACE_OFFSET_ULPS * FACE_OFFSET_ULP * extent; }
    BCU_FN float start_clearance(float3 o) { return START_CLEARANCE_ULPS * FACE_OFFSET_ULP * fmaxf(fabsf(o.x), fmaxf(fabsf(o.y), fabsf(o.z))); }

}  // namespace bcu
