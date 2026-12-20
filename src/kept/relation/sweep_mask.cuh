#pragma once
// The route of the masked cells: the geometric half of mask_query (the alpha-tested
// march), sending a hole or an exit to Pass and a covered hit with a law patch to
// SurfaceLaw. Every meeting mask_query refuses fails the origin as the walker does.
#include "sweep.cuh"
#include "mask.cuh"

namespace bolt::resident::sweep {}  // namespace bolt::resident::sweep
