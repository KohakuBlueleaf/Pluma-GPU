// The patch lookups of PatchSet on the device (patches.find, leaving_state,
// arriving_state), written once for the arrival stage and the walk (private to
// frontend/formula/device/tau). The bodies are in tau_patch_impl.cuh, written
// with the walk.
#pragma once

#include "tau_static.hpp"

namespace bolt::tau {

    // patches.find(piece, side, point, -1): the GLOBAL patch the point of the
    // (GLOBAL) piece lies on, met on `side` (+1 front, -1 back), or -1.
    __device__ inline int tau_find(const TauStatic& S, int piece, int side, float3 point);

    // PatchSet::leaving_state / arriving_state: the GLOBAL leaving (arriving) state
    // of the (GLOBAL) patch whose square holds the direction `away` (pointing off
    // the surface), or -1.
    __device__ inline int tau_leaving_state(const TauStatic& S, int patch, float3 away);
    __device__ inline int tau_arriving_state(const TauStatic& S, int patch, float3 away);

} // namespace bolt::tau
