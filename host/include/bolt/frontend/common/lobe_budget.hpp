// The budget of an event's lobe (private to the frontends: the kind of cell that owns the law gives
// it, the formula kind reads it). An event's response is a measure over the leaving directions: exact
// BRANCHES (a mirror's reflection, a smooth interface's two lines) and density LOBES (a diffuse term,
// a rough reflection). The law's lobe i carries a FLUX BUDGET A_i per channel, the albedo of that
// part of the response at the arrival, and the budgets and the branches' weights add to at most 1 in
// every channel, algebraically: the response is passive at the arrival that made it. The law's draws
// of a lobe (a lattice of numbers) estimate only the conditional distribution of its directions.
// A BUDGET IS THE LAW'S INTEGRAL: the integral of that part of f cos over the directions, the coat's
// attenuation inside it, never a bound of it; a lobe whose integral is not available in closed or
// tabulated form would have the lattice's own estimate capped by the bound (the kinds have none).
#pragma once

#include <functional>
#include <span>
#include <vector>

#include "bolt/core/colour.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    // For the event `handle` and its i-th line (a ray line, or i = n the field-law line) and the
    // numbers `us` of a lattice of draws: true when the law gives that line a budget, with `*budget`
    // the lobe's flux budget (a channel each: a function of the material and the arrival only, made
    // once for the whole lattice) and `(*raw)[k]` the weight the law gives draw k before the draw is
    // dropped for lying on the other side of the geometric surface than the lobe's own normal (a
    // dropped draw is flux the law absorbs: it stays in the sum of the draws' weights and carries
    // nothing). False: the line is a branch or the law has no budget for it; its own weights stand.
    // `reference`, when not null and `fine` above 0 (the program's key `bfine`): the law's integral of the lobe by
    // a fine quadrature of `fine` points along each axis (a diagnostic of the accounts, made for a few
    // arrivals of each material and lobe; slow), or a negative value where the callback does not make one.
    using LobeBudgetFn = std::function<bool(const Handle& handle, int line, const std::vector<Vec2>& us, Colour* budget,
                                            std::vector<Colour>* raw, Colour* reference, int fine)>;

    // Optional joint evaluation for formula cells. One draw supplies both the public line (after the
    // shading normal test) and the raw weight (before it). False asks for the separate calls as usual.
    using LobeLatticeFn = std::function<bool(const Handle&, int line, std::span<const Vec2> us,
                                             std::span<LineDraw> draws, Colour* budget, std::span<Colour> raw)>;

}  // namespace bolt
