// The post of a supplied field made from what the device solver already holds (docs: out/orders/hand-1.md).
//
// solve(supplied_field) of the host builds the whole solve around a loop that runs no round, and then does the post
// (xu, in_field, the ledger, what G landed, the first flight, the cells' callbacks). With BOLT_HAND_POST=1 and the
// context of the solver that made the field (SolveOptions::resident) the post alone is made here:
//   - no transport H on the host for the solve (the differences stage, which needs it, gets the one made beside the
//   post),
//   - no second upload of F, G and H to a context of the solve's cache, no coarse level,
//   - H u, the right-hand sides, the first flight and F xtot from the resident solver (cuda::Solver),
//   - what G lands (and its incident twin) by kernels over the device arrays of G.
// A request this path cannot serve (no resident solver, another size, a relation without a flight) is answered by
// std::nullopt and the host path makes it.
#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "bolt/backend/solve/solve.hpp"
#include "bolt/backend/solve/transport.hpp"

namespace bolt::hand {

    // The pieces of solve.cpp the post shares (its callbacks' runner and its test of independence), handed over so that
    // nothing is written twice.
    struct Services {
        void (*run_callbacks)(CallbackWhen, const std::vector<UnifiedCell>&, const Operators&, const EntryNumbering&,
                              const std::vector<Colour>& u, const std::vector<Colour>& in_field,
                              const std::vector<Colour>& rhs, const std::vector<Colour>& landed,
                              const std::vector<char>& dark, FieldSolution&) = nullptr;
        bool (*independent)(const std::vector<UnifiedCell>&, CallbackWhen) = nullptr;
    };

    // BOLT_HAND_POST (the path) and BOLT_HAND_CHECK (also the host path, from the same field, and their difference).
    bool requested();
    bool check_requested();

    std::optional<FieldSolution> post(const std::vector<UnifiedCell>& cells, const Operators& ops,
                                      const AssembledScene& scene, const std::vector<Colour>& S,
                                      const std::vector<Colour>& laid_in, const SolveOptions& options,
                                      const EntryRelation* relation, const Services& services);

    // Starts the transport of this scene on a thread (what the differences stage reads of H): called by the program as
    // soon as the scene is assembled, so that it is made by the time the post ends. Does nothing without
    // BOLT_HAND_POST.
    void prefetch_transport(const AssembledScene& scene);

    // The host's copy of G (the rows and columns, the crossings and the incident twin) made from the card's by the
    // handles' own download, where it is not there: the post reads none of it; the host path, the check and a refused
    // post do.
    void ensure_host_relation(const EntryRelation& relation);

    // The transport the post made beside itself for the differences stage of this scene (null: none held, the caller
    // makes its own); taken once.
    std::shared_ptr<const Transport> take_transport(const AssembledScene& scene);

    // Prints the largest relative difference of every product of `hand` against `host` (integers and decisions: equal
    // or not); returns whether the decisions are equal.
    bool compare(const FieldSolution& hand, const FieldSolution& host, const char* what);

    // The differences stage's own products of two solutions made by make_differences on copies of them.
    void compare_differences(const AssembledScene& scene, const Operators& ops, const EntryRelation* relation,
                             const FieldSolution& hand, const FieldSolution& host);

}  // namespace bolt::hand
