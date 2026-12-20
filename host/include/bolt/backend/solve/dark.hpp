// The structurally dark unknowns of a scene (docs/implementation.md 6.4): the entries and the
// private unknowns that nothing can ever put light on. Exact and known before the solve: a graph
// reachability over the operators' non-zero structure from the sources. An unknown is LIT when
// the right-hand side holds light on it (the lamp end's S, a source's field form, the relation's
// landing of the laid-in light), or when light is laid on it (an in-entry), or when some LIT
// unknown has a non-zero in a block that feeds it (in -> out, in -> private, private -> out,
// private -> private; the relation's values in place of the chosen cells' KEPT blocks) or in the
// transport (an in-entry is fed by the out-entries the hand-over and the table land on it). An
// unknown that is not LIT is DARK: no light ever arrives there, whatever the solve does. A block
// in the APPLY format has no visible structure: it feeds every unknown of its to-set from any
// LIT unknown of its from-set.
#pragma once

#include <memory>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/colour.hpp"

namespace bolt {

    struct EntryRelation;

    struct DarkSet {
        // By unknown (the assembly's numbering): 1 where the unknown is dark.
        std::vector<char> dark;
        // The non-zeros read (the structure's edges, the relation's values and the transport's
        // included) and the dark unknowns.
        OpCount edges = 0;
        long dark_entries = 0, dark_private = 0;
    };

    // The graph the reachability walks (the blocks' and the transport's edges by source): a
    // function of the structure alone, made before the right-hand side is known.
    struct DarkGraph;
    std::shared_ptr<const DarkGraph> dark_graph(const Operators& ops, const AssembledScene& scene,
                                                const EntryRelation* relation);

    // The dark set of `rhs` and `laid_in` over a graph made by dark_graph for the same structure.
    DarkSet dark_unknowns(const DarkGraph& graph, const Operators& ops, const AssembledScene& scene,
                          const std::vector<Colour>& rhs, const std::vector<Colour>& laid_in,
                          const EntryRelation* relation);

    // `rhs`: the solve's right-hand side b = S + F laid_in; `laid_in`: the flux laid on the
    // in-entries (both by unknown). `relation`: null or the relation of the chosen cells.
    DarkSet dark_unknowns(const Operators& ops, const AssembledScene& scene, const std::vector<Colour>& rhs,
                          const std::vector<Colour>& laid_in, const EntryRelation* relation);

}  // namespace bolt
