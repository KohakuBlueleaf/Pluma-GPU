// The entry relation G of the cells chosen, by lines (docs/implementation.md 6, 6.6: the
// definition's second term of A, M_FR (I - M_RR)^-1 M_RF started at an in-entry of the
// field). Light that is already in the field, enters a cell and leaves it without taking a
// field-law line there (a pass, a mirror's reflection, refracted light, a narrow lobe) is
// RAYS: it goes on by lines through every cell (the empty space's passes, the passes and ray
// lines of the others, chosen or not) until its first field-law line, in some cell, and
// re-enters the field at its first exit from that cell, as the lamp end's lines do (6.6).
//
// For every in-entry of a chosen cell the lines of the builder's own measure (a stratum of
// the piece's position by a sub-square of the entry's direction square: counts l_p and l_d,
// each line its own position and direction, weights summing to 1 a channel) are asked of
// their cell. What takes a field-law line there is DROPPED (the cell's MIXED block, which stays
// in the loop); every pass and ray line that leaves it goes on. The row of the in-entry is
// the weight that landed on each field unknown, per unit flux entering by it. An IN of a cell
// without a ray part is a landing before response (docs/field_in.md). `kept` is the weight
// that left the cell unmixed and `lost` the part that landed nowhere (absorbed on the way,
// sent to the sink, cut). The keys are those of the in-entry and the line (and the cell the
// answer is asked of), so a run is reproducible and the same for any number of threads.
#pragma once
#include "bolt/backend/lamp/kept_totals.hpp"


#include <cstdint>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/unified/ray_share.hpp"

namespace bolt {

    // The counts of the relation: there is no default.
    struct KeptCounts {
        bool want_flight = false;
        // The builder's own counts: positions l_p x l_p for a piece of average shape, l_d x
        // l_d sub-squares of an entry's direction square; lines an in-entry = strata x l_d^2.
        int l_p = 0, l_d = 0;
        // The cuts of a walk, as the lamp end's.
        int max_events = 0, max_steps = 0;
        std::uint64_t stream = 0;
        // For the identity check only: the line stops at its first exit from the cell it
        // entered and is binned there (the cell's own KEPT block's columns, to noise).
        bool cut_at_exit = false;
        // How a line that leaves a cell after a field-law event is shared (ray_share; the
        // beam: the relation's lines of one stage in an out-entry).
        ShareSetting share = ShareSetting::NEEDED;
        // An event with a row (a relation line that lays its row on a patch) is field and rays at once
        // by need: its share e comes from a pilot pass of the relation's own lines (the arriving
        // bundle of each origin in-entry over the patch's bin: make_event_shares); `event_share` >= 0
        // is a FORCED constant for comparison only (-1: by need). `event_depth` bounds the chain.
        Real event_share = -1.0;
        int event_depth = 1;
        bool retain_paths = false;
    };

    // (exit_relation: by global UNKNOWN, an in-entry's or a private unknown's; kept_relation: by entry.)
    // Where the flux of each in-entry went (by global entry; zero on out-entries), a channel
    // each, per unit flux entering: emitted = dropped + absorbed + cut + unresolved + sink +
    // lost + landed + laid_in, to rounding (`unresolved`: the weight of a line a cell ended by a
    // work budget or a channel with no support for first_rays, neither absorbed nor lost).
    // With first_rays, kept = D + R at the split, before later home losses; otherwise the
    // unmixed weight leaving the cell.
    struct KeptLedger {
        std::vector<Colour> emitted, dropped, absorbed, cut, unresolved, sink, lost, landed, laid_in, kept;
        // Lines drawn, answers asked, of them the events and the passes, the lines drawn at
        // the events, the in-entries whose lines were walked, and the cell-to-cell steps of
        // the lines (the channels).
        long lines = 0, answers = 0, events = 0, passes = 0, line_draws = 0, in_entries = 0;
        ChannelCounts channel;
        bool reduced = false;
        KeptTotals totals{};
    };

    // Both makers exclude FIELD_ONLY cells from `by_lines`, even with framework table rays.
    // Any other chosen cell must have a region and a ray part. `ledger` may be null.
    // The lines find their next cell by the channels (the frame's; given none, made here).
    EntryRelation kept_relation(const Carrier& carrier, const AssembledScene& scene, const std::vector<char>& by_lines,
                                const KeptCounts& counts, KeptLedger* ledger, const Channels* channels = nullptr);

    // The relation by ONE walk (docs/implementation.md 6.6, 6.7): the builder walked every
    // line of an in-entry through its own cell once (`ops.built`); each of its exits is
    // shared by ray_share (the cell's own share after a field-law event, 1 with none) and
    // only the ray part is carried on, across cells, by the channels: at its next exit after
    // a field-law event it is shared again (the beam: the relation's lines of that stage in
    // an out-entry), the field part landing in G's row of the in-entry, the ray part going
    // on, until the walk's cut. A chosen cell the builder did not make (`express` with a ray
    // part) has its in-entries' lines walked as kept_relation walks them (its field-law
    // lines are its own field part). The rays' crossings of every entry are counted into the
    // relation's cross_*. With first_rays, only the FIRST row belongs to the field part;
    // later rows belong to G even within the same cell. See docs/transport_binding.md.
    // FIELD IN, RAYS OUT (the definition: every exit of a cell is field and rays at once): the
    // private unknowns of a chosen cell that gives their leaving lines (RayPart::leaving) are
    // sources of the same relation (H): per unknown n = l_p^2 l_d^2 leaving lines, each asked of its
    // cell as a LEAVE line; an event there is dropped (the table's private -> private part), a pass
    // through out-entry o goes on with the share r_o of its weight (ray_share, by a pilot pass of
    // the same lines for the beam) through the cells until its first event with a row, and (1 - r_o)
    // stays the field's: EntryRelation::exit_scale holds it. share=field: no H, no scale.
    EntryRelation exit_relation(const Carrier& carrier, const AssembledScene& scene, const Operators& ops,
                                const std::vector<char>& by_lines, const KeptCounts& counts, KeptLedger* ledger,
                                const Channels* channels = nullptr);

}  // namespace bolt
