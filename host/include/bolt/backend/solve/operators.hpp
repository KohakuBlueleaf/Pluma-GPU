// The cells' operators on the assembly's entries (docs/implementation.md 6.4): each
// cell's field part expressed on the entries the assembly gave it, and applied as one
// operator F on the scene's unknowns. The solve sees nothing of a cell but its blocks.
//
// The unknowns are the assembly's (EntryNumbering): the global entries first, then each
// cell's private unknowns. F reads the in-entries and the private unknowns and writes
// the out-entries and the private unknowns; a vector by unknown has the in-entries' and
// the out-entries' places in one array (a vector that is a field on the in-entries has
// zeros on the out-entries, and the reverse).
#pragma once

#include <memory>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/storage.hpp"

namespace bolt {

    struct EntryRelation;  // relation.hpp
    class Carrier;         // carry/carrier.hpp
    class Channels;        // channels/channels.hpp
    class OperatorMaker;   // operator_maker.hpp

    // The field parts of all cells of a scene.
    struct Operators {
        // By cell given: its field part on the assembly's entries (equal cells built by
        // the framework share one); null for a cell with no region.
        std::vector<std::shared_ptr<const FieldPart>> parts;
        // By cell given: the builder's losses by the cell's in-entry (its own
        // numbering); null where `express` made the part (the cell states no losses).
        std::vector<std::shared_ptr<const FieldLosses>> losses;
        // By cell given: what the builder made of it (its exits, handed on to the entry
        // relation, and its out-entries' beams); null where `express` made the part.
        std::vector<std::shared_ptr<const BuiltFieldPart>> built;
        // By global entry: the unevenness s2 of what receives the light, inside the entry, with
        // what the receiver hands on of the pattern (5.2): on an in-entry, s2_eff = its own s2
        // (`spread_direct`) plus, over the out-entries its light leaves by after a field-law
        // event, weight x the hand-on factor (hand_on_factor, ray_share.hpp: 0 by default, the
        // receivers' direct spread alone; 1 the derived bound, whose series does not settle in a closed
        // lossless scene; counts.hand_on) x the spread of what receives that out-entry's light, a fixed
        // point iterated until its largest change is below the smallest noise of the direct
        // estimates (`spread_sweeps` sweeps); on an out-entry, the neighbour's in-entries' s2_eff
        // by the hand-over, weighted by what lands there, or the empty space's table's own
        // spread where the part is exposed PLUS what the receivers the table lands that out-entry's
        // light on hand on (the same weight x hand-on factor x s2_eff, summed over the in-entries of the
        // table's column: the code adds it, in the same fixed point); 0 where the neighbour states
        // none (a cell made by `express`). The hand-over's and the table's weights are those of the
        // transport the solve uses: made after the landing rule (below) has rescaled them.
        std::vector<Real> spread;
        // By global in-entry: the direct s2 (the cell's own lines); 0 on out-entries.
        std::vector<Real> spread_direct;
        int spread_sweeps = 0;
        // FINE CONTENT (build_field.hpp, in_fine): by global in-entry the share of its even light
        // whose path is decided by content finer than the entries; 0 everywhere where no cell has
        // any. Under NEEDED, by cell and by exit (BuiltFieldPart::exits) the fine content of the
        // in-entry the exit's line lands on one step after it (the landing rule, 5.2), empty for a
        // cell none of whose exits can reach any.
        std::vector<Real> fine;
        std::vector<std::vector<Real>> exit_fine;
        // The ray share r of a line that leaves a cell by an out-entry after a field-law event, by
        // cell, out-entry and the in-face of the line (ray_share, from the cell's beam of the lines of
        // that face and `spread` of what receives the light; for a cell the builder did not make,
        // ray_share with no beam).
        ShareTable shares;
        // The carrier and the channels the landing rule made for itself (when prepare_operators was
        // given none), kept so that a frame that binds the cells itself (run_frame_bound) takes them
        // as its own instead of making a second pair; null when none were made or the rule did not
        // run. Made on the cells' and the scene's buffers: see Channels::rebind.
        std::shared_ptr<Carrier> carrier;
        std::shared_ptr<Channels> channels;
        // The framework's builder: cells it built, cells that took a built part from
        // the cache, lines it walked (misses only).
        long builds = 0, cache_hits = 0, lines = 0, landing_probes = 0;
        // The answers the builder's lines asked of the ray parts, of them the events, and
        // the lines drawn at the events (misses only).
        long answers = 0, events = 0, line_draws = 0;
        // Cells whose part `express` made, and what the parts they made say it cost (the
        // sum of their `made`, a name once).
        long expressed = 0;
        MadeCost made;
        // The storage mode the cells' IN -> OUT blocks are held in.
        StorageMode mode;
    };

    // For every cell with a region its field part on `scene`'s entries: the cell's
    // `callbacks.express(entries)` when it is set, else the framework's builder through
    // the ray part with `counts` (through one FieldCache: equal cells are built once).
    // `express` is called EXACTLY ONCE a cell, with the cell's entries of the assembly,
    // before anything else uses the cell. Calls for DIFFERENT cells may run at the same time
    // (the cells with the most in-entries one after another, each by itself, so that what is
    // parallel inside a call has the threads; the others in parallel): a call reads the shared
    // data (the scene) and writes only its own cell's state and the part it returns, and does
    // not depend on the order of the cells. It
    // also rebinds the cell's own state to those entries (its ray part's rows then name
    // them). So after prepare_operators every cell is bound to the assembly's entries
    // (the lamp side and the read run after it), a cell object is bound to one
    // CellEntries at a time, and cells that are copies of one another (they share that
    // state) cannot both stay bound in one scene. A cell with `express` never goes
    // through the cache; only the builder does.
    // The part is also stored as the cell's `field`; a cell with `express_source` then has
    // its source's field form on the same entries stored as `source.field` (a vector on
    // IN or OUT of the wrong length, or on a private set the part does not declare,
    // throws std::invalid_argument); a cell without keeps its lines. The private unknowns
    // are then numbered (number_private_unknowns). Throws std::invalid_argument for a cell with a
    // region and neither `express` nor a ray part, and for a block that does not go from
    // IN or PRIVATE to OUT or PRIVATE (a block with a PRODUCT set is a read's row: kept,
    // never applied here).
    //
    // `mode` is the storage of the cells' IN -> OUT blocks: SPARSE (the default) keeps
    // them as the cell gave them; DENSE and LOW_RANK convert the cell's part after it was
    // validated (convert_field_part; equal cells are converted once), and the operators
    // hold the converted part while the cell keeps its own `field`. LOW_RANK's tolerance
    // is the cost-against-quality knob (storage.hpp); APPLY blocks and private sets'
    // blocks are as the cell gave them.
    //
    // The landing rule (under NEEDED, where a cell has fine content) steps lines one
    // cell-to-cell step with the carrier and the channels of the scene: `carrier` and `channels`,
    // when given (the frame makes them once, from the cells and the assembly before this call,
    // and keeps them as its own products), are the ones used; both must be made from these cells
    // and this scene (the scene object itself: the channels refer to it) and outlive the call.
    // Absent, the landing rule makes its own for the call (a caller outside the frame).
    //
    // `made`, when given, holds by cell what the builder makes of it, made elsewhere with the same counts
    // (equal cells share one); a cell whose place is null is built here.
    //
    // `maker`, when given and holding every build (operator_maker.hpp), makes the spreads and shares (under
    // HandOn::NONE) and the builder's cells' blocks in place of the host.
    Operators prepare_operators(std::vector<UnifiedCell>& cells, AssembledScene& scene, const FieldBuildCounts& counts,
                                const StorageMode& mode = StorageMode{}, const Carrier* carrier = nullptr,
                                const Channels* channels = nullptr,
                                const std::vector<std::shared_ptr<const BuiltFieldPart>>* made = nullptr,
                                OperatorMaker* maker = nullptr);

    // The storage formats an `apply` takes, as bits of a mask (BlockFormat's order).
    constexpr unsigned FORMAT_SPARSE = 1u, FORMAT_LOW_RANK = 2u, FORMAT_DENSE = 4u, FORMAT_APPLY = 8u, FORMAT_ALL = 15u;

    // y = F x by unknown: every block of every cell applied, from its source set (IN or
    // PRIVATE) of x to its destination set (OUT or PRIVATE) of y; the places of x on the
    // out-entries are not read, y is zero on the in-entries. A block of any format is
    // applied (SPARSE, LOW_RANK, DENSE by their stored values, APPLY by the cell).
    // `formats` selects the blocks whose format bit is set. Parallel over cells;
    // an APPLY callback is called from one thread at a time for a cell and may be called
    // from several for different cells. x must have unknown_count places (else
    // std::invalid_argument).
    //
    // `relation` (relation.hpp; absent: every cell's blocks as they are, bit for bit):
    // the KEPT blocks (IN -> OUT) of the cells the relation chooses are NOT applied, and
    // G x is added (the unmixed light of those cells goes by lines and lands as field at
    // its first exit from a cell that mixes it); G is added when `formats` has the
    // SPARSE bit (it is a table), so an APPLY-only application leaves it out.
    std::vector<Colour> apply(const Operators& ops, const AssembledScene& scene, const std::vector<Colour>& x,
                              unsigned formats = FORMAT_ALL, const EntryRelation* relation = nullptr);

    // `apply` of an x that is nonzero only on one cell's in-entries, at the cost of that
    // cell: y (x.size() places, zero before the call) takes the cell's blocks on x and G's
    // rows of the cell's in-entries; the places written are put in `touched`, for the
    // caller to read and to zero again. The result is `apply`'s, to rounding.
    void apply_from_cell(const Operators& ops, const AssembledScene& scene, std::size_t cell,
                         const std::vector<Colour>& x, std::vector<Colour>& y, std::vector<int>& touched,
                         unsigned formats = FORMAT_ALL, const EntryRelation* relation = nullptr);

    // The same without G: the cells' blocks only (the chosen cells' KEPT blocks skipped);
    // what the ledger needs to count each cell's own output.
    std::vector<Colour> apply_blocks(const Operators& ops, const AssembledScene& scene, const std::vector<Colour>& x,
                                     unsigned formats = FORMAT_ALL, const EntryRelation* relation = nullptr);

    // The multiply-adds of one application of F (the sum of cost_of over the cells' parts:
    // a value of a table, a matrix or a factor a channel; an APPLY block's cost is the
    // cell's, not counted) and the values F stores.
    // With a relation: the blocks that are applied (the chosen cells' KEPT blocks left out)
    // and G's values.
    long apply_count(const Operators& ops, const EntryRelation* relation = nullptr);
    long stored_count(const Operators& ops, const EntryRelation* relation = nullptr);

}  // namespace bolt
