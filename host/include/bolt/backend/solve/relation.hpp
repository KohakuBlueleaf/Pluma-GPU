// The entry relation G (docs/implementation.md 6, the definition's second term of A): the
// light that is already in the field, enters a cell and leaves it WITHOUT being mixed (a
// pass, a mirror's reflection, refracted light, a narrow lobe: no field-law line taken
// in that cell) is RAYS: it goes on by lines, across cells, through every pass and ray
// line, until it first takes a field-law line in some cell, and enters the field again
// at its first exit from that cell. A_F = M_FF + M_FR (I - M_RR)^-1 M_RF; G is the part of
// the second term that starts at an in-entry of the field.
//
//   G[global unknown <- global in-entry]: of the flux that enters by that in-entry
//   (uniform in its bin, the builder's measure), the share that leaves the entry's cell as
//   lines and first is written in a row by a cell onto that unknown (anywhere in the scene).
//   Targets are OUT and private unknowns, or the IN itself when a line stops on a
//   field-only cell before the response (docs/field_in.md).
//
// It is made ONCE BEFORE THE LOOP (by the lamp side's lines, or from the cells' own KEPT
// blocks: relation_from_kept_blocks) and applied IN THE LOOP in place of the KEPT blocks of
// the cells chosen: u_out = (MIXED blocks, private blocks) x + G x_in + S. The cells that
// are chosen are a vector by cell: the empty space never (its passage stays its table).
#pragma once

#include "bolt/backend/solve/device_relation.hpp"
#include <functional>
#include <memory>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/colour.hpp"

namespace bolt {

    // What making the relation counted (for the cost table).
    struct RelationMaking {
        long lines = 0, segments = 0, answers = 0;
        long long dispatched = 0, pilot_dispatches = 0;
    };

    // One value of G.
    struct RelationValue {
        // `in`: global IN or private source; `out`: global OUT, private or IN target.
        int in = 0, out = 0;
        Colour weight{};
    };

    enum class PathHistory : unsigned char { UNKNOWN, STRAIGHT, CHANGED };

    // One crossing before reduction by entry. Incoming records also retain the
    // preceding outgoing entry; a terminal arrival is not a transit crossing.
    struct RelationVisit {
        int entry, preceding;
        Colour weight;
        PathHistory history;
        bool terminal;
    };
    struct RelationPath {
        int origin = -1;
        std::vector<RelationVisit> visits;
    };
    using RelationPaths = std::vector<RelationPath>;

    // Registration follows moved vector allocations. A deep copy owns fresh, pageable storage.
    struct RelationRegistration {
        std::shared_ptr<void> owner;
        RelationRegistration() = default;
        RelationRegistration(RelationRegistration&&) = default;
        RelationRegistration& operator=(RelationRegistration&&) = default;
        RelationRegistration(const RelationRegistration&) {}
        RelationRegistration& operator=(const RelationRegistration& other) {
            if (this != &other)
                owner.reset();
            return *this;
        }
    };

    struct EntryRelation {
        // Release before vector assignment and before member destruction.
        RelationRegistration registration;
        EntryRelation() = default;
        EntryRelation(const EntryRelation&) = default;
        EntryRelation(EntryRelation&&) = default;
        EntryRelation& operator=(const EntryRelation&) = default;
        EntryRelation& operator=(EntryRelation&&) = default;
        ~EntryRelation() { registration.owner.reset(); }

        bool tagged = false;
        std::vector<RelationValue> straight_inc, straight_out;
        std::shared_ptr<const RelationPaths> paths;
        // The number of global entries (in and out together: the assembly's numbering), and
        // the number of unknowns of the field (the entries, then the cells' private unknowns).
        int entries = 0, unknowns = 0;
        // Sparse rows by global SOURCE unknown (CSR: `row_start` has unknowns + 1 places): an
        // in-entry (G: field in, rays out) or a private unknown of a cell that gives its leaving
        // lines (H: its exit, field and rays at once); the unknowns it lands on (`row_out`: an
        // entry or a private unknown) and the weights, a channel each.
        std::vector<int> row_start, row_out;
        std::vector<Colour> row_weight;
        // The same by global unknown (CSR, `col_start` has unknowns + 1 places; made with the
        // rows by make_relation): the source unknowns it receives from; what apply gathers by, in
        // parallel.
        std::vector<int> col_start, col_in;
        std::vector<Colour> col_weight;
        // By global unknown (zero on out-entries): `kept`, the share of the source's flux
        // assigned to G or H. With first_rays it includes D + R, not just home exits.
        // `lost` includes subsequent absorption, sink, cut and unresolved weight:
        // kept = the row's sum + lost, per channel, to rounding.
        std::vector<Colour> kept, lost;
        // By global out-entry (`entries` places, or empty: 1 everywhere): the share (1 - r) of a
        // chosen cell's private -> out-entry values that stays the field's; r goes on as lines
        // (H). The ONE place of the shares of an expressed cell's exits: apply_blocks,
        // apply_from_cell and the coarse level read it, nothing else holds a scaled copy.
        std::vector<Real> exit_scale;
        Real scale_of(int out) const {
            return exit_scale.empty() ? Real(1.0) : exit_scale[static_cast<std::size_t>(out)];
        }
        // By cell: whether the cell's KEPT blocks are replaced by G in the loop (the
        // cells whose unmixed light goes by lines).
        std::vector<char> by_lines;
        RelationMaking made;
        // The rays' crossings by global source unknown (CSR, `cross_start` has unknowns + 1 places
        // or is empty): of the flux of the source, what crosses each global entry as a ray (the
        // light the field does not hold where it crosses); empty where not made.
        std::vector<int> cross_start, cross_entry;
        std::vector<Colour> cross_weight;
        // The INCIDENT twin of the landing rows whose target is a PRIVATE unknown (CSR by global
        // target unknown, `inc_start` has unknowns + 1 places or is empty): per unit of the source's
        // flux, the light that ARRIVED at the private unknown before its response (Receiver::add_incident),
        // beside the row's weight (after the response). Applied with the same solution as the landing
        // (apply_relation_incident), handed to the cells' callback beside it (CallbackTakes::
        // RELATION_INCIDENT). It never holds the correction's source.
        std::vector<int> inc_start, inc_in;
        std::vector<Colour> inc_weight;

        // The values stored (a value a colour or an index: both compressed copies of the rows, by row
        // and by column, the two vectors by entry, and the rays' crossings) and the multiply-adds of
        // one application (a value, a channel).
        long stored() const {
            return static_cast<long>(row_out.size() + col_in.size() + kept.size() + lost.size() + cross_entry.size() +
                                     inc_in.size());
        }
        long multiply_adds() const { return static_cast<long>(row_out.size()); }
        std::shared_ptr<const DeviceRelation> device_g;
        // Auxiliary views share the relation lifetime. Crossings use the
        // by-source orientation and private incidents the by-target one.
        std::shared_ptr<const DeviceRelation> device_crossings, device_incidents;
        // Publishes the device crossings and incidents when the picture first needs them.
        std::function<void(EntryRelation&)> publish_auxiliary;
        bool chosen(std::size_t cell) const { return cell < by_lines.size() && by_lines[cell] != 0; }
    };

    // The relation of `values` (`in` any global unknown, `out` any global unknown, both below
    // `unknowns`; several values of one pair are kept as given), with `kept` and `lost` by
    // global unknown and the cells chosen. Throws std::invalid_argument for an index out of
    // range or vectors of another size.
    // `incident` (default none): the incident twin values, `out` a private unknown and `weight` the
    // incident light per unit of the source `in` (EntryRelation::inc_*).
    EntryRelation make_relation(int entries, int unknowns, const std::vector<RelationValue>& values,
                                std::vector<Colour> kept, std::vector<Colour> lost, std::vector<char> by_lines,
                                const RelationMaking& made, const std::vector<RelationValue>& incident = {});

    // y += (G, H) x by unknown: for every global unknown the sum over its source unknowns of
    // weight x[source]; x and y have at least `unknowns` places (x is the loop's whole vector). Parallel over
    // the unknowns (each y place is written by one thread).
    void apply_relation(const EntryRelation& relation, const std::vector<Colour>& x, std::vector<Colour>& y);

    // y += G x on the private unknowns only (the unknowns from `entries` on): what G lands on the
    // cells' private unknowns from x; the other places of y are not written. Returns the number
    // of values applied.
    long apply_relation_private(const EntryRelation& relation, const std::vector<Colour>& x, std::vector<Colour>& y);

    // y += the incident twin of G x on the private unknowns (the same x as apply_relation_private:
    // the in-field on the in-entries, the private solution on the private unknowns). Returns the
    // number of values applied.
    long apply_relation_incident(const EntryRelation& relation, const std::vector<Colour>& x, std::vector<Colour>& y);

    // y += C x: the rays' crossings of the relation (by global entry) of the sources' flux x
    // (by unknown: the in-field on the in-entries, the private solution on the private ones).
    void apply_crossings(const EntryRelation& relation, const std::vector<Colour>& x, std::vector<Colour>& y);

    // The relation that holds exactly the chosen cells' own KEPT blocks: each column of a
    // chosen cell's KEPT blocks (IN -> OUT, any stored format) lands on the same cell's
    // out-entries with the same values, lost = 0, kept = the column's sum. Solving with it
    // (those blocks skipped, G applied) is today's solve. `by_lines` is a vector by cell
    // (an entry for every cell of the scene; a cell with no region is never chosen).
    EntryRelation relation_from_kept_blocks(const Operators& ops, const AssembledScene& scene,
                                            const std::vector<char>& by_lines);

}  // namespace bolt
