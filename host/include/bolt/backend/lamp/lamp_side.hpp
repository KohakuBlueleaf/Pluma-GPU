// The lamp side of the back end on unified cells (docs/implementation.md 6.5, 6.6): the
// right-hand side of the field equation, b = s_F + M_FR (I - M_RR)^-1 s_R: the field form of the
// sources that have one (an area lamp, the sky) laid on their own exits, and the lines of the
// sources that are rays (a point, a spot, a directional light: one pencil each). It reads only
// what a unified cell is: its source (emit, bounds, a field form, its pencils), its ray part
// (answer, line, the lent triangles a map is made of and their coverage, the flat mirror pieces)
// and the assembly's entries and numbering; no material, no albedo and no kind.
//
// THE INVARIANT: every light of a source enters the solve exactly once, as its field form
// laid on its own exits or as the lines (and pencils) of its ray form, never both. For a cell whose
// source has two PARTS (the sky beside a sun: SourceCarrier BOTH) what the lamp end draws is ONLY
// its ray part (`emit_rays`, `emit_rest`, the pencils that are not `in_field`; the plan's share and
// the lines' total weight are of the ray part alone), in every branch, with the pencils used or
// not; the sky is laid by lay_sky and drawn by no line. The comparison setting (SOURCES_RAYS) draws
// every source with a ray form and lays no field form.
//
// Every cell whose source is carried by rays draws lines carrying LIGHT (a lattice over the
// source's own number pairs, jittered by keyed numbers, the lines of a source in proportion to its
// power). A line is NEVER MIXED until it takes a field-law line (the line i = n of an
// event); never-mixed light is carried by lines through every pass and every ray line
// (i < n), ACROSS cells (the hand-over the identity on rays), and enters the field at its
// first field-law line, in that event's cell c, where an event is FIELD AND RAYS AT ONCE: the row
// keeps (1 - e) of it and the share e of the field-law line goes on as a never-mixed line (e: by
// need, the event's share, LampCounts::event_share):
//   an EVENT with a row   the row (times 1 - e) is added to S (out-entries and private unknowns);
//   an EVENT with no row  its field-law line is followed inside c by c's own answers and
//                         laid at the out-entry by which it leaves c (every line of that
//                         walk is mixed and stays in c);
//   the ray lines of an event, and every PASS (a turning one too), go on as never-mixed
//                         lines, through the faces into the next cells;
//   a cell with no ray part   the never-mixed line lands in the in-entry that holds its
//                         point and direction and is added to laid_in: the solve applies
//                         that cell's field part to it.
// A line that leaves every region goes to the sink. Nothing else is binned on leaving a
// cell. The sequences (LampSequences) say which entries receive the light that took ray
// lines or turning passes on its way.
#pragma once

#include <cstdint>
#include <array>
#include <map>
#include <memory>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/lamp/lamp_pencil.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/ray_share.hpp"

namespace bolt {

    // The counts of the lamp side: they have no default but `field_sources` (the sources by their
    // forms) and `pencil_first` (the raster). `lines` is the number of lines
    // of all the sources together, shared among them by their `bounds.power` (every
    // source with power gets at least one position cell); a source's lattice is
    // positions x positions by direction_side x direction_side. A line is cut after
    // max_events events (of its sharp chain) and after max_steps answers; `stream` is
    // the run's key of the random numbers.
    //
    // The count of lines follows the scene when `lines` is 0 (the rule of 6.6): each
    // effectively lit out-entry receives `lines_a_entry` lamp lines that stay in the scene,
    // lines = lines_a_entry E_eff / f_S, with E_eff = (sum S)^2 / sum S^2 the
    // effective number of out-entries the lamp's first laying lands on and f_S the share of the
    // emitted power in S (what went to the sink is already outside it). They are
    // measured by a pilot (a lamp end of its own, doubled in size until it is at least
    // `pilot_fraction` of the lines the rule gives; the last one is the result when it
    // already has them). `lines` > 0 is an explicit count and holds as given.
    //
    // `lines_a_entry` is the lines of an in-entry of the cells' field parts (declared_lines_a_entry:
    // what each cell declares, the builder's own count for the cells it built). The first segments of a source's
    // pencils (a source's own declared `pencils`: point, spot and directional lights) are the map's by default
    // (RASTER), their lattice the count's: about `lines` x the pencil's share of the power lattice points; the cell
    // draws lines only for the rest of its source. The values of LampCounts::field_sources. SOURCES_AS_DECLARED (0, the
    // default): each cell's source by its forms and its declaration, an area lamp and the sky in the FIELD carrier (a
    // source is the initial value b of the solve on its own exits), a point, a spot and a
    // directional light as lines (one raster each). SOURCES_RAYS (2) is the COMPARISON SETTING: every
    // source that has a ray form is moved to its pencils and lines (the emitter points with their
    // pilot refinement, the hemisphere pencils, the sky's lattice of parallel pencils, a lattice's
    // doubling by its boundary share): never the default.
    constexpr int SOURCES_AS_DECLARED = 0, SOURCES_FIELD = 1, SOURCES_RAYS = 2;

    struct LampCounts {
        bool want_flight = false;
        long lines = 0;
        int lines_a_entry = 0;
        Real pilot_fraction = 0.0625;
        int direction_side = 0;
        int max_events = 0;
        int max_steps = 0;
        // The longest sequence of cells kept apart in the sequences (below); the rest are
        // one sequence, `longer`.
        int sequence_length = 0;
        // The carrier of the sources that have both forms (a field form and `emit`; see
        // source_carriers): SOURCES_AS_DECLARED (0, the default) the cell's own
        // (`Declaration::source`; a cell that states none gets the FIELD carrier: an area lamp and
        // the sky are the solve's right-hand side), SOURCES_FIELD (1) the FIELD carrier for all of
        // them (their light laid as S from the field form, no line drawn), SOURCES_RAYS (2) the RAYS
        // carrier for all of them (the comparison setting, `sources=rays`).
        int field_sources = SOURCES_AS_DECLARED;
        // The first segment of the lines of a source whose lines are a pencil (given to the
        // lamp side as LampPencil: see lamp_pencil.hpp): from the cell's own lines (OFF), or
        // from the pencil's visibility map made by lines or by raster. The pencil's lattice
        // replaces the cell's lines: one line a lattice point, its power the lattice point's
        // solid angle (or area) times the strength; from its first meeting on everything is
        // as without the map. A source's weight lost by a pass on the way to the first
        // meeting (a straight pass that absorbs) is not known to the map: the option is for
        // cells that pass what they do not meet.
        PencilFirst pencil_first = PencilFirst::RASTER;
        // How a line that leaves a cell after a field-law event is shared between the field
        // (laid on S) and the rays (it goes on): ray_share, the beam one source's lines of one
        // stage in an out-entry.
        ShareSetting share = ShareSetting::NEEDED;
        // An EVENT WITH A ROW is field and rays at once too (the definition: light in, field and
        // rays out): (1 - event_share) of the row is added to S and event_share of the event's
        // field-law line goes on as a never-mixed line, which enters the field at its next
        // field-law event the same way; after `event_depth` such events of one line the row takes
        // all of it. -1 (the default): the share BY NEED, the exit's rule (ray_share) applied to the
        // arriving bundle over the event's patch, made from a pilot pass of the same lines
        // (make_event_shares); >= 0 forces a constant, for comparison only (0: the row takes all).
        // THE PILOT of that table follows a regular sub-lattice of EVERY bundle's own lines (a pencil's
        // lattice every second point along both sides, a source's ordinary lines every fourth, a bundle
        // of fewer than four lines whole): thinned by bundle, never by block, so no bundle is unseen
        // (the bundles with no record are counted in LampLedger::pilot_unseen_bundles and printed).
        // It has `event_depth` ROUNDS, each following with the table of the one before (an event
        // reached through an earlier event's field-law line is a bundle of its own, seen only once the
        // line goes on); the table is made from the last round's records. Depth 1: one round.
        Real event_share = -1.0;
        int event_depth = 1;
        std::uint64_t stream = 0;
        // The frame stage's (never lamp_side's own) choice for a frame with one finite source that has both forms:
        // launch it by its lines, position and direction drawn together, with the count the stage sets from the
        // entries, instead of laying its field form. Only the programs that build the standard frame set it.
        bool area_first_flight = false;
    };

    // Where the emitted power went, a channel each. emitted = sink + absorbed + cut +
    // unresolved + lost + s_field + s_rows + s_exits + laid_in, to rounding (`unresolved`: the
    // weight of lines a cell ended by a work budget, neither absorbed nor lost; the counted
    // `event_given` and `event_restored` are the event's share moved between S and a line and
    // change no total).
    struct LampLedger {
        // The power the sources emitted (the weights of their lines, and the sums of
        // their field forms).
        Colour emitted{};
        // Lines that left every region.
        Colour sink{};
        // Weight a pass or an event removed, and lines that ended or met an emitter.
        Colour absorbed{};
        // The events that are field and rays at once, COUNTED: the weight the rows gave back out of S
        // for the event's field-law line (`event_given`), and of it the weight no line carried on and
        // that was put back into S (`event_restored`; the line was not drawn: a leak it would have been).
        Colour event_given{}, event_restored{};
        // The sources' bundles (a source cell with lines or a lattice) that the pilot of the event
        // shares has no record of (it should be 0: every bundle is followed by a line in four of its
        // own; a nonzero count is a bundle whose lines meet no event with a row, or a fault).
        long pilot_unseen_bundles = 0;
        // Weight of a chain cut by its weight or by a count.
        Colour cut{};
        // The weight of lines a cell ended by its work budget (a line trapped in glass,
        // Answer::unresolved): neither absorbed nor cut nor lost; and how many lines.
        Colour unresolved{};
        long unresolved_lines = 0;
        // Weight that fell on no piece (of a cell with no ray part, or at an exit):
        // blocked by the cell's own content, or held by none by rounding.
        Colour lost{};
        // The power of S, apart by how it got there: the field forms of sources; the
        // rows of events (the light enters the field by the cell's own row); the exits,
        // from the cell of the event, of the field-law lines that had no row (they were
        // followed by the cell's own walk).
        Colour s_field{}, s_rows{}, s_exits{};
        // The power of laid_in.
        Colour laid_in{};
        // The weight of lines of a source of the empty space whose first straight segment
        // entered a cell (the rest of such lines is in sink): a count of the ledger only.
        Colour entered{};
        long lines = 0, events = 0, steps = 0, passes = 0;
        // Directed requests actually sent, including resumes and surviving branches.
        long long dispatched = 0, pilot_dispatches = 0;
        // The rule's count (LampCounts::lines 0): the lines of the pilots that were made and
        // are not the result (counted in `lines` and the other counts above, which are the
        // work done), the lines asked of the lamp end, and the numbers the rule took.
        long pilot_lines = 0, asked_lines = 0;
        // The lattice cells whose lines turn (A5, 7.2): cells laid over the quad of their four
        // corners' landing points, the splits of a cell whose corners did not land together, and
        // the cells (or parts of cells) laid as one point a line.
        long quads = 0, quad_splits = 0, quad_points = 0;
        Real effective_entries = 0.0, power_share = 0.0, stay_share = 0.0;
        long cut_by_weight = 0, cut_by_count = 0;
        // The events at which a line took one drawn line of several (6.5, the lines of an
        // event).
        long drawn = 0;
        // The lines drawn at events (`line(h, i, u)`: the cost table's draws).
        long line_draws = 0;
        // The lattice points of a pencil whose first segment a map gave, and those whose cell the
        // line was not found to enter (walked from the origin instead). A point laid over a quad is
        // k x k lines in `lines` (the sub-lines that were walked), one here.
        long pencil_points = 0, pencil_fallbacks = 0;
        // The crossings of the first segments by the map's faces that were laid (a crossing an
        // entry the line passed as a ray).
        long crossings = 0;
        // The cell-to-cell steps of the lines and what finding them cost (the channels).
        ChannelCounts channel;

        Colour s_power() const { return s_field + s_rows + s_exits; }
        Colour out() const { return sink + absorbed + cut + unresolved + lost + s_power() + laid_in; }
        void add(const LampLedger& other);
        // Only the work of another lamp end (its lines, answers, draws), not its power.
        void add_work(const LampLedger& other);
    };

    // The sequences of the never-mixed light (6.6): the light that took at least one ray
    // line of an event or one pass that turned it before it was mixed (before its first
    // field-law line, or before it landed on a cell with no ray part), by LANDING and by
    // SEQUENCE. A sequence is the source's cell and then, in order, the cells whose ray
    // lines or turning passes the line took (a cell once for every time); a sequence
    // longer than LampCounts::sequence_length is the one sequence {-1}, `longer`. A
    // landing is the power that landed (a channel each) in the global in-entry by which
    // the line entered the cell of its field-law event (or of the cell with no ray part);
    // -1 when the line did not enter that cell by an entry (it started inside it). The
    // landings are sorted by sequence and in-entry. `landed` is all the power that
    // never-mixed lines put into the field, by rays or not: a row's sum, a field-law
    // line's weight, a line laid on an in-entry.
    struct LampSequences {
        std::vector<std::vector<int>> sequences;
        struct Landing {
            int sequence = 0;
            int in_entry = -1;
            Colour power{};
        };
        std::vector<Landing> landings;
        Colour landed{};
    };

    // How the sequences read: the number of sequences, for each its landed power (the
    // channels' mean) and the number of in-entries it reaches, and the share of all
    // landed power that came through at least one ray line or turning pass.
    struct SequenceSummary {
        int sequences = 0;
        std::vector<Real> power;
        std::vector<int> entries;
        Real total = 0.0, landed = 0.0, share = 0.0;
    };
    SequenceSummary summarize(const LampSequences& sequences);

    // The carrier of a cell's source light (6.6): every light is in exactly one carrier, so none
    // is counted twice, and every stage that touches it (the lamp side, the read) uses the same
    // answer, given by source_carriers and returned with the lamp side's products. A source's exit
    // is field and rays at once like every exit; what is chosen here is where the source's own
    // light ENTERS the solve:
    //   NONE    the cell has no source;
    //   RAYS    its lines: the source has a ray form (`emit` or `toward`); the lamp side draws
    //           the lines of `emit`, the read connects to `toward`: a point, a spot, a directional
    //           light (narrower than a direction square), whose pencil is one raster; and every
    //           source in the comparison setting;
    //   FIELD   its field form (ability SOURCE_FIELD, `source.field` not empty) laid as S
    //           on the bound entries from the emission on: no line is drawn, the read
    //           neither connects to the source nor counts its emission. The default for every source
    //           that has a field form (an area lamp, the sky): its light is the right-hand side b.
    //   BOTH    its two PARTS (Declaration::source PARTS): the field part laid as S and the ray part
    //           by lines and pencils, each its own light (no light in both).
    enum class SourceCarrier { NONE, RAYS, FIELD, BOTH };
    inline bool carries_rays(SourceCarrier k) {
        return k == SourceCarrier::RAYS || k == SourceCarrier::BOTH;
    }
    inline bool carries_field(SourceCarrier k) {
        return k == SourceCarrier::FIELD || k == SourceCarrier::BOTH;
    }

    // The carrier of every cell of `carrier`, by cell. `mode` is LampCounts::field_sources: a
    // source that has no ray form is carried by its field form and one that has no field form
    // by its lines; one that has both by the cell's declared carrier (SOURCES_AS_DECLARED), or
    // by the one `mode` forces.
    std::vector<SourceCarrier> source_carriers(const Carrier& carrier, int mode);

    // The lamp end's ray shares (6.6): by (source cell, stage, global out-entry) the share r of
    // the source's lines that leave by that out-entry after a field-law event at that stage (the
    // stage: how many such exits the line had before). `at` gives it in every setting (NEEDED:
    // 0 where no line of the source left there at that stage).
    struct LampShares {
        ShareSetting setting = ShareSetting::ALL_FIELD;
        std::map<std::array<int, 4>, Real> r;
        Real at(int source, int stage, int out, int in_face) const {
            if (setting != ShareSetting::NEEDED) {
                return ray_share(setting, true, nullptr, 0.0);
            }
            const auto found = r.find({source, stage, out, in_face});
            return found == r.end() ? Real(0.0) : found->second;
        }
    };

    // The lines an entry of the cells' field parts was made with, as the cells declare it: over
    // the in-entries of the cells with a region, the lines of a cell the framework's builder built
    // (its own count of each column, `built[cell]`, the parts of Operators::built) and the
    // `declaration.costs.lines_a_entry` of a cell that made its own (0: it does not say and is
    // not counted); the mean, rounded; 1 if no cell says.
    int declared_lines_a_entry(const Carrier& carrier, const AssembledScene& scene,
                               const std::vector<std::shared_ptr<const BuiltFieldPart>>& built);

    struct LampSide {
        // By unknown (the assembly's numbering): the flux the lamp side puts on the
        // out-entries and the private unknowns; zero on every in-entry.
        std::vector<Colour> S;
        // By unknown: the flux laid on the in-entries of cells that have no ray part
        // (and the IN vectors of a source's field form); zero on every out-entry and
        // every private unknown.
        std::vector<Colour> laid_in;
        // By global entry: the flux of the lines that cross it as rays (the lamp's light that
        // is not in S or laid_in where it crosses).
        std::vector<Colour> crossings;
        // By unknown, parallel to S: the INCIDENT light of the rows the lamp's lines wrote (what
        // arrived at the unknown before the response, Receiver::add_incident), shared by an event
        // exactly as its row is. It holds no correction: the field's arrival has that already. Handed
        // to the cells' callback after the solve beside the right-hand side (CallbackTakes::INCIDENT).
        std::vector<Colour> incident, after_first;
        // Straight lamp lines returned to the field at an OUT before their first response.
        std::vector<Colour> first_exit, first_boundary;
        // The ray shares the lines were split by.
        LampShares shares;
        LampLedger ledger;
        LampSequences sequences;
        // By cell: the carrier of its source's light (source_carriers with the counts'
        // `field_sources`): the read is given it, and never derives it.
        std::vector<SourceCarrier> carriers;
        // The light's visibility map, by source cell, of every pencil whose first segment
        // the map gave (the read's connections look it up), and what making them counted.
        struct LightMap {
            // The source cell, the pencil's number in the list given (of that cell), and
            // the map.
            int cell = -1;
            std::size_t pencil = 0;
            PencilMap map;
            // The place of the pencil in its cell's declared `source.pencils`, for a pencil the lamp end
            // took from its cell (the largest value for one given from outside): the read's maps are
            // matched by it, so the k-th map of a cell is the k-th of its pencils.
            std::size_t source_pencil = static_cast<std::size_t>(-1);
        };
        std::vector<LightMap> light_maps;
        PencilCounts map_counts;
    };

    // The read's maps (6.6, 7.2): the visibility maps of the pencils the READ looks up for the direct
    // term at a pixel's event. A pencil of a source in the FIELD carrier (an area lamp's bin, a node
    // of the sky: `SourcePencil::in_field`, or every pencil of a FIELD cell) has no line of the lamp
    // end; its map is made here, by raster, once, by the rule's lattice size, with the keyed offset.
    // The pencils the lamp end took (`lamp_maps`, its maps for its own lattices) are kept as made.
    // The result is in the order the read needs: by cell, and within a cell in the order of its
    // `source.pencils`, so that the k-th map of a cell is the k-th of its pencils.
    std::vector<LampSide::LightMap>
    read_light_maps(const Carrier& carrier, const AssembledScene& scene, const LampCounts& counts,
                    const std::vector<SourceCarrier>& carriers, std::vector<LampSide::LightMap> lamp_maps,
                    PencilCounts* made, bool field_only = false, std::vector<LampSide::LightMap>* ready = nullptr);

    // The lamp side of `scene` (assembled from the cells the carrier holds, in the same
    // order, and those cells bound to its entries by prepare_operators: the lamp side
    // runs after it).
    //
    // A source in the FIELD carrier adds its field form to S (its OUT and PRIVATE vectors)
    // and to laid_in (its IN vectors) directly, and its lines are not drawn: a source's
    // light is in one carrier, never both.
    //
    // A line a source starts on a face of its cell and sends outward (Line::face >= 0
    // and the direction out of that face) leaves the cell at once; any other start is
    // asked of the cell itself (start INSIDE).
    //
    // The result is independent of the number of threads: the lines are cut into
    // blocks of a fixed number of lines, each block is summed in order, and the blocks
    // are added in their order. Throws std::invalid_argument for a count below 1, for a
    // row of light on in-entries or products, and for a private unknown the scene has
    // not numbered.
    //
    // With counts.pencil_first not OFF, the pencils given replace the lines of their cells
    // (the cell's source must be what the pencils describe: its whole power).
    //
    // The next cell of every line is found by the channels (channels/channels.hpp): the
    // frame makes them once for the run and gives them here; given none, they are made
    // for this call.
    //
    // `receiver`: by global entry, the spread of what receives the light that leaves by an
    // out-entry (Operators::spread; null: 0, so that NEEDED shares nothing: the field takes
    // every exit); `fine`: by global in-entry the fine content (Operators::fine; null or all 0: none):
    // under NEEDED an exit line is continued one step and goes on whole by the fine content of the
    // in-entry it lands on (the landing rule, 5.2).
    LampSide lamp_side(const Carrier& carrier, const AssembledScene& scene, const LampCounts& counts,
                       const std::vector<LampPencil>& pencils = {}, const Channels* channels = nullptr,
                       const std::vector<Real>* receiver = nullptr, const std::vector<Real>* fine = nullptr);

}  // namespace bolt
