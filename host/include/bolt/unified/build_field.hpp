// The framework's builder of a field part (docs/implementation.md 5.1, 5.2): for a cell
// with a ray part and no `express` of its own, regular lines over every in-entry are
// pushed through the cell's ray part (answer and line only) until they leave or end,
// and their weights are added to the out-entry they leave by. Every table is in flux: a
// column is the fate of one in-entry's flux.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "bolt/unified/ray_share.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // The default gives two lines per in-entry of a grid cell: one position on each
    // triangle and one direction per square (docs/implementation.md 5.2).
    struct FieldBuildCounts {
        // Positions: l_p x l_p for a piece of average shape (a piece's triangles get
        // lattices in proportion to their share of the piece's area, never less than one
        // point).
        int l_p = 1;
        // Directions: l_d x l_d sub-squares of an entry's square.
        int l_d = 1;
        // A walk is cut (booked to `cut`) after this many events.
        int max_events = 0;
        // The run's key of the random numbers; the numbers are a function of this and
        // of the cell's own indices only (face, grid cell, rank, square, ray), never of
        // the cell's number or place.
        std::uint64_t stream = 0;
        // How a line that leaves after a field-law event is shared between the field and
        // the rays (ray_share.hpp): NEEDED, the beam is all in-entries' lines of the cell
        // together, an out-entry, and the receiver's unevenness is what the neighbour (or
        // the empty space) gives: a cell built alone has none (see built_shares).
        ShareSetting share = ShareSetting::NEEDED;
        // What the exits' hand-on weight is multiplied by (hand_on_factor, ray_share.hpp): NONE
        // (the default: the receivers' direct spread alone, a baseline that asks for too few lines
        // behind a cell that passes a pattern on), BOUND (the derived upper bound of the gain; the
        // spreads' fixed point does not settle in a closed lossless scene) or POINT_READER (a point
        // reader's geometry, no propagation law). Program key `handon=none|bound|point`.
        HandOn hand_on = HandOn::NONE;
    };

    // One exit of a line of the build from the cell, handed on to the stages that carry the
    // ray part on (the entry relation): the out-entry, the face point, the direction (the
    // cell's frame), the weight it leaves with, whether it took a field-law line in the cell,
    // the largest channel of the weight its line started with (the walk's cut is relative to
    // it) and the line's key.
    struct BuiltExit {
        int out = 0, face = 0;
        Vec2 st;
        Vec3 direction{};
        Colour weight{};
        Real start = 0.0;
        std::uint64_t key = 0;
        bool field_law = false;
    };

    // Where the lines of each in-entry went besides the out-entries, as fractions of
    // the in-entry's flux, a channel each; the table and these sum to 1 for a legal
    // cell.
    struct FieldLosses {
        // Weight the cell removed (its lines absorbed or ended, or an emitter they
        // met).
        std::vector<Colour> absorbed;
        // Weight carried at a walk's cut (the weight floor or max_events).
        std::vector<Colour> cut;
        // Weight that left by no entry (a point that no piece holds).
        std::vector<Colour> lost;
        // Weight a line still carried when the cell's work budget ended it (Answer::unresolved: a line
        // trapped in glass): neither absorbed nor cut nor lost, a term of its own. A column's fates are
        // absorbed, cut, lost, unresolved and what leaves by the out-entries: they sum to 1.
        std::vector<Colour> unresolved;
    };

    struct BuiltFieldPart {
        // Two SPARSE blocks from the in-entries to the out-entries, kept by the pieces: KEPT,
        // the ray part of every exit binned at the out-entry it leaves by (all of an exit with
        // no field-law event, r of one after it), and MIXED, the field part ((1 - r) of an
        // exit after a field-law event); their sum is the table of the whole operator. Made
        // with the shares of a cell that knows no receiver (built_shares with receiver
        // spread 0: ALL_RAYS 1, else 0); the framework makes it again with the receivers'
        // (make_field_part) where the neighbours are known.
        FieldPart part;
        // The beams: by out-entry and IN-FACE of the lines (index out * slots + face; slots is the
        // cell's faces + 1, the last slot being lines that start inside), the cell's lines that
        // entered by that face and leave by the out-entry after a field-law event: their n_eff and
        // the unevenness u2 inside the entry (beam_stat: the position of the lines of all the entries
        // of the piece pooled by a grid as fine as they carry). Lines that came in by another face
        // are another beam.
        int slots = 1;
        std::vector<BeamStat> beam;
        // The side of the piece's grid each beam's position was pooled on (by the beams' index), and
        // by in-entry the side of the grid of the receiver's table (reported by the ruler).
        std::vector<int> beam_side, in_side;
        // What the cell hands on of the pattern of the light that lands in an in-entry, as lists by
        // in-entry (hand_start has in_count + 1 places): for each out-entry its field-law exits
        // leave by, the sum over those exits of their weight times the square of how much of a
        // pattern inside a piece survives their reach: hand_on_factor(counts.hand_on, t^2) (0 by
        // default, 1 for the bound; t the distance from the line's entry point to its exit point
        // over the square root of the area of the out-entry's piece). The operator's column weight
        // times the mean of that factor.
        std::vector<int> hand_start, hand_out;
        std::vector<Real> hand_value;
        // FINE CONTENT (ray_part.hpp, Answer::Fine): by in-entry the share of its even light whose
        // path is decided by content finer than the entry, pooled over the direction squares of its
        // piece: the share of the piece's lines that crossed a hole or met a board of an
        // alpha-tested surface, where both outcomes occur among them (else 0; a mean of lines,
        // `in_fine_noise` its standard error sqrt(p (1 - p) / lines)); `in_holes` the share that
        // crossed a hole (reported by the ruler).
        std::vector<Real> in_fine, in_fine_noise, in_holes;
        // By in-entry: what the cell does with the light that lands in it, as an effect size
        // (table_effect of the table sub-cell of the entry x outcome class of the line: the
        // face it leaves by after a field-law event, a pass or ray line, or no exit), pooled
        // over the direction squares of the entry's piece (the entries of a piece hold the same
        // value), and the standard deviation of that estimate under no dependence.
        std::vector<Real> in_spread, in_spread_noise;
        // The exits of the lines, by in-entry (exit_start has in_count + 1 places); a line
        // that leaves by no entry is in `losses.lost`, not here.
        std::vector<int> exit_start;
        std::vector<BuiltExit> exits;
        FieldLosses losses;
        // By in-entry: the number of lines of its column.
        std::vector<int> rays;
        // By in-entry: the sampling error (one standard error, a channel each) of the
        // column's total weight, from the column's own lines; 0 where the column is a
        // closed form.
        std::vector<Colour> column_se;
        long total_rays = 0;
        // The calls the lines made of the ray part: by in-entry the answers its
        // column's lines asked for (every answer is one segment of a line's way: the
        // lines' segments of the cost table), and the sums of the build: answers, of
        // them the events (answers of kind EVENT), and line draws (`line(h, i, u)`).
        std::vector<long> answers;
        long total_answers = 0, total_events = 0, total_line_draws = 0;
    };

    // By out-entry and in-face (the beams' index): the ray share r of a line that leaves by it
    // after a field-law event, from the beam of the cell's lines of that in-face and the spread of
    // what receives the light there (`receiver`, by out-entry; empty: 0).
    std::vector<Real> built_shares(const BuiltFieldPart& built, ShareSetting setting,
                                   const std::vector<Real>& receiver);

    // The two blocks of a built cell with the ray shares `share` (by out-entry and in-face) of its
    // field-law exits: KEPT, the ray part of every exit binned at its out-entry (all of an
    // exit with no field-law event, r of one after it), and MIXED, the field part. `exit_fine`
    // (empty: none), by exit (BuiltFieldPart::exits), the fine content of the in-entry the exit's
    // line lands on one step after it: the line goes on whole by that share, so that the share of
    // the exit is f + (1 - f) r (the landing rule, 5.2).
    FieldPart make_field_part(const BuiltFieldPart& built, const CellEntries& entries, const std::vector<Real>& share,
                              const std::vector<Real>& exit_fine = {});

    // The field part of a cell with a ray part, by lines. Throws std::invalid_argument
    // for a cell with no ray part or a count below 1. The cell's ray part is called
    // from several threads at once and must be const.
    // `with_part` false: the exits, beams and hand-on lists only, `part` empty (the framework's
    // cache: it makes the blocks with the shares of the neighbours, make_field_part).
    BuiltFieldPart build_field_part(const UnifiedCell& cell, const CellEntries& entries, const FieldBuildCounts& counts,
                                    bool with_part = true);

    // The starting lines of every in-entry of the cell, by in-entry, in the order build_field_part walks them
    // (the same lines, keys and weights).
    std::vector<std::vector<Line>> field_start_lines(const UnifiedCell& cell, const CellEntries& entries,
                                                     const FieldBuildCounts& counts);

    // The strata of each entry piece's starting positions (l_d^2 lines each, of every in-entry of the piece), for a
    // realisation that draws the lines elsewhere.
    std::vector<int> field_strata(const CellGeometry& geometry, const CellEntries& entries, int l_p);

    // The walks of a cell's starting lines (field_start_lines'), made by another realisation of build_field_part's
    // walk (the same rule, the same keyed numbers), as flat arrays: in-entry e's lines are [line_start[e],
    // line_start[e + 1]) and its exits [exit_start[e], exit_start[e + 1]), in the order made, each with its distance
    // from its line's start (reach); after each line, the entry's running count of exits, landed weight and fine
    // content met; by in-entry, its ledgers.
    struct FieldWalks {
        std::vector<int> line_start, exit_start;
        std::vector<BuiltExit> exits;
        std::vector<Real> reach;
        std::vector<int> exits_after;
        std::vector<Colour> landed_after;
        std::vector<long> passes_after, blocks_after;
        std::vector<Colour> absorbed, cut, lost, unresolved;
        std::vector<long> answers, events, draws;
    };

    // build_field_part with the walks given (field_start_lines' lines, walked elsewhere) instead of
    // walked here; the same product.
    BuiltFieldPart build_field_part(const UnifiedCell& cell, const CellEntries& entries, const FieldBuildCounts& counts,
                                    bool with_part, const FieldWalks& walks);

    // What decides that two cells have the same field part: the words of their content
    // id (Declaration::content; a cell with content 0 is its own, by its address), the
    // counts, the cell's K, every face's hand, grid and leaves, and every piece's face,
    // grid cell and polygon, EXACTLY (integers); and, up to a rounding allowance, the
    // cell's own-frame geometry: every face's origin and axes, the polygons of the
    // faces, the blocked sets and the pieces, and the pieces' areas. A moved or turned
    // cell has the same operator in its own frame, but its own-frame numbers may differ
    // in the last place (a turned cell's pieces are computed through the turn): two
    // numbers are the same when they differ by at most numerics().field_key_same times
    // the scale they are in (the cell's scale, the largest edge of a face, for a
    // length; the face's own extent in its coordinates for a polygon's; the cell's
    // scale squared for an area), never by a length. Two cells that differ by more (a
    // hundred times the allowance) are apart. The placement, the neighbours and the
    // source do not enter: they do not change a field part. `==` is this comparison.
    struct FieldKey {
        std::vector<std::uint64_t> words;
        std::vector<Real> values, tolerances;
        bool operator==(const FieldKey& other) const;
    };
    FieldKey field_key(const UnifiedCell& cell, const CellEntries& entries, const FieldBuildCounts& counts);

    // Builds once per key: a second cell with the same key gets the first one's
    // product, without its blocks (`part` is empty: make_field_part makes them with the shares).
    class FieldCache {
    public:
        std::shared_ptr<const BuiltFieldPart> get(const UnifiedCell& cell, const CellEntries& entries,
                                                  const FieldBuildCounts& counts);
        long hits = 0, misses = 0;
        // The lines, answers, events and line draws of the builds the cache made (its misses).
        long lines = 0, answers = 0, events = 0, line_draws = 0;

    private:
        // `get` may be called from several threads: one lookup or build at a time.
        std::mutex mutex_;
        // By the key's exact words; the keys that share them are compared within the
        // allowance.
        std::map<std::vector<std::uint64_t>, std::vector<std::pair<FieldKey, std::shared_ptr<const BuiltFieldPart>>>>
            built_;
    };

}  // namespace bolt
