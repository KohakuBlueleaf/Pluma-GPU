// The module's private part: the plan of a source's lines and the follower that carries
// one line of LIGHT from cell to cell (docs/implementation.md 6.5, 6.6). Not a header of the
// module's interface.
#pragma once
#include "src/kept/maps/lamp_array.hpp"
#include "src/kept/maps/lamp_log.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/channels/landing.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/locate.hpp"
#include "bolt/unified/ray_share.hpp"

namespace bolt {
    struct AnswerBatchOut;
#ifdef BOLT_CUDA_KEPT
    namespace kept_gpu {
        struct Hit;
    }
#endif
    namespace lamp_detail {

        // The lines of the lattice are cut into blocks of this many lines; a block is
        // summed in its own order and the blocks are added in theirs, so the result
        // does not depend on the number of threads.
        constexpr long BLOCK_LINES = 256;

        // The bundle number of an event record is the bundle's own (the source's cell for the lamp
        // end) plus this many for each event with a row its line had before: an event reached through
        // the field-law line of an earlier one is a bundle of its own (a different arrival).
        constexpr int EVENT_BUNDLE_PER_DEPTH = 1 << 24;

        // What one source draws: its cell, the number `of` of its lines, the side of
        // its position lattice and the index of its first line among all the lines.
        struct SourcePlan {
            int cell = -1;
            long of = 0;
            int positions = 0;
            long first = 0;
            // The source draws only the part of its cell's light that is not a pencil's
            // (`source.emit_rest`).
            bool rest = false;
            // A cell of two parts whose narrow sources are not drawn as pencils: it draws the lines of
            // its RAY part alone (`source.emit_rays`), never `emit` (which holds the sky too).
            bool rays = false;
        };

        // The sources that draw lines (a cell with `source.emit` and power, and, when
        // `carriers` is given, in the RAYS carrier), their lines in proportion to their
        // power; the cells marked in `skip` (a pencil draws their lines) are left out, and the cells
        // marked in `rest` draw the lines of the part of their source that is no pencil's only
        // (their power in the shares is still the whole's). With
        // direction_side >= 1 a lattice (positions x positions by direction_side x
        // direction_side lines, `of` the product); with 0 a count of random lines.
        std::vector<SourcePlan> plan_sources(const Carrier& carrier, long lines, int direction_side,
                                             const std::vector<SourceCarrier>* carriers,
                                             const std::vector<char>* skip = nullptr,
                                             const std::vector<char>* rest = nullptr);

        // Whether the cell has a field form of its source.
        bool field_form(const UnifiedCell& cell);

        // The k-th line of a source in the cell's frame: lattice position and
        // direction cells jittered by numbers keyed by (stream, cell, k); with
        // direction_side 0 the number pairs are uniform in [0, 1)^2.
        Line source_line(const UnifiedCell& cell, const SourcePlan& plan, long k, int direction_side,
                         std::uint64_t stream);

        // One line of LIGHT in the world.
        struct Packet {
            PathHistory history = PathHistory::UNKNOWN;
            // Independent of the optional crossing log. A straight transmission may
            // increment events but still belongs to the lamp's first flight.
            bool turned = false;
            bool before_response() const { return !turned && !mixed && !longer && turns.empty(); }
            int preceding = -1;
            // EMPTY: travelling from `point` in the empty space with no bundle (it started
            // there: `cell` is -1); ENTER: entering `cell` through `face` at `st`; INSIDE:
            // starting inside `cell`; LEAVE: leaving the event `handle` of `cell`; SINK:
            // the channels found that it meets no region.
            enum class At { EMPTY, ENTER, INSIDE, LEAVE, SINK } at = At::EMPTY;
            Vec3 point{}, direction{};
            int cell = -1, face = -1;
            Vec2 st;
            Handle handle;
            Colour weight{};
            // The weight at which the chain is cut: walk_cut_weight of the weight the
            // line was emitted with.
            Real cut_at = 0.0;
            // The line has taken a field-law line: it is MIXED (6.6). In the lamp side a
            // mixed line stays in the cell of that event until it leaves it; the tally
            // follows it on, `held` saying it has not left that cell yet.
            bool mixed = false, held = false;
            enum class First { NONE, WORLD_IN, HOME_OUT } first = First::NONE;
            // The tally's label of a particle: the share of its weight that is FIELD (the rest
            // is RAY), and whether it took a field-law line in the visit of the cell it is in;
            // the share of its weight that is still the lamp end's (the source's light that
            // the field has not taken: the part of S it stands for) and the number of exits
            // after field-law events that part has had (the lamp end's stage).
            Real field_share = 0.0, lamp_part = 1.0;
            int stage = 0;
            bool visit_mixed = false;
            // The tally's two weights (the four blocks' truth): `wf` the light that is FIELD, `wrl` the
            // light that is still the lamp's own rays, `wu` the rest (light the model carries by lines that
            // came from field in a cell: the model's shares for it are not read, so it is booked as a
            // total only and never split); wf + wrl + wu = weight at every cell entry. `enter_*` are what the
            // particle entered the cell it is in with, kept until the exit (the visit's throughput is the
            // exit's weight over `enter_total`, per channel).
            Colour wf{}, wrl{}, wu{};
            Colour enter_wf{}, enter_wrl{}, enter_wu{}, enter_total{};
            bool emit_field = false;  // Initial emission crossing of a FIELD source in the tally.
            // The sequences (lamp side): the source's cell, the cells whose ray lines or
            // turning passes the line took, in order, and whether there were more than
            // sequence_length of them; the global in-entry by which the line entered the
            // cell it is in (-1: it started there).
            int source = -1;
            std::vector<int> turns;
            bool longer = false;
            int in_entry = -1;
            // The relation's lines (KEPT mode): the cell the line entered the field-side
            // in, and whether the line is still in its first visit of it (its events' field
            // law lines are the MIXED block's, not carried).
            int home = -1;
            bool first_visit = false;
            int events = 0, steps = 0;
            // THE BEAM of the line (the contract's Line::beam_u, beam_v, beam_growth_u,
            // beam_growth_v, docs 7.2): the parallelogram, perpendicular to the direction and
            // centred on the line, of the cross-section the line stands for at `point`, and its
            // change per unit length along the line (world). Filled for the lines of a pencil's
            // lattice, carried through straight passes (the section at the next cell's entry),
            // dropped (all zero) at any event and after any turn: a continued line has no footprint.
            Vec3 beam_u{}, beam_v{}, beam_growth_u{}, beam_growth_v{};
            // The line was not the heaviest line of an event of its chain: at each of its
            // own events it takes ONE line, drawn (6.5, the lines of an event).
            bool one_line = false;
            // The field-law events with a row this line went on through as a line (event_share).
            int shared_events = 0;
            std::uint64_t key = 0;
        };

        // A line that leaves a cell after a field-law event, stopped there: its packet at the
        // exit (the world point and direction, the weight it leaves with), the face and the
        // point by which it leaves, its out-entry (the cell's own and global) and its
        // direction in the cell's frame. The stage that stopped it shares it (ray_share).
        struct ExitRecord {
            Packet p;
            int face = -1;
            Vec2 st;
            int out_local = -1, out = -1;
            Vec3 local_direction{};
            // The face of the cell by which the line came into it (the cell's face count: it
            // started inside): the beam is the lines of one in-face.
            int in_face = 0;
        };

        struct HomeExit : ExitRecord {
            bool turns = false;
            Vec3 pass_from{};
        };

        // The landing of one line of a lattice cell's corner (A5, docs/implementation.md 7.2): the
        // line followed through its turning events, ONE line of each event drawn by the cell's key
        // (the four corners of a cell share the key, so they draw alike), to the first event
        // that writes a row.
        struct Landing {
            bool ok = false;
            // The cell of the event and its key of what was met (Visibility::key), the point and
            // the geometric normal there (world), the unit direction the line arrives along, the
            // weight it arrives with and how far it flew inside the cell before the event.
            int cell = -1;
            std::uint64_t piece = 0;
            Vec3 point{}, normal{}, direction{};
            Colour weight{};
            Real inside = 0.0;
            // The packet at the event: its sequence of turns, event count and keys.
            Packet packet;
        };

        // The footprint of a lattice line (world): the cross-section the cell of the lattice stands
        // for at the line's `origin` (u, v) and its change per unit length (growth_u, growth_v): a
        // parallel pencil's cell is constant, a point pencil's grows with the distance from its
        // origin (the angular cell times the distance).
        struct LatticeBeam {
            Vec3 u{}, v{}, growth_u{}, growth_v{};
        };

        // The lines of a pencil's lattice as functions of the lattice coordinates (a, b): the
        // origin and unit direction of the line, the relative density of the cell's measure (the
        // cell's power is shared between sub-cells in its proportion) and the cell that holds an
        // origin (-1: the empty space).
        struct LatticeLines {
            std::function<std::pair<Vec3, Vec3>(Real a, Real b)> line;
            std::function<Real(Real a, Real b)> density;
            std::function<int(Vec3 origin)> start_cell;
            // The footprint of the cell [a0, a1] x [b0, b1] of lattice coordinates.
            std::function<LatticeBeam(Real a0, Real a1, Real b0, Real b1)> beam;
        };

        // An event with a row on a face's surface, as the arriving bundle sees it: the cell, the
        // entry piece that holds the event's point (the patch's bin), the point in the face's
        // coordinates, the weight that arrived and the bundle it belongs to (the source's own cell
        // for the lamp end, the origin in-entry for the relation).
        struct EventRecord {
            int cell = -1, piece = -1, bundle = 0;
            Vec2 st;
            Colour weight{};
            // Only where the event's response depends on the arriving direction (a glossy lobe, not a
            // diffuse side): the arriving direction in the cell's frame; the event then also counts, ONCE,
            // in one joint (position, direction) class of the piece's 16 sub-cells. false (the default,
            // and every event of a uniform side): the event is counted by position only. NOT SET: the
            // follower cannot tell a side of squares from a uniform side by the row it receives (both
            // are rows on the unknowns of one private set whose `group` is 1, and a row carries no
            // arriving-direction square), and no contract change was made for it: so EVERY event is
            // recorded by position only. A known limit: events on sides of squares (a box of squares)
            // are recorded by position only, their direction dependence is not seen by the event's share.
            bool directional = false;
            Vec3 local_direction{};
        };

        // The share e of an event with a row, by cell and entry piece (empty: none known): the
        // same ray_share as an exit's, NEEDED: the smallest share at which the field share's bias
        // (the arriving bundle's unevenness over the piece's sub-cells times the receivers'
        // spread) is down to the lines' noise. `forced` >= 0 is a constant for comparison only.
        //
        // WHAT ONE SHARE A PIECE CANNOT EXPRESS. The share is ONE number for the whole piece, and
        // the field-law line it keeps goes on with every line scaled alike. The field then holds
        // (1 - e) of what arrived, in every sub-cell, in the proportion of the arrival; the lines hold e
        // of it in the same proportion. What a bundle makes necessary is not that: the largest part of
        // the arrival that is UNIFORM over the piece (a = min over sub-cells of x_s / e_s, field a e_s,
        // lines x_s - a e_s) needs a share by sub-cell, 1 - a e_s / x_s. Counter-example: two
        // sub-cells of equal measure, arrival (0.75, 0.25): the uniform part is (0.25, 0.25) and the
        // lines are (0.5, 0); a share 0.5 on every line gives lines (0.375, 0.125) and a field
        // (0.375, 0.125), non-uniform: the field keeps the pattern the share was to take off. A
        // constant share reduces the field's bias by (1 - e) at best, it never removes it where e < 1;
        // it can only be a bound that is paid in lines (take enough that (1 - e) times the bias is below
        // the noise), never the exact split. The exact split (a share by sub-cell, or drawing the
        // residual) needs a table by sub-cell and per channel; it is not written here.
        struct EventShares {
            std::vector<std::vector<Real>> r;
            Real forced = -1.0;
            Real at(int cell, int piece) const {
                if (forced >= 0.0) {
                    return forced;
                }
                const std::size_t c = static_cast<std::size_t>(cell);
                if (c >= r.size() || piece < 0 || static_cast<std::size_t>(piece) >= r[c].size()) {
                    return 0.0;
                }
                return r[c][static_cast<std::size_t>(piece)];
            }
        };

        // The shares of the events of `records` (one pilot pass of the lines): the arriving
        // bundles' weights by the sub-cells of each entry piece and the pooled grid of the piece
        // (beam_stat), the receivers' spread `receiver` (by global out-entry: the mean over the
        // piece's out-entries; null: 0), then ray_share(setting, true, beam, spread) per piece.
        EventShares make_event_shares(const Carrier& carrier, const AssembledScene& scene,
                                      const std::vector<EventRecord>& records, ShareSetting setting,
                                      const std::vector<std::unique_ptr<SubCells>>& sub,
                                      const std::vector<Real>* receiver);

        // The sub-cells of every cell with a region (ray_share's beams), in the cells' order.
        std::vector<std::unique_ptr<SubCells>> make_sub_cells(const Carrier& carrier, const AssembledScene& scene);

        // The ray share of every record of one stage of a walk (ray_share): the beam is the
        // records of one key (`beam_key`, by record) and one in-face that leave by one out-entry; `receiver`
        // is the spread of what receives each global out-entry's light (null: 0). With
        // `table`, NEEDED's shares are put in it under (key, stage, out-entry, in-face).
        std::vector<Real> stage_shares(const std::vector<ExitRecord>& records, const std::vector<int>& beam_key,
                                       ShareSetting setting, const std::vector<std::unique_ptr<SubCells>>& sub,
                                       const std::vector<Real>* receiver, std::map<std::array<int, 4>, Real>* table,
                                       int stage);

        // The sequences' power by sequence (the source's cell and the cells of the turns)
        // and global in-entry.
        using SequenceMap = std::map<std::vector<int>, std::map<int, Colour>>;

        // What the particle tally counts in one batch: flux by global entry (in and out
        // entries in the assembly's one numbering) of lines that are never mixed and of
        // lines that are mixed, and by out-entry the first exit from the cell of a line's
        // first field-law line.
        struct TallyArrays {
            std::vector<Colour> before, after, first, physical;
            Colour world{}, miss{}, unmapped{};
            void crossing(int g, Colour weight) {
                if (g < 0) {
                    unmapped = unmapped + weight;
                } else {
                    Colour& item = physical.at(static_cast<std::size_t>(g));
                    item = item + weight;
                }
            }
            // By the particle's state: FIELD and RAY (see ParticleTally).
            std::vector<Colour> field, ray;
            // By out-entry, the four blocks of the visits the particle left the cell by (see
            // ParticleTally::ff): field in -> field out, field in -> rays out, rays in -> field out,
            // rays in -> rays out, and the light whose split the model does not give.
            std::vector<Colour> ff, fr, rf, rr, unsplit;
        };

        // Carries lines and books them: the rows to S, the lines on cells with no ray
        // part to laid_in, the fate of every weight to the ledger. One per thread.
        class Follower {
        public:
            // With `tally` the follower is the tally's (rays only): a particle takes one
            // line of every event, drawn among all of them (the field-law line included),
            // the rows are discarded, nothing stops at a first meeting, and the crossings
            // of faces are counted into the arrays (of the size of the entry numbering).
            // Without it the lamp side's: every line of an event along a line's heaviest
            // chain, one drawn line an event off it (6.5, the lines of an event).
            Follower(const Carrier& carrier, const AssembledScene& scene,
                     const std::vector<std::unique_ptr<EntryLocator>>& locators, const Channels& channels,
                     const LampCounts& counts, TallyArrays* tally = nullptr, bool sparse = false);

            // Follows the line `emitted` (the source's own, in the cell's frame) of the
            // cell `cell`, with its key; the lines of its events too (6.5, 6.6).
            void follow(int cell, const Line& emitted, std::uint64_t key);

            // The tally's cells chosen (their unmixed light is rays); null: none.
            void set_chosen(const std::vector<char>* chosen) { chosen_ = chosen; }
            void set_source_carriers(const std::vector<SourceCarrier>* carriers) { carriers_ = carriers; }
            // The shares of the events with a row (the pilot's, make_event_shares; null: the
            // counts' constant). With `records` the follower appends every first event with a row
            // of a never-mixed line (the pilot pass of that function).
            static std::uint64_t step_key(std::uint64_t key, int cell);
#ifdef BOLT_CUDA_KEPT
            const kept_gpu::Hit* crossing = nullptr;
            const LineMeeting* meeting = nullptr;
            long long geometry_steps = 0;
#endif
            const AnswerBatchOut* prepared = nullptr;
            std::uint64_t prepared_key = 0;
            int prepared_index = 0, prepared_cell = -1;
            bool keep_survey_rows = false;
            const RayWalk* walks = nullptr;
            void rows_unread(bool on) { rows_unread_ = on; }
            void set_event_shares(const EventShares* shares) { event_shares_ = shares; }
            void record_events(std::vector<EventRecord>* records, int bundle) {
                event_records_ = records;
                event_bundle_ = bundle;
            }
            // KEPT mode (the entry relation, 6.6): the follower carries the lines of an in-entry
            // of a chosen cell. `cut_at_exit`: the line stops at its first exit from that cell
            // and is binned there (the cell's own KEPT block; for the identity check).
            void enable_kept(bool cut_at_exit) {
                kept_ = true;
                cut_at_exit_ = cut_at_exit;
            }
            // Follows one line of an in-entry: it enters `cell` through `face` at `st` (the
            // cell's frame), `direction` in the cell's frame, with weight and key.
            void follow_enter(int cell, int face, Vec2 st, Vec3 direction, Colour weight, std::uint64_t key);
            // Landing row by global unknown (OUT, PRIVATE or IN for a field-only receiver).
            // Also take the ray crossings and the rows' incident light if requested;
            // empty all four parts of the buffer.
            void take_row(std::vector<std::pair<int, Colour>>* row,
                          std::vector<std::pair<int, Colour>>* crossings = nullptr,
                          std::vector<std::pair<int, Colour>>* incident = nullptr);
            // Each worker owns one origin during a stage. Only that worker
            // may append to its path until the next stage barrier.
            RelationPath* path = nullptr;
            // Suspend a home pass before crossing. Resume the same walk after
            // conditioning its departure weights on the cell's KEPT column.
            void collect_home(std::vector<HomeExit>* exits, std::vector<Packet>* rays = nullptr) {
                home_exits_ = exits;
                home_rays_ = rays;
            }
            void resume_first(Packet p, Colour weight);
            void resume_home(const HomeExit& exit, Colour weight);
            void pass_to_next(Packet& p, Vec3 point, Vec3 direction, int face, Vec2 st, bool turns);
            Colour take_kept_exit() {
                const Colour c = kept_exit_;
                kept_exit_ = Colour{};
                return c;
            }
            Colour take_dropped() {
                const Colour c = dropped_;
                dropped_ = Colour{};
                return c;
            }

            // Record mode (the lamp end's and the relation's stages): a line that leaves a cell
            // after a field-law event is not laid on its out-entry but stopped and appended to
            // `records`, for the stage to share it.
            void record_exits(std::vector<ExitRecord>* records) { records_ = records; }
            // Carries on the ray part `weight` of a recorded exit: it crosses its out-entry
            // (counted) and goes on from there.
            void follow_exit(const ExitRecord& record, Colour weight);
            // FIELD IN, RAYS OUT: asks `cell` one leaving line of a private unknown (RayPart::leaving)
            // as a LEAVE line from its origin. A PASS through an out-entry fills `record` (the exit,
            // with the weight the line leaves with: for the stage to share it) and returns true; an
            // event (another patch of the cell: the table's private -> private part, dropped), an
            // end or an absorption returns false (booked in the ledger and `take_dropped`).
            bool leaving_exit(int cell, const LeavingDraw& draw, std::uint64_t key, ExitRecord* record);
            // The record of an exit of the builder's line of `cell` (the cell's frame), with the
            // cut of the builder's walk.
            ExitRecord built_exit(int cell, const BuiltExit& x, int in_face) const;
            // The in-face of the line a packet is (the face count of its cell: it started inside).
            int in_face_of(const Packet& p) const;
            // The landing rule (5.2) for the label: the in-entry a line lands on one step after its
            // exit and the fine content (by global in-entry) there (null: none).
            void set_landing(const Lander* landing, const std::vector<Real>* fine) {
                landing_ = landing;
                fine_ = fine;
            }
            // The fine content of the in-entry a line lands on after leaving `cell` by the face
            // `face` at `st`; 0 where it lands on none or no cell has any.
            Real landing_fine(int cell, int face, Vec2 st, Vec3 point, Vec3 direction, std::uint64_t key) const;
            // The tally's label (ray_share): the setting, the ray share of each global
            // out-entry for the cells' own lines (the builder's beams; null: none) and the lamp
            // end's (null: none).
            void set_labels(ShareSetting setting, const ShareTable* cell_share, const LampShares* lamp_share) {
                setting_ = setting;
                cell_share_ = cell_share;
                lamp_share_ = lamp_share;
            }

            // The map selects the cell. The world slab rule selects the entry (face < 0: resume from origin).
            struct Entry {
                Real t = 0;
                int face = -1;
                std::optional<std::uint64_t> hint;
            };
            Entry map_entry(int hit_cell, Vec3 origin, Vec3 direction) const;

            // Follow a mapped line carrying its lattice footprint. Returns the entry distance for cross_first,
            // infinity for the sink, -1 for a walk from the origin or a line without weight.
            Real follow_hit(int source, Colour weight, Vec3 origin, Vec3 direction, int hit_cell, std::uint64_t key,
                            const Entry& entry, const LatticeBeam* beam);

            // A5: a lattice cell's light (`power`: the cell's exact measure times the pencil's
            // radiance) whose centre line (origin, direction, the cell `centre_hit` the map gave)
            // TURNS before it lands is laid over the QUAD of its four corner lines' landing points
            // (the cell is the rectangle [a0, a1] x [b0, b1] of lattice coordinates): returns false,
            // and does nothing, when the centre line does not turn or does not land (the caller
            // follows it as a point); else lays the whole power, by the quad when the four corners
            // land on one piece of one cell by one sequence of turns, the quad not folded, as a k x k
            // lattice of bilinear points each a line of the landing cell's own answer with weight
            // (the corners' mean arriving weight) / k^2; by the four sub-cells (down to
            // `quad_split_depth` splits) when they do not; below that by the centre line of the
            // part as a point. The centre entry is also the point walk's.
            bool lay_lattice_cell(int source, Colour power, std::uint64_t key, const LatticeLines& lines, Real a0,
                                  Real a1, Real b0, Real b1, int centre_hit, Vec3 centre_origin, Vec3 centre_direction,
                                  const Entry& entry);

            // A pencil's line that meets a flat mirror piece with an image pencil is not followed
            // (the image's lines carry what the piece reflects): the part the mirror absorbs,
            // (1 - reflectance) of `power`, is its emission and its absorption; the reflected part
            // is the image pencil's.
            void book_mirror_skip(Colour power, Colour reflectance) {
                const Colour absorbed{Real((1.0 - reflectance.x) * power.x), Real((1.0 - reflectance.y) * power.y),
                                      Real((1.0 - reflectance.z) * power.z)};
                ledger_.lines += 1;
                book(&LampLedger::emitted, absorbed);
                book(&LampLedger::absorbed, absorbed);
            }

            // The crossings of the first segment of a line a map gave: of the faces
            // [from, to) the lattice line crosses (the map's list) those of the cells that carry
            // light, other than `hit_cell`, up to `limit` (the distance follow_hit returned),
            // each on the entry the walk's own find gives (the in-entry of the cell the line
            // enters, the out-entry of the cell it leaves), with the weight of the line.
            void cross_first(const PencilCrossing* from, const PencilCrossing* to, int hit_cell, Real limit,
                             Vec3 direction, Colour weight);

            // Adds what this follower holds to `out` (its S, laid_in and ledger) and to
            // `sequences` (and the power landed to `landed`) and empties it.
            std::vector<std::pair<int, Colour>> straight;
            bool image_source = false;
            std::vector<std::pair<std::size_t, Colour>> after;
            void count_centre_probe() { ++ledger_.dispatched; }
            void record_flux(read2::LampLog* log) { log_ = log; }
            void merge_into(LampSide* out, SequenceMap* sequences, Colour* landed);

            // The ledger of the lines followed since the last take (the tally's batch).
            LampLedger take_ledger() {
                const LampLedger l = ledger_;
                ledger_ = LampLedger{};
                return l;
            }

        private:
            class Rows;

            void run(Packet p, std::optional<std::uint64_t> entry_hint = std::nullopt);
            // The packet's beam advanced from the point `from` to its present point (a straight
            // stretch: the section grows by the growth times the length).
            static void advance_beam(Packet* p, Vec3 from);
            // A5's parts: the landing of a line (nothing booked: the ledger is as it was), a region
            // of a lattice cell laid whole, and a quad of four landings laid (false: not a quad).
            Landing probe_hit(Colour weight, Vec3 origin, Vec3 direction, int source, int hit_cell, std::uint64_t key,
                              const Entry& entry);
            void lay_region(int source, Colour power, std::uint64_t key, const LatticeLines& lines, Real a0, Real a1,
                            Real b0, Real b1, int depth);
            bool lay_quad(int source, Vec3 origin, Vec3 direction, Colour power, const Landing land[4]);
            // The emission of a pencil source that lies on a face of its own cell is the crossing of
            // that face's out-entry at distance 0, as the cell's own lines count it (start()): `weight`
            // of the line leaving from `origin` (world) along `direction`.
            void emission_crossing(int source, Vec3 origin, Vec3 direction, Colour weight);
            // The cell a lattice line first meets (the lamp end's rule: a cell met at its face is
            // met where the line enters its region), -1 for none.
            int first_cell(Vec3 origin, Vec3 direction, int start_cell, std::uint64_t key) const;
            // The line of `p` leaves cell `p.cell` through `face` at the local point `st`, the
            // world point and direction in `p`: its next cell by the channels (ENTER, or SINK
            // when it meets no region).
            void leave(Packet* p, int face, Vec2 st);
            // A start of the packet from a source line.
            Packet start(int cell, const Line& emitted, std::uint64_t key);
            int global_unknown(int cell, const Unknown& u) const;
            read2::LampLog* log_ = nullptr;
            void book(Colour LampLedger::* field, Colour value) {
                if (log_)
                    log_->book.emplace_back(field, value);
                else
                    ledger_.*field = ledger_.*field + value;
            }
            void deposit(std::size_t index, Colour value) {
                if (log_) {
                    log_->flux.push_back({int(index), value});
                    return;
                }
                touch(index);
                buffer_[index] = buffer_[index] + value;
            }
            void touch(std::size_t index);
            // A ray crosses the global entry `entry` with `weight` (the lamp end's and the
            // relation's crossings).
            void cross(int entry, Colour weight);
            // Never-mixed light of `power` enters the field in the cell of `p` (a row, a
            // field-law line, a line laid on an in-entry): the sequences.
            void land(const Packet& p, Colour power);
            // A ray line or a turning pass in `cell`: the line's sequence grows.
            void note_turn(Packet* p, int cell) const;

            const Carrier& carrier_;
            const AssembledScene& scene_;
            const std::vector<std::unique_ptr<EntryLocator>>& locators_;
            const Channels& channels_;
            LampCounts counts_;
            bool rows_unread_ = false;
            TallyArrays* tally_ = nullptr;
            std::size_t unknowns_ = 0;
            // S at [0, unknowns_), laid_in at [unknowns_, 2 unknowns_), the crossings at
            // [2 unknowns_, 3 unknowns_), the incident light of the rows (parallel to S) at
            // [3 unknowns_, 4 unknowns_), and which of them were touched, in the order they were.
            read2::LampArray<Colour> buffer_;
            read2::LampArray<char> marked_;
            std::vector<std::size_t> touched_;
            const std::vector<char>* chosen_ = nullptr;
            const std::vector<SourceCarrier>* carriers_ = nullptr;
            const EventShares* event_shares_ = nullptr;
            std::vector<EventRecord>* event_records_ = nullptr;
            int event_bundle_ = 0;
            // The entry piece that holds the point of an event on a face's surface (the patch's
            // bin) and the point in the face's coordinates; -1 where the event is not on a face.
            int event_piece(int cell, Vec3 local_point, Vec3 direction, Vec2* st) const;
            bool kept_ = false, cut_at_exit_ = false;
            std::vector<ExitRecord>* records_ = nullptr;
            std::vector<HomeExit>* home_exits_ = nullptr;
            std::vector<Packet>* home_rays_ = nullptr;
            ShareSetting setting_ = ShareSetting::ALL_FIELD;
            const ShareTable* cell_share_ = nullptr;
            const Lander* landing_ = nullptr;
            const std::vector<Real>* fine_ = nullptr;
            const LampShares* lamp_share_ = nullptr;
            Colour kept_exit_{}, dropped_{};
            LampLedger ledger_;
            SequenceMap sequences_;
            Colour landed_{};
            std::vector<std::pair<std::size_t, Colour>> row_scratch_, incident_scratch_;
            std::vector<Packet> stack_;
            // The lines an event goes on with, before they are put on the stack.
            std::vector<Packet> lines_;
        };

    }  // namespace lamp_detail
}  // namespace bolt
