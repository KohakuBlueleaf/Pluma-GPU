#include "follow.hpp"
#ifdef BOLT_CUDA_KEPT
#include "src/kept/relation/geometry.hpp"
#endif
#include "bolt/unified/answer_batch.hpp"

#include <algorithm>
#include <unordered_map>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"

namespace bolt {
    namespace lamp_detail {

        namespace {

            // What the step and the lines of an event add to a line's key (the carried
            // walk's own constants: a line is keyed the same way there and here).
            constexpr std::uint64_t KEY_STEP = 0x51ed2701f3a5c2b7ULL;
            constexpr std::uint64_t KEY_LINE = 0x2545f4914f6cdd1dULL;
            // What a number of an event decides: the i-th line's two numbers.
            constexpr std::uint64_t PURPOSE_LINE = 100;
            // The number that draws the one line of an event.
            constexpr std::uint64_t PURPOSE_ONE_LINE = 98;

            // a / b by channel, 0 where b is 0 (a visit's throughput: the exit's weight over the entering weight).
            Colour channel_ratio(Colour a, Colour b) {
                return Colour{b.x > 0.0 ? Real(a.x / b.x) : Real(0.0), b.y > 0.0 ? Real(a.y / b.y) : Real(0.0),
                              b.z > 0.0 ? Real(a.z / b.z) : Real(0.0)};
            }

            Real largest(Colour c) {
                return std::max({c.x, c.y, c.z});
            }

        }  // namespace

        std::vector<std::unique_ptr<SubCells>> make_sub_cells(const Carrier& carrier, const AssembledScene& scene) {
            std::vector<std::unique_ptr<SubCells>> out(static_cast<std::size_t>(carrier.count()));
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (cell.geometry.has_region()) {
                    out[static_cast<std::size_t>(c)] =
                        std::make_unique<SubCells>(cell.geometry, scene.cell_entries[static_cast<std::size_t>(c)]);
                }
            }
            return out;
        }

        std::vector<Real> stage_shares(const std::vector<ExitRecord>& records, const std::vector<int>& beam_key,
                                       ShareSetting setting, const std::vector<std::unique_ptr<SubCells>>& sub,
                                       const std::vector<Real>* receiver, std::map<std::array<int, 4>, Real>* table,
                                       int stage) {
            std::vector<Real> r(records.size(), ray_share(setting, true, nullptr, 0.0));
            if (setting != ShareSetting::NEEDED) {
                return r;
            }
            // The statistic of a beam is BY CHANNEL (as an event bundle's): a red light on one half of the
            // piece and a green on the other with equal totals is even in the mean of the channels and a
            // jump in each; the beam's share is the largest of the three channels'.
            struct Beam {
                bool made = false;
                std::array<BeamCount, 3> count;
                SubShares measure{};
                int cell = 0, piece = 0;
            };
            // By (key, out-entry) and, pooled over the entries of one piece by position quarter, by
            // (key, cell, piece).
            // The beam: (key, in-face, out-entry) in one word (out-entry 32 bits, in-face 8, key 24).
            const auto pair_key = [](int key, int in_face, int out) {
                return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(key)) << 40) |
                       (static_cast<std::uint64_t>(static_cast<std::uint32_t>(in_face) & 0xFFu) << 32) |
                       static_cast<std::uint64_t>(static_cast<std::uint32_t>(out));
            };
            const auto piece_key = [](int key, int in_face, int cell, int piece) {
                std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(key));
                h = h * 0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(static_cast<std::uint32_t>(in_face));
                h = h * 0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(static_cast<std::uint32_t>(cell));
                return h * 0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(static_cast<std::uint32_t>(piece));
            };
            struct Pool {
                bool made = false;
                std::array<BinCount, 3> count;
                std::vector<Real> measure;
            };
            std::unordered_map<std::uint64_t, Beam> beams;
            std::unordered_map<std::uint64_t, Pool> pieces;
            beams.reserve(records.size() / 8 + 16);
            // Pass 1: the pooled sums by (key, in-face, piece), for the grids' sides.
            std::unordered_map<std::uint64_t, std::array<Real, 2>> sums;
            for (std::size_t i = 0; i < records.size(); ++i) {
                const ExitRecord& x = records[i];
                const Colour w = x.p.weight;
                const SubCells& cells = *sub[static_cast<std::size_t>(x.p.cell)];
                const Real weight = (w.x + w.y + w.z) / 3.0;
                std::array<Real, 2>& sq =
                    sums[piece_key(beam_key[i], x.in_face, x.p.cell, cells.piece_of(true, x.out_local))];
                sq[0] += weight;
                sq[1] += weight * weight;
            }
            for (std::size_t i = 0; i < records.size(); ++i) {
                const ExitRecord& x = records[i];
                const Colour w = x.p.weight;
                const SubCells& cells = *sub[static_cast<std::size_t>(x.p.cell)];
                Beam& beam = beams[pair_key(beam_key[i], x.in_face, x.out)];
                if (!beam.made) {
                    beam.made = true;
                    beam.measure = cells.measure(true, x.out_local);
                    beam.cell = x.p.cell;
                    beam.piece = cells.piece_of(true, x.out_local);
                }
                const int at = cells.of(true, x.out_local, x.st, x.local_direction);
                const std::uint64_t pk = piece_key(beam_key[i], x.in_face, beam.cell, beam.piece);
                Pool& pool = pieces[pk];
                const std::array<Real, 2>& sq = sums.at(pk);
                const PieceGrid& grid = cells.grid(beam.piece, grid_side(sq[0] * sq[0] / sq[1], 1));
                if (!pool.made) {
                    pool.made = true;
                    for (BinCount& c : pool.count) {
                        c = BinCount(grid.side * grid.side);
                    }
                    pool.measure = grid.measure;
                }
                const int grid_at = grid.cell(Vec2{x.st});
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    const Real weight = ch == 0 ? w.x : ch == 1 ? w.y : w.z;
                    beam.count[ch].add(at, weight);
                    pool.count[ch].add(grid_at, weight);
                }
            }
            std::unordered_map<std::uint64_t, Real> share;
            share.reserve(beams.size());
            for (const auto& [id, beam] : beams) {
                const int key = static_cast<int>(id >> 40), in_face = static_cast<int>((id >> 32) & 0xFFu),
                          out = static_cast<int>(id & 0xFFFFFFFFULL);
                const Pool& pool = pieces.at(piece_key(key, in_face, beam.cell, beam.piece));
                const Real spread = receiver ? (*receiver)[static_cast<std::size_t>(out)] : 0.0;
                Real need = 0.0;
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    const BeamStat stat = beam_stat(beam.count[ch], beam.measure, pool.count[ch], pool.measure);
                    need = std::max(need, ray_share(setting, true, &stat, spread));
                }
                share[id] = need;
                if (table) {
                    (*table)[{key, stage, out, in_face}] = share[id];
                }
            }
            for (std::size_t i = 0; i < records.size(); ++i) {
                r[i] = share[pair_key(beam_key[i], records[i].in_face, records[i].out)];
            }
            return r;
        }

        EventShares make_event_shares(const Carrier& carrier, const AssembledScene& scene,
                                      const std::vector<EventRecord>& records, ShareSetting setting,
                                      const std::vector<std::unique_ptr<SubCells>>& sub,
                                      const std::vector<Real>* receiver) {
            EventShares out;
            out.r.assign(static_cast<std::size_t>(carrier.count()), {});
            for (int c = 0; c < carrier.count(); ++c) {
                out.r[static_cast<std::size_t>(c)].assign(scene.cell_entries[static_cast<std::size_t>(c)].pieces.size(),
                                                          ray_share(setting, true, nullptr, 0.0));
            }
            if (setting != ShareSetting::NEEDED) {
                return out;
            }
            // The statistic of a bundle at a piece is BY CHANNEL (the share is the largest of the
            // three: a red light on one half and a green light on the other with equal totals is
            // even in the mean over the channels and a jump in each), and BY POSITION: each real event
            // is counted ONCE (its weight, its square), in the position quarter of its point, the
            // degrees of freedom those of the position classes (position_stat). Only an event whose
            // response depends on its arriving direction (EventRecord::directional) is also counted,
            // once, in ONE joint (position, direction) class of the sub-cells (beam_stat's own form).
            struct Bundle {
                bool made = false, directional = false;
                std::array<PositionCount, 3> position;
                std::array<BinCount, 3> pooled;
                std::array<BeamCount, 3> joint;
                std::array<BinCount, 3> pooled_joint;
                SubShares measure{};
                std::array<Real, 4> position_measure{};
                std::vector<Real> pooled_measure;
            };
            // Pass 1: the pooled sums by (bundle, cell, piece), for the grid's side.
            std::map<std::array<int, 3>, std::array<Real, 2>> sums;
            const auto mean_weight = [](const Colour& w) { return (w.x + w.y + w.z) / 3.0; };
            for (const EventRecord& e : records) {
                std::array<Real, 2>& sq = sums[{e.bundle, e.cell, e.piece}];
                const Real w = mean_weight(e.weight);
                sq[0] += w;
                sq[1] += w * w;
            }
            std::map<std::array<int, 3>, Bundle> bundles;
            for (const EventRecord& e : records) {
                const std::array<int, 3> key{e.bundle, e.cell, e.piece};
                const SubCells& cells = *sub[static_cast<std::size_t>(e.cell)];
                const CellEntries& en = scene.cell_entries[static_cast<std::size_t>(e.cell)];
                const int first_out = en.out_group[static_cast<std::size_t>(e.piece)].first;
                Bundle& b = bundles[key];
                const std::array<Real, 2>& sq = sums.at(key);
                const PieceGrid& grid = cells.grid(e.piece, grid_side(sq[0] * sq[0] / sq[1], 1));
                if (!b.made) {
                    b.made = true;
                    b.measure = cells.measure(true, first_out);
                    for (int s = 0; s < SUB_CELLS; ++s) {
                        b.position_measure[static_cast<std::size_t>(s % 4)] += b.measure[static_cast<std::size_t>(s)];
                    }
                    for (int ch = 0; ch < 3; ++ch) {
                        b.pooled[static_cast<std::size_t>(ch)] = BinCount(grid.side * grid.side);
                        b.pooled_joint[static_cast<std::size_t>(ch)] = BinCount(grid.side * grid.side);
                    }
                    b.pooled_measure = grid.measure;
                }
                // The event is a point of the piece, counted ONCE by position (the index of the
                // sub-cell modulo 4 does not depend on the direction given).
                const int position = cells.of(true, first_out, e.st, Vec3{0.0, 0.0, 1.0}) % 4;
                const int at = grid.cell(e.st);
                int joint = -1;
                if (e.directional) {
                    b.directional = true;
                    joint = cells.of(true, first_out, e.st, e.local_direction);
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const Real w = ch == 0 ? e.weight.x : ch == 1 ? e.weight.y : e.weight.z;
                    b.position[static_cast<std::size_t>(ch)].add(position, w);
                    b.pooled[static_cast<std::size_t>(ch)].add(at, w);
                    if (joint >= 0) {
                        b.joint[static_cast<std::size_t>(ch)].add(joint, w);
                        b.pooled_joint[static_cast<std::size_t>(ch)].add(at, w);
                    }
                }
            }
            for (const auto& [key, b] : bundles) {
                const int cell = key[1], piece = key[2];
                const CellEntries& en = scene.cell_entries[static_cast<std::size_t>(cell)];
                Real spread = 0.0;
                if (receiver != nullptr) {
                    const EntryGroup g = en.out_group[static_cast<std::size_t>(piece)];
                    for (int k = 0; k < g.count; ++k) {
                        spread +=
                            (*receiver)[static_cast<std::size_t>(scene.numbering.out_global[static_cast<std::size_t>(
                                cell)][static_cast<std::size_t>(g.first + k)])];
                    }
                    spread = g.count > 0 ? spread / static_cast<Real>(g.count) : 0.0;
                }
                // Several bundles on one piece (several pencils, several origins): the largest share
                // any of them needs (a sharp bundle must go on as lines whatever the others do).
                // The share of the bundle is the largest of its three channels' (and, where an event
                // depends on its direction, of the joint statistic's); only then the maximum over bundles.
                Real need = 0.0;
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    const BeamStat by_position =
                        position_stat(b.position[ch], b.position_measure, b.pooled[ch], b.pooled_measure);
                    need = std::max(need, ray_share(setting, true, &by_position, spread));
                    if (b.directional) {
                        const BeamStat by_joint =
                            beam_stat(b.joint[ch], b.measure, b.pooled_joint[ch], b.pooled_measure);
                        need = std::max(need, ray_share(setting, true, &by_joint, spread));
                    }
                }
                Real& r = out.r[static_cast<std::size_t>(cell)][static_cast<std::size_t>(piece)];
                r = std::max(r, need);
            }
            return out;
        }

        bool field_form(const UnifiedCell& cell) {
            return cell.abilities.has(Ability::SOURCE_FIELD) &&
                   (!cell.source.field.empty() || static_cast<bool>(cell.source.sky));
        }

        std::vector<SourcePlan> plan_sources(const Carrier& carrier, long lines, int direction_side,
                                             const std::vector<SourceCarrier>* carriers, const std::vector<char>* skip,
                                             const std::vector<char>* rest) {
            std::vector<int> cells;
            std::vector<Real> power;
            std::vector<char> cell_rest;
            // The shares are of the power of every source whose lines are lines, a source a
            // pencil draws included: the lines of the others do not depend on how the
            // pencil's are taken.
            Real total = 0.0;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (!cell.source.emit || (carriers && !carries_rays((*carriers)[static_cast<std::size_t>(c)]))) {
                    continue;
                }
                // THE INVARIANT of a cell of two parts: what is drawn for it is ONLY its ray part (the
                // field part, the sky, is laid as S and never drawn): the plan's share, the lines' total
                // weight and the lines themselves are of the ray part alone, in every branch.
                const bool both = carriers && (*carriers)[static_cast<std::size_t>(c)] == SourceCarrier::BOTH;
                Colour p = both ? cell.source.rays_power : cell.source.bounds.power;
                const Real w = p.x + p.y + p.z;
                if (w > 0.0) {
                    total += w;
                    if (!(skip && (*skip)[static_cast<std::size_t>(c)])) {
                        const bool only_rest = rest && (*rest)[static_cast<std::size_t>(c)];
                        const Colour q = cell.source.rest_power;
                        const Real own = only_rest ? q.x + q.y + q.z : w;
                        // A cell of two parts with no pencil drawn: the lines of its ray part alone.
                        const bool rays_only = both && !only_rest;
                        if (own > 0.0 && (!only_rest || cell.source.emit_rest) &&
                            (!rays_only || cell.source.emit_rays)) {
                            cells.push_back(c);
                            power.push_back(own);
                            cell_rest.push_back(only_rest ? 1 : rays_only ? 2 : 0);
                        }
                    }
                }
            }
            std::vector<SourcePlan> plans;
            long first = 0;
            for (std::size_t i = 0; i < cells.size(); ++i) {
                const Real want = std::max<Real>(1.0, static_cast<Real>(lines) * (power[i] / total));
                SourcePlan plan;
                plan.cell = cells[i];
                plan.first = first;
                plan.rest = cell_rest[i] == 1;
                plan.rays = cell_rest[i] == 2;
                if (direction_side >= 1) {
                    const Real d2 = static_cast<Real>(direction_side) * direction_side;
                    plan.positions = std::max(1, static_cast<int>(std::ceil(std::sqrt(want / d2))));
                    plan.of = static_cast<long>(plan.positions) * plan.positions * direction_side * direction_side;
                } else {
                    plan.of = std::max<long>(1, std::lround(want));
                }
                if (plan.of > std::numeric_limits<int>::max()) {
                    throw std::invalid_argument("lamp side: a source's lines do not fit the count of emit()");
                }
                first += plan.of;
                plans.push_back(plan);
            }
            return plans;
        }

        Line source_line(const UnifiedCell& cell, const SourcePlan& plan, long k, int direction_side,
                         std::uint64_t stream) {
            const auto jitter = [&](std::uint64_t purpose) {
                return keyed_uniform(stream, static_cast<std::uint64_t>(plan.cell), static_cast<std::uint64_t>(k),
                                     purpose);
            };
            Vec2 u, v;
            if (direction_side >= 1) {
                const long d = direction_side, positions = plan.positions;
                const long a = k / (d * d), b = k % (d * d);
                const Real ai = static_cast<Real>(a / positions), aj = static_cast<Real>(a % positions),
                           bi = static_cast<Real>(b / d), bj = static_cast<Real>(b % d);
                u = {(ai + jitter(PURPOSE_EMITTER_U)) / static_cast<Real>(positions),
                     (aj + jitter(PURPOSE_EMITTER_V)) / static_cast<Real>(positions)};
                v = {(bi + jitter(PURPOSE_DIRECTION_U)) / static_cast<Real>(d),
                     (bj + jitter(PURPOSE_DIRECTION_V)) / static_cast<Real>(d)};
            } else {
                u = {jitter(PURPOSE_EMITTER_U), jitter(PURPOSE_EMITTER_V)};
                v = {jitter(PURPOSE_DIRECTION_U), jitter(PURPOSE_DIRECTION_V)};
            }
            return (plan.rest   ? cell.source.emit_rest
                    : plan.rays ? cell.source.emit_rays
                                : cell.source.emit)(static_cast<int>(k), static_cast<int>(plan.of), u, v);
        }

        // Where a cell writes the row of an event: the out-entries and private
        // unknowns it names, in the assembly's numbering, added to the follower's S.
        class Follower::Rows : public Receiver {
        public:
            explicit Rows(Follower& f) : f_(f) {
                if (f.walks) {
                    written.swap(f.row_scratch_);
                    incident_written.swap(f.incident_scratch_);
                }
            }
            ~Rows() override {
                if (f_.walks) {
                    written.swap(f_.row_scratch_);
                    incident_written.swap(f_.incident_scratch_);
                }
            }
            // A cell's first visit in KEPT mode: its rows are the MIXED block's: discarded.
            bool discard = false;
            void begin(int cell) {
                cell_ = cell;
                sum = Colour{};
                calls = 0;
                written.clear();
                incident_written.clear();
            }
            // Takes the share r of the rows written since begin() back out of S (that share goes
            // on as the event's field-law line) and returns exactly the weight taken, a channel each:
            // the line carries that weight on, no more and no less.
            Colour give_back(Real r) {
                Colour taken{};
                for (const auto& [g, w] : written) {
                    f_.deposit(g, -(r * w));
                    taken = taken + r * w;
                }
                // The incident light is shared exactly as the row is: the share r of it goes on with
                // the event's field-law line.
                for (const auto& [g, w] : incident_written) {
                    f_.deposit(3 * f_.unknowns_ + g, -(r * w));
                }
                sum = sum - taken;
                return taken;
            }
            // Puts `taken` (a give_back no line carried on) back into S where it was taken from.
            void restore(Real r) {
                Colour taken{};
                for (const auto& [g, w] : written) {
                    f_.deposit(g, r * w);
                    taken = taken + r * w;
                }
                for (const auto& [g, w] : incident_written) {
                    f_.deposit(3 * f_.unknowns_ + g, r * w);
                }
                sum = sum + taken;
            }
            void add(const Unknown& u, Colour weight) override {
                if (f_.tally_ || discard) {
                    return;
                }
                // Only a zero-share survey can skip materializing these rows.
                // Event decisions still consume the exact count and ordered sum.
                if (f_.rows_unread_) {
                    sum = sum + weight;
                    ++calls;
                    return;
                }
                const std::size_t g = static_cast<std::size_t>(f_.global_unknown(cell_, u));

                f_.deposit(g, weight);
                sum = sum + weight;
                calls += 1;
                written.push_back({g, weight});
            }
            // The light ARRIVING at the unknown before the response, beside the row's weight (which is
            // after it), for a line carrying LIGHT: a vector parallel to S, shared by the event exactly as
            // the row is (give_back, restore). It holds no correction: the correction's source is not
            // light a line brought.
            void add_incident(const Unknown& u, Colour incident) override {
                if (f_.tally_ || discard || f_.rows_unread_) {
                    return;
                }
                const std::size_t g = static_cast<std::size_t>(f_.global_unknown(cell_, u));

                f_.deposit(3 * f_.unknowns_ + g, incident);
                incident_written.push_back({g, incident});
            }
            std::vector<std::pair<std::size_t, Colour>> written, incident_written;
            // The total of the rows written since begin(), and how many were.
            Colour sum{};
            long calls = 0;

        private:
            Follower& f_;
            int cell_ = -1;
        };

        Follower::Follower(const Carrier& carrier, const AssembledScene& scene,
                           const std::vector<std::unique_ptr<EntryLocator>>& locators, const Channels& channels,
                           const LampCounts& counts, TallyArrays* tally, bool sparse)
            : carrier_(carrier), scene_(scene), locators_(locators), channels_(channels), counts_(counts),
              tally_(tally), unknowns_(static_cast<std::size_t>(scene.numbering.unknown_count)) {
            if (!tally_) {
                buffer_.init(4 * unknowns_, sparse);
                marked_.init(4 * unknowns_, sparse);
            }
        }

        void Follower::touch(std::size_t index) {
            if (!marked_[index]) {
                marked_[index] = 1;
                touched_.push_back(index);
            }
        }

        void Follower::cross(int entry, Colour weight) {
            const std::size_t i = 2 * unknowns_ + static_cast<std::size_t>(entry);

            deposit(i, weight);
        }

        int Follower::global_unknown(int cell, const Unknown& u) const {
            const EntryNumbering& n = scene_.numbering;
            int g = -1;
            switch (u.set.kind) {
                case SetKind::OUT: {
                    const std::vector<int>& map = n.out_global.at(static_cast<std::size_t>(cell));
                    if (u.index < 0 || u.index >= static_cast<int>(map.size())) {
                        throw std::out_of_range("lamp side: a row on an out-entry the cell does not have");
                    }
                    g = map[static_cast<std::size_t>(u.index)];
                    break;
                }
                case SetKind::PRIVATE: {
                    if (static_cast<std::size_t>(cell) >= n.private_first.size() || u.set.index < 0 ||
                        static_cast<std::size_t>(u.set.index) >=
                            n.private_first[static_cast<std::size_t>(cell)].size()) {
                        throw std::invalid_argument("lamp side: a row on a private set the scene has not "
                                                    "numbered (number_private_unknowns)");
                    }
                    g = n.private_first[static_cast<std::size_t>(cell)][static_cast<std::size_t>(u.set.index)] +
                        u.index;
                    break;
                }
                default:
                    throw std::invalid_argument("lamp side: a row of light is on out-entries and private "
                                                "unknowns, not on in-entries or products");
            }
            if (g < 0 || static_cast<std::size_t>(g) >= unknowns_) {
                throw std::out_of_range("lamp side: a row on an unknown out of range");
            }
            return g;
        }

        void Follower::leave(Packet* p, int face, Vec2 st) {
#ifdef BOLT_CUDA_KEPT
            // Consume this channel and the receiver's first intersection once.
            // Missing bundles and near misses stay on the live search.
            if (const auto* hit = std::exchange(crossing, nullptr); hit && hit->channel) {
                ++geometry_steps;
                if (hit->cell < 0) {
                    p->at = Packet::At::SINK;
                } else {
                    p->at = Packet::At::ENTER;
                    p->cell = hit->cell;
                    p->face = hit->face;
                    p->st = hit->st;
                    p->point = hit->point;
                    if (hit->content)
                        meeting = &hit->meeting;
                }
                return;
            }
#endif
            Leaving line;
            line.cell = p->cell;
            line.face = face;
            line.st = st;
            line.point = p->point;
            line.direction = p->direction;
            line.key = p->key;
            const NextCell next = channels_.next(line, &ledger_.channel);
            if (next.cell < 0) {
                p->at = Packet::At::SINK;
                return;
            }
            p->at = Packet::At::ENTER;
            p->cell = next.cell;
            p->face = next.face;
            p->st = next.st;
            p->point = next.point;
        }

        Packet Follower::start(int c, const Line& l, std::uint64_t key) {
            const UnifiedCell& cell = carrier_.cell(c);
            Packet p;
            p.weight = l.weight;
            // A source's light is rays in (the lamp's own): the tally's two weights.
            p.wrl = l.weight;
            p.enter_wrl = l.weight;
            p.enter_total = l.weight;
            p.key = key;
            p.cut_at = numerics().walk_cut_weight * largest(l.weight);
            p.point = cell.placement.to_world(l.origin);
            p.direction = cell.placement.to_world_direction(l.direction);
            p.cell = c;
            p.source = c;
            p.emit_field = tally_ && carriers_ && static_cast<std::size_t>(c) < carriers_->size() &&
                           (*carriers_)[static_cast<std::size_t>(c)] == SourceCarrier::FIELD;
            switch (l.start) {
                case Line::Start::ENTER:
                    p.at = Packet::At::ENTER;
                    p.face = l.face;
                    p.st = l.st;
                    p.point =
                        cell.placement.to_world(cell.geometry.faces[static_cast<std::size_t>(l.face)].point(l.st));
                    break;
                case Line::Start::LEAVE:
                    if (tally_ && cell.geometry.has_region()) {
                        p.first = Packet::First::HOME_OUT;
                    }
                    p.at = Packet::At::LEAVE;
                    p.handle = l.handle;
                    break;
                case Line::Start::INSIDE: {
                    if (!cell.geometry.has_region()) {
                        // A source of the empty space: a world line.
                        if (tally_) {
                            p.first = Packet::First::WORLD_IN;
                            tally_->world = tally_->world + l.weight;
                        }
                        p.at = Packet::At::EMPTY;
                        p.cell = -1;
                        break;
                    }
                    const bool on_face = l.face >= 0 && static_cast<std::size_t>(l.face) < cell.geometry.faces.size();
                    if (on_face &&
                        dot(l.direction, cell.geometry.faces[static_cast<std::size_t>(l.face)].normal()) > 0.0) {
                        // On a face and outward: it leaves the cell at that point.
                        if (tally_) {
                            const int out = locators_[static_cast<std::size_t>(c)]->find(l.face, l.st, l.direction);
                            if (out >= 0) {
                                const std::size_t g = static_cast<std::size_t>(
                                    scene_.numbering
                                        .out_global[static_cast<std::size_t>(c)][static_cast<std::size_t>(out)]);
                                tally_->crossing(static_cast<int>(g), l.weight);
                                tally_->before[g] = tally_->before[g] + l.weight;
                                tally_->ray[g] = tally_->ray[g] + l.weight;
                                auto& emission = p.emit_field ? tally_->rf : tally_->rr;
                                emission[g] = emission[g] + l.weight;
                            } else {
                                tally_->crossing(-1, l.weight);
                            }
                        } else {
                            const int out = locators_[static_cast<std::size_t>(c)]->find(l.face, l.st, l.direction);
                            if (out >= 0) {
                                cross(scene_.numbering
                                          .out_global[static_cast<std::size_t>(c)][static_cast<std::size_t>(out)],
                                      l.weight);
                            }
                        }
                        leave(&p, l.face, l.st);
                    } else {
                        p.at = Packet::At::INSIDE;
                        if (tally_) {
                            p.first = Packet::First::HOME_OUT;
                        }
                    }
                    break;
                }
            }
            return p;
        }

        void Follower::follow(int cell, const Line& emitted, std::uint64_t key) {
            ledger_.lines += 1;
            book(&LampLedger::emitted, emitted.weight);
            ++ledger_.dispatched;
            run(start(cell, emitted, key));
        }

        void Follower::note_turn(Packet* p, int cell) const {
            if (p->longer) {
                return;
            }
            if (static_cast<int>(p->turns.size()) >= counts_.sequence_length) {
                p->longer = true;
                return;
            }
            p->turns.push_back(cell);
        }

        void Follower::land(const Packet& p, Colour power) {
            if (kept_) {
                return;
            }
            if (!log_)
                landed_ = landed_ + power;
            else if (p.turns.empty() && !p.longer)
                log_->landings.push_back({{}, p.in_entry, power});
            if (p.turns.empty() && !p.longer) {
                return;
            }
            std::vector<int> key;
            if (p.longer) {
                key.push_back(-1);
            } else {
                key.push_back(p.source);
                key.insert(key.end(), p.turns.begin(), p.turns.end());
            }
            if (log_) {
                log_->landings.push_back({std::move(key), p.in_entry, power});
                return;
            }
            Colour& slot = sequences_[key][p.in_entry];
            slot = slot + power;
        }

        namespace {

            // Where the line from o along d enters the region of `cell`: the carrier's own
            // arithmetic (the same planes in the world, the same slab rule); a line that
            // starts inside the region enters it at its start through the face of the
            // slab rule, as the carrier takes it (Carrier::first_region). False: the line
            // does not enter it.
            bool region_entry(const UnifiedCell& cell, Vec3 o, Vec3 d, Follower::Entry* out) {
                auto* counts = query_counts();
                if (counts) {
                    ++counts->entry_plane.traces;
                }
                constexpr Real INF = std::numeric_limits<Real>::infinity();
                Real t_in = -INF, t_out = INF;
                int f_in = -1;
                for (std::size_t f = 0; f < cell.geometry.faces.size(); ++f) {
                    if (counts) {
                        ++counts->entry_plane.tests;
                    }
                    const FaceGeometry& g = cell.geometry.faces[f];
                    const Vec3 point = cell.placement.to_world(g.origin);
                    const Vec3 normal = cell.placement.to_world_direction(g.normal());
                    const Real dn = dot(d, normal);
                    const Real ahead = dot(point - o, normal);
                    if (dn == 0.0) {
                        if (ahead < 0.0) {
                            return false;
                        }
                        continue;
                    }
                    const Real s = ahead / dn;
                    if (dn < 0.0) {
                        if (s > t_in) {
                            t_in = s;
                            f_in = static_cast<int>(f);
                        }
                    } else {
                        t_out = std::min(t_out, s);
                    }
                }
                if (f_in < 0 || !(t_out > std::max<Real>(t_in, 0.0))) {
                    return false;
                }
                out->t = std::max<Real>(t_in, 0.0);
                out->face = f_in;
                return true;
            }

        }  // namespace

        void Follower::follow_enter(int cell, int face, Vec2 st, Vec3 direction, Colour weight, std::uint64_t key) {
            const UnifiedCell& c = carrier_.cell(cell);
            ledger_.lines += 1;
            book(&LampLedger::emitted, weight);
            Packet p;
            p.weight = weight;
            p.key = key;
            p.cut_at = numerics().walk_cut_weight * largest(weight);
            p.cell = cell;
            p.home = cell;
            p.first_visit = true;
            p.history = PathHistory::STRAIGHT;
            p.at = Packet::At::ENTER;
            p.face = face;
            p.st = st;
            p.point = c.placement.to_world(c.geometry.faces[static_cast<std::size_t>(face)].point(st));
            p.direction = c.placement.to_world_direction(direction);
            ++ledger_.dispatched;
            run(p);
        }

        void Follower::take_row(std::vector<std::pair<int, Colour>>* row,
                                std::vector<std::pair<int, Colour>>* crossings,
                                std::vector<std::pair<int, Colour>>* incident) {
            std::sort(touched_.begin(), touched_.end());
            for (const std::size_t t : touched_) {
                if (t < unknowns_) {
                    row->push_back({static_cast<int>(t), buffer_[t]});
                } else if (t < 2 * unknowns_) {
                    // A line stopped before the receiver's response: its IN is a field target too.
                    row->push_back({static_cast<int>(t - unknowns_), buffer_[t]});
                } else if (t < 3 * unknowns_ && crossings) {
                    crossings->push_back({static_cast<int>(t - 2 * unknowns_), buffer_[t]});
                } else if (t >= 3 * unknowns_ && incident) {
                    incident->push_back({static_cast<int>(t - 3 * unknowns_), buffer_[t]});
                }
                buffer_[t] = Colour{};
                marked_[t] = 0;
            }
            touched_.clear();
        }

        void Follower::pass_to_next(Packet& p, Vec3 point, Vec3 direction, int face, Vec2 st, bool turns) {
            if (!tally_ && turns && !p.mixed) {
                note_turn(&p, p.cell);
            }
            const Vec3 from = p.point;
            p.point = point;
            p.direction = direction;
            p.first_visit = false;
            leave(&p, face, st);
            if (turns) {
                p.beam_u = p.beam_v = p.beam_growth_u = p.beam_growth_v = Vec3{};
            } else {
                advance_beam(&p, from);
            }
        }

        void Follower::resume_first(Packet p, Colour weight) {
            if (!(largest(weight) > 0))
                return;
            p.weight = weight;
            // Only the first event is accounted for by the IN block. Any later
            // event (even before this cell's exit) lands in the relation once.
            p.first_visit = false;
            run(p);
        }

        void Follower::resume_home(const HomeExit& exit, Colour weight) {
            if (!(largest(weight) > 0)) {
                return;
            }
            Packet p = exit.p;
            p.weight = weight;
            p.preceding = exit.out;
            if (exit.out >= 0) {
                if (path)
                    path->visits.push_back({exit.out, -1, weight, p.history, false});
                cross(exit.out, weight);
            }
            const Vec3 d =
                exit.turns ? carrier_.cell(p.cell).placement.to_world_direction(exit.local_direction) : p.direction;
            p.point = exit.pass_from;
            pass_to_next(p, exit.p.point, d, exit.face, exit.st, exit.turns);
            run(p);  // A suspended PASS, not another dispatch or stage.
        }

        void Follower::follow_exit(const ExitRecord& record, Colour weight) {
            if (!(largest(weight) > 0.0)) {
                return;
            }
            Packet p = record.p;
            p.weight = weight;
            p.held = false;
            p.visit_mixed = false;
            p.first_visit = false;
            p.stage += 1;
            p.preceding = record.out;
            if (path)
                path->visits.push_back({record.out, -1, weight, p.history, false});
            cross(record.out, weight);
            leave(&p, record.face, record.st);
            ++ledger_.dispatched;
            run(p);
        }

        Real Follower::landing_fine(int cell, int face, Vec2 st, Vec3 point, Vec3 direction, std::uint64_t key) const {
            if (!landing_ || !fine_) {
                return 0.0;
            }
            const int in = landing_->in_entry(cell, face, st, point, direction, key);
            return in < 0 ? Real(0.0) : (*fine_)[static_cast<std::size_t>(in)];
        }

        int Follower::event_piece(int cell, Vec3 local_point, Vec3 direction, Vec2* st) const {
            const UnifiedCell& c = carrier_.cell(cell);
            const CellEntries& en = scene_.cell_entries[static_cast<std::size_t>(cell)];
            for (std::size_t f = 0; f < c.geometry.faces.size(); ++f) {
                const FaceGeometry& face = c.geometry.faces[f];
                const Real height = dot(face.normal(), local_point - face.origin);
                // `entry_settle` is relative (no parameter is a length): against the size of the
                // coordinates the height was computed from.
                const Real size = std::max<Real>(1.0, length(local_point - face.origin));
                if (std::abs(height) > numerics().entry_settle * size) {
                    continue;
                }
                const Vec2 at = face.coords(local_point);
                bool leaving = false;
                const int e =
                    locators_[static_cast<std::size_t>(cell)]->find(static_cast<int>(f), at, direction, &leaving);
                if (e < 0) {
                    continue;
                }
                *st = at;
                return leaving ? en.out_ref[static_cast<std::size_t>(e)].piece
                               : en.in_ref[static_cast<std::size_t>(e)].piece;
            }
            return -1;
        }

        int Follower::in_face_of(const Packet& p) const {
            const std::size_t cell = static_cast<std::size_t>(p.cell);
            if (p.in_entry < 0) {
                return static_cast<int>(carrier_.cell(p.cell).geometry.faces.size());
            }
            const CellEntries& e = scene_.cell_entries[cell];
            const int local = scene_.numbering.local_of[static_cast<std::size_t>(p.in_entry)];
            return e.pieces[static_cast<std::size_t>(e.in_ref[static_cast<std::size_t>(local)].piece)].face;
        }

        bool Follower::leaving_exit(int cell, const LeavingDraw& draw, std::uint64_t key, ExitRecord* record) {
            const UnifiedCell& c = carrier_.cell(cell);
            ledger_.lines += 1;
            book(&LampLedger::emitted, draw.weight);
            Line line;
            line.carries = Line::Carries::LIGHT;
            line.start = Line::Start::LEAVE;
            line.handle = draw.handle;
            line.origin = draw.origin;
            line.direction = draw.direction;
            line.weight = draw.weight;
            line.key = key;
            line.rows = true;
            struct Discard : public Receiver {
                void add(const Unknown&, Colour) override {}
            } discard;
            ++ledger_.dispatched;
            const Answer a =
                walks && walks[cell].answer ? walks[cell].answer(line, discard) : c.rays.answer(line, discard);
            ledger_.steps += 1;
            if (a.kind != Answer::Kind::PASS) {
                if (a.kind == Answer::Kind::EVENT) {
                    // Another patch of the cell: the table's private -> private part stands for it.
                    ledger_.events += 1;
                    dropped_ = dropped_ + draw.weight;
                } else if (a.kind == Answer::Kind::ENDED &&
                           (a.unresolved.x > 0.0 || a.unresolved.y > 0.0 || a.unresolved.z > 0.0)) {
                    // Ended by a work budget (a line trapped in glass): booked apart, neither absorbed
                    // nor lost, as the walk books it; the rest of the weight is absorbed.
                    book(&LampLedger::unresolved, a.unresolved);
                    ledger_.unresolved_lines += 1;
                    book(&LampLedger::absorbed, (draw.weight - a.unresolved));
                } else {
                    book(&LampLedger::absorbed, draw.weight);
                }
                return false;
            }
            ledger_.passes += 1;
            book(&LampLedger::absorbed, (draw.weight - a.weight));
            const int out = locators_[static_cast<std::size_t>(cell)]->find(a.face, a.st, a.direction);
            if (out < 0) {
                book(&LampLedger::lost, a.weight);
                return false;
            }
            ExitRecord r;
            r.p.at = Packet::At::LEAVE;
            r.p.cell = cell;
            r.p.home = cell;
            r.p.point = c.placement.to_world(a.point);
            r.p.direction = c.placement.to_world_direction(a.direction);
            r.p.weight = a.weight;
            r.p.key = key;
            r.p.cut_at = numerics().walk_cut_weight * largest(draw.weight);
            r.p.mixed = false;
            r.p.history = continues_straight(line, a.direction) ? PathHistory::STRAIGHT : PathHistory::CHANGED;
            r.p.turned = r.p.history == PathHistory::CHANGED;
            r.face = a.face;
            r.st = a.st;
            r.out_local = out;
            r.out = scene_.numbering.out_global[static_cast<std::size_t>(cell)][static_cast<std::size_t>(out)];
            r.local_direction = a.direction;
            r.in_face = static_cast<int>(c.geometry.faces.size());
            *record = r;
            return true;
        }

        ExitRecord Follower::built_exit(int cell, const BuiltExit& x, int in_face) const {
            const UnifiedCell& c = carrier_.cell(cell);
            ExitRecord r;
            r.p.at = Packet::At::LEAVE;
            r.p.cell = cell;
            r.p.home = cell;
            r.p.point = c.placement.to_world(c.geometry.faces[static_cast<std::size_t>(x.face)].point(x.st));
            r.p.direction = c.placement.to_world_direction(x.direction);
            r.p.weight = x.weight;
            r.p.key = x.key;
            r.p.cut_at = numerics().builder_cut_weight * x.start;
            r.p.mixed = x.field_law;
            if (x.field_law)
                r.p.history = PathHistory::CHANGED;
            r.face = x.face;
            r.st = x.st;
            r.out_local = x.out;
            r.out = scene_.numbering.out_global[static_cast<std::size_t>(cell)][static_cast<std::size_t>(x.out)];
            r.local_direction = x.direction;
            r.in_face = in_face;
            return r;
        }

        void Follower::emission_crossing(int source, Vec3 origin, Vec3 direction, Colour weight) {
            if (tally_ || source < 0 || source >= carrier_.count()) {
                return;
            }
            const UnifiedCell& cell = carrier_.cell(source);
            if (!cell.geometry.has_region()) {
                return;
            }
            const Vec3 o = cell.placement.to_local(origin), d = cell.placement.to_local_direction(direction);
            const Real near = numerics().pencil_distance_round * (1.0 + length(o));
            for (std::size_t f = 0; f < cell.geometry.faces.size(); ++f) {
                const FaceGeometry& face = cell.geometry.faces[f];
                const Vec3 m = face.normal();
                if (std::abs(dot(o - face.origin, m)) <= near && dot(d, m) > 0.0) {
                    // On the face and outward: the line leaves the cell at its origin.
                    const Vec2 st = face.coords(o);
                    const int out = locators_[static_cast<std::size_t>(source)]->find(static_cast<int>(f), st, d);
                    if (out >= 0) {
                        cross(scene_.numbering
                                  .out_global[static_cast<std::size_t>(source)][static_cast<std::size_t>(out)],
                              weight);
                    }
                    return;
                }
            }
        }

        void Follower::advance_beam(Packet* p, Vec3 from) {
            const Real length_flown = length(p->point - from);
            p->beam_u = p->beam_u + length_flown * p->beam_growth_u;
            p->beam_v = p->beam_v + length_flown * p->beam_growth_v;
        }

        Follower::Entry Follower::map_entry(int hit_cell, Vec3 origin, Vec3 direction) const {
            Entry e;
            if (hit_cell >= 0 && carrier_.cell(hit_cell).geometry.has_region()) {
                region_entry(carrier_.cell(hit_cell), origin, direction, &e);
            }
            return e;
        }

        Real Follower::follow_hit(int source, Colour weight, Vec3 origin, Vec3 direction, int hit_cell,
                                  std::uint64_t key, const Entry& e, const LatticeBeam* beam) {
            ledger_.lines += 1;
            ledger_.pencil_points += 1;
            book(&LampLedger::emitted, weight);
            if (!(largest(weight) > 0.0)) {
                return -1.0;
            }
            emission_crossing(source, origin, direction, weight);
            Packet p;
            p.weight = weight;
            p.key = key;
            p.cut_at = numerics().walk_cut_weight * largest(weight);
            p.point = origin;
            p.direction = direction;
            p.source = source;
            if (beam != nullptr) {
                // The section at the line's origin; it is advanced to wherever the line is resumed.
                p.beam_u = beam->u;
                p.beam_v = beam->v;
                p.beam_growth_u = beam->growth_u;
                p.beam_growth_v = beam->growth_v;
            }
            if (hit_cell < 0) {
                book(&LampLedger::sink, weight);
                return std::numeric_limits<Real>::infinity();
            }
            const UnifiedCell& cell = carrier_.cell(hit_cell);
            if (e.face < 0) {
                // The map named a cell the line does not enter (or one with no region):
                // the line is walked from its origin, as without the map.
                ++ledger_.dispatched;
                ledger_.pencil_fallbacks += 1;
                p.at = Packet::At::EMPTY;
                p.cell = -1;
                run(p);
                return -1.0;
            }
            p.cell = hit_cell;
            p.at = Packet::At::ENTER;
            p.face = e.face;
            p.point = origin + e.t * direction;
            advance_beam(&p, origin);
            p.st = cell.geometry.faces[static_cast<std::size_t>(e.face)].coords(cell.placement.to_local(p.point));
            ++ledger_.dispatched;
            run(p, e.hint);
            return e.t;
        }

        // A5 (docs/implementation.md 7.2). A line of a lattice cell's corner, followed through its
        // turning events to its landing, and nothing booked.
        namespace {

            // A receiver that only counts the rows an answer writes.
            class CountRows : public Receiver {
            public:
                void add(const Unknown&, Colour) override { ++calls; }
                long calls = 0;
            };

        }  // namespace

        int Follower::first_cell(Vec3 origin, Vec3 direction, int start_cell, std::uint64_t key) const {
            // The walk counts into its argument without a test: a count of its own here.
            PencilCounts walked;
            const PencilHit hit = meet_by_lines(carrier_, origin, direction, start_cell, key, &walked, nullptr, true);
            int cell = hit.kind == PencilHit::Kind::NONE ? -1 : hit.cell;
            if (cell >= 0 && !carrier_.cell(cell).geometry.has_region()) {
                cell = -1;
            }
            return cell;
        }

        Landing Follower::probe_hit(Colour weight, Vec3 origin, Vec3 direction, int source, int hit_cell,
                                    std::uint64_t key, const Entry& e) {
            Landing out;
            if (e.face < 0 || !(largest(weight) > 0.0)) {
                return out;
            }
            const UnifiedCell& first = carrier_.cell(hit_cell);
            // The probe leaves no trace: the ledger is as it was after it.
            LampLedger saved = ledger_;
            Packet p;
            p.weight = weight;
            p.key = key;
            p.cut_at = numerics().walk_cut_weight * largest(weight);
            p.direction = direction;
            p.source = source;
            p.cell = hit_cell;
            p.at = Packet::At::ENTER;
            p.face = e.face;
            p.point = origin + e.t * direction;
            p.st = first.geometry.faces[static_cast<std::size_t>(e.face)].coords(first.placement.to_local(p.point));
            // ONE line of each event, drawn by the key: the corners of one cell draw alike.
            p.one_line = true;
            const int limit = counts_.max_steps + counts_.max_events + 2;
            for (int guard = 0; guard < limit; ++guard) {
                if (p.at == Packet::At::SINK || !(largest(p.weight) > 0.0) || largest(p.weight) <= p.cut_at ||
                    p.events >= counts_.max_events || p.steps >= counts_.max_steps) {
                    break;
                }
                p.steps += 1;
                const UnifiedCell& c = carrier_.cell(p.cell);
                if (!c.rays.present() || c.declaration.gives == Gives::FIELD_ONLY) {
                    break;
                }
                const std::uint64_t answer_key = step_key(p.key, p.cell);
                Line line;
                line.carries = Line::Carries::LIGHT;
                line.weight = p.weight;
                line.key = answer_key;
                line.rows = true;
                line.direction = c.placement.to_local_direction(p.direction);
                switch (p.at) {
                    case Packet::At::ENTER:
                        line.start = Line::Start::ENTER;
                        line.face = p.face;
                        line.st = p.st;
                        if (p.steps == 1) {
                            line.visibility_hint = e.hint;
                        }
                        break;
                    case Packet::At::LEAVE:
                        line.start = Line::Start::LEAVE;
                        line.handle = p.handle;
                        line.origin = c.placement.to_local(p.point);
                        break;
                    default:
                        line.start = Line::Start::INSIDE;
                        line.origin = c.placement.to_local(p.point);
                        break;
                }
                CountRows rows;
                if (p.steps == 1 || p.at == Packet::At::LEAVE) {
                    ++saved.dispatched;
                }
                const Answer a = c.rays.answer(line, rows);
                if (a.kind == Answer::Kind::PASS) {
                    if (!continues_straight(line, a.direction)) {
                        note_turn(&p, p.cell);
                        p.direction = c.placement.to_world_direction(a.direction);
                    }
                    p.point = c.placement.to_world(a.point);
                    p.weight = a.weight;
                    leave(&p, a.face, a.st);
                    continue;
                }
                if (a.kind != Answer::Kind::EVENT) {
                    break;
                }
                if (rows.calls > 0) {
                    // The landing: the first event that writes a row.
                    out.ok = true;
                    out.cell = p.cell;
                    out.piece = a.visibility.key;
                    out.point = c.placement.to_world(a.visibility.point);
                    out.normal = c.placement.to_world_direction(a.visibility.geometric_normal);
                    out.direction = p.direction;
                    out.weight = p.weight;
                    out.inside = a.distance;
                    out.packet = p;
                    break;
                }
                if (!c.rays.line || a.lines < 1) {
                    break;
                }
                // An event with no row: its ray lines (one is drawn); a field-law line that goes
                // on is not a turn (the probe is not followed on).
                const LineDraw field_law =
                    c.rays.line(a.handle, a.lines,
                                Vec2{keyed_uniform(counts_.stream, 0, answer_key, PURPOSE_LINE + 2 * a.lines),
                                     keyed_uniform(counts_.stream, 0, answer_key, PURPOSE_LINE + 2 * a.lines + 1)});
                if (largest(p.weight * field_law.weight) > 0.0) {
                    break;
                }
                std::vector<Packet> children;
                for (int i = 0; i < a.lines; ++i) {
                    const std::uint64_t purpose = PURPOSE_LINE + 2 * i;
                    const Vec2 u{keyed_uniform(counts_.stream, 0, answer_key, purpose),
                                 keyed_uniform(counts_.stream, 0, answer_key, purpose + 1)};
                    const LineDraw d = c.rays.line(a.handle, i, u);
                    if (!(largest(p.weight * d.weight) > 0.0)) {
                        continue;
                    }
                    Packet child = p;
                    child.at = Packet::At::LEAVE;
                    child.point = c.placement.to_world(d.origin);
                    const bool straight = continues_straight(line, d.direction);
                    child.direction = straight ? p.direction : c.placement.to_world_direction(d.direction);
                    if (!straight) {
                        note_turn(&child, p.cell);
                    }
                    child.handle = a.handle;
                    child.weight = p.weight * d.weight;
                    child.events = p.events + 1;
                    child.key = mix64(answer_key ^ (KEY_LINE * (i + 1)));
                    children.push_back(std::move(child));
                }
                if (children.empty()) {
                    break;
                }
                Real total = 0.0;
                for (const Packet& child : children) {
                    total += largest(child.weight);
                }
                Real u = total * keyed_uniform(counts_.stream, 0, answer_key, PURPOSE_ONE_LINE);
                std::size_t k = 0;
                for (; k + 1 < children.size(); ++k) {
                    if (u < largest(children[k].weight)) {
                        break;
                    }
                    u -= largest(children[k].weight);
                }
                Packet one = std::move(children[k]);
                one.weight = (total / largest(one.weight)) * one.weight;
                p = std::move(one);
            }
            ledger_ = saved;
            return out;
        }

        bool Follower::lay_quad(int source, Vec3 origin, Vec3 direction, Colour power, const Landing land[4]) {
            const Landing& A = land[0];
            for (int k = 1; k < 4; ++k) {
                const Landing& L = land[k];
                if (L.cell != A.cell || L.piece != A.piece || L.packet.turns != A.packet.turns ||
                    L.packet.longer != A.packet.longer || L.packet.events != A.packet.events ||
                    !(dot(L.normal, A.normal) > 0.0)) {
                    return false;
                }
            }
            // Not folded: the two triangles of the quad (corners in order) are turned the same way
            // about the piece's normal (a degenerate one, a line or a point, is not folded).
            const Vec3 n = A.normal;
            const Real o1 = dot(n, bolt::cross(land[1].point - A.point, land[2].point - A.point));
            const Real o2 = dot(n, bolt::cross(land[2].point - A.point, land[3].point - A.point));
            if (o1 * o2 < 0.0) {
                return false;
            }
            const Vec3 centroid = 0.25 * (land[0].point + land[1].point + land[2].point + land[3].point);
            Real extent = 0.0;
            Real inside = std::numeric_limits<Real>::infinity();
            Colour arriving{};
            for (int k = 0; k < 4; ++k) {
                extent = std::max<Real>(extent, 2.0 * length(land[k].point - centroid));
                inside = std::min(inside, land[k].inside);
                arriving = arriving + 0.25 * land[k].weight;
            }
            // The sub-lines start ahead of the event by half the least flight the corners had
            // inside the cell (inside it): a corner that met the piece at its entry has none.
            if (!(inside > 0.0)) {
                return false;
            }
            const Real back = 0.5 * inside;
            // k from the quad's extent against the landing piece's side.
            const UnifiedCell& cell = carrier_.cell(A.cell);
            Real side = extent;
            // The lent triangle whose key is the landing's (a key is not a place in the list).
            for (const LentTriangle& lt : cell.abilities.triangles) {
                if (lt.key != static_cast<std::uint64_t>(A.piece)) {
                    continue;
                }
                const Real area = 0.5 * length(bolt::cross(lt.p[1] - lt.p[0], lt.p[2] - lt.p[0]));
                if (area > 0.0) {
                    side = std::sqrt(area);
                }
                break;
            }
            int k = 1;
            if (extent > 0.0 && side > 0.0) {
                k = static_cast<int>(std::ceil(extent / (side / numerics().quad_points_per_piece)));
            }
            k = std::clamp(k, 1, static_cast<int>(numerics().quad_k_max));
            // The whole power is the cell's, as the corners carried it (what the turns took off
            // is booked): none is made at a caustic, the quad says only where.
            book(&LampLedger::emitted, power);
            ledger_.lines += static_cast<long>(k) * k;  // the sub-lines walked below, one each
            ledger_.pencil_points += 1;
            book(&LampLedger::absorbed, (power - arriving));
            emission_crossing(source, origin, direction, power);
            const Real share = 1.0 / static_cast<Real>(k * k);
            for (int m = 0; m < k; ++m) {
                for (int q = 0; q < k; ++q) {
                    const Real u = (m + 0.5) / static_cast<Real>(k), v = (q + 0.5) / static_cast<Real>(k);
                    const Real wa = (1.0 - u) * (1.0 - v), wb = u * (1.0 - v), wc = u * v, wd = (1.0 - u) * v;
                    const Vec3 x = wa * land[0].point + wb * land[1].point + wc * land[2].point + wd * land[3].point;
                    const Vec3 d = normalize(wa * land[0].direction + wb * land[1].direction + wc * land[2].direction +
                                             wd * land[3].direction);
                    Packet p = A.packet;
                    p.at = Packet::At::INSIDE;
                    p.cell = A.cell;
                    p.point = x - back * d;
                    p.direction = d;
                    p.weight = share * arriving;
                    p.mixed = false;
                    p.held = false;
                    p.visit_mixed = false;
                    p.one_line = false;
                    p.first_visit = false;
                    p.key = mix64(A.packet.key ^ mix64(static_cast<std::uint64_t>(m * k + q) + 1));
                    ++ledger_.dispatched;
                    run(p);
                }
            }
            return true;
        }

        void Follower::lay_region(int source, Colour power, std::uint64_t key, const LatticeLines& lines, Real a0,
                                  Real a1, Real b0, Real b1, int depth) {
            const Real ca[4] = {a0, a1, a1, a0}, cb[4] = {b0, b0, b1, b1};
            Landing land[4];
            bool all = true;
            for (int k = 0; k < 4; ++k) {
                const std::pair<Vec3, Vec3> l = lines.line(ca[k], cb[k]);
                const int hit = first_cell(l.first, l.second, lines.start_cell(l.first), key);
                land[k] = probe_hit(power, l.first, l.second, source, hit, key, map_entry(hit, l.first, l.second));
                all = all && land[k].ok;
            }
            const std::pair<Vec3, Vec3> middle = lines.line(0.5 * (a0 + a1), 0.5 * (b0 + b1));
            if (all && lay_quad(source, middle.first, middle.second, power, land)) {
                ledger_.quads += 1;
                return;
            }
            if (depth < static_cast<int>(numerics().quad_split_depth)) {
                ledger_.quad_splits += 1;
                const Real am = 0.5 * (a0 + a1), bm = 0.5 * (b0 + b1);
                const Real sa[4][2] = {{a0, am}, {am, a1}, {a0, am}, {am, a1}};
                const Real sb[4][2] = {{b0, bm}, {b0, bm}, {bm, b1}, {bm, b1}};
                Real density[4], total = 0.0;
                for (int s = 0; s < 4; ++s) {
                    density[s] = lines.density(0.5 * (sa[s][0] + sa[s][1]), 0.5 * (sb[s][0] + sb[s][1]));
                    total += density[s];
                }
                for (int s = 0; s < 4; ++s) {
                    // Four zero densities (a cell the measure does not reach): equal shares.
                    const Real share = total > 0.0 ? density[s] / total : Real(0.25);
                    lay_region(source, share * power, key, lines, sa[s][0], sa[s][1], sb[s][0], sb[s][1], depth + 1);
                }
                return;
            }
            // Below the depth: the part's centre line, as a point.
            ledger_.quad_points += 1;
            const std::pair<Vec3, Vec3> l = lines.line(0.5 * (a0 + a1), 0.5 * (b0 + b1));
            LatticeBeam leaf_beam;
            if (lines.beam) {
                leaf_beam = lines.beam(a0, a1, b0, b1);
            }
            const int hit = first_cell(l.first, l.second, lines.start_cell(l.first), key);
            follow_hit(source, power, l.first, l.second, hit, key, map_entry(hit, l.first, l.second), &leaf_beam);
        }

        bool Follower::lay_lattice_cell(int source, Colour power, std::uint64_t key, const LatticeLines& lines, Real a0,
                                        Real a1, Real b0, Real b1, int centre_hit, Vec3 centre_origin,
                                        Vec3 centre_direction, const Entry& entry) {
            const Landing centre = probe_hit(power, centre_origin, centre_direction, source, centre_hit, key, entry);
            if (!centre.ok || (centre.packet.turns.empty() && !centre.packet.longer)) {
                return false;
            }
            lay_region(source, power, key, lines, a0, a1, b0, b1, 0);
            return true;
        }

        void Follower::cross_first(const PencilCrossing* from, const PencilCrossing* to, int hit_cell, Real limit,
                                   Vec3 direction, Colour weight) {
            // The faces at the distance the line enters the cell it was resumed in (the
            // neighbour's face it leaves by) differ by rounding relative to that distance, the
            // line's own length scale; there is no length in the scene's units.
            const Real allowed = limit * (1.0 + numerics().pencil_distance_round);
            for (const PencilCrossing* c = from; c != to; ++c) {
                // The line's own emission on a face of its cell (a crossing at distance 0) is
                // counted by emission_crossing, not here.
                const Real at_origin = numerics().pencil_distance_round * (std::isfinite(limit) ? limit : Real(1.0));
                if (c->cell == hit_cell || c->distance > allowed || (!c->entering && c->distance <= at_origin)) {
                    continue;
                }
                const UnifiedCell& cell = carrier_.cell(c->cell);
                if (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY) {
                    continue;
                }
                const int entry = locators_[static_cast<std::size_t>(c->cell)]->find(
                    c->face, c->st, cell.placement.to_local_direction(direction));
                if (entry < 0) {
                    continue;
                }
                const EntryNumbering& n = scene_.numbering;
                ledger_.crossings += 1;
                cross(c->entering ? n.in_global[static_cast<std::size_t>(c->cell)][static_cast<std::size_t>(entry)]
                                  : n.out_global[static_cast<std::size_t>(c->cell)][static_cast<std::size_t>(entry)],
                      weight);
            }
        }

        std::uint64_t Follower::step_key(std::uint64_t key, int cell) {
            return mix64(key ^ KEY_STEP ^ mix64(static_cast<std::uint64_t>(cell) + 1));
        }

        void Follower::run(Packet first, std::optional<std::uint64_t> entry_hint) {
            Rows rows(*this);
            std::vector<Packet>& stack = stack_;
            stack.clear();
            stack.push_back(first);
            while (!stack.empty()) {
                Packet p = stack.back();
                stack.pop_back();
                for (;;) {
                    if (p.at == Packet::At::EMPTY) {
                        // A line that starts in the empty space has no bundle: the live search.
                        p.cell = -1;
                        const Vec3 empty_from = p.point;
                        leave(&p, -1, Vec2{});
                        advance_beam(&p, empty_from);
                        if (p.at == Packet::At::ENTER) {
                            book(&LampLedger::entered, p.weight);
                        } else if (p.at == Packet::At::SINK && p.first == Packet::First::WORLD_IN) {
                            tally_->miss = tally_->miss + p.weight;
                            p.first = Packet::First::NONE;
                        }
                    }
                    if (p.at == Packet::At::SINK) {
                        book(&LampLedger::sink, p.weight);
                        break;
                    }
                    if (!(largest(p.weight) > 0.0)) {
                        break;
                    }
                    if (largest(p.weight) <= p.cut_at) {
                        book(&LampLedger::cut, p.weight);
                        ledger_.cut_by_weight += 1;
                        break;
                    }
                    if (p.events >= counts_.max_events || p.steps >= counts_.max_steps) {
                        book(&LampLedger::cut, p.weight);
                        ledger_.cut_by_count += 1;
                        break;
                    }
                    p.steps += 1;
                    // The key of this answer is the line's and the cell's: it does not depend
                    // on how many cells the line passed on the way (so the first segment may be
                    // taken from a map and the line resumed at its first cell).
                    const std::uint64_t answer_key = step_key(p.key, p.cell);
                    ledger_.steps += 1;
                    if (p.at == Packet::At::LEAVE && p.events > 0) {
                        ++ledger_.dispatched;
                    }
                    const UnifiedCell& c = carrier_.cell(p.cell);
                    const Vec3 local_direction = c.placement.to_local_direction(p.direction);
                    // The in-entry that holds the point and direction of a line that
                    // enters: the tally counts its flux, the sequences name it, a cell with
                    // no ray part is landed in.
                    int in = -1;
                    // A cell with no ray part of its own (or one that gives the field part
                    // only: the framework's table is its ray part) holds the light that
                    // enters it in its bins (5.1): the tally's particle is mixed and FIELD
                    // from the in-entry on, and leaves the cell as FIELD.
                    if (tally_ && p.at == Packet::At::ENTER &&
                        (!c.rays.present() || c.declaration.gives == Gives::FIELD_ONLY)) {
                        p.mixed = true;
                        p.field_share = 1.0;
                        p.lamp_part = 0.0;
                        p.visit_mixed = true;
                        // The light laid in such a cell is the field's: all of it is w_F (the model's rays
                        // in -> field block of such a cell is its laid-in light, which has no exit to book at).
                        p.wf = p.wf + p.wrl + p.wu;
                        p.wrl = Colour{};
                        p.wu = Colour{};
                    }
                    if (tally_ && p.at == Packet::At::ENTER) {
                        p.emit_field = false;
                        p.enter_wf = p.wf;
                        p.enter_wrl = p.wrl;
                        p.enter_wu = p.wu;
                        p.enter_total = p.weight;
                    }
                    if (p.at == Packet::At::ENTER) {
                        in = locators_[static_cast<std::size_t>(p.cell)]->find(p.face, p.st, local_direction);
                        p.in_entry =
                            in < 0 ? -1
                                   : scene_.numbering
                                         .in_global[static_cast<std::size_t>(p.cell)][static_cast<std::size_t>(in)];
                        if (p.first == Packet::First::WORLD_IN) {
                            tally_->crossing(p.in_entry, p.weight);
                            p.first = Packet::First::NONE;
                        }
                        if (tally_ && in >= 0) {
                            std::vector<Colour>& flux = p.mixed ? tally_->after : tally_->before;
                            const std::size_t g = static_cast<std::size_t>(p.in_entry);
                            flux[g] = flux[g] + p.weight;
                            tally_->field[g] = tally_->field[g] + p.field_share * p.weight;
                            tally_->ray[g] = tally_->ray[g] + (1.0 - p.field_share) * p.weight;
                        }
                    }
                    // A cell that gives the field part only has the framework's table as its
                    // ray part: a line is not carried through it (the lamp side lays it on
                    // the in-entry, as on a cell with no ray part).
                    const bool table_only = !tally_ && c.declaration.gives == Gives::FIELD_ONLY;
                    if (!c.rays.present() || table_only) {
                        if (p.at != Packet::At::ENTER) {
                            // A cell with no ray part gives no answer to a line that
                            // starts inside it or leaves an event: the line ends.
                            book(&LampLedger::absorbed, p.weight);
                            break;
                        }
                        // It lands in the in-entry that holds its point and direction.
                        if (in < 0) {
                            book(&LampLedger::lost, p.weight);
                            break;
                        }
                        if (!tally_) {
                            // Light laid on an in-entry of a cell with no ray part: no cell's answer
                            // writes it, and it has no incident light (a side of squares, whose
                            // arrival is by direction, Receiver::add_incident).
                            const std::size_t g = static_cast<std::size_t>(p.in_entry);
                            if (path)
                                path->visits.push_back({p.in_entry, p.preceding, p.weight, p.history, true});

                            deposit(unknowns_ + g, p.weight);
                            if (!p.mixed) {
                                land(p, p.weight);
                            }
                        }
                        book(&LampLedger::laid_in, p.weight);
                        break;
                    }
                    // A ray enters a cell that carries it: the crossing (not the entry a relation's
                    // line STARTS in: that light is the field's, not a ray's).
                    if (!tally_ && p.at == Packet::At::ENTER && in >= 0 && !p.first_visit) {
                        if (path)
                            path->visits.push_back({p.in_entry, p.preceding, p.weight, p.history, false});
                        cross(p.in_entry, p.weight);
                    }
                    Line line;
                    line.carries = Line::Carries::LIGHT;
                    line.weight = p.weight;
                    line.key = answer_key;
                    line.rows = !tally_;
                    line.direction = local_direction;
                    // The footprint the line stands for at its start in this cell (zero for a line
                    // that has had an event or a turn, or has no lattice cell).
                    line.beam_u = c.placement.to_local_direction(p.beam_u);
                    line.beam_v = c.placement.to_local_direction(p.beam_v);
                    line.beam_growth_u = c.placement.to_local_direction(p.beam_growth_u);
                    line.beam_growth_v = c.placement.to_local_direction(p.beam_growth_v);
                    switch (p.at) {
                        case Packet::At::ENTER:
                            line.start = Line::Start::ENTER;
                            line.face = p.face;
                            line.st = p.st;
                            if (p.steps == 1) {
                                line.visibility_hint = entry_hint;
                            }
                            break;
                        case Packet::At::INSIDE:
                            line.start = Line::Start::INSIDE;
                            line.origin = c.placement.to_local(p.point);
                            break;
                        case Packet::At::LEAVE:
                            line.start = Line::Start::LEAVE;
                            line.handle = p.handle;
                            line.origin = c.placement.to_local(p.point);
                            break;
                        case Packet::At::EMPTY:
                        case Packet::At::SINK:
                            break;
                    }
                    const bool home_visit = kept_ && p.first_visit && p.cell == p.home;
                    p.turned |= image_source;
                    rows.begin(p.cell);
                    rows.discard = home_visit;
                    const RayWalk* walk = walks ? &walks[p.cell] : nullptr;
#ifdef BOLT_CUDA_KEPT
                    line.meeting = std::exchange(meeting, nullptr);
#endif
                    const auto* batch = std::exchange(prepared, nullptr);
                    if (batch && (prepared_key != line.key || prepared_cell != p.cell))
                        throw std::logic_error("GPU_KEPT2 batch replay order");
                    const Answer a = batch                  ? batch->answer(prepared_index, line, rows)
                                     : walk && walk->answer ? walk->answer(line, rows)
                                                            : c.rays.answer(line, rows);

                    // Retain arrivals AFTER an optical interaction; only lamp merge_into consumes this lane.
                    const auto record_incidence = [&](Real multiplier) {
                        if (!counts_.want_flight || (event_records_ && !keep_survey_rows) ||
                            kept_ != p.before_response())
                            return;
                        for (const auto& [j, v] : rows.incident_written) {
                            if (kept_)
                                straight.emplace_back(j, multiplier * v);
                            else
                                after.emplace_back(j, multiplier * v);
                        }
                    };
                    record_incidence(1);
                    switch (a.kind) {
                        case Answer::Kind::ENDED:
                            if (a.unresolved.x > 0.0 || a.unresolved.y > 0.0 || a.unresolved.z > 0.0) {
                                // Ended by the cell's work budget (a line trapped in glass).
                                book(&LampLedger::unresolved, a.unresolved);
                                ledger_.unresolved_lines += 1;
                                book(&LampLedger::absorbed, (p.weight - a.unresolved));
                                break;
                            }
                            book(&LampLedger::absorbed, p.weight);
                            break;
                        case Answer::Kind::EMIT:
                            book(&LampLedger::absorbed, p.weight);
                            break;
                        case Answer::Kind::PASS: {
                            const bool turns = !continues_straight(line, a.direction);
                            if (turns) {
                                p.turned = true;
                                p.history = PathHistory::CHANGED;
                            }
                            const Vec3 d = turns ? c.placement.to_world_direction(a.direction) : p.direction;
                            ledger_.passes += 1;
                            book(&LampLedger::absorbed, (p.weight - a.weight));
                            // A line of the lamp end or the relation that took a field-law line
                            // in this cell: its exit is shared (ray_share).
                            const bool exits_held = !tally_ && p.held;
                            if (home_visit) {
                                // The line leaves the cell it entered unmixed.
                                kept_exit_ = kept_exit_ + a.weight;
                                if (home_exits_) {
                                    const int out =
                                        locators_[static_cast<std::size_t>(p.cell)]->find(a.face, a.st, a.direction);
                                    HomeExit rec;
                                    rec.p = p;
                                    rec.p.weight = a.weight;
                                    rec.p.point = c.placement.to_world(a.point);
                                    rec.local_direction = a.direction;
                                    rec.pass_from = p.point;
                                    rec.turns = turns;
                                    rec.face = a.face;
                                    rec.st = a.st;
                                    rec.out = out < 0 ? -1
                                                      : scene_.numbering.out_global[static_cast<std::size_t>(p.cell)]
                                                                                   [static_cast<std::size_t>(out)];
                                    home_exits_->push_back(std::move(rec));
                                    break;
                                }
                                if (cut_at_exit_) {
                                    const int out =
                                        locators_[static_cast<std::size_t>(p.cell)]->find(a.face, a.st, a.direction);
                                    if (out < 0) {
                                        book(&LampLedger::lost, a.weight);
                                        break;
                                    }
                                    const std::size_t g = static_cast<std::size_t>(
                                        scene_.numbering.out_global[static_cast<std::size_t>(p.cell)]
                                                                   [static_cast<std::size_t>(out)]);

                                    deposit(g, a.weight);
                                    book(&LampLedger::s_exits, a.weight);
                                    break;
                                }
                            }
                            if (tally_) {
                                // The rays-only walk: count the crossing, with its label: the
                                // same ray share as the stages that carry the light. After a
                                // field-law event in this visit, the part of the particle that is
                                // still the lamp end's is shared by the lamp end's share (its
                                // field part is the first exit, what S stands for) and the rest by
                                // the cell's own (the builder's beam); with none, the particle is
                                // RAY where the cell's unmixed light is rays, else as it was.
                                const int out =
                                    locators_[static_cast<std::size_t>(p.cell)]->find(a.face, a.st, a.direction);
                                const int g = out < 0 ? -1
                                                      : scene_.numbering.out_global[static_cast<std::size_t>(p.cell)]
                                                                                   [static_cast<std::size_t>(out)];
                                if (p.first == Packet::First::HOME_OUT && p.source == p.cell) {
                                    tally_->crossing(g, a.weight);
                                    p.first = Packet::First::NONE;
                                }
                                Real f = p.field_share, first = 0.0;
                                // The model's share of lines for light that entered this visit as field (r_f)
                                // and as the lamp's rays (r_r): after a field-law event the cell's own share and
                                // the lamp end's share; with none the cell passes it on whole (a chosen cell:
                                // field in -> rays out) or keeps it as it was (field stays field, rays stay rays).
                                Real r_f = 0.0, r_r = 1.0;
                                if (p.visit_mixed) {
                                    const int in_face = in_face_of(p);
                                    const Real rc = out >= 0 && cell_share_ ? cell_share_->at(p.cell, out, in_face)
                                                                            : ray_share(setting_, true, nullptr, 0.0);
                                    Real rl = 0.0;
                                    if (p.lamp_part > 0.0) {
                                        rl = g >= 0 && lamp_share_ ? lamp_share_->at(p.source, p.stage, g, in_face)
                                                                   : ray_share(setting_, true, nullptr, 0.0);
                                        p.stage += 1;
                                    }
                                    // The landing rule: the line goes on whole by the fine content of the
                                    // in-entry it lands on, f_land + (1 - f_land) r.
                                    const Real land = landing_ && g >= 0 && scene_.table.can_continue(g)
                                                          ? landing_fine(p.cell, a.face, a.st,
                                                                         c.placement.to_world(a.point), d, p.key)
                                                          : Real(0.0);
                                    rl = land + (1.0 - land) * rl;
                                    const Real rc_eff = land + (1.0 - land) * rc;
                                    first = (1.0 - rl) * p.lamp_part;
                                    f = first + (1.0 - rc_eff) * (1.0 - p.lamp_part);
                                    p.lamp_part *= rl;
                                    r_f = rc_eff;
                                    r_r = rl;
                                } else if (chosen_ && static_cast<std::size_t>(p.cell) < chosen_->size() &&
                                           (*chosen_)[static_cast<std::size_t>(p.cell)]) {
                                    f = 0.0;
                                    r_f = 1.0;
                                }
                                if (p.emit_field && !p.visit_mixed) {
                                    r_r = 0;
                                }
                                p.emit_field = false;
                                {
                                    // The four blocks of this visit (the weights it entered with, kept until the
                                    // exit; beta the visit's throughput): FF = beta (1 - r_f) w_F, FR = beta r_f w_F,
                                    // RF = beta (1 - r_r) w_R, RR = beta r_r w_R; the light that entered as lines
                                    // that came from field (wu) is booked as a total only.
                                    const Colour beta = channel_ratio(a.weight, p.enter_total);
                                    const Colour bf = beta * p.enter_wf, br = beta * p.enter_wrl,
                                                 bu = beta * p.enter_wu;
                                    const Colour b_ff = (1.0 - r_f) * bf, b_fr = r_f * bf;
                                    const Colour b_rf = (1.0 - r_r) * br, b_rr = r_r * br;
                                    if (g >= 0) {
                                        const std::size_t gk = static_cast<std::size_t>(g);
                                        tally_->ff[gk] = tally_->ff[gk] + b_ff;
                                        tally_->fr[gk] = tally_->fr[gk] + b_fr;
                                        tally_->rf[gk] = tally_->rf[gk] + b_rf;
                                        tally_->rr[gk] = tally_->rr[gk] + b_rr;
                                        tally_->unsplit[gk] = tally_->unsplit[gk] + bu;
                                    }
                                    p.wf = b_ff + b_rf;
                                    p.wrl = b_rr;
                                    p.wu = b_fr + bu;
                                }
                                if (g >= 0) {
                                    const std::size_t gi = static_cast<std::size_t>(g);
                                    std::vector<Colour>& flux = p.mixed ? tally_->after : tally_->before;
                                    flux[gi] = flux[gi] + a.weight;
                                    tally_->first[gi] = tally_->first[gi] + first * a.weight;
                                    tally_->field[gi] = tally_->field[gi] + f * a.weight;
                                    tally_->ray[gi] = tally_->ray[gi] + (1.0 - f) * a.weight;
                                }
                                p.held = false;
                                p.field_share = f;
                                p.visit_mixed = false;
                            } else if (exits_held) {
                                const int out =
                                    locators_[static_cast<std::size_t>(p.cell)]->find(a.face, a.st, a.direction);
                                if (out < 0) {
                                    book(&LampLedger::lost, a.weight);
                                    break;
                                }
                                const int g =
                                    scene_.numbering
                                        .out_global[static_cast<std::size_t>(p.cell)][static_cast<std::size_t>(out)];
                                if (records_) {
                                    // Stopped at the exit: the stage shares it.
                                    ExitRecord r;
                                    r.p = p;
                                    r.p.point = c.placement.to_world(a.point);
                                    r.p.direction = d;
                                    r.p.weight = a.weight;
                                    r.face = a.face;
                                    r.st = a.st;
                                    r.out_local = out;
                                    r.out = g;
                                    r.local_direction = a.direction;
                                    r.in_face = in_face_of(p);
                                    records_->push_back(std::move(r));
                                    break;
                                }
                                // With no stage to share it, the whole line is the field's (r = 0).

                                deposit(static_cast<std::size_t>(g), a.weight);
                                book(&LampLedger::s_exits, a.weight);
                                break;
                            } else {
                                // A ray leaves the cell: the crossing.
                                const int out =
                                    locators_[static_cast<std::size_t>(p.cell)]->find(a.face, a.st, a.direction);
                                if (out >= 0) {
                                    p.preceding = scene_.numbering.out_global[static_cast<std::size_t>(p.cell)]
                                                                             [static_cast<std::size_t>(out)];
                                    if (path)
                                        path->visits.push_back({p.preceding, -1, a.weight, p.history, false});
                                    cross(p.preceding, a.weight);
                                } else {
                                    p.preceding = -1;
                                }
                            }
                            p.weight = a.weight;
                            pass_to_next(p, c.placement.to_world(a.point), d, a.face, a.st, turns);
                            continue;
                        }
                        case Answer::Kind::EVENT: {
                            ledger_.events += 1;
                            const bool has_row = rows.calls > 0;
                            // The event is field and rays at once: the row keeps (1 - r), the
                            // field-law line goes on with r as a never-mixed line.
                            Real event_r = 0.0;
                            if (!tally_ && !home_visit && !p.mixed && has_row && c.rays.line &&
                                p.shared_events < counts_.event_depth) {
                                // By need: the arriving bundle's unevenness over the patch's bin and the
                                // receivers' spread, by ray_share as an exit's share (the table of the
                                // pilot pass, make_event_shares); the counts' constant is a forced
                                // value for comparison only.
                                event_r = counts_.event_share;
                                if (event_shares_ != nullptr || event_records_ != nullptr) {
                                    Vec2 event_st;
                                    const int piece = event_piece(p.cell, a.point, local_direction, &event_st);
                                    if (piece >= 0) {
                                        if (event_records_ != nullptr) {
                                            event_records_->push_back(
                                                {p.cell, piece,
                                                 event_bundle_ + p.shared_events * EVENT_BUNDLE_PER_DEPTH, event_st,
                                                 p.weight});
                                        }
                                        if (event_shares_ != nullptr) {
                                            event_r = event_shares_->at(p.cell, piece);
                                        }
                                    }
                                }
                            }
                            Colour event_taken{};
                            if (event_r > 0.0) {
                                event_taken = rows.give_back(event_r);
                                record_incidence(-event_r);
                                book(&LampLedger::event_given, event_taken);
                            }
                            bool event_line_made = false;
                            if (!tally_ && !home_visit) {
                                book(&LampLedger::s_rows, rows.sum);
                                if (!p.mixed && has_row) {
                                    land(p, rows.sum);
                                }
                            }
                            Colour carried{};
                            if (c.rays.line) {
                                // The ray lines (i < n) always; the field-law line (i = n)
                                // too when it is not stood for by a row (the tally's rows are
                                // not asked: its particle draws among every line).
                                const int last = home_visit
                                                     ? a.lines - 1
                                                     : (tally_ || !has_row || event_r > 0.0 ? a.lines : a.lines - 1);
                                std::vector<Packet>& lines = lines_;
                                lines.clear();
                                // The place in `lines` of the field-law line (-1: not among them).
                                int field_law = -1;
                                for (int i = 0; i <= last; ++i) {
                                    const std::uint64_t purpose = PURPOSE_LINE + 2 * i;
                                    const Vec2 u{keyed_uniform(counts_.stream, 0, answer_key, purpose),
                                                 keyed_uniform(counts_.stream, 0, answer_key, purpose + 1)};
                                    const LineDraw d =
                                        walk && walk->line ? walk->line(a.handle, i, u) : c.rays.line(a.handle, i, u);
                                    ledger_.line_draws += 1;
                                    if (!(largest(p.weight * d.weight) > 0.0)) {
                                        continue;
                                    }
                                    Packet child = p;
                                    // A line after an event has no footprint.
                                    child.beam_u = child.beam_v = child.beam_growth_u = child.beam_growth_v = Vec3{};
                                    child.at = Packet::At::LEAVE;
                                    child.point = c.placement.to_world(d.origin);
                                    const bool straight = i < a.lines && continues_straight(line, d.direction);
                                    child.history = PathHistory::CHANGED;  // retain the original crossing log
                                    child.turned |= !straight;
                                    child.direction =
                                        straight ? p.direction : c.placement.to_world_direction(d.direction);
                                    if (!straight && !p.mixed && !tally_ && (i < a.lines || event_r > 0)) {
                                        note_turn(&child, p.cell);
                                    }
                                    child.handle = a.handle;
                                    child.weight = p.weight * d.weight;
                                    child.events = p.events + 1;
                                    child.key = mix64(answer_key ^ (KEY_LINE * (i + 1)));
                                    if (i == a.lines && event_r > 0.0) {
                                        // The ray share of the event's field law: it goes on as a
                                        // line like the event's ray lines (not mixed, not held), and
                                        // carries EXACTLY the weight the rows gave back.
                                        child.weight = event_taken;
                                        child.shared_events = p.shared_events + 1;
                                        event_line_made = true;
                                    } else if (i == a.lines) {
                                        field_law = static_cast<int>(lines.size());
                                    }
                                    lines.push_back(std::move(child));
                                }
                                if (event_r > 0.0 && !event_line_made) {
                                    // The event's field-law line was not drawn (no weight): what the rows
                                    // gave back stays the field's, counted, never lost.
                                    rows.restore(event_r);
                                    record_incidence(event_r);
                                    book(&LampLedger::event_restored, event_taken);
                                    book(&LampLedger::s_rows, event_taken);
                                    // The restored weight is the field's after all: it lands where the
                                    // rest of the row did (the landing was booked before the restore).
                                    if (!p.mixed) {
                                        land(p, event_taken);
                                    }
                                }
                                // The lines of an event (6.5): a particle of the tally, and a
                                // line that was not the heaviest of an event of its chain, takes
                                // ONE of them, drawn in proportion to their weights (the largest
                                // channel) and carrying their sum; any other line goes on by all
                                // of them, the heaviest as itself and the others as lines that
                                // take one.
                                if (lines.size() > 1) {
                                    if (tally_ || p.one_line) {
                                        Real total = 0.0;
                                        for (const Packet& l : lines) {
                                            total += largest(l.weight);
                                        }
                                        Real u = total * keyed_uniform(counts_.stream, 0, answer_key, PURPOSE_ONE_LINE);
                                        std::size_t k = 0;
                                        for (; k + 1 < lines.size(); ++k) {
                                            if (u < largest(lines[k].weight)) {
                                                break;
                                            }
                                            u -= largest(lines[k].weight);
                                        }
                                        Packet one = std::move(lines[k]);
                                        one.weight = (total / largest(one.weight)) * one.weight;
                                        field_law = field_law == static_cast<int>(k) ? 0 : -1;
                                        lines.clear();
                                        lines.push_back(std::move(one));
                                        ledger_.drawn += 1;
                                    } else {
                                        std::size_t heaviest = 0;
                                        for (std::size_t k = 1; k < lines.size(); ++k) {
                                            if (largest(lines[k].weight) > largest(lines[heaviest].weight)) {
                                                heaviest = k;
                                            }
                                        }
                                        for (std::size_t k = 0; k < lines.size(); ++k) {
                                            lines[k].one_line = k != heaviest;
                                        }
                                    }
                                }
                                for (std::size_t k = 0; k < lines.size(); ++k) {
                                    Packet& child = lines[k];
                                    if (static_cast<int>(k) == field_law) {
                                        // The light enters the field here: the line is
                                        // mixed and stays in this cell.
                                        if (!p.mixed && !tally_) {
                                            land(p, child.weight);
                                        }
                                        child.mixed = true;
                                        child.visit_mixed = true;
                                        child.held = tally_ ? (!p.mixed || p.held) : true;
                                    }
                                    carried = carried + child.weight;
                                    if (home_visit && home_rays_) {
                                        home_rays_->push_back(child);
                                    } else {
                                        stack.push_back(child);
                                    }
                                }
                            }
                            if (home_visit) {
                                // What took a field-law line in the cell it entered (or was
                                // absorbed there) is the MIXED block's, not carried.
                                dropped_ = dropped_ + (p.weight - carried);
                            } else {
                                book(&LampLedger::absorbed, (p.weight - (tally_ ? Colour{} : rows.sum) - carried));
                            }
                            break;
                        }
                    }
                    break;
                }
            }
        }

        void Follower::merge_into(LampSide* out, SequenceMap* sequences, Colour* landed) {
            for (const std::size_t t : touched_) {
                if (t < unknowns_) {
                    out->S[t] = out->S[t] + buffer_[t];
                } else if (t < 2 * unknowns_) {
                    out->laid_in[t - unknowns_] = out->laid_in[t - unknowns_] + buffer_[t];
                } else if (t < 3 * unknowns_) {
                    out->crossings[t - 2 * unknowns_] = out->crossings[t - 2 * unknowns_] + buffer_[t];
                } else {
                    out->incident[t - 3 * unknowns_] = out->incident[t - 3 * unknowns_] + buffer_[t];
                }
                buffer_[t] = Colour{};
                marked_[t] = 0;
            }
            touched_.clear();
            for (auto [j, w] : after)
                out->after_first.at(j) = out->after_first.at(j) + w;
            after.clear();
            out->ledger.add(ledger_);
            ledger_ = LampLedger{};
            for (const auto& [sequence, entries] : sequences_) {
                for (const auto& [entry, power] : entries) {
                    Colour& slot = (*sequences)[sequence][entry];
                    slot = slot + power;
                }
            }
            sequences_.clear();
            *landed = *landed + landed_;
            landed_ = Colour{};
        }

    }  // namespace lamp_detail
}  // namespace bolt
