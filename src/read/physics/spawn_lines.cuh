// The lines an event of the layout lets go on, made in three parts (docs/design.md, the spawn of the layout): the lamps' connections of its lobes and the lines (a mirror's or a glass's
// branches, the straight pass of a partly covered surface, a rough law's branch lobes, the line of a narrow lobe's lattice) given to a sink (the pool of paths, or the stack of a thread of
// the walk of the last lines).
//   1. an event (spawn_event_part): its surface and law, the connections to the lamps no line reaches, the branches, and the slot of its lattice (which lobe, which line of its lattice,
//      the factor), written to a record with what parts 2 and 3 need of the event;
//   2. a draw (lattice_draw): the `per` draws of the slot's lobe lattice, the raw weights summed over them (LaneSum) and the draw the slot is kept;
//   3. a line (spawn_line_part): the share against the lamps' proposal (its floor, source_floor a source) and its requests, and the child.
// The steps run each part in a kernel of its own, a thread an event, a draw, a line (src/stages/spawn.cu); the walk of the last lines runs the three in turn in one thread (spawn_solo).
// An event's lattice goes on as `count` slots (SpawnPlan): the one line it picked (a line that goes on after a lattice was spent, or lobes = 1), the one line of each of `lobes` groups (the
// key lobes: the lattice stratified, a group's line carrying the group's size), or all its lines. The slots of one lobe's lattice are the lines of one record (the lattice is drawn
// once for them), an event has at most one record a narrow lobe. Device only.
#pragma once
#include "src/read/physics/connect.cuh"
#include "src/read/physics/lobe_mask.cuh"
#include "src/read/physics/lobes.cuh"
#include "src/read/physics/prepared.cuh"
#include "src/read/physics/spawn.cuh"
#include "src/read/physics/team.cuh"

namespace bcu {

    // The lanes whose sums the raw weights of a lattice's draws were added over (the draw t went to lane t % 32 and the lanes were added as a butterfly): the order of that sum.
    constexpr int SUM_LANES = 32;

    // What parts 2 and 3 of an event's spawn need of it, once for the event: the surface, the law (unless the directional read prepared it at the event's slot), the slot, and what
    // parts 2 and 1b make (the lattice's raw weights, the draw the slot is, the proposal's floor).
    struct SpawnRecord {
        MetSurface m;
        RoughPrepared law;  // (made here only where `prepared` is 0)
        LobeDraw kept;      // part 2: the draw the slot is
        float3 raw;         // part 2: the raw weights of the lobe's lattice, added
        float2 shift;
        float factor;       // the factor and the number j of the first of the record's slots (the draw `kept` is that one's)
        unsigned floor_bits;  // the least of the sources' bounds, as the bits of a positive float (INFINITY: none yet); part 1b
        int q, prepared, line, nb, j, side, per, connectable, unproved;
        int lobe, in_lattice, count, mode;  // the record's lobe (its place among the event's narrow lobes), the event's lattice and its plan (SpawnPlan)
    };

    // How an event's lattice goes on (part 1): the lines of its narrow lobes' lattices, `in_lattice` of them (the lobes' order, `per` each), as `count` slots.
    enum PlanMode : int { PLAN_ALL = 0, PLAN_GROUPS = 1, PLAN_ONE = 2 };
    struct SpawnPlan {
        int nb, side, per, in_lattice, narrow, count, mode;
        float2 shift;
    };

    // The slot `s` of the plan: the number j of the line of the lattice it is and the factor it carries (reader.cpp, the lines that go on of an event): a line that goes on after a lattice
    // was spent is one pick of the lattice (its factor the lattice's size), the stratified lattice one line of each of `count` groups (the group's size), the others every line (1).
    __device__ inline void plan_slot(const SceneView& scene, const Spawning& sp, const SpawnPlan& plan, int s, int* j, float* factor) {
        const int q = sp.q;
        (void)scene;
        if (plan.mode == PLAN_ONE) {
            const float u = keyed_uniform(sp.lines.stream[q], line_sample(sp.lines, q), sp.ev.key[q], PURPOSE_LATTICE_PICK);
            *j = min(plan.in_lattice - 1, static_cast<int>(u * static_cast<float>(plan.in_lattice)));
            *factor = static_cast<float>(plan.in_lattice);
        } else if (plan.mode == PLAN_GROUPS) {
            const long long groups = plan.count, n = plan.in_lattice;
            const long long begin = s * n / groups, size = (s + 1) * n / groups - begin;
            *j = static_cast<int>(begin + static_cast<long long>(mix64(sp.ev.key[q] ^ mix64(KEY_LATTICE + static_cast<std::uint64_t>(s))) % static_cast<std::uint64_t>(size)));
            *factor = static_cast<float>(size);
        } else {
            *j = s;
            *factor = 1.0f;
        }
    }

    // How many of the plan's slots are lobe `lobe`'s lattice's, and the first of them.
    __device__ inline int lobe_slots(const SceneView& scene, const Spawning& sp, const SpawnPlan& plan, int lobe, int* first_j, float* first_factor) {
        int n = 0;
        for (int s = 0; s < plan.count; ++s) {
            int j;
            float factor;
            plan_slot(scene, sp, plan, s, &j, &factor);
            if (j / plan.per == lobe) {
                if (n++ == 0) {
                    *first_j = j;
                    *first_factor = factor;
                }
            }
        }
        return n;
    }

    // The line of the lobe `lobe` among the event's narrow lobes, in the order of their lines.
    __device__ inline int narrow_line(const MetSurface& m, int mask, int lobe) {
        for (int k = 0, seen = 0, i = density_line(m, mask, 0); i >= 0; i = density_line(m, mask, ++k)) {
            if (line_narrow(mask, i) && seen++ == lobe) {
                return i;
            }
        }
        return -1;
    }

    // A request for the lamps' connection of a line: the segment from the event to `target` of the source cell, and what its transmittance is to be
    // multiplied by before it joins the event's line.
    __device__ inline void put_request(const Spawning& sp, float3 target, float3 contribution) {
        const int at = atomicAdd(sp.split.count, 1);
        if (at >= sp.split.capacity) {
            return;
        }
        sp.split.segments.start[at] = make_float4(sp.world.x, sp.world.y, sp.world.z, 0.0f);
        sp.split.segments.target[at] = make_float4(target.x, target.y, target.z, 0.0f);
        sp.split.contribution[at] = make_float4(contribution.x, contribution.y, contribution.z, 0.0f);
        sp.split.line[at] = sp.q;
    }

    // The lamps no line reaches (Connector::discrete_slots): at every event the narrow lobes' whole response toward each delta source of the empty
    // space (a point, a spot, a sun with no disc), the slots of a lobe's lattice adding up to the lobe; one request a source.
    __device__ inline void discrete_slots(const SceneView& scene, const Spawning& sp, const MetSurface& m, const RoughPrepared& law, int mask) {
        const auto connected_lobe = [&](int i) { return line_narrow(mask, i) && line_connectable(scene, m, i); };
        bool any = false;
        for (int k = 0, i = density_line(m, mask, 0); i >= 0 && !any; i = density_line(m, mask, ++k)) {
            any = connected_lobe(i);
        }
        if (!any) {
            return;
        }
        const float4 pw = sp.lines.weight[sp.q];
        const float share = sp.lines.share[sp.q];
        for (int k = 0; k < scene.connector_count; ++k) {
            const int source = scene.connector_sources[k];
            if (source != scene.empty_cell) {
                continue;
            }
            const float2 u = make2(keyed_uniform(sp.lines.stream[sp.q], line_sample(sp.lines, sp.q), sp.ev.key[sp.q], PURPOSE_POINTS + 2 * k),
                                   keyed_uniform(sp.lines.stream[sp.q], line_sample(sp.lines, sp.q), sp.ev.key[sp.q], PURPOSE_POINTS + 2 * k + 1));
            const Toward t = empty_discrete_toward(scene, sp.world, u);
            if (!t.ok || !(t.density > 0.0f) || !(largest(t.radiance) > 0.0f)) {
                continue;
            }
            const float3 d = t.point - sp.world;
            if (!(dot(d, d) > 0.0f)) {
                continue;
            }
            const float3 w = normalize(to_local(sp.placement, t.point) - make3(sp.ev.point[sp.q].x, sp.ev.point[sp.q].y, sp.ev.point[sp.q].z));
            float3 sum = make3(0.0f, 0.0f, 0.0f);
            for (int j = 0, i = density_line(m, mask, 0); i >= 0; i = density_line(m, mask, ++j)) {
                if (connected_lobe(i)) {
                    sum = sum + line_kernel(scene, m, law, i, w).value;
                }
            }
            if (!(largest(sum) > 0.0f)) {
                continue;
            }
            const float scale = share / t.density;
            put_request(sp, t.point,
                        make3(scale * pw.x * sum.x * t.radiance.x, scale * pw.y * sum.y * t.radiance.y, scale * pw.z * sum.z * t.radiance.z));
        }
    }

    // The key of the lattices' shift (formula_cell.cpp flight_key): the line's key with its start and direction in the cell.
    BCU_FN std::uint64_t flight_key(std::uint64_t line_key, float3 origin, float3 direction) {
        std::uint64_t h = mix64(line_key);
        const float r[6] = {origin.x, origin.y, origin.z, direction.x, direction.y, direction.z};
        for (int i = 0; i < 6; ++i) {
            h = mix64(h ^ float_bits(r[i]));
        }
        return h;
    }

    // Part 1, an event: the lamps' connections it owes whatever the walk's cuts (they are the event's, not a child's), then, unless the cuts end its lines, the lobes that are branches
    // (children, the lobes too narrow to have a density at the middle of their lattice) and the slot of its lattice. False: no slot (the lattice has no draws, or the lines are cut).
    template <class Sink>
    __device__ bool spawn_event_part(const SceneView& scene, const Spawning& sp, const SharpEvent& e, const RoughPrepared& law, int mask, const Sink& sink, SpawnPlan* plan) {
        const MetSurface& m = e.m;
        const int q = sp.q, cell = sp.cell;
        discrete_slots(scene, sp, m, law, mask);
        if (!(sp.events_after < scene.max_events && sp.ev.steps[q] < scene.max_steps_option)) {
            return false;
        }
        const int nb = branch_count(m, mask);
        for (int branch = 0; branch < nb; ++branch) {
            int line = -1;
            for (int i = 0, rank = 0; i < m.layout.n; ++i) {
                if (line_is_branch_of(m, mask, i) && rank++ == branch) {
                    line = i;
                    break;
                }
            }
            if (line_has_density(m, line)) {
                // A lobe too narrow to have a density: its one direction, its weight at the middle of the lattice.
                const LobeDraw d = lobe_draw(scene, m, law, line, make2(0.5f, 0.5f));
                push_child_to(sink, scene, sp, branch, nb > 1, false, false, 1.0f, d.direction, lobe_line_weight(scene, m, line, d));
            } else {
                Child c;
                if (branch_child(scene, sp, e, line, branch, nb, &c)) {
                    sink.put(sp, c);
                }
            }
        }
        const int lobes_narrow = narrow_lobes(m, mask);
        const int side = scene.cell_counts[6 * cell + 2], per = side * side;
        const int in_lattice = lobes_narrow * per;
        if (in_lattice == 0) {
            return false;
        }
        const float3 local = make3(sp.ev.point[q].x, sp.ev.point[q].y, sp.ev.point[q].z);
        const float3 direction = to_local_direction(sp.placement, sp.along);
        const std::uint64_t shift_key = flight_key(sp.ev.key[q], local, direction);
        plan->shift = make2(keyed_uniform(shift_key, 0, 0, PURPOSE_LATTICE_U), keyed_uniform(shift_key, 0, 0, PURPOSE_LATTICE_V));
        const bool spent = (sp.flags & (PF_LATTICE_SPENT | PF_RAY_ONLY)) != 0;  // a ray-only line draws one line of a lobe's lattice at every event
        plan->nb = nb;
        plan->side = side;
        plan->per = per;
        plan->in_lattice = in_lattice;
        plan->narrow = lobes_narrow;
        if (spent) {
            plan->mode = PLAN_ONE;
            plan->count = 1;
        } else if (scene.lobes > 0 && in_lattice > scene.lobes) {
            plan->mode = PLAN_GROUPS;  // (the key `lobes`: one line of each of `lobes` groups of the lattice)
            plan->count = scene.lobes;
        } else {
            plan->mode = PLAN_ALL;
            plan->count = in_lattice;
        }
        return true;
    }

    // The record of the event's lobe `lobe` (part 1's end), for parts 1b, 2 and 3: `j` and `factor` its first slot's. Where the event has no slot of the lobe: false.
    __device__ inline bool fill_record(const SceneView& scene, const Spawning& sp, SpawnRecord* r, const SharpEvent& e, const SpawnPlan& plan, int mask, int lobe, int q, int prepared) {
        int j = 0;
        float factor = 1.0f;
        if (lobe_slots(scene, sp, plan, lobe, &j, &factor) == 0) {
            return false;
        }
        const int line = narrow_line(e.m, mask, lobe);
        r->m = e.m;
        r->q = q;
        r->prepared = prepared;
        r->line = line;
        r->nb = plan.nb;
        r->j = j;
        r->side = plan.side;
        r->per = plan.per;
        r->connectable = scene.surface_count > 0 && line_connectable(scene, e.m, line) ? 1 : 0;
        r->factor = factor;
        r->shift = plan.shift;
        r->floor_bits = 0x7f800000u;  // INFINITY
        r->unproved = 0;
        r->lobe = lobe;
        r->in_lattice = plan.in_lattice;
        r->count = plan.count;
        r->mode = plan.mode;
        return true;
    }

    // Part 1b, a source of the proposal: the least density with which the source proposes a point seen from the event (reader.cpp split_surface's proposal_floor is the least of these
    // over the surface sources), 0 where none is proved. `value`, `node`: the search's heap (DENSITY_HEAP entries each).
    __device__ inline float source_floor(const SceneView& scene, int k, float3 world, float* value, int* node) {
        const int s = scene.surface_sources[k];
        return emitter_density_lower(scene, s, to_local(load_placement(scene, s), world), value, node);
    }

    // The same by a group of G lanes (every lane of the warp calls it; `valid` false: the lane's group makes no search): the search of emitter_density_lower with its frontier held across the lanes.
    template <int G>
    __device__ inline float source_floor_group(const SceneView& scene, int k, float3 world, bool valid) {
        const int s = valid ? scene.surface_sources[k] : 0;
        return emitter_density_lower_group<G>(scene, s, valid ? to_local(load_placement(scene, s), world) : world, valid);
    }

    // The floor the sources' bounds give, from the least bound and whether every source had one (a bound is useless unless it is positive and finite).
    __device__ inline float floor_of(const SceneView& scene, unsigned least_bits, int unproved) {
        const float least = __uint_as_float(least_bits);
        return unproved == 0 && scene.surface_count > 0 && least > 0.0f ? least : 0.0f;
    }

    // Takes a source's bound into the least and the proof.
    __device__ inline void take_bound(float b, unsigned* least_bits, int* unproved) {
        if (!(b > 0.0f) || !isfinite(b)) {
            *unproved = 1;
        } else {
            *least_bits = min(*least_bits, __float_as_uint(b));
        }
    }

    // Part 2, a draw: the draw `t` of the slot's lobe lattice (the numbers of the lattice shifted by the event's key) and its raw weight.
    __device__ inline LobeDraw lattice_draw(const SceneView& scene, const MetSurface& m, const RoughPrepared& law, int line, int t, int side, float2 shift, float3* raw) {
        const LobeDraw d = lobe_draw(scene, m, law, line, lattice_numbers(t, side, shift));
        *raw = lobe_raw_weight(scene, m, line, d);
        return d;
    }

    // The raw weights of a lattice's draws added: the draw t is added to lane t % SUM_LANES (in the order of t), then the lanes as a butterfly (the warp's sum of the first form of
    // the spawn; the CPU's order does not decide it). The draw kernel adds the lanes with shuffles (a group of the lattice's lanes in a warp); a thread alone takes them in the order
    // of the butterfly's tree, which is the lanes' bits reversed (0, 16, 8, 24, 4, ...), each added to its partner as soon as both are there (a stack of the tree's levels).
    struct LaneSum {
        float3 level[6];
        int count;
        __device__ inline void start() { count = 0; }
        __device__ inline void push(float3 x) {
            int l = 0;
            for (int k = count++; (k >> l) & 1; ++l) {
                x = level[l] + x;
            }
            level[l] = x;
        }
        __device__ inline float3 total() const { return level[5]; }
    };
    BCU_FN int lane_of_leaf(int k) {  // the k-th lane in the butterfly's tree order: the 5 bits of k reversed
        return ((k & 1) << 4) | ((k & 2) << 2) | (k & 4) | ((k & 8) >> 2) | ((k & 16) >> 4);
    }

    // The slot's share against the lamps' proposal (reader.cpp split_surface): the line keeps the share of the emission it meets that the lobe's density has against the
    // proposal (the child's hit share, returned), and the lamps' connection takes the rest, one connection a surface source, with the slot's value (the lobe's over the slots of
    // the lattice). `factor`: the selection's.
    __device__ inline float split_slot(const SceneView& scene, const Spawning& sp, const MetSurface& m, const RoughPrepared& law, int line, float factor, int per, std::uint64_t key,
                                       float3 direction, float floor) {
        const LobeKernel own = line_kernel(scene, m, law, line, direction);
        const auto lamp_share = [&](float density) { return (density >= 0.0f && isfinite(density)) ? 1.0f / (1.0f + density / floor) : 0.0f; };
        const float pdf = own.density;
        const float hit = (pdf >= 0.0f && pdf < floor) ? (pdf / floor) / (1.0f + pdf / floor) : 1.0f - lamp_share(pdf);
        const float4 pw = sp.lines.weight[sp.q];
        const float share = sp.lines.share[sp.q];
        const int gs = scene.g_surface;
        for (int k = 0; k < scene.surface_count; ++k) {
            const int s = scene.surface_sources[k];
            const Placement S = load_placement(scene, s);
            const std::uint64_t seed = mix64(key ^ mix64(static_cast<std::uint64_t>(s)));
            const float2 u = make2(keyed_uniform(sp.lines.stream[sp.q], line_sample(sp.lines, sp.q), seed, PURPOSE_POINTS),
                                   keyed_uniform(sp.lines.stream[sp.q], line_sample(sp.lines, sp.q), seed, PURPOSE_POINTS + 1));
            // gs x gs points a surface source (the key gs): the keyed draw itself is the first, the others a lattice shifted by it on the torus, each point uniform, the mean unbiased.
            for (int point = 0; point < gs * gs; ++point) {
                const Toward t = emitter_toward(scene, s, to_local(S, sp.world), lattice_point(point, u));
                if (!t.ok || !(t.density > 0.0f) || !(largest(t.radiance) > 0.0f)) {
                    continue;
                }
                const float3 target = to_world(S, t.point);
                const float3 d = target - sp.world;
                if (!(dot(d, d) > 0.0f)) {
                    continue;
                }
                const float3 w = normalize(to_local(sp.placement, target) - make3(sp.ev.point[sp.q].x, sp.ev.point[sp.q].y, sp.ev.point[sp.q].z));
                const LobeKernel kv = line_kernel(scene, m, law, line, w);
                if (!(largest(kv.value) > 0.0f)) {
                    continue;
                }
                const float scale = share * factor * lamp_share(kv.density) / (t.density * static_cast<float>(per) * static_cast<float>(gs * gs));
                put_request(sp, target,
                            make3(scale * pw.x * kv.value.x * t.radiance.x, scale * pw.y * kv.value.y * t.radiance.y, scale * pw.z * kv.value.z * t.radiance.z));
            }
        }
        return hit;
    }

    // Part 3, a line: the record's slots' children (each draw scaled by the lobe's budget over the lattice's raw weights) with their shares against the lamps' proposal and the requests of
    // the lamps' connection, given to the sink. `floor`: the proposal's floor (0: none).
    template <class Sink>
    __device__ void spawn_line_part(const SceneView& scene, const Spawning& sp, const SpawnRecord& r, const RoughPrepared& law, float floor, const Sink& sink) {
        const float3 scale = budget_scale(lobe_budget(scene, r.m, r.line), r.raw);
        SpawnPlan plan;
        plan.in_lattice = r.in_lattice;
        plan.count = r.count;
        plan.mode = r.mode;
        plan.per = r.per;
        for (int s = 0; s < r.count; ++s) {
            int j;
            float factor;
            plan_slot(scene, sp, plan, s, &j, &factor);
            if (j / r.per != r.lobe) {
                continue;
            }
            LobeDraw d = r.kept;
            if (j != r.j) {
                float3 unused;
                d = lattice_draw(scene, r.m, law, r.line, j % r.per, r.side, r.shift, &unused);
            }
            float hit = -1.0f;
            if (floor > 0.0f && r.connectable != 0) {
                const std::uint64_t key = mix64(sp.ev.key[sp.q] ^ (KEY_LINE * static_cast<std::uint64_t>(r.nb + j + 1)));
                hit = split_slot(scene, sp, r.m, law, r.line, factor, r.per, key, d.direction, floor);
            }
            push_child_to(sink, scene, sp, r.nb + j, false, false, true, factor, d.direction, mul3(lobe_line_weight(scene, r.m, r.line, d), scale), hit);
        }
    }

    // The state of the event in a thread that makes all of its lines alone (the walk of the last lines): its surface, the prepared law and the lobes' mask.
    struct SpawnState {
        SharpEvent e;
        RoughPrepared law;
        int mask;
    };

    // The lines of the event by one thread: the three parts in turn (the draws one after the other, the floor over the sources one after the other), a record a lobe that has a slot.
    template <class Sink>
    __device__ void spawn_solo(const SceneView& scene, const Spawning& sp, const SpawnState& w, const Sink& sink) {
        SpawnPlan plan;
        if (!spawn_event_part(scene, sp, w.e, w.law, w.mask, sink, &plan)) {
            return;
        }
        bool floored = false;
        float floor = 0.0f;
        for (int lobe = 0; lobe < plan.narrow; ++lobe) {
            SpawnRecord r;
            if (!fill_record(scene, sp, &r, w.e, plan, w.mask, lobe, sp.q, 0)) {
                continue;
            }
            if (r.connectable != 0 && !floored) {
                floored = true;
                float value[DENSITY_HEAP];
                int node[DENSITY_HEAP];
                unsigned least = 0x7f800000u;
                int unproved = 0;
                for (int k = 0; k < scene.surface_count; ++k) {
                    take_bound(source_floor(scene, k, sp.world, value, node), &least, &unproved);
                }
                floor = floor_of(scene, least, unproved);
            }
            LaneSum sum;
            sum.start();
            for (int k = 0; k < SUM_LANES; ++k) {
                float3 acc = make3(0.0f, 0.0f, 0.0f);
                for (int t = lane_of_leaf(k); t < r.per; t += SUM_LANES) {
                    float3 raw;
                    const LobeDraw d = lattice_draw(scene, w.e.m, w.law, r.line, t, r.side, r.shift, &raw);
                    acc = acc + raw;
                    if (t == r.j % r.per) {
                        r.kept = d;
                    }
                }
                sum.push(acc);
            }
            r.raw = sum.total();
            spawn_line_part(scene, sp, r, w.law, r.connectable != 0 ? floor : 0.0f, sink);
        }
    }

}  // namespace bcu
