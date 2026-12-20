// The shell control of the Ray reader (reader.cpp shell_stop; docs/implementation.md "Shell control on split samples"), decided by the geometry of the line's first crossing: a lattice
// line of a camera event that leaves its cell by a face (the trace's hit lies in another cell, or nowhere) looks up the solved light that would come along it beyond the face -- the incoming
// entry of its own cell at the exit face, or, where that is missing or too variable, the outgoing entry of the next region at its entry face -- and with the probability 1 - p ends there with
// that light (the pixel gets it), else goes on with its share over p and the control term added. The decision is made once, right after the line's first trace; the line's later
// answers and the cells between are not visited. In the steps the walk only lists the candidate lines and the rule is a kernel of its own after the launch (src/stages/shell.cu); the walk of
// the last lines decides in its thread. Compiles for the host and the device; no trace call is made here.
#pragma once
#include "src/read/physics/cell.cuh"
#include "src/read/physics/hit_event.cuh"
#include "src/read/physics/locate.cuh"
#include "src/read/physics/team.cuh"

namespace bcu {

    constexpr std::uint64_t SHELL_DRAW = 0x84dbaac326a905bfULL;

    BCU_FN float shell_largest(float3 c) { return fmaxf(c.x, fmaxf(c.y, c.z)); }

    // The control at one entry (reader.cpp shell_stop): `cell` the cell whose entry is looked up, `face` and `st` the face and the point on it, `w` the direction in the cell's frame pointing out of
    // the cell through the face where the entry is an out-entry and into it where it is an in-entry (the line's, or its reverse). 0: the control is not valid here (the line goes on, the other
    // entry may be tried); 1: the line goes on with the control's term; 2: the line ends and the pixel has the control's light.
    __device__ inline int shell_entry(const SceneView& s, const Lines& lines, int line, std::uint64_t key, int cell, int face, float2 st, float3 w, bool incoming, float3 weight, float share) {
        int* const stat = lines.shell_stats + (incoming ? SS_IN_LOCATE : SS_OUT_LOCATE);
        atomicAdd(stat, 1);
        // The entry the locator names, as the CPU's EntryLocator::find gives it: the first entry of the piece's group and the direction's square (not the row items' reference of it).
        bool leaves = false;
        int square = 0;
        const int found = locate_entry_piece(SoloTeam{}, s, cell, face, st, w, s.entry_settle, &leaves, &square);
        if (found < 0 || leaves == incoming) {
            return 0;
        }
        const int group = (incoming ? s.entry_in_group_first[cell] : s.entry_out_group_first[cell]) + found;
        const int piece = (incoming ? s.entry_in_group : s.entry_out_group)[2 * group] + square;
        const int first = incoming ? s.num_in_global_first[cell] : s.num_out_global_first[cell];
        const int count = (incoming ? s.num_in_global_first[cell + 1] : s.num_out_global_first[cell + 1]) - first;
        if (piece < 0 || piece >= count) {
            return 0;
        }
        const int index = (incoming ? s.num_in_global : s.num_out_global)[first + piece];
        atomicAdd(stat + 1, 1);
        const float measure = incoming ? s.entry_in_measure[s.entry_in_measure_first[cell] + piece] : s.entry_out_measure[s.entry_out_measure_first[cell] + piece];
        const float* field = (incoming ? s.sol_xu : s.sol_u) + 3 * static_cast<std::size_t>(index);
        const float* dp = s.sol_d_pos + 3 * static_cast<std::size_t>(index);
        const float* dd = s.sol_d_dir + 3 * static_cast<std::size_t>(index);
        const float3 b = make3(weight.x * field[0] / measure, weight.y * field[1] / measure, weight.z * field[2] / measure);
        const float light = shell_largest(b);
        const float variation = shell_largest(make3(weight.x * (dp[0] + dd[0]), weight.y * (dp[1] + dd[1]), weight.z * (dp[2] + dd[2])));
        if (!(light > 0.0f && variation >= 0.0f && 2.0f * variation < light)) {
            return 0;
        }
        const float probability = fmaxf(1.0f / static_cast<float>(s.shell), 2.0f * variation / light);
        const float3 base = make3(share * b.x, share * b.y, share * b.z);
        atomicAdd(stat + 2, 1);
        float4 extra = lines.extra[line];
        if (keyed_uniform(lines.stream[line], line_sample(lines, line), key, SHELL_DRAW) >= probability) {
            atomicAdd(stat + 3, 1);
            lines.extra[line] = make_float4(extra.x + base.x, extra.y + base.y, extra.z + base.z, extra.w);
            return 2;
        }
        const float f = 1.0f - 1.0f / probability;
        lines.extra[line] = make_float4(extra.x + f * base.x, extra.y + f * base.y, extra.z + f * base.z, extra.w);
        lines.share[line] = share / probability;
        return 1;
    }

    // Whether the line `line`, after its first trace (its event written), may take the rule: a connected reader's lattice line that has budget, whose start cell is a formula cell that passes a line
    // unchanged and whose closest piece lies in another cell (or there is none), so that it leaves its cell by a face. Cheap: no geometry beyond the event's cell.
    __device__ inline bool shell_candidate(const SceneView& s, const Lines& lines, const Events& ev, int line) {
        const int flags = lines.flags[line];
        const int kind = ev.kind[line];
        const float4 w4 = lines.weight[line];
        const int start = lines.start_cell[line];
        // (a cut line, a line that is not a connected reader's lattice line, a solution with no offsets, a budget used up: no control)
        if ((flags & PF_CONNECTED) == 0 || (flags & (PF_RAY_ONLY | PF_SLOTS_ONLY)) != 0 || s.shell_data == 0 || start < 0 || (kind != KIND_EVENT && kind != KIND_ENDED && kind != KIND_EMPTY_SPACE) ||
            lines.steps[line] + 1 >= s.max_steps_option || lines.events[line] >= s.max_events || !(shell_largest(make3(w4.x, w4.y, w4.z)) > s.walk_cut_weight)) {
            return false;
        }
        // The start cell answers PASS only where it is a formula cell that passes a line unchanged and the closest piece lies in another cell (or there is none).
        return s.cell_i[8 * start] == 1 && (s.cell_flags[start] & (1u << 7)) != 0 && ev.cell[line] != start;
    }

    // The rule for a candidate line (see the head of the file): the exit face, the incoming entry, else the next region and its outgoing entry. The line's own flag is cleared: it is decided once.
    __device__ inline void shell_decide(const SceneView& s, const Lines& lines, const Events& ev, int line) {
        lines.flags[line] = lines.flags[line] & ~PF_SHELL;
        const int start = lines.start_cell[line];
        const float4 o4 = lines.origin[line], d4 = lines.direction[line], w4 = lines.weight[line];
        const float3 origin = make3(o4.x, o4.y, o4.z), dir = make3(d4.x, d4.y, d4.z), weight = make3(w4.x, w4.y, w4.z);
        float t_exit = 0.0f;
        int face = -1;
        if (!region_leave(s, start, origin, dir, &t_exit, &face)) {
            return;
        }
        const std::uint64_t key = ev.key[line];
        const float share = lines.share[line];
        const Placement here = load_placement(s, start);
        const float3 exit = origin + t_exit * dir;
        const float2 st = face_coords(load_face(s, start, face), to_local(here, exit));
        // (the face of the world faces and of the cell's own faces are the same list)
        int answer = shell_entry(s, lines, line, key, start, face, st, -1.0f * to_local_direction(here, dir), true, weight, share);
        if (answer == 0) {
            int next = -1, next_face = -1;
            float distance = 0.0f;
            if (first_region(s, exit, dir, start, key, &next, &next_face, &distance) && s.source_i[6 * next] == 0 && s.cell_i[8 * next + 7] != 0) {
                const Placement there = load_placement(s, next);
                const float3 entry = exit + distance * dir;
                const float2 est = face_coords(load_face(s, next, next_face), to_local(there, entry));
                answer = shell_entry(s, lines, line, key, next, next_face, est, -1.0f * to_local_direction(there, dir), false, weight, share);
            }
        }
        if (answer == 2) {
            ev.kind[line] = KIND_SHELL;
        }
    }

    // The rule inside the walk of the last lines (the thread decides at the line's first trace): candidate and decision in one.
    __device__ inline void shell_rule(const SceneView& s, const Lines& lines, const Events& ev, int line) {
        if (shell_candidate(s, lines, ev, line)) {
            shell_decide(s, lines, ev, line);
        } else {
            lines.flags[line] = lines.flags[line] & ~PF_SHELL;
        }
    }

}  // namespace bcu
