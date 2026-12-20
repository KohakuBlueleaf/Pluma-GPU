# The read on the GPU

## 1. What it does

Input: one solved frame of the CPU program, written to a file. Output: the picture of a camera by one of the readers
Field, Ray and Flight (Hybrid later), at any `g` and `reps`. The specification is `reference/docs/implementation.md`
(6, "Four observations of one solution", and 7) and the CPU source; where the two differ the source's result is the
answer, and the difference is reported.

Scope of the first version: the defaults of `read_scene` (`push=1 gather=split lobes=1 leaves=0 dform=ramp patch=16
edge=1 recon=1 order=2 lat=1 n=8 K=4 gd=1`), `reader=flight|ray|field`, any `g`, `reps`, `shell`; formula cells, the
empty cell and emitters; the six scenes `two_lamps blog_mirror blog_spheres reading_room workshop arcade`. Media,
other kinds of cell, the other gathers and the other direct forms are refused by name.
The keys of the container that the device does not read but assumes the value of (`gather arrival e spatial chart_read gform gdetect gm gk nodes exchange spacing hm tc skyd sources`, and `skyn` unless `--sky` gives the draws) are the CPU's defaults of the split gather's look-up read: a container made with another value is refused by name at load, for every reader.

**The defaults of `read_gpu` differ from `read_scene`'s in four things, by decision (2026-12-18).** (1) The shell control of the Ray reader is 1 (the CPU's default is 2: `--shell=2` gives it; the picture is the same and shell 1 costs up to 9 % less here); Flight's is 1 as the CPU's. (2) The frame's buffer budget is 2048 MB at g = 1 and 4096 MB at g of 2 and above (a fixed number by the setting, never a share of the free memory; `--budget-mb=N` overrides it; the device's memory in all stays under 8 GB at 1920 x 1080: measured, `out/orders/defaults-1-report.md`). (3) `--preset=` sets the knobs of the read that are not given on the command line (g, gd, gs, dq, lobes and the sky's draws; a knob given overrides the preset's value; any reader may be given any name; `--reps` is not a preset's). The names are the searches': Flight's path P1 to P9 (`out/orders/curve-5-report.md`), Ray's R1 to R8 (curve-7, R7 and R8 beyond the search's range at g = 8), and "lowest", the CPU's defaults and the rounds' old setting. With no preset and no knob given **Flight reads P5, Ray reads R3** (its g = 2 is also the CPU's g for Ray), Field its container's keys. gs is 1 in all.

| preset | g | gd | gs | dq | lobes | sky | | preset | g | gd | gs | dq | lobes | sky |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lowest | 1 | 1 | 1 | 1 | 1 | 16 | | R1 | 1 | 1 | 1 | 1 | 1 | 4 |
| cpu | 2 | 1 | 1 | 1 | 1 | 16 | | | | | | | | |
| P1 | 1 | 1 | 1 | 1 | 1 | 4 | | R2 | 2 | 1 | 1 | 1 | 1 | 8 |
| P2 | 1 | 2 | 1 | 2 | 1 | 16 | | R3 | 2 | 2 | 1 | 2 | 1 | 32 |
| P3 | 1 | 2 | 1 | 2 | 2 | 32 | | R4 | 4 | 2 | 1 | 2 | 1 | 32 |
| P4 | 1 | 4 | 1 | 2 | 2 | 64 | | R5 | 4 | 4 | 1 | 4 | 2 | 128 |
| P5 | 1 | 4 | 1 | 4 | 4 | 64 | | R6 | 4 | 4 | 1 | 16 | 8 | 128 |
| P6 | 1 | 4 | 1 | 4 | 8 | 128 | | R7 | 8 | 2 | 1 | 2 | 1 | 32 |
| P7 | 2 | 4 | 1 | 4 | 8 | 128 | | R8 | 8 | 4 | 1 | 4 | 2 | 128 |
| P8 | 2 | 4 | 1 | 8 | 16 | 128 | | | | | | | | |
| P9 | 4 | 4 | 1 | 16 | 16 | 256 | | | | | | | | |

**`cpu` is the CPU program's own keys for the Flight reader (`g` = 2, which the program takes whatever the picture's size; `lowest` has g = 1 and is not the CPU's): at 1920 x 1080 its PSNR to the reference is the CPU's within 0.1 dB in six scenes (feed-5) at 0.1 to 0.3 s of the read, where P9 costs 0.07 to 1.6 s.**

(4) A path has at most 8 events (`--max-events=N`; 0 is no cap, the container's own bound; the CPU program has no such cap): the trial (cap-1, 1920 x 1080, Flight lowest and P5, Ray R3) took 8 to 12 % off the read and lost 0.02 % of the light (0.08 % at most in a scene) with the mean PSNR unmoved (29.21 dB at lowest); the tail, which is the long chains, goes from 40 ms (summed over the six scenes) to 7. Field has paths that go on too and is capped alike.

`tools/run_round.py` (which measures P5, the baseline from round 31, and "lowest" beside it, with the cap of 8) and the comparisons with the CPU name every knob (`--preset=lowest`), the CPU's shell and `--max-events=0` explicitly.

## 2. The boundary

Made once for a solution and loaded: geometry and placements of the cells; pieces, patches and their reconstruction
data; materials, textures, normal maps, coverage, the law's tables; entries and numbering; the solution and the cells'
products; the sources, their pencils, the visibility maps with their edge fields; what `Reader::prepare_surface` makes
(the surface fits, the directional projections, `flight_no_turns`). Made for every picture on the GPU: everything else,
the calibration of Flight included.

**The container** (`.bcu`): a header (magic, version, the keys of the frame as text, the section count), a table of
sections (name, element type, rank, shape, byte offset), then the arrays, little-endian, 64-byte aligned. A section is
one flat array; a list of lists is a `first` array and a value array. `docs/format.md` lists every section with its
meaning, unit, frame (world or cell) and the CPU structure it comes from. This file is also what the other group's GPU
solve will have to fill, so it names quantities, not CPU classes.

**The exporter** (`export/`) links the pinned CPU libraries (fp32), builds the frame and the `Reader` exactly as
`read_scene` does (`apps/common/read_frame.hpp`, `read_keys.hpp`) and writes the container. What is private to a
library is given by an accessor added in the pinned copy.

## 3. The device code

| layer | what | knows |
| --- | --- | --- |
| `device/math` | vectors, keyed numbers (the CPU's integers), colour | nothing else |
| `device/scene` | views of the container's sections | the layout |
| `device/cell` | the cell's calls: answer, line, kernel, line_kernel, transmit | the scene views; takes the nearest hit as an argument or through a `Tracer` template parameter |
| `device/read` | the row times the solution, the surface value, the directional projection | a receiver that adds weight x product as it is written: rows are never stored |
| `device/direct` | the direct term by pencils, maps, ramps and area lamps | the same |
| `device/walk` | a line from event to event, its keys, shares and cuts | all of the above |
| `programs` | raygen and compute entries | launches, buffers |
| `host` | load, acceleration structures, pipelines, the command line, pictures | |

**The shell control (`shell > 1`, the CPU Ray reader's default 2, the device's default 1; `device/shell.cuh`).** The CPU stops a lattice line of a camera event at its first face crossing with the probability 1 - p, p = max(1/shell, 2d/b), taking the solved light of the incoming entry of its cell at the exit face (or, where that is missing or too variable, of the outgoing entry of the next region at its entry face) in place of the rest of the line. The walk does not visit faces, so the decision is made by the geometry of the first crossing, once, after the line's first trace (in a step the walk only lists the lines that may take it and they wait, a smooth event's pass too, for the rule's own kernel after the launch, `src/stages/shell.cu`: a thread a listed line, before any answer of the step is read; in the walk of the last lines the thread decides at once): where the closest piece lies in another cell (or none), the exit face of the start cell is the nearest outgoing plane of its box (`region_leave`), the next region is the least entry distance over the cells' boxes (`first_region`, the CPU's rule and its keyed rank), the entries are found by the locator, and the one keyed draw is the CPU's (`0x84dbaac326a905bf`, the key of the line's first answer). A line that is stopped ends as `KIND_SHELL` and its pixel gets B through `Lines::extra`; a line that goes on adds (1 - 1/p) B and carries share / p. At g = 2 the lattice takes the base-two net. A scene with a formula cell that is not a box (six quadrilateral faces) is refused by name for shell above 1. The line has already been traced to its end: the saving is what follows the stopped line, not its trace.

**The walk, in stages.** A keyed number depends on the key of the line, and the key is mixed once an answer (`KEY_STEP`), so the draws of a line differ from the CPU's and from round 11's
draw by draw and pictures are compared by the 64-run mean (against round 11 and the CPU), not by a draw; the CPU's
march from cell to cell meets the first piece along the line, and the cell it lies in is only its carrier, so one trace of one
acceleration structure of all the scene's pieces in world space gives the same answer (round 12). A table piece -> (cell, plane)
gives the cell, the piece's place in it and its local point after the hit. The start is excluded by the plane it leaves (an any-hit
program of a path line, the CPU's rule), or by nothing: a piece lying in a face of its cell is put a few last places inside the cell
(`device/face_offset.cuh`), so that of two pieces on one surface the line meets the one of the cell it comes from first, and its event is
moved back to the true face. What the structure does not read is refused by name at load: a cell without rays, a surface in a face
whose other side is the cell across's (a flag the flag kernel counts: the first such row is named). The primitives are made on the device in one pass
(`gas_make_rows`, `src/stages/gas_pieces.cu`: the flags of the pieces, two scans of them for the rows of the opaque pieces and then of the partly covering ones, the extent of the cells' boxes for the offset,
the corners and planes), into buffers sized by the container's pieces; the host waits once, for the two counts the structure's build inputs need. The key belongs to the line and not to the
order of execution, so the work is cut into stages from the start and the numbers stay the CPU's:

| stage | kind | in, out |
| --- | --- | --- |
| first hits | OptiX | the pixels of the picture -> the piece and distance of each camera line's first hit, once for a picture size |
| camera | CUDA | pixels of a batch, in tiles -> lines, and their first events from the first hits |
| walk | OptiX | path lines -> the next event of each (one closest-hit trace) |
| sort | CUDA | events -> one compact queue for each kind of work (ended, emitter, diffuse row, directional row, sharp, rough) |
| row | CUDA | queue -> the field's part of each event |
| direct | CUDA, then OptiX | queue -> the direct term; the visibility lines it still needs form a queue of their own |
| spawn | CUDA | events -> the next lines |
| calibrate, resolve | CUDA | the samples of a repetition -> the picture |

What the first version already does, as a matter of course:

- Lines, events and samples are structures of arrays in device memory allocated once for the batch size; nothing is
  allocated or copied to the host inside a frame but the queue counts. A batch is sized to the memory (a key), and a
  queue that would overflow splits the batch; nothing is dropped.
- One kernel does one job. A branch that only some events take is a queue of its own, not an `if` around a long body.
  Queues are compacted with a prefix sum and grouped by kind, then by cell.
- Where the work of an event varies (the items of a row, the pencils of the lamps, the nodes of a projection), the
  warp works together: the items of one event are spread over the lanes, or events are put in groups of like length and
  taken a lane each. The choice for each kernel is written in one line at its head, with the lengths it was made for.
- Data read together sits together; tables that are constant in a frame are read through `const __restrict__` pointers
  or textures; arrays of four floats where three are read at once. No recursion, no virtual call, no large private
  array on the stack of a kernel.
- Contributions are added to a pixel in single precision, in whatever order the queues bring them.
- Every run can print, for each stage, its launches, items, mean items a launch and time (`--profile`). At each step's
  end the report names the two slowest stages and why.

**Where the work has the shape of a matrix.** An analysis of the read as matrix products was checked against the source and is the reading for these two kernels;
its equations are the CPU's. What the first version takes from it:

- *Calibration* (`compose_broad`). Samples are grouped by (repetition, cell, chart, lattice cube). With
  `d = V - F` formed for each sample and `a` scaled by the largest of its cube (the scale carried along when cubes
  join), a node needs nine sums: `sum a`, `sum a^2`, `sum a F` (3), `sum a d` (3) and one `sum (a d)^2` over the
  channels. The trust compares `|sum a d|^2` with the last, so one sample alone gives equality and no correction, as
  it must. The sums are single precision, over the groups in any order; the cubes are joined at their shared nodes, and only then is the trust computed, once a node. The
  correction is gathered with the weights `W`, not `A = diag(m) W`. A sample without weight or validity contributes to
  nothing.
  A sample's lattice coordinates are its point over the cell's pitch, or, on a chart a dark strip stretches (`barrier.*` of the container, the CPU's
  `BroadLayout::barriers`), the chart's own coordinates through the metric's knots (`SurfaceMetric::lattice`, `device/barrier.cuh`), so that two sides of a
  strip share no node. The charts themselves are the container's: a chart is a connected component of compatible patches, made by the CPU's solve.
- *Directional read* (`Chart::query`). Events are grouped by (cell, chart, ordered nodes of the simplex). The law is
  projected once on the chart's directions (`B`), the light is contracted once with the nodes' tables; the list of the
  neighbouring patches is never walked for each direction. `mass > 0` is a mask of its own: a direction with no mass is
  not a direction with zero light, and both normalisations of the CPU are kept.
- In the container a chart is a hash from the lattice index to a node, and for each node its `D` directions with the
  arriving light and the mass in one array of four floats, the leaving light in another.

The contraction of the directional read is a matrix product: 16-bit operands, single precision sums, from the first
version. The calibration is a segmented sum in single precision; a version of it as a matrix product would take the
same 16-bit operands. Both are first written as fused kernels on the ordinary cores. Their arithmetic is small (tens of millions of
multiply-adds a frame at 1920 x 1080), so a version on the matrix units, the sparse product for building the tables and
any compression by rank are experiments of step 7, taken only if the profile shows these kernels matter, and measured
with the sorting, padding and scattering they need. Low rank is an approximation and is not part of the equivalent
version.

**The direct stage** (`src/stages/direct.cu`, `device/direct.cuh`, `device/lit.cuh`) works on a queue of events and cuts the work by
(event, pair of a mapped cell and a pencil): one thread a pair makes the cheap rejection and sends the pair to the queue of the work
it needs (a finite bin nothing of the support reaches: its moments; a finite bin to be clipped: the lists of the clip kernel), and one
kernel a queue adds its contributions to the event's sum in single precision, in any order. The pairs of a batch of events are queued
at once; the batch comes from the frame's buffer budget (`--budget-mb`, default 2048 at g = 1 and 4096 at g of 2 and above: half for the lines of a batch, half for the pairs),
and a picture larger than a batch is read in batches of lines. The counts compared with the CPU's statistics (`--direct=FILE`) are
allocated only for a comparison.

A lamp's pairs read a small record of their event. The classification of a pair (`pairs_warp_kernel`) needs the event's point and nothing else, and the pencil pairs' terms
(`pencil_term_kernel`, which need the whole event) are a kernel of their own, read only for the lanes that have such a pair. Once an event, at the batch's start (`law_kernel`), a
Lambert event whose kernel is the cosine law of its colour (`lambert_only`) gets a 64-byte record (its two normals in the world, colour, cover, weight, key and the flags; its point
is the queue's): its pairs (the whole bin, the clipped bin, the plain area draw, the unapart bin's draw) are queues of their class, a thread a pair, and the functions of a pair
(`device/direct.cuh`, templates on the event's type) read the record's `LambertView`. The other events (rough, coated, several lines) are cut by group: the classification writes
for each (group of 32 events, pair) the mask of the lanes of each class, and a block holds the state of one group's events once in shared memory, numbers the pairs of one class
through and takes them thread by thread (`for_each_tile_pair`). A class with no pair in a batch ends the block at once. The plain area draw and the unapart bin's draw are two kernels:
the first has no lists, the second the fans of its thread's slice of the arena. The arrays a pair's functions index by a value they compute (the area base's pieces, the two draws, the
sides' missing parts) are written as named values or selections, so that the kernels of the whole and plain draws keep (almost) nothing in a stack frame; the clip's polygon scratch (`lit_pieces`) and the
projected draw's still do.

A pair's own lists hold 24 pieces and 160 corners (the clip) and 192 fans (the draws); the CPU's lists have no capacity, only the lattice's budget (a rejected certificate beyond as many pieces as the
lattice has cells). A pair that fills its own lists is not read there and not dropped: it is queued (`hand_to_retry`) and read again by `retry_kernel` after the clip and unapart kernels, a block of one
thread a slice of the arena, in lists as large as the lattice allows (the pieces at most its cells and one more, a piece at most `LIT_POLY_MAX` corners, the fans at most the corners). A pair that
fills even these (a piece of more than `LIT_POLY_MAX` corners) is counted as not read, as before.

The clip and unapart kernels take their queue's places 32 at a time as their warps come (an atomic counter a batch), not in a fixed stride, so a warp that had long pairs does not keep
the places behind them. A clip thread's slice of the arena is its two lists and the arrays `lit_pieces` cuts with (`PairLists`, 5 kB); the draws' fans (`PairFans`, 15 kB) are a warp's
for the clip (a pair whose certificate is rejected takes them in turn with the others of its warp) and a thread's for the unapart bins, so the clip launch is as large as the card holds.

The 32 pairs a clip warp takes are neighbours in the queue, and the 32 events of a `pair_class` warp see one bin: the support is filtered once for the warp (`filter_support`): the joint bounds of the lanes
(the lowest `lo`, the highest `hi` of `reach_bounds`) against each run's box and each triangle's own bounds, 32 at a time a lane each, the survivors' indices in shared memory in the support's order
(`SURVIVORS` places). A lane then makes the gap, plane and cone tests of `next_reaching` on the survivors alone and goes on from where the filter stopped if the list was full. A triangle outside the joint
bounds is outside every lane's, so the pieces and the classes are the same as without the filter. Where the profile asks, the kernels count the filter's calls, the support and the survivors.

**The sky's broad part at the receiver.** Where the empty space has environments (a constant sky, a map) and no lattice of sky pencils (a container exported with `skyd=0`; the sun keeps its beam and
its light map), the environments are not beams: an event of the direct stage takes a rank lattice of N draws, N a power of two from 4 to 256 (`--sky=N`, default `SKY_DRAWS_DEFAULT` = 16, independent of g; anything else is refused by name; a quality
knob of the read), shifted by the event's own two numbers (`PURPOSE_POINTS` of the sky's connection for a camera event, `PURPOSE_CONNECTION` for an event of a reader's line):
u_i = (frac((i + 0.5)/N + a), frac(((i s) mod N + 0.5)/N + b)). The odd stride s of each N is the one for which the least distance between two points of the lattice on the unit torus is the largest
(the smallest such s where several tie), from a search over all odd s: N = 4, 8, 16, 32, 64, 128 give s = 3, 3, 3, 7, 27, 23 with least distances .354, .354, .198, .177, .119, .089; 16 and 64 are the CPU's strides,
and 256 keeps the CPU's 27 (least distance .0618; the best is 71 with .0647, not clearly better). `sky_stride` in `device/sky_launch.cuh` is the one place of the table. A draw is the environment's `toward`
(`sky_draw`, `device/sky_draws.cuh`: the map's row and column by luminance from the container's cumulative tables, a constant sky's uniform direction; each search of a cumulative table starts from a guide table made at load (`build_sky_guides`, `src/stages/needs.cu`: the first index above g / S of a table of S = the least power of two of at least 2 n entries; for t in [g / S, (g + 1) / S) the answer lies between the guide's g and g + 1, so the search over that range finds the index the search over the whole table finds: the verifying build `BCU_SKY_VERIFY` compares every draw with the unguided one, and with `BCU_SKY_UNGUIDED` sums a checksum of the visibility masks keyed by the events' points, equal for both) and a point beyond the scene's sphere. The batch's
events are made into two float4 each (`sky_prepare_kernel`: the point, the shift, the law's normal); `sky_directions_kernel` (a thread a draw, SKY_CHUNK draws at a time) makes each draw's direction and whether it is traced, and the raygen `__raygen__sky` (`programs/sky.cuh`) is a thread a draw that takes it, does not
trace one that is under the law's normal or has no density (no kernel of the event is above zero there), traces the segment with the visibility's any-hit and sets one bit a draw: a lane that sees the sky sets its own bit of its own word by `atomicOr` (no assumption on which lanes of a warp share a word). `sky_list_kernel` lists the events that have a seen bit (a thread an event looks at the bits of its draws; two lists, the small records' and the others'), and `sky_shade_kernel` takes
only those: a group of lanes an event, the record loaded once by the group into shared memory (no frame of the thread's own is left), only the seen draws, the kernel toward the point times the radiance
over the density and the draws, summed over the group and added to the event's line. The connections skip that source. A scene whose broad part and partly covering pieces go together is refused by name
(the bit is a whole visibility); a scene with no environments launches nothing (`build_sky_broad`, `src/stages/needs.cu`).

**The fixed part of a repeated Flight read** (the CPU's `Reader::FlightPrefix`). The row of a camera line's first event that the complement reads (`ready` 1 to 3: the diffuse patch's fit, the chart's
complement, the arriving and leaving rows) is a function of the solved field and of where the line starts, none of a draw, and such an event has no lobe that goes on as lines (its mask is none). With more
than one repetition the first keeps, for each such pixel, the row (3 floats), the readiness and the chart (`Kept`, `device/lines.cuh`: 16 + 4 bytes a pixel, 41.5 MB at 1920 x 1080, none for one repetition);
a later one finds the event again from the first hits as before, and takes the row from what is kept: the diffuse kernel and `kept_kernel` of the directional read take its row (`take_kept`,
`device/kept.cuh`), and the surface of such an event is not prepared and its mask not made (`holds_kept`: ready means mask none, the spawn of its lattice makes the surface itself). What is drawn is drawn
by every repetition: the lattice's lines, the connections, the sky's draws, the calibration's samples. The mapped lamps' direct light of that first event is kept by the CPU's own rule (`Lights::fixed_direct`: every cell empty or declaring `FIXED_TRANSMISSION`, every mapped pencil parallel), decided at load from the cells' abilities and the beam table (`SceneView::fixed_direct_possible`, `build_beam_table`): the first repetition adds the pair values and their lines' shares of the camera's first events to `Kept::direct` (16 bytes a pixel, allocated only where the rule holds and there is more than one repetition: arcade and reading_room of the sixteen), and a later one sets such an event's mapped sum to it and makes none of its pairs (`KIND_FIXED`: the event is no lane of the pair kernels); the connections and the sky's draws are made as before.

What the scene cannot have is decided once at load (`build_scene_needs`, `src/stages/needs.cu`, the fields of `SceneView` after `beam_general_count`) from its tables, and a stage it cannot have is not
launched: the ramp walks, the tails' wait (and, with it, the tail pools: 386 MB at the frame's budget, none where `ramp_tails_possible` is 0, which `build_beam_table` sets from the beams: a parallel beam with an edge field, a width and the ramp
switched on, and a cell that lends its triangles), the clip and unapart kernels and their arena (256 MB at the frame's budget, none where `finite_bins_possible` is 0: no beam is a finite bin, set in the same place) and the pencil kernels of the general beams where no beam can give a pencil pair (a finite bin is clipped or whole, never a pencil pair: `pencil_is_finite`);
the lobes' masks of the steps where no material reads them; the directional paths and the reading's masks where no piece can be in the directional queue (no piece of the directional class,
or no patch that is not uniform and no coat); the spawn of smooth events and the warp spawn where no material has them. What a reading may have is not asked: the queues' counts of a reading are
complete only after its late classification, and a launch that waited for them would stop the host once a reading; the launches stay for the device's counts to decide.

The local memory is reserved once, in the preparation, at the largest frame of the direct stage's kernels (`direct_largest_frame`, `cudaLimitStackSize`, with the flag that keeps the
driver from giving it back): the driver otherwise enlarges it at the first launch of a kernel with a larger frame than any before, inside the read.

The classification of a line goes by lists that are gone through by a team (`device/team.cuh`): the locator's pieces (`locate_entry_piece`) and the fragments of the piece
(`find_fragment`) are tested one place a lane, the first that qualifies or the least by the order of the search taken over the lanes, so a thread alone and a warp give the same answer.
A thread takes a line whose lists have `LOOKUP_FEW` places or fewer; a line with more is put in a list and a warp takes it (`classify_long_kernel`). In the directional read an event whose
lobes have 16 draws or fewer each (the cell's lattice), whatever its count of lobes, is in the other end of the step's list, and two of them share a warp, a half warp each, one lobe a round
(`read_kernel` with `H` = 2); `H` = 1 is launched only where the scene has a lattice of more draws.

Tuning beyond this (sizes, sorting keys, cache shapes, RT core use) waits for step 7: first right, and shaped well. Idea for step 7: a
warp a clipped bin, the lanes taking the support triangles; the capacities of the clip lists from the largest the scenes reach.

**Precision.** Single precision is the highest anywhere in this repository: device, host, exporter, checks, files. No
double, also not for an accumulator BOLT keeps in double (a 64-bit integer is not a real number and is allowed). A
matrix product takes 16-bit operands and accumulates in single precision. What follows from it:

- Where the CPU relies on double to take the difference of two large sums or positions, the same quantity is written
  so that no such difference is formed: differences are taken for each sample before they are summed, positions are
  relative to the cell or to the lattice node, weights are scaled by the largest of their group. Where a long sum still
  needs it, it is added in pairs or with a compensation term, in single precision.
- A 16-bit operand is stored with a scale for its block (a node's light, an event's response), chosen so that the
  largest value uses the range; the scale is single precision and is multiplied back after the product. The choice of
  the 16-bit type and the share of values that underflow are reported. The same kernel can be run with single
  precision operands (a switch of the checks) to tell the effect of 16 bits from a fault.
- The CPU side runs in single precision too: the pinned program in `reference/` as well as our sources. BOLT's
  configurable precision is for research; its main (the pinned commit) holds single precision in every sum. The pinned
  copy differs from it by `reference/export.patch` only. What we compare with, and what fills a container, is that
  single precision program.
- The build fails if a `double`, a `long double` or an unsuffixed real literal is in our sources, or an `f64`
  instruction in the generated PTX. The pinned copy is compiled with `-fsingle-precision-constant` and
  `-Wdouble-promotion`; the only promotions left are the arguments of text output, which C makes by itself.

**Order and rounding.** Results are not expected to be equal to the last bit, between CPU and GPU or between two runs:
a floating point sum depends on its order, and the order is free. Nothing is sorted, serialised or held back (fused
multiply-add included) to make bits agree. What needs care is the algorithm where magnitudes differ widely: a small
term added to a large sum, the difference of two nearly equal numbers, a threshold at the size of the rounding. There
the computation is written another way; elsewhere a plain sum is right.

**The window's exact filter.** A window's lit bit of a cell is `distance >= walk_plane(x, y) - tol` (form A, the CPU's). Form B is the plane at the
column's first row (form A there) plus `row * slope`; it costs a load and a multiply-add, and its x = distance less its threshold says the bit where
|x| is beyond a bound m; a column keeps its smallest |x|, and only a column whose smallest is under m is taken again, its cells with |x| < m by form A's operations,
so the bit is form A's on every cell. The bound, with u = 2^-24 and
D = dot(|xw| + |origin| + amax |ax| + bmax |ay|, |normal|), S = D / |across_normal| (amax, bmax the sums of the absolute values of the terms of the lattice
coordinates over the window): the lattice coordinates a, b three roundings each, times |ax|, |ay|: 3u of their terms each; the start point's components
four roundings of partial sums, 4u; so 7u of the sizes at the start point; the difference to xw one more, 8u of |xw| + the start point's sizes; the
dot five roundings of partial sums, 5u D, and 8u D carried from the differences: 13u D; the quotient 13u D / |across_normal| and two roundings of
itself: 15u S; the tolerance's subtraction u (S + tol). So form A's threshold is within 16u S + u tol of the plane's. Form B: that at the first row, the
slope's eight roundings (the dot five, the product one, the quotient two) times at most rows - 1 whose steps span at most 2 bmax: 16u S, the multiply-add u (S + tol):
33u S + 2u tol. The two thresholds are within 49u S + 3u tol; the rounding of x itself is a part u of x. m = u (50 S + 4 tol).

**The first pass in a smaller window.** A walk of a window of 64 (radius 16 to 31) is read first in the window of 32 (radius R = 15), one of 32 (radius 8 to 15) in
the window of 16 (R = 7). Let i = floor(fi + 0.5), so that fi lies in [i - 0.5, i + 0.5) (the sum fi + 0.5 rounded can put fi under i - 0.5 by half an ulp of the sum,
at most 2^-24 (i + 1)). A pair is two cells next to each other, its ring the larger of |ox|, |oy| of its first cell (the one at x or y, the other at x + 1 or y + 1), and
its distance the larger of d1 (the first cell's centre in the pair's direction) and d2 (the gap in the other, less a half). A pair of the map whose first cell lies outside
the window (|ox| or |oy| above R) has d1 or d2 of at least R: for ox >= R + 1 and a horizontal pair, d1 = x + 0.5 - fi > R + 1; for ox <= -(R + 1), d1 = fi - x - 0.5
>= fi - i + R + 0.5 >= R (less the rounding of i); the same for oy with d2 (the gap less a half: y - fj - 0.5 > R, fj - y - 0.5 >= R) and for the vertical pairs
with the roles swapped. Pairs whose first cell is in the window are all in it (its columns reach one past the last first cell, its rows too, and a first cell in the
map's last column or row has no pair), and the map's border only removes pairs. So every pair outside the window is at distance R or more and every pair of the window
at the same limit_dist is one the walk's own window holds too: a nearest pair found with distance under R is the nearest of the walk's own window by distance, and
distance comes first in the order of the keys (walk_before), so the keys' other parts decide nothing. The rounding: the distances are computed in single precision (a
difference of two floats, rounded once, and for d2 a second subtraction), so an outside pair's computed distance is at least R less its two roundings, 2^-24 (R + 1)
each at most, and the position's 2^-24 (max(fi, fj) + 1); the first pass takes an edge as sure when its computed distance is under R - 2^-23 (max(|fi|, |fj|) + R + 2), which covers the three. Then the edge, its blocker and its half are the walk's own; where
the footprint is not usable the walk is done (no ramp); where it lies inside the small window the share is made there (the lit bits of a cell are the same in any window: the bit is form A's); else, and where no edge is
sure, the walk goes to the list of its own size and is done there from the start. The share's lanes sum in another order (the only difference of a result).

**The slots, the steps and the readings.** The lines of a frame live in slots (a batch of them; the arrays of the lines, events, queues and the picture are indexed by slot).
A step takes lines into the free slots, the paths from the top of the pool first and then the camera's next pixels, walks them, finds the class (queue, patch) of the events whose
spawn needs the patch (a rough surface or a coat: the lobes' mask reads the patch's axis; the class of every other event is found once, over the filled slots, when they are read) and the
lobes' mask of such an event of the directional queue (the one pass of `lobe_pass`, made once: the same warp keeps the mask, the scale of each lobe's draws and the facts of the draws the
Flight read asks, and reads the event from the draws it kept, see the directional read), and lets go on at once everything an event's lines need nothing of the readers for: the lines of its layout (the branches of a
mirror, a glass, a straight pass, the lobes' lines and their lamp connections). Those events are listed as the step finds them (the class kernel, the directional read): a smooth glass or mirror is one thread
of the spawn, any other event that can give lines (a partly covered surface, a coat, a rough surface whose mask has a lobe that goes on) made in three parts, each a kernel with a thread to every item (`device/spawn_lines.cuh`, `src/stages/spawn.cu`): a thread an event (its surface and law, the branches pushed, the connections to the lamps no line reaches, and a record of its slot), a group of 8 lanes a source of the proposal's bound (the floor: the search of `emitter_density_lower` with its frontier held across the lanes, `emitter_density_lower_group`; the thread's form stays for the walk of the last lines, the verifying build `-DBCU_FLOOR_VERIFY` compares the two), a thread a draw of the slot's lobe lattice (the raw weights added by shuffles over a group of lanes of a warp, one kernel for each side of the lattice so that a group fills its lanes), a thread a line (its share against the lamps' proposal, its requests and the child). The four local quality keys are read as the CPU program reads them (`--gd=`, `--gs=`, `--dq=`, `--lobes=` over the container's own, each 1 to 8 and `lobes` 0 or more; a lattice of more than 16 slots is refused by name): `gd` x `gd` points of a connector source (`connect_event`), `gs` x `gs` points `lattice_point(k, u)` of a surface source each with 1 / gs^2 of the share (`split_slot`), `lobes` strata of the lattice where the lattice has more lines (the CPU's group, begin, size and pick keyed by `mix64(key ^ mix64(KEY_LATTICE + group))`, the factor the stratum's size; an event then makes up to `LOBE_RECORDS_MAX` records, the lists of the records and the floors are sized by it), and `dq` draws of an unresolved bin or of the area points of a resolved one (the keys `query_key`, the first draw with the event's own, each draw settled with 1 / dq of its value and line; a draw the pair's own lists did not hold goes to the retry from that draw on). The lines' room is `light_pairs * dq + connector_count * gd^2` and the split slots `surface_count * gs^2 * slots + connector_count` an event, so a larger key shrinks the batch, not the budget. The records are made a batch of events at a time in the scratch memory's room after the slots' laws and corners. What waits is the lattice of g x g lines of the field law of a camera event of a Lambert or rough
surface (it needs `ready`, which the readers make): the slots are read when they are full or when a step takes nothing (no path can go on without a reading), the lattices
are spawned then, and the slots are cleared (but see the last batch below). A path of the Lambert-and-rough kind waits for a reading only at its lattice, whose lines are reader's lines (PF_READER) and make
no lattice again, so the readings of a frame are about (events / slots) + 2. An event's two parts keep the keys they always had (the layout's lines `KEY_LINE (index + 1)`,
the lattice `KEY_LATTICE (1 + a + g b)` and the lattice's shift from the event's key), none depends on the order in which the parts run; the lamp connections of a fill
are kept in the one buffer (a slot is spawned once a fill, so the bound a wave had holds) and traced once at the reading.

**The camera's list.** The camera's lines are taken from a list made once for the picture size (`FirstHits::order`, `src/stages/camera_list.cu`, 4 bytes a pixel): the pixels whose first hit is a smooth
material (glass or mirror, `smooth_material`) first, the others after, each part in the tiles' order (one flag kernel, one scan, one placing kernel). A line's key is its pixel's, so the order changes nothing
of what is drawn; the smooth lines start early, so what they let go on has the whole read to be walked in. The repetitions use the same list.

**Repetitions overlap (Flight, `reps` above 1).** A line carries its repetition (`Lines::rep`, `Packet::rep`; its keyed numbers are drawn from `first repetition + rep`, its light goes to the pixels and its calibration sample to the buffers of `rep % sets`). When the camera's lines of repetition r are used up its slots are read (as at its end without overlap: a batch that holds the camera's lines of two repetitions costs more in the stages), and, once the pool holds no more than the last lines' launch takes (`--tail`, where the tail would have begun), the steps go on with those of r + 1 beside the lines r has left, so that only the last repetition has a tail; where nothing is left the repetitions are read as without overlap. Two repetitions are open at most (`--open=N`, up to 3, each with its own pixels and calibration samples): when a third would begin, the oldest must have no path in the pool and no filled slot (`count_repetition_items`); if it has, the steps go on without the camera's next lines, the slots it holds are read at once (its lattices are its next lines), and after 64 such iterations the segment is read to its end (the tail, as without overlap) and both open repetitions are closed. A repetition is closed when its samples have calibrated its pixels and those joined the mean. The first repetition's lines keep the camera events' rows (`Kept`), the later ones' take them: where a batch could hold the same pixel of two repetitions (a picture smaller than two batches) and for a read whose first events go to files the repetitions do not overlap (`--carry=0` is that form).

**The clipped bins' unresolved draws (round 29).** In the small records' clip kernel a pair whose certificate is rejected takes the unresolved bin's draw (the projected draw, the split support). Each such lane draws in its own fan lists (`SmallFans`, 48 + 16 fans, a part of the clip arena: the draws of the scenes counted have at most 36 and 9 fans) and the lanes of a warp go together; a lane whose own lists are full (the work it counted taken back) goes after, one at a time, in the warp's `PairFans` as every unresolved lane did before. The kernel runs 2 blocks of 64 threads an SM where the scene has an excluded ball (an unresolved pair is possible: a thread's lists and frame must stay in the caches) and 4 otherwise. The driver's local memory is reserved at the largest frame of the direct stage's kernels, `retry_kernel` included.

**The steps' walk takes lines by thread.** The launch of a step is `WALK_THREADS` (2048) threads an SM, narrower than the list; a thread walks a line and, when it is done, takes the next of the step's list by an atomic count (`PP_WALK_TAKE`, one line at a time: a run of 4 or 16 lines was worse, the lanes of a warp then no longer take neighbouring lines). The line keeps the slot the list gave it, so nothing downstream changes. `--walk=0` is the launch of a thread a line, `--walk=RUN:THREADS` sets the two. The counting build (`-DBCU_WALK_COUNTERS`) measures the lanes at work of the walk's warps (`src/host/line_stats.cpp`: by passes and by the threads' cycles) and keeps a thread a line.

**Passes past smooth events.** Every step's walk goes on past a smooth glass or mirror event that owes nothing else (no emission, coat or partial cover; its value, direct term and calibration sample are zero by
construction): `walk_line` loops while the event is smooth, at most `SMOOTH_PASSES` times in a launch (`--passes=N`). A pass draws the event's branches as the spawn does (`device/spawn.cuh`, the same keys,
order, roulette and cuts), keeps the first child that survives as the line's own (the slot takes the state a path from the pool would start with) and puts any other in the pool, and traces again; only the last
event is written to its slot. A line that used its passes, or that meets any other event, the empty space or its end, stays in its slot as the event it is, and a smooth one is spawned as any other. The camera's
lines are not walked (their first events are the first hits'), so their smooth events are spawned at the step and their children walk, passes included, in the next step, which takes the pool's top first. The paths
are the same paths (the same keys); only the slots that held the passed events are saved. The host waits for each step's numbers once the camera's lines may be used up (the next step's size depends on how
many paths this one put in the pool).

The room of the passes. A pass puts one path at most (a glass has two branches, a mirror one). `take_kernel` counts `PASS_ROOM` (1) place more for each path it takes (not for the camera's lines, which are not
walked), and writes the number of passes the step may take, `PP_PASS_LIMIT` = S - (P - p + fan_a (p + c) + fan_b (R + b + c)), b the paths taken from the second stack (or of unknown class): what the soft capacity holds beyond the invariant below, which is at least
PASS_ROOM p. A pass takes a place of that number first (an atomic add on `PP_PASS_USED`) and is refused when none is left (the line stays as a smooth event). So the pool holds P - p + fan_a (p + c) +
(the passes' paths) + fan_b (R + b + c) <= S after the step as before, and the reading's lattices fit as before. Where the room is under one path's worth (the chain's one line at a time) the limit is 0.
The host's bound of the pool's size for the launch of the walk counts `fan_a + B` paths a line of the steps launched since its last report. A step's launch size is a bound: the device takes the lines it can.

At the limit of a launch a line is not cut: it stays in its slot and goes on in the next step (the paths are taken from the pool's top, so a line that used its passes is the first taken again). A longer
bound makes a launch wait for its longest line; B is 16: the sweep of round 21 on a 3090 (sum of the read ms of reading_room, workshop and blog_spheres, medians of three) gives 269 ms at B = 4, 257 at 8, 253 at 16, 258 at 32; reading_room alone is better
the larger B (116, 108, 102, 101 ms), workshop and blog_spheres the smaller (workshop 102, 99, 101, 105; blog_spheres 51, 50, 50, 52), so the constant is a compromise and the sum's differences are small (the card is shared, single runs +-10 %).

**The last batch's lattices.** When the camera's lines are used up, the pool is empty, some slots are free and lattices are owed, the slots are not read at once: the values of their events are made
(classify, sort, diffuse, sky, directional: what says `ready` and the chart, and the lobes' mask; no value joins a pixel yet), the lattices the events owe are spawned for as many lines as there are free slots
(`launch_spawn_lattice` with `early`: an event takes `g x g` lines of `PP_EARLY_ROOM` or waits for the reading; `Events::given` marks the ones given, `PP_OWED` goes down by them), and the steps go on into the free
slots. When a step takes nothing the slots are read once: the values of the slots not yet made, then the direct term, the lattices of the events that owe one and have not given it, the lamp connections and the scatter
over all the slots. The sort takes a range of the slots and the queues' counts of the first range are added to the frame's before the second starts. The program prints the lattices owed, given before the
last batch was read and given at a reading; the last two add up to the first.

**The last lines in one launch.** When the camera's lines are used up (all taken, every step reported) and the pool holds at most `LAST_LINES_MOST` (16,384) paths (the host's bound of it, counting
the lattices a reading is to give), the steps are replaced by one launch of a second raygen program, `__raygen__tail` (`--tail=N` sets the bound, 0: the steps; the counting build has none). `tail_begin_kernel` takes
the pool's paths as the launch's list and counts the slots it may fill (the free slots, and what the soft capacity leaves after the lattices owed, one lattice's lines and a place a path a thread may give back);
one thread a path (`min(bound, ...)` threads, each taking the next path of the list from the top by an atomic count when its family is done). A thread walks a line in a slot of its own taken by an atomic count
(`start_line_from`, the steps' start; `walk_slot`, the steps' walk, with the thread's stack as the sink of the passes' children) and, at the event the line ended at, does what the steps' classify, prepare and spawn do
for it with the same functions (`device/tail_event.cuh`): the event's lattice is counted as owed, a smooth glass or mirror gives its branches (`smooth_children`); an event of a rough surface or a coat is classified
(`classify_event`, a thread) and, where it is in the directional queue, its lobes' mask is made by `lobe_pass_solo` (the warp's `lobe_pass` made by one thread: `lobe_set` and `pass_draw` are the same functions) and left in
`Events::rough` marked `TAIL_ROUGH`, so that the reading's late prepare takes the event (its mask is made again there, by the read, with the rest of the read); the lines of a coated or partly covered
event and of a rough event whose mask is not none are made by `spawn_solo`, which runs the same three parts (`spawn_event_part`, `lattice_draw` with the sum in the order of the steps' butterfly, `spawn_line_part`) one after the other in the thread, with the lamps'
connections asked in the frame's buffer. The first child goes on in the thread, the next `TAIL_STACK` (8) wait on its stack, the others go to the pool. A thread walks `TAIL_EVENTS` (256) lines at most, then gives
what it holds back to the pool; so does a thread that finds the slots used up. A line the thread walks has no step's budget of passes (`PP_PASS_LIMIT` is set high) but the thread's bound. The events are left in their
slots unclassified (`Q_UNSET`), as the steps leave all but the rough ones, and the reading goes on as before. `tail_end_kernel` moves what the threads gave back down over the places the threads took, writes
the numbers a step's take does and `W_STEP` = the lines walked where the pool is not empty and slots are left (the host loop goes on) else 0 (read). The order of the slots, of the lamp requests and of the sums is that
of the atomic counts: the picture is the same up to the order of sums. The numbers are `PP_TAIL_*`: launches, lines walked, paths given back, children past a stack, the deepest stack, and the longest thread of the last launch.
Measured on the 3090 (round 22, `out/rounds/r22*`): the launches take as long as their longest thread, a thread walking a line in 0.16 to 0.39 ms (the steps' generation costs 0.36 to 0.6 ms), because a thread does alone what a warp
does with 32 lanes (the lobes' draws, the lattices' draws, the classification) and runs at 12 to 15 warp cycles an instruction with 2.2 to 2.7 lanes of 32 active and 5 to 10 % of the card's warps resident; the instructions
waiting for code are 5 to 7 % of those cycles (ncu of the three launches over 5 ms). The read time fell by 4 ms in reading_room and 2 ms in blog_spheres and rose by 2 ms in workshop and 1 ms in arcade. With the tail
B = 8 gives 251 ms and B = 16 247 ms (sum of the read ms of reading_room, workshop and blog_spheres, medians of three), so B stays 16.
The walk's PTX has no library `sinf`/`cosf` (their slow path for large arguments holds a wider arithmetic than single, which the PTX check refuses): the draws use `cos_sin` and `cos_sin_pi` (`device/math.cuh`), which
reduce the argument themselves (`sincospif`), for the stages as well (one function).

**The directional read.** Each thing an event needs is made once. One thread an event (`prepare_kernel`) makes its surface (law frame, front frame, point, base colour), the rough law
prepared for the viewer (`RoughPrepared`, 208 bytes a slot), the paths that may answer it before its mask is known (the landed state of its patch, the emission, the reader's line: `read.route`)
and, for the event a chart may answer, the chart's corners at its point (36 bytes a slot); the law and the corners of the slots live in the memory the direct stage and the calibration use
in turn (idle while a step runs), so the direct stage makes its own law of each rough event, and the warp spawn takes the slot's (`LAW_PREPARED`). The charts' views are made once at load
(`build_chart_views`: a record a chart, and each patch's chart by its number), so no lane searches or loads a chart's tables one by one. The kernels have no closure in their loops (a lambda's
captured references were 8-byte loads from the frame) and one copy of the blend (`bins_of` gives up to 4 bins and weights, `chart_read` blends them, arriving and leaving alike) and of the
draw (the probe of the branches is the first round of `lobe_pass`'s loop). The events a chart may answer (a Flight read of a camera line with a chart) are in their own pair of lists and read
by their own instance, `read_kernel<H, true>`; the others by an instance with no chart code. One warp an event (`read_kernel`) loads the record with all its lanes (the law as
quarters of 16 bytes, one load), makes the one pass over the draws of its lobes (the mask, the scales and the facts), keeps each wide draw's direction and line weight in shared memory (a
place a draw, sized from the scene's largest lattice) and reads the event from them: the chart's complement, then the arriving and leaving rows, then the whole response with the surface fit, the
first that answers it (the answer of an event is the one the paths give in that order). It runs where the mask is needed: at the step for the events whose spawn reads the mask, when the slots
are read for the others; the slot keeps the row, the class, the readiness and the chart until the reading. A lobe whose draws all weigh zero before any draw is made (the field-law line of an
event whose law's diffuse prefix is zero in every channel: a metal) is left out of both the weights and the read; its directions and densities are still made, so its mask is the same, and a
draw of weight zero adds nothing to any sum or flag of the paths. The calibration's unit is the lattice cube: a warp takes a block of 8 x 4 pixels, the lanes that stand in one
cube add the sums of each of its eight corners in a tree over their ranks, and the first lane of the cube makes the cube's entry in a hash table of cubes and its corners' entries in a hash table of nodes
(open, linear probing, keyed by the mixed radix of (cell, chart, lattice index); a quarter of the samples' count in places at first, four times as many when one takes more than half of its places) and adds
the sums with one atomic add a sum and corner; the correction reads the cube's eight node places from the table. No list of entries, no sort.
Why the pool cannot overflow. Let P be the paths the pool holds, R the slots filled since the last reading whose lattice is still owed (an event of a line that is not a reader's, of a
Lambert or rough surface, that can still go on), fan_a the paths an event's layout gives at most (PATH_FAN 4 and the lobes' lines), fan_b = g x g the lines of a lattice (0 where the read
pushes no weight through lines), S the soft capacity (fan batch, fan = fan_a + fan_b). The invariant is P + fan_b R <= S. **Only a line that is not a reader's can owe a lattice**
(`lattice_owed`: a line of a lattice, PF_READER, never does; the flag is its children's, `make_child`, and every line of a lattice is made with it), so the pool is two stacks: the paths that
cannot owe one (PF_READER: first stack, from the start of the array up) and the others (the sharp branches of the camera's events, the lines of their narrow lobes: second stack, from the end of
the array down); a path is put on its stack when it is made. A step takes a paths of the first stack, b of the second (and of the places of the first whose class the walk of the last lines left
unknown, `PP_MIXED`, which count as the second's) and c camera lines only while, with a pass's place (PASS_ROOM = 1) for each path,
P - (a + b) + fan_a (a + b + c) + fan_b (R + b + c) <= S, that is a (fan_a - 1) + b (fan_a - 1 + fan_b) + c (fan_a + fan_b) <= S - P - fan_b R (a path frees its own place: it takes
fan_a - 1 more than it frees; a pass's place besides, for each of a + b). Afterwards P' <= P - (a + b) + fan_a (a + b + c) (each line's event lets go on fan_a paths at most) and R' <= R + b + c (an event owes one
lattice at most, and a path of the first stack none), so P' + fan_b R' <= S. At a reading the lattices owed add fan_b R' at most to P' (they are made of lines of the first stack) and R becomes 0:
P'' <= S. A step with 16 lines of a lattice a camera line (fan_b = 16) so reserves 3 places for each of the lines of the first stack that go on, 19 for a sharp branch and 20 for a camera line
(before: 19 for every path); where the first stack holds the paths of the step, a step takes as many lines as the free slots allow. When the room is under one path's worth and
nothing is owed (R = 0) the step takes one path (the chain goes on one line at a time); the pool then grows by fan - 1 a level at most, a level being an event of the path, so
by (fan - 1) (max_events + 2) + fan at most beyond S, the room kept (`depth_room`) as before; with R > 0 and no room a step takes nothing and the slots are read, which
makes R = 0. The host reads a step's numbers one step late. From the report of the step before it the host knows what the step in flight takes (it makes the device's arithmetic
with the numbers of the report: `predicted_take`), and where that fills the slots the step after it takes nothing: that step is not launched, only its numbers are written (`idle_step_kernel`)
and the host waits for them and reads the slots. A wrong prediction is a loss of time, not of correctness: slots read before they are full. A report counts only if its step was launched
after the last reading. A step's passes take places only from the number `take_kernel` left for them (above), so the lattices owed and the layout's paths of the step's lines still fit.

The CPU's lazy tables (a receiver patch's lit, shadow or mixed state for each pencil) change results, so they are part
of the mathematics: the state is defined by the probes on the patch, wherever and whenever it is computed. The first
version may compute it at the event; a table filled on first use comes in step 7.

The device realisation of the reference tracer, `reference/cpp/src/pathtracer/optix/device_programs.cu`, has the
surface law, textures, normal maps, coverage and OptiX set-up in single precision. Start from it where it computes the
same function, and check it as below like anything else.

## 4. How a result is checked

1. **By function.** The pinned CPU program records inputs and outputs of a call (a line and its answer, an event and
   its kernel, a point and its direct light) for a sample of real calls of a scene. The same header is run on them.
   The differences are of the size the rounding of the computation explains; a difference of kind (another surface,
   another branch) is looked into.
2. **By picture.** The same container, camera, reader and stream on both sides, at 480 x 270 and 1920 x 1080. The means
   agree to about 2e-4 and the difference picture shows no structure: no bands, blocks, outlines of objects or
   one-sided areas. Single pixels differ where a rounding sends a line the other way; they are counted, not hunted.
   Structure is always explained from the source. Where a pixel reads a directional row the 16-bit operands add
   their own rounding, and the picture with single precision operands is given beside it.
3. **By count.** Camera lines, events, rows read, lattice lines and steps agree to well under one percent.

## 5. Steps

| step | done when |
| --- | --- |
| 1 | the six containers are written, read back on the device and compared element by element; `docs/format.md` is complete; the pinned CPU program gives the same pictures as before `export.patch`; the pinned program is single precision throughout, and its six pictures agree with those of BOLT as section 4 says |
| 2 | Field: the camera's first event, the cell's answer, the row, the surface value; six pictures |
| 3 | the direct term alone against the CPU's, by function and as a picture |
| 4 | Ray: the sharp lines, the `g x g` continuations, the shell rule; six pictures at g 1 and 2 |
| 5 | Flight: complement, turned light, calibration; six pictures at g 1 and 2 |
| 6 | the pictures of the cost and quality curve: 1920 x 1080, flight (1,1) (2,1) (2,4) (4,4) (4,16), ray (1,1) (2,1) (4,1) (4,4) (8,4) (8,16) as (g, reps), field |
| 7 | the fast version, after its own design |

Steps 3 to 5 are written as one piece and tested once, all readers on all six scenes by one script; the checks of section 4
are the parts of that script. Work is committed as it is written. There is no stop for review before that test.
