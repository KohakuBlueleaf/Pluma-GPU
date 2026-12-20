# Pluma-GPU

Pluma is an offline light-transport renderer that first solves a light field over the scene and only then reads a
picture out of it. This repository is its GPU implementation in CUDA and OptiX: the three stages of the algorithm,
each rewritten as parallel work for a SIMT machine and checked against the CPU program.

| Stage | What it is in Pluma | Formula |
|---|---|---|
| Operator construction | Local lighting. The scene is cut into cells; each cell gets an operator that turns the light entering through its faces into the light leaving them. It depends on the cell alone. | `y = M x + s` |
| Global solve | Scene lighting. The cells are joined through their faces and the empty space between them, and the field over all of them is solved. Light that is not scattered (mirrors, glass, narrow lobes) is followed by lines: the kept relation `G`. | `u = F H u + S + G x` |
| Read | The camera. Every pixel's first hit reads the solved field and adds the direct light of the lamps and the sky. A new camera repeats only this stage. | `pixel <- u + direct` |

Sizes of two of the test scenes, to give the orders of magnitude:

| | reading_room | workshop |
|---|---|---|
| Triangles | 225 k | 267 k |
| Cells | 177 | 36 |
| Slots on the faces (position x direction) | 1.45 M | 0.32 M |
| Unknowns of the solve | 2.13 M | 0.53 M |
| Camera lines at 1920 x 1080 | 2.07 M | 2.07 M |

## How each step runs on the card

The algorithm is irregular everywhere: cells differ in size by orders of magnitude, the length of an output is not
known before it is computed, every piece of work takes its own branch, and a line walks an unknown number of steps.
The same few answers are used throughout:

- **Flatten.** The unit of work is a line, a fragment, a matrix row or a pixel, never a cell: a large cell is a longer
  range of one array, not a slow thread that the others wait for.
- **Count, prefix sum, write.** A kernel whose output length is unknown runs twice: once to count, once to write at
  the offsets of the prefix sum. No lock and no dynamic allocation.
- **Sort into buckets.** Work is sorted by kind so that the 32 lanes of a warp take the same branch; sums over a
  shared key become a sort followed by a sum over each segment, in place of a hash table.
- **Waves with compaction and refill.** Lines advance one step a wave; finished ones are compacted away and, in the
  read, their places are refilled with new camera lines so that every wave is full.
- **The warp as the unit of cooperation.** Lanes exchange values by shuffles, reduce inside the warp or the block and
  then make one atomic update; small per-warp tables live in shared memory.
- **Control stays on the card.** Loops whose length the data decides are CUDA graphs with the stopping rule in a
  kernel, so the card never waits for the host between rounds.
- **The ray-tracing units answer intersections only.** Line generation, weights and materials stay on the ordinary
  cores.

| Step | Purpose | Realisation | Folder |
|---|---|---|---|
| Cut, hand-over, transfer table | Cut the triangles into the cells; pair the slots of neighbouring faces (`H`); the share of an exit slot's light that lands in each slot across the empty space (`G0`). | A thread a triangle over the whole scene, two passes; shared faces by sort and scan; the table's visibility by OptiX rays, summed by destination after a sort. | `src/front/own`, `pieces`, `supports`, `handover`, `neighbours`, `empty` |
| Patches | Merge and divide the fragments of a cell into patches, the surface unknowns of the operator. | Edge records sorted, equal neighbours are shared edges, merged by union-find; ties broken by fragment number so the result is the CPU's. | `src/front/cells/formula` |
| Tau | Lines from every entry slot through the cell; each free stretch adds a weight between two states; a balance iteration gives the transfer `tau`. | A thread a line, all cells' lines in one batch, two passes; records reduced by radix sort and segment sums; the balance in CUDA graphs of sixteen sweeps over the cells still going. | `src/front/cells/formula/tau` |
| Operator | `z = e + B (S_z z + S_x x)`, `y = E_z z + E_x x`: `tau` and the material law combined into the cell's sparse factors. | Sparse products by expand, sort, sum; the result stays on the card for the solve. | `src/front/cells/formula/operator`, `src/front/operators` |
| Kept relation | From every entry slot, a beam through mirrors and glass to the first place it is scattered: `G[t <- e] += w`. | A thread a beam, a cell visit a round; thin rounds a warp a beam; shading a half-warp an event; beams bucketed by kind every round; outputs reserved by atomics; the round loop is a WHILE node of a CUDA graph. | `src/kept` |
| Iteration | `u <- F x + G x + b` until the change is under the threshold, then a first-order correction. | CSR by destination row; a row by W lanes (32, 8 or 1 by its length); packed terms; the stopping rule on the card, two rounds a CUDA graph launched before the previous graph's flag is read. | `src/solve` |
| Read | Camera lines, first hits, the field, lamps and sky at every hit, the next lines of mirrors and glass. | Stages by kind of work, each its own kernel with its own unit (a point, a direction, a line); OptiX for the hits only; a pool of lines refilled every wave; the host stops at most once a wave. | `src/read` |

## Results

Each GPU step against the CPU function it replaces, 1920 x 1080. CPU: 24 threads. GPU: one RTX 3090 with the scene
alone on the card, the card's start-up not counted. The read is compared at the same settings on both sides (preset
P1).

| CPU -> GPU | reading_room | workshop | arcade |
|---|---|---|---|
| Assembly and transfer table | 15.9 s -> 0.31 s, **51x** | 4.9 s -> 0.11 s, **45x** | 7.6 s -> 0.081 s, **94x** |
| Patches | 3.5 s -> 0.21 s, **17x** | 2.6 s -> 0.097 s, **27x** | 5.9 s -> 0.21 s, **28x** |
| Tau | 16.1 s -> 0.89 s, **18x** | 5.2 s -> 0.37 s, **14x** | 3.7 s -> 0.52 s, **7x** |
| Operator (the final sparse products) | 0.39 s -> 0.37 s, 1.1x | 0.12 s -> 0.28 s, 0.4x | 0.03 s -> 0.11 s, 0.3x |
| Kept relation | 10.7 s -> 0.38 s, **28x** | 10.5 s -> 0.26 s, **41x** | 2.3 s -> 0.15 s, **16x** |
| Iteration and correction | 3.2 s -> 0.038 s, **85x** | 1.7 s -> 0.009 s, **183x** | 1.4 s -> 0.006 s, **241x** |
| Read (P1) | 7.4 s -> 0.049 s, **151x** | 8.3 s -> 0.061 s, **136x** | 9.4 s -> 0.053 s, **177x** |

The CPU times of patches, tau and operator are the stage's wall time shared out by the CPU seconds summed in each
function. The more regular the work (rows, pixels), the higher the ratio.

## Limitations

- Each algorithm is implemented on the GPU on its own. A complete end-to-end GPU pipeline, with the stages handing
  their results to each other on the card, needs more work.
- Some steps do not do well on the GPU and use little of it; the final assembly of the operator is slower than the
  CPU on two of the three scenes.
- Even steps that are much faster than the CPU use the card poorly. The likely causes are the pattern of memory
  access, the use of shared memory and the grouping of work into warps.

## Layout

    src/
      renderer/    what one stage leaves on the card for the next
      front/       operator construction: the cut into cells, hand-over, transfer table, patches, tau, operators
      kept/        the kept relation, with the channels, the lamp end and the light maps it needs
      solve/       the iteration and the correction
      read/        the read: stages (kernels), host (launches), physics (estimators shared by host and device),
                   programs (OptiX)
    export/        the solved frame handed to the read
    host/          the files of the CPU program that this renderer changes or adds, in the CPU program's own layout
    reference/     the CPU program's pinned commit and the one patch that gives access to its data
    tools/         build, run, compare, profile
    tests/  docs/

The physics is written once, in headers that compile for the host and the device. The mathematics is the CPU
program's: the same estimators, weights, quadrature and thresholds; only traversal, data layout, the order of sums and
the split into kernels differ. Single precision is the highest precision anywhere, and the build fails on a `double`
(`tools/check_precision.py`).

## Build and run

Requirements: CUDA 13 and OptiX on an RTX card (architecture 86), and the CPU program's source at the commit in
`host/BOLT_COMMIT`.

    tools/make_export.sh host build/e2e 86 read_scene_fp32 scope_replay_fp32   # BOLT_REPO, NVCC, OPTIX in the environment
    tools/render_e2e.sh workshop 1920 1080 out/workshop.png                     # a scene in, a picture out, the stage table

`make_export.sh` lays `host/` over the CPU program's `cpp` folder and builds it with the device stages of `src/` and
the exporter of `export/`. `render_e2e.sh` runs the scene and prints one table with every stage's time and whether it
ran on the device or the host.

The read can also be built and run alone on a solved frame written as a container (`docs/format.md`):

    tools/make_reference.sh                                   # the pinned CPU program, single precision
    cmake -S . -B build/cuda && make -C build/cuda -j16
    tools/export_scenes.sh reading_room                       # the container of the solved frame
    build/cuda/read_gpu out/fe2/reading_room.bcu 1920 1080 --reader=flight --preset=P1 --picture=out/reading_room.gpu

## Checks

A picture is accepted against the CPU program's picture of the same scene and settings, not by eye:
`tools/e2e_check_npy.py` for a frame, `tools/compare_field.py` and `tools/compare_first_events.py` for the read's
intermediate data. Equality to the last bit is not the goal between CPU and GPU; a difference beyond rounding is a
fault to find, and no clamp or tolerance is added to hide one.

`docs/design.md` describes the read's method and how each of its steps was accepted.
