# tools

Every tool says its arguments in its first lines. By purpose:

## Build

| tool | what it does |
|---|---|
| `make_export.sh` | Builds the renderer's program |
| `e2e_sort_errors.py` | The errors of the one compile sorted by owner, one file a worker under OUTDIR (default out/orders/compile-errors/): every error with its |
| `solve_cuda12_shim.h` | Pre-included (nvcc --pre-include) by tools/make_export.sh when the CUDA toolkit is older than 13: the pinned solve code calls |
| `make_reference.sh` | The pinned CPU program for the read's checks |
| `make_export_patch.sh` | Writes reference/export.patch as the difference of reference/cpp from the pinned commit of the BOLT repository (read only) |
| `check_precision.py` | Fails when single precision is not the highest precision of our sources |
| `classify_promotions.py` | Classifies the -Wdouble-promotion warnings of a build log: those inside a call of a text output function and the rest |
| `double_in_objects.py` | Lists the functions of object files that hold double-precision SSE instructions, with the instructions |

## Run the frame end to end

| tool | what it does |
|---|---|
| `render_e2e.sh` | The end-to-end offline render: a scene in, a picture out, every stage that can be on the card on it |
| `e2e_try.sh` | For an owner who debugs a stage on the card |
| `e2e_once.sh` | The lead's one run of the merged tree |
| `e2e_tables.sh` | The one command (tools/render_e2e.sh) for each scene of the survey on the card with BOLT_LAMP_DEVICE=1 (the lamp stage: |
| `e2e_checks.sh` | The checks of the joined tree, one job for the scenes of the survey (default: two_lamps blog_mirror blog_spheres |
| `e2e_exit_check.sh` | What leaving a process without its exit does to its outputs |
| `solve_env.sh` | Source it, then call solve_env_off (no BOLT_ variable: the CPU path) or solve_env_final (the earlier device path's final |
| `solve_gpumem.sh` | Every 0.25 s the device memory (MiB, nvidia-smi) of ROOT_PID and its descendants; the last line of OUT_FILE is "peak MiB" |
| `e2e_frames.py` | A log of a process that rendered several frames (BOLT_E2E_FRAMES) cut at its FRAME_BEGIN lines into OUTPREFIX_K.log (K from 0) |
| `e2e_png.py` | A picture as a PNG, standard library only |

## Tables of an end-to-end run

| tool | what it does |
|---|---|
| `e2e_stages.py` | The stage table of one run, its rows laid end to |
| `e2e_boxes.py` | The stage tables of runs of tools/render_e2e.sh (WORKDIR: its folder of the scene, with frame.log and epochs.txt) folded into the nine |
| `e2e_memory.py` | The card's memory by stage for runs of tools/render_e2e.sh (WORKDIR holds frame.log with its SCOPE_CLOCK stamps and mem_samples.csv, the |
| `e2e_table.py` | The one table of a scene: the stages in order, their seconds on the card (DEVICE_DIR: a run of |
| `e2e_tables_md.sh` | The twelve tables (six scenes, both resolutions) from the runs of tools/e2e_tables.sh (RUNS: its OUTDIR, with |
| `e2e_final_tables.py` | One file of a resolution with all six scenes side by side: the stage's name, where it ran, and for each scene the seconds of |

## Compare pictures

| tool | what it does |
|---|---|
| `e2e_check_npy.py` | The frame's check of the one command's picture at 1920 x 1080 against the host program's |
| `e2e_compare.py` | Two pictures of read_scene, given by the path without the extension (A.ppm, the 8-bit picture, and A.npy, the radiance) |
| `e2e_compare_all.sh` | The pictures of the checks against each other, one line a pair (e2e_compare.py): c (the scope's program, the solve on the device) |
| `e2e_pictures.py` | GPU.npy:CPU.npy:REF.npy ...: for each scene the three radiance pictures (H x W x 3) as PNGs with the project's tone rule |
| `compare_pictures.py` | Compares two pictures (.npy of read_scene) of one scene: ratio of the means, the share of pixels whose relative |
| `compare_average.py` | The mean of 64 repetitions of both programs (out/table/avg_SCENE_READER_s0.npy and _s64.npy: the device's two sets; |

## Profile

| tool | what it does |
|---|---|
| `e2e_prof.sh` | The profile worker's prof6.sh (out/prof6/tools/prof6.sh) wired to the same build as tools/e2e_once.sh: the merged build's export folder |
| `nsys_summary.py` | From an Nsight Systems export, the read's GPU window (the first kernel to the last), the share of it in which a kernel runs |
| `ncu_table.py` | The numbers of single-launch Nsight Compute text reports (out/prof/ncu/*.txt), one line a file |
| `profile_lib.py` | Reads an Nsight Systems export (sqlite) of one run of read_gpu (the profiling build, whose raygen launches are named ranges) into a list of kernel |
| `profile_summary.py` | From the records of the profile (ROOT/A_flight_r1, B_flight_r4, C_ray_r1, D_clipped: the tables of run_round.py and their nsys exports; ROOT/sampler: |
| `profile_host.py` | The host's CUDA calls inside the frame of every run of the sets A, B, C and D: for each call name its count and the time the calls took (the sum of th |
| `profile_ncu.py` | From the nsys records of ROOT (A_flight_r1 and C_ray_r1, reading_room, workshop and arcade), the list of the kernels that take 2 % or more of the fram |
| `profile_tail.py` | For every scene of the sets A, B and C, the last stretch of the frame: from the first launch of the tail raygen (the walk of the last lines) to the la |
| `ray4_ncu.py` | Ncu of the largest launch of the five kernels that take most of the frame at g = 4 (Ray, shell 2) in reading_room and arcade, from the nsys records of |
| `ray4_summary.py` | From the records of ROOT (g1, g2, g4: run_round.py of Ray at those g; census: the census build's logs; sampler: the hardware sampler at g = 4; ncu: th |
| `walk_counters.py` | Sums the "walk counters" and "walk histogram" lines of a run of the counting build (BCU_WALK_COUNTERS; one pair of lines a |
| `pair_stats.py` | The pencil pair counters of a private instrumented build (the PAIRSTAT lines of its last print), as the shares asked for in out/PROFILE.md |

## The read alone: containers, runs, checks against the CPU

| tool | what it does |
|---|---|
| `export_scenes.sh` | The container, the CPU's Field picture (.fld), the first events (.fe) and the direct term (.dd) of each scene at |
| `export_direct.sh` | The CPU's direct light at the camera events of each scene at 480 x 270 (out/fe2/SCENE.dd), one after |
| `make_references.sh` | The CPU's pictures of each scene at 480 x 270 in out/ref (the pinned program, 25 threads, memory guard): |
| `run_read_scene.sh` | One read_scene run at 480 x 270 with the defaults, under the |
| `run_table.py` | The one test of the GPU read |
| `run_round.py` | Measures a state of the read the same way every time |
| `run_hd.py` | Read_gpu --profile at 1920 x 1080 of every scene with the four readers (flight g2, flight g1 |
| `check_bcu.cu` | Check_bcu FILE.bcu [--device=N]: loads the container on the device, copies every section back and compares it |
| `bcu_read.py` | Reads sections of a .bcu container into numpy arrays (checks and comparisons by hand): bcu_read.Container(path)[name] |
| `make_format_doc.py` | Writes the section table of docs/format.md from the `meta.spec` section of containers |
| `field_dump.py` | Reads the CPU's Field dump (export_read --field-dump): the picture, the path bits and the first cell of every pixel |
| `compare_field.py` | Compares the GPU's field picture with the CPU's (export_read --field-dump, read_gpu --picture) |
| `compare_first_events.py` | The map of first events of the camera lines, the CPU's against the device's |
| `compare_direct.py` | Compares the GPU's direct term of the camera events with the CPU's (export_read --direct-dump, read_gpu --direct) |
| `direct_faults.py` | The events whose direct term differs from the CPU's (out/fe2/SCENE.dd against out/table/SCENE.gd), by cell, piece and side |
| `compare_shares.py` | The per-job shares of the ramp's own-shadow stage of two builds (written under BCU_DUMP_SHARES: blocks of n, n keys, n shares) |
| `dump_shares_patch.py` | Adds to a copy of src/stages/direct.cu the writing of every own-shadow job's share (collected where the source has -DBCU_DUMP_SHARES; key: a hash |
