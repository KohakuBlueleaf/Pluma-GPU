# cpp

The implementation of Pluma in C++ on the CPU, written from the mathematics:
[`docs/formulation.md`](../docs/formulation.md) is what is computed and
[`docs/implementation.md`](../docs/implementation.md) is how each stage computes it and by
which identity it is checked. It is made to be right and to be read; every stage has one
realisation.

In the code the project goes by its short internal name, `bolt`: the namespace, the include folder and the build options
(`BOLT_...`).

## The chain

The program has three parts: a **front end**, the **unified cell** and a **back end**.

    front end (one folder a kind of cell)    frontend/handmade, triangles, formula,
                                             analytic, emitter, empty, medium, table
                                             (frontend/common: what several kinds share)
          -> unified cell (the boundary type)  unified
          -> back end (unified cells to pixels)
               backend/interface -> empty -> assembly -> carry -> channels -> solve -> lamp -> read
               backend/frame    the one entry that runs the stages above in their order
               backend/pencil   the regular lines of a camera or a light, used by lamp and read

A kind of cell reads its own content (a formula, a mesh, a table, ...) and produces a unified
cell; the back end sees only unified cells and never includes the front end (checked by
`tools/backend_includes.py`). The shared base under both is `core`, `geometry`, `io`, `material` and
`scene`.

`pathtracer` is the reference path tracer and its stored reference of a scene: the control (path
tracing over all surfaces), the traced estimator through the cells, the light particles and their
count by entry, the stored reference and the caustic's truth. It is the truth the new chain is held
against. Nothing in `src/` or `include/` outside `pathtracer/` includes it, and no library of the new
chain links it. What uses it, from outside `pathtracer/`:

- the programs `reference_variants` and `ray_form_truth` (area `backend/carry`) and `fog_kind`
  (area `frontend/medium`): they take their pictures and tallies from the path tracer
  (`pathtracer/control.hpp`, `world.hpp`, `estimator.hpp`) and from the stored reference of a scene
  (`particles.hpp`, `reference_scene.hpp`, `reference_store.hpp`).

`pathtracer/optix/` (CMake option `BOLT_WITH_OPTIX`, off by default; `-DOptiX_INSTALL_DIR=<the OptiX SDK>`) realises the
control's estimator on NVIDIA GPUs with OptiX, in single precision on the device: the same estimator and the same keyed
numbers as the CPU control, so a picture of the same samples agrees with `render_control` to single precision (the
certificate: `render_control_optix` against `render_control.fp64` on the same samples). It is built on the single-precision libraries: the sums
are single precision too (a launch's samples of a pixel are added as differences to the mean of the first launch, the launches' partials
are added as compensated sums of two singles, and the spread is the sum of the squared differences to the mean). The program
`render_control_optix` takes the arguments of `render_control` that it can (`--batch`, `--first-sample`, `--roulette-from`, `--events`,
`--device`) and writes the batch files with `BASE_m2.npy` (that sum of squared differences) where `render_control` writes
`BASE_sumsq.npy` (and `BASE_roulette.txt`); `read_combine` adds both kinds, and the CPU's, with compensated sums. It refuses by name a
scene it does not read (a medium, a transmitting surface other than the smooth dielectric, more than 8 lamps without
geometry). The device module is found at the path the build compiled in, or at `BOLT_OPTIX_PTX_FILE`.

The device programs are built as five modules (variants), each holding a set of features of a scene: the law (smooth-shaded
normals, the rough laws, the clear coat), textures, sharp events (mirrors, smooth dielectrics), partial coverage, lamps
without geometry, plane-mates. The host reads the features from the scene and loads the first variant that holds them (it
prints which); the variants and what they hold are listed in `cpp/src/pathtracer/optix/CMakeLists.txt`, and the design is
at the head of `device_programs.cu`. A picture is the same in every variant that holds the scene's features (bit for bit).
The rate, in segments a second on one RTX 3090 (steady launches, N = 3), at 960 x 540 and at 1920 x 1080:

| variant | holds | scenes | 960 x 540 | 1920 x 1080 |
| --- | --- | --- | --- | --- |
| 0 | none | `enclosure`, `big_lamp`, `slit`, `small_lamp`, `three_rooms`, `two_boxes`, `two_lamps` | 1.4e9 to 1.7e9 | 1.3e9 to 1.7e9 |
| 32 | plane-mates | `steps`, the dining room's two views | 1.0e9 to 1.3e9 | 1.0e9 to 1.2e9 |
| 33 | law, plane-mates | `blog_bleed`, `blog_ladder`, `blog_nextroom` | 4.9e8 to 5.0e8 | 4.4e8 to 4.6e8 |
| 37 | law, sharp events, plane-mates | `blog_mirror`, `blog_spheres` | 3.7e8 to 4.6e8 | 3.4e8 to 4.2e8 |
| 63 | all | `workshop`, `reading_room`, `arcade` | 1.9e8 | 1.7e8 to 1.9e8 |

The property programs of the reference path tracer (a furnace, an invariance, the particles' ledger, a medium's
furnace; `apps/pathtracer/properties/`) are in "Property programs" below.

### Folders

Each folder is `include/bolt/<path>/` and `src/<path>/` (the two trees mirror each other); the
line says what the folder holds, from its headers.

| folder | holds |
| --- | --- |
| `core` | vectors, colours, the frame of a face, the direction squares, the keyed random numbers, the monotone slope limiter, the one real type (`Real`) and the numerics table |
| `geometry` | polygons in a plane (clip, intersect, area, point in polygon), a plane with its own coordinates, convex regions, rays against regions, an index over regions, the slice of closed meshes by a plane |
| `io` | arrays and pictures written to files and read back (`.npy`, `.ppm`) |
| `material` | the laws of the materials as pure functions: the glTF model's law (GGX), the smooth dielectric, the clear coat, the normal map, opacity, shading normals, and the homogeneous medium |
| `scene` | the scene as every stage sees it (surfaces, materials, regions, the camera), the lamps and the sky, textures, and the scenes themselves. `include/bolt/scene/` holds its public headers; `src/scene/` holds the flat files (`named_scenes`: the one place that knows every name; the toy scenes; the regions, the lamp and material rules, the walk cut, `transform_scene`) and four sub-folders: `rooms/` (the scenes of `scenes.hpp`, a family a file: basic, lamp, shaped-region, sharp, fog, rough, glass, fault-page, shading and grid rooms, and their registry), `kit/` (the scene kit: its builder `kit.hpp`, its scenes by family, `complex/` for the reading room, the arcade and the workshop with their parts, and the glTF writer the kit uses), `gltf/` (the glTF loader by stage: the node transforms, the materials, the lights and the camera, the geometry, the load; the document, the JSON reader and the regions file) and `image/` (the PNG and JPEG decoders, inflate, the PNG writer) and `toy/` (the toy scenes, a family a file, with their closed forms and their measure). The rule of the kit, a relation between regions (stated at the head of `kit/kit.hpp`): a face two regions share is one number, written by one expression on both sides |
| `unified` | the unified cell (the boundary type): abilities, callbacks, declaration, geometry, entries, field part, ray part, ray share, source, storage, legality, and the framework's builder of a field part |
| `frontend/handmade` | the hand-written unified cells (operators written by formulas on a box) and the arrangements of them, so that the back end can be tested before any kind exists; they are not kinds of the front end |
| `frontend/triangles` | the cell contract (ray form) and the kind of cell made of triangles: ownership, blocked set, footprint, primitive tests, a scene as unified cells |
| `frontend/formula` | the cell in its mathematical form: the triangle kind's cell, for every surface material, with its field part by the document's formula (EXT-SYS), (MATFORM) |
| `frontend/analytic` | the kind of cell whose surfaces are given by a formula and traced exactly, with no triangle: a plane or a sphere inside a convex region |
| `frontend/emitter` | the kind of cell that is only a source: a convex region with a black body that emits from a part of one face or from its volume |
| `frontend/empty` | the empty space as a unified cell, with its sources: the scene's lamps without geometry, its sky, the environment map |
| `frontend/medium` | the kind of cell made of a homogeneous medium filling a convex region |
| `frontend/table` | the kind of cell that is only a table: an operator given on its own bins, with no ray part |
| `frontend/common` | what the kinds that stand on a convex region share (analytic, emitter, table): the region as unified geometry and the geometric questions a ray part asks |
| `backend/interface` | faces, parts, open supports, position pieces, entries, the hand-over across a shared part |
| `backend/empty` | the empty space's table by geometry |
| `backend/assembly` | the assembled scene: the cells' entries, the global numbering, the hand-over, the table |
| `backend/carry` | the carrier (a world line from one unified cell to the next), the rays-only walk, the table-only ray part, transmittance of a segment through the cells |
| `backend/channels` | the stored cell-to-cell step of a line, by bundle (the next cell of a line) |
| `backend/solve` | the solve of the field on unified cells: the cells' operators on the entries, the transport between cells, the entry relation, the coarse level, the structurally dark unknowns, what an entry cannot hold |
| `backend/lamp` | the lamp side: the right-hand side of the field equation from the sources, the lines of a source, the entry relation by lines, the points of an emitting piece, the particle tally (the truth of the lamp side) |
| `backend/read` | the read of the solved field to pixels: the reader, the camera as a pencil, the gather, the direct light by connection and by the lamps' maps, the reconstruction, the boundary rule between field and rays, the comparison of two pictures |
| `backend/frame` | the back end's frame and its one entry: unified cells to the solved field, each other operation a stage once before or once after the loop; the registry of named products, the cost by stage, the deferred correction |
| `backend/pencil` | a pencil of regular lines (the camera's, a light's) and its visibility map, by lines and by raster of the lent triangles, and the look-up in it |
| `pathtracer` | the reference path tracer: the control (path tracing over all surfaces), the traced estimator through the cells, the light particles and their count by entry, the stored reference of a scene, the caustic's truth |
| `apps/common` | what the programs share: the launcher (`--dtype`); the reader of the arguments (`arguments.hpp`: the order of a command line, and every argument a program does not take refused); the read programs' keys (`read_keys.hpp`: the key table, the parsing and the refusals) and frame (`read_frame.hpp`: the scene cut into cells, solved once, the read's inputs and options); the toy scenes' expected lines (`toy_expected.hpp`); the stage log (`progress.hpp`); the `cam=` key (`camera_key.hpp`) |

A module is `include/bolt/<path>/` and `src/<path>/`. `apps/<path>/` holds the programs of that
module, one a stage, and `apps/<path>/properties/` its property programs (below); `apps/common/` holds what several
programs share (their scenes included); `checks/material/` holds the implementation checks of the material laws
(`tools/backend_includes.py` keeps the layering rule of the back end); `cmake/bolt.cmake` the build functions; `configs/` an
example of a numerics file; `examples/` a script that reads one scene under several solver settings.

Where things go: a new kind of cell is a folder `frontend/<kind>/` (it produces unified cells; the
build finds it by its folder); a new stage of the back end is a folder `backend/<stage>/`, which
includes `core`, `geometry`, `io`, `unified` and other back-end folders only. Each module has its
own build list, `src/<path>/CMakeLists.txt`, naming the module (`bolt_module`), its checks
(`bolt_check`) and its programs (`bolt_app`); a new area other than a kind is added to the list
of areas in `CMakeLists.txt`.

## Programs

Every program is registered by `bolt_app` in its area's build list. A program is built for both real types (see
Build and run) and writes under `cpp/out/`. The table is ordered by the chain: the base, the front end's kinds, the
back end's stages, then the reference path tracer. The usage column is what the program itself prints when it is
given an argument it does not take (`tools/key_table.py --programs` writes it into this table, so it is the
program's own text); every program takes `[--dtype=fp32|fp64] [--numerics=FILE]` before it, in that order, and ends
with the exit codes of "Build and run". The programs that take `key=value` pairs and name a "key table" share the
keys of `apps/common/read_keys.hpp` (below). The last column marks the programs outside `pathtracer/` that use it
(`uses pathtracer`).

| program | area | what it does | usage | chain |
| --- | --- | --- | --- | --- |
| `base_colour_view` | `scene` | the base colour of the surface seen at each pixel: a picture of a scene's textures laid on its surfaces, with no lighting and not through the path tracer | `SCENE WIDTH HEIGHT` | |
| `render_scene` | `frontend/triangles` | a scene through the new back end: cut into regions, each a cell of the triangle kind, then assemble, operators, lamp side, solve, differences and the read: the picture | `SCENE WIDTH HEIGHT [e [g [samples]]] [key=value ...]` | |
| `legal_scene` | `frontend/triangles` | every cell of a scene as an operator alone: the unified cells made as `render_scene` makes them, assembled, and `legal()` run on each; no picture, no read, no solve | `SCENE [key=value ...]` | |
| `furnace_faces` | `frontend/triangles` | the furnace identity of a scene by face, no camera and no read: the particles' flux across every face is the face's measure | `SCENE [key=value ...]` | |
| `render_analytic` | `frontend/analytic` | the whole chain on a hand-made room whose cells are replaced by the analytic kind, read at three boundaries, each against the rays-only picture of the hand-made room | `ROOM WIDTH HEIGHT [key=value ...]` | |
| `render_emitter` | `frontend/emitter` | the whole chain on a floor or a room under an emitter box (surface or volume), each read against the rays-only truth | `LAYOUT KIND WIDTH HEIGHT [key=value ...]` | |
| `render_sources` | `frontend/empty` | the whole chain on an arrangement under the empty space's sources (point, spot, directional, constant, map, sky), each read against the rays-only truth | `LAYOUT SOURCES WIDTH HEIGHT [key=value ...]` | |
| `fog_kind` | `frontend/medium` | the medium kind of cell in the room under the lamp against its references (the reference path tracer's picture of the scene `fog`, the hand-written scattering box), through the frame and the read | `WIDTH HEIGHT SAMPLES [key=value ...]` | uses pathtracer |
| `render_table` | `frontend/table` | the table kind in a scene: the hand-made room's floor tabulated on its own bins into a table cell, the whole chain on that room and beside it on the hand-made room | `WIDTH HEIGHT [table_only] [key=value ...]` | |
| `interface_dump` | `backend/interface` | the scene's interface (faces, parts, pieces, entries, the hand-over) written to files | `SCENE n K [m] [OUT]` | |
| `empty_table` | `backend/empty` | the empty space's table by geometry, from the interface's files alone, written to files | `SCENE n K [OUT [s [c]]]` | |
| `trace_handmade` | `backend/carry` | the rays-only walk on a hand-written arrangement: every operator followed by lines alone, the truth the other stages are held to | `NAME WIDTH HEIGHT SAMPLES [N K]` | |
| `arrangement_legal` | `backend/carry` | the legality of every cell of a hand-written arrangement, as the arrangement gives them, on their own entries | `NAME` | |
| `ray_form_truth` | `backend/carry` | the cells' ray form against cell-free particles, by face, no camera and no read (the cell-free side is read from a stored reference) | `SCENE [key=value ...]` | uses pathtracer |
| `reference_variants` | `backend/carry` | the path tracer's own picture of the scenes the hand-written arrangements are held to (a program that knows nothing of unified cells) | `NAME WIDTH HEIGHT SAMPLES` | uses pathtracer |
| `solve_truth` | `backend/lamp` | the solve against lamp particles on a scene, with no read-out: one table of rows, each independent of the others | `SCENE [key=value ...]` | |
| `pencil_camera` | `backend/pencil` | use (a): the map of a scene from its camera by both realisations (by lines, by raster), the comparison and the counts Keys: `glass=1` (the scene's glass is traced), `tag=NAME` (added to the file names). | `SCENE WIDTH HEIGHT [glass=...] [tag=...]` | |
| `pencil_light` | `backend/pencil` | use (b): a point light's, a spot's or a directional light's pencil, and the lit-or-shadowed picture at the camera's first hits by the map's look-up against the general path Keys: `light=point\|spot\|directional` (default point), `pos=x,y,z` (default: in front of the brightest emitter), `dir=x,y,z` (the way a spot points or a directional light travels), `outer=DEG` (a spot's outer angle, default 40), `size=N` (the lattice side, default 128), `glass=1`, `tag=NAME`. | `SCENE WIDTH HEIGHT [glass=...] [size=...] [tag=...] [light=...] [pos=...] [dir=...] [outer=...]` | |
| `pencil_lamp_end` | `backend/pencil` | use (c): the power a light's regular lattice lays on each piece its lines meet first, by the map against the same by lines Keys: `light=point\|spot\|directional` (default point), `pos=x,y,z` (default: in front of the brightest emitter), `dir=x,y,z` (the way a spot points or a directional light travels), `outer=DEG` (a spot's outer angle, default 40), `size=N` (the lattice side, default 128), `glass=1`, `tag=NAME`. | `SCENE WIDTH HEIGHT [glass=...] [size=...] [tag=...] [light=...] [pos=...] [dir=...] [outer=...]` | |
| `render_unified` | `backend/read` | the whole chain on a hand-written arrangement: assemble, operators, lamp side, solve, then the read for every boundary of a list, beside the rays-only truth's picture | `ARRANGEMENT WIDTH HEIGHT [e[,e...] [g [samples]]] [key=value ...]` | |
| `read_scene` | `backend/read` | the read of a scene by carriers: the scene cut into cells, the field solved, the camera read by look-up or by lines, with the predicted size of each class of error per pixel | `SCENE WIDTH HEIGHT [key=value ...]` | |
| `compare_field` | `unified` | compares two builder products written by `read_scene field=DIR`, cell by cell: the blocks, the exits by line key, the losses, and the flux of each column against 1; status 0 when the structures agree (and the values within `tol`) | `A B [tol=REL]` | |
| `read_bench` | `backend/read` | the bench of the read's forms: one frame built and solved once, the read made on it many times, one setting each | `SCENE WIDTH HEIGHT ref=SETTING list='SETTING;SETTING;...' [box=x0,y0,x1,y1]` | |
| `read_combine` | `backend/read` | the batches of a reference read made apart (`read_scene batch=B read=lines`) averaged into one reference with its standard error by pixel | `WIDTH HEIGHT OUT_BASE BATCH_BASE [BATCH_BASE ...]` | |
| `read_stats` | `backend/read` | the statistics of one configuration: R runs of `read_scene` with different `batch=` against the reference's batches, read by pixel | `WIDTH HEIGHT OUT_BASE prefix=P count=R [first=0] ref=BASE [tag=TEXT]` | |
| `read_table` | `backend/read` | error against cost beside path tracing: for a list of pictures with their cost files, the error against the reference split by scale | `WIDTH HEIGHT ref=BASE [lowpass=4] pic=LABEL:BASE ...` | |
| `render_control` | `pathtracer` | the control: path tracing over one list of all surfaces; SCENE is any name or a glTF path, `cam=ex,ey,ez,tx,ty,tz,fov[,v]` sets the camera, `--events=N` ends the walk after N surface vertices (an option, off by default: 0, no cap; a path of the control counts every scattering, so a cap of 8 loses 0.4 to 1.8 % of the light and the reference must be the truth), `--roulette-from=N` lets the first N events of a path never end by the unbiased roulette (default 3), and `--batch=BASE --first-sample=N` writes a batch (`BASE.npy`, `BASE_sumsq.npy`, `BASE_samples.txt`) that `read_combine` adds up with the others into a reference | `[--progress=SECONDS] [--batch=BASE] [--events=N] [--first-sample=N] [--roulette-from=N] SCENE WIDTH HEIGHT SAMPLES [ROW0 ROW1] [cam=...]` | |
| `render_traced` | `pathtracer` | the traced estimator: the control's estimator with every ray followed through the cells | `SCENE WIDTH HEIGHT SAMPLES [cam=...]` | |
| `control_segments` | `pathtracer` | the control's segments a pixel at a number of samples (continuation and shadow rays apart), for a cost line; takes `cam=` as `render_control` does | `SCENE WIDTH HEIGHT SAMPLES [cam=...]` | |
| `stage_times` | `pathtracer` | the time of each stage of a reference picture and the walk's count of segments and primitive tests | `SCENE WIDTH HEIGHT SAMPLES [cam=...]` | |
| `render_reference` | `pathtracer` | the reference picture: the traced estimator with each pixel's standard error | `SCENE WIDTH HEIGHT SAMPLES [cam=...]` | |
| `render_reference_caustic` | `pathtracer` | the reference with the caustic's truth: the traced estimator without the family seen directly, plus that family by light tracing | `SCENE WIDTH HEIGHT SAMPLES PARTICLES [cam=...]` | |
| `rough_entry_truth` | `pathtracer` | a third count of the flux by entry (the adjoint count, by the path tracer's own estimate) and the weights of the rough law's draw | `SCENE [key=value ...]` | |
| `reference_store` | `pathtracer` | makes the reference of a scene once: the cell-free particles' crossings of every region face, written to a store that the other programs read | `SCENE OUT [particles=N] [batches=B] [first=F] [key=value ...]` | |
<!-- END programs -->

## Property programs and implementation checks

Verifying content is of three natures, kept apart (`../CLAUDE.md`): implementation checks, property checks and toy
experiments. A **property check** is a program under `apps/<path>/properties/` that measures and prints a property that
holds for every scene of a class and ends with status 0 when it ran: it is read as numbers, it is not a test and not in
`ctest`. (A **toy experiment**, a small scene with a closed-form expectation, is a scene of `src/scene/toy/`: see "The
scenes".) The property programs (built for double precision only, as `bolt_property` in the build list, with no launcher, and only with `-DBOLT_RESEARCH_FP64=ON`):

| program | area | the property it measures |
| --- | --- | --- |
| `furnace` | `pathtracer/properties` | the furnace: a room whose every surface emits Le and reflects rho gives Le (1 - rho^N) / (1 - rho) at every pixel of the control and of the traced estimator, and by next-event estimation within noise |
| `invariance` | `pathtracer/properties` | a scene scaled by 10, turned by 37 degrees and shifted gives the same traced and control picture with the same keyed numbers |
| `direct_forms` | `pathtracer/properties` | next-event estimation and the walk's own form of the direct light are one integral, on every scene |
| `environment` | `pathtracer/properties` | the sky furnace and the traced = control identity, each path by path with the roulette off and as the picture's mean with the roulette on (within 4 standard errors); the environment's particles' ledger; prints FAIL where a line does not hold |
| `medium` | `pathtracer/properties` | the furnace with a block of medium inside is exact (path by path with the roulette off, as the picture's mean with the roulette on, within 4 standard errors) and sees the medium's albedo; the particles' ledger on fog; prints FAIL where a line does not hold |
| `glass_control` | `pathtracer/properties` | a clear glass ball or an attenuating slab in a furnace shows F + (1 - F) c at every pixel; the three forms of the direct light agree |
| `frosted_control` | `pathtracer/properties` | the frosted dielectric in a furnace tends to the smooth law as the roughness falls and loses only what the microfacets shadow |
| `rough_control` | `pathtracer/properties` | a ball of the metallic-roughness law in a furnace shows the law's directional albedo (the quadrature of `include/bolt/material/rough_quadrature.hpp`) |
| `shading_control` | `pathtracer/properties` | smooth-shaded balls in a furnace: a Lambert ball shows rho (1 + cos tau) / 2, a mirror ball k |
| `furnace_crossings` | `pathtracer/properties` | the furnace of crossings: a closed room whose every surface reflects rho and emits E, with a perforated plate, a half-covering sheet, glass blocks or a glass ball standing in it, reads E / (1 - rho) at every camera line; the picture's mean with its standard error and the worst 8 x 8 block against it, by next-event estimation and by the walk's own form of the direct light |
| `particles_ledger`, `particles_ledger_glass`, `particles_ledger_rough` | `pathtracer/properties` | the light particles' ledger closes (emitted = absorbed + sink + cut, and per region), on the diffuse and mirror scenes, the glass scenes, the metallic-roughness scenes (`ledger_scene.hpp`: the three could be one program) |
| `particles_laws` | `pathtracer/properties` | the flux across a face counted by the particles equals the adjoint estimate of the path tracer, law by law |
| `ownership` | `frontend/triangles/properties` | on every scene, plain and moved by a scale and a rigid motion, the pieces of a triangle sum to its area and every point has one owner |
| `solid_angle` | `frontend/triangles/properties` | next-event points uniform in the solid angle of a triangle: the mean of cos x solid angle is the projected solid angle by its closed form |
| `patch_reconstruction` | `frontend/formula/properties` | the formula kind's surface reconstruction (a patch is read by its own mean and slope): conservation on every patch of a built-in scene, a constant and an affine field by class of stencil, the three counter-examples of a limiter and random affine data; prints FAILED where an identity does not hold |
| `unified_convergence` | `frontend/handmade/properties` | the field part of a hand-written diffuse slab built with 18 to 15488 lines converges as the lines grow |
| `interface_rigid_motion` | `backend/interface/properties` | a configuration scaled by 10, turned by 37 degrees and moved has the same pieces, entries and hand-over; so has the scene given as cells each in its own frame |
| `landing_properties` | `backend/empty/properties` | exact fixed-direction checks of the empty space's landing: a normal projection from one face to a parallel receiving face keeps each piece's area and position moment (no table, quadrature, solver or scene) |
| `hand_over` | `backend/assembly/properties` | between unequal grids with one cell turned, the hand-over's columns and rows sum to 1, the table's columns plus the sink sum to 1, and its weighted reciprocity is measured; a linear field treated as uniform over each piece has an error that falls as the bins are refined |
| `empty_table_properties` | `backend/empty/properties` | the empty space's table: the column of every exposed out-entry plus its sink is 1, the weighted reciprocity and the rows for uniform radiance as the table's parameter c is refined, the difference against dense lines, and invariance under scale, rotation and motion |
| `lamp_side` | `backend/lamp/properties` | the lamp side against closed forms (a diffuse slab under a point light: S = rho I Omega; under an environment: S = rho L pi A) with the lines' own scatter, and its ledger of the emitted power |
| `slab_closed_forms` | `backend/carry/properties` | the rays-only walk's picture of a diffuse slab under a point light and under a constant environment against the closed-form radiance |
| `closed_room` | `backend/read/properties` | a closed room with a constant in-field L0 and no source: every pixel is rho L0, at e = infinity and at e = 0.02 |
| `source_ledger` | `backend/solve/properties` | the whole source's energy into the field: sink, absorbed, cut, lost, unresolved before and in the field add up to the emitted power |

The back end's property programs (the last seven rows) print every statement as one line `statement | condition: ... |
measured: ... | theory: ... | error: ...` (`apps/common/property_line.hpp`) and judge nothing; the others print their numbers in
their own form (some still end a line with `ok` or `FAIL`: the word is a mark of the measurement, not an exit status). An **implementation check** holds an implementation to a closed form or a quadrature, and
is a program under `checks/<path>/` registered with `bolt_check` and run by `ctest`: the material laws (`medium_law`,
`rough_law`, `glass_law`, `frosted_law`, `opacity_law`, `clearcoat_law`, `shading_law`, `normal_map_law`, in
`checks/material/`: reciprocity, energy and the sampling density against quadrature).

## Build and run

What is needed: Linux, a C++20 compiler with OpenMP, CMake 3.22 or newer, and nothing else (the
code uses the standard library and OpenMP only; `cpp/CMakeLists.txt` requires OpenMP and sets
`-Wall -Wextra -Wpedantic`). From the root of a clone:

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
    cmake --build cpp/out/build -j 8

The default build is single precision, the type of use: every library and program as `NAME.fp32`, with the launcher
`NAME` and what the programs need to run. It holds no implementation check and no property program (they are
double-precision programs). Double precision is for research and is built only when asked for; the checks and the
property programs are built and run so:

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release -DBOLT_RESEARCH_FP64=ON
    cmake --build cpp/out/build -j 8
    ctest --test-dir cpp/out/build

The option adds the libraries and programs as `NAME.fp64`, the property programs and the implementation checks
(`ctest` runs the checks). A single program is built with its target, for example
`cmake --build cpp/out/build --target read_scene`. The programs are in the build folder, `cpp/out/build/`. On 8 cores
the target `read_scene` (with the libraries it needs) builds in about 3 minutes in the default build (about twice as
long for both types) and the whole tree in about 7 minutes, with no error and no warning (measured from a clean clone
of the tracked files, with other work running on the same machine).

`NAME` is a launcher: `NAME --dtype=fp32|fp64 ...` (default `fp32`) runs the type asked for, and a type that was not
built is said so (with the option to build it) and the exit is non-zero; no program runs in another type than the
one asked for or retries in one. `--numerics=FILE` (the first argument of the program, after the launcher has taken
`--dtype`) sets thresholds; the single-precision thresholds are the program's own defaults and need no file, and
`cpp/configs/numerics_fp32.txt` is those defaults as a file, an example to copy and edit. The order
is `NAME [--dtype=...] [--numerics=FILE] POSITIONAL ... [key=value ...]`; an argument a program does not take (an option out of its place, an unknown key,
a positional argument too many) is refused with one sentence, never ignored (`apps/common/arguments.hpp`).

**Exit codes.** Every program ends with one of four: 0, it ran; 2, an argument it does not take was refused (above);
3, `PROGRAM: refused: <sentence>`, the input was refused (a scene that is not a legal framing, a file that is missing,
a name that is unknown), with the stage the program was in; 4, `PROGRAM: failed: <sentence>`, anything else that went
wrong, and `out of memory under the memory limit` when memory ran out (a run under `ulimit -v`). A program never ends
in an abort: `apps/common/entry.hpp` wraps the body of every program. The usage text of every program says the codes.

Outputs go under `cpp/out/`, which is not tracked.

**Layout of the code.** The layout is the formatter's: `.clang-format` at the root states the style the tree already has
(4 spaces, braces attached, the namespace's content indented, `T* p`, 120 columns, includes never reordered) and
`tools/format.sh` runs it over every tracked `.cpp` and `.hpp` of `cpp/` outside `cpp/checks` (`tools/format.sh --check`
lists the files that depart from it and changes none). The sources are formatted with clang-format 23.1.5; another major
version may format a few lines differently. `cpp/checks` is not formatted.

### From a clean clone to a picture

The program `read_scene` reads a scene by carriers: it cuts the scene into cells with the front
end, solves the field with the back end, and writes the picture. From the root of a clone:

    cmake -S cpp -B cpp/out/build -DCMAKE_BUILD_TYPE=Release
    cmake --build cpp/out/build --target read_scene -j 8
    cpp/out/build/read_scene room 160 90

The usage is `read_scene [--dtype=fp32|fp64] [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]`; with no argument
it prints the usage and the whole key table below. `SCENE` is a scene name (next section) or the
path of a glTF file (`.gltf` or `.glb`, with a `.regions` file of the same name beside it);
`WIDTH` and `HEIGHT` are the picture's size in pixels. The program says when each stage begins
(`[seconds] begin: ...`), prints the counts of the run, and ends with one `SUMMARY` line that
carries every key that changed the result. Small scenes to start with: `room`, `small_lamp` and
`open_sky`.

**A finite lamp launched by its lines.** A frame with one finite lamp that has both its field form and its lines,
and where a mirror or glass part can receive its light, launches the lamp by its lines (position and direction
drawn together) instead of laying its field form; the lamp's light still enters the solve once. The count is the
largest balanced lattice of `p x p` positions and `lampd x lampd` directions, with `p` at most `lampd`, that has no
more lines than the scene has entries. It is a budget for the lines, not a bound on the error. The frame keeps the
usual way (the field form) when it has a sky or another source, when `lamp`, `sources=rays`, `share` or `kind=lines`
is given, when `reader=direct` is among the readers, or when no such part can receive the lamp's light. The lamp end's
line in the stage table says when the lamp was launched by its lines; the read's maps are made as before. Compare
readers on one frame only: a frame launched by lines and a frame that is not are different frames.

**Four observations of one solution** (`read=lookup`, [implementation, READ2](../docs/implementation.md)).
`reader=ray` expands the camera event once. `reader=field` reads its unexpanded row, including
emission, and keeps discrete continuations. It applies a spatial fit on eligible surfaces;
`reader=field spatial=0` gives the raw read without this fit, leaving `recon` unchanged.
`reader=hybrid` combines two estimates of the same light on certified receivers: a
reconstructed field and a direct connection with a partly fitted continuation. These weights
are not the physical fractions of ray and field light. The fit can introduce bias.

`reader=flight` (First-Flight Read, default) uses `g=2 reps=1 shell=1`. To increase quality,
try `read_scene room 960 540 g=4 reps=4`. The direction lattice has `g` samples per side;
`reps` repeats the observation with fresh draws on the same camera lattice and solution.
Where the cell and tagged relation provide the partition, it adds a direct connection,
the complementary field and the turned-line contribution **at the same event**. An unchanged
pass is not a scattering event. The partition excludes deposits represented by the live lines;
a full-field shell proxy is not used on those lines. At eligible primary receivers, one
existing direction sample also measures the broad response along that line. An area-weighted
estimate of its difference from the complementary field corrects only that field, not the
direct connection or the turned-line contribution. This adds row reads and spatial work,
not another lattice. The reconstruction depends on visible samples and can introduce bias.
Use `eshare=0` (default) for the separated tail. Without a usable partition the ordinary
transport expansion remains available. `chart=0` and `chart=2` are diagnostic ablations,
not quality presets.

Ray and Hybrid use `push=1 gather=split leaves=0` and default to `g=2 gd=1 lobes=1 shell=2`.
For example, `reader=hybrid g=4 shell=1` changes the fallback ray rule, not the fit.
Field takes `push=0` and no gather. All four default to `order=2 reps=1`.
Compare them on one solve, with Ray as the reference setting (not a ground truth):

    cpp/out/build/read_bench room 160 90 ref=reader=ray 'list=reader=field,spatial=0;reader=field;reader=hybrid;reader=flight'

The bench writes `room_bench_ref.npy` and numbered pictures in list order (`room_bench_1.npy`
is the raw Field read here), their signed differences and `room_bench_table.txt`. Give frame keys
outside the settings. To include `reader=direct` with other readers, give `order=0` there.

**Compatibility.** Without `reader`, `g`, `gd`, `lobes`, `shell`, `lat` and `reps` alone
keep Flight selected. Use `reader=hybrid` to select Hybrid explicitly. Specifying `push`,
`gather`, `leaves` or a raster control (`gk`, `gr`, `gm`, `gform`, `gdetect`, `nodes`) keeps the old lookup
defaults. In particular `push=0` does not add a spatial fit, `gather=split` defaults to
`leaves=1024 shell=1 gd=4`, and raster controls imply raster unless a gather is given.
Explicit `reader=rank` defaults to the rank gather in an expanded lookup without raster controls.
`reader=direct` and `read=lines` retain their previous defaults.

**The files.** They are written to the folder of the key `out` (default `cpp/out/`), named from
the scene's file stem, the read, the arrival and the keys `tag` and `batch`. For
`read_scene room 160 90` (the defaults `read=lookup`, `arrival=map`) the stem of every name is
`room_lookup_map`, and the files are:

| file | what it holds |
| --- | --- |
| `room_lookup_map.npy` | the picture: linear radiance, height x width x 3, rows from the top, NumPy `.npy` (`<f4` for `fp32`, the default; `<f8` for `fp64`) |
| `room_lookup_map.ppm` | the same picture to look at: binary PPM (P6), 8 bits, clipped to [0, 1] and displayed with gamma 2.2 |
| `room_lookup_map.numerics` | the real type and the numerical thresholds in force, in the format `--numerics=FILE` reads |
| `room_lookup_map_error.npy` | per pixel and channel, the standard error of the mean over the repetitions (0 where nothing was made by lines with a random number) |
| `room_lookup_map_a.npy`, `.ppm`, `.numerics` | `span`: per pixel, a first-order estimate of what the reconstruction changes in the look-ups (not negative) |
| `room_lookup_map_delta.npy` | the signed first-order estimate of the same |
| `room_lookup_map_value.npy`, `_carried.npy` | the emission part and the line-carried arrival part of the picture |
| `room_lookup_map_cell.npy`, `_path.npy` | per pixel, the cell of the first meeting and the paths its lines took (a bit each); with `read=lookup` only |
| `room_lookup_map_cost.txt` | the counts of the run by class (segments, geometric operations, multiply-adds, stored values, combined) |

With `read=lines` the stem has no arrival (`room_lines`), and `room_lines_sumsq.npy` and
`room_lines_samples.txt` are written for `read_combine`; with `ref=BASE` the signed difference
to a reference picture `BASE.npy` is written as `..._diff.npy`.

**Turning the picture into a PNG.** The tree has no program that writes a PNG from a result: its
only PNG writer (`src/scene/image/png_write.cpp`) is used by the scene kit to make texture files. The
`.ppm` is a standard binary PPM that common image tools open and convert; the `.npy` can be read
with NumPy.

**The keys of `read_scene` (`read_bench` shares them).** The table is the one in
`apps/common/read_keys.hpp` (`key_table`), as it stands there (the table below is written by `tools/key_table.py` from `read_scene`'s own usage text): the parser, the refusal of an
unknown key, the usage and the keys printed on the `SUMMARY` line all read it. The default is the text the parser takes when the key is not given.
An unknown key, an integer key that is not an integer, a word that is not one of its choices and a
key with no effect in the chosen read (`read=lines` or `read=lookup`) are refused.

<!-- BEGIN keys -->
| key | default | meaning |
| --- | --- | --- |
| `out` | `cpp/out` | where the files go |
| `tag` | (empty) | added to the file names |
| `read` | `lookup` | lookup \| lines: the read |
| `solve` | `standard` | standard \| compressed: field iteration |
| `reader` | `flight` (`rank` with `read=lines`) | flight \| hybrid \| ray \| field: observations of one solution (read=lookup); rank \| direct: legacy readers |
| `chart` | `1` | surface reconstruction: 1 enabled, 0 raw; 2 Flight ablation without separated line tails |
| `spatial` | `1` | reader=field only: 1 spatial reconstruction, 0 raw event row |
| `arrival` | `map` | map \| connect: how a pushed event takes the sources (read=lookup) |
| `push` | `1` (`0` with `read=lines`) | the read's expansion count: the pixel's weight goes through K integrating events before a solved value is read (read=lookup; 0 the row of the camera's own event) |
| `gather` | `split` (`raster` with `read=lines`) | split \| shared \| raster \| lines \| rank \| angular: field part of a camera event (shared: indirect observations at sparse sites, push=1; raster: fixed frame directions; lines: shifted g x g grid in the cell's sample square; rank: g squared shifted rank-one points carried as lines) |
| `spacing` | `8` | shared only: site spacing on the camera lattice |
| `lobes` | `1` (`4` with `read=lines`) | split or shared: lobe count (0: all) |
| `shell` | `1` | split only: maximum inverse shell survival weight (1: trace all) |
| `exchange` | `0` | shared only: conditional exchange of distant indirect contributions |
| `gform` | `point` | point \| share \| levels \| lines: the form of the gather's sum over the direction nodes (point: a node stands for the value along its centre; share: a node cut by one edge takes the share of its solid angle on each side; levels: a cut node is replaced by its four children of the lattice of twice the side; lines: a cut node sends gm x gm lines inside its solid angle); applies at the pixel's own point (nodes=0) |
| `gdetect` | `map` | map \| value: how levels and lines find a node cut (map: the node's raster, the first fragment beyond the point and its neighbours' are not one surface; value: the node differs from a neighbouring node by more than e times the gathered sum) |
| `gm` | `2` | the form lines: gm x gm regular lines inside a cut node |
| `dform` | `ramp` | point \| ramp \| share \| march \| lines: the form of an area lamp's direct term at a pushed event (point: each bin by its centre's map; ramp: the edge ramp; share: the bin's exposed share by the edge's position; march: the edge between the bins' centres; lines: a cut bin sends dm x dm lines) (read=lookup) |
| `dm` | `2` | the lines a side of a cut bin of an area lamp (dform=lines, and the undecided bins of the other forms) |
| `dq` | `1` | the draws of a bin of an area lamp that a near blocker clips and no certificate holds, each one pair of points and one visibility query (their mean is the bin's term; 1: one) |
| `gk` | `4` | the lattice of directions: N x N nodes on each face of the direction cube (96 nodes at 4) |
| `gr` | `0` | the raster's cells a side (0: the footprint of the median pixel, 64 to 256) |
| `leaves` | `0` | split or angular: projected support budget, 0 disables projection |
| `nodes` | `0` | the points the gather is evaluated at: 0 every pixel's own point; M >= 2 a lattice of M x M points on a visible patch interpolated to the pixels |
| `patch` | `16` | the split of a visible patch's per-patch list (0: none) |
| `edge` | `1` | 0 \| 1: the reader's edge handling of the patches |
| `recon` | `1` | the reconstruction (read=lookup): 1 with the limited linear extrapolation at a part's edge, 0 one value an entry, 2 with the edge held (for comparison) |
| `lat` | `1` | lines a pixel side: N x N regular lines a pixel (read=lookup) |
| `reps` | `1` (`4` with `read=lines`) | repetitions of the parts made by lines with a random number (read=lookup) |
| `cammap` | `raster` | raster \| lines: the realisation of the camera's map (read=lookup) |
| `arrangement` | `0` | 1: SCENE is a hand-written arrangement (room_product, room_field_only, ...) |
| `compare` | `0` | 1: also the camera's map by lines and the identity against it (read=lookup) |
| `e` | `0.02` | the lines read's boundary rule (0: never reads the field: with read=lines, path tracing by the cells) |
| `g` | `2` (`4` with `read=lines`) | the lattice side at an event or a shared site |
| `gd` | `1` (`4` with `read=lines`) | the lattice of points a source |
| `gs` | `1` | the lattice of points a surface source takes at a line that goes on: gs x gs (1: one point) |
| `me` | `8` | the most events a path of the read has, from the camera's event; the last is read as any other and what it would have spawned is lost (0: no cap of its own, the scene's bound `events`); the solve's walks are not touched |
| `samples` | `16` | samples a pixel (read=lines) |
| `kind` | `formula` | formula \| lines: the kind of the regions' cells (lines: the line-built kind for every region) |
| `share` | `needed` | needed \| field \| rays: the ray share of the lines at an exit (rays with read=lines and e=0 is path tracing by the cells) |
| `batch` | `0` | the run's keyed shifts are batch B's (the picture is written with its sample count and per-pixel sums of squares for read_combine, read=lines) |
| `ref` | (empty) | a reference picture BASE.npy and BASE_error.npy of the same size |
| `field` | (empty) | DIR: write the builder's product of each cell (its blocks, exits and losses) under DIR (compare_field compares two) |
| `cam` | (empty) | ex,ey,ez,tx,ty,tz,fov[,v]: a camera of our own for a file with none (the field of view in degrees, horizontal or with v vertical) |
| `skyd` | `0` | the sky's lattice of parallel pencils: 2 D^2 directions (8: 128 pencils, to compare with; 0: no pencils, the sky is sampled at the receiver, `skyn` draws an event) |
| `skyn` | `16` | the draws of the sky's broad part at an event, used with `skyd=0` (the default): a power of two from 4 to 256, independent of `g` (the draws are a rank-one lattice, `docs/implementation.md` 4, "broad part") |
| `lp` | `1` | the builder's and the formula kind's regular lines a side |
| `ld` | `1` | the builder's and the formula kind's directions a side |
| `lu` | `4` | the formula kind's law's lattice |
| `ep` | `4` | the kind's emitters are P x P cone pencils a piece (0: lines) |
| `breport` | `0` | 1: each formula cell prints the measurement of its tables (row sums, furnace, pair gap, refused part) |
| `bsweeps` | `1024` | the most sweeps of the formula kind's balance of its tables |
| `certify` | `1` | 1: a formula cell certifies its plain diffuse surface points (Ability::DIFFUSE_SURFACE_POINT); 0: no certificate, the cell as it was |
| `bfine` | `0` | with breport: the points along the polar angle of the fine quadrature of the law's integral printed beside each lobe's budget (0: none; 512: about a second an arrival) |
| `order` | `2` | correction order (direct=0, otherwise 2); give a shared order in read_bench when defaults differ |
| `tent` | `1` | 1: the direction tent of the formula kind |
| `handon` | `none` | none \| bound \| point: what the exits' hand-on weight is multiplied by, in the builder and the solve (none: no hand-on term; bound: the derived bound 1; point: a point reader's geometry, no propagation law) |
| `deposit` | `footprint` | footprint \| hit \| weights: how the formula kind spreads a line's light over the patches (footprint: by the overlap area of the line's beam with the patches of the same surface; hit: all to the patch it hits; weights: the reconstruction's weights, a second basis kept for comparison) |
| `sources` | `split` | split \| rays: the lamp is the solve's initial value, each source carried as it declares (split); rays: the comparison setting, every source as rays (the sky as drawn lines, which leave low-frequency blotches, or with `skyd=8` as its lattice of pencils, the emitter points refined by their pilot) |
| `n` | `8` | position bins: the cut's lattice of the regions' faces, n along the longest side |
| `K` | `4` | direction bins: K x K directions at every position bin |
| `nk` | `0` | 1: the position and direction counts of each box region from the geometry, with n and K as ceilings (read=lookup, a scene; n goes down to 8 at the least, K to 1; it changes the discrete solve and is not a bound on the picture's error) |
| `hm` | `8` | the hand-over's lattice m |
| `tc` | `0.5` | the empty space's table's tolerance c: a node is divided until its landing moves by at most c of a receiving piece (smaller: finer nodes) |
| `lamp` | `0` | lines of the lamp end (0: its own rule) |
| `lampd` | `16` | the lamp end's direction side |
| `rounds` | `2000` | the solve's most rounds |
| `events` | `0` | the walks' events (0: the cut of the scene's largest albedo) |
| `steps` | `0` | the walks' segments (0: 4 x events) |
| `stream` | `11` | the run's random stream |
| `eshare` | `0` | the lamp end's ray share of an event with a row |
| `edepth` | `1` | the events of one line the lamp end's ray share is taken at |
| `ejoin` | `8` | the emitter points' join, in hundredths (acts only with sources=rays) |
| `emax` | `16` | the most points an emitting piece has a side (acts only with sources=rays) |
| `diag` | `0` | 1: print where the relation G lands on private unknowns |
| `cost` | `0` | 1: count searches and raster work by stage and print the detailed frame table |
<!-- END keys -->

### Counting work

With the FP32 programs on the path, run each command in a separate output directory:

```sh
read_scene.fp32 blog_bleed 64 40 cost=1 gather=raster gk=4
control_segments.fp32 blog_bleed 64 40 1
```

`cost=1` writes `QUERY_COUNTS`, `RASTER_COUNTS`, `FIELD_DRAWS`, `READ_WORK` and `READ_COUNTS`
to standard output alongside the stage table. Keep `gather_build`, `camera` and `pixel` separate:
preparing fragments can search a cell tree even when no line was dispatched. `PT_COUNTS` gives
camera, bounce and shadow requests and actual searches. See [the units and scope](../docs/implementation.md)
under **Work at the query site**. The weighted class table is not a trace count.

Construction uses scalar queries by default. Configure with `-DBOLT_RASTER_CONSTRUCTION=ON`
for direction tiles, parallel or paired entry queries and lamp-centre reuse. Reconfigure with
`-DBOLT_RASTER_CONSTRUCTION=OFF` to restore the scalar path. Neither changes the reader.

For raster replacements, `TABLE_DECISIONS` distinguishes projected faces and misses from exact
reuses. `DIRECTION_RASTER.used` counts consumed depth samples, not all the samples prepared.
`REGION_RASTER` reports camera plane bounds and local fallbacks. `ENTRY_LAYERS` and
`LAYER_COUNTS` distinguish direct multilayer projection from paired tree walks. A `HIT_HINTS`
winner still required verification. See the [stage comparisons (繁中)](../docs/rasterization.zh-TW.md).

### The scenes

One function finds a scene by name for every program (`load_scene`,
`include/bolt/scene/named_scenes.hpp`), in this order: the toy scenes, then the scene kit (and a
path ending `.gltf` or `.glb`), then the scenes of `scene_by_name` (including `grid_K`). An
unknown name throws, and the message lists the known names (`known_scene_names()`). The programs that take a
hand-written arrangement (`render_unified`, `trace_handmade`, `arrangement_legal`, `read_scene`
with `arrangement=1`) take the arrangement names listed in
`include/bolt/frontend/handmade/arrangements.hpp` (`room`, `mirror_wall`, `room_rays_only`,
`room_field_only`, `room_point`, `room_env`, `room_glass`, `room_glossy`, `room_fog`,
`room_product`, `room_zero_field`, `room_twice`, `room_moved`, `room_mixed_gives`,
`room_gallery`, `slab_point`, `slab_env`).

The comment of each scene is the code's own (`include/bolt/scene/scenes.hpp` and the files of `src/scene/rooms/`,
`src/scene/kit/` and `src/scene/toy/`); where the
code has none, the row says so and gives what the builder makes.

**`scenes` (`scene/scenes.hpp`; docs/implementation.md section 10, built in code; every surface lies in a region)**

| name | what it is |
| --- | --- |
| `room` | scene 1: a closed room of six slab regions, each wall's inner surface lying in its slab's inner face, and an emitting panel lying in the ceiling slab's inner face |
| `box` | scene 1 and a box standing on the floor in a tight region (a sealed contact with the floor slab's top face) |
| `sphere` | scene 1 and a sphere (a closed mesh) resting on the floor in a tight box region |
| `two_rooms` | two rooms, the wall between them cut into three regions around a door; the panel is in the first room, the camera in the second |
| `wall_box` | scene 1 and a long wall whose region is cut in two (its surfaces are clipped content of both), and a box whose region is turned by 30 degrees about the vertical |
| `big_lamp` | a lamp as large as most of the ceiling over a box and a ball: very soft light |
| `small_lamp` | a very small, very bright lamp over a box and a ball: hard shadows |
| `two_lamps` | two small lamps on opposite sides of the ceiling and a slim pillar between them |
| `steps` | three staggered boxes like steps, each on the one below, and a slab lying on the top one and overhanging it |
| `slit` | a wall across the room in two parts with a floor-to-ceiling slit between them; a long narrow lamp in the room behind it |
| `three_rooms` | three rooms in a row, two walls with a doorway each (three parts a wall); the lamp in the far room |
| `two_boxes` | a room with a red and a green side wall, a tall box and a short box, one lamp |
| `enclosure` | an open-fronted box of five slabs standing on the floor, a ball resting inside it on its bottom; the lamp above the box |
| `emitting_box` | the room of `box` with no lamp: the box's five visible faces emit, a lamp standing on a surface |
| `open_sky` | the room of `box` without its ceiling and without a lamp, open to a constant environment |
| `sphere_tight` | `sphere` with the ball's region a box with its eight corners cut, each as close as leaves the ball inside (14 faces) |
| `prism` | scene 1's room and an octagonal pillar (a closed mesh) in an octagonal-prism region standing on the floor slab; the pillar's surfaces lie in its region's faces |
| `ramp` | scene 1's room and a wedge standing on the floor: a diffuse surface lies in its slanted face (a face on no axis), others in its back and its two ends |
| `mirror_wall` | scene 1's room with a mirror lying in the back wall's face |
| `mirror_box` | scene 1's room with a mirror box (a closed mesh, its own region) standing on the floor beside a diffuse box |
| `mirror_tilt` | a room with a small bright lamp and a thin tilted plate in its own prism region, its top a mirror turned to throw the lamp's light onto the floor, and a second mirror lying in the left wall's face |
| `mirror_tilt_wide` | `mirror_tilt` with a larger lamp of the same power: the caustic's outline soft |
| `fog` | scene 1's room and a block of fog standing on the floor under the lamp, its own region |
| `rough_row` | a room with two rows of five balls by roughness: metal in front, plastic behind, under a ceiling panel and a small bright lamp |
| `glossy_gold` | the fault page's glossy case: a gold ball (metal) under a ceiling lamp, beside a mirror ball and a diffuse ball (the kit's `blog_spheres` without its glass ball) |
| `rough_furnace` | the furnace room (every surface emits, none reflects) with a rough ball on its floor: a point of the ball shows the law's directional albedo |
| `glass_ball` | a glass ball under a small ceiling lamp, a red ball and a blue one beside it |
| `glass_caustic` | `glass_ball` with a lamp wide enough that the estimator resolves the bright spot |
| `glass_slab` | a slab of tinted glass (Beer-Lambert) standing before a red box and a green ball |
| `glass_furnace` | the furnace room with a clear glass ball |
| `glass_slab_furnace` | the furnace room with a slab of attenuating glass |
| `frosted_row` | three frosted glass balls of increasing roughness before a red box and a green ball, under a ceiling panel |
| `frosted_slab` | `glass_slab`'s room with a frosted slab, tinted a little |
| `frosted_slab_clear` | `frosted_slab` with no attenuation: the same body and law, no volume |
| `frosted_slab_smooth` | `frosted_slab` with the smooth dielectric of the same body and attenuation |
| `frosted_slab_inset` | `frosted_slab` with the slab 3 cm inside its region on every side: no face of the region is a face of the slab |
| `frosted_slab_narrow` | `frosted_slab` with roughness 0.05: a lobe narrower than a direction square, every line of the response a first ray |
| `frosted_furnace` | the furnace room with a frosted ball |
| `glint_ball` | a rough metal ball lit by a small lamp over a diffuse floor: the glint of a non-smooth reflection |
| `mirror_patch` | a flat mirror turned to throw the light of a ceiling lamp onto the back wall in a sharp patch; the room is otherwise dark |
| `colour_balls_wall` | red, green and blue diffuse balls close to a white wall: the outline of a coloured ball against the wall |
| `shading_normals` | a coarse smooth-shaded Lambert ball, a smooth-shaded cylinder and a smooth-shaded rough ball in a lit room |
| `shading_normals_flat` | the same meshes with their flat normals |
| `grid_K` | the room of `box` and its lamp, and K x K boxes standing on its floor in a regular lattice, each in its own tight region; K a power of two up to 16 (`grid_1`, `grid_2`, `grid_4`, `grid_8`, `grid_16`) |
| `furnace` | scene 1's room with no panel, every surface emitting and reflecting |

**The scene kit (`scene/kit_scenes.hpp`; the scenes of the scene kit as scenes of this repository, in the kit's cutting: a wall, a floor and a ceiling are slabs, each its own box region; an object is in the box round it grown by a margin; a lamp is an emitting rectangle under the ceiling in a thin box touching it)**

| name | what it is |
| --- | --- |
| `mat_diffuse` | no comment in the code: the stage (floor, three walls, ceiling, a ceiling panel) with the diffuse trio of a box, a ball and a drum |
| `contact_stage` | no comment in the code: the stage alone |
| `cell_contact` | a block on a block, and a third touching the lower one's side: regions that are the boxes themselves and share parts of faces |
| `cell_turned` | a block turned by 30 degrees about the vertical standing on the floor (its region an oriented box), and a ball |
| `cell_motion_a`, `cell_motion_b` | a box and a ball, the ball standing on the floor: at the first slot (a) or at the second moved forward (b) |
| `cell_motion_free_a`, `cell_motion_free_b` | the same with the ball lifted above the floor |
| `env_constant` | the floor alone and the trio under a constant environment |
| `cell_medium` | a box of fog standing on the floor, an orange block behind it, a white ball beside |
| `glass_ball_in_fog` | the same box of fog with a glass ball inside it, the orange block behind it, a white ball beside |
| `tex_base` | the stage with the kit's four base-colour textures: a checker floor, a striped box, a noise ball, a wood drum |
| `mat_plastic` | three plastic balls (a dielectric under a glossy layer) of increasing roughness |
| `mat_metal` | gold, copper and steel balls of increasing roughness |
| `mat_rough_row` | a row of nine metal balls of roughness from .1 to .5 under a small bright lamp beside the stage's panel |
| `cell_instances`, `cell_instances_unique` | eighteen chess-pawn-like pieces (a surface of revolution), rows 0 and 2 light plastic, row 1 dark; the two scenes differ in how the host shares one operator, not in what is seen |
| `blog_phen_metal` | five gold balls of roughness from .05 to 1 |
| `blog_phen_mixed` | the mixed material room: a table, a glossy red ball, a glowing cube turned 20 degrees in one cell, and a brushed metal plate leaning on the back wall |
| `blog_ladder` | five metal balls of decreasing roughness in a room of slate side walls, a teal back wall, an orange front wall |
| `light_rect` | the dark stage (no ceiling panel) with the diffuse trio, lit by an area lamp: a rectangle facing down, in a thin cell of its own |
| `mat_glass_solid` | solid glass in front of a striped board: a ball, a block and a ball tinted by an attenuation colour |
| `contact_plate`, `contact_plate_lifted` | a plate of glass of index 1 (invisible to a percent of the base colour) on the floor, or lifted above it: the stage's picture |
| `gs_block`, `gs_plate` | a box of glass standing on the stage's floor at the middle slot, or the wide plate |
| `gs_block_lifted`, `gs_block_lifted2`, `gs_block_lifted3` | the glass block with a gap above the floor, of three sizes |
| `gs_glass_stack`, `gs_glass_beside`, `gs_glass_by_box` | two contents touching in a plane, each its own box region (no margin): a glass block on a glass slab; two glass blocks side by side; a glass block beside a white box |
| `gs_mirror_cell` | a glass block on a thin mirror cell: the mirror lies in the cell's top face, the block's bottom is in that plane |
| `gs_glass_wall` | a thin glass wall (6 cm) standing on the floor along the view |
| `gs_ball_near` | a glass ball resting on the floor, seen from close by |
| `blog_spheres` | a room with a mirror ball, a glass ball, a glossy gold ball and a blue diffuse ball |
| `blog_phen_spheres` | the five-ball toy scene of the phenomena strip in one cell: diffuse blue and yellow, a mirror, a glass ball, a glossy metal ball |
| `point_room` | the stage lit by lamps with no geometry, none of them a surface: here the dark stage and the trio under a point light |
| `spot_room` | a spot at the ceiling pointing straight down, full inside an angle, falling to nothing at a larger one |
| `point_fog` | the point light's stage with a box of fog on the floor under it: the light's lines cross a medium before they meet a surface |
| `sun_room` | a room whose left wall is cut into slabs around a window, the sun outside travelling in +x, down and a little back |
| `sky_room` | the floor and the trio under a sky map of 64 x 32 pixels: a blue zenith fading to a pale horizon, a ground below it, and a sun glow |
| `opacity_leaf` | a leaf card of alphaMode MASK (cutoff .5) standing in front of a ball, its texture an ellipse of leaf green with a vein |
| `opacity_pane` | a blended pane (alphaMode BLEND) standing in front of the diffuse trio |
| `coat_ball` | two coated balls: a red Lambert base under a coat of factor 1; a blue base under a coat whose factor is a checker texture |
| `normal_plate` | two plates of the same normal map, the left with the file's TANGENT, the right without it (its frame derived from the texture coordinates) |
| `reading_room` | no comment of its own; the code's comments: a shell (floor, ceiling, walls, a window in the west wall, a doorway in the partition), a dining table and chairs, the sun through the window and a sky map |
| `arcade` | no comment of its own; the code's comments: a ground, a roof, a back wall and a closed end, columns and arches (one operator each, placed many times), a low sun from the open side and a sky map |
| `workshop` | no comment of its own; the code's comments: a shell, a bench against the back wall with tools, a pegboard cut out by the alpha of its texture, a wall shelf with jars and bottles and a glowing strip, crates, two stools, a pendant shade with a spot and a skylight area lamp |
| `blog_contract_room` | the cell contract's toy room (1.5 x 1.0 x 1.5 m): an open grey box, a mirror panel, a glass ball, a water basin of five boards, an area lamp, a fog cell that holds a diffuse cube |
| `touch_glass_g0`, `touch_glass_g3`, `touch_glass_g5` | the exact-contact scenes, kind 0: a closed room with one ceiling lamp panel and a glass block on a diffuse pedestal, touching (g0) or a gap apart (g3, g5, the gap smaller) |
| `touch_emit_g0`, `touch_emit_g3`, `touch_emit_g5` | the same, kind 1: an emitting slab under a diffuse board |
| `touch_mask_g0`, `touch_mask_g3`, `touch_mask_g5` | the same, kind 2: a card with an opacity mask (a lattice of round holes) in front of the back wall |
| `cert_mixed`, `cert_sheet`, `cert_zero`, `cert_close` | the scenes of the certificate of a diffuse surface point, one class of its account each: a textured box, a coated ball, a pane of glass and the ceiling panel (nothing certified but the walls); a thin two-sided diffuse sheet in a cell of its own; a wall with a zero reflectance channel; two drums 2 cm apart and a thin wall in one cell |
| `blog_mirror` | no comment in the code: a room with a lamp, a mirror ball and a cube |
| `blog_bleed` | no comment in the code: a room with coloured walls and a lamp, a white box and a white ball |
| `blog_nextroom` | no comment in the code: two rooms in a row, the wall across them with a doorway, a lamp in the far room, a crate and two balls |
| `blog_swap_room` | the operator-swap room (2 x 1.5 x 1.5 m): an open grey box of five boards and a mirror panel in the middle of the room, a lamp |
| `blog_readout_room` | the read-out comparison's room (4 x 2 x 4 m, walls 5 cm): a box, a floating plate and a 2 cm leg |

**The toy scenes (`scene/toy_scenes.hpp`; hand-made scenes of a few surfaces whose right answer is known in closed form; each carries its expected values, which `read_bench` prints)**

| name | what it is |
| --- | --- |
| `toy_uniform` | a closed box whose six walls all emit and reflect: the furnace, one value everywhere |
| `toy_ramp` | a strip whose base colour is a texture linear in x under a sun straight down: its radiance is a linear ramp |
| `toy_narrow_beam` | a spot lamp above the middle of a floor with a beam narrower than a patch, laid across the seams of the floor's patches |
| `toy_identity_10` | ten empty cells in a row that a spot beam crosses along its axis to a wall: an interface of two empty cells is the identity |
| `toy_corner_layers` | a floor meeting a back wall at a right-angle corner, a third layer behind the wall's back, and a sun along -z: a gather that saw the layer behind would show its colour |
| `toy_two_sheets` | a floor and a square lamp facing down, and two partly covered sheets between them: every line to the lamp passes both |
| `toy_two_sheets_mirror` | the same with a mirror over the sheets and the lamp on the floor: the lamp's image seen through both sheets twice |
| `toy_occluders_none` | a square area lamp facing down over a floor, nothing between |
| `toy_occluders_slits` | the same with a plate at height 1.0 with two slits |
| `toy_occluders_overlap` | the same with two plates whose projections overlap |
| `toy_occluders_small_lamp` | a lamp small against one direction node of the gather, under a plate blocking half of it |
| `toy_fog_slab` | a path through a fog that only absorbs, from a camera outside it to an emitting wall, with an index-matched clear closed glass slab in the path |
| `toy_fog_sheet` | the same with a thin sheet of the same glass instead (not closed) |
| `toy_black_channel` | a wall of base colour (0, 0.6, 0.6) lit by a sun straight on, beside an emitting patch of albedo 0: no channel is read as known where the albedo is zero |
| `furnace_crossings_<variant>_05`, `_08` | the furnace of crossings (for the control path tracer; no regions): a closed room whose every surface reflects 0.5 or 0.8 and emits the same radiance, with a plate, a sheet, glass blocks or a glass ball standing in it (the variants are listed in `docs/scenes.md`) |
