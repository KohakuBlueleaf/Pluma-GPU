# The container (`.bcu`)

One file holds a solved frame as the read needs it. It is written by `export/export_read.cpp` from the pinned CPU
program (`reference/`), loaded on the device by `src/loader.cu` and checked by `export_read` (in the exporting
process) and `tools/check_bcu.cu` (the file alone). The section table below is made from the containers themselves
(`tools/make_format_doc.py`), from the one place where each section is written (`export/walk_*.cpp`), so the file,
the check and this table cannot differ. Section `meta.spec` holds the same table as text (tab separated).

## Layout

- Header, 64 bytes: magic `BCUFILE1`, version, section count, offset of the table, file size. Little endian.
- Table: one 128-byte entry a section: name (64 bytes), element type, columns, rows, byte offset, byte size, the
  reference kind with its target and owner (table indices + 1). Data follow, each section 64-byte aligned.
- A section is one flat array of `rows x cols` elements of one type: `i8 u8 i16 u16 i32 u32 i64 u64 f32` (single precision is the highest: no `f64`).
  Everything that is a list of lists is two sections: `NAME` (the items) and `NAME.first` (`i32`, one entry more than
  the owner has rows, starts at 0, never down, the last is the number of items; the items of list `k` are
  `first[k] .. first[k+1]-1`). Where the items are themselves a `first` array of another section the last entry is
  one less (`FIRST_LISTS`). A cell's lists (faces, pieces, patches, ...) are per cell: the cell's items start at
  `set.first`-style arrays of their own (`cell.i` holds the numbers of a cell's ranges in the global sections).
- Indices stay the CPU's: a cell's own pieces, faces, patches, fragments, entry pieces and unknowns are numbered
  from 0 in the cell, as the CPU numbers them; a section named `global` is numbered over the whole frame. Where the
  CPU program uses a global number it is a global number here (`num.*`).
- References are checked: `INDEX` (0 <= v < rows(target)), `INDEX_OR_NEG` (-1 allowed), `FLAG` (0 or 1), `FIRST` and
  `FIRST_LISTS` as above. The loader's kernel (`walk_ranges`) walks every such section on the device.
- Numbers are written as the CPU holds them: single precision everywhere (the pinned program is single precision
  throughout), also the nodes of the surface fits (`surf.node.f`, `surf.field.node.f`).
  No section is derived on the device from another.

## What the file serves

- One container serves every picture size: only the camera depends on the size, and the camera is `camera.f` (eye,
  forward, right, up, `tan_half_y`); `tan_half_x = tan_half_y * width / height` is made by the reader of the file.
  Seen: `two_lamps` exported at 480 x 270 and 640 x 360 differs in no byte of the structure; the solved values
  (`sol.*`, `product.value`, `surf.node.f`) differ only at the last bit, as two runs of the same program at 30
  threads differ (the pinned program is not bit-reproducible at 30 threads); at one thread the two files are
  identical byte for byte.
- One container serves `reader=flight`, `ray` and `field`: the frame is solved with the flight's bookkeeping
  (`want_flight`). Checked on `blog_spheres` at one thread, frame with and without it: `sol.u`, `sol.xu`, `sol.d_pos`,
  `sol.d_dir`, `sol.dark` and the 110 product sets that the ray and field readers read are byte for byte the same.
  The flight frame adds `sol.flight_local` and three products per cell (`scattered_arrival`, `scattered_slopes`,
  `flight_exit_delta`), read only by the flight reader (`chart=0` at the event, and `prepare_surface`, whose result
  is `surf.*` and `dir.*`). So a container of a flight frame serves all three readers; one of a frame without the
  bookkeeping would serve ray and field only, and is not made.
- Refused by name when the container is written: a medium in a region, a cell that is not a formula cell, a feature
  the device does not read. Nothing is approximated.

## What is made from parameters on the device

- Spot-lamp law: the only pencil law that is a function is `spot_attenuation(inner, outer)` (1 for cos >= cos inner,
  0 for cos <= cos outer, else s^2 with s the smoothstep of the cosines); `pencil.i/f` hold `law_is_spot`, `inner`,
  `outer`. A hemisphere pencil's law is the cosine; the pilot's cosine law is on the lamp side only.
- Emitters: a group's points are a lattice of `p x p` points over each emitter piece, `p` from `emitter.i`.
- Rough-surface tables (`table.rough_*`, 48 x 48) and coat tables (`table.coat_*`, 48^3 and 48^2) are exported
  as the CPU holds them. The frosted-glass (dielectric with roughness > 0) budget tables are built by the CPU on
  demand for a (roughness, ior, side) and are not exported; no scene has a rough transmitter (all transmitters have
  roughness 0), a scene that has one is refused at the export when its roughness is not 0.

## What steps 2 to 5 read (the calls traced from `Reader::run`, defaults, readers flight / ray / field)

- Camera: `camera.f`; the camera's first meeting by the cell raster of the first cell (`Carrier::first_region`,
  `across`, `inside`): `world.*`, `carrier.*`, `face.*`.
- Cell answers (`UnifiedCell::answer`, kind PASS, EVENT, EMIT, ENDED): a line in the cell's frame against the cell's
  triangles (`piece.*`, `ptree.*`, `inface.*`, `tri.*`) and the cell's planes (`face.*`), the emitters (`emitter.*`),
  the bodies and the gap (`body.*`), the formula's patches and entries (`patchset.*`, `patch.*`, `frag.*`,
  `plane.f`, `entry.*`, `loc.*`).
- Row read: the event's entry piece and the row of the unknowns it touches (`recon.*`, `num.*`, `entry.*`), times
  `sol.u`, `sol.xu`, the cell's products (`product.*`) and the flight's offsets (`sol.d_pos`, `sol.d_dir`, `sol.dark`,
  `sol.flight_local`).
- Surface value (flight partition, `surface_row`): `surf.*` (the Flight reader's fits, nodes, terms) and `surf.field.*` (the Field reader's, the one the device's Field read uses) and the directional
  projection: `dir.*`.
- Kernels: the material (`material.*`, `texture.*`, `table.*`, `tri.normal/tangent/uv`), the diffuse-point certificate
  (formula piece, material, two-sided flag of the triangle, `PatchSet::find`, the locator, the entries: all exported).
- Direct term: the lamps and pencils (`source.*`, `pencil.*`, `reader.*`), the maps (`lmap.*`, `lview.*`, `lhit.*`,
  `lcell.*`, `ledge.*`, `bin.*`, `light.*`, `lighttri.*`) and the connections (`reader.connector_sources`).
- Empty space (`empty.*`): point, spot, directional, constant and mapped lamps; the sky's table (`empty.rgb`,
  `empty.row_cdf`, `empty.column_cdf`, `empty.row_weight`).

## Hard on the device (proposals for the next steps)

- Closures: every `std::function` of the CPU (cell answers, laws, tables) is data here. Per-event `std::vector`
  use becomes fixed work arrays; the recursion of `Reader::run` is the stage queue of the design.
- `PatchSet::find` is string keyed on the CPU: here the (piece, signs) table is a sorted fragment list per cell
  (`patchset.by_signs`) searched by the signs of the point against `plane.f`.
- Lazy per-patch lit / shadow state of `LightMaps` is made by the first meeting: the device computes it per wave
  or the exporter fills it (to decide at step 3).
- The surface fit's nodes are single precision on the CPU as in the file: the value at a point is the fit's sum
  over the 3 x 3 x 3 nodes of the point's cell of the lattice (`surface_value`), formed from differences to the node
  centre and the fit's origin (`surf.fit.f`: pitch and origin of the chart's lattice, so that no large positions are
  subtracted).
- Keyed numbers (`uniform`, `mix64`) are integer: exact on the device; the order of the CPU's floating sums is
  free but a difference larger than the order's rounding is a fault.

## Where a fact is written once

- The triangle tables of the maps: `PencilMap::triangle_index` is one table shared by the maps made with one work, and
  it is written once: `ltri.size` (triangles of each table), `ltri.index`, `ltri.cell`, `ltri.key` (the table's
  triangles ordered by (cell, key)); a map names its table in the fourth column of `lmap.i` (-1: none).
- The directional charts (`dir.*`, read by the Flight partition only): per chart `dir.chart.i/f` (id, k, n,
  `normal_axis`, node count; pitch and frame), `dir.axes` (the D basis directions), `dir.index` (the octahedron
  lattice index to axis), `dir.knots0..2` (the metric), `dir.node_key` (the lattice index of each node, ascending: a
  node is found by binary search, like a hash), and per node D directions: `dir.bin.in` (one float4 a direction:
  the arriving light and the node's mass) and `dir.bin.out` (the leaving light, the fourth float is 0), rows
  `n * D + d` of the chart's list.
- The surface fits: `surf.fit.i` (cell, chart, low(3), size(3): node (a, b, c) counted from low is node
  `(a * size1 + b) * size2 + c` of `surf.node.f`), `surf.fit.f` (pitch, origin(3)), `surf.term.i/fit` (the term
  (cell, arrival) sorted ascending, a negative arrival -1 - j is the whole reflected radiance of the leaving row j, and
  the fit that answers it). `surf.*` is the Flight reader's table, `surf.field.*` the Field reader's.

## Sections kept empty

These sections are empty in all six scenes. They are written by the same code and filled by a scene that has the
content, so they stay: `body.mat`, `body.section.v`, `body.section.polys` (a scene with a body), `lmap.unlent` (a map
with a cell that holds content and lends no triangles), `lview.keep` (a view with a keep mask). The faces a map's lines
cross (`PencilMap::crossing_*`) are freed by the lamp end before the read and are not in the file: the exporter refuses
a map that still holds them.

## Sections

Columns: `rows` says what a row is (`[x]` the count of x); `unit` is `1` for a number, an index or a flag; `frame` is
`world` (the scene's frame), `cell` (the cell's own frame, the cell's `placement` takes it to the world), `face` (a
face's plane coordinates) `-` (not a geometric quantity) or a frame stated in words; `reference` is the check the loader walks on the device
(`INDEX`, `INDEX_OR_NEG`, `FLAG`, `FIRST`, `FIRST_LISTS`) with its target and, for `FIRST`, the owner whose rows it
groups.

<!-- sections begin -->
| section | type | columns | rows | meaning | unit | frame | reference | CPU source |
|---|---|---|---|---|---|---|---|---|
| meta.scene | u8 | 1 | text | the scene's name | 1 | - |  | scene/scenes.hpp |
| meta.keys | u8 | 1 | text | the effective keys of the run that made the container (counts: line) | 1 | - |  | apps/common/read_frame.hpp ReadFrame::effective |
| meta.numerics | u8 | 1 | text | the numerics file of the run, name = value per line (core/numerics.hpp) | 1 | - |  | configs/numerics_fp32.txt |
| meta.options | u8 | 1 | text | the reader's options (ReadOptions) and flags as name value per line | 1 | - |  | backend/read/reader.hpp ReadOptions, apps/common/read_keys.hpp make_read_options |
| meta.counts | i32 | 1 | 5 values: cells, empty-space cell, entries, unknowns, camera tan_half_y is in camera.f | counts the other sections are sized by | 1 | - |  | backend/assembly/assembled.hpp EntryNumbering |
| material.f | f32 | 18 | [materials] | rho(3) emitted(3) metallic roughness transmission ior attenuation(3) opacity_cutoff opacity_factor coat_factor coat_roughness normal_scale | reflectance 0..1, emitted radiance W/(sr m^2), attenuation 1/m | - |  | scene/types.hpp Material |
| material.i | i32 | 8 | [materials] | mirror gltf base_texture opacity_mode(0 opaque,1 mask,2 blend) opacity_texture coat_factor_texture coat_roughness_texture normal_texture (textures: -1 none) | 1 | - |  | scene/types.hpp Material, material/opacity.hpp OpacityLaw |
| tri.p | f32 | 9 | [triangles] | the three corners | m | world |  | scene/types.hpp Triangle::p |
| tri.uv | f32 | 6 | [triangles] | texture coordinates of the three corners (u v each) | 1 | texture |  | scene/types.hpp Triangle::uv |
| tri.normal | f32 | 9 | [triangles] | the shading normals of the three corners (all 0: flat) | 1 | world |  | scene/types.hpp Triangle::normal |
| tri.tangent | f32 | 9 | [triangles] | the tangents of the three corners (all 0: none) | 1 | world |  | scene/types.hpp Triangle::tangent |
| tri.tangent_w | f32 | 3 | [triangles] | the handedness of the three tangents | 1 | - |  | scene/types.hpp Triangle::tangent_w |
| tri.i | i32 | 3 | [triangles] | material, two_sided, mesh (-1: not of a closed mesh) | 1 | - |  | scene/types.hpp Triangle |
| texture.i | i64 | 7 | [textures] | width height channels wrap_u wrap_v(0 repeat,1 clamp,2 mirror) nearest byte_offset | 1 | - |  | scene/texture.hpp Texture |
| texture.bytes | u8 | 1 | all texels, texture after texture, row-major from the top, channels interleaved, 8-bit sRGB code | texel bytes | 1 | texture |  | scene/image.hpp Image::bytes |
| camera.f | f32 | 13 | 1 | eye(3) forward(3) right(3) up(3) tan_half_y(1) of the scene's camera; tan_half_x = tan_half_y * width / height of the picture asked for | m, tangent | world |  | scene/types.hpp Camera; scene/kit/kit.hpp |
| table.coat_m1 | f32 | 1 | 48 x 48 x 48 | the coat's budget table, node (i, j, k): cosine (i/47)^2, roughness (j/47)^2, coat roughness (k/47)^2 | 1 | - |  | material/gltf.cpp CoatTables |
| table.coat_m5 | f32 | 1 | 48 x 48 x 48 | the coat's budget table, node (i, j, k): cosine (i/47)^2, roughness (j/47)^2, coat roughness (k/47)^2 | 1 | - |  | material/gltf.cpp CoatTables |
| table.coat_scatter | f32 | 1 | 48 x 48 x 48 | the coat's budget table, node (i, j, k): cosine (i/47)^2, roughness (j/47)^2, coat roughness (k/47)^2 | 1 | - |  | material/gltf.cpp CoatTables |
| table.coat_diffuse | f32 | 1 | 48 x 48 x 48 | the coat's budget table, node (i, j, k): cosine (i/47)^2, roughness (j/47)^2, coat roughness (k/47)^2 | 1 | - |  | material/gltf.cpp CoatTables |
| table.coat_lambert | f32 | 1 | 48 x 48 | the Lambert base's retained mean, index jc * 48 + i | 1 | - |  | material/gltf.cpp CoatTables::lambert |
| table.rough_a1 | f32 | 1 | 48 x 48 | A1 / A5 albedo table, row j roughness node (j/47)^2, column i cosine node (i/47)^2 | 1 | - |  | material/gltf.cpp Tables, rough_table_data() |
| table.rough_a5 | f32 | 1 | 48 x 48 | A1 / A5 albedo table, row j roughness node (j/47)^2, column i cosine node (i/47)^2 | 1 | - |  | material/gltf.cpp Tables, rough_table_data() |
| table.rough_cumulative | f32 | 1 | 48 x 48 | the scatter density's cumulative by roughness node | 1 | - |  | material/gltf.cpp Tables::cumulative |
| table.rough_mean1 | f32 | 1 | 48 | A1 mean over the cosine by roughness node | 1 | - |  | material/gltf.cpp Tables::mean1 |
| table.rough_mean5 | f32 | 1 | 48 | A5 mean over the cosine by roughness node | 1 | - |  | material/gltf.cpp Tables::mean5 |
| table.rough_total | f32 | 1 | 48 | the scatter density's total by roughness node | 1 | - |  | material/gltf.cpp Tables::total |
| cell.i | i32 | 8 | [cells] | kind(0 empty space,1 formula) pieces faces in_entries out_entries K private_sets rays_present | 1 | - |  | unified/unified_cell.hpp, unified/geometry.hpp CellGeometry::K |
| cell.flags | u32 | 1 | [cells] | Abilities::flags bit set (Ability enum) | 1 | - |  | unified/abilities.hpp |
| cell.placement | f32 | 12 | [cells] | axis(3x3) origin(3): world = origin + sum axis_k * local_k | m | cell to world |  | unified/geometry.hpp Placement |
| set.first | i32 | 1 | [cells] + 1 | first private set of each cell | 1 | - | first set.i of cell.i | unified/field_part.hpp FieldPart::sets |
| set.i | i32 | 2 | [private sets] | count group | 1 | - |  | unified/field_part.hpp PrivateSet |
| face.first | i32 | 1 | [cells] + 1 | first face of each cell | 1 | - | first face.f of cell.i | unified/geometry.hpp CellGeometry::faces |
| face.f | f32 | 9 | [faces] | origin(3) eu(3) ev(3): the face is origin + s eu + t ev | m | cell |  | unified/geometry.hpp FaceGeometry |
| face.i | i32 | 3 | [faces] | hand nu nv (position grid) | 1 | - |  | unified/geometry.hpp FaceGeometry::hand, grid |
| face.poly_first | i32 | 1 | [faces] + 1 | first vertex of each face's polygon | 1 | - | first face.poly of face.f | unified/geometry.hpp FaceGeometry::polygon |
| face.poly | f32 | 2 | [vertices] | the face's polygon (s t) | face units | face s,t |  | unified/geometry.hpp FaceGeometry::polygon |
| face.blocked.v | f32 | 2 | [vertices of all polygons] | polygon vertices (s t) | face units | face s,t |  | unified/geometry.hpp FaceGeometry::blocked |
| face.blocked.polys | i32 | 1 | [polygons] | vertex count of each polygon | 1 | - |  | unified/geometry.hpp FaceGeometry::blocked |
| face.blocked.poly_first | i32 | 1 | [polygons] + 1 | first vertex of each polygon | 1 | - | first face.blocked.v of face.blocked.polys | unified/geometry.hpp FaceGeometry::blocked |
| face.blocked.first | i32 | 1 | [owners] + 1 | first polygon of each face | 1 | - | first face.blocked.polys of face.f | unified/geometry.hpp FaceGeometry::blocked |
| face.footprint.v | f32 | 2 | [vertices of all polygons] | polygon vertices (s t) | face units | face s,t |  | unified/geometry.hpp FaceGeometry::footprint |
| face.footprint.polys | i32 | 1 | [polygons] | vertex count of each polygon | 1 | - |  | unified/geometry.hpp FaceGeometry::footprint |
| face.footprint.poly_first | i32 | 1 | [polygons] + 1 | first vertex of each polygon | 1 | - | first face.footprint.v of face.footprint.polys | unified/geometry.hpp FaceGeometry::footprint |
| face.footprint.first | i32 | 1 | [owners] + 1 | first polygon of each face | 1 | - | first face.footprint.polys of face.f | unified/geometry.hpp FaceGeometry::footprint |
| world.cell.f | f32 | 7 | [cells] | lo(3) hi(3) scale of the cell's world box | m | world |  | backend/carry/carrier.hpp WorldCell |
| world.face.first | i32 | 1 | [cells] + 1 | first world face of each cell | 1 | - | first world.face.f of cell.i | carrier.hpp WorldCell::faces |
| world.face.f | f32 | 12 | [world faces] | point(3) normal(3) lo(3) hi(3) | m | world |  | carrier.hpp WorldFace |
| world.across.first | i32 | 1 | [world faces] + 1 | first neighbour of each world face | 1 | - | first world.across.cell of world.face.f | carrier.hpp WorldFace::across |
| world.across.cell | i32 | 1 | [across pairs] | the cell lying across | 1 | - | index cell.i | carrier.hpp WorldFace::across |
| world.across.face | i32 | 1 | [across pairs] | the face of that cell (local) | 1 | - | index face.f | carrier.hpp WorldFace::across |
| carrier.order | i32 | 1 | [cells in the tree] | cell numbers in tree order | 1 | - | index cell.i | carrier.hpp Carrier::order_ |
| carrier.node.f | f32 | 6 | [tree nodes] | lo(3) hi(3) | m | world |  | carrier.hpp Node |
| carrier.node.i | i32 | 4 | [tree nodes] | first count left right (children: -1 none) | 1 | - |  | carrier.hpp Node |
| entry.piece.first | i32 | 1 | [cells] + 1 | first entry piece of each cell | 1 | - | first entry.piece.i of cell.i | unified/entries.hpp CellEntries::pieces |
| entry.piece.i | i32 | 3 | [entry pieces] | face iu iv | 1 | - |  | unified/entries.hpp EntryPiece |
| entry.piece.area | f32 | 1 | [entry pieces] | area | face units^2 | face s,t |  | unified/entries.hpp EntryPiece::area |
| entry.piece.poly_first | i32 | 1 | [entry pieces] + 1 | first polygon of each entry piece | 1 | - | first entry.poly.v_count of entry.piece.i | unified/entries.hpp EntryPiece::polygons |
| entry.poly.v_count | i32 | 1 | [polygons] | vertex count of the polygon | 1 | - |  | unified/entries.hpp EntryPiece::polygons |
| entry.poly.v_first | i32 | 1 | [polygons] + 1 | first vertex of each polygon | 1 | - | first entry.poly.v of entry.poly.v_count | unified/entries.hpp |
| entry.poly.v | f32 | 2 | [vertices] | vertex (s t) | face units | face s,t |  | unified/entries.hpp EntryPiece::polygons |
| entry.in_group.first | i32 | 1 | [cells] + 1 | first in-group of each cell | 1 | - | first entry.in_group of cell.i | unified/entries.hpp in_group |
| entry.in_group | i32 | 2 | [in groups] | first count (entries of the group) | 1 | - |  | unified/entries.hpp EntryGroup |
| entry.out_group.first | i32 | 1 | [cells] + 1 | first out-group of each cell | 1 | - | first entry.out_group of cell.i | unified/entries.hpp out_group |
| entry.out_group | i32 | 2 | [out groups] | first count (entries of the group) | 1 | - |  | unified/entries.hpp EntryGroup |
| entry.in_ref.first | i32 | 1 | [cells] + 1 | first in-entry of each cell | 1 | - | first entry.in_ref of cell.i | unified/entries.hpp in_ref |
| entry.in_ref | i32 | 2 | [in entries of all cells] | entry piece, square (local to the cell) | 1 | - |  | unified/entries.hpp EntryRef |
| entry.out_ref.first | i32 | 1 | [cells] + 1 | first out-entry of each cell | 1 | - | first entry.out_ref of cell.i | unified/entries.hpp out_ref |
| entry.out_ref | i32 | 2 | [out entries of all cells] | entry piece, square (local to the cell) | 1 | - |  | unified/entries.hpp EntryRef |
| entry.in_measure.first | i32 | 1 | [cells] + 1 | first in-measure of each cell | 1 | - | first entry.in_measure of cell.i | unified/entries.hpp in_measure |
| entry.in_measure | f32 | 1 | [in entries of all cells] | the entry's measure | m^2 sr | cell |  | unified/entries.hpp in_measure |
| entry.out_measure.first | i32 | 1 | [cells] + 1 | first out-measure of each cell | 1 | - | first entry.out_measure of cell.i | unified/entries.hpp out_measure |
| entry.out_measure | f32 | 1 | [out entries of all cells] | the entry's measure | m^2 sr | cell |  | unified/entries.hpp out_measure |
| entry.neighbours.piece | i32 | 1 | [list items] | entry piece of the neighbour | 1 | - | index entry.piece.i | unified/entries.hpp EntryNeighbour |
| entry.neighbours.length | f32 | 1 | [list items] | shared length | face units | face |  | unified/entries.hpp EntryNeighbour::length |
| entry.neighbours.first | i32 | 1 | [lists] + 1 | first item of each list (one list per entry piece) | 1 | - | first entry.neighbours.piece of entry.piece.i | unified/entries.hpp CellEntries::neighbours |
| entry.neighbours.cell_first | i32 | 1 | [cells] + 1 | first list of each cell | 1 | - | first_of_lists entry.neighbours.first of cell.i | unified/entries.hpp |
| entry.across.piece | i32 | 1 | [list items] | entry piece of the neighbour | 1 | - | index entry.piece.i | unified/entries.hpp EntryNeighbour |
| entry.across.length | f32 | 1 | [list items] | shared length | face units | face |  | unified/entries.hpp EntryNeighbour::length |
| entry.across.first | i32 | 1 | [lists] + 1 | first item of each list (one list per entry piece) | 1 | - | first entry.across.piece of entry.piece.i | unified/entries.hpp CellEntries::across |
| entry.across.cell_first | i32 | 1 | [cells] + 1 | first list of each cell | 1 | - | first_of_lists entry.across.first of cell.i | unified/entries.hpp |
| num.in_global.first | i32 | 1 | [cells] + 1 | first in-entry of each cell | 1 | - | first num.in_global of cell.i | backend/assembly/assembled.hpp EntryNumbering::in_global |
| num.in_global | i32 | 1 | [in entries of all cells] | global entry number of the cell's local in-entry | 1 | - | index num.cell_of | assembled.hpp EntryNumbering::in_global |
| num.out_global.first | i32 | 1 | [cells] + 1 | first out-entry of each cell | 1 | - | first num.out_global of cell.i | assembled.hpp EntryNumbering::out_global |
| num.out_global | i32 | 1 | [out entries of all cells] | global entry number of the cell's local out-entry | 1 | - | index num.cell_of | assembled.hpp EntryNumbering::out_global |
| num.cell_of | i32 | 1 | [entries] | cell of the global entry | 1 | - | index cell.i | assembled.hpp EntryNumbering::cell_of |
| num.local_of | i32 | 1 | [entries] | local number of the global entry in its cell and side | 1 | - |  | assembled.hpp EntryNumbering::local_of |
| num.side_of | i8 | 1 | [entries] | 0 in-entry, 1 out-entry | 1 | - |  | assembled.hpp EntryNumbering::side_of |
| num.private_first.first | i32 | 1 | [cells] + 1 | first private set of each cell | 1 | - | first num.private_first of cell.i | assembled.hpp EntryNumbering::private_first |
| num.private_first | i32 | 1 | [private sets of all cells] | global unknown number of the set's first unknown | 1 | - |  | assembled.hpp EntryNumbering::private_first |
| loc.face.first | i32 | 1 | [cells] + 1 | first locator face of each cell | 1 | - | first loc.face.f of cell.i | unified/locate.hpp EntryLocator::faces_ |
| loc.face.f | f32 | 13 | [locator faces] | lo(2) hi(2) frame t1(3) t2(3) m(3) of the face's lookup grid | face units | face |  | unified/locate.hpp EntryLocator::Face |
| loc.grid.first | i32 | 1 | [locator faces] + 1 | first grid cell of each face | 1 | - | first_of_lists loc.list.first of loc.face.f | locate.hpp Face::pieces |
| loc.list.first | i32 | 1 | [grid cells] + 1 | first entry-piece number of each grid cell's list | 1 | - | first loc.list of loc.grid.count | locate.hpp Face::pieces |
| loc.grid.count | i32 | 1 | [grid cells] | the number of entry pieces of each lookup grid cell's list | 1 | - |  | locate.hpp Face::pieces |
| loc.list | i32 | 1 | [list items] | entry piece (the cell's local number) | 1 | - | index entry.piece.i | locate.hpp Face::pieces |
| recon.out.axis_i | i32 | 4 | [entry pieces] | lo(2) hi(2): the neighbour entry piece along each axis | 1 | - |  | backend/read/reconstruct.hpp AxisInfo::lo, hi |
| recon.out.axis_f | f32 | 9 | [entry pieces] | d_lo(2) d_hi(2) centre(2) extent(2) reach | face units | face |  | reconstruct.hpp AxisInfo |
| recon.out.axis_first | i32 | 1 | [cells] + 1 | first axis record of each cell | 1 | - | first recon.out.axis_i of cell.i | reconstruct.hpp axes_ |
| recon.out.link_piece | i32 | 1 | [link items] | linked entry piece | 1 | - | index entry.piece.i | reconstruct.hpp link_ |
| recon.out.link_length | f32 | 1 | [link items] | length of the shared edge | face units | face |  | reconstruct.hpp link_ |
| recon.out.link_first | i32 | 1 | [links] + 1 | first item of each link list | 1 | - | first recon.out.link_piece of recon.out.axis_i | reconstruct.hpp link_ |
| recon.out.link_cell_first | i32 | 1 | [cells] + 1 | first link list of each cell | 1 | - | first_of_lists recon.out.link_first of cell.i | reconstruct.hpp link_ |
| recon.in.axis_i | i32 | 4 | [entry pieces] | lo(2) hi(2): the neighbour entry piece along each axis | 1 | - |  | backend/read/reconstruct.hpp AxisInfo::lo, hi |
| recon.in.axis_f | f32 | 9 | [entry pieces] | d_lo(2) d_hi(2) centre(2) extent(2) reach | face units | face |  | reconstruct.hpp AxisInfo |
| recon.in.axis_first | i32 | 1 | [cells] + 1 | first axis record of each cell | 1 | - | first recon.in.axis_i of cell.i | reconstruct.hpp axes_ |
| recon.in.link_piece | i32 | 1 | [link items] | linked entry piece | 1 | - | index entry.piece.i | reconstruct.hpp link_ |
| recon.in.link_length | f32 | 1 | [link items] | length of the shared edge | face units | face |  | reconstruct.hpp link_ |
| recon.in.link_first | i32 | 1 | [links] + 1 | first item of each link list | 1 | - | first recon.in.link_piece of recon.in.axis_i | reconstruct.hpp link_ |
| recon.in.link_cell_first | i32 | 1 | [cells] + 1 | first link list of each cell | 1 | - | first_of_lists recon.in.link_first of cell.i | reconstruct.hpp link_ |
| piece.first | i32 | 1 | [cells] + 1 | first piece of each cell | 1 | - | first piece.p of cell.i | frontend/formula/formula_cell.cpp State::pieces |
| piece.p | f32 | 9 | [pieces] | the three corners (the part of a scene triangle the region owns) | m | cell (world translated to the region's centre) |  | frontend/triangles/ownership.hpp Piece::p |
| piece.frame | f32 | 9 | [pieces] | frame t1(3) t2(3) m(3): m the front normal | 1 | world axes |  | frontend/triangles/ownership.hpp Piece::frame |
| piece.st | f32 | 6 | [pieces] | face coordinates (s t) of the three corners, for a piece lying in a face | face units | face s,t |  | frontend/triangles/ownership.hpp Piece::st |
| piece.area | f32 | 1 | [pieces] | area | m^2 | - |  | frontend/triangles/ownership.hpp Piece::area |
| piece.tri | i32 | 1 | [pieces] | the scene triangle the piece is cut from | 1 | - | index tri.p | frontend/triangles/ownership.hpp Piece::triangle |
| piece.mat | i32 | 1 | [pieces] | material | 1 | - | index material.f | frontend/triangles/ownership.hpp Piece::material |
| piece.face | i32 | 1 | [pieces] | the cell's face the piece lies in (local number), -1: none | 1 | - | index_or_-1 face.f | frontend/triangles/ownership.hpp Piece::face |
| piece.i | i32 | 5 | [pieces] | two_sided(formula cell) two_sided(triangle cell) mesh(-1 none) plane(group) back_across | 1 | - |  | frontend/triangles/ownership.hpp Piece |
| piece.partial | u8 | 1 | [pieces] | 0 opaque, 1 partly covered, 2 alpha-tested | 1 | - |  | frontend/triangles/region_content.hpp partial_ |
| piece.solid | u8 | 1 | [pieces] | 1: the piece is of a closed mesh that transmits (a glass solid) | 1 | - |  | formula_cell.cpp State::solid_piece |
| inface.cell_first | i32 | 1 | [cells] + 1 | first face list of each cell | 1 | - | first_of_lists inface.first of cell.i | region_content.hpp in_face_ |
| inface.first | i32 | 1 | [face lists] + 1 | first piece of each face's list (pieces lying in the face) | 1 | - | first inface.piece of face.f | region_content.hpp in_face_ |
| inface.piece | i32 | 1 | [list items] | piece (the cell's local number) | 1 | - | index piece.p | region_content.hpp in_face_ |
| ptree.member_first | i32 | 1 | [cells] + 1 | first tree member of each cell | 1 | - | first ptree.member of cell.i | frontend/triangles/piece_tree.hpp members_ |
| ptree.member | i32 | 1 | [tree members] | piece, in the order the leaves hold them | 1 | - | index piece.p | piece_tree.hpp members_ |
| ptree.node_first | i32 | 1 | [cells] + 1 | first tree node of each cell | 1 | - | first ptree.node_i of cell.i | piece_tree.hpp nodes_ |
| ptree.node_i | i32 | 3 | [tree nodes] | first count second: leaf members first..first+count (local to the cell's members), second child node (local), 0: none | 1 | - |  | piece_tree.hpp Node |
| ptree.node_f | f32 | 6 | [tree nodes] | lo(3) hi(3) of the box | m | cell |  | piece_tree.hpp Node |
| cell.tolerance | f32 | 1 | [cells] | length within which a point lies on a surface's plane | m | - |  | region_content.hpp tolerance_ |
| emitter.first | i32 | 1 | [cells] + 1 | first emitter of each cell | 1 | - | first emitter.piece of cell.i | frontend/triangles/region_emitters.hpp list_ |
| emitter.piece | i32 | 1 | [emitters] | the emitting piece (local to the cell) | 1 | - | index piece.p | frontend/triangles/region_emitters.hpp Emitter::piece |
| emitter.back | u8 | 1 | [emitters] | 1: the emitting side is the back | 1 | - |  | frontend/triangles/region_emitters.hpp Emitter::back |
| emitter.f | f32 | 16 | [emitters] | radiance(3) area p0(3) p1(3) p2(3) normal(3) | W/(sr m^2), m^2, m | cell |  | frontend/triangles/region_emitters.hpp Emitter |
| emitter.cum_first | i32 | 1 | [cells] + 1 | first cumulative value of each cell | 1 | - | first emitter.cumulative of cell.i | frontend/triangles/region_emitters.hpp cumulative_ |
| emitter.cumulative | f32 | 1 | [cumulative values] | the cumulative power share by emitter | 1 | - |  | frontend/triangles/region_emitters.hpp cumulative_ |
| emitter.share_first | i32 | 1 | [cells] + 1 | first share of each cell | 1 | - | first emitter.share of cell.i | frontend/triangles/region_emitters.hpp share_ |
| emitter.share | f32 | 1 | [shares] | the power share by emitter | 1 | - |  | frontend/triangles/region_emitters.hpp share_ |
| emitter.total | f32 | 1 | [cells] | total power of the cell's emitters | 1 | - |  | frontend/triangles/region_emitters.hpp total_ |
| emitter.node_first | i32 | 1 | [cells] + 1 | first emitter-tree node of each cell | 1 | - | first emitter.node_i of cell.i | frontend/triangles/region_emitters.hpp nodes_ |
| emitter.node_i | i32 | 4 | [emitter nodes] | left right first count (children local to the cell, -1: none; first/count into emitter.order of the cell) | 1 | - |  | frontend/triangles/region_emitters.hpp Node |
| emitter.node_f | f32 | 8 | [emitter nodes] | lo(3) hi(3) share_min per_area_min | m | cell |  | frontend/triangles/region_emitters.hpp Node |
| emitter.order_first | i32 | 1 | [cells] + 1 | first order value of each cell | 1 | - | first emitter.order of cell.i | frontend/triangles/region_emitters.hpp order_ |
| emitter.order | i32 | 1 | [order values] | emitter numbers in tree order | 1 | - | index emitter.piece | frontend/triangles/region_emitters.hpp order_ |
| body.cell_first | i32 | 1 | [cells] + 1 | first face list of each cell | 1 | - | first_of_lists body.first of cell.i | triangle_region.cpp Parts::bodies |
| body.first | i32 | 1 | [face lists] + 1 | first body of each face (the transmitting closed meshes' cross sections that reach it) | 1 | - | first body.mat of face.f | triangle_region.cpp Parts::bodies |
| body.mat | i32 | 1 | [bodies] | the body's material | 1 | - | index material.f | frontend/triangles/blocked.hpp BodySection::material |
| body.section.v | f32 | 2 | [vertices of all polygons] | polygon vertices (s t) | face units | face s,t |  | frontend/triangles/blocked.hpp BodySection::section |
| body.section.polys | i32 | 1 | [polygons] | vertex count of each polygon | 1 | - |  | frontend/triangles/blocked.hpp BodySection::section |
| body.section.poly_first | i32 | 1 | [polygons] + 1 | first vertex of each polygon | 1 | - | first body.section.v of body.section.polys | frontend/triangles/blocked.hpp BodySection::section |
| body.section.first | i32 | 1 | [owners] + 1 | first polygon of each body | 1 | - | first body.section.polys of body.mat | frontend/triangles/blocked.hpp BodySection::section |
| solid.member_first | i32 | 1 | [cells] + 1 | first member of each cell's tree of glass solids | 1 | - | first solid.member of cell.i | formula_cell.cpp State::solid_index |
| solid.member | i32 | 1 | [solid members] | piece lying in no face of a transmitting closed mesh | 1 | - | index piece.p | formula_cell.cpp SolidIndex |
| solid.node_first | i32 | 1 | [cells] + 1 | first node of each cell's solid tree | 1 | - | first solid.node_i of cell.i | formula_geometry.hpp TriangleTree::nodes_ |
| solid.node_i | i32 | 3 | [solid nodes] | first count second (as ptree.node_i) | 1 | - |  | formula_geometry.hpp TriangleTree::Node |
| solid.node_f | f32 | 6 | [solid nodes] | lo(3) hi(3) | m | cell |  | formula_geometry.hpp TriangleTree::Node |
| cell.counts | i32 | 6 | [cells] | l_p l_d l_u emitter_points order direction_tent | 1 | - |  | include/bolt/frontend/formula/formula_cell.hpp FormulaCounts |
| patchset.i | i32 | 5 | [cells] | present K leaving_count arriving_count first_box (first patch that is a box; box patches belong to media) | 1 | - |  | frontend/formula/formula_patches.hpp PatchSet, PatchShape::first_box |
| plane.f | f32 | 4 | [planes] | n(3) d: the plane n . x = d that cuts the pieces | m | cell |  | frontend/formula/formula_patches.hpp PatchShape::planes |
| plane.f.first | i32 | 1 | [cells] + 1 | first item of each cell in plane.f | 1 | - | first plane.f of cell.i | frontend/formula/formula_patches.hpp PatchShape::planes |
| frag.piece | i32 | 1 | [fragments] | the piece the fragment is of (local) | 1 | - | index piece.p | frontend/formula/formula_patches.hpp Fragment::piece |
| frag.piece.first | i32 | 1 | [cells] + 1 | first item of each cell in frag.piece | 1 | - | first frag.piece of cell.i | frontend/formula/formula_patches.hpp Fragment::piece |
| frag.i | i32 | 3 | [fragments] | entry_piece patch_front patch_back (local; -1 none) | 1 | - |  | frontend/formula/formula_patches.hpp Fragment |
| frag.f | f32 | 7 | [fragments] | area centroid(3) normal(3) | m^2, m | cell |  | frontend/formula/formula_patches.hpp Fragment |
| frag.st | f32 | 2 | [vertices] | the fragment's polygon in the face's coordinates (s t) | face units | face |  | frontend/formula/formula_patches.hpp Fragment::st |
| frag.st.first | i32 | 1 | [lists] + 1 | first item of each list in frag.st | 1 | - | first frag.st of frag.piece | frontend/formula/formula_patches.hpp Fragment::st |
| frag.st.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in frag.st | 1 | - | first_of_lists frag.st.first of cell.i | frontend/formula/formula_patches.hpp Fragment::st |
| frag.poly | f32 | 3 | [vertices] | the fragment's polygon in space | m | cell |  | frontend/formula/formula_patches.hpp Fragment::poly |
| frag.poly.first | i32 | 1 | [lists] + 1 | first item of each list in frag.poly | 1 | - | first frag.poly of frag.piece | frontend/formula/formula_patches.hpp Fragment::poly |
| frag.poly.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in frag.poly | 1 | - | first_of_lists frag.poly.first of cell.i | frontend/formula/formula_patches.hpp Fragment::poly |
| patch.mat | i32 | 1 | [patches] | material | 1 | - | index material.f | frontend/formula/formula_patches.hpp Patch::material |
| patch.mat.first | i32 | 1 | [cells] + 1 | first item of each cell in patch.mat | 1 | - | first patch.mat of cell.i | frontend/formula/formula_patches.hpp Patch::material |
| patch.i | i32 | 10 | [patches] | side face surface chart uniform diffuse_average box dark leaving_first arriving_first (indices local to the cell's patch set; first = first state of the patch among the cell's leaving / arriving states) | 1 | - |  | frontend/formula/formula_patches.hpp Patch, PatchSet::leaving_first_, arriving_first_, dark_ |
| patch.f | f32 | 30 | [patches] | area frame t1(3) t2(3) m(3) normal(3) rho(3) emitted(3) measure centroid(3) radius half(2) volume extent(3) | m, m^2 | cell |  | frontend/formula/formula_patches.hpp Patch |
| patch.frag | i32 | 1 | [items] | fragments of the patch (local) | 1 | - | index frag.piece | frontend/formula/formula_patches.hpp Patch::fragments |
| patch.frag.first | i32 | 1 | [lists] + 1 | first item of each list in patch.frag | 1 | - | first patch.frag of patch.mat | frontend/formula/formula_patches.hpp Patch::fragments |
| patch.frag.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patch.frag | 1 | - | first_of_lists patch.frag.first of cell.i | frontend/formula/formula_patches.hpp Patch::fragments |
| patch.hull | f32 | 3 | [vertices] | the patch's hull polygon | m | cell |  | frontend/formula/formula_patches.hpp Patch::hull |
| patch.hull.first | i32 | 1 | [lists] + 1 | first item of each list in patch.hull | 1 | - | first patch.hull of patch.mat | frontend/formula/formula_patches.hpp Patch::hull |
| patch.hull.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patch.hull | 1 | - | first_of_lists patch.hull.first of cell.i | frontend/formula/formula_patches.hpp Patch::hull |
| patch.nb | i32 | 1 | [items] | neighbouring patches (local) | 1 | - | index patch.mat | frontend/formula/formula_patches.hpp Patch::neighbours |
| patch.nb.first | i32 | 1 | [lists] + 1 | first item of each list in patch.nb | 1 | - | first patch.nb of patch.mat | frontend/formula/formula_patches.hpp Patch::neighbours |
| patch.nb.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patch.nb | 1 | - | first_of_lists patch.nb.first of cell.i | frontend/formula/formula_patches.hpp Patch::neighbours |
| patch.rnb | i32 | 1 | [items] | neighbouring patches of the rows (local) | 1 | - | index patch.mat | frontend/formula/formula_patches.hpp Patch::row_neighbours |
| patch.rnb.first | i32 | 1 | [lists] + 1 | first item of each list in patch.rnb | 1 | - | first patch.rnb of patch.mat | frontend/formula/formula_patches.hpp Patch::row_neighbours |
| patch.rnb.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patch.rnb | 1 | - | first_of_lists patch.rnb.first of cell.i | frontend/formula/formula_patches.hpp Patch::row_neighbours |
| patchset.adjacent | i32 | 1 | [items] | patches sharing an edge with the patch (local) | 1 | - | index patch.mat | frontend/formula/formula_patches.hpp PatchShape::adjacent |
| patchset.adjacent.first | i32 | 1 | [lists] + 1 | first item of each list in patchset.adjacent | 1 | - | first patchset.adjacent of patch.mat | frontend/formula/formula_patches.hpp PatchShape::adjacent |
| patchset.adjacent.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patchset.adjacent | 1 | - | first_of_lists patchset.adjacent.first of cell.i | frontend/formula/formula_patches.hpp PatchShape::adjacent |
| patchset.crossing | i32 | 1 | [items] | planes (local) that cross the piece, in the order of its fragment signs | 1 | - | index plane.f | frontend/formula/formula_patches.hpp PatchShape::crossing |
| patchset.crossing.first | i32 | 1 | [lists] + 1 | first item of each list in patchset.crossing | 1 | - | first patchset.crossing of piece.p | frontend/formula/formula_patches.hpp PatchShape::crossing |
| patchset.crossing.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patchset.crossing | 1 | - | first_of_lists patchset.crossing.first of cell.i | frontend/formula/formula_patches.hpp PatchShape::crossing |
| patchset.piece_fragments | i32 | 1 | [items] | fragments (local) of the piece | 1 | - | index frag.piece | frontend/formula/formula_patches.hpp PatchShape::piece_fragments |
| patchset.piece_fragments.first | i32 | 1 | [lists] + 1 | first item of each list in patchset.piece_fragments | 1 | - | first patchset.piece_fragments of piece.p | frontend/formula/formula_patches.hpp PatchShape::piece_fragments |
| patchset.piece_fragments.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patchset.piece_fragments | 1 | - | first_of_lists patchset.piece_fragments.first of cell.i | frontend/formula/formula_patches.hpp PatchShape::piece_fragments |
| patchset.signs | i8 | 1 | [items] | the fragment's side of each plane of crossing[piece]: 1 or -1 | 1 | - |  | frontend/formula/formula_patches.hpp PatchShape::signs |
| patchset.signs.first | i32 | 1 | [lists] + 1 | first item of each list in patchset.signs | 1 | - | first patchset.signs of frag.piece | frontend/formula/formula_patches.hpp PatchShape::signs |
| patchset.signs.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patchset.signs | 1 | - | first_of_lists patchset.signs.first of cell.i | frontend/formula/formula_patches.hpp PatchShape::signs |
| patchset.by_signs | i32 | 1 | [items] | the fragments the (piece, signs) table holds (its key: the fragment's piece and its signs), ascending | 1 | - | index frag.piece | frontend/formula/formula_patches.hpp PatchShape::by_signs |
| patchset.by_signs.first | i32 | 1 | [cells] + 1 | first item of each cell in patchset.by_signs | 1 | - | first patchset.by_signs of cell.i | frontend/formula/formula_patches.hpp PatchShape::by_signs |
| patchset.by_entry.key | i32 | 2 | [keys] | piece, entry_piece of a key of the by_entry table, ascending by (piece, entry_piece) | 1 | - |  | frontend/formula/formula_patches.hpp PatchShape::by_entry |
| patchset.by_entry.key.first | i32 | 1 | [cells] + 1 | first item of each cell in patchset.by_entry.key | 1 | - | first patchset.by_entry.key of cell.i | frontend/formula/formula_patches.hpp PatchShape::by_entry |
| patchset.by_entry.frag | i32 | 1 | [items] | fragments of the key, in the table's order | 1 | - | index frag.piece | frontend/formula/formula_patches.hpp PatchShape::by_entry |
| patchset.by_entry.frag.first | i32 | 1 | [lists] + 1 | first item of each list in patchset.by_entry.frag | 1 | - | first patchset.by_entry.frag of patchset.by_entry.key | frontend/formula/formula_patches.hpp PatchShape::by_entry |
| patchset.by_entry.frag.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patchset.by_entry.frag | 1 | - | first_of_lists patchset.by_entry.frag.first of cell.i | frontend/formula/formula_patches.hpp PatchShape::by_entry |
| patchset.by_piece.key | i32 | 1 | [keys] | entry piece of a key of the by_piece table, ascending | 1 | - |  | frontend/formula/formula_patches.hpp PatchShape::by_piece |
| patchset.by_piece.key.first | i32 | 1 | [cells] + 1 | first item of each cell in patchset.by_piece.key | 1 | - | first patchset.by_piece.key of cell.i | frontend/formula/formula_patches.hpp PatchShape::by_piece |
| patchset.by_piece.frag | i32 | 1 | [items] | fragments whose entry piece is the key | 1 | - | index frag.piece | frontend/formula/formula_patches.hpp PatchShape::by_piece |
| patchset.by_piece.frag.first | i32 | 1 | [lists] + 1 | first item of each list in patchset.by_piece.frag | 1 | - | first patchset.by_piece.frag of patchset.by_piece.key | frontend/formula/formula_patches.hpp PatchShape::by_piece |
| patchset.by_piece.frag.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in patchset.by_piece.frag | 1 | - | first_of_lists patchset.by_piece.frag.first of cell.i | frontend/formula/formula_patches.hpp PatchShape::by_piece |
| sol.u | f32 | 3 | [global unknowns] (entries first, then the private sets', num.private_first) | the solved value of each unknown (private sets: leaving radiance of the state; entries: the entry's value) | radiance W/(sr m^2) unless said | per cell face / patch |  | backend/solve/solution.hpp FieldSolution::u |
| sol.xu | f32 | 3 | [global unknowns] (entries first, then the private sets', num.private_first) | the entries' flux X u (read by the in-entry items) | radiance W/(sr m^2) unless said | per cell face / patch |  | backend/solve/solution.hpp FieldSolution::xu |
| sol.d_pos | f32 | 3 | [global unknowns] (entries first, then the private sets', num.private_first) | flight: where the light of the unknown left its first meeting, offset along the face (shell stop) | radiance W/(sr m^2) unless said | per cell face / patch |  | backend/solve/solution.hpp FieldSolution::d_pos |
| sol.d_dir | f32 | 3 | [global unknowns] (entries first, then the private sets', num.private_first) | flight: the direction offset of the same (shell stop) | radiance W/(sr m^2) unless said | per cell face / patch |  | backend/solve/solution.hpp FieldSolution::d_dir |
| sol.dark | u8 | 1 | [global unknowns] | 1: the unknown is dark (no light reaches it): the reconstruction joins around it | 1 | - |  | backend/solve/solution.hpp FieldSolution::dark |
| sol.flight_local | u8 | 1 | [cells] | 1: the cell's light is local to the flight partition | 1 | - |  | backend/solve/solution.hpp FieldSolution::flight_local |
| product.names | u8 | 1 | text | the product names, one per line; a product's number is its line | 1 | - |  | backend/read/reader.hpp product_names_ |
| product.set | i32 | 1 | [product sets of all cells] | name number (line of product.names) of the set, in the cell's own order (Unknown::set.index) | 1 | - |  | backend/read/reader.hpp product_names_, solution.hpp products |
| product.set.first | i32 | 1 | [cells] + 1 | first item of each cell in product.set | 1 | - | first product.set of cell.i | backend/read/reader.hpp product_names_, solution.hpp products |
| product.value | f32 | 3 | [items] | the set's values, one colour per index | radiance | per cell |  | backend/solve/solution.hpp FieldSolution::products |
| product.value.first | i32 | 1 | [lists] + 1 | first item of each list in product.value | 1 | - | first product.value of product.set | backend/solve/solution.hpp FieldSolution::products |
| product.value.cell_first | i32 | 1 | [cells] + 1 | first list of each cell in product.value | 1 | - | first_of_lists product.value.first of cell.i | backend/solve/solution.hpp FieldSolution::products |
| source.i | i32 | 6 | [cells] | present toward_complete toward_density_lower(has the bound: the emitter tree gives it) sky(has a sky function) analytic_count toward_gap(1: the certificate is withdrawn) | 1 | - |  | unified/source.hpp Source |
| source.f | f32 | 19 | [cells] | bounds: box_lo(3) box_hi(3) cone_axis(3) cone_cosine power(3); rays_power(3) rest_power(3) | m, W | world |  | unified/source.hpp SourceBounds, Source::rays_power, rest_power |
| pencil.i | i32 | 3 | [pencils] | shape(0 sphere,1 cone,2 parallel,3 hemisphere) in_field law_is_spot (a cone's angular law is the spot's: spot_attenuation of law_inner, law_outer) | 1 | - |  | unified/source.hpp SourcePencil |
| pencil.i.first | i32 | 1 | [cells] + 1 | first item of each cell in pencil.i | 1 | - | first pencil.i of cell.i | unified/source.hpp SourcePencil |
| pencil.f | f32 | 21 | [pencils] | origin(3) axis(3) cone_angle strength(3) centre(3) radius power(3) width spacing law_inner law_outer | m, rad, W/sr | world |  | unified/source.hpp SourcePencil, items.cpp Spot::pencil |
| pencil.group.i | i32 | 2 | [emitter groups] | first count: the group's pencils (local to the cell's pencil list) | 1 | - |  | unified/source.hpp EmitterGroup |
| pencil.group.i.first | i32 | 1 | [cells] + 1 | first item of each cell in pencil.group.i | 1 | - | first pencil.group.i of cell.i | unified/source.hpp EmitterGroup |
| pencil.group.f | f32 | 7 | [emitter groups] | longest centre(3) axis(3) (the group's points are made by `points(p)`: a lattice of p*p points in the emitter piece, see format.md) | m | cell |  | unified/source.hpp EmitterGroup |
| reader.flags | i32 | 4 | 1 | empty_cell flight_no_turns connectable has_medium(0: media are refused) | 1 | - |  | backend/read/reader.hpp Reader::empty_, flight_no_turns_, connectable_ |
| reader.surface_sources | i32 | 1 | [cells with surface sources] | cells whose source certificate holds (toward_complete and a density bound) | 1 | - | index cell.i | reader.hpp Reader::surface_sources_ |
| reader.connector_sources | i32 | 1 | [source cells] | cells that have a `toward` source, in the carrier's order (Connector::sources) | 1 | - | index cell.i | backend/read/connect.hpp Connector::sources_ |
| empty.i | i32 | 3 | 1 | present sky_d(the sky lattice of 2 d^2 pencils) as_rays | 1 | - |  | frontend/empty/items.cpp, empty_space.cpp |
| empty.f | f32 | 4 | 1 | centre(3) radius of the scene's bounding sphere | m | world |  | frontend/empty/items.cpp, empty_space.cpp |
| empty.item.i | i32 | 3 | [sources, in the cell's list order] | kind(0 point,1 spot,2 directional,3 constant sky,4 mapped sky) width height (maps) | 1 | - |  | frontend/empty/items.cpp, empty_space.cpp |
| empty.item.f | f32 | 16 | [sources] | position(3) axis(3) colour(3: intensity, irradiance or radiance) inner outer half_angle integral(3) luminance_integral; a directional's axis is its direction | W/sr, rad | world |  | frontend/empty/items.cpp, empty_space.cpp |
| empty.rgb | f32 | 1 | [values] | map pixels r g b, row-major from the top (row j: polar angle pi j / height from +y; column i: azimuth 2 pi i / width, atan2(z, x)) | 1 | - |  | frontend/empty/environment_map.hpp EnvironmentMap |
| empty.rgb.first | i32 | 1 | [sources] + 1 | first value of each source | 1 | - | first empty.rgb of empty.item.i | environment_map.hpp |
| empty.row_cdf | f32 | 1 | [values] | the map's marginal cumulative over rows | 1 | - |  | frontend/empty/environment_map.hpp EnvironmentMap |
| empty.row_cdf.first | i32 | 1 | [sources] + 1 | first value of each source | 1 | - | first empty.row_cdf of empty.item.i | environment_map.hpp |
| empty.column_cdf | f32 | 1 | [values] | the map's conditional cumulative over columns by row | 1 | - |  | frontend/empty/environment_map.hpp EnvironmentMap |
| empty.column_cdf.first | i32 | 1 | [sources] + 1 | first value of each source | 1 | - | first empty.column_cdf of empty.item.i | environment_map.hpp |
| empty.row_weight | f32 | 1 | [values] | the map's row weights | 1 | - |  | frontend/empty/environment_map.hpp EnvironmentMap |
| empty.row_weight.first | i32 | 1 | [sources] + 1 | first value of each source | 1 | - | first empty.row_weight of empty.item.i | environment_map.hpp |
| light.i | i32 | 3 | 1 | edge_ramp patch_split complete_support | 1 | - |  | backend/read/lights.hpp LightMaps::edge_ramp_, patch_split_, complete_support_ |
| light.mapped | u8 | 1 | [cells] | 1: the cell has light maps | 1 | - |  | backend/read/lights.hpp LightMaps::mapped_ |
| light.mapped_cells | i32 | 1 | [mapped cells] | the mapped cells, in the order the direct term visits them | 1 | - | index cell.i | backend/read/lights.hpp LightMaps::cells_ |
| light.pencil_base | i64 | 1 | [cells + 1] | the first pencil number (global) of each cell's pencils | 1 | - |  | backend/read/lights.hpp LightMaps::pencil_base_ |
| light.pencil_total | i64 | 1 | 1 | the number of pencils over all cells | 1 | - |  | backend/read/lights.hpp LightMaps::pencil_total_ |
| light.opaque_support | f32 | 9 | [triangles] | the corners of the opaque support triangles | m | world |  | backend/read/lights.hpp LightMaps::opaque_support_ |
| light.support_boxes | f32 | 6 | [boxes] | lo(3) hi(3) of the support boxes | m | world |  | backend/read/lights.hpp LightMaps::support_boxes_ |
| light.excluded | f32 | 4 | [bounds] | centre(3) radius of the bounds excluded from the support | m | world |  | backend/read/lights.hpp LightMaps::excluded_ |
| bin.i | i32 | 5 | [bins] | group neighbour(3) shaped (-1: none) of the lamp's bins of the cell | 1 | - |  | backend/read/lights.hpp LightMaps::Bin |
| bin.i.first | i32 | 1 | [cells] + 1 | first item of each cell in bin.i | 1 | - | first bin.i of cell.i | backend/read/lights.hpp LightMaps::Bin |
| bin.f | f32 | 9 | [bins] | vertex(3x3) of the bin's triangle | m | world |  | backend/read/lights.hpp LightMaps::Bin::vertex |
| lighttri.key | u64 | 1 | [triangles] | the cell's triangle key, ascending | 1 | - |  | backend/read/lights.hpp LightMaps::triangle_of_ |
| lighttri.key.first | i32 | 1 | [cells] + 1 | first item of each cell in lighttri.key | 1 | - | first lighttri.key of cell.i | backend/read/lights.hpp LightMaps::triangle_of_ |
| lighttri.index | i32 | 1 | [triangles] | the triangle's number in the cell's opaque list | 1 | - |  | backend/read/lights.hpp LightMaps::triangle_of_ |
| lmap.i | i32 | 4 | [maps] | pencil(index in the cell's pencil list) mode(0 lines,1 raster) views table(the triangle table of the map, -1 none) | 1 | - |  | backend/pencil/visibility_map.hpp PencilMap |
| lmap.i.first | i32 | 1 | [cells] + 1 | first item of each cell in lmap.i | 1 | - | first lmap.i of cell.i | backend/pencil/visibility_map.hpp PencilMap |
| lmap.origin_cell | i32 | 1 | [items] | the cell that holds the view's origin strictly (a perspective view), -1 else: one value a view | 1 | - | index_or_-1 cell.i | backend/pencil/visibility_map.hpp PencilMap::origin_cell |
| lmap.origin_cell.first | i32 | 1 | [lists] + 1 | first item of each list in lmap.origin_cell | 1 | - | first lmap.origin_cell of lmap.i | backend/pencil/visibility_map.hpp PencilMap::origin_cell |
| lmap.unlent | i32 | 1 | [items] | cells that hold content and do not lend triangles | 1 | - | index cell.i | backend/pencil/visibility_map.hpp PencilMap::unlent_cells |
| lmap.unlent.first | i32 | 1 | [lists] + 1 | first item of each list in lmap.unlent | 1 | - | first lmap.unlent of lmap.i | backend/pencil/visibility_map.hpp PencilMap::unlent_cells |
| ltri.size | i32 | 1 | [tables] | the number of triangles of each table | 1 | - |  | backend/pencil/visibility_map.hpp PencilMap::triangle_index |
| ltri.index | i32 | 1 | [items] | triangle number, ordered by (cell, key) | 1 | - |  | backend/pencil/visibility_map.hpp PencilMap::triangle_index |
| ltri.index.first | i32 | 1 | [lists] + 1 | first item of each list in ltri.index | 1 | - | first ltri.index of ltri.size | backend/pencil/visibility_map.hpp PencilMap::triangle_index |
| ltri.cell | i32 | 1 | [items] | the triangle's cell (same rows as ltri.index) | 1 | - | index cell.i | backend/pencil/visibility_map.hpp PencilTriangleId::cell |
| ltri.key | u64 | 1 | [items] | the triangle's key in its cell (same rows) | 1 | - |  | backend/pencil/visibility_map.hpp PencilTriangleId::key |
| lview.f | f32 | 16 | [views] | origin(3) forward(3) ax(3) ay(3) b_lo b_hi shift_a shift_b | m | world |  | backend/pencil/pencil.hpp PencilView |
| lview.f.first | i32 | 1 | [lists] + 1 | first item of each list in lview.f | 1 | - | first lview.f of lmap.i | backend/pencil/pencil.hpp PencilView |
| lview.i | i32 | 5 | [views] | kind(0 perspective,1 parallel) width height border keep_present | 1 | - |  | pencil.hpp PencilView |
| lview.keep | u8 | 1 | [items] | the view's keep mask (width x height), empty: keep all | 1 | - |  | pencil.hpp PencilView::keep |
| lview.keep.first | i32 | 1 | [lists] + 1 | first item of each list in lview.keep | 1 | - | first lview.keep of lview.f | pencil.hpp PencilView::keep |
| lview.component.src | i32 | 1 | [distinct component lists] | the first view that has the list | 1 | - | index lview.i | backend/pencil/visibility_map.hpp PencilMap::component |
| lview.component | i32 | 1 | [items] | the connected same-facing component of each lent triangle (-1: edge-on to the origin), triangles in the order of the carrier's cells and their lent triangles (the order of ltri.index); one list for each distinct content | 1 | - |  | backend/pencil/visibility_map.hpp PencilMap::component |
| lview.component.first | i32 | 1 | [lists] + 1 | first item of each list in lview.component | 1 | - | first lview.component of lview.component.src | backend/pencil/visibility_map.hpp PencilMap::component |
| lview.component.of | i32 | 1 | [views] | the list of lview.component the view has | 1 | - | index lview.component.src | backend/pencil/visibility_map.hpp PencilMap::component |
| lhit.cell | i32 | 1 | [lattice points] | the cell the line met first (-1: none) | 1 | - | index_or_-1 cell.i | backend/pencil/visibility_map.hpp PencilHit::cell |
| lhit.cell.first | i32 | 1 | [lists] + 1 | first item of each list in lhit.cell | 1 | - | first lhit.cell of lview.f | backend/pencil/visibility_map.hpp PencilHit::cell |
| lhit.i | i32 | 3 | [lattice points] | kind(0 none,1 surface,2 absorbed,3 turned,4 emitter,5 unresolved) key_known side | 1 | - |  | backend/pencil/visibility_map.hpp PencilHit |
| lhit.key | u64 | 1 | [lattice points] | the surface's key in its cell | 1 | - |  | backend/pencil/visibility_map.hpp PencilHit::key |
| lhit.f | f32 | 7 | [lattice points] | unresolved(3) distance normal(3) | m | world |  | backend/pencil/visibility_map.hpp PencilHit |
| lcell.i | i32 | 5 | [lattice cells] | partial count overflow group_overflow groups of the lattice cell (row-major in the view) | 1 | - |  | backend/pencil/visibility_map.hpp PencilCell |
| lcell.i.first | i32 | 1 | [lists] + 1 | first item of each list in lcell.i | 1 | - | first lcell.i of lview.f | backend/pencil/visibility_map.hpp PencilCell |
| lcell.plane.f | f32 | 5 | [planes] | normal(3) offset cover of the planes of lent triangles that reach the lattice cell (count of them) | m | world |  | backend/pencil/visibility_map.hpp PencilCell::Plane |
| lcell.plane.f.first | i32 | 1 | [lists] + 1 | first item of each list in lcell.plane.f | 1 | - | first lcell.plane.f of lcell.i | backend/pencil/visibility_map.hpp PencilCell::Plane |
| lcell.plane.i | i32 | 2 | [planes] | covered varies (same rows as lcell.plane.f) | 1 | - |  | backend/pencil/visibility_map.hpp PencilCell::Plane |
| lcell.group.f | f32 | 2 | [groups] | nearest farthest of the surface groups of the lattice cell (groups of them) | m | world |  | backend/pencil/visibility_map.hpp PencilCell::Group |
| lcell.group.f.first | i32 | 1 | [lists] + 1 | first item of each list in lcell.group.f | 1 | - | first lcell.group.f of lcell.i | backend/pencil/visibility_map.hpp PencilCell::Group |
| lcell.group.i | i32 | 3 | [groups] | component open sheets (same rows as lcell.group.f) | 1 | - |  | backend/pencil/visibility_map.hpp PencilCell::Group |
| ledge.key | i32 | 5 | [edge fields] | cell pencil view width height | 1 | - |  | backend/read/lights.hpp LightMaps::EdgeField |
| ledge.dx | i16 | 1 | [items] | the x offset (lattice cells, 16000: none) from each lattice cell to the nearest cell that has a 4-neighbour of another first meeting (row-major in the view) | 1 | - |  | backend/read/lights.hpp LightMaps::EdgeField::dx |
| ledge.dx.first | i32 | 1 | [lists] + 1 | first item of each list in ledge.dx | 1 | - | first ledge.dx of ledge.key | backend/read/lights.hpp LightMaps::EdgeField::dx |
| ledge.dy | i16 | 1 | [items] | the y offset of the same (same rows as ledge.dx) | 1 | - |  | backend/read/lights.hpp LightMaps::EdgeField::dy |
| ledge.dy.first | i32 | 1 | [lists] + 1 | first item of each list in ledge.dy | 1 | - | first ledge.dy of ledge.key | backend/read/lights.hpp LightMaps::EdgeField::dy |
| ledge.partner | i32 | 1 | [items] | the lattice cell (y * width + x of the same view) across the change next to the nearest such cell, -1: none (same rows as ledge.dx) | 1 | - |  | backend/read/lights.hpp LightMaps::EdgeField::partner |
| ledge.partner.first | i32 | 1 | [lists] + 1 | first item of each list in ledge.partner | 1 | - | first ledge.partner of ledge.key | backend/read/lights.hpp LightMaps::EdgeField::partner |
| surf.fit.i | i32 | 8 | [fits] | cell chart low(3) size(3): the grid of quadratic B-spline nodes, node (a, b, c) counted from low at (a * size1 + b) * size2 + c (fit.cpp Grid) | 1 | - |  | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node Fit, Grid |
| surf.fit.f | f32 | 4 | [fits] | pitch(1) origin(3) of the chart's lattice: a node's polynomial is in the offset from the origin, in pitches | m | cell |  | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node Fit::pitch, Fit::origin |
| surf.node.f | f32 | 19 | [nodes] | mass centre(3) mean(3) limit(3) gradient(3x3, [i][channel]): single precision as the CPU holds them | 1 | lattice units |  | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node Node |
| surf.node.f.first | i32 | 1 | [lists] + 1 | first item of each list in surf.node.f | 1 | - | first surf.node.f of surf.fit.i | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node Node |
| surf.knots0 | f32 | 2 | [knots] | the chart metric's piecewise-linear knots along axis 0 (x, lattice); fewer than 2: x / pitch | m | cell |  | unified/abilities.hpp SurfaceMetric |
| surf.knots0.first | i32 | 1 | [lists] + 1 | first item of each list in surf.knots0 | 1 | - | first surf.knots0 of surf.fit.i | unified/abilities.hpp SurfaceMetric |
| surf.knots1 | f32 | 2 | [knots] | knots along axis 1 | m | cell |  | unified/abilities.hpp SurfaceMetric |
| surf.knots1.first | i32 | 1 | [lists] + 1 | first item of each list in surf.knots1 | 1 | - | first surf.knots1 of surf.fit.i | unified/abilities.hpp SurfaceMetric |
| surf.knots2 | f32 | 2 | [knots] | knots along axis 2 | m | cell |  | unified/abilities.hpp SurfaceMetric |
| surf.knots2.first | i32 | 1 | [lists] + 1 | first item of each list in surf.knots2 | 1 | - | first surf.knots2 of surf.fit.i | unified/abilities.hpp SurfaceMetric |
| surf.term.i | i32 | 2 | [terms] | cell arrival (the term's number; negative -1-j: whole reflected radiance of the diffuse leaving row j) | 1 | - |  | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node terms |
| surf.term.fit | i32 | 1 | [terms] | the fit that answers the term | 1 | - | index surf.fit.i | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node terms |
| surf.field.fit.i | i32 | 8 | [fits] | cell chart low(3) size(3): the grid of quadratic B-spline nodes, node (a, b, c) counted from low at (a * size1 + b) * size2 + c (fit.cpp Grid) | 1 | - |  | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node Fit, Grid |
| surf.field.fit.f | f32 | 4 | [fits] | pitch(1) origin(3) of the chart's lattice: a node's polynomial is in the offset from the origin, in pitches | m | cell |  | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node Fit::pitch, Fit::origin |
| surf.field.node.f | f32 | 19 | [nodes] | mass centre(3) mean(3) limit(3) gradient(3x3, [i][channel]): single precision as the CPU holds them | 1 | lattice units |  | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node Node |
| surf.field.node.f.first | i32 | 1 | [lists] + 1 | first item of each list in surf.field.node.f | 1 | - | first surf.field.node.f of surf.field.fit.i | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node Node |
| surf.field.knots0 | f32 | 2 | [knots] | the chart metric's piecewise-linear knots along axis 0 (x, lattice); fewer than 2: x / pitch | m | cell |  | unified/abilities.hpp SurfaceMetric |
| surf.field.knots0.first | i32 | 1 | [lists] + 1 | first item of each list in surf.field.knots0 | 1 | - | first surf.field.knots0 of surf.field.fit.i | unified/abilities.hpp SurfaceMetric |
| surf.field.knots1 | f32 | 2 | [knots] | knots along axis 1 | m | cell |  | unified/abilities.hpp SurfaceMetric |
| surf.field.knots1.first | i32 | 1 | [lists] + 1 | first item of each list in surf.field.knots1 | 1 | - | first surf.field.knots1 of surf.field.fit.i | unified/abilities.hpp SurfaceMetric |
| surf.field.knots2 | f32 | 2 | [knots] | knots along axis 2 | m | cell |  | unified/abilities.hpp SurfaceMetric |
| surf.field.knots2.first | i32 | 1 | [lists] + 1 | first item of each list in surf.field.knots2 | 1 | - | first surf.field.knots2 of surf.field.fit.i | unified/abilities.hpp SurfaceMetric |
| surf.field.term.i | i32 | 2 | [terms] | cell arrival (the term's number; negative -1-j: whole reflected radiance of the diffuse leaving row j) | 1 | - |  | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node terms |
| surf.field.term.fit | i32 | 1 | [terms] | the fit that answers the term | 1 | - | index surf.field.fit.i | backend/read/spatial/project.inc Reader::SurfaceTable, spatial/fit.cpp Grid, Node terms |
| barrier.i | i32 | 2 | [barriers] | cell chart: a chart whose lattice a dark strip stretches, by the calibration's nodes (ascending by cell, then chart) | 1 | - |  | backend/read/spatial/transport.hpp BroadLayout::barriers, unified/abilities.hpp SurfaceMetric |
| barrier.knots0 | f32 | 2 | [knots] | the barrier metric's piecewise-linear knots along axis 0 (x, lattice); fewer than 2: x / pitch | m | cell |  | backend/read/spatial/transport.hpp BroadLayout::barriers, unified/abilities.hpp SurfaceMetric |
| barrier.knots0.first | i32 | 1 | [lists] + 1 | first item of each list in barrier.knots0 | 1 | - | first barrier.knots0 of barrier.i | backend/read/spatial/transport.hpp BroadLayout::barriers, unified/abilities.hpp SurfaceMetric |
| barrier.knots1 | f32 | 2 | [knots] | knots along axis 1 | m | cell |  | backend/read/spatial/transport.hpp BroadLayout::barriers, unified/abilities.hpp SurfaceMetric |
| barrier.knots1.first | i32 | 1 | [lists] + 1 | first item of each list in barrier.knots1 | 1 | - | first barrier.knots1 of barrier.i | backend/read/spatial/transport.hpp BroadLayout::barriers, unified/abilities.hpp SurfaceMetric |
| barrier.knots2 | f32 | 2 | [knots] | knots along axis 2 | m | cell |  | backend/read/spatial/transport.hpp BroadLayout::barriers, unified/abilities.hpp SurfaceMetric |
| barrier.knots2.first | i32 | 1 | [lists] + 1 | first item of each list in barrier.knots2 | 1 | - | first barrier.knots2 of barrier.i | backend/read/spatial/transport.hpp BroadLayout::barriers, unified/abilities.hpp SurfaceMetric |
| dir.chart.i | i32 | 5 | [charts] | id k n normal_axis nodes (k: native square count per side; n: octahedron size, 0 = native; normal_axis -1 none) | 1 | - |  | frontend/formula/directional_projection.hpp observation::Chart |
| dir.chart.i.first | i32 | 1 | [cells] + 1 | first item of each cell in dir.chart.i | 1 | - | first dir.chart.i of cell.i | frontend/formula/directional_projection.hpp observation::Chart |
| dir.chart.f | f32 | 13 | [charts] | pitch frame t1(3) t2(3) m(3) offset(3) of the chart's directions; offset: the lattice index the chart counts from | m | cell |  | frontend/formula/directional_projection.hpp observation::Chart |
| dir.axes | f32 | 3 | [axes] | the angular basis directions | 1 | cell |  | frontend/formula/directional_projection.hpp observation::Chart::directions::axes |
| dir.axes.first | i32 | 1 | [lists] + 1 | first item of each list in dir.axes | 1 | - | first dir.axes of dir.chart.f | frontend/formula/directional_projection.hpp observation::Chart::directions::axes |
| dir.index | i32 | 1 | [values] | octahedron lattice index to axis (-1 none), (i + n)(2n + 1) + j + n) * 2 + (z < 0) | 1 | - |  | frontend/formula/directional_projection.hpp observation::Chart::directions::index |
| dir.index.first | i32 | 1 | [lists] + 1 | first item of each list in dir.index | 1 | - | first dir.index of dir.chart.f | frontend/formula/directional_projection.hpp observation::Chart::directions::index |
| dir.knots0 | f32 | 2 | [knots] | the chart metric's knots along axis 0 | m | cell |  | frontend/formula/directional_projection.hpp observation::Chart::metric |
| dir.knots0.first | i32 | 1 | [lists] + 1 | first item of each list in dir.knots0 | 1 | - | first dir.knots0 of dir.chart.f | frontend/formula/directional_projection.hpp observation::Chart::metric |
| dir.knots1 | f32 | 2 | [knots] | knots along axis 1 | m | cell |  | frontend/formula/directional_projection.hpp observation::Chart::metric |
| dir.knots1.first | i32 | 1 | [lists] + 1 | first item of each list in dir.knots1 | 1 | - | first dir.knots1 of dir.chart.f | frontend/formula/directional_projection.hpp observation::Chart::metric |
| dir.knots2 | f32 | 2 | [knots] | knots along axis 2 | m | cell |  | frontend/formula/directional_projection.hpp observation::Chart::metric |
| dir.knots2.first | i32 | 1 | [lists] + 1 | first item of each list in dir.knots2 | 1 | - | first dir.knots2 of dir.chart.f | frontend/formula/directional_projection.hpp observation::Chart::metric |
| dir.node_key | i32 | 3 | [nodes] | the lattice index (i, j, k) of each node, ascending lexicographically (the CPU map's order): a node is found by binary search of its index, the directions of node n are rows n * D .. n * D + D - 1 of dir.bin.in / dir.bin.out in the chart's list | 1 | - |  | frontend/formula/directional_projection.hpp observation::Chart::nodes |
| dir.node_key.first | i32 | 1 | [lists] + 1 | first item of each list in dir.node_key | 1 | - | first dir.node_key of dir.chart.f | frontend/formula/directional_projection.hpp observation::Chart::nodes |
| dir.bin.in | f32 | 4 | [node directions] | the light arriving along the direction (3) and the node's mass of the direction: one float4 a direction | radiance | cell |  | frontend/formula/directional_projection.hpp observation::Chart::Bin::in, mass |
| dir.bin.in.first | i32 | 1 | [lists] + 1 | first item of each list in dir.bin.in | 1 | - | first dir.bin.in of dir.chart.f | frontend/formula/directional_projection.hpp observation::Chart::Bin::in, mass |
| dir.bin.out | f32 | 4 | [node directions] | the light leaving along the direction (3) and 0 (the fourth float pads the row; same rows as dir.bin.in) | radiance | cell |  | frontend/formula/directional_projection.hpp observation::Chart::Bin::out |
| dir.arriving | f32 | 3 | [arriving states] | the cell's arriving directional vector (Reader::directional_) | radiance | - |  | backend/read/reader.hpp DirectionalRow::arriving |
| dir.arriving.first | i32 | 1 | [cells] + 1 | first item of each cell in dir.arriving | 1 | - | first dir.arriving of cell.i | backend/read/reader.hpp DirectionalRow::arriving |
| dir.leaving | f32 | 3 | [leaving states] | the cell's leaving directional vector | radiance | - |  | backend/read/reader.hpp DirectionalRow::leaving |
| dir.leaving.first | i32 | 1 | [cells] + 1 | first item of each cell in dir.leaving | 1 | - | first dir.leaving of cell.i | backend/read/reader.hpp DirectionalRow::leaving |
<!-- sections end -->
