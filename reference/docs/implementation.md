# The C++ implementation: what each stage computes

This is the specification of `cpp/`: the implementation of BOLT on the CPU, written from the
mathematics. Equation names in parentheses are those of [`formulation.md`](formulation.md).
Where this file and the formulation disagree, the formulation is right and this file is
corrected.

The implementation exists to be right and to be read. Every stage has ONE realisation, the
plainest one that is exact or converges to the exact value, and every stage has an identity
that is checked without looking at a picture. Speed is whatever that costs.

## 0. Rules that hold everywhere

1. **One real type and one list of numerical thresholds, both the user's choice.** Every
   real number is a `Real` (`core/real.hpp`); no other floating type is written anywhere.
   Every number that exists because of rounding or truncation (a sliver's area against its
   grid cell, the distance below which two vertices are one, a tie at a plane or at a
   square's boundary, the weight at which a walk or a chain of sharp events is cut, the
   tolerance an identity is held to) is a NAMED member of one structure
   (`core/numerics.hpp`), says in one line what it guards and relative to what, and is used
   by name: no such literal stands in the code or in a check. Every threshold has a
   written default under each type: a literal under double precision; under single precision the
   literal itself where the threshold is no rounding threshold (a weight, a share, a count), and
   otherwise a stated formula of the type's epsilon (the table in `core/numerics.cpp`). Single
   precision is the type of use and the default, double precision the research type, built only
   with the CMake option `BOLT_RESEARCH_FP64` and run only when asked for. The user chooses the type
   with `--dtype=fp32|fp64` (default `fp32`) and any threshold with `--numerics=FILE` (lines
   `name = value`) at start-up, in the order `--dtype=`, `--numerics=`, the positional arguments, the keys; an
   argument a program does not take is refused with one sentence, never ignored; nothing is rescaled for the user. A product's header
   records the type and the values that made it. Statistical bounds (a number of standard
   errors) and counts are not of this list. Colour is three independent channels.
2. **No length is a parameter.** Bins are given as counts; tolerances are relative to the
   quantity they guard (a part's area against its bin's area, a distance against the cell's
   extent). A scene scaled by 10 or turned by any rigid motion gives the same result up to
   rounding and to the sampling pattern's own symmetry.
3. **No offset stands in for a decision.** A ray is never moved by an epsilon to get off a
   surface or across a face. Which cell owns a point, which bin holds it and whether a surface
   in a face's plane is met are decided by exact rules in the face's own two coordinates
   (sections 2 and 3).
4. **A point of a face belongs to exactly one bin and one part.** Intervals are half-open
   (`lo <= u < hi`; the last interval of an axis is closed), and both cells of a face use the
   same rule on the same coordinates.
5. **Every stage writes its product to a file** (numpy `.npy` arrays and one `.json` header
   of sizes and index maps) and can be run alone from the files of the stages before it.
6. **Determinism.** A sampling pattern is a function of what it samples (the cell's key, the
   entry's index, the pixel) and of nothing else; two runs give identical bytes.
7. **Nothing global reads a cell's content.** The stages outside `frontend/` see regions, faces,
   entries and the cell contract's answers. They test no triangle and read no material.

## 1. Scene

- Surfaces: triangles, each with a material and a flag `two_sided`. A closed mesh is one-sided
  with outward normals; its inside is opaque and black.
- Material (first stage): a Lambert reflector with albedo `rho` in [0, 1) per channel and an
  emitted radiance `Le` (zero for most), both constant on a triangle.
- Camera: a pinhole, `width x height` pixels, one ray through each pixel's centre unless a
  sub-pixel lattice is asked for.
- Cells: a list of **regions**. A region is a convex polyhedron; the first kind is an oriented
  box (a centre, three orthonormal axes, three half-extents). Regions have disjoint interiors
  and may touch. The scene file gives the regions; nothing here cuts a scene into cells.
- The **empty space** is one more cell: the complement of the union of the regions. It owns
  no surface. A ray that leaves every region and meets no other goes to the **sink** (no light
  comes back; an environment is a later source).
- (A3): every surface point lies in a region. A scene with a surface in the empty space is
  refused at load.

### 1.1 A region is a convex polyhedron

The oriented box is the first kind and not the only one: a region about an object should lie
as close to it as its planes allow, and a host's own cells are whatever convex shapes it has.

- A region is the intersection of half-spaces, given as a list of **faces**: a plane (an
  outward unit normal `n` and a point of it) and the face's own first axis `u`, a unit vector
  in the plane; the second is `v = n x u`. Nothing about a face refers to the world's axes.
- A face's polygon is its plane clipped by the region's other planes: convex, computed
  exactly at load. A plane that leaves no polygon of positive area bounds nothing, and a list
  of planes that encloses no volume is no region: both are refused at load, saying which.
- The scene gives the faces. Helpers build the usual shapes with their axes: a box (the six
  faces and the axes it always had), a prism over a convex polygon, a box with corners or
  edges cut by planes.
- Regions have disjoint interiors and touch where two faces lie in one plane with opposite
  normals, as before; two regions whose interiors intersect in a positive volume are refused
  where ownership is made, with an error that names both (two intersecting volumes are not a
  legal framing: every surface point has one owner, and the first of two is never taken); ownership clips by the region's planes, as before; a cell's ray form
  enters and leaves by the region's planes, and the contract's questions do not change.
- A box given as a box is the same region as before: every product of a scene of boxes is
  unchanged, to the bit where the path is the same. It keeps the axes it always had, and on
  its three faces whose normal is minus an axis those are a left-handed frame (`u x v = -n`);
  a face given by a plane has `v = n x u`, a right-handed one. **Nothing may depend on the
  hand of a face's frame**: direction squares are named in the face's own `u, v`, and what
  relates two faces (the hand-over's direction part, the table) carries real directions from
  one frame to the other and never assumes a turn. A box cut by no plane is the box: the same
  planes, first axes, corners and bounding rectangles, its corners in the other turn on
  those three faces.

### 1.2 A scene file: glTF 2.0 and its regions file

A scene may be read from a glTF 2.0 file (`.gltf` with its buffers or data URIs, or `.glb`)
beside a regions file of the repository's own plain format (the same path with the extension
`.regions`: boxes, oriented boxes and convex polyhedra, a camera, an environment, material
overrides; the header of `scene/gltf.hpp` lists the lines). glTF has no word for regions and
cutting is not part of the algorithm, so a file with no regions file is refused.

- The node tree of the default scene (TRS or matrix; a matrix of negative determinant turns
  the winding over so the front stays the side the file means), meshes' primitives of
  triangles, strips and fans, indices of any unsigned type, accessors of any component type.
  A triangle is two-sided where its material is `doubleSided`, one-sided otherwise. A closed
  one-sided primitive of outward normals (every directed edge between welded vertices has its
  reverse once, positive volume) is a closed mesh.
- A material is read as: metallic 0 with roughness 1 a Lambert surface of rho the base colour;
  metallic 1 with roughness 0 a mirror of rho the base colour; metallic 1 with base colour 0 a
  surface that reflects nothing; the emitted radiance is the emissive factor times
  `KHR_materials_emissive_strength`. A channel of rho outside [0, 1) is refused, never clamped.
  The opacity (13.5) is read from `alphaMode` (OPAQUE, MASK, BLEND; any other word refused),
  `alphaCutoff` (default 0.5), the base colour factor's alpha (the law's `factor`) and, where the
  material has a base colour texture, that texture's alpha channel (the law's `texture`: the scene
  texture of the colour); the clear coat (13.6) from KHR_materials_clearcoat: `clearcoatFactor`
  and `clearcoatRoughnessFactor` (default 0) and the two textures (`clearcoatTexture`,
  `clearcoatRoughnessTexture`; texCoord 0, no transform), none of it where the file leaves it out;
  the extension's own normal texture is refused by name. The scene's rules (`validate_materials`,
  scene/material_rules.hpp) refuse an alpha factor, cutoff, coat factor or coat roughness outside
  [0, 1], a normal scale that is not finite and a texture index the scene lacks; what a coat may lie
  over is the stage's refusal (the triangle kind refuses a coat over a mirror or a dielectric), not
  the scene's. A stage that does not read opacity, the coat or normal maps is refused by a sentence,
  never allowed to drop them: `unread_materials(scene, reads_opacity, reads_coat, reads_normal)`
  names the materials a triangle uses that carry what the asking stage does not read; the reference
  end's ControlTracer reads the three (13.4, "The reference end") and any stage that does not must call it. Any other metallic or roughness,
  transmission, a texture slot other than the base colour's, the coat's and the normal map's,
  COLOR_0, morph targets, skins, sparse accessors and an extension required that is not read are
  refused at load by name; what is read and not used
  (NORMAL, TEXCOORD_0, `ior` and volume factors of a surface that does not
  use them, animations) is named in the load report.
- A normal map is kept as data, not applied by the reader: a material's `normalTexture` becomes
  `Material::normal` (the scene's texture, texCoord 0, no transform; its three channels `c / 255`
  taken as linear numbers and mapped by `2 c - 1`; the `scale` multiplies the mapped x and y before
  the vector is normalised). The file's NORMAL is the triangle's corner normals (`Triangle::normal`,
  the shading normals of 13.4) and its TANGENT (xyz and the handedness `w = +1 or -1`) the corner
  tangents (`Triangle::tangent`, `tangent_w`, beside the normals; all 0 where the file gave none,
  and `has_tangent()` says so). The reader refuses by name a tangent that is not a unit vector, a
  `w` that is not +1 or -1 and a tangent parallel to its corner's normal. Where a triangle has a normal
  texture and no tangent, the frame is derived PER TRIANGLE by whoever applies the map, as follows: with the
  corner positions `p0, p1, p2` and texture coordinates `(u, w) = (u, 1 - v)` (the image's up: glTF's
  `v` runs down), `e1 = p1 - p0`, `e2 = p2 - p0`, `(du1, dw1) = uv1 - uv0`, `(du2, dw2) = uv2 - uv0`, `r =
  1 / (du1 dw2 - du2 dw1)`, `T = (e1 dw2 - e2 dw1) r` (the direction of increasing `u`) and `B =
  (e2 du1 - e1 du2) r` (the direction of the image's up); the shading normal `N` is the interpolated
  corner normal where the triangle is smooth, else the triangle's; the tangent is `T` made orthogonal to
  `N` and normalised, `w = +1` if `cross(N, T) . B >= 0` and `-1` otherwise, and the bitangent is
  `w cross(N, T)` (glTF's rule); a triangle whose `du1 dw2 - du2 dw1` is 0 has no frame and the map is
  not applied there (the surface's own normal). A stage that does not apply normal maps is refused by
  a sentence (`unread_materials`, 1.2), never allowed to drop them.
- The camera is the first perspective camera of the scene's nodes (forward its -Z, up its +Y);
  its vertical field of view is the file's and the horizontal one follows the picture's aspect.
- An override line of the regions file changes a material's factor before the rules above are
  applied (the factor's name, the numbers); each applied override is reported with the value it
  replaced.

### 1.3 Lamps with no geometry, and the sky

A scene may carry, beside its surfaces, sources that have no geometry of their own (data in
`scene/lamps.hpp`; `Scene::points`, `spots`, `directionals`, `sky`; the constant `environment`
stays as the special case of the sky). In the framework's definition (4.1, 5.3) a lamp without
geometry is a source of the EMPTY SPACE; the environment and a directional lamp are the object
beyond the face at infinity, a boundary value of the solve. Colour is three independent channels;
every number is radiometric in the scene's units; nothing is converted by a luminous efficacy.

- **Point light** `{position, intensity I}`: power per steradian, the same in every direction.
  It lays the irradiance `I / r^2` on a surface at distance `r` that faces it (the surface's
  cosine is the event's); its power is `4 pi I`.
- **Spot light** `{position, axis, inner, outer, I}`: a point light of intensity `I a(cos t)`, `t`
  the angle to the unit `axis` (the way it points), with glTF's law `a(c) = s^2`, `s = clamp((c -
  cos outer) / (cos inner - cos outer), 0, 1)` (1 for `c` at least `cos inner` when the angles are
  equal); `0 <= inner <= outer <= pi`. Its power is `I 2 pi ((1 - cos inner) + (cos inner - cos
  outer) / 3)`.
- **Directional light** `{direction, E, half_angle}`: light travelling along the unit `direction`
  that lays the irradiance `E` on a surface perpendicular to it; the power through a disc of radius
  `R` across it is `E pi R^2` (`R` the scene's bounding sphere). `half_angle` 0 is a delta in
  direction (a sun at a point of the sky). Above 0 (radians, below `pi / 2`) it is a disc of
  uniform radiance `L = E / Omega` over the cap of half angle `half_angle` about `-direction`,
  `Omega = 2 pi (1 - cos half_angle)`, so that the perpendicular irradiance is still `E`. A
  tracer draws a direction uniform in the cap (density `1 / Omega`, radiance `L`); the front end's
  source of 5.3 holds both: the delta (`half_angle` 0) and the disc.
- **Sky** `{width, height, rgb}`: the radiance that reaches the scene from every direction, held as
  it is given (one radiance a pixel, constant over the pixel's solid angle), equirectangular:
  row `j` the polar angles `pi j / height` to `pi (j + 1) / height` from +y, column `i` the azimuths
  `2 pi i / width` to `2 pi (i + 1) / width` of `atan2(z, x)` in `[0, 2 pi)`, the value of a pixel
  the radiance seen looking ALONG a direction of the pixel. A scene has a sky map or a non-zero
  constant environment, not both.

How a stage reads them is the table of 5.3 (the lamp side's lines, the read's connection, the
sink's answer): a point light and a spot are delta sources counted by connection only; a directional
light is a delta in direction; the constant environment and the sky answer a line that has left
every region with their radiance. A cell's own source never holds them: they are the empty space's.
`validate_lamps` (scene/lamp_rules.hpp) refuses a negative or non-finite channel, a direction or an
axis that is not a unit vector, a cone out of order, an angular size outside `[0, pi / 2)`, a sky
whose array is not `3 x width x height` or holds a negative value, and a sky with a constant
environment, naming the lamp. `unread_lamps` gives the sentence ("scene S carries 1 spot light and a
sky map: ...") that a tracer or a front end that does not read them yet refuses a scene with, so
that a lamp is never dropped silently.

The glTF reader reads KHR_lights_punctual (a light on a node: the node's place, its -Z the
direction; colour times intensity taken as the scene's intensity or irradiance as given; `range` is
read and not used) and the regions file takes the lines `point`, `spot`, `directional` (1.2); the
kit's `point_room`, `spot_room`, `sun_room` (a window cut into a wall, the sun outside) and
`sky_room` (a sky map of 64 x 32 pixels with a sun glow) carry one kind each.

## 2. Ownership (A4)

- A surface point strictly inside a region belongs to that region's cell.
- A triangle that crosses a region's boundary is **clipped** by the region (exact clipping of a
  polygon by the region's planes); each cell owns its piece. Both cells use the same plane, so
  the pieces meet without a gap.
- A surface that **lies in the plane of a face** belongs to the cell out of which its front
  side looks: it lies "just inside" that cell, and a ray leaving it into the room crosses the
  face at distance 0. A triangle lies in a face's plane when its three corners are within
  `owner_face_plane x S` of it, `S` the scene's largest |coordinate| (the triangles' corners and the regions' planes' points:
  the cube of side `2 S` that holds them; the entry is a bound of the ROUNDING of such a distance relative to `S`, so the
  tolerance does not grow with the triangle or the region, and the triangles of one modelled offset are all in or all out). A
  face is shared by exactly two cells, so "lies in this face" is ONE fact about the triangle and the plane: the two cells of a
  face (faces across within the data's rounding: planes within the tolerance of each other) classify against ONE plane, the
  canonical member's (the least region and face of the group), by the signed distance
  `sign x (canonical normal . (corner - canonical point))`, the same number from both sides up to the sign; two planes a
  modelled gap apart are two planes, each cell using its own. A large surface a modelled millimetre inside a face is a surface
  of the cell, not the face's. The test needs the tolerance below the region's half-thickness: a triangle within it of a face of
  a thinner region is refused (the planes of its faces are not told apart at that size of the coordinates). A triangle that an
  edge of the region holds in two planes is in the least face. A two-sided surface in a face's plane is two one-sided surfaces, one for
  each cell: the side that looks out of a cell is that cell's (met from outside at distance 0 by
  a line that enters through the face), and its other side, the one that faces the cell's own
  interior, is the neighbour's, which owns it as its own front: a line that reaches the face
  from inside leaves the cell there and meets that side in the cell across, once (what the
  surface does to it, its emission as a side's, its coverage and its straight pass are that cell's
  alone; a connection that crosses the face counts the surface in the cell it enters). The
  other side of such a surface must have a cell across: where it is owned across over part of
  the piece only, the scene is refused (the rest of that side lies in the empty space, A3);
  where it has none (the face is exposed) the cell answers that side as any back.
- **A surface that looks INTO the region whose face it lies in** belongs, by the same rule, to the
  cell across the face. Where no region lies across (the face's exposed part: the empty space), that
  cell is the empty space, which owns no surface (A3): such a surface is owned by no cell and is not
  in the scene the cells answer for, a ceiling that vanishes from every line. So ownership does not
  allow it: a triangle of which more than a thousandth of its area no cell owns is refused at
  load, naming the triangle and the region faces that hold its plane; below it the area (a strip
  the cut's own rounding leaves) is reported (`Ownership::unowned_area`). The relation a regions
  file must satisfy: every surface lies inside a region, or in a face of a region that it looks out
  of, or in a face of a region with another region across it at that part. A region about a one-sided
  sheet therefore extends on both sides of it, or ends in the sheet only on the side the sheet looks away from.
- Consequence for tracing: when a ray enters a cell through a face at a point `q`, the cell
  first asks, in the face's two coordinates, whether one of its own in-plane surfaces holds
  `q`; if so that is the first event, at distance 0. Only then are the cell's other surfaces
  tested, for `t > 0` strictly.
- A ray that starts inside a closed mesh, or meets a one-sided surface from behind, is
  absorbed: no light is reflected and none passes.
- **Two surfaces in one plane** (a box's bottom on a floor: one looks down, one up). Each lies
  just inside its own cell, that is, just behind its own plane as its front sees it. So a ray
  that reaches the plane meets FIRST the one it meets from behind, and is absorbed there; it
  never reaches the other. This is a statement about the surfaces alone, and every tracer
  follows it, the one without cells too: of two events at the same distance in one plane, the
  one met from behind comes first. Two coincident surfaces that face the same way are one
  surface given twice and are refused at load.
- **A line that leaves a surface meets the rest of the plane there.** A line meets a plane once, at one
  point, and that point may hold several surfaces. Each lies just behind its own plane, so the surfaces
  of a plane lie at two depths: those that face one way at one, those that face the other way at the
  other (a box's bottom, facing down, lies above the floor's surface, facing up; a pegboard's back face,
  facing the wall, lies in front of the wall's surface). A line that has met a surface `h` at the point
  and goes on along `d` therefore finds the surfaces of that plane that face the other way than `h`
  and hold the point AHEAD of it when `d` points to the side `h` faces, and nothing of the plane when
  it points to the other side. It meets them at the point itself (the point lies in their triangle: a
  test of the point, no ray, no offset), each once, and what it does there follows from that surface in
  turn. So: a line that passes an uncovered point of a partly covered surface, is transmitted or
  refracted by a dielectric, smooth or frosted, or crosses the boundary of a medium, goes on to the
  surfaces ahead; a line that is scattered or reflected into the front of `h` meets the surfaces that
  face the other way (the underside of a glass body standing on a floor, the back of a perforated plate
  in front of the wall) from outside, and one that turns toward the back meets nothing of the plane. A
  perforated board whose back face lies in the plane of the wall behind it shows the wall through its
  holes; the light that leaves a glass body's bottom face meets the floor under it, and the light the
  floor scatters up meets the glass. A shadow line is the same: the surfaces it still owes are met in
  that order, a partly covered one with the weight `1 - a`, an opaque one ending it.

## 3. The interface: faces, parts, bins, entries

**Faces.** Each face of a region is a planar convex polygon with the region's outward normal.

**Parts.** A face is first divided by what is on its other side:
- for every other region that touches it (a coplanar face with opposite normal), the **shared
  part** is the intersection of the two polygons, computed exactly; it is ONE object, held
  once, referred to by both cells;
- what is left is the **exposed part**, shared with the empty space.
Every face is thus shared by exactly two cells, part by part (A3).

**Open support.** Within a part, light can cross only where the face is not inside opaque
matter. The **blocked** set of a part is the cross-section of the closed meshes by the face's
plane (exact polygons from slicing the meshes), taken on the side of the cell that owns them.
A surface that lies in the plane does not block: it is content at distance 0 (section 2).
The open support of a part is the part minus its blocked set.

**Contact classes.** A surface that lies in the plane does not block, but it is not nothing:
light that reaches the face where such a surface lies meets it at distance 0, and light that
reaches the face where none lies crosses. So each cell gives, for each face, its **in-plane
footprint**: the exact polygons of its own content's surfaces that lie in the face's plane
(within the coplanarity threshold of ownership, section 2) on the cell's side of it. The
footprints of the part's two cells (of its one cell, for an exposed part) divide the open
support into **contact classes**: neither footprint, the first cell's only, the second's only,
both. They are the part's, the same from both sides. Nothing is dropped: every class keeps its
pieces and entries (whether a surface lets light through, glass on a board, is the operator's).

**Bins.** A face's position bins are its **pieces**; a piece is a place of the face over which
the cell's operator and the light that crosses it are held as one number. Three rules say what
a piece is (they hold for every cell, whatever it is made of), and three say how a cell sizes
its pieces (each cell by its own count, nothing of the scene's).

### Mandatory rules: what a piece is

**M1. A piece is one connected component of one grid cell of its cell's face with one part's
open support and ONE contact class.** So a piece is never larger than the face, never spans two
parts (two neighbours), never spans two pieces of surface that do not touch, and never spans
two places that differ by what lies in the plane (a box's bottom on a floor and the open ring
around it): a bin that held both would hand the light of one place to another that it cannot
reach, a leak that no stage after the interface can undo. Grid cells are clipped by the face's polygon like by any part; two
polygons of a grid cell's share belong to one piece when they share an edge of positive
length. A piece whose area is below `1e-12` of its grid cell's area does not exist; its area
belongs to no entry and is reported.

**M2. No piece lies on both sides of the plane of a touching cell along that cell's contact.**
A cell that touches a face brings the planes of its own faces to it. Where such a plane
crosses the face, the two sides of the crossing see different things (one side looks at that
cell's face, the other past it), and the hand-over and the empty space's table are exact only
for light that is uniform over the piece that sends it: a piece that held both sides would
send one mean from every point of it. So:
- the crossing of one plane with the face is a line; the contacts of ALL cells whose faces
  lie in that plane are taken together along it;
- the line cuts from its first contact to its last, the openings between contacts included:
  a door or a slit between two stretches of wall in one plane is an opening IN that plane,
  and the floor under it is cut at both of the wall's faces like the floor beside it;
- beyond the last contact the line cuts nothing;
- in every grid cell that the cut stretch meets over a positive length, the grid cell's share
  is divided by the whole line, and its shares on the two sides belong to different pieces,
  those of shared parts too;
- the plane is a plane of a touching cell that runs ALONG that cell's contact (two of the
  contact's corners lie on it), whatever its angle to the face; a plane that crosses the face
  away from every contact cuts nothing; contacts on one line are merged whichever side their
  cells are on; a line that lies in the face's own boundary cuts nothing; each face is cut in
  its own grid by its own touching cells;
- around the foot of a box on a floor the exposed floor of a grid cell that holds a corner of
  the foot is three pieces: the part facing one side of the box, the part facing the other,
  and the corner that faces neither.
The rule is a statement about cells and faces and holds whichever way the scene is turned.
Where the cut stretch begins and ends (from the first contact to the last along a touching plane, and
which planes count) is a choice of where the bins lie, which the mathematics leaves free: a cut
changes only what an entry cannot hold (formulation 9.2, (COV): it makes the receiving response
uniform inside a piece where the content changes across the plane), never what is solved.

**M3. A part shared by two cells has ONE set of pieces.** Each piece is one connected component
of (a grid cell of `c`'s face) and (a grid cell of `c'`'s face) and the part's open support, cut
by the lines of both faces (M2: a line of one face cuts the cells of the other that its stretch
meets, as it cuts its own); the position hand-over across the part is the identity (3.2).
Two cells that name the same rays by two partitions make the number of one of them the mean of
the other's: with two partitions the position hand-over is `P = R A`, `A` the average of the
sender's flux density over its own piece and `R` the prolongation onto the receiver's pieces,
so its error at the receiver's piece `j` is `area(j) (mean_i f - mean_j f)`, zero only where the
density `f` is uniform over the sender's piece `i` and an operator of norm 1 whatever the size
of the pieces; with one partition `P = I` and the term is exactly zero. It is the same
kind of rule as M1 and M2, holds whichever of the two cells is the larger, and contains no
length. Consequences:
- The cell with the coarser grid is given more pieces on that part (a grid cell of `c` is held
  as several pieces, those of the finer cell inside it); where the grids do not align the pieces
  may be thin: they are pieces like any other, with no merging by a length; a share of two grid
  cells under `1e-12` of the smaller one's area gives no piece, on either side.
- A cell's pieces on a shared part depend on its neighbour's grid: two cells of equal content
  (one operator, shared by the builder's key) share it only where their pieces are equal (the
  key holds the pieces, bit for bit).
- A cell given by a host with its own bins is the limit: its neighbour's pieces are cut to
  its own, and the hand-over across the part is the identity as everywhere.
- The set of polygons is the same whichever cell is taken first and however the scene and each
  cell are placed: a piece is held in a canonical form that no rounding can change (a vertex
  within `canonical_collinear` of the line through its neighbours, a distance and a fraction of
  the polygon's extent, is left out; a vertex within `canonical_vertex_merge` of another is that
  one; the polygons of a piece and the pieces of a grid cell are ordered by their centroids),
  and the two sides of a piece are matched by their overlap, not by their order, and have one
  area.

### Automatic rules: how a cell sizes its bins

**A1. The grid is made from one count `n` a cell.** Each cell cuts each of its faces by a grid
of `n_u x n_v` grid cells in the face's own two axes (counts, not lengths). The side of its grid
cells is `s = (the largest extent of any of its faces along either of that face's axes) / n`;
a face's grid lies over the bounding rectangle of its polygon in its own two axes, with
`max(1, round(extent / s))` cells along each. So the grid cells are as near to squares as counts
allow and of one size over all the cell's faces, whichever way the cell is turned and whatever
its shape (for a box: `max(1, round(n * extent / largest extent))` along each of its three
axes), and a smaller cell has smaller bins.

**A2. The directions through a face are `K x K` squares of equal projected solid angle.** The
squares are the concentric map of the unit square onto the unit disc: a direction `w` has the
disc point `(w . u, w . v)`, with `u, v` the unit vectors of the FACE'S OWN two axes (3.1), and
every square has `mu = pi / K^2`. They turn with the cell, so a cell's tables do not depend on
where the cell stands or how it is turned (EQV); directions into the cell and out of it use the
same axes, and the reverse of a direction is in the square mirrored through the centre.

**A3. `n` and `K` are each cell's own.** The run gives defaults and a region may carry its own;
nothing in the interface, the hand-over or the empty space's table assumes that two cells share
them. A slab whose surface lies in its face needs few direction squares (its out-light is the
same in every direction); a region with free space around its content (a ball in its box) needs
more, because light that crosses it keeps its direction only to a square's width. Across a
shared part the direction proportion `Q` (3.2) maps the squares of one cell's `K` to the
other's; the empty space's table lands each direction in the receiving cell's own squares. A
direction of the sending cell's rule that falls on an interior boundary of the receiving cell's
squares (within 1e-12) is shared equally by the two or four squares that meet there: rounding
decides nothing.

### What stays each cell's own

Its counts `n` and `K`, its grid on every face (on the exposed parts nothing but A1 and M1, M2
decides it), its direction squares and axes, the direction proportion `Q` of its shared parts,
and its operator at the pieces. The interface gives the cell its pieces; nothing after the
interface knows how they were cut: the hand-over, the empty space's table, the field form, the
solve and the read see pieces, polygons with their areas. A piece's neighbours (for the first
difference of 6.2) are the pieces of the same part that share an edge of positive length with it,
whatever their sizes; the interface gives them.

**Entries.** An entry is (cell, face, position piece, direction square, in or out). Its
measure is `nu = area x mu` (BIN). The unknown of an entry is its flux, the integral of the
radiance over it; its mean radiance is flux / nu.

**The entry of a point and a direction** is found in the pieces of the point's grid cell by
rule 0.4 (`find_entry`). Where rounding left the point on no piece, the nearest piece is taken
when the point lies outside it by at most `entry_settle` of a grid cell's side (relative to
the grid cell, in the face's own coordinates), and the settling is reported. The square of
a direction is found without trigonometry beyond a series for the arctangent (error below 2e-7
of the disc radius) when the direction's square coordinate lies farther than the series' switch
(`ATAN_CLEAR_OF_BOUNDARY` in `interface/locate.cpp`, 1e-5, in units of a square's side, above
the series' error in those units, 1.3e-7 K) from every boundary between squares; nearer, the
exact route decides, and a direction within `square_boundary` of a square's side of a boundary
is shared equally by the squares that meet there (A3).

### 3.1 The frame of a face

A face of a region has its own two axes (1.1; for a box: the region's two axes that span it, in
the order the scene's types give). Its frame is their unit vectors `u, v` and the outward
normal `n`. Nothing in the frame refers to the world's axes.

### 3.2 The hand-over across a shared part (HAND)

The out-light of cell `c` through a shared part is the in-light of the other cell `c'`: the
same rays. Each cell names them by its own position pieces and its own squares, so the
hand-over is the product of a position part and a direction part:
- **position**: flux of piece `i` of `c` goes to the piece `j` of `c'` that is the same piece (M3: the
  twin), the proportion is 1;
- **direction** (the `Q` of the formulation): the two faces' axes differ by an isometry `S` of
  the plane (`disc' = S disc`); flux of square `k` of `c` goes to the squares `k'` of `c'` in
  the proportions `mu(k and S^-1 k') / mu`. It is computed by a lattice of `m x m` midpoints
  in each square of `c` (uniform in projected solid angle), each counted in the square of `c'`
  that holds its image, so a column sums to 1 exactly. When `S` is one of the eight symmetries
  of the square the result is a permutation, and it must come out as one exactly.
The value for (piece `j`, square `k'`) from (piece `i`, square `k`) is the product of the two
proportions; the proportions of one out-entry sum to 1. When the two faces' axes agree and
the two `K` are equal the hand-over is the identity. No light crosses from a shared part to
the exposed part or back: they are different parts.

## 4. The empty space: its table by geometry

The empty space's operator is free passage (`M_0 = E_x`): light leaving an exposed part of one
region travels in a straight line and enters the first exposed part of another region it
meets, or goes to the sink. In entries this is a table `G[in-entry <- out-entry]` and two
columns of the out-entry, `sink` (the share that meets nothing) and `lost` (the share that
lands on a receiving face where it has no entry: a shared part, a blocked set, a dropped
piece, or a rounding sliver below; nothing from the empty space can land there, so `lost` is
rounding, reported and never added anywhere). For every out-entry
`sum_in G + sink + lost = 1` to rounding (TAU).

It is the quadrature of (TAU) for free passage, computed by geometry without a line. The
class of its error is the quadrature's (8.2): the table is exact where the share of an
out-piece that lands on a receiving piece is exact, and what it adds is the finite number of
directions by which a direction square is covered.

- **The partition along one direction is exact.** For one out-entry's position piece `P` and
  one direction `d`: `P` is partitioned, exactly, into the sub-polygons whose parallel
  projection along `d` first meets each front-facing exposed piece of the other regions (the
  nearest along `d` wins; a blocked set and a shared part receive nothing: a ray that would
  land there is inside matter or inside a touching region and cannot occur from the empty
  space), and the rest, which meets nothing. The order of two receiving planes along `d` can
  change only across the line where they meet; a sub-polygon crossed by such a line is cut
  along it before the nearer is chosen, so the partition does not depend on a sorting of
  whole faces. The area of each sub-polygon over the area of `P` is the share of `P` that
  lands on the receiving piece it falls on.
- **The faces are found once an out-entry.** The bundle of an out-entry (its piece by its
  direction square) can meet only the faces of its reach (6.8: a superset by geometry, the
  faces whose box of vectors from the piece meets the cone over the square's directions and
  that some direction of the square looks against; widened by `channel_pad`, so a face is
  kept when rounding doubts it). It is made once for the out-entry; the partition of every
  node of the out-entry tests those faces only, narrowed once more to the faces that the
  node's own direction can meet (the same cone test with the box of the one direction: a
  superset of what its partition enters). A face wholly behind a face that every line of the
  bundle enters (the piece in front of its plane, every generator of the cone looking against
  it, and the points where the generators from the piece's vertices cut its plane inside its
  polygon, so the whole bundle meets it, the cut of a plane with the sum of the piece and the
  cone being the hull of those points) is never the first and leaves the list; "behind" is by
  more than `channel_pad` of the face's size. It is the channels' reach (6.8), so the table's
  support and the channels' lists are one relation in two uses.
- **A node is one direction standing for a part of the square.** The directions of a square
  are measured by their projected solid angle, which the concentric map makes the area of
  the square's own coordinates. A node is a part of the square (a rectangle of its own
  coordinates cut by a band of `rho = max(|a|, |b|)`, `a, b` the disc coordinates of the
  square's quadrant; an L of at most two rectangles), its weight the part's share of the
  square, and its direction the part's mean `d_n = sqrt(1 - rho^2)` at the azimuth of the
  part's centroid. The table is `G[e <- o] = sum over the nodes of o of weight x (the
  node's landed share on the piece of e) x (the share of the node's part that falls in the
  square of e)`, and the column of `sink` and `lost` the same sum of the nodes' shares.
- **The bound that decides the nodes.** The error of a node is bounded by how far the
  landing moves across its part, in units of the receiving piece. Let `x` be the out-piece's
  centroid, `F` the face the line from `x` along the node's direction `d_0` first enters,
  and `e_1, e_2` the directions at the two ends of a coordinate of the part (across `rho`:
  the band's inner and outer edge at the node's azimuth; across the other coordinate: the two
  edges of the part's box at the node's `rho`). If the lines from `x` along `e_1` and `e_2`
  first enter `F` too (or the three meet no face), then
  `m = |t_1 e_1 - t_2 e_2| / sqrt(A)`, where `t_i e_i` is the point where the line along
  `e_i` meets the plane of `F` and `A` the area of the receiving piece the line along `d_0`
  meets (the face's own grid cell when it meets none, a part that takes no light); otherwise
  `m = infinity`: the landing has no bound. The no-bound cases are one case of the rule: an
  edge direction that does not reach the plane of `F` (the rim's outer edge lies IN the
  sending plane, so a parallel receiver is never reached by it and the lines run out along
  the plane as `d_n` goes to 0), and a silhouette between the centre's landing and an edge's
  (an edge direction whose line enters another face, or none: the edge of a wall against the
  sky).
  A node with `m <= c` is exact to that order: every direction of its part lands within
  `c sqrt(A)` of the node's landing, and shifting a landed fragment by `delta` changes its
  overlap with a convex receiving piece by at most `delta` times the piece's perimeter, so a
  value of the node errs by at most its weight times `c sqrt(A) x perimeter / area(P)`, which
  is `4 c A / area(P)` of the weight for a piece that is nearly a square; the first order
  cancels where the landing is linear in the direction (the node stands at the part's mean),
  and the second order remains. A node with `m > c` is **divided**, in the coordinate or the
  coordinates in which its `m` is above `c`, into `ceil(m / c)` parts (a ratio within
  `strata_count_tie` of an integer above it counts as that integer) or, where `m` is
  infinite, into two; each part is a node and is tested in its turn. `c` is the one quality
  parameter of the table (the program's argument, default `c = 1/2`: a node whose landing
  moves by at most half a receiving piece places its weight within a quarter of a piece of where
  its centre lands, the receiving bins' own resolution, and a finer rule buys below what one
  value a piece can hold; `c = 0`: no division, one node a square, the comparison's).
  So a sender beside its receiver has one node, and a far or grazing one has what its landing
  needs: the nodes follow the values.
- **Across `rho` the parts are equal in `d_n`.** Near the rim of the direction disc the
  landing of a piece moves with the direction's component along the sending face's normal,
  `d_n = sqrt(1 - rho^2)`, which has a square-root branch at the rim: a part cut in half in
  the square's own coordinate keeps the branch in its outer half, and the outermost part's
  `d_n` runs from 0 to a width that falls only as the square root of the part's size. So a
  part is divided across `rho` into parts equal in `d_n`, each with its exact share of the
  part's measure and its node at its own mean `d_n`; the other coordinate (the azimuth) has
  no branch and is divided in the square's own coordinate, into parts of equal measure.
  (A cut wherever the landing merely moves far, without the branch, spends nodes on a
  scatter whose mean is 0.)
- **The cap.** A part is never divided finer than `NODE_CAP = 16` parts of its square along
  each of `x`, `y` and `d_n` (a count; `empty/table.cpp`): a node at the cap whose `m` is
  above `c` is left, and its error is bounded by its own weight (it may put its whole weight
  on one receiver that a finer node would split). The table counts those nodes and their
  weight (`at_cap`, `cap_weight`): the bound of the table's error as a whole is the sum of
  the first order bounds above over the nodes that met `c` and of those weights over the
  nodes at the cap. The square is cut at the lines `a = 0` and `b = 0` first: the concentric
  map is defined by quadrant and a node lies in one.
- **The second factor: which receiving square.** The landing of a node is the node's own
  direction's; the squares of the receiving face's frame its light falls in are found by an
  `s x s` rule of sub-directions, which is the rule of a WHOLE square (a constant density of
  sub-directions in it): a rectangle of the node's part that covers the fractions `a`, `b` of
  the square's two sides takes `ceil(s a) x ceil(s b)` of them, at least one (`s = 8`; `s = 1`
  is the rectangle's centre), each looked up in the receiving frame with no further projection,
  and the node's share on a receiving piece divided among the squares by the share of the
  sub-directions that fall in each. Why: between two faces that are not parallel the map from
  the sending square to the receiving one is curved (one receiving coordinate is the sending
  cosine), so the receiving squares' boundaries cut the part along curves, and the part put
  whole into the square of its node's direction would move weight between the squares of a
  receiving piece by an amount that depends only on the part's size and the square: the same
  on every such pair of faces, so it does not average out. The rule errs only at the lookup
  cells that a boundary cuts, by at most their weight. Between parallel faces the part maps onto
  squares and `s` changes nothing.

**What the table also gives: the sky's field form.** The share of an out-entry whose lines leave
to infinity is its `sink`. The flux a sky of radiance `L` sends into the in-entry `i` (a piece
`p` of an exposed side, a direction square `q`) is `integral over p and q of L V_inf cos`, `V_inf`
the line from the point against the direction reaching infinity, and the lines of the out-entry
`rev(i)` (the same piece, the reversed square) that reach infinity are exactly those: so
`flux(i) = L(q) nu(i) sink(rev(i))`, `L(q)` the sky's radiance averaged over the directions of the
square `rev(i)`. It is exact up to the table's quadrature (the `sink` is a sum of landed shares
and carries their error, section 4's bound); the `lost` share of `rev(i)` is light that meets a
face with no entry, never sky, and is not counted. No line is drawn for it.

**The table at second order: its first moments.** The light of an out-entry is held as one number; expanding only the light inside the entry, `u = u_o + g . (y - y_o)` with `y` = (the piece's face coordinates `s, t`, the direction square's coordinates `x, y`) and `y_o` the entry's centre in its measure (the piece's area centroid, the square's centre), the flux it gives the in-entry `e` is `G[e, o] u_o + nu_o M[e, o] . g_o`, `M[e, o]` the integral over the lines of `o` that land in `e` of `(y - y_o) d nu / nu_o`: four numbers a value, made by the SAME nodes, fragments and sub-directions as `G` (a fragment's preimage of a receiving piece's overlap gives the position moment by its area centroid, the sub-directions that fall in a receiving square give the direction moment). For every column `sum_e M + M_sink + M_lost = 0` (the integral of `y - y_o` over the entry is 0): the term only moves light between receivers (the residual is printed by the program: rounding, about 1e-14). No assumption is made on how the landing varies (it is not smooth at a corner). `g_o` is the slope of the solved light: in position the least-squares slope over the neighbouring pieces of the same part with the same square (one-sided at the part's edge, never across parts), in direction over the neighbouring squares, LIMITED by the monotone limiter (`monotone_scale`, `core/slope_limit.hpp`) so that the linear light stays within the range of the radiances of the entry and of the neighbours its slopes are taken from (the sum over the four axes of `|g| h / 2` at most the room to the range's ends; the one-sided extrapolated range where an axis has neighbours on one side only; a jump of the light, the edge of a spot's cone, has no slope: it is the lines' work), which keeps it non-negative; the neighbours the slopes are taken from are those of the same part that are neither in the entry's own grid cell (a cut line inside one grid cell: across it the light is different light by construction, 6.2) nor of the other kind of light (a structurally dark entry or direction square beside a lit one: a support never reaches through the other kind, 6.4; `second_order_correction` is given the solve's dark flags), so a corrected value is the integral of a non-negative light with no clamp; `second_order_correction` gives `c_e = sum_o nu_o M[e, o] . g_o` by in-entry, laid by the frame's correction stage (`corrected_solution`, `order` times: after the solve, from the solved out-flux of every channel, with ONE limiter scale for the three channels) as an extra source on the in-entries, and the frame solves again. A callback sees only its own cell's vectors and the empty space's cell has no entries, so the correction is taken from the assembled scene's table, not from a cell's product.

The table has two identities. The columns: `sum_in G + sink + lost = 1` for every out-entry,
exact by construction (the nodes' weights sum to 1 and each node's shares sum to 1 with its
`lost`). The rows: light of one radiance leaving every out-entry of a closed scene arrives as
that radiance on every in-entry,
`sum over out-entries o of G[e <- o] x measure(o) = measure(e)` (measure: the piece's area
times its square's projected solid angle); the exact table has it exactly (it is the
reciprocity of free passage), the rule has it to the quadrature's order: the deviation of a
row is the sum of the errors of the columns that feed it, each bounded as above, and it has
no sign that a biased rule would give it where the first order cancels (the mean of the
deviation over the entries of one receiving square, and over the pieces of one row from a
face's edge, are what a biased rule would show); the scatter of single entries is the nodes'
own and falls with `c`.

**The guards of the table**, each a named threshold of `core/numerics.hpp` that says relative
to what it guards: a landed fragment whose share of the out-piece is below
`landing_fragment_sliver` is a rounding sliver of a shadow's edge (its share stays in `lost`);
a fragment whose overlap with a receiving piece is below `landing_touch_overlap` of the
smaller of the two touches it along an edge (it stays in `lost`); the regions' boxes used to
cull a line are widened by `receiver_tree_pad` of their size, so a cull never decides a
receiver; a direction whose cosine with a plane's normal is within `strata_plane_reach` of 0
(absolute, a cosine) runs along the plane and does not reach it, and a line in the plane is
inside its half-space unless it lies outside by more than that fraction of its distance; a
ratio `m / c` within `strata_count_tie` (relative) above an integer counts as that integer, so
that rounding decides no count; the reach of a bundle is widened by `channel_pad` of the
sizes of its boxes (6.8).

The lamp needs no method of its own: an emitter's light is its cell's source on its own
out-entries (section 5), and its first landing on the other cells is this table applied to it.

### 4.1 The environment: the object beyond the sink

The environment is the object beyond the face at infinity: a radiance `L_env` arriving from
every direction (constant in the first form; zero unless a scene sets it). It is a boundary
value of the empty space, in both forms of the same light:
- **Ray form.** A line that goes to the sink brings `L_env` back along itself. A path of the
  control or of the traced estimator that reaches the sink adds its weight times `L_env`, in
  both forms of the direct light (the environment is found by the walk, never sampled).
- **Its lamp end, by default a regular lattice of parallel pencils.** Direct light goes by
  lines, and a regular set of lines along one direction is a raster (7.2), not lines followed one
  by one. The sky is the sphere of directions cut into `d` slabs equal in `z` by `2 d` equal
  azimuths: `2 d^2` nodes, each of the solid angle `2 pi / d^2` (a lattice uniform in solid angle;
  `d` is the quality parameter of the sky's shadows, default 8: 128 pencils, that many hard
  shadows laid over one another; `skyd` in the programs, `EmptySpace::sky_pencils`; 0: lines).
  Each node is ONE PARALLEL pencil (`SourcePencil`, the lines along the reverse of the node's
  direction of the node's domain, `m / |m|`, across the disc that holds the scene) whose strength, the
  irradiance across its lines, is the sky's radiance averaged over the node (a 4 x 4 lattice of
  midpoints uniform in solid angle) times `|m|`, where `m = integral of omega dOmega` over the node's
  own domain, EXACT in closed form (`m_z = (phi_1 - phi_0)(z_t^2 - z_b^2)/2`, `m_x = R (sin phi_1 - sin phi_0)`,
  `m_y = R (cos phi_0 - cos phi_1)`, `R` the integral of `sqrt(1 - z^2)` over the slab): the irradiance
  on any plane of normal `n` that the node's domain does not cross is `L n . m`, exact, where `L Omega`
  with the centre's cosine is biased (a cosine integral is the midpoint sum of two concave functions). A
  node whose domain crosses a receiving plane's horizon is not exact for that plane (its pencil gives
  `L max(0, n . m)`, the flux being `L integral of max(0, n . omega) dOmega`: the error is of the
  nodes the horizon cuts, about `d` of the `2 d^2`); no part of the sky is a
  line (no `emit_rest`). No scale is applied after: the strengths are integrals over a measure. Their maps are the lamp end's rasters and the read looks them up at a
  row event (`arrival=map`): the direct shadow of each direction is exact by point; what is
  quadrature is the sky's directions (a node's exact moment stands for its directions: the visibility is
  taken at the node's mean direction and the sky's radiance by its 4 x 4 mean). Each node declares its width (`sqrt(2 pi / d^2)`) for the penumbra's ramp (7.2), and the node's weight is its exact moment `|m|` (above), no number made to sum to a total. A sky with a sun or a lamp beside it keeps its own pencils or
  lines per source part. With lines (`d = 0`) the lamp end draws random lines from the environment,
  each walked to its first surface event and on through that cell to its out-entry, where it joins
  `S`; a drawn line leaves a deviation at the resolution of the patches it is deposited on
  (low-frequency blotches over every surface the sky lights).
- **Its field form**, the cheap option (the declaration `SourceAsks::FIELD`; there is no program key for it: `sources=split` is the default and `sources=rays` the comparison),
  the empty table's (section 4): the environment declares it as
  `Source::sky`, the radiance a line that leaves along `d` finds, when every source of the
  empty space is an environment; its light is laid on the in-entries of the exposed sides as
  `L(q) nu(i) sink(rev(i))` (6.6). No line is drawn for it, and there is no drawn-line
  deviation: the light is a function of the entry alone, so its direct shadow is at the bins'
  resolution (the patches' squares show in a contact shadow). The camera's direct view of the sky
  and the sink's answer are unchanged.
- **The read.** The environment's direct light at a read has no next-event estimate: every
  line of the read's lattice is followed as a line to its first surface event or to the
  sink, and adds `L_env` when it reaches the sink, whether or not the field was read on its
  way (only where a scene has an environment).
- **Truth and ledger.** Particles of the environment start on a disc that covers the scene,
  across a direction uniform on the sphere, each carrying its share of `L_env x pi R^2 x 4 pi`;
  only those that enter a region are booked, and emitted + entered = absorbed + sink.

## 5. The unified cell: the boundary between the front end and the back end

The program has two halves and one boundary.
- The **front end** turns anything into lighting cells. Each kind of cell is a class of its
  own with a private realisation (triangles with materials, a medium, a table, a closed-form
  response, a lamp, the empty space, a cell a host gives). Complexity lives here, and a user
  adds kinds here.
- The **unified cell** is one concrete type. Every kind has one method that produces an
  instance of it. It is all the back end ever sees of a cell.
- The **back end** turns unified cells into the picture: the faces' assembly, the lamp
  side, the solve, the read. It has numeric and mode knobs only. It includes no header of
  the front end, never reads a scene, a triangle, a material or a medium, never multiplies
  by an albedo or assumes a law of scattering or emission, never asks what kind a cell is,
  and never refuses a legal operator. With a cell's placement, geometry and operator alone
  (no ability flag set) it renders whatever the cell holds.

Sections 5.2 on and sections 6, 7 and 11 were written before this boundary and describe the
first kind (triangles with diffuse and mirror surfaces) mixed with the back end; where they
give a stage outside the kind an albedo, a cosine law, a polygon of an emitter or the
question "has it a sharp surface", this section holds and they are being restated on it.

### 5.1 What a unified cell holds

```
struct UnifiedCell {
    Abilities   abilities;    // short cuts it allows (below); may be empty
    Placement   placement;    // the rigid placement of the cell's own frame in the world
    CellGeometry geometry;    // its region and its own bins, in its own frame
    FieldPart   field;        // the operator on its entries
    RayPart     rays;         // the operator on lines; may be absent
    Source      source;       // its emitters' light, both parts; may be absent
    Callbacks   callbacks;    // its private items, by name
    Declaration declaration;  // which parts it gives, on what premise, at what cost
};
```

**Placement.** Geometry and operator are written in the cell's own frame, so a cell moved
as a whole keeps both and is only solved again, and one operator may be placed many times.

**Geometry.** The region (a convex polyhedron: its faces, each a planar convex polygon with
the outward normal and the face's own two axes) and the cell's own bins on every face: its
position grid (the counts of section 3), its one count `K` of direction squares
(a cell's, not a face's), and its **blocked set** (where the face lies inside the cell's own opaque content: only the
cell can know) and its **in-plane footprint** (where the cell's own content has a surface in
the face's plane, on the cell's side: section 3, contact classes). The back end's assembly (section 3: what touches what, the cut along the
planes of touching cells, the connected pieces) uses these and the placements and nothing
else, and gives each cell back its **entries**: its final pieces a face, grouped (the
direction squares of one piece, in or out, are one **group**), numbered in the cell's own
order, with each piece's neighbours (the pieces of the same part that share an edge with it).
A face's coordinates are one thing in the whole program: a point of the face is `origin + s
eu + t ev`, with `eu, ev` the face's own two axes (3.1) as two orthogonal vectors of any
length in its plane; polygons, blocked sets, pieces and the points of lines are in `(s, t)`.

**The field part.** The operator on the cell's entries, as blocks. A block goes from one
set to one set (the cell's in-entries, its out-entries, or a private set of unknowns the cell
declares, with an order) in one storage format: a sparse table (row, column, value, kept by
group), low rank by group (rank 1 is a diffuse surface), dense by group, or applied by the
cell itself (a callback). The least a cell gives is one block from its in-entries to its
out-entries. The three stored formats are modes side by side and equally first class; the
sparse table is built first and the grouping is in the format from the start. Because the
entries exist only after the assembly, the field part is produced by the cell's callback
`express(entries)`; a cell with a ray part and no `express` of its own gets the framework's
builder (regular lines over each in-entry through the cell's own ray part); a cell that is
only a table re-expresses by area, which is its own limit.
Every block says how its light **arrives** at an out-entry (section 6.2): `MIXED`, the
default, means that what the block's columns send to an out-entry arrives as one light over
the whole entry (the cell's answer wrote it in a row); `KEPT` means that each column's light
keeps its own radiance on its own share of the out-entry's measure (free passage, a mirror
image, refracted light: a patchwork of different lights). In formulation 9.1's terms, on the
field light that enters a cell, `KEPT` is the part the cell sends on as lines (`R2`: what its
answer does not write in a row) and `MIXED` the part that stays field (`F2`); the attribute
says how the light arrives, and the solve's split is 6.6's. The framework's builder returns
two blocks, `KEPT` first: a line's weight that reaches an out-entry as a line (the lines of an
event other than the line of the cell's row, `i = n`: passes and ray lines) goes to the `KEPT`
block, one that went through the line of the cell's row at least once to the `MIXED` block,
and the sum of the two is the table of the whole operator; a cell that expresses its own field part declares the
value of each block it gives, and an `APPLY` block like any other. The back end reads the
attribute only for 6.2 (the lights an out-entry is made of); the solve never does, and `legal()`
checks that a `KEPT` block of a cell that has neither a pass nor a ray line is empty (the row
`kept_block`). The statement is that a KEPT block may hold light only if the ray part lets light
through as lines: a pass, or the ray line of an event. Its witness is sufficient, not one probe an
entry: the probes at the entries' centres (a pass or a ray line seen is the witness); where they saw
neither and a KEPT block holds light (a cell whose lines pass through a margin or a place the
centres miss), `legal()` draws lines over the in-entries that hold KEPT light, in the order of
their KEPT value, uniform over the piece and over the entry's square (the measure the builder
uses), and one pass or ray line seen is the witness. A pass's weight is at most 1, so an entry's
KEPT value is at most the chance that a line of it passes: the passes and ray lines EXPECTED from the
lines drawn are at least the sum over them of that value. The row fails only when that expectation
reaches `numerics().kept_witness_expected` (20: the chance of seeing none in a legal cell is below
`exp(-20)`) and none was seen; at `LegalOptions::kept_witness_lines` lines (20000) without reaching
it the row does not decide and does not fail, and says so. The printed note names the witness used
(the centre probes, or the lines drawn: how many, how many passed, the expectation). The rows
that rest on the probes in the other way (non-negative, linearity, emission in the source) conclude
a presence (a violation seen), never an absence, so a probe that misses can only let a violation
through, not fail a legal cell; the rows both parts, premise and source forms do not rest on the
centre probes (the builder's lines, the cell's own measure, `source_lines` lines of the source).

**The sampled columns of a scene's cell** (the program `legal_scene`, the row `column_sums_sampled`)
state, of the columns the builder's lines made, what `legal()`'s row `column_sums` states, at the
cell's own lines and at 16 times them: a column stands above 1 only when `sum - 1` exceeds
`standard_errors` times the error of its own lines (`column_se`) plus the rounding allowance
(`check_legal_round`) times the lines it sums, and the row passes when there is no such column at
either count. It does not ask a maximum of noisy sums to fall and does not count columns above 1.0
exactly: a free-passage column sums to 1 plus rounding that grows with the lines summed, and an
event whose two lines (a ray line and the line of the cell's row) total above 1 in one draw while their
mean is below 1 (the metallic-roughness law) leaves a lone outlier line a standard error above 1,
which is sampling and not energy. The row prints, at both counts, the columns beyond the rule, the
largest `(sum - 1)` in units of its column's error and the largest rounding excess.
`express(entries)` also binds the cell: the rows its ray part writes name those entries from
then on. The back end's first stage after the assembly calls it once a cell, before any line
asks that cell for a row; one cell object is bound to one set of entries. The field part of
an in-entry holds everything the cell sends on of the light that entered there, whatever the
surface was (a diffuse part, a lobe, a mirror image, refracted light), averaged over the
bins. What happens to the part of it that leaves the cell as lines (its KEPT block) is the
solve's choice by cell (6.7): by lines across the cells until a cell's answer writes it in a row
(the entry relation G; the default, the definition's), or in the cell's own bins, as the block says
(the comparison). A field
part a cell gives beside its ray part equals the one the framework builds from that ray
part, which follows every line, up to the classes of error each form carries (8.2), which the
cell's declaration names.

**The storage formats of a block** are modes of one structure, converted into one another
(`unified/storage.hpp`); the grouping is in all of them: the in-entries of one piece are a
column group, the out-entries of one piece a row group, and a **pair of groups holds
values** when the table has one in it. SPARSE stores the triplets (`nnz` values). DENSE
stores, for each pair of groups that holds values, its sub-block as one contiguous matrix
(`R x C` values a pair, `R = C = K^2` for a cell's `K`; the stored pairs are indexed by their
rows and columns). LOW_RANK stores for each such pair a factor pair `U V^T`, `rank (R + C)`
values, with the rank chosen by ONE knob, a relative tolerance `eps`: per channel the least
rank for which the Frobenius norm of what is left out (the singular values beyond it) is at
most `eps` times the Frobenius norm of the sub-block (a channel's factors are its own, the
pair's rank is the largest of the three); a pair whose rank would not pay (`rank (R + C)` not
below `R C`) is kept dense, so a low rank block holds factor pairs and dense pairs. A block's
count is its stored values (the triplets, the matrices' entries, the factors' entries) and the
multiply-adds of one apply, the same numbers. A SPARSE block converts to either, and any
format back to triplets (`convert_block`, `convert_field_part`: every IN -> OUT block that has
stored values, KEPT and MIXED alike; a block of a private set, a read's row and an APPLY block
stay as the cell gave them). Every user of a block calls the **block services** instead of
reading a payload: `apply_block(block, x, y)` (y += B x, a channel each, in the block's own
format), `column_of` and `columns_of` (a column as rows and values), `triplets_of` and
`summed_table` (the triplets, whatever the format), and `cost_of` (stored values and
multiply-adds, counted); `legal()` reads blocks through them and holds a LOW_RANK block to its
tolerance (`LegalOptions::storage_tolerance`, for the rows that compare values: the most
negative value is bounded by it, below). A LOW_RANK block never changes a column's sum:
after the truncation every column of a pair is brought back to the original column's sum, a
channel at a time, by a factor on the right factor's row of that column (the rank and the
stored count are unchanged), and a pair one of whose columns the truncation did not represent
to the tolerance (the column's L1 error above the tolerance times its L1 norm, which includes
a truncated sum of zero or of the other sign) is kept dense (exact): a scale there would be
the size of the error and would amplify the cancelling parts of the truncated column. So the converted block has,
column by column and channel by channel, the SPARSE block's sum to rounding: energy is
never made (nor lost) by the mode. What the truncation may still do is move light between the
out-entries of one pair of groups, by at most the tolerance of the pair's norm, and leave a
value below 0. How far below is bounded: the block `X` it was cut from is non-negative, and a
truncation at the tolerance `tau` cuts off at most `tau` of the block's norm, so every value
of the truncated block differs from the true one by at most that cut (an entry is not larger
than the norm of its block); hence the most negative value is not below `-tau |X|`, and not
below `-tau |X| / (1 - tau)` after the column sums are restored (the restoring factor of a
column is at most `1 / (1 - tau)`, a column whose truncation errs by more than `tau` of its
norm being kept exact). That bound, tolerance times the block's norm, is what `legal()` allows
the rows that compare values. The mode is a property of storage: it changes no operator
but by that, which is what the evidence measures (the apply's error falls with the tolerance).

**The ray part.** What the operator does to one line, as four callables.
- `answer(line, receiver)`: a line enters through a face, starts inside the region, or
  leaves an event of this cell. A line says what it **carries**: light (it comes from a
  source) or radiance (it comes from the camera). The answer is one of: `pass` (it leaves through a face: the
  face, the point, the direction, the weight); `event`; `emit` (it met an emitter: the
  radiance, the point, the cosine, the density with which the source would have drawn that
  point); `ended`. Each carries the distance. An `event` is the general case: a **row**
  (the cell calls `receiver.add(unknown, weight)` on its own entries or private unknowns, any
  number of times, also none), **n lines** of the ray part (also none), an optional value, an
  opaque handle (its four words are the cell's own; beside them three typed fields, `lines`,
  `collision` and `carried`, which the back end copies with it and never reads: `lines` is the number of
  lines of the cell's own law at the event where the answer gives fewer, -1 where the cell
  sets none; `collision` says the record is a collision in a medium, not a surface event;
  `carried` is the weight the line carried into the event per unit weight it had when it was
  answered (a medium's passage), which the lines `line` gives from the event carry, 1 where the
  cell sets none; a cell that needs no more than its words leaves them as they are), and a visibility record (the point, the normals, the side, a key) with
  which no stage computes light. Stopping and branching are the two ends of this one case.
  The row is defined by what the line carries: for light, where that light goes in the field
  (weights on the cell's out-entries or private unknowns: the lamp side adds flux times
  weight to the right-hand side); for radiance, what the event reads (weights on the cell's
  in-entries, private unknowns or the unknowns of its named products: the read adds weight
  times the solution to the pixel). The two are the column and the row of one block.
  An event may write no row (a cell that gives the rays only): its light is then all in
  its lines.
- **`Line::rows`** (default true): the walk that asks uses the row the answer writes. A walk by
  lines alone (the particle tally, the framework builder's walk, the path-tracing walk, the read
  by lines when it takes no rows) sets it false: it discards the row and follows `line(handle, n,
  u)` for the part the row stands for. A cell whose row stands for something a line does at random
  (a medium's collisions, 5.5) answers with NO draw when the row is used (its expectation is the
  row) and gives by lines what the row would have said when it is not; any other cell ignores it.
  The sites that set it false: `backend/carry/walk.cpp` (both places the walk makes a line),
  `backend/lamp/follow.cpp` (false for the tally's particles, true for the lamp end and the
  relation), `backend/read/reader.cpp` (true by look-up or where a cell is read by its row, false
  otherwise), `unified/build_field.cpp` (the builder's walk).
- `line(handle, i, u)`: the `i`-th line of the ray part with its weight and density; `i = n`
  is the field part drawn as one line by the cell's own law (what a rays-only walk and a
  truth follow).
- **THE PASS CONTRACT.** A cell that lets a line go on straight (a `pass`; an event's ray line that goes straight: a partly covering surface's pass, a medium's unscattered flight, an empty cell, the identity part of a table or a hand-made cell, a transmission between equal indices) returns, as the direction of the line that goes on, the `Line::direction` of the answer it is giving, the three components as given, bit for bit, in the frame it was asked in: never normalised again, never quantised and rebuilt from a handle or a frame, never carried through a transform and back. The back end decides that a line is still the same line, and still connected, by comparing the three components one by one with `==` (+0 and -0 equal); any representable difference is a turn; the lines of one answer are compared with the line of that answer; a new line drawn by the cell's law (the field-law line) is never a pass. A cell whose straight line is an event's ray line keeps the arriving direction whole in its handle (as the Reals it was given) to return it.
- `kernel(handle, toward)`: the value of the cell's response toward a direction or a point,
  the density, and the segment that leaves the cell: what a connection needs. It holds
  ONLY the part of the response that has no ray line (the line of the cell's row, i = n): what the
  `n` ray lines carry is followed by the lines, which count the emission they meet, and a
  connection that took it too would count a lamp's light twice (7.1).
- `transmit(segment)`: the transmittance of a straight segment.
A cell without a ray part is legal: it has no edges, and a line that reaches it lands in its
bins.

**How the two sides use the ray part (the meaning of the solved field).** The lamp side
carries a source's line as a line (6.6): through free passage (a pass that keeps the direction),
through every pass and every ray line of every cell it meets, across cells, until a cell's
answer writes its light in a row (the line of the cell's row, `i = n` of an event). There the
light enters the field: the event's row is added to the right-hand side (the line of the row is
then not followed: the row stands for it), or, where the cell writes no row, that line is
followed by `c`'s own answers until it leaves `c` and what leaves is added at the out-entry by
which it leaves; a line that enters a cell with no ray part is laid on its in-entry. So the solved
field holds the light after a cell wrote it in a row, and never the light still carried as
lines. The read takes the line-carried light by connection at an event and may read the field
only on a line whose line-carried light was so taken and that nothing has turned since; every
other line goes on to its next event or to an emitter, whose emission it counts. Reading the
field and counting an emitter are the two exclusive ways one line's light is completed.

**The source.** Field part: right-hand-side vectors on the cell's sets, one an arrival
class. The vectors are data on entries, and a cell's entries are the assembly's, which do not exist
before the assembly: so `Source::field` stays empty on a cell as it is made, and a cell with a
source field form (the ability `SOURCE_FIELD`) gives it by a second callable beside `express`,
`express_source(entries)`, which returns the vectors (`SourceVector`: the set, the arrival
class, one colour an unknown) on the entries the cell is bound to; the back end calls it once a
cell, in the step of `express`, and stores the result as the cell's `source.field`, from which
the lamp side lays the source's light instead of drawing its lines. The two forms of a source
are one light: `legal()` draws `source_lines` lines of `emit`, lays each where it leaves (a line
that starts on a face going outward leaves there, any other by the cell's pass) and holds the
field form to what they lay, within the standard errors of the tally. The formula kind (5.5) gives its source in both forms and states no preference: an area lamp enters in its field form by default (`sources=rays` is the comparison), the flux its emitting sides send (`L_e pi A` on their private unknowns), whose bounces inside the cell (SRC) are the loop's own, so that its field form is the emission as it leaves the patch. Ray part: `emit(k, of, u, v)` draws a line carrying light; `toward(x, u)` gives the
radiance toward a point with the measure of its density (area or solid angle) and whether a
line can reach it at all (a point light cannot); the emission a line meets is `answer`'s
`emit`; and bounds for choosing among sources (a box, a cone of normals, a power).

**Callbacks.** A map from a name to a private item of the cell. Each declares when it runs
(once before the solve or once after it; what a cell does inside the solve's loop is a block
of its field part applied by the cell, a split of its operator, never a callback), what it takes (the
cell's out-field, in-field, private solutions, right-hand sides, and after the solve the flux the entry
relation landed on the cell's private unknowns, `RELATION_LANDED`: light a line wrote there, which is in
the private solution and in no right-hand side) and which named products it makes; the read looks products up by name. The back end calls by the declaration and knows
no content. `express` above is one of them.

**Declaration.** Which parts the cell gives: both, the field only, or the rays only; one
part alone states its premise (the part left out is zero or small) and the test that
measures it. And its costs (the most entries of a row, the most lines of an event). And the
carrier of its source it asks for (`Declaration::source`, formulation 9.1: the split of the source
into its line part and its field part is the cell's): NO_PREFERENCE (the default: the frame carries
the source by lines wherever it has a ray form), FIELD (the source's field form is the cell's own
`e`: laid at once, no line drawn; asked only by a cell whose field form holds its whole source) or
RAYS. A point, spot or directional light is a pencil and stays lines whatever is asked.

**Abilities.** A flag exists only where a short cut across the cell's boundary equals the
general path: the content is triangles, lent with their pose (visibility may be found on
them for all such cells at once); the source has an analytic description; the response at an
event has an analytic description; the cell is empty (its operator is geometry alone: the
table of section 4); private unknowns stay in the solve; the source has a field part; the
cell is a source only. Every stage that uses a short cut has an identity that it equals the
general path, and runs the general path where the flag is absent. `PASSES_UNCHANGED` says that a line the cell
does not meet leaves it with its weight and direction as they entered (a straight pass that is the identity):
a pencil's map may cross such a cell that lends its triangles without asking it; a cell without the flag
(a medium fills the region, a cell with a formula of its own, a cell that lends nothing) is a MEETING AT ITS FACE:
the map meets the line where it enters the cell's region, the line is resumed there and the cell answers it
(its pass, its weight, its crossings).

`DIFFUSE_SURFACE_POINT` is the stronger form of the response's analytic description (`ANALYTIC_KERNEL`,
`Abilities::albedo`), a flag WITH DATA, for a read-out that computes the incident integral once at surface points and
interpolates it among the points of one surface: `Abilities::diffuse_point(handle)` gives the CERTIFICATE of an event
(`DiffuseSurfacePoint`: `surface`, `side`, `point`, `geometric_normal`, `law_normal`, `reflectance`) or nothing. The
vectors are unit vectors of the cell's frame toward the side met. THE GUARANTEE: at a certified event the field law's
true sampling measure is `reflectance / pi x max(0, law_normal . omega) x 1[geometric_normal . omega > 0] dOmega`, not
renormalised after the cut, the same for every direction the event is seen from on that side (this version certifies only
where the two normals are one vector); where `RayPart::density` is known its value is that; and the event's answer has
`lines == 0`, no `value` and `segment_row_items == 0`. What the event reads is `reflectance / pi x E`, E the integral of
the arriving radiance against the measure's angular part; E is the field law's incident term only (emission, direct
connections and maps are the read's own). `reflectance` is the dimensionless albedo `rho` (the `pi` belongs to the
kernel; a channel may be 0, and the reader multiplies by the query point's own albedo once and never divides);
`surface` >= 0 numbers the connected surface the point is on (one side, one material, connected through the edges of
its fragments, the crease rule), unique in the cell and valid while the cell's build is, never a patch index. A cell
that gives it says so by the flag; with the flag absent a stage never asks, and an event the callback answers with
nothing carries no promise (the asker never infers one from `density`, from `lines == 0` or from the normals).

**A unified cell is legal** when its operator is linear, non-negative, creates no light
(every column of the field part with the losses sums to at most 1) and is reciprocal, all
emission is in the source, and its field part is the bin average of its ray part where it
gives both, up to the classes of error (8.2) each form carries, which the declaration names. A
field part made by a QUADRATURE declares it (`FieldPart::quadrature`): the measure `nu_hat` of
its lines by in-entry and by private unknown, in which its blocks are reciprocal to rounding
(`T[to <- from] m(from) = T[rev(from) <- rev(to)] m(rev(to))`; a block that touches a private
unknown and carries the material's matrix folded in is the law's to hold, not the lines': the
part says so, `private_blocks_by_law`); `legal()` holds the part to
that and prints the largest relative difference of `nu_hat` from the entries' own measure as a
size (the quadrature's error, not decided). A part with private unknowns passes its light
through them: `both_parts` prints the difference of the light that crosses untouched (KEPT)
as a size, with its class, and does not decide; the rest differs by the inner projection
((REL) of 6.3). These are checked on the object alone, whatever made it.

**Adding a kind** adds one folder in the front end and changes no line of the back end.

### 5.2 The first kind's realisation (triangles with materials), written before 5.1

**The contract (ray form).** A cell answers one question: a ray enters its region at a face
point with a direction (or starts at one of its own surface points); the cell follows it to the
first event:
- `exit`: the ray leaves through a face at a point (the face, the two coordinates, the
  direction);
- `surface`: an owned surface point (position, shading normal equal to the geometric normal,
  albedo, emitted radiance toward the ray);
- `absorbed` (section 2).
With each answer a cell MAY say that the line's path was decided by FINE CONTENT: content finer than any
entry of the cell, a surface whose two outcomes (the line goes through; the line meets it) both occur
inside one entry's piece (an alpha-tested surface): `Answer::fine` (`passes`: such surfaces the line
crossed by the outcome that does not stop it; `blocked`: this answer is the other outcome). Every cell
that does not say it has none. The triangle kind says it for its alpha-tested (MASK) surfaces.
It also gives its emitters: for each, its description as a flat polygon of uniform radiance
(and the face it lies in, if any, with the polygon in that face's coordinates), and points on
it with a density, for next-event estimation and for the source. This is everything the rest of the program may ask (rule 0.7).

**The walk inside a cell** (C-STOCH): from a surface event, a new direction is drawn about the
normal with density `cos / pi`, the weight is multiplied by `rho`, and the ray is followed by
the same question, until it exits or is absorbed. No Russian roulette; a walk is cut after `N`
events, `N` the least number with `rho_max^N <= 1e-9` for the scene's largest albedo (64 at
0.72, 128 at 0.85), and the cut weight is reported (it must be below 1e-9 of the total). The
BUILDER's walk is cut by its weight at `builder_cut_weight` = 1e-4 (a quality knob, as the line
count is): a line whose largest channel is at most that of the weight it started with is cut and
its weight booked as `cut` in the cell's ledger, so at most 1e-4 of an in-entry's light is taken
by a chain, far inside the noise of a column built with 18 lines (`ld=3`) (the arithmetic of 5.2); a
walk to 1e-9 costs `log(1e-9) / log(1e-4)`, 2.25 times the events of a chain, and as many again in
the number of chains a tree of glass events makes.
An event that leaves several lines (a smooth dielectric's two ray lines beside the line of the
cell's row) is followed by 6.5's rule: a line goes on by all of them only along its heaviest chain, and
any other line takes ONE of them, drawn in proportion to their weights and carrying their sum;
nothing is cut or absorbed for it, so the mean is the tree's and a line's chain stays one line
long where the tree of a glass body had hundreds of branches.

**The field form** (FIELD) `F_c = P_h M_c P_h`: every in-entry is covered by rays, uniform in
its measure, pushed through the cell's own walk; where a ray exits, its weight is added to the
out-entry that holds the exit (piece by rule 0.4, square in that face's own frame).
- **Positions.** A piece is a set of convex polygons; each is cut into triangles (a fan), and
  every triangle gets a lattice of its own by the area-preserving map of the unit square onto
  a triangle, with a count in proportion to its share of the piece's area and never less than
  one. A point's weight is its triangle's area over that triangle's count: the weights of a
  piece sum to its area exactly, and no piece, however narrow, is without a ray. `l_p x l_p`
  is the count a piece of average shape gets.
- **Directions.** `l_d x l_d` sub-cells of the entry's square, equal in projected solid angle.
- **Jitter.** Each ray is placed inside its position sub-cell and its direction sub-cell by
  numbers keyed by (the face, the piece's grid indices, the square, the ray): indices inside
  the cell only, so the table is a function of the cell alone and is the same wherever the
  cell stands. Midpoints are not used: a lattice of midpoints sends rays exactly through
  edges and corners of the region, a null set (A5) that rounding would then decide.
Two tables are kept apart: `F0` for the exits that met no surface event inside the cell (free
passage through it) and `F1` for the others (6.4). Column sums: `F0 + F1 + absorbed = 1` for
every in-entry, to rounding, `absorbed` booked by the walk.

**Every exit is field and rays at once: the ray share** (`unified/ray_share.hpp`; the split of formulation 9.1 at an exit: any split is exact, and the
framework holds no event and no kind of event). A
line of weight `w` that leaves a cell through an out-entry is shared by ONE function, `ray_share`:
`(1 - r) w` is laid on the out-entry (the field part), `r w` goes on as the line (the ray part)
through the empty space and the next cells, and at its next exit the same function shares it
again, until the walk's cut; `r w + (1 - r) w = w`, so every ledger closes as before. An exit with
no field-law event in that cell has `r = 1`; a cell with no ray part, and an event that writes a
row with no exit line, have `r = 0` (no line to send: the pure-field case). After a field-law
event `r` has three settings, one key (`ShareSetting`): ALL_FIELD `r = 0` (the field part is all
of it: the partition by the kind of event, as before), ALL_RAYS `r = 1` (every line is followed;
the field holds nothing), NEEDED (the default), the smallest ray share at which the field share's
bias is down to the noise that is there anyway.

The derivation. Reading an entry's mean instead of the light errs by the covariance, inside the
entry, of the light with what receives it (7): zero unless BOTH are uneven inside the entry. For a
beam through an out-entry `E` whose light is received on the other side of the face by `R` (the
neighbour cell's in-entry on the same piece, or the empty space's table):

    u2 = sum_s (p_s - e_s)^2 / e_s - (m - 1) / n_eff        the beam's relative unevenness squared inside E
    s2 = the receiver's relative unevenness squared inside the same entry, with what it hands on
    b2 = u2 s2 where both are positive, else 0               the field share's relative bias squared (a bound:
                                                             the two need not be aligned)
    A = n_eff b2,   C = s2                                   the bias against the flux noise the beam's own lines
                                                             carry at E, and the ray form's own noise there
    r = 0 when A <= 1; else r = 1 - f, f the larger root of f^2 A + (1 - f)^2 C = 1,
    f = (C + sqrt(A + C - A C)) / (A + C)   (C / (A + C), the least error, where the root is not real)

`m = 16` sub-cells of the entry (its piece halved in each of its two position coordinates by
measure, its direction square halved in each of its two coordinates), `p_s` the share of the
beam's weight in sub-cell `s`, `e_s` the share of the entry's measure it holds (1/16 each for a
piece cut into equal quarters), `n_eff = (sum w)^2 / sum w^2`. `u2` is the chi-square of the
sub-cells' shares with its noise floor taken off (its expectation `(m - 1) / n_eff` under evenness),
and no estimate within twice its own standard deviation `sqrt(2 (m - 1)) / n_eff` gives a spread.
A beam is the lines of ONE IN-FACE of the cell that leave by the out-entry after a field-law event
(lines that came in by another face are another beam: their light is another light; the share table is
by cell, out-entry and in-face, the last slot being lines that started inside: the lamp end's and the
stages' key is the face the line entered the cell by). A beam has few lines in one entry (9 to 27 at
18 lines a column with `ld=3`), so `u2` takes the form its lines can carry (`beam_stat`): POSITION, the
beam's lines in all the entries of the piece pooled over the direction squares, by the cells of a
grid of the piece as fine as the pooled lines carry (a `q x q` grid by the quantiles of the piece's
measure, `q` the largest integer for which a cell expects at least 5 lines, the chi-square's own
condition of validity, never below 2 and, for the cost of a grid, never above 16; the noise floor and
the standard deviation are those of `q^2 - 1` degrees of freedom; used above twice its sd), plus
DIRECTION, the part of the entry's own 16-sub-cell estimate its position quarters do not hold (used
only above twice its own sd), or the entry's own whole estimate where that is larger and above its
noise; `n_eff` is the entry's own.
`s2` is an effect size, `phi^2 = chi-square / T` of a
table of the entry's sub-cells (rows) by what the receiver does with the light that lands in
them (columns), `sum (N_sk - R_s C_k / T)^2 / (R_s C_k)`, not clipped:
- for a cell, its builder's own lines of that in-entry (no new line): the column is the outcome
  class of the line (the face it leaves by after a field-law event, a pass or ray line, no exit),
  the row the cell of the piece's grid (in the `ld=3` example, as fine as the 288 pooled lines carry, 5 lines a cell, each
  cell cut by the entry's four direction quarters: `q = 3` at K = 4) and the direction quarter the
  line started in, and the expectation under no dependence, `(R - 1)(C - 1) /
  (T - 1)` of `phi^2` (the permutation mean of the chi-square), is taken off. One entry's lines are
  too few to carry it (even `ld=3` gives only 18 lines against 16 rows), so it is POOLED over the direction squares of the
  entry's piece (the entries of a piece hold one value); the noise left, `sqrt(2 (R - 1) (C - 1)) / T`
  (`BuiltFieldPart::in_spread_noise`), is printed by the ruler;
- PLUS WHAT IT HANDS ON: a receiver that is a bare surface lying in its face has one outcome class
  (s2 = 0) but hands the pattern of the light that lands in it on, to the next receiver:
  `s2_eff(E_in) = s2(E_in) + sum over the out-entries E_out its field-law exits leave by of
  w(E_in -> E_out) h s2_eff(receiver of E_out)`, `w` the column weight of the exit, `h` the HAND-ON
  FACTOR (`hand_on_factor`, `unified/ray_share.hpp`, ONE function for the exits and for the empty space's
  table; the setting `FieldBuildCounts::hand_on`, key `handon=bound|none|point`). What is derived is the
  BOUND: a free flight never raises a pattern's amplitude (a parallel bundle keeps its pattern whole at any
  distance; a bundle spread over directions with density `a(p)` has the amplitude at spatial frequency `xi`
  multiplied by the integral of `a(p) exp(-i d xi . p) dp`, whose modulus is at most 1), so `h <= 1`.
  `NONE` (the DEFAULT) is `h = 0`: only the receivers' direct spread counts, a baseline that claims nothing it
  cannot derive. It is known to ask for TOO FEW lines behind a cell that passes a pattern on (a bare surface lying
  in its face has `s2 = 0` and what it hands on is not counted). `BOUND` is `h = 1`, the derived upper bound of the
  gain: it can only ask for more rays than needed (a cost), but the spreads of several generations cannot simply be
  added (a sum of `s^2` is no variance, and edges below 1 do not make the iteration a contraction), and with `h = 1`
  the weights are the operator's column weights, 1 in a closed lossless scene, where the fixed point does NOT settle.
  Both are comparison values. `POINT_READER` is the
  earlier `h = b_pos(t)^2`, `b_pos(t) = 1 - (t^2 / (t^2 + 1/2))^(3/2)` (7), `t` the distance over the square
  root of the area of the piece (the relative range of the solid-angle density between the corner and the
  centre of a square seen from a POINT at height `d` above its centre): a point reader's geometry and NO
  propagation law, kept only so that one run can show the difference. The weights are averaged over the
  builder's own lines (`BuiltFieldPart::hand_*`: no new line); the receiver of an out-entry is the neighbour's in-entry
  by the hand-over, weighted by what lands there. With `h` not 0 a fixed point, swept as the solve is until its
  largest change is below the smallest noise of the direct estimates (`Operators::spread_sweeps`), settling only
  where the weights contract; `s2_eff` replaces `s2` in the rule;
- for the empty space, the table's own construction (4): the dispersion, across the position
  lattice of the piece, of where its directions land: the effect size of the table of the piece's
  four quarters by the face the light lands on (or the sink), from the fragments the table is made
  of (`EmptyTable::spread`); geometric, no noise, nothing taken off; PLUS WHAT THE RECEIVERS IT LANDS
  ON HAND ON (the same formula as the hand-over's): `recv(E) = spread(E) + sum over the in-entries e
  the table lands E's light on of G[e <- E] h s2_eff(e)`, `h` the hand-on factor above (`t` the column's mean
  landing distance, `EmptyTable::distance`, one number a column, stored when the table is made, over the
  square root of the area of the landed piece, read by `POINT_READER` only); the term IS added with that factor
  (0 by default), in the same fixed point. Where the neighbour is a cell
  that states none (`express`), `s2` is 0 and the field takes the exit.

Limits of NEEDED, as measured on the kit's scenes (mean r 0.001 to 0.007, rays on 0.1 to 3.6 % of the
out-entries): its estimates give rays where an uneven beam meets a receiver with a pattern (a handful of the small
faces next to larger ones); a pattern finer than the lines resolve is out of their reach, and is taken by the
cell's own answer instead (fine content, below); it stands above ALL_FIELD on a few faces (the workshop's
in-flux up to 25 points on the shelf's jars and bottles, touch_mask_g0's lamp faces) where rays taken elsewhere
carry light the field would have kept.

FINE CONTENT and the LANDING RULE. A histogram of `n` lines resolves no pattern finer than the piece's area over
`n`: for content finer than that, both unevennesses of the rule stay at their noise and the bias is unmeasurable by
the lines, not zero. What the cell says (`Answer::fine`, 5.2's contract) is counted over the lines of a piece (all
the direction squares of its in-entries): `in_fine`, the share of them that crossed a hole or met a board of a fine
surface, where both outcomes occur among them (else 0; a mean of lines, its noise the binomial standard error).
Light that will meet such content must arrive as a line, and which carrier a LINE's light takes may depend on the
line itself: so it is asked of each exit line where it lands. After the rule's own `r` (untouched), a line that
leaves by an out-entry after a field-law event is followed ONE cell-to-cell step by the channels' own step
(`Lander`, made on the frame's own carrier and channels: they need only the cells' geometry and placement and the
assembly's entries, so the frame makes them ONCE, after the assembly and before the builder, hands them to
`prepare_operators` and keeps them as its products), and the `in_fine` of the in-entry it lands on, `f`, says how
much of it goes on whole as a ray:
`r_line = f + (1 - f) r` (the line's weight is split `f : (1 - f)`: the expectation of the draw "with probability
`f` the whole line goes on", the same in mean, nothing sampled; for `f = 1` the two are one). The same function in
the builder's exits (`Operators::exit_fine`, the blocks made with `r_line`), the lamp end's and the relation's
stages, the relation's stage 0 and the tally's label. The field of the out-entry then stands for the lines that were
not continued, so its column of the transport is the landing of those: `T'[in <- E] = T (1 - f(in)) / d`,
`d = sum T (1 - f) + (1 - sum T)+` (what the field keeps: what lands on content that is not fine, and what lands
nowhere, summed directly, never made as `1 - S` with `S = sum T f`, which loses its digits as `S` goes to 1), the sink,
the lost and the table's first moments scaled by the same `d` (after it a column's moments add to zero only with the
moment the continued lines carry, `Table::lines_moment = sum M f / d`: `sum M' + M_sink' + M_lost' + lines_moment = 0`): so every kept value is a part of `d`, every scaled value
lies in `[0, 1]` and the column still sums to 1. A column with `d` at rounding has no field part to rescale: all its
light lands on fine content and goes on as lines; it carries no field and no sink and is booked as what it is
(`table.lines`, `Transport::lines`, `FieldLedger::to_lines`, taken out of the residual like the sink), the sky is not
laid on it. All of it is made in the hand-over and the table themselves, BEFORE the receivers' spreads and the ray
shares, which are made from the transport as the rule leaves it (the transport the solve applies), not from the
one it started from. An in-entry with `in_fine` 1 receives no field. The carrier and the channels the rule steps with are the frame's: where the caller binds the cells
itself (`run_frame_bound`) the rule makes them once, keeps them in the operators (`Operators::carrier`, `::channels`)
and the frame takes them as its own products (`Channels::rebind`: the cells' and the scene's buffers keep their
places when the vector and the scene are moved, only the objects change place), so the pair is made once there too.
The solve's note prints the ledger (`ledger_text`): put in = correction + absorbed + cut + lost in cells + unresolved + taken + sink
+ lost in transport + to lines + lost by lines + residual. Each line's whole weight goes to the field of the out-entry or on as a ray, never both, never neither: the
ledgers close as before. ALL_FIELD and ALL_RAYS, and every scene with no `in_fine` anywhere, are unchanged. NOT in
this rule: what a cell does to the pattern of light that left fine content (the board's own reflection, handed back
by the wall in place), and a wall piece that straddles the fine content's outline (its in-field is the average over
the piece, the part behind the card being dark but for the holes' light): the relation's term for the card's in-flux
stays above the tally's by that (5.2's limits).

THE BEAM is the population whose biases add and whose noises average: for the builder, all
in-entries' lines of the cell together, an out-entry (its `n_eff` and `u2` are a property of the cell
alone and cached with it, `BuiltFieldPart::beam`; its `r` needs the neighbour, so the framework makes
the cell's blocks from the exits once the neighbours are known, `make_field_part`, and `Operators::
shares` holds `r` by out-entry and in-face); for the lamp end, one source's lines of one stage and one
in-face, an out-entry; for the entry relation, one origin cell's lines of one stage and one in-face, an
out-entry (a stage: the lines that have
been shared that many times; the relation is made cell by cell, so that what is held at once is the
stopped lines of one cell, not of the scene). No number is chosen by hand: the bar is the entry's own noise. The builder's two
blocks are then: KEPT, the ray part of every exit binned at its out-entry (all of an exit with no
field-law event, `r` of one after it), and MIXED, the field part; their sum is the whole operator
as before, and with ALL_FIELD they are the earlier blocks bit for bit. The builder hands every exit
on (`BuiltFieldPart::exits`: the out-entry, the face point, the direction, the weight, whether a
field-law line was taken, the start weight for the cut, the key): the entry relation continues
their ray parts and never walks the entry's cell again (one walk).

**The builder's default counts** (`l_p`, `l_d`) are a QUALITY KNOB; the default is `l_p 1, l_d 1`. A piece
that is a grid cell has two triangles, each `k x k` positions with `k = round(0.707 l_p)`, so a column
has `2 k^2 l_d^2` lines: 2 at the default (18 with `ld=3`; `l_p 3, l_d 6` gives 288). The lines of an in-entry are a count of the entry, not of its polygons: any other piece has the count of a plain rectangle of its area, `2 max(1, round(l_p sqrt(A / (2 A_cell))))^2` strata of equal area cut along its fan triangles in their order, `l_d^2` lines each. The expected noise is arithmetic.
A column's value made of `N` lines, each an independent draw in its own stratum, has a standard error
of at most `sqrt(p (1 - p) / N)` on a share `p`: about 0.354 at `p = 1/2` for `N = 2` and 0.118 for `N = 18`, and it falls as
`1/sqrt(N)`. A face's flux is a sum of `E` entries whose lines are independent, so its noise falls by
a further `sqrt(E)`. A column's mean never exceeds 1 however few the lines: each line carries
its stratum's share of the entry, so what the lines deposit and what they lose add up to the whole
(1 to rounding for the law of a diffuse or sharp event), and no light is created by few lines; a law
whose draw can weigh above 1 (the rough one) gives a sampled sum above 1 only by its own standard
error, which `legal()`'s rule for a sampled column allows and counts. The count is raised where a result needs it (a key of every
program that builds); it is not raised to hide the bins' own averaging.

**The source** (SRC). A cell keeps no table of its emitters' unreflected light: every
emitter's light is carried by lines to its first surface event, wherever that is (section 6,
the lamp end), and enters the field there. What a cell gives for it is its emitters'
descriptions (flat polygons of uniform radiance, the contract) and its ray form. The lines
of an emitter start on its polygon's own triangles with exact weights, so an emitter's power
`Le x area x pi` is carried exactly, whether it lies in a face of its region (its lines leave
the cell at once) or inside it.

### 5.3 The kinds of the front end

Each kind is a class in its own folder `frontend/<kind>/` with one method, `unified()`, that
produces a unified cell; what is private to a kind stays in its folder.

**The empty space and its sources** (`frontend/empty`, class `EmptySpace`). The cell has no
region, the ability EMPTY, the identity placement and the scene's bounding sphere (centre,
radius), which holds every region. Its operator is geometry alone (section 4). The ENVIRONMENTS (the constant environment, the map) have a FIELD form, `Source::sky` (the radiance found along `d`; SOURCE_FIELD): the sky is the cell's field part, laid by the lamp side as the right-hand side on the exposed in-entries (6.6); a point light, a spot and a directional light have the RAY form only (`emit`, `toward`, and the answer's EMIT for a line that has left every region) and lie on no entry of any cell, one pencil each. A space with both declares its two forms as PARTS (`Declaration::source`): the sky is the field part, the ray part (`toward_rays`, the pencils with `in_field` false) the narrow sources. The comparison setting declares every source in its ray form alone (`EmptySpace::sources_as_rays`). One cell holds any number of sources: `emit` gives the
sources lines in proportion to their power (the source chosen by the place number `u.x` against
the cumulative power, stratified with the lamp side's lattice, `u.x` rescaled inside the source's
share; every line carries the total power over the count, the source's colour share) and `toward`
draws one source with equal probability (`u.x` rescaled), its density divided by their number.

| source | lamp side (`emit`) | read (`toward`) | `reachable` | the sink's answer |
| --- | --- | --- | --- | --- |
| point light, intensity `I` (power per sr) | lines from its place, directions uniform on the sphere; power `4 pi I` | its place, radiance `I / r^2` (the irradiance on a unit surface facing it; the event's kernel has the cosine), measure AREA, density 1 | false: a delta no line meets | none |
| spot light, `I a(cos t)` | lines from its place drawn in the cone by the law's own density (the ramp `s^2` by the inversion of its cubic cumulative, the core uniform); power `I 2 pi ((1 - cos i) + (cos i - cos o) / 3)` | as the point light with `I a / r^2` | false | none |
| directional light, irradiance `E`, half angle 0 (a delta in direction) | parallel lines along its direction from the disc of the sphere's radius across it, at distance `R` from the centre, uniform in area; power `E pi R^2` | a point beyond the sphere toward the light, radiance `E`, measure SOLID_ANGLE, density 1 | false: a delta in direction | none |
| directional light, half angle `h` above 0 (a disc) | a direction `look` uniform in the cap of half angle `h` about `-direction` (density `1 / Omega`, `Omega = 2 pi (1 - cos h)`), the disc of radius `R` across `look`; power `E pi R^2` | a direction uniform in the cap, the point beyond the sphere, radiance `E / Omega`, SOLID_ANGLE, density `1 / Omega` | true: a line that leaves along a direction of the cap finds it | EMIT `E / Omega` for a direction in the cap, zero outside |
| constant environment `L` | lines from the disc across a uniform direction `-look`; power `4 pi^2 R^2 L` | a point beyond the sphere in a uniform direction, radiance `L`, SOLID_ANGLE, density `1 / 4 pi` | true | EMIT `L` times the line's weight |
| environment map `L(d)` | direction `look` drawn by the map's luminance times solid angle, the disc across it; weight `L / (q S)`; power `pi R^2` times the integral of `L` | the drawn direction, `L(d)`, SOLID_ANGLE, density `q(d)` | true | EMIT `L(d)` |

The rows are the sources' RAY forms (`emit`, `toward`): what a line-carried source draws and what the read connects to. Which form a source's light ENTERS the solve by is 6.6's: the environments (and an area lamp) have a field form, `Source::sky`, and enter as the right-hand side on their own exits, their lines of the rows above being the comparison setting (`sources=rays`) and the tally's truth; a point, a spot and a directional light have the ray form only and are one pencil each. Every light enters exactly once.

The spot's law is glTF's punctual spot: `a(c) = s^2`, `s = clamp((c - cos outer) / (cos inner -
cos outer), 0, 1)`, 1 for `c` at least `cos inner`. The map is an image of linear values given as
an array (equirectangular: row `j` the polar angles `pi j / H` to `pi (j + 1) / H` from +y,
column `i` the azimuths `2 pi i / W` to `2 pi (i + 1) / W` of `atan2(z, x)`), held as it is given,
one radiance a pixel; looking up a direction, the draw (rows by the marginal, the column by the
conditional, the point uniform in the pixel's solid angle) and the density are one function of the
same pixels. A line that is connected (its last event took the unreflected light by connection)
does not count an environment at the sink, and a delta source is counted by connection only.

**A scene's empty space** (`frontend/empty`, `scene_empty_space(scene, centre, radius)`, called by the triangles kind's `unified_scene` for the last cell). The scene's lamps with no geometry and its sky (1.3) are the empty space's sources, one source each, and every lamp is read: nothing is dropped (`validate_lamps` runs first and throws naming the lamp). In the framework's definition a lamp without geometry is a source of the empty space, and the environment and a directional light are the object beyond the face at infinity, a boundary value of the solve (the lines enter the sphere across a disc, the connection reaches a point beyond it). The order of the sources is the point lights, the spot lights, the directional lights, then the sky map or the constant environment.

1. *Each type its source, the radiometry of 1.3.* A point light is a `PointSource` (power `4 pi I`, irradiance `I cos / r^2` on a surface that faces it); a spot light a `SpotSource` with the SAME law as the scene's (glTF's `a(c) = s^2`; the power `I 2 pi ((1 - cos i) + (cos i - cos o) / 3)` is the integral of that law, so the lines drawn by the law's own density carry it exactly); a directional light a `DirectionalSource` (power `E pi R^2`, `R` the bounding sphere's radius); the sky map an `EnvironmentMap` of the same table (the same rows from +y, the same azimuths of `atan2(z, x)`, one radiance a pixel, held as given; power `pi R^2` times the integral of the table); the constant environment a `ConstantEnvironment`. The cell's power is checked against 1.3's formulae computed from the scene's data (checks/frontend/empty/scene_lamps.cpp).
2. *The angular size.* A directional light of half angle 0 is the delta. Above 0 it is a DISC, because the scene's light has an angular size and a source's ray form must be the scene's: its radiance is `E / Omega` over the cap of half angle `h` about `-direction`, `Omega = 2 pi (1 - cos h)` (1.3's definition, the scene's). `emit` draws `look` uniform in the cap (the number pair `v`, density `1 / Omega`) and the point on the disc across `look` (the pair `u`), so that every line carries the same share and the power is `E pi R^2`; `toward` draws a direction uniform in the cap (the pair `u`), density `1 / Omega`, radiance `E / Omega`, `reachable` true; a line that leaves the scene along a direction of the cap finds `E / Omega` (the sink's answer, density `1 / Omega`) and one outside the cap finds nothing. The irradiance on a surface perpendicular to the axis is then `E (1 + cos h) / 2` (the cap's cosine moment `pi sin^2 h` over `Omega`), `E` to `sin^2(h / 2)`: for the kit's sun (`h = 0.02`) `1 - 1.0e-4`; 1.3's phrase "so that the perpendicular irradiance is still E" holds to that order, and a radiance `E / (pi sin^2 h)` would make it exact (the power through the disc across the axis would then be `E pi R^2 2 / (1 + cos h)`). The scene's definition is followed here, the same for the tracer that reads the scene. What the disc changes on faces against the delta is the penumbra and nothing else (measured on sun_room by the closed form: the power into all faces moves by +4.4e-4 of the total, the largest change of one face's power +2.9e-3 at the floor's top, 69 of the floor's 444 lit points stand in the penumbra; both are within the quadrature's own 1e-3).
3. *The sky's draw.* The map's lines and connections are drawn by the pixel's luminance times its solid angle (not uniformly in direction), so the weight `L / (q S)` of a line and `L / q` of a connection are bounded by the colour's own ratio to its luminance, whatever the sun glow's contrast: on sky_room the largest line weight over the mean is 1.16 and the largest connection weight over the mean 1.16, where a uniform draw would give 10.7 (the glow is 6 against 0.2 around it). The glow is light that only a line finds from the faces' side: the connection reaches it through the draw, with probability by its power.
4. *Nothing is dropped.* `unified_scene` reads all the lamps and the sky; `unread_lamps` stays for a stage that does not read them (the tracer, until it reads them). A scene with a lamp `validate_lamps` refuses is refused by `unified_scene` with the lamp named.

**A region** of a kind that stands on one (`frontend/common`, `region_cell`) is any convex region
the geometry type allows (a box or a convex polyhedron): the cell's frame has its origin at the
region's centre (the box's own axes, else the world's), so two cells of one operator in two places
have one content id and one built field part; a face's own axes are its bounding rectangle's, its
grid cells the largest extent of any face over `n`. A segment that crosses a body or a plane is a
segment with more than `numerics().region_corner_distance` of the region's scale inside it (or
across the plane): one that starts on a plane (an event's connection), ends on it or grazes it
only has rounding's length there.

**The table** (`frontend/table`, class `TableCell`). A cell given only by its field part, on its
own bins (the entries of its region alone, `own_entries()`): no ray part, no source, no ability,
declaration FIELD_ONLY. Given as triplets `T[out, in]` on the own entries, or as a kernel
`k(in, out)` with `T[out, in] = k(in, out) measure(out)` (a density per measure that a finer entry
does not change; reciprocity is `k(in, out) = k(reverse of out, reverse of in)`). `express(entries)`
puts it on the entries the assembly gave: a kernel is evaluated on them (the entry's piece
centroid, the centre direction of its square, its area and measure); triplets are re-expressed
BY AREA: an in-entry of a piece takes the column of its bin's in-entry of the same square (the
bin of a piece is its face and grid cell), and each value is shared among the pieces of the
out-entry's bin by their areas. So a column keeps its sum (the cut changes where the light goes,
not how much) and the table stays reciprocal (`T'[o', i'] nu(i') = T[o, i] nu(o') nu(i') / nu(o)`
and the same for the pair's partner). A line that reaches the cell lands in its bins: the framework's
ray part of a table (`rays_from_field`) is given to it by the binder where a rays-only truth is
wanted; with none, the lamp side lays the line on the in-entry and the read reads the out-field.
THE PREMISE of the area rule: a cell that gives only a table on its own bins has declared that its
bins are the resolution of its light; where a contact cuts a bin (a wall standing on a floor of
the table), the re-expression puts light on the part of the bin that the contact covers, and that
light passes into the touching cell. No flag of the type tells the open part from the shared one.
Measured (the room whose floor, a diffuse slab, is tabulated on its own bins; read at e = 0.02
against the rays-only truth of the handmade room; K = 4; K = 2 and 4 give the same at n = 3): the picture's
mean is 10.3 %, 6.8 % and 3.9 % darker than the truth at n = 3, 6 and 12, and 3.6 %, 2.7 % and 1.8 % of
the solved light goes to the sink at n = 3, 6 and 12 (almost all of it through the outer faces of the
walls the covered light entered); the error falls with n in the room example (`render_table`). A kernel (`from_kernel`) is
evaluated on the entries the cell is bound to, so it follows every cut: it is the exact way.

**The emitter** (`frontend/emitter`, class `EmitterCell`). A black body that is a source and nothing
else (ability SOURCE_ONLY, a zero operator, every line that enters is ended or meets the emission).
The surface emitter: a convex part of one face (a polygon in the face's coordinates) emits
the radiance `L` (a Lambert emitter, power `pi L A`); a line that enters the face at a point of the
part meets `L` times its weight (cosine, density `1 / A`), `emit` starts lines on the part by area
with the cosine law, `toward` draws a point by area, radiance `L` in front of it and 0 behind. The
volume emitter: emission `j` (power per volume per sr) at every point, isotropic; the cell is a black
body whose own emission leaves it untouched: a camera line that enters finds `j` times the chord it
crosses (radiance `j l`), the light of other sources is absorbed, the lamp side's lines start at
points uniform in the volume (the tetrahedra of the centroid and each face's fan, the third
coordinate from a hash of the pair numbers: the type's two pairs cannot place a point of 3
dimensions) with isotropic directions, power `4 pi j V`; `toward` draws a point by area on the faces
that face the point (a face by the cumulative area, then the fan's point), radiance `j` times the
chord from there, density `1 / (the area facing the point)`; both are the same light (`4 pi j V`
leaves the surface as `j l cos`, Cauchy), and a connected line does not count the emission it meets
(the connection took it). THE FIELD FORM of the emission (the source's right-hand side on the out-entries of the cell) is given
by `callbacks.express_source` on the entries the cell is bound to, with the ability SOURCE_FIELD
(`source.field` stays empty on the cell as made): by out-entry `o`, for the surface emitter exactly
`S[o] = L area(piece(o) inside the part) pi / K^2`, 0 off the part; for the volume emitter the
integral over the piece and the square of `j l(y, w) cos(t) dw dA` (`l` the chord of the line from
`y` against `w` inside the region), by a lattice of `m^2` points of the piece by `m^2` directions
of the square (`m`, `form_side`, an argument of the kind), which sums to `4 pi j V` up to the lattice
(error 0.0090, 0.0068, 0.0025 at m = 3, 6, 12 on a box: the measured error of the lattice). `legal()` holds the form to the lines' tally (`source_forms`). The lamp
side's ledger by the lines: emitted = the power to rounding; by the field form: emitted = the
form's own sum to rounding. Every light of a source enters the solve exactly once (as field
on the exits where it emits, or as its rows by lines: the two shares of one exit add to the whole; 6.6); the read takes every source with `toward` at an event the weight is pushed through, whatever form its light enters the solve by (7.1).

**The formula kind** (`frontend/formula`, 5.5). The triangle kind's cell, for every surface material it has and every region without a medium, with its field part given by the formula (EXT-SYS), (MATFORM): the patches' leaving light as the cell's private unknowns, the four tables and the material's matrix from one set of lines made on the in-entries, the cell's answers writing the density part of a response as a row and keeping its branches as lines. The scenes' builder gives it to every region it accepts (5.5).

**The analytic kind** (`frontend/analytic`, class `AnalyticCell`). A plane or a sphere in a region,
traced exactly; RAYS_ONLY (the framework builds the field part). A material of the scene gives the
law through the pure functions of `material/`: Lambert (smoothing: an event with no row and no ray
line; `line(h, 0, u)` is the cosine draw with weight `rho`, `kernel` is `rho cos / pi`), a mirror
(sharp: the cell follows it, a PASS along the reflection with weight `k` from the meeting point, no
event), the glTF metallic-roughness surface (smoothing: `line` is `rough_sample`, `kernel` is
`rough_response` times the cosine; the technique's number is a hash of the draw's own numbers). A
material that emits or has a texture is refused. A plane lying in a face of the region (`in_face`)
is decided by the face, not by a distance: a line that enters the face meets the front at distance
0, one that reaches it from inside meets its back and ends (a one-sided plane absorbs there); a
plane inside meets the front or the back by the sign of `d . n`. A sphere is mirror, Lambert, rough
or glass (index `nu`): the smooth dielectric is an event with no row and two ray lines, the reflected
line (weight `F`, the unpolarised Fresnel reflectance) and the line that leaves after the refractions
(every chord meets the surface at the same incidence, so every internal reflection has weight `F`
and the `h`-th exit `(1 - F)^2 F^(h-1)`, to `H` exits, `F^H` at most `sharp_chain_cut_weight`; the
exit is drawn with the probability of its weight and the line carries the weight of all `H`), and
the field law a line of weight 0. The weights are of the basic radiance `L / nu^2`: entering and
leaving cancel the index.

### 5.4 The first kind on the unified cell (`frontend/triangles/triangle_region.hpp`)

One region of a scene, the triangles it owns (ownership, 2) and their materials; one method
produces the unified cell. The cell's frame is the world translated to the region's centre
(a rigid placement: a region moved as a whole is only solved again); its geometry is the
region's faces (the rectangle and polygon of each face, its own axes, the grid of section 3
by the cell's `n` and its `K`, the blocked set of the closed meshes' cross-section, and the in-plane footprint: the
owned pieces that lie in a face).

- **The tracing** (private to the kind: a tree over the pieces that lie in no face). A line
  that enters by a face at a point a surface lying in that face holds meets its front at
  distance 0; otherwise, and for a line that starts inside or leaves an event, the first
  surface for `t > 0` strictly is met, the plane of the surface it leaves left out (no ray is
  moved off a surface); a line that reaches a face holding such a surface from inside meets its
  back; the back of a one-sided surface absorbs (`ENDED`). A line that leaves an event of a
  surface lying in a face leaves by that face at once. Nothing else is a pass.
- **The event** (`EVENT`): the handle names the piece, the side met, the point (two
  barycentric coordinates) and the arrival (two components in the triangle's plane as 32-bit
  fixed point); `value` is the emission seen (weight times the material's emitted radiance, on
  the side met); the visibility record is the point, the normal of the side and the piece. The
  event writes **no row**: what leaves a surface inside a region, over the region's faces, is
  the cell's whole walk, which only its lines realise (5.1: the line of the cell's row is then the
  realisation of the row; the lamp side follows it). The surface's law gives the lines, by the
  functions of `material/`:
  - *Lambert*: `n = 0`; the line of the cell's row is the cosine draw about the side met, weight
    `rho`; the kernel is `rho cos / pi`.
  - *mirror*: `n = 1`; the ray line is the reflected direction, weight `rho`; the line of the cell's row
    has weight 0; the kernel is 0.
  - *metallic-roughness* (13.1): `n = 1`. The smooth part of the law is its diffuse base (the
    dielectric layer's coupling, `f_d`); every other term (the single-scattering specular, the
    multiple scattering) is the sharp part. The line of the cell's row is the cosine draw with weight
    `pi f_d`, and the kernel is `f_d cos`; the ray line is the law's own mixture draw with
    weight `(f - f_d) cos / p`. The two forms sum to the law. `f_d` is made of the law itself:
    `f` is linear in `metallic`, and at `metallic = 0` the only term that depends on the base
    colour `c` is the diffuse base, linear in `c`, so `f_d = (1 - metallic) (f(metallic = 0, c)
    - f(metallic = 0, c = 0))`.
  - *The BUDGET of a lobe* (what the formula kind reads: `LobeBudgetFn`, `surface_lobe`). The response at an arrival is a measure over the leaving directions: exact BRANCHES (a mirror's line, a smooth interface's two lines, a covered surface's pass) and density LOBES (a Lambert surface's cosine draw, the metallic-roughness law's reflected part and its diffuse base). A lobe has a flux BUDGET `A` per channel, the albedo of that part at the arrival, and the branches' weights and the budgets add to at most 1 in every channel algebraically (the response is passive at the arrival that made it): A BUDGET IS THE LAW'S OWN INTEGRAL of that part of `f cos` over the directions, never a bound of it (a bound outside the integral puts the difference into the field: light the law does not have): for a Lambert surface `A = a rho` (`a` the coverage), for the metallic-roughness law the albedos of the law's terms at `cos_o` (`rough_budgets`: reflected = the single-scattering reflections plus their multiple scattering, diffuse = the base under the layer; their sum is `rough_albedo`), for the clear coat's lobe `a k E_c(mu_o)` and for each lobe of the base under the coat the integral with the coat's attenuation `1 - k max(E_c(mu_o), E_c(mu_i))` INSIDE it (13.6: `rough_budgets_coated`, `lambert_coated_retained`), for the frosted dielectric's draw the albedo of its reflections and refractions (13.3: `rough_dielectric_budget`, times the volume and the base colour's square root of the form the line carries); a branch (a mirror, a smooth interface, the pass) has its own weight and no budget. Every lobe the kind meets has its integral in closed or tabulated form; the one place a budget is the table's estimate CAPPED by the bound is the base under a coat where the coat's lobe and the base's budgets would add to more than 1 by the tables' interpolation (by 4e-5 at most, a white metal under a full coat at a grazing arrival: `rough_budgets_coated` scales the base's two budgets to the room the coat leaves). The budgets of the reflections are the tables' own (A1, A5 and, under a coat, M1 and M5 of 13.6, made once and looked up): against a fine quadrature of the law itself (`bfine`, and the table of the hand-in) they agree to 3e-5 for every lobe that depends on `mu_i` alone and to the tables' own error, 2.4e-3 at most, for the reflections, which the plain law has too. The tables of 13.1 give, for the metallic-roughness law, `0 <= A5 <= A1 <= 1` (means of one set of draws with the same non-negative weights, interpolated with the same weights) and `F_ms <= 1`, so that `E + c (1 - E) <= 1`. The law's draws of a lobe (the lattice of `l_u x l_u` numbers) estimate only the lobe's conditional DIRECTION distribution: the stored weight of draw `k` is `A v_k / sum_j v_j` (`v` the law's weight of the draw before a draw the shading normal drops is zeroed), the same definition whether the raw estimate is above or below `A`; a dropped draw keeps its share in the sum and carries nothing (flux the law absorbs); a lobe with a budget and no draw of weight (a zero denominator) books its budget as the material's quadrature LOSS and puts nothing on a direction. A lobe is wide or narrow only by the form that carries it, never by its energy: the narrow lobe's lines the cell sends (`lattice_line`) have the same total `A` as the table saw, a different shift of the lattice changes the direction distribution only. A line the law gives no budget for (a branch, the straight line of a covered surface) keeps its own weight; a line of WEIGHT 0 (the field-law line of a mirror, of glass and of the frosted dielectric: their response is their branches or their one lobe) has the known budget 0, so that every arrival of the cell is known whole and falls under the arrival's passivity test and the lobe rows of the accounts: a test that left out a class of arrivals would not have shown that class passive. THREE ACCOUNTS, apart: the lattice's EXCESS and SHORTFALL (the raw estimate's mean against `A`, both signs, per channel: a diagnostic of the quadrature, not light, in no energy ledger); the material's quadrature LOSS (a legal budget no representable direction carried: no draw weight, or a direction that no square of its patch holds); the flux absorbed (1 minus the branches and the budgets, and the dropped draws); `represented + loss + dropped = branches + budgets` per arrival and channel, tested.
  - *smooth dielectric* (13.2): `n = 2`, no line of the cell's row (weight 0), no kernel. A surface of a
    closed mesh is met from both sides (a dielectric's pieces are two-sided in the cell): the
    front is the outside (indices 1 and `n`), the back the inside (`n` and 1). The ray lines are
    the reflection (weight `F`, untinted) and the refraction (weight `(1 - F) sqrt(c)`, times the
    factor `(n_i / n_t)^2` for a line that carries radiance, the handle keeps what it carries;
    0 beyond the critical angle: one line), both times the body's Beer-Lambert factor over the
    length travelled inside (the handle keeps it: the distance of the answer). The refracted
    line goes on inside the closed mesh to its next interface, an event of the same cell
    (a surface lying in a face lets the line into the region). Light that goes through the
    body is KEPT in the builder's table.
  - *frosted dielectric* (13.3): `n = 1`, the line of the cell's row weight 0, no kernel: the ray line
    is the law's own draw (a visible normal, then the reflection by Fresnel's probability or the
    transmission) with its weight, times the volume inside. A smooth or a frosted surface is
    opaque to a shadow segment (`transmit`): the light through a body is found by the lines.
  The kernel is the part of the response that is the line of the cell's row only: the ray lines count the emission they meet
  (the classical rule of 11), so a connection must not count it too. The base colour is the
  scene's (`base_colour`: the texture at the point).
- **A medium in the region** (13): the scene's medium of the region fills the cell. A line flies
  the free distance the law draws for its own key (the line's key, start and direction); where the
  flight ends before the line's first surface or its exit the line is cut by the medium: the
  scattering is an event (as the medium kind makes it for a region of no triangle): a lobe sharper
  than a direction square (half-power solid angle below `2 pi / K^2`) is one ray line (the whole
  phase function) with the line of the cell's row weight 0 and no kernel; any other is the line of the cell's row
  (the phase function, weight albedo) with its kernel; the collision's emission is the event's
  value. A line that reaches the surface or the exit first goes on unchanged (the transmittance is
  its chance), and `transmit` multiplies the segment's transmittance over its length inside the
  region. The handle of a scattering holds the point and the arrival; its top bit tells it from a
  surface's.
- **The kernel's segment** leaves the cell by the face the line reaches, unless the target lies
  strictly inside the region. **`transmit`** is blocked by a surface the segment strictly
  crosses; a surface whose plane holds the segment's start or its end is the one it starts or
  ends on, and does not block; a surface lying in a face blocks where the segment enters (its
  front) or leaves (its back) by that face.
- **The source**: the emissive pieces with a smooth (Lambert) law, the front side. `emit` draws
  an emitter by its power, a point on it uniform in area and a direction with density `cos /
  pi`; weight power over (lines times the emitter's share). A piece in a face starts on it; any
  other leaves its own surface (start `LEAVE`, the handle of the emitter's event). `toward`
  draws an emitter by its power and a point uniform in the solid angle it subtends at the
  point (solid-angle measure: bounded however close the emitter is), density 0 where the point
  is not in front. The solid angle is Van Oosterom and Strackee's with the triple product of the three unit vectors
  taken as `h / (|d0| |d1| |d2|)`, `h` the determinant of the corner's edges against the point (not a cross product of
  nearly parallel unit vectors: its absolute error `eps` would swamp a small solid angle): a relative error of a few `eps`
  at every size, so the reported density `share / omega` is right in single precision for the lamp's small far pieces. A mirror that emits is met by lines only (11): its emission is the value of
  its event, it is no source.
- **The certificate of the source** (`Source::toward_complete`): the cell declares that the reachable part of its
  `toward` represents exactly once all and only the SURFACE emission a straight line can meet in the cell (the
  emission in `EVENT.value`), with the same support, sides, coverage and radiance. A line meets the emission of a
  piece at its event: `surface_cover(piece, point, side) x weight x emitted`, for a material of any kind, from the
  front always and from the back where the cell's piece is met from behind and the parent triangle is two-sided; the
  source draws the Lambert pieces of emission above 0, one emitter a piece and a side, with the material's radiance
  times the content's coverage function at the drawn point (the function `surface_cover` calls), over the whole
  triangle seen from a receiver strictly in front of the side. The cell gives the certificate exactly when it can
  prove that from its own content (`toward_incomplete`, region_emitters.hpp `toward_gap_of`): it does not when a piece that emits is a mirror, a rough,
  a glass or a frosted surface (its emission is the value of its event and no emitter), when a channel of an
  emission is negative, when a medium of the region emits (a collision puts volume emission in the value), when the
  sides differ (the list holds a back emitter exactly where the line meets the back: a two-sided surface in no face, or
  lying in a face with no cell across its other side and partly covered; where the other side is owned across the line
  leaves at the face, the back is not met here and the sides agree), when
  a radiance, an area, a corner or the coverage of an emitter is not the piece's, or when a piece is drawn twice or
  not at all; a mirror that does not emit, a covered surface that does not emit and any number of
  non-emitting surfaces are no reason. It does not say that the connection is visible, nor anything of other
  cells: a cell without an emitting piece has no source and no certificate.
- **The event's state** (`TriangleRegion::Parts::event`): every entry of the kind that takes a handle (`line`, `kernel`,
  `line_kernel`, `line_density_bound`, the lobe's budget, the event's place, the lobe's kernel and bound) reads the surface that
  `met_surface` builds from the handle (the texture reads, the base colour, the coverage, the coat, the shading normal, the frames)
  and, for a metallic-roughness surface, the law prepared for its viewer (13.1, "The law prepared"): made ONCE for an event and kept
  by a one-entry memo per thread (no sharing, no lock), keyed by the region's serial (a process-wide counter: never reused, whatever
  the addresses), the handle's four words (all `met_surface` reads of it) and the four numerics the state reads (the shading
  normal's three and `rough_alpha_min`). A hit returns the state a miss built from the same inputs: the same values made once, stored,
  looked up; nothing is approximated, and no value depends on whether the memo hit.
- **The two density bounds** (`RayPart::line_density_bound`, `Source::toward_density_lower`; what a connection's decision
  reads, both optional, both fixed by their arguments alone). (1) The bound of a ray slot's density: `line_density_bound`
  gives, for the metallic-roughness law's line 0 only (one complete lobe, `slots` 1; with a clear coat over the base too:
  the slot's density is the base's law's, the coat's lobe is another slot, which has none), the supremum of the density
  `line_kernel` returns over every direction, `rough_density_bound` (13.1): the law's whole mixture, each technique at
  its own supremum by its share at `mu_o = n . wo` (`n` the law's normal, the shading normal where there is one, as the
  line draws): the reflections' `G1(mu_o) / (4 pi alpha^2 mu_o)` (`D` is largest at `h = n`, `1 / (pi alpha^2)`, and the
  direction that reflects `wo` about `n` is above the side whenever `mu_o > 0`: this is the supremum itself), the
  multiple-scattering technique's supremum over its tabulated shape (the shape is linear in `sqrt(mu_i)` between the
  tables' nodes: a cubic on each interval, taken at its ends and its stationary point), the cosine technique's `1 / pi`;
  the sum of the three suprema, multiplied by `1 + 64 eps` (`eps` the type's machine epsilon: the evaluation of the
  density rounds, in either type, below that). Not given (nullopt): a coat's lobe, a frosted dielectric's draw, a slot the
  kind does not support, an event whose viewer is not above the law's normal, a medium's scattering. The bound is exact
  as a bound of the law: it holds of the density that is evaluated only where the law's density is evaluated without
  cancellation (13.1, the GGX term). (2) The bound of the source's proposal density: `toward_density_lower(x)`, given
  with `toward_complete` only, is a lower bound, per unit solid angle at `x`, of the density `toward(x, u)` reports,
  `share_k / omega_k(x)` (the emitter's share of the power over the solid angle it subtends at `x`, the numbers
  `toward` has), the least over the emitters that `x` is strictly in front of: the others are drawn with no point and
  emit nothing toward `x` (the certificate's support). Up to 32 emitters the least of the emitters' own reported values
  (less `64 eps` of it); more, a best-first refinement over a tree of the emitters (a node's bound `max(least share /
  (2 pi (1 + 8 eps) + eps / 100), 1 / ((1 + 8 eps) / (least share per area x r^2) + (eps / 100) / least share))`, `r` the
  distance from `x` to the node's box; the reported solid angle taken within a relative `8 eps` and an absolute `eps / 100`
  of the true one, the largest errors measured of the formula of the source above being 1.1 `eps` and 8e-4 `eps`), the node of the least bound replaced
  by its children and a leaf by its emitters' exact values, at most 48 times: the answer is the least bound then left
  and is exact once it is an emitter's own. 0 where it is not proved (`x` not finite, an emitter that `x` is in front of
  with no solid angle).
- **The field part** is not given: the framework's builder makes it from the ray part
  (declaration: rays only; the content id is a hash of every number that decides the ray part,
  so regions of equal content and geometry are built once). No closed form is made.
- **Not here**: a mirror emitter, a rough or a transmitting surface that emits, as a source (the emission of
  such a surface is the value of its event only; the cell then gives no certificate).

### 5.5 The cell in its mathematical form (`frontend/formula`)

The kind whose operator is given by the FORMULA of the formulation, (EXT-SYS) and (MATFORM), where the first kind (5.2) estimates its field part by walking lines through events and draws. It is a legal operator beside the line-built one; the two differ by the classes of (ERR) and that difference is expected, not repaired. It takes every surface material the triangle kind has (diffuse, textured, the metallic-roughness surface, the mirror, the smooth and the frosted dielectric, opacity masked and blended, the clear coat, shading normals and normal maps, emitters). It takes a region filled by a homogeneous medium too, by (VOL) of formulation 9.5 (below); it refuses only a medium that emits, which 9.5 does not treat, and says so (that region stays with the line-built kind). The scenes' builder (`unified_scene`) gives this kind to every region it accepts; `KindChoice::formula = false` (the programs' key `kind=lines`) forces the line-built kind for a side-by-side run.

**What it is made over.** The line-built cell of the same region, taken whole: its geometry, its abilities, `kernel` and `transmit`, its source's ray form and (below) its `answer` and `line`. The field part is given beside it by `callbacks.express`; nothing of `unified/build_field`, `unified/ray_share`, `backend/solve` or `backend/lamp` changes. Declaration: BOTH, and the source: where every surface that emits is a uniform side the emitters are declared as regular PENCILS (a source is regular pencils wherever it can declare them, 6.6): each emitting triangle piece of the cell carries `p x p` points (the centres of the `p^2` congruent triangles of the piece's edge subdivision; the cell declares the least count `FormulaCounts::emitter_points` and keeps, for the piece, a generator of its points at any count, `Source::emitter_groups`, and the back end sets `p` from what the piece's own pilot raster sees, 7.2), each a HEMISPHERE pencil (`SourcePencil::Shape::HEMISPHERE`: its raster covers the upper hemisphere about the piece's front normal exactly, to the horizon, as one whole face of the direction cube about the normal and four half faces (7.2), nothing below the horizon) with the cosine law `law(c) = c` and the radiant intensity `L_e a` (`a` the area the point stands for: a Lambert point), its power exactly `pi L_e a` (nothing is left out at the horizon) and its `spacing` (the mean edge of the piece over `p`: the width of the emitter the point stands for). The pencils are in the cell's frame; the lamp end's maps take them by its raster, the first hits are written as rows by this kind's answers, and the read looks the maps up at a row event, summing over the pencils; `emitter_points` is the quality parameter of the emitter's penumbra (`p x p` hard shadows a piece laid over one another, each exact by point). The ray form of the emitters (`emit`, the tally's) stays whole. An emitter that is not a uniform side (a texture, squares, a partly covered surface) is not declared: the cell's emitters keep their lines. The pencils and the emitter groups are ALWAYS declared (the read's maps are one pencil a face bin of the lamp); the emitters' light `L_e pi A` is also the `e` of the leaving unknown of its patch in (EXT-SYS) (the field form, `express_source`), and `emit` is the ray form; the declaration states no preference (`Declaration::source` is NO_PREFERENCE), how the lamp's light enters the solve is the lamp end's. A side's own emission is never arrival: the arrival product takes the cell's own emission vector off the right-hand side (F). A line the cell does not meet leaves its region as it entered (the ability PASSES_UNCHANGED of the line-built cell is kept, unless a medium fills the region, when the region is not this kind's); the declaration's `lines_a_entry` is the lines an entry of the part is made with, `l_p^2 l_d^2`.

**States (the kind's own representation).** The in-entries and out-entries are the assembly's. A PATCH is a connected piece of the content's surface, one side, cut by the cell's own lattice, which depends on nothing but the cell: the planes of its faces' position grids (a face's grid lines, each carried through the region along the face's normal; equal planes once); a surface that lies in a face is cut by that face's pieces (the entries' pieces). Fragments of one lattice box (of one entry piece), one side and one material that share an edge of positive length, and whose normals differ by less than the angle whose cap holds one direction square (`sin = 1 / K`: a crease sharper than that is a crease of the surface), are one patch. A part of a clip by a lattice plane whose area is a sliver of its triangle's (`owned_sliver`: below the rounding of the area it is part of) is no fragment of its own: the polygon stays whole with its larger part (a plane through a corner makes no state of a vanishing measure, whose exact measure no line could reproduce); a point of the piece that no fragment holds by its signs is held by the nearest fragment of the piece. The sweep that finds the fragments sharing an edge stops at the largest reach any pair of its group can have, never at the reach of the pair in hand. A PATCH whose area is below `numerics().patch_sliver_share` of its largest neighbour's (a neighbour that shares an edge with it on one side of one material, within one part of a face's entry pieces: never across a part's border or a contact line) is merged into that neighbour, the smallest first: the cut by the lattice planes of every face and by the entry pieces leaves patches of 1 to 10 % of their neighbours' area, which have a full patch's reach over a small part of it. A patch side has ARRIVING states and LEAVING states: the `K x K` direction squares of its own frame (`m` the area-weighted mean normal on its side; the tangents are those of the triangle its first fragment lies on, except for a patch in a plane of several triangles of the cell (a quad cut by its diagonal), whose tangent is the projection of the cell's axis the normal is farthest from: the squares of a flat surface are the surface's, not its triangles', so that two faces that are mirror images have tables that are) for each; where the side's whole response is uniform in direction (a plain Lambert surface or emitter: no shading normal, no coat, no opacity) each is ONE number (the flux that leaves it; the light that reaches it). An arriving state and the leaving state of its square are each other's reverse. The back side of a one-sided surface is no patch: it absorbs (the SINK); a surface lying in a face looks out of it and is its front side only; a direction no square of a patch's frame holds (below its mean horizon) is the sink.

**A. One set of lines for the whole cell (TAU).** `tau_ds = nu{r in s : Psi(r) in d} / nu(s)` is a measure of lines, and a line that joins `s` to `d` also joins `d` to `s`. Lines are made ONLY on the in-entries (`formula_tau.cpp`): `l_p x l_p` positions on a piece (each triangle of the piece's fan its own lattice by the area-preserving map, its count in proportion to its share of the piece's area, never fewer than one; a piece that holds a surface lying in the face is cut into the polygon of each such surface in it and the rest, each its own fan, so that every patch of the piece has lines and the piece's weights still sum to its measure) x `l_d x l_d` directions of the square, a fixed irrational shift of each lattice point so that no line runs along an edge (regular, no random number); a line's weight is the entry's measure over its lines. Each is carried straight through the WHOLE cell with ALL its crossings of the content (a tree over the content that lies in no face, the surface lying in a face at the entry, the region's exit). Every gap in which light can travel (free space, and the inside of a transmitting solid; never inside opaque matter: a closed mesh none of whose surfaces transmits, found by counting the front and back crossings of its meshes) is ONE segment joining the far side of the crossing before it to the near side of the crossing after it (an in-entry or a leaving state, an arriving state or an out-entry, the SINK); a crossing of a partly covered surface counts only where the kind's own answer meets the surface there (a hole is no crossing). A segment from `s` to `d` adds its weight to `G[d, s]` and, reversed, to `G[s', d']`; a segment with an end in the sink adds only to the other end's column. Then `nu_hat(s) = sum_d G[d, s]` (the sink's share included) and `tau[d <- s] = G[d, s] / nu_hat(s)`: every column sums to 1 exactly with the sink, and the table is exactly reciprocal in the quadrature's OWN measure `nu_hat` (no clamp, no renormalisation). Four blocks: `S_x` (in-entry to arriving state), `S_z` (leaving state to arriving state), `E_x` (in-entry to out-entry: free passage), `E_z` (leaving state to out-entry: the out-entry's square is the segment's direction at the face). The error is the class `quadrature` of (ERR); `nu_hat` differs from the entry's own measure by it, and the difference is printed.

**C. The material's matrix B is the bin average of the whole response, made by the same lines.** A response at a point is a measure over the leaving directions: a part with a density (a diffuse term, a rough lobe, scattering through a frosted interface) and a finite set of BRANCHES (a mirror's reflection, a smooth interface's two lines, the straight pass of a hole or of a blended surface, the coat's own reflection). This is the decomposition of the measure itself: a line of the triangle kind's event is a branch when two different numbers of the law give it the same direction (`formula_law.cpp`), and nothing is named by material. `B[k' <- k]` of a patch side is accumulated at the lines' own crossings: each arrival (point `p`, the arriving square `k`, the line's weight; at both ends of every segment that ends at a patch) asks the triangle kind's own law at `p` (its `line`, through the event the kind's own `answer` gives) for its leaving lines on a regular lattice `l_u x l_u` of the law's numbers (the density part) and for its branches; each leaving line adds its weight to the leaving state of the side it leaves by (a transmitted line to the other side's states) and of the square it leaves in, and the sum is divided by the weight that arrived in `k`. B is made for two kinds of arrival apart: `B_x` for the light that comes from the in-entries (`S_x`), the response's DENSITY part only, and `B_z` for the light that comes from inside the cell (`S_z`, the boxes' included), the whole response. This is the cell's own split of its operator for light that arrives as field (9.1: R² the branches, F² the density): the frame carries R² by the entry relation G, which follows the cell's own answers (their branch lines) from every in-entry, so the branches of the light that enters must not be in the blocks too (measured: with every branch in `B` the solved out-flux of glass_ball stood 14 %, of blog_contract_room 29 % and of blog_swap_room's mirror 4.5 % above the particles', the double count); light that starts inside the cell has no relation and its branches are in the field. A uniform side's `B` is the mean albedo of what arrived (the albedo at the points the lines met, textures included). Textures, normal maps and shading normals are thus sampled where the lines cross, and a column of `B` sums to the mean albedo of what arrived; inside a dielectric the tables are in flux, only the line measure and the law's weights enter.

**D. The operator, given in its factors.** (EXT-SYS) is the document's own discrete form: the patches' leaving light is a set of PRIVATE UNKNOWNS that stay in the solve (`Ability::PRIVATE_UNKNOWNS`), `z = e + B (S_z z + S_x x)`, `y = E_z z + E_x x`: the blocks are `in -> private = B S_x`, `private -> private = B S_z`, `private -> out = E_z` (all MIXED: scattered light) and `in -> out = E_x` (KEPT: free passage), `B` applied to the columns of the tables. Nothing is multiplied out, no inverse is stored: the loop's fixed point is (MATFORM)'s `M^h x + s^h`. The stored values are the factors' non-zeros. The part declares its quadrature (`FieldPart::quadrature`): `nu_hat` of every in-entry and of every private unknown, in which the blocks between entries, and the private blocks of a cell whose sides are all uniform (`B` is then the albedo, a diagonal), are reciprocal to rounding; the private blocks of a cell with a side of squares carry the law's `B` folded in, their reciprocity is the law's and `legal()` does not hold them to the measure (`private_blocks_by_law`). The emitters' flux (`L_e pi A` on a uniform emitting side) is the field form of the source (ability `SOURCE_FIELD`).

**E. The cell's answer to a line that carries light (9.1).** A line that meets nothing is a pass, as the line-built kind gives it. A line that meets the content at `p` is met by the triangle kind's own law at exactly `p`: the BRANCHES of the response go on as the answer's lines with their weights (a line through a mirror, a lens or a hole stays a line); the part with a density is written into the field there, as a row on the patch's private unknowns: for a uniform side its one unknown with the weight `rho(p)` (the albedo at the point itself, texture included); for a side of squares the density part's regular lattice of the law's numbers, each leaving line's weight on the leaving state of the side and square it leaves in. No walk inside the cell, no draw. A rays-only truth that follows the answer's lines is given, after the branches, ONE line that draws the density part (one of its lines by the first number, with the weight of all of them): the whole response is followed. The source keeps its ray form; its field form (`SOURCE_FIELD`) is the emitters' flux on the private set, which the lamp end lays as the right-hand side by default (6.6: an area lamp is its field form); the field form is the emission as it leaves the patch and the ray form is the same light by lines, so the light enters the solve exactly once, by the one form the source's cell is carried by (the comparison setting `sources=rays` takes the ray form).

**F. What the cell gives the read (9.3).** After the solve (a callback after it) named products on the patches' ARRIVING states, as irradiance (flux over the measure of the patch's unknown, `Patch::measure`: the patch's AREA, the tables' basis; only under `deposit=weights`, a comparison value that mixes in a second basis, the integral of its weight over the surface; a state's own share of it). `arrival_field` is the WHOLE arrival at the state, each light once: the flux the field carries to it (the solved in-fluxes by `S_x` and the solved leaving fluxes by `S_z`, with the correction, once) and the light that ARRIVED by lines, RECORDED where it was laid and not recovered from a deposit by a division. Wherever the cell writes a row for a line that carries light (an event's density part on a uniform side, a medium's collision in a box of one state) it also calls `Receiver::add_incident` on the same unknown with the light that arrives there before the response (the row's weight without the albedo or the kernel's reflectance), from the same list of (patch, share) as the row, so the two follow one distribution over the patches whatever the deposit's setting is; the lamp side's receiver accumulates it beside the right-hand side (taken back by the event's share exactly as the row is: the lamp's first events and the later events of continued lines; the lamp is the solve's initial value) and the relation's landing has its twin, and both reach the callback by the cell's private unknowns (`laid_incident`, `relation_incident`), neither holding the correction's source (the field's arrival has it) nor any emission (an emission leaves a side and is never incident). The arrival is that sum over the measure of the patch's unknown: nothing is divided, so a channel with albedo 0 has a known arrival like any other. The solved field holds all the light: the read takes nothing beside this product at an event it reads from the field (no map, no connection, no deposit product). A side of squares has no arrival recoverable from a flux on its leaving directions: its laid light (the right-hand side and the relation's landing on its leaving states) is leaving light, the product `leaving_landed` (radiance by leaving unknown, the flux over the patch's area and the square's projected solid angle). A side of squares' row is after the law on its leaving states: it has no incident light. The cell's answer to a line that carries RADIANCE and meets the content at `p`: its emission as the value, the branches as lines, the visibility record and `kernel` as the triangle kind gives them (the density part only), and for the density part a ROW on `arrival_field`: the weight of each lattice draw of the law toward its square, times the RECONSTRUCTION at `p`: a convex combination over the patch of `p` and its neighbours on the same connected surface (patches joined through edges of their fragments, one side, one material, the crease rule): `w_r = (1 - d_r^2 / R_r^2)^2` for `d_r < R_r`, `d_r` the distance of `p` to the patch's area centroid and the weight non-zero inside an ellipse whose semi-axes are twice the patch's own half-size along its two axes (`d_r / R_r` the distance in those units), normalised; non-negative, summing to one, continuous across the patches' borders and keeping a constant a constant. For a uniform side the row is `rho(p) / pi` times the reconstruction. The row's convex combination takes a neighbour's squares by the neighbour's own frame; the frames of the patches of one surface differ by less than one square's angle (the crease rule), so this is part of the kind's inner projection ((REL) of 6.3) and no further error class. A fourth named product, `neighbours`, gives the read the neighbours of every private unknown along each of its axes (the curvature of 9.4, (CURV)): a vector of colours, by leaving unknown `l` (the index in the cell's private set) and axis `a` of five slots, two places each, at `2 (5 l + a)` and the next. The first place holds `{before, after, 0}`, the private unknown that comes before and the one that comes after along the axis (-1 where there is none), the second `{spacing before, spacing after, 0}`, the distance to each in the units in which the value varies (0 where there is none). The axes: 0 and 1, a patch's two surface axes (its frame's tangents; a box: the cell frame's x and y), the unknown found among the patches of the same connected surface whose discs meet its own (a box: the boxes whose discs meet), on that side of the centroid along the axis the offset is largest along, the nearest, the spacing the offset's length along the axis (a length of the cell's frame), and where the side has squares the unknown of the neighbour that holds the direction of this unknown's square (a uniform side holds the surface normal's); 2, a box's z (a patch has none: -1); 3 and 4, the two axes of the direction square (a side or box of squares only; a box of squares by hemisphere), the unknown of the next square in the same hemisphere along the square's own coordinates `(u, v)` of `[0, 1]^2`, the spacing `1 / K`, none past the square's edge.

**What the relation landed on a side of squares.** The flux the entry relation G lands on the private unknowns (`RELATION_LANDED`, 6.7) of a UNIFORM side is arrival, the field's own operator's light arriving by lines; it is in `arrival_field` through the INCIDENT light recorded with it (`relation_incident`, no division by the albedo), and `RELATION_LANDED` is used only for `leaving_landed`. On a side of squares the landed flux is on LEAVING states, after the law, and no arrival is recoverable from it: it is leaving light. The kind gives a fifth named product, `leaving_landed`, by leaving unknown: the flux laid on the state, the lamp's right-hand side AND the relation's landing, over the patch's area and the square's projected solid angle (a radiance), 0 on a uniform side; a row event of the camera's line on a side of squares adds, through the same reconstruction over the neighbouring patches, the landed radiance of the leaving state of the square the reversed line leaves in. This part is held at ONE VALUE A SQUARE (first order in direction): the law's own reading of a square is the density's, the landed light is not spread inside its square.

**The patch that holds a point of a surface lying in a face** (`PatchSet::find`): the entry piece the arrival's direction finds at the point selects the fragments of the piece cut by that entry piece. A point on the border of two entry pieces can be settled into the one that holds only a dropped sliver of the piece (or no entry piece is found): the point is then held by the fragment of the piece, over every entry piece, that holds its face coordinates, else the nearest by centroid, so that every point of a surface that has patches is held by one. The back of a one-sided surface lying in a face has no patch (the back of a two-sided scene surface is a piece of its own); a TWO-SIDED piece, a transmitting or partly covered surface, has a patch on each of its sides wherever it lies, a face included (its back is the inside of the body, met by the cell's own lines: a response line into it, and an arrival from it, are held); a real event with no patch takes the base's answer, and `breport` counts such events apart (`formula events of cell`: events at a point no patch holds, by that reason, by a missing entry piece, by a border, other).

**A line that leaves a piece never meets its plane again** (`compute_tau`, the states' own lines): a piece is flat (a ball is facets, a body's back is other pieces: the line inside meets the OTHER facets), so a line that leaves the plane of the piece it starts on cannot meet that piece, nor another piece of the same plane, at any distance. The tables' lines exclude the start piece's plane by that geometry, not by a distance: in single precision the intersection test finds the own piece at a rounding distance (1e-8, below any threshold a value written once for both types could separate from a real crossing: 21,231 such meetings in blog_bleed at 64 x 36, none in double), which had put a crossing on the state's own surface and darkened the picture by 2 %. `SELF_HIT` remains for the surface of ANOTHER plane at the state's point (a contact). `breport` counts the meetings it excluded.

**A body that fills its cell against its faces** (a transmitting or partly covered surface lying in the faces of its region; `compute_tau`): the surface is two-sided here, its back is the inside of the body, and both sides are states. (1) The back's states make lines of their own, like any patch's, from the fragments its entry pieces cut: the lines of its front are the entries' reversed (it leaves at once through its face), and nothing is the reverse of a line that goes from the face into the cell. (2) A line that leaves through a face and meets, at the exit point, a two-sided surface lying in that face does not end there (that is the back of a one-sided surface, which absorbs: the sink): it crosses the surface (arriving at its back, going on from its front) and leaves through the face to the out-entry the entries' locator gives. Without them the light that enters such a body reaches its far face and is booked to the sink, its back's columns are all loss, and the cell's operator carries less than the particles do: frosted_slab's cell (run of the hand-in) was 56 % below them; the same body smaller than its region, and the smooth dielectric of the same body, were right. (3) An entry's line ends at the surface lying in its face: the light that enters is what the surface's law does to it at that first event (B_x, the first rays); it goes on from the surface's back, whose states have lines of their own. The entry's straight continuation would find every segment from the back into the cell a third time, a producer that the densities of the two ends' families, which weigh the segment, do not count; booked as a gap from the sink it put the weight of that third find in the sink of the state it reaches (the reverse of its gap), and the state's column kept less than half: the back's transfers summed to 0.46 of its measure (the particles' lines from the same states: 0.82 to 0.98, the response's mass after the body's attenuation), the sink to 0.54, the balance's residual before its sweeps 1.42; with the line ended they sum to 0.98 (no attenuation), the sink is 0, the residual 0.60. The reverse of a line that leaves through a surface lying in its exit face is the entry's own line at that surface, which the entries' lines book; it is not asked again (it was asked as a line that starts on the surface, which the cell's answer does not meet, and every such request was a law without an answer). (4) The law of an arrival is asked of the triangle kind with the gap's TRUE START: the entering line for a line that enters through a face (the reverse of a line that leaves through one is an entering line too), else a line that leaves the surface of the piece the gap starts on (`EventStartFn`: the handle says the piece, so the answer does not meet its plane again, and the side is the state's, a back state inside its body), whose attenuation counts the whole path of the gap; it was asked from the middle of the gap, and a line that starts inside an attenuating body carried the attenuation of half the chord (the tables' response of an arrival from inside 0.892 against the lines' 0.822 with the tinted attenuation).

**The certificate of a diffuse surface point (`DIFFUSE_SURFACE_POINT`, 5.1; `formula_certificate.cpp`; the key `certify`, default 1, 0 leaves the flag and the callback unset: the cell exactly as it was).** The kind decides by its own material record and the patches it made, never from `density`, from `lines == 0` or from the normals alone: an event is certified when the cell holds no medium, the handle is a surface event of one piece and side (the triangle kind decodes its own handle: `TriangleRegion::event_place`), the material is one opaque plain Lambert base (not the glTF law, not a mirror, no clear coat, coverage 1, no emission, no textured base colour, no normal map), the side met is not the back of a one-sided surface, the law's normal is the side's normal (the same vector: a flat piece), and a patch of the kind holds the point (a surface lying in a face is found by the entry the arrival's own direction says). Then `surface` is that patch's connected surface, `side` the Visibility record's, `reflectance` the material's `rho`. What it relies on, by the lines: a plain Lambert patch is `uniform`, its event writes its response as a row and no line (`a.lines = 0` at `formula_cell.cpp` `inner`, no `value`, no segment items without a medium), and the field-law density it gives is `h.carried * kernel(h, omega)`, whose value for a flat Lambert surface is `rho / pi x max(0, n . omega)`, the cosine about the side's normal, zero where the side's cosine is not above the surface. A smooth surface (interpolated normals: a ball) is NOT certified, reason `normals differ`: the triangle kind cuts a direction whose sides by the law's normal and by the side's normal disagree (the line's weight 0, the kernel nothing, `surface_event.cpp`) and does not renormalise, a measure the first version's guarantee does not state; the account (`breport`) prints the kind's density and the field-law line's weights at the directions where the law's cosine is above the surface and the side's below. Each reason is counted apart in the account, one event at every side of every surface patch, and for a few certified events the identity itself (the density at five directions against the certificate's, with `lines`, `value`, `segment_row_items`).

**The medium, (VOL) of 9.5.** A region filled by a homogeneous medium of extinction `sigma_t`, albedo `varpi` (a colour) and phase function `p` (Henyey-Greenstein, mean cosine `g`) is the same kind, with the volume's elements beside the patches. The region's own lattice cuts its free space into BOXES (found by a regular sample of the region, four points a lattice cell along each axis, whose points inside a CLOSED SOLID are left out (a closed mesh, opaque or transmitting: it DISPLACES the region's medium, the solid's own medium, if it has one, being the law's; a point is inside when the first closed-mesh surface a ray from it meets, in any of six fixed directions, is met from behind, and in none from the front); a box has its volume (the sample's points in it times the volume one stands for: the volume of its FREE SPACE, which is where light travels and collides, so that its exact measure `4 pi sigma_t |b|` is the measure the lines can supply), centroid and the disc that holds it; a medium of extinction 0 has no box); every point of the free space belongs to a box: the box of its lattice cell, and where that cell holds no point of the sample (it is thinner than the sample's spacing) the box whose cell differs from it by the fewest planes, the nearest by centroid among those, so that no collision of the medium goes to the sink; a box is a patch-like state: its leaving light is ONE unknown where `g = 0` (isotropic), else a state for each of the `2 K x K` squares of the sphere (the two hemispheres about +z and -z of the cell's frame); its measure is the measure of collisions in it, `4 pi sigma_t |b|`. The tables are made by the SAME lines of the whole cell: along a gap of length `L` in which light travels, from a state `a` to a state `b`, with the boxes it crosses over `[t1, t2]`, `[t3, t4]` (t from the gap's start), the flights between the states are the closed forms (VOL) of 9.5, each added to `G` for both its ends (`add_gap`): `G[b, a] = w e^{-sigma_t L}`, `a` to a box `w (e^{-sigma_t t1} - e^{-sigma_t t2})`, a box to `b` `w (e^{-sigma_t (L - t2)} - e^{-sigma_t (L - t1)})`, a box to a later box `w (e^{-sigma_t (t3 - t2)} - e^{-sigma_t (t4 - t2)} - e^{-sigma_t (t3 - t1)} + e^{-sigma_t (t4 - t1)})` (the same form as `(e^{sigma t2} - e^{sigma t1})(e^{-sigma t3} - e^{-sigma t4})`, written with decaying exponents), and a box with itself `w (sigma_t (t2 - t1) - 1 + e^{-sigma_t (t2 - t1)})`; the columns sum to 1 with the sink (collided plus passed) and the tables are reciprocal in `nu_hat`. In a gap that lies INSIDE a closed solid that transmits (the line has crossed the solid's surface from the front and not yet left it; a line that enters the cell inside the solid, or whose first crossing of the mesh is a back one, began inside) the region's medium does not exist: the gap is a flight with no attenuation, no collision and no box, and its arrival booking is the whole weight; a reflection keeps the medium (it is another line), only a transmission through the surface changes it, and a thin sheet (a surface of no closed mesh) changes nothing. The rows of an answer follow: a line that leaves an event of a piece of such a mesh toward its back side has no passage weight and no collision row (a connection's segment, `transmit`, and a gather's `medium_row` are given no start event and are not cut by the solids: not done). The line's weight that arrives at a patch at the end of the gap is the line's own weight `w`: the passed part `w e^{-sigma_t L}` and the flights from the boxes it crosses, booked as the arrival along the line's direction at the surface (and, reversed, at the state that began the gap) with the sum over the boxes of the pairs' own weights above (a box to the end `w (e^{-sigma_t (L - t2)} - e^{-sigma_t (L - t1)})`; the start to a box, reversed, `w (e^{-sigma_t t1} - e^{-sigma_t t2})`), which add to `w (1 - e^{-sigma_t L})` where the boxes tile the gap (every point of the free space has a box). The albedo is not in it: the weight is the pair's measure, the tables' geometry; what a collision scatters is the box's `B = varpi p`, applied once to the light the box holds, so an arrival at a surface from a box is the box's flight with the weight of the pair and the surface's response averages over it as over any arrival (from the inside, `B_z`). A line that ends inside opaque matter (a closed mesh clipped by a face) or meets no face (by rounding; a convex region has none) books the rest of its weight apart: the first is named (`Tau::matter_ends`, `matter_weight`: the gaps before it were booked as they were met and the matter is no state), the second goes to the sink. A surface inside the medium is a patch as before; the gap on each side of it has its own attenuation. The response of a box is `B = varpi p`, the phase function averaged over its squares (a density, no branch; `B = varpi` for one state); the medium's branch is the PASSAGE, the block from in-entries to out-entries `E_x` with its attenuation. The boxes are private unknowns beside the patches. The answer to a line in the medium is as 9.5 says when the walk uses the rows (`Line::rows` true: the look-up read's camera line, the lamp end's regular lines and the map made from them, the relation's lines): its collided part is a ROW with no draw and no walk, written on the leaving unknowns of the boxes it crosses, `varpi (e^{-sigma_t t1} - e^{-sigma_t t2})` on box `b` (times, for squares, the share of `p` into each square; for radiance the row on `arrival_field` as below), and the line goes on with the weight `e^{-sigma_t L}`: a pass with that weight, an emission's radiance and an event's value times it, the surface's row `e^{-sigma_t L}` times its weight, the event's lines carrying it in the handle's `carried`. For a walk by lines alone (`Line::rows` false, 5.1: the particle tally, the share at rays, the read by lines) the cell gives by lines what the row would have said: the line flies the free distance of its own key (the keyed uniform of the line's key with its start and direction, the free flight of `material/medium.hpp` with density `sigma_t e^{-sigma_t t}`); where that flight ends before the line's first meeting (a surface, the face it leaves by) the answer is an EVENT at the collision, its handle (`collision` set) holding the point and the direction of the line, with no ray line, and `line(handle, n, u)` its row drawn as one line: from the collision, the direction drawn by the phase function with `u`, the weight the albedo, the density the phase function's. A line that meets its surface or leaves first goes on with the weight it had (its weight in expectation is the complement of the collided part, `e^{-sigma_t L}`, as in (VOL)); a line that starts at a collision is answered as one that starts inside the region. The kernel of a collision is the phase function times the albedo toward the connection's direction, its density the phase function's, so the particle tally and a read with the field share at rays follow the medium by lines and a connection from a collision sees the transmittance of its segment. A lobe sharper than a direction square is not given as a ray line by the kind (the rows take it at the square's resolution; its error is the class of the squares). The answer to a line that carries RADIANCE: the passage as a line with its weight, and a row holding, for every box crossed, `(e^{-sigma_t t1} - e^{-sigma_t t2}) varpi 4 pi p` toward the line, on the box's arriving states, through the convex combination over neighbouring boxes (discs of the boxes that overlap). The box's `arrival_field` is the mean radiance arriving, flux over the measure of collisions in the box; for a box of one state it holds also every row laid on it over `varpi`, over the same measure (as a uniform side's). The connection's transmittance (`transmit`) is `e^{-sigma_t}` times the length of the segment inside the region. The triangle cell the medium is added to is made WITHOUT the medium (the surfaces only: no flight is drawn), and a region with a medium is no longer a cell a line crosses unchanged (PASSES_UNCHANGED is not set).

**H. Second order (formulation 9.2, the first-moment form).** The kind of 5.5 A to G holds each patch's leaving light and each in-entry's field as ONE number: the error of that is first order and sits where the response varies on the element's own scale (corners, edges, contacts). Three parts make it second order; `FormulaCounts::order` is their switch (0: none, the first-order kind, kept to compare; the programs' key `order=`, default 2, is also the frame's count of corrections); `FormulaCounts::direction_tent` (key `tent=0`) turns the tent in direction off to compare.
- *The tables are made by two-ended lines and handed out as a reciprocal sub-measure of the exact measures* (`formula_tau.cpp`, `compute_tau`). THE ELEMENTS and their EXACT MEASURES `e_a`: an in-entry's measure; `pi` times a uniform side's AREA (also under `deposit=weights`: the lines land on the patch's indicator function, and the weights' measure `Patch::measure` is not a target they can meet, so it is used only for the emitters' flux and the arrival's division), a square's share of it for a side of squares; a box's collisions. THE LINES (the TWO-ENDED quadrature): every element has lines of its own. An in-entry's are its regular lattice (`l_p x l_p` positions of its piece, `l_d x l_d` directions in its square); a state with a surface of its own (not a box, not a surface lying in a face, whose entries' lines are its lines) makes `l_p^2` points of its support (the fragment the point `(j + 1/2) / l_p^2` of the cumulative area falls in, its centroid) and `l_d x l_d` directions in each square of the state (a uniform side's state holds all `K x K`, a side of squares' its own), the state's exact measure shared over them; a direction below the plane of the fragment it starts on is a direction the surface does not hold and its share of the measure is the geometric sink's. A family of lines has a DENSITY `q_x = n_x / e_x` (lines per unit of measure). A line walks the whole cell and books every gap between two elements as a segment (the weight is the same at both ends, so the pair table `G` is symmetric; a medium's boxes are crossed in closed form (VOL)). A gap may be found by the lines of the line's own family, by the family at the gap's start (when it is not the line's origin) and by that at its end (the reverse line): the balance heuristic gives a sample the weight `1 / (q_origin + q_start + q_end)`, so that a gap met by one line of a large family whose end is a tiny state of its own density `n / e` weighs at most `e / n` and never the large family's weight (before this, one line of weight 508 times its measure made a furnace of 206 in dining's `cell56`). THE CANDIDATE `J` is `G` (the two ends' sums of a pair taken as their mean, the sink's weights `sigma`) after at most `FormulaCounts::balance_sweeps` sweeps (key `bsweeps`, default in `formula_constants.hpp`) of the damped symmetric scaling written on the EDGE weights in the logarithm, in step: `u_a = (1/2) log(e_a / r_a)` with `r_a` the row with the sink, `log J_ab += u_a + u_b`, `log sigma_a += u_a`, the rows by a stable log-sum-exp (no end factor is accumulated: nothing can overflow). The sweeps stop at rows within `BALANCE_TOLERANCE`, when no factor moves by more than the solve's own stop (`settled`), or by the residual's decrease at the checkpoints 16, 32, 64, ... (`not decreasing`: not below the residual the sweeps began with; `flat`: the doubling of the sweeps lowered the loss of the kept candidates, the part of the measure the common sub-measure refuses, by less than `BALANCE_GAIN` of the measure), else at the limit; the five ends are counted per cell. At each checkpoint the loss of the common sub-measure below is computed per connected component of the support graph and the candidate of least loss is kept (the raw table among them). THE HAND-OUT from the kept candidate: `D_ab = e_a J_ab / r_a`, the sink `h_a = e_a sigma_a / r_a`, `H_ab = min(D_ab, D_ba)` and the quadrature LOSS `l_a = sum_b (D_ab - H_ab)` (the whole `e_a` for an element with a target and no line at all); the transfer is `P(b <- a) = H_ab / e_a`. `H` is the unique edge-by-edge largest table with `0 <= H = H^T <= D`: what is refused goes to the loss, never back to the source and never to another edge. So every source's transfers, sink and loss sum to 1; `e_a P(b <- a) = e_b P(a <- b)` (reciprocity in the exact measure the cell declares); and the UNIFORM FURNACE `F_b = (1 / e_b) sum_a e_a P(b <- a) = 1 - (h_b + l_b) / e_b <= 1`: no element sends more than it receives and a constant radiance never brightens, whatever the lines found. Where the exact balance holds `H` is the balanced table and `l = 0`. The sink and the loss are two books (the cell's ledger prints the loss as its own line, `QUADRATURE LOSS`; the back end's ledger counts the missing share of a column as absorbed). Whether a balance exists is not claimed from a residual that stops falling (a lamp's bipartite support converges like `1/k`: not converged, not infeasible); only a bipartite component (no sink, no odd cycle) whose two sides' targets differ is PROVEN to have none (any symmetric table has the same total on both sides; counted). THE FIRST MOMENTS follow the weights: the moment of an accepted pair is the raw moment times `H_ab / G_ab`, the refused part and the sink carry their own, and for every source the moments of all its destinations, the sink and the loss sum to zero (centred about the mean place of all of them); the conditional's denominator is `e_a`, the measure the cell declares and the correction's `nu_hat` are `e_a` (the correction's `nu / nu_hat` is 1). THE MATERIAL'S MATRIX `B` (a column per arriving state: the mean over its arrivals, by the lines' weights, of what the response carries to each leaving state; `B_x` the wide density part of the arrivals from the entries, `B_z` the whole response of those from inside, each over its own accumulated denominator) is built from the BOUNDED response above, so that every single arrival's response is passive and every column is at most 1 by the weighted mean of non-negative terms, whatever the arrivals, their directions and the squares; no column is cut afterwards. The cell hands over the entry's MIXED share (the wide share `B_x S_x`, the largest channel, by in-entry: `Tau::in_mixed`, printed as the largest under `breport` and in the ledger) for the relation's `kept` to be added to. THE KIND'S OWN TESTS at the end of the build (the cell throws with its name and the element; one of them draws a share of the arrivals again with the complement of the law's lattice shift: an arrival whose response is represented whole, no draw dropped, no budget without a draw, no line on no state, stores the same total of branches and budgets whatever the shift): every number finite and non-negative; transfers, sink and loss sum to 1 (recomputed from the stored coefficients) within the rounding of the sum; every reversed pair reciprocal in the exact measure; the furnace in `[0, 1]` and equal to `1 - sink - loss`; per arrival, branches plus budgets at most 1 and non-negative per channel and represented + loss + dropped = branches + budgets; the columns of `B` at most 1 per channel and what a source sends (exits and `B S`) at most 1; each throws, none clips. THE NUMBERS (`formula_constants.hpp`): the sweeps' default, `BALANCE_TOLERANCE`, `BALANCE_FIRST_CHECK`, `BALANCE_GAIN` and the tests' tolerance (units of the last place per term), one sentence each. THE MEASUREMENT (key `breport`) prints for each cell and by class of element (in-entries, surface states, boxes), no element left out: the row sum over the measure, with the largest element's measure, segments and largest single line over its measure, the geometric furnace, the two directions' gap `|D_ab - D_ba| / (D_ab + D_ba)` and the refused part. A direction below the mean plane of a curved patch (the squares are the hemisphere of the patch's mean frame, a fragment is tilted from it) is given to the square at the hemisphere's edge nearest to it, its tangential direction kept (the surface does send light there; before this such lines were the material's loss, 3 % of a bench's arrival weight); the elements that receive nothing (furnace 0) are the elements whose every line ends in the geometric sink (a side that sees only the back of a one-sided surface), counted and told apart from loss under `breport`. A fragment of a face-lying surface that is a sliver of its triangle (below `owned_sliver`, the rounding of a clip) is no fragment and its patch is no state (`dropped_slivers`): no light can reach or leave a state of no measure. A first version of the tables in the basis of the read (the nodal weights `phi_r` at both ends of a line) was measured and REMOVED: on a flat wall the lines do not meet the wall on a lattice of the wall and a smooth bump is sampled by them with an error where a patch-aligned count was exact.
- *Sharing between cells of one geometry* (`formula_patches.{hpp,cpp}`: `PatchShape`). What the cell's GEOMETRY alone decides is made once and shared by every cell whose geometry is the same: the lattice planes, the fragments, the partition of the fragments into patches and connected surfaces with their supports and lookups, and the medium's boxes with their free-space volumes. Two cells have the same geometry when the integers of their faces, entry pieces (and the entry pieces' neighbours) and pieces (the face each lies in, one or two sided, which pieces are one material, which belong to one mesh, which meshes are opaque matter) are equal and their numbers (the faces' origins and axes, their polygons, the pieces' corners and frames, the entry pieces' polygons) are equal up to the rounding allowance of the builder's key (`field_key_same`, build_field.hpp); a material is in the key only as the pattern of equal ones, so that two balls of two materials share when their pieces are cut alike. What a material decides is each cell's own: its patches' material, albedo (the area mean of the base colour at the fragments' centroids, a texture read where the cell stands), emission and whether the response is uniform in direction, and a box's measure and response; the supports `fix_support` fixes are the cell's own too. A scene of five equal balls makes the patches once.
- *A surface patch is read by itself* (`PatchSet::reconstruction_nodes`, `arrival_slopes`, `stencil_slope`). The read value at a point of a surface patch is `u(x) = S + g . (x - c)`: its own solved mean `S`, and its own slope `g` about its AREA centroid `c` (the fragments' area-weighted centroid), so that the mean of the read over the patch IS `S` (conservation per patch: no light moves from one patch to another by the read; the blend of the neighbours' means that stood here did not have that property, its mean over a patch was not the patch's value, .76 to 1.58 patch by patch). A medium box keeps its blend. `g` is the least-squares slope over the patch's stencil (`Patch::neighbours`: the patches joined to it by OPEN surface within the reach: the shortest path over open surface between the centroids, straight where it is open and around the corners of the covered parts where it is not; an opening within the reach keeps the connection, a wall beyond it cuts it; the neighbour of a neighbour is tested the same way), CONSTRAINED, not scaled: per colour channel the minimiser of the same least-squares residual subject to (C1) the patch's own piece at each neighbour's centroid within the range of the stencil's means (the patch included) and (C2) no negative value at any vertex of the patch's fragments. It is the projection of the fit onto the admissible convex polygon in the metric of the fit: continuous in the data, equal to the fit wherever the fit is admissible, so an affine field that is not negative on the patch is reproduced exactly wherever the stencil has full rank in the plane (also at the rim, where the stencil is one-sided), and a neighbour across the gradient whose mean equals the patch's does not collapse the slope. (C2) binds only on the vertices of the CONVEX HULL, in the patch's plane, of its fragments' vertices (the constraint is linear in the vertex; the hull is made once with the patch: tens of vertices for a tessellated floor of thousands). It is found exactly by CUTTING PLANES: the working set of constraints starts empty; the nearest point to the fit over the working set is the best, over the subsets of at most two of its members, of the feasible points of the intersection of their lines (the point of a line nearest to the fit in the metric, or the corner of two); then the most violated constraint of the whole set (one scan, beyond the rounding) joins the working set, until none is violated: a member of the working set holds by construction, so every pass adds a new constraint and the last point, feasible for the whole set and optimal over a subset of it, is the minimiser (the constraints are a few tens: a pass is one scan of them); the feasibility tolerance is the rounding of the evaluation, 4 eps times the magnitudes of its terms (no empirical threshold); a stencil on one line (rank 1) gives the slope along it, clamped to its interval, and none across it. The identities are a property program, `patch_reconstruction` (`apps/frontend/formula/properties/`, double precision): conservation over every patch of a built-in scene, a constant and an affine field by class of stencil (two-sided, one-sided, rank-deficient), the three counter-examples of a limiter (the unit square with means 1, 5, 1; a neighbour across the gradient; two one-sided stencils with the continuity sweep) and random affine data with the vertex order reversed. The reach of a patch's own stencil is its OWN size in each of its two axes (a strip 0.04 x 0.14 had a disc 2.7 times its width and reached rows it does not touch); the support never crosses a part's border or a contact line. The product `slopes` is the slope by arriving state `a` and surface axis `k` at `2 a + k` (irradiance per length along the patch's `t1`, `t2`; 0 for a side of squares or a box); a RADIANCE row at a point holds, beside `phi_r (rho / pi)` on `arrival_field`, `phi_r (x - c_r)_k (rho / pi)` on `slopes`, so the read needs no change. A LIGHT line that meets a uniform side writes its density part's row on the leaving unknowns of the patches (below). The deposit is in the TABLES' BASIS: the geometric tables are made with the patches' INDICATOR functions and balanced to the patches' AREAS, so the unknown of a patch is its MEAN (its measure, `Patch::measure`, is its area) and a line's light belongs to the patch it covers; a second basis (the reconstruction's weights as the functions of the unknowns) would ask the geometric coupling, the material's matrix, the balance, the moments and the sources all to be remade in it. One setting, `FormulaCounts::deposit` (the programs' key `deposit=`): HIT, the whole light to the patch hit; FOOTPRINT (the default), a line that has a BEAM (`Line::beam_u`, `beam_v`, with `beam_growth_u`, `beam_growth_v`: the parallelogram, perpendicular to the direction and centred on the line, of the cross-section the line stands for at its start, its edges changing per unit length) is split among the patches of the same connected surface, side and material (the support of the light rows: within one part of a face) by the OVERLAP AREA of its footprint (the beam at the hit distance, clipped against the fragments of each patch that face the line, projected along the line onto the plane perpendicular to it) with each patch; the part that falls on no such patch stays with the hit patch, the overlaps never exceed the beam (folds of a curved surface are scaled to it), and a patch the beam does not overlap gets nothing; a line with no beam is HIT. This is the consistent form of what the weights were for (a lattice of lines against the patches' lattice beats into a grid if every line is a point): the measure stays the area. WEIGHTS keeps the reconstruction's weights `phi_r` and, as the measure, their integral `m_r` (a lattice of `K x K` points of the area-preserving map on every fan triangle of every fragment; `Patch::measure` and `rho_basis`, the `phi`-weighted albedo, then differ from the area's): a SECOND basis, kept only as a comparison value; in it a uniform light gives a uniform field and the measures sum to the area, but the tables are not made in it. The read's reconstruction is what it is: a post-process of the patches' means, not the transpose of the deposit. The neighbours of a surface lying in a face are the pieces of ONE part of the face (the assembly's neighbours: never across a part's boundary): the part of a face that touches another cell's solid is not lit like the exposed part, and joining them blended a dark neighbour into the wall's corner (the scallops).
- *The first-moment correction* (`formula_correction.{hpp,cpp}`, the frame's `correction.cpp`, `FrameCounts::order`). With the LIGHT expanded to first order in an element `E`, `u(x) = u_E + g_E . (x - x_E)`, the response's error for a target `t` is `c_t = (nu(E) / nu_hat(E)) M_tE . g_E`, `M_tE = sum of w (x - x_E)` over the lines of `E` that reach `t`: the response's first moment in the element, made by the SAME lines as the tables (`Column::arrive_mom`, `out_mom`, `sink_mom`): for a leaving state the slots of the product `neighbours` (five: a patch's two surface axes, the place of the line's end on the patch relative to its centroid; a medium box's three axes of the cell frame, the place of its collisions along the segment (exact for a segment from or to a surface, the middle of the chord between two boxes); and, for a state of a side or box of squares, the two axes of its direction square, the place of the line's direction in the square relative to the square's centre), four for an in-entry (two of position on its piece, two of direction in its square, in the square's coordinates), for `S_x`, `E_x` (four) and `S_z`, `E_z` (the slots). A box's state and a side of squares' state have slopes along all their axes (the box's in its three coordinates and, when its phase function is not isotropic, in its square's two, the stencils those of the product `neighbours`), limited as the patches' are; a state that holds the whole hemisphere or the whole sphere has no direction axes. The moments between two boxes of one segment are the means of the two factors of the pair's measure (it factorises, `sigma e^{sigma x} dx sigma e^{-sigma y} dy`): the source end at the near box's far side less the mean depth of a collision backwards from it, the destination end at the far box's near side plus the mean depth forwards, and for a box with itself the means `(x^2 / 2 - 1 + e^{-x} (1 + x)) / (x (x - 1 + e^{-x}))` of its chord `T` (`x = sigma_t T`; 2/3 for a thin box, 1/2 for a thick one) from each side; a surface lying in a face keeps its two axes. The direction axes of a side of squares are the squares of ITS OWN hemisphere: the neighbours of a square are the squares beside it in that frame and at the horizon the stencil is one-sided (a neighbouring patch's squares are in another frame, whose squares are not these directions, and beyond the horizon there is no light but the sink's), which is the derived form; a state that holds the whole hemisphere (a uniform side: its response, so its leaving light, is uniform in direction by definition) or the whole sphere has no direction axes. The position moments of an in-entry are in the face's own scaled coordinates (`s |eu|`, `t |ev|`: lengths along the face's two orthogonal axes), the same frame as the correction's widths and spacings. `x_E` is the mean place of ALL the element's lines, so the moments of all its destinations and the sink add to zero: the correction only moves light, and the largest deviation of the lines' mean place from the element's own exact mean place (the piece's area centroid, the centre of the square, the patch's centroid), over the element's width along the axis, is printed as the energy residual: the error of the lines' quadrature of the first moment, not a rounding (the sum of the centred moments is zero by construction). `g_E` is the slope of the solved density (flux over the element's true measure) along each axis: from the neighbours of an in-entry (the pieces of the same part by their centres, the squares of its piece by `1/K`) and of a patch state (the product `neighbours`), the central difference by the spacings, the one-sided difference where one neighbour is missing, LIMITED by the monotone limiter (`monotone_scale`, `core/slope_limit.hpp`: the linear light over the element, `sum_a |g_a| r_a` with the element's REACH `r_a` along each axis, the distance from its place (the area centroid, the square's centre) to the FARTHER side, the same reach as the arrival slopes', stays within the range of the values of the element and of the neighbours its slopes are taken from; ONE scale for the three channels, the smallest; a jump of the light has no slope), a patch's two surface slopes being the least-squares fit over its neighbours (`PatchSet::slope_fit`: a diagonal neighbour is counted by its own offset in both axes, not put on the axis it lies nearest, as the pair stencil of the product `neighbours` does for the read). The cell gives the correction as the named products `correction_private` (by leaving unknown: `B_x` applied to the in-entries' arrival correction and `B_z` to the patches') and `correction_out` (by out-entry: the `c` of `E_x` and `E_z`), and holds the arrivals' correction in `arrival_field`. The frame (6) solves again with them as sources. A corner INSIDE one cell is first order without this term; a cell whose every in-entry sends its light to one patch has no moments (the corners of `room`, where each slab holds one wall and the room's air is the empty space's table, are the empty space's).

**I. The response split by scale (formulation 9.1).** `split_law` classes a line of the law as a BRANCH only where two numbers give it one direction (an exact delta); the density lines (every other) are now classed again, by their lobe against what the field holds. `narrow_lines` (`formula_law.cpp`): for a density line, `Omega` is the reciprocal of the MEAN of its density (the `LineDraw::density` of the law's own draws) over the regular `l_u x l_u` lattice of its numbers (the draws are distributed by the density, so the mean density is the integral of its square: the solid angle its mass spreads over, to which every draw contributes and no peak between two lattice points is missed), and the line is NARROW when its PROJECTED solid angle `Omega c` is below the square's own measure `pi / K^2` (`c` the density-weighted mean of the MAGNITUDE of the cosine of the draws' directions with the patch's normal: a square away from the normal covers more solid angle for the same projected measure, so the comparison is of projected measures; a lobe that leaves to the other side of the surface, a transmission, is projected on the same normal: with the sign its cosine was 0 and the lobe wide, unless the law's branch, keyed by the event's piece, put a reflected draw in the lattice and made it narrow, so that one law and one direction were narrow on one triangle of a quad and wide on the other, and two mirror faces gave tables that were not mirror images), else WIDE. No length and no tuned number enter: the diffuse (cosine) line has `Omega` = 3.24 (the hemisphere's), a metal of roughness .16 .11 .045 .025 .012 (alpha = roughness squared, GGX) has `Omega` many orders below `pi / 16` = 0.196 at `K` = 4 (about 1e-2 down to 1e-7 by the peak): all five narrow, none wide. The WIDE part is the field's as before, but read and written through the BILINEAR TENT over the four nearest squares' centres of the same side (`PatchSet::tent`: linear in direction, a missing centre at the edge of the hemisphere's square gives its weight to the one beside it; non-negative, summing to one): a radiance row at an event puts each lattice draw's weight on the tent's states of the arrival, a light line writes its density row on the tent's states of the leaving unknowns (the transpose: the same weights). The NARROW part goes by LINES: the answer's `a.lines` is the branches and, after them, the `l_u x l_u` draws of each narrow line (`Handle::narrow` the bits, `Handle::shift` the lattice's shift from the answer's own line key, so that neighbouring pixels do not share one set of directions: grain, not copies; each line has `1 / l_u^2` of the lobe's weight and meets the emitters as EMIT and reads the field at its next event); `line(handle, a.lines, u)` then draws the WIDE density only (the one line the rows stand for in a walk by lines alone). The lamp is counted once, and every lobe of the law is in exactly one of two places: the NARROW lobes are public slots (`line_kernel`: `l_u^2` slots a lobe, each with its share `1 / l_u^2`), and the WIDE ones, with the field-law line, are the cell's `kernel` (the contract's own sentence: what has no line is in the kernel). The triangle kind's `kernel` is the diffuse term alone (the line `n` of the law: its lobes were always its own ray lines there), so the formula kind's `kernel` at an event with the field form is the base's term plus the law's own response (`LobeKernelFn`, the function `line_kernel` uses) of every WIDE lobe, `kernel + sum of the slots / carried` being the law's whole continuous response toward the direction, a lobe in the slots or in the kernel by the one bit `Handle::narrow` and never both or neither (a lobe exactly at the limit `Omega c = pi / K^2` is wide, the comparison being strict). The line `n` is not drawn where its budget is 0 in every channel while another wide lobe is there (a frosted dielectric's, a pure metal's): it would take its draws at weight 0 and its cosine density is not the base's kernel's there. `kernel.density` is the density with which the field-law line draws the direction: the mean over the drawn wide lobes of their own densities (the line draws one of them by 1 / nd, then its law), and the line's draw carries that density and the weight `carried x kernel.value / density` (one-sample mixture, the same expectation as nd times the chosen lobe's own weight), so that `weight x density` is the kernel's value; a sample the law failed to make (density 0) stays a draw of weight 0. `RayPart::density` is `carried x kernel.value`, known where every wide lobe answers `LobeKernelFn`. With the line `n` alone wide (a Lambert, a mirror, a glass, a surface whose lobes are all narrow) every one of these is what it was, bit for bit; a handle with no field form and a medium's collision keep the base's kernel. The connection therefore never adds the narrow part, and no longer misses the wide one. The tables: B_x (light from the in-entries) holds the wide density only, since the relation's lines carry the narrow part and the branches; B_z (light that starts inside the cell, which no line starts) holds the whole response. The mass of the response by part (branches, wide density, narrow density; arrival-weighted) is printed by `solve_truth` (`formula response`): the three add to the law's mass. A lobe whose lattice directions coincide is a branch already. The cost: a camera event on a narrow side is `l_u^2` more lines; the reader follows the whole lattice the first time a chain meets one and ONE drawn line of it afterwards (`Handle::lattice`, 5.1), and a walk by lines alone draws one. The classification and the response come from the same draws (`respond_by_scale`: no draw twice). The tent is an argument (`FormulaCounts::direction_tent`, key `tent=0`: one square a direction, to compare). *The wide share of a narrow lobe* (considered, not built): a lobe narrower than a square still has a tail that a square holds. For GGX the share of the mass beyond the reflected direction's half angle `2 theta_h` is `alpha^2 / (alpha^2 + tan^2 theta_h)`; with the half width of a square, about 18 degrees (`theta_h` = 9 degrees), it is 2.6 percent for roughness .16, 0.6 percent for .11 and under 1e-4 for the others: the field could hold that share and the lines the core, but the share is too small to take noise from a lobe's lattice (the lattice's grain of the roughest ball fell by 12 percent, not by a third, when `l_u` went from 4 to 6, and not at all on the smoother balls: their grain is the reflected scene's, not the lobe's), so the split stays whole by lines. `l_u` 4 to 6 costs 2.25 times the lines an event and, with the response's draws, 1.4 times the frame.

**J. Field in, rays out: the leaving lines of a private unknown (`formula_leaving.{hpp,cpp}`, `RayPart::leaving`).** A cell's exit is field and rays at once; the kind's tables send a patch's leaving light out only projected on the out-entries, so the cell gives, for every leaving state of its private set (a patch side's, a medium box's), the lines of the state's OWN measure: the i-th of n is the i-th place of a rank-one lattice rule over the state's support and its direction law: the stratum i of n of the support's area (shifted by `u.x`), a second coordinate and a direction from the golden-ratio and plastic-number sequences of i (shifted by `u.x` and `u.y`), so that for ANY n all n lines have the weight `1 / n` and none repeats a stratum. The places are the state's support: the patch's fragments by area (each fanned into triangles; the stratum picks the fragment and the triangle), a box's regular sample (the lattice its volume was counted on). The directions are the state's law: a uniform side, the cosine-weighted hemisphere about the fragment's own side, whole (all `K x K` squares); a side of squares, its own direction square of the patch's frame; a box, the sphere (isotropic) or its own square of the two hemispheres. The weights add to what one unit of the state sends out, 1 a channel (arriving states, out-entries and sink together, the column of the tables); the one exception is a line of a side of squares whose direction lies below the plane of the fragment it starts on (weight 0: the tables never send light there, so a state's weights add to the share of its square above the fragment). The handle is the cell's own, made from the PIECE and never by a probe that can fail: for a surface lying in a face the base cell's answer to a line entering by that face at the place (the piece's event at distance 0), so that `answer` takes the leaving line from that event and, the direction looking out of the cell, the cell leaves AT ONCE through the piece's own face (an exit, weight 1 / n, not an event inside); for any other patch the cell's answer to a probe from the side along the minus normal, tried at the place with the piece's own reach (a quarter of the piece's width, never the fragment's: a fragment of area 1e-34 has no usable reach), at a hundredth of it, at the piece's centroid, and from the piece's front at its centroid (a leaving line's handle does not name the side); for a box the collision at the place. EVERY draw carries a handle the base cell can answer, a draw of weight 0 included (a collision handle, which the cell answers as a line from a point inside): the relation asks every draw's answer whatever its weight. A line with no event at any try (a hole of a partly covered surface) has weight 0.

**G. Legality.** `legal()` holds a part made by a quadrature to its declared measure (5.1) and prints the difference of `nu_hat` from the entries' own measure as a size, and `both_parts` for a part with private unknowns prints the difference of the light that crosses untouched as a size with its class ((REL) of 6.3) and does not decide.

## 6. The solve (CARRY)

**The frame (module `backend/frame`, above the stages).** The back end's solve has three places and no
fourth: ONCE BEFORE THE LOOP, THE LOOP, ONCE AFTER THE LOOP. Inside the loop only matrices act (the
cells' blocks, the hand-over `H`, the empty space's table), so nothing else runs there; every other
operation of the back end is a **stage**: a name, when it runs (before or after the loop), the named
products it needs, the named products it makes, and its run. The standard stages are the lamp end
(before: makes `S`, `laid_in` and its ledger; 6.5, 6.6), the differences of 6.2 (after) and,
optionally, the particle tally of section 8 (after, a truth); the cells' own BEFORE_SOLVE and
AFTER_SOLVE callbacks (5.1) run in the same two places, inside the call of the loop. The products are
one registry (a name, a typed value): the frame puts in `cells`, `scene`, `operators`, `carrier` and,
after the loop, `solution`; a stage that needs a product nobody makes, two makers of one name, a stage
that makes what the frame makes, a stage before the loop that needs the solution, and stages that need
each other are refused by name before anything runs, and the stages run in an order their needs
give. The one entry takes unified cells and the counts and does assemble, bind (`prepare_operators`;
a cell that gives the field part only gets the framework's table ray part), the carrier, the stages
before the loop (one of them makes the entry relation of 6.7 when cells are chosen), the loop
(6.1, 6.4, 6.7), the stages after it, and returns the registry and each stage's
cost; the read (7, 7.1) stays its own call on that result, so that several cameras and several `e`
read one solve. The cost table is by stage, in counts with the time beside, and when a read's stats are given, the read's row.

**The correction (module `backend/frame`, `correction.cpp`, after the loop).** A cell may give, as products of its AFTER_SOLVE callback, `correction_private` (by unknown of its first private set) and `correction_out` (by out-entry, the cell's own numbering). With `FrameCounts::order` > 0 the frame, after the first solve, adds them to the sources `S` of the ORIGINAL right-hand side, solves again with the same options and the same entry relation, and repeats `order` times (the cells' callbacks run at each solve, so the last solve's products are made from the corrected light): the fixed point of `u = T u + S + c(u)`, the second-order one. The solve is not changed; the stage's row of the cost table (`correction`) has the solves it added (`order` of them, their rounds) and the values it laid; a run in which no cell gives a correction adds none. The text of the correction is 5.5 H.

**The cost table's classes.** Cost is the count of computation; every stage is a row (assembly, builder, channels, lamp end, the entry relation `kept relation`, loop, differences, the read when given) and nothing a stage computes stands only in its note. LINES are walked through cells and their SEGMENTS are the cells' answers to them; of the segments the EVENTS (an answer at the cell's content, which gives lines) and the lines DRAWN at events are their own columns. GEOMETRIC operations that are not lines are one class counted by named unit: the interface's face pairs, subtractions and grid cells, the hand-over's directions looked up (an `m x m` lattice a square of both sides of a shared part), the table's directions landed, receiving faces examined, receivers clipped, fragment splits, receiving pieces intersected and sub-directions looked up, the channels' piece-face pairs, cone tests and blocker tests, the faces the lines' steps tested, a pencil's raster. Every count is an integer (`OpCount`, 64 bits). MULTIPLY-ADDS (a channel) are by matrix: in the loop, a round's of the cells' blocks, `G`, the transport (hand-over and table) and the unknowns times the applications, the coarse correction times the corrections, and once the right-hand side, the in-field after the loop, `G` on the private unknowns (the landed flux, a callback's, its own line of the loop's matrices), the ledger's application of the blocks, the coarse rows `R T` and the factorisation of `A_c` (`n_c^3 / 3`); after the loop the differences' reads of the KEPT values, the transport and the first differences. STORED values are by what holds them, each counted by the stage that makes it (the loop holds only the coarse level and the solution). The last row is the frame's totals by class (the geometric sum with its units listed). A cell that expresses its part says what making it cost in the part's `made` (the lines it carried, their segments, its other operations and the values it stored, each by a name that says its unit); the builder row adds them to the framework's builder's (the sum of the cells' lines and segments, their operations as geometric units, their stored values by name). The formula kind says: its regular lines and the segments of their gaps, `formula: lines' crossings of the content`, `formula: law lines drawn` (the calls of the triangle kind's `line` for the law at the crossings), `formula: B values formed`, and as stored values `formula: arrival tables S_x, S_z` (the tables the products after the solve need; its blocks are in the cells' blocks).

**Four observations of one solution (READ2).** The lookup reader selects an observation, not a
new transport or a different solution: `reader=flight` (default), `hybrid`, `ray`, `field`. The gather
is a rule *within* a reader, not a fifth representation. Explicit legacy readers and gather recipes
keep their old meanings. Below, `x` is the point of a camera event and `n` a spatial node.

**Ray.** The one-push split rule: at the event connect to the lamps and send `g x g` continuations
(one connection a source, one lobe, shell inverse bound two, no projected leaves); a continuation
reads the solved row at the next broad event.

**Field.** The unexpanded event row including its emission; the discrete continuations are kept.
On eligible surfaces the row is replaced by the reconstruction `S(F)` below; `spatial=0` gives the raw row.

**The reconstruction S.** It lives on a cell's own surface pieces, so it does not depend on the camera.
A piece gives a cubature: points with an area and the solved irradiance. The base pitch of the nodes is
`sqrt(sum a^2 / sum a)` over the areas of the pieces; nodes are refined where the light is concentrated
and beside joins. Along one axis, at offset d from the nearest node, the three quadratic B-spline weights
are `(1/2-d)^2/2, 3/4-d^2, (1/2+d)^2/2`. A node carries a value and a slope, the slope limited for each
channel so that the reconstruction stays nonnegative, and the total flux of the pieces is preserved. The
albedo is applied once, at the camera's own event. Finite pieces and the pitch are its approximations.

**Hybrid.** On a certified receiver (a connectable kernel, an outgoing line law, a public diffuse point)
take the field `F`, the direct connection `D`, and one full continuation `V`, of which `Vbar` is the part
within the field's scale. With one weight a group of receivers,

    L = (1 - alpha) F + alpha [ D + S(Vbar) + (V - Vbar) ],
    alpha = min(1, sum m |D|^2 / sum m |F - D|^2),

`m` the differential area of a sample. The weights mix two estimates of the same light; they are not
physical fractions. Elsewhere Hybrid is the ray rule.

**Flight (First-Flight Read).** Split the light that arrives at `x` by its history since emission, and
add three disjoint shares at the same event:

    L(x) = D(x) + C(x) + T(x).

- `D`, the first flight: light that has not scattered or turned. It is connected at `x`. An unchanged pass
  through a cell is not a scattering event. External incidence (a sky) belongs to it.
- `T`, the turned light: light whose only events are narrow (mirror, glass, a narrow lobe). `g x g`
  continuations from `x` collect emission after a turn and nothing else: emission met without a turn is in
  `D`, and a broad event ends the line because its light is in `C`.
- `C`, the complement: the stored total of a piece, less its first-flight deposit, less its turned deposit.
  Both deposits are propagated once a frame with the solved operators and tagged relation, onto the same
  pieces as the total, so the discretisation of a shadow's edge leaves with them. The difference is
  reconstructed by `S` and the material is applied once.

A receiver whose response depends on direction keeps its complement on direction nodes (three on a plane,
four on a curved surface), before or after the material, made once a solution and shared by the pixels.
Where the cell declares that nothing inside is narrow and the turned deposit is exactly zero, `T` is zero
and no continuation is sent; `g` and `reps` then change only what is sampled in `D`. A receiver without
the partition uses the ray rule at that event; both can stand in one picture.

**Calibration of the complement by the lines.** At an eligible receiver, seen by the camera directly, one
continuation of the existing lattice (the first stratum, with weight `g^2`) also reads the broad row at its
next event: `V_i`, a second estimate of `F_i = C(x_i)`. Nodes are keyed by cell and chart with trilinear
weights `b_n` at the pitch of the cell's face grid. With `a_i = m_i b_n(x_i)` and `d_i = V_i - F_i`,

    P = | sum a_i d_i |^2,   Q = sum |a_i d_i|^2,
    t = 1 - Q/P if P > Q and there is more than one sample, otherwise 0,
    c_n = t sum a_i d_i / sum a_i F_i     (a channel),
    C'(x) = C(x) (1 + sum_n b_n(x) c_n).

Independent scatter makes the expectations of P and Q equal; a common offset grows P with the square of the
number of samples. `D` and `T` are not touched. Each repetition is calibrated by itself before averaging. The
node-scale mean moves towards the answer of one more expansion, and the shape within a node stays the
field's. The work is one row read a receiver and the node sums; no line is added.

**Construction geometry.** `BOLT_RASTER_CONSTRUCTION` is a CMake option, off by default.
Off uses scalar first-face searches, one entry walk per position and independent lamp entry queries.
On enables the direction tiles, parallel or paired entry layers and lamp-centre reuse below. The
quadrature, solver, camera raster, light map selection and gather are independent of this option.
Unsupported bundles still use scalar walks. Both builds use the same cell and solution contracts.

**Direction tiles for table decisions.** Keep the adaptive directions and their order. For each sending
piece and direction square, partition actual directions by sign and magnitude of their components. On first
use of a tile, conservatively project candidate region boxes into it. A finer direction raster stores
a face only if the entire direction bin enters it before every competing region. Bound each plane's
directional dot product at the component extrema. For an entering plane the farthest possible entry
must precede the earliest exit, and its nearest possible depth must exceed the other entering planes'
upper bounds. Use strictly separated depths across regions too. Keep the exact padded box test on the
winning region. An empty bin needs no search. Ambiguous bins (including near-parallel planes) retain
the original ordered search. Reuse a previous point answer only for an identical direction in the same
tile. `TABLE_DECISIONS` counts requests, sending pieces, coarse projections, retained candidates, exact
reuses, fine bin builds and their plane bounds, direct answers, and their individual box checks. Only
remaining searches visit `first_face`. The bin width affects certification rates, not quadrature.

**Reuse and region coverage.** `GEOMETRY_REUSE` counts lamp centre entries retained from a previous
probe rather than computed again. `REGION_RASTER` counts tile setups,
plane bounds, covered positions, reconstructed entries and fallbacks. `entry_plane` counts full local
slab queries as traces and individual plane evaluations as tests, including isolated known-plane
reconstructions. Do not add the reconstructions to these tests a second time. These local computations
are separate from searching the carrier's region tree.

**Camera entry.** A crossing selects the cell and entering face. Both map realisations reconstruct the
entry from the original camera line and the selected face plane, in the cell's coordinates. Do not use
an interpolated distance or a distance accumulated along the preceding cells to seed a continuation.
If the face does not give a finite, forward entry inside its closed polygon, or it lies beyond the
mapped surface by more than `edge_depth_tolerance` of the larger depth, resume from the origin. A known-plane evaluation is
one plane test, not a region search.

**Visibility hints.** Only the first entry of a camera meeting, lamp centre or layered gather fragment may carry
its cell's opaque visibility key as a hint. A cell may ignore it. A triangle region that recognises the
key retests the proposed interior piece on the unmodified local line, after checking the entry face.
A hit strictly inside the segment gives an upper bound, not an answer. Keep a guard band of
`piece_tree_pad` of the larger of the proposed depth and the origin magnitude on speculative box
culls: the padding of a tiny distant leaf may round away even when a depth tie remains possible.
Use the unexpanded depth at the leaf. Traverse in the original order and keep the usual tie
rule. If no leaf confirms a hit within the bound, search the original segment without the hint. Holes
resume without it. Only the final answer writes a row. `HIT_HINTS` lists primitive probes (already in
`cell_nearest.tests`), valid bounds, winning proposals and restarts. No probe replaces a traversal.

**Parallel entry raster.** For a fixed entry face and direction, project the interior triangles
onto the face's actual position samples. Factor the two barycentric tests and the depth test
into setup per triangle and evaluation at the sample. Keep the same order of arithmetic as the
line predicate, the strict exit bound and every positive crossing sorted by depth and member.
For each proposed fragment, also test its triangle's padded leaf box against the original interval.
Ancestor boxes enclose that box; the leaf test preserves the scalar predicate even for a rounded
edge hit rejected by the slab test. Count these checks separately as `ENTRY_LAYERS.leaf_tests`.
Report allocated capacities for the entry buffers (offsets, view headers, samples and hit vectors)
as a maximum per projected cell, not as a process-wide memory peak.
A raster can process samples in blocks, without snapping a position to a different lattice.
The receiving code still consumes rows in the original entry order. Use this direct scan when
there are enough samples to share setup and the triangle count is small; keep the tree for
sparse bundles or expensive overdraw. Count actual projected views, triangle setups, coverage
predicates, stored layers and peak layers per position separately from `cell_all` and `cell_pair`.

**Paired entry layers.** With one direction per direction square, two positions of the same
entry have parallel segments. For a two-position entry, visit the triangle tree once, propagating a
mask of the positions covered by each node's box. Retain the individual exit bounds, intersection
predicates and sorted layers. Consume both lists in the original order. Other entries and departures
use the scalar path. `cell_pair` counts nonempty shared traversals, nodes popped and actual triangle
tests; `LAYER_COUNTS` gives the positions, individual box tests and returned intersections in those
traversals. Count each shared traversal once, not once per position. For comparison with `cell_all`,
use scalar nodes plus individual box tests for the number of box predicates. This is sharing a tree
walk, not replacing it with a triangle raster.

**Common-origin field-law directions.** A set of outgoing lattice samples is not yet a set of
region requests: every child must first ask the departing cell and resolve its shared face. A
projection over the lattice is admissible only for a request that subsequently enters empty space
with the same origin, direction and excluded cell. Retain the actual step key for equal distances.
The angular pilot and final reductions and conditional samples must keep their original order.
Other origins, turns, or subsequent crossings use the general carrier.

For a compact set of regions, scan leaves in the original right-first order. A leaf's padded box
is contained in all of its ancestors, so its own interval test against the current nearest depth
suffices. Project each region onto the surviving directions of the event, one plane at a time:
the signed distance numerator is shared by the entire bundle. Keep a last entering plane and a
first exit depth per sample, and resolve a region's coverage before updating the depth buffer.
This is a sparse directional raster, not a change to the lattice or a replacement for a cell answer.
Charge all samples, including unused predictions, and only credit the lookups actually consumed.
For adaptive draws where the next samples are not known yet, keep the original search.

**Work at the query site.** With `cost=1`, `read_scene` records searches by stage. A dispatch starts a line;
a segment is a transport step. Neither counts searches. One search of a nonempty cell tree (nearest or all
crossings) counts one trace, including misses. Empty-tree calls are separate. Count nodes popped and primitive
tests actually made after exclusions. An analytic test is separate from a tree walk. Region searches and their
box and plane tests are another class. A raster lists setup, tests, coverage and fragment answers separately;
a grid point is not a trace. An answer that starts a search is visible in both its role and its execution class;
never add those views of the same work. Counts include repeated work, not just the last accepted result.

For the CPU control `control_segments`, report integer totals by camera, bounce and shadow. Each estimator
request can make several nearest searches (e.g. through partial coverage). Count the searches, visited nodes
and primitive tests inside the tracer, separately from the number of requests. Normalise by pixels or by
pixel-samples only after summation. A cell search and a whole-scene search have different domains.

The records on standard output are integer counts for the whole run. Sum repeated records of the same
stage and kind; zero-only query and draw groups are omitted. Workers keep separate counters. The command
collects and resets them between parallel regions. For example, `relation_pilot` and `kept_relation` split
the searches of the entry relation; its FRAME DISPATCH line already includes the pilots. Take the
maximum, not the sum, of `max_layers` and `max_cell_bytes` across reports.

- `QUERY_COUNTS`: `cell_nearest` and `cell_all` count triangle-tree searches. `cell_analytic` counts
  direct plane and sphere tests. For `region`, nodes are boxes visited in the carrier and tests are planes
  examined on entry. For `first_face`, a trace is a remaining scalar search, including misses;
  nodes are candidate regions and tests are planes examined. These are not triangle-tree traversals.
- `TABLE_DECISIONS`: requests equal direct faces plus direct misses plus exact reuses plus `first_face`
  traces. `winner_tests` and `plane_bounds` are outside these scalar traces.
- `DIRECTION_RASTER`: each view covers one common origin. `points` is the submitted direction count,
  `planes` the per-face setups, `boxes` the leaf masks evaluated per sample, `tests` the directional
  plane evaluations and `used` the number of results actually consumed. Unused projections still cost
  work. Only `used` can be compared with saved `region` traces.
- `RASTER_COUNTS`: `points` is lattice size; `tested` counts triangle/point pairs, `covered` those
  covered before visibility selection. `face_*` is the separate region pass. A layered gather counts
  fragments before the storage limit, even if the layer is discarded. `READ_COUNTS` reports the retained
  cells and fragments, fragment answers, primary samples and additional repetitions separately.
- `FIELD_DRAWS`: Rank, grid and Angular attempts precede weight rejection. `continuations` draws the
  field law again at subsequent events; `slots` counts explicit ray slots, `mass_probes` gather weight
  samples. Compare with surviving lattice lines, not with dispatches. `READ_WORK` splits gather preparation
  and picture work, including repeated samples. Row items and the subset of Angular products are not additive.
- `PT_COUNTS`: `nodes` counts mesh and group box tests actually performed, not cached decisions;
  `tests` counts ray/triangle and coplanar point/triangle tests. Shadows include both sampled surfaces and
  connections tested by `unoccluded`. The counter uses the control's material and lamp interfaces. Earlier
  counters without these interfaces can follow different paths on scenes with those laws or lights.

The weighted table below remains an estimate, not a sum of the query records. Its camera and gather
raster columns now count point tests, not output size. Row and gather look-ups and angular projection
geometry are included. Do not compare weighted totals across accounting versions. Matrix counts include
modelled work such as factorisation; stored values are not peak bytes or measured traffic. Use an
uninstrumented run for timing.

**The cost by class** (`print_cost_classes`, printed by `read_scene` after every frame). A row a stage of the frame, then the read's rows (including angular projection when used, the gather's build, made once for the frame; its camera raster, its events, its look-ups, its lines and finite-light visibility), each class in a column of its own and never added to another: RASTER CELLS (triangle/point tests in pencils, the camera and the layered gather), VECTOR OPERATIONS (the geometric units: planes, faces, polygons, receivers), EVENTS and DRAWN SAMPLES, MATRIX MULTIPLY-ADDS (the stored values times their applications), LINE SEGMENTS (a cell's answer to a line) in two columns, SPACE (made once for the scene: the operators, the tables, the lamp, the relation) and PIXEL (the lines of the picture), LOOK-UPS (a stored value read by the read: the field's reads of an in-entry, a table, a row, a gather node or a lamp map; booked once, here, never also as multiply-adds, which are the rows' entries) in the same two columns, and the values STORED (what is held in memory: both compressed copies of the entry relation's rows, by row and by column, among them), which are memory and are not added. The COMBINED equivalent converts each class to one vector operation (a multiply-add on a three-vector): a raster cell 2, a geometric unit 3, an event 33, a drawn sample 17, a matrix multiply-add 1, a line segment 170, a look-up 1; the weights are printed beside the table. Every row is marked FIXED (it does not grow with the picture's pixels: every stage before the read) or PER PIXEL (the read), and CACHEABLE (unchanged while the scene and the lamps stand: every stage before the read) or not (the read: it reads the camera); the four sums of the combined equivalent (fixed or per pixel x cacheable or not) follow. The read's line segments are every segment the read makes, each once: a cell's answer to a line (also those of the reader's own light's lines), a stretch through the empty space between regions, a connection (also those of the reader's own light's lines) and a look-up of a lamp's map that was not sure and resolved by a line; the gather's build is SPACE, the pixels' walks PIXEL. The lamp end's lines count the sub-lines a quad is laid as (k x k lines for a lattice cell whose lines turn) and the crossings its first segments laid.

Finite-light visibility charges one geometric unit per support triangle tested, shadow clipping input edge and bound tested. Count one sample per area draw, a second for each split, plus each rejected proposal. An accepted proposal is already the returned sample; an exhausted sampler uses a fresh uniform draw. Charge the gather build for SPACE and `read: area visibility` for PIXEL, including repetitions. A separate visibility line for bin subdivision or a masked residual is one segment (`bin_visibility`), distinct from the map fallback (`map_unsure`). The AREA detail lines break down this work; do not add them again. Class totals of earlier versions of the program omitted this work. Compare cold renders by the full class TOTAL, not the unweighted `combined` in the cost file.

`read_scene` takes the keys of its own table: an unknown key, an integer key that is not an integer, and a key with no effect in the chosen read are refused; the `counts:` line and the SUMMARY line print every key that changes the result with the value taken, and the usage lists every key with its default as parsed. The read's forms are read keys, so the bench can vary them on one frame: `gform=point|share|levels|lines`, `gdetect=map|value`, `gm` (the gather's) and `dform=point|ramp|share|march|lines`, `dm` (the area lamps' direct term); the CLI resolves its reader-specific defaults in `read_keys.hpp` before making `ReadOptions`. The frame key `sources=split|rays` (default split) is the comparison setting of the lamp end: with `rays` every source is carried as rays (the sky's lattice as pencils, the emitter points refined by their pilot, which is the only setting in which `ejoin` and `emax` act). With `read=lines` and `e=0` (path tracing by the cells) the frame runs no builder and no solve: the cells are assembled and bound (a cell that gives the field part only has the framework's table ray part) and read.



(CARRY) carries the light in two forms (formulation 9.1, (TWO)); in this realisation (6.6) a
light is LINE-CARRIED, `y0`, from its source until a cell's answer writes it in a row, and
FIELD-CARRIED, `u`, after. Each is carried in the form that can hold it:

- **Line-carried light is carried by lines.** Free passage is not held by a bin (a direction
  square would spread it over its whole width at every cell it crosses). The lamp end
  `S = s^R + M^R H y0` is therefore made by lines: on every emitter a lattice of positions (by
  the triangles' map, section 5) by directions about its normal, uniform in projected solid
  angle, jittered and keyed inside the emitter; each line is walked through the cells by the
  contract (free passage exact, the hand-over the identity on lines), through every pass and
  ray line, to the cell `c` whose answer writes it in a row, and on by `c`'s own walk until it
  leaves `c` or is absorbed there. Its weight is added to `S` at the out-entry by which it
  leaves `c`. A line that reaches the sink first is booked to the sink, one absorbed to the
  absorbed. `S` is a source's field form: the framework asks the cells' ray form for it
  exactly where visibility is, and nothing else.
- **Field-carried light is carried by the field:**

      u = F H u + S,        F = F0 + F1,   H the hand-over of sections 3.2 and 4

  solved by the two-level iteration of 6.1 until the change of a plain round is below 1e-7 (`solve_stop`: the rest of the solve stands at about a percent)
  of the solution's sum. `xu = H u` is the in-field. `F0` here carries the field light a cell
  sends on without its row (6.7): smooth light, which the bins hold to their own resolution.

No table carries `y0` in bins. Ledger, to rounding: the power emitted equals the lamp end's
own (to the sink, absorbed before leaving the first cell) plus the power absorbed in the cells
(`F`'s `absorbed` applied to `xu`) plus the power the field sends to the sink.

### 6.1 The two-level iteration

A plain round `u <- T u + S`, `T = F H`, converges at the rate of `T`'s largest eigenvalue,
about the mean albedo: the slow part is smooth (the room's total energy, one room against the
next through a door), and it is slow whatever the bins. It is removed on a coarse level; a
round stays one application of `T`.

- **Coarse unknowns:** one for every block of out position pieces: the sum of `u` over the
  direction squares of the pieces of one face whose grid cells lie in one `b x b` block of
  that face's grid (`b = 1`: one unknown a piece). `R` sums an out-entry's values into its
  block's unknown; `P` gives each entry of a block the share of the block's measure that is
  its own, so `R P = I`.
- **The block's size is set by the counts, once a scene:** the factorisation of `A_c` costs
  `n_c^3 / 3` a channel and the loop it serves costs its rounds times the products of `T`;
  `b` is the smallest power of two for which the factorisation's count is not above eight
  applications of `T` (the loop it leaves; `COARSE_FACTOR_APPLICATIONS` in `solve/coarse.cpp`).
  The coarse level is a cost and no part of the answer: the solution is the fixed point of
  the plain round whatever coarse space is used, so `b` and the eight only say what the level
  may cost against the rounds it saves, and a level that costs more than the rounds it
  saves is a loss and no error.
- **Once, when the operators are made:** the coarse rows `R T` (sparse) and the coarse matrix
  `A_c = I - (R T) P`, factored (dense, a channel). `R T` is made as `(R F) H`: the rows of
  `F` are summed into their blocks first, then multiplied by `H`; made as `R (F H)` the
  products are those of every row of `F`, the same for every block size, and came to up to
  27 applications of `T` (measured), more than the loop they are meant to shorten.
  Measured with blocks sized by the rule and the rows made as `(R F) H` (the set-up's
  products fall 5 to 14 times): 15 to 40 rounds where the plain iteration takes 31 to 107,
  the whole count 0.36 to 0.96 of the plain iteration's, never above it; one unknown a piece
  takes 6 to 10 rounds at 10 to 100 times the plain count (its factorisation).
- **A round:** `u' = T u + S` (the plain round); `d = u' - u`; the coarse residual
  `r_c = (R T) d`; `e_c = A_c^-1 r_c`; `u <- u' + P e_c`. (The error `e` of `u'` obeys
  `(I - T) e = T d`; `P e_c` is its Galerkin solution in the coarse space.)
- **The stop** reads the plain round's own change `|d|`, before the correction.
- **Check:** the solution equals the plain iteration's to 1e-10 of its sum; the count of
  applications of `T` is printed for both (plain: 40 to 50 on the scenes here).

The plain iteration stays in the check as the reference and nowhere else.

### 6.2 What an entry cannot hold of the solved light (once, after the loop)

The solve knows more about the light in an entry than its mean: an operator's row says which
lights the entry is made of. This is made once after the loop, from the solved `u` and the
operators' own rows, and stored an entry and a channel, as radiances; the read looks it up.
`D_pos` and `D_dir` are first-order ESTIMATES of the size of the one error of the field (formulation
9.2, (COV): the covariance, inside an entry, of the light with what receives it), taken from the
differences the solved values themselves show; they are not bounds (at a jump of the light inside an
entry the true difference is not seen by its neighbours), and nothing in the solve is decided by them.

- **In direction, `D_dir`.** An out-entry `e` of a cell holds `u_e = sum_j P[e,j] xu_j +
  (scattered part)`, where `P` is the cell's passage (`F0`; for the empty space its table
  `G`, with the sink's share as one more light, `L_env`). Radiance is unchanged along a free
  line, so the passing part of `e` is a set of lights of radiance `L_j = xu_j / m_j`, each
  over the share `P[e,j] m_j` of `e`'s measure; the scattered part (`F1 xu + S`) is one more
  light over the rest of the measure (the rest of the solved `u`, so that an entry of one
  light is 0 exactly). With `Lbar_e = u_e / m_e`,

      D_dir(e) = sum over the lights k of  share_k |L_k - Lbar_e|  /  m_e

  the L1 distance of the entry's lights to their mean. A face in which a diffuse surface
  lies has one light: 0. An entry that mixes light passing a region's free space with light
  scattered by its content, or the lights of several far entries, has what it mixes.
- **In position, `D_pos`.** The first difference of the solved light: the largest
  `|Lbar_n - Lbar_E|` over the entries `n` of the same direction square in the
  pieces of the same part AND THE SAME FACE that share an edge with `E`'s piece (a direction square is numbered in
  its face's own frame: the squares of two faces are never compared by their index, and an edge between two faces
  gives no difference). An edge that is a cut line
  inside one grid cell (section 3, M2: the planes of the cells that touch the face) is not an edge
  here: across it the light is different light by construction and no piece holds both
  sides, so the jump there says nothing of what `E`'s own mean hides. So the neighbours are
  the interface's list of edge-sharing pieces without the pairs that lie in one grid cell.
- **An in-entry** takes both through the hand-over (across a shared part, or the empty
  space's table): the shares of the out-entries it is handed, each with its own value, and
  for `D_dir` their distance to the in-entry's mean as further lights; the share of its
  measure that no out-entry reaches (the sink's) is a light of radiance 0 in `u`.

They are radiances and the read divides by the reader's own light: nothing is a length,
and no scale is a cell's. Finer bins make them smaller where the light is
smooth, and then more lines read earlier: that is all finer bins do.

### 6.4 The solve on unified cells

The solve of section 6 and 6.1 on the unified cell (module `fieldsolve`, after the assembly
and before the lamp side, which needs the cells bound to the assembly's entries). The
mathematics is 6 and 6.1; what changes is the form: `F` is no longer one table built from a
scene but the cells' operators on the assembled entries, and the stage reads a cell's blocks
and nothing of what a cell is made of.

- **Unknowns.** The assembly's numbering: the global entries, then each cell's private
  unknowns. `u` holds the flux each out-entry sends on and each private unknown's value (zero
  on in-entries); `F` reads the in-entries and the private unknowns and writes the
  out-entries and the private unknowns. `X` puts `H u` (the hand-over and the empty space's
  table) on the in-entries and lets the private values through, `T = F X`, and
  `u = T u + b`, `b = S + F laid_in`: `S` and `laid_in` are the lamp side's (6.5), `S` zero
  on the in-entries and `laid_in` zero elsewhere (else the solve refuses). `xu = H u` is the
  in-field of the solve; `in_field = xu + laid_in` is what a cell is given as its in-field
  (a cell with no ray part gets the light the lamp side laid on its in-entries too).
- **The operators** (`prepare_operators`). For every cell with a region: `express(entries)`
  when set (called once a cell, in the cells' order, serially, with the assembly's entries:
  it binds the cell, 5.1), else the framework's builder through one cache. The part is also
  stored as the cell's `field`, and the private unknowns are numbered. `apply` is `F x`
  block by block, parallel over cells (a cell writes only its own out-entries and private
  unknowns); a block with a PRODUCT set is a read's row and is never applied here. A block
  that goes from an out-entry or to an in-entry is refused at prepare. In the same step a
  cell's `express_source` gives its source's field form on the same entries, stored as
  `source.field` (a vector of the wrong length or on an undeclared private set is refused),
  so that the lamp side lays the source's light by it; a cell without keeps its lines.
- **The apply by format and the storage mode.** `apply` takes a block of every format: a
  SPARSE block by its triplets, a DENSE block by one matrix a pair of groups (a piece's
  in-entries by a piece's out-entries), a LOW_RANK block by `U (V^T x)` a pair of groups
  (the pairs that do not pay kept dense), an APPLY block by the cell. `prepare_operators`
  takes a storage mode (SPARSE, the default, DENSE, or LOW_RANK with its tolerance, the one
  cost-against-quality knob) and converts each cell's bound field part after validation
  (`convert_field_part`; the parts the builder's cache shares are converted once; the cell
  keeps the part it gave in `field`, the operators hold the converted one). The counts of
  the operators are those of `cost_of` (stored values; multiply-adds of one application of
  `F`, a channel), and the loop's row of the cost table reads them. The coarse level reads a
  block of any stored format by its triplets, and `make_differences` reads a KEPT block so.
  What a mode does: DENSE is the same operator (u equal to rounding; the coarse level's
  block size follows the count of one application of `T`, which a mode changes, so the
  rounds compare at the same block size); LOW_RANK is the operator to its tolerance, and
  every column keeps the sum it had (the conversion scales the right factor, and keeps a pair
  dense where a column is not represented to the tolerance), so a truncated block creates and
  loses no light: the builders' columns book what they take and the ledger closes to the
  convergence in every mode.
- **The iteration.** The plain round `u' = T u + b`, the stop on the plain round's own
  change (the worst channel's `sum |u' - u| / sum |u'|` at most `solve_stop`), then the
  correction. A solve that has not stopped after `max_rounds` (an argument, no default)
  throws.
- **The coarse level** as in 6.1 with the unknowns of a unified scene: blocks of out
  position pieces (a part of a face, `b x b` grid cells), `R`, `P`, `R T = (R F) X` made
  block by block from the blocks of any stored format that end on out-entries (rows summed into their
  block by the source unknown, then an in-entry source times its row of `H`, a private
  source straight through), `A_c = I - (R T) P` factored. The private unknowns of a cell
  belong to that cell's coarse space: each private set of a cell is ONE more coarse unknown
  (`R` sums the set's unknowns, `P` gives each the share `1/count`, `R P = I`), its row of `R F` the sum
  of the rows of the blocks (and of `G`'s values) that end on the set. So the paths out-entry
  -> in-entry -> private unknown -> out-entry are in `A_c` and the correction `P e_c` moves the private
  values too; the shares only decide how good the correction is, the iteration's fixed point is the
  solution whatever the coarse space. The block size is the rule of 6.1 with the private sets counted
  in `n_c`, and one application of `T` counted as the
  multiply-adds of the stored blocks (`cost_of`) plus the values of `H` plus the unknowns (an APPLY block's cost
  is the cell's and is not counted).
- **A block whose rows cannot be read (APPLY).** It has no row to sum, so its part of `R T`
  is made by applying it: once, to the columns of `X P` (one application of the APPLY
  blocks a coarse unknown), for `A_c`; and at each correction to `X d` (one application of
  the APPLY blocks), for `R T d`. The correction is the same linear map as with rows, so a
  scene whose cells are all APPLY blocks gives the SPARSE form's solution and its rounds
  (checked). It costs `n_c` applications at set-up and one per correction.
- **Callbacks.** BEFORE_SOLVE callbacks run once before the loop, given what exists then
  (only the right-hand sides `b` of their private sets: a callback that takes another
  vector before the solve is refused), AFTER_SOLVE once after it, given what they declared
  (the cell's out-field `u`, in-field `in_field`, private solutions, right-hand sides, and the flux
  the relation landed on the private unknowns, `RELATION_LANDED`: G applied once after the loop to the
  solved `xu`, only the values of G on private unknowns, no pass of the loop; the landing of the laid-in
  light is already in the right-hand side; and `DARK`, before or after the solve: which of the cell's in-entries
  and private unknowns are structurally dark, below). Serially, cells in order, items by name; each product the callback declared must be made
  (else the solve throws) and is stored by cell and name.
- **The structurally dark unknowns** (`backend/solve/dark.hpp`, made once between the build and the loop, by the solve; the frame
  counts it as its own line of the loop's matrices: the non-zeros read). An unknown is LIT when the right-hand side holds light on it
  (the lamp end's `S`, a source's field form, the landing by the relation of the laid-in light), when light is laid on it (an in-entry),
  or when a LIT unknown has a non-zero in a block that feeds it (in-entry to out-entry or private, private to out-entry or private;
  the relation's values in place of the chosen cells' KEPT in-entry blocks; an APPLY block feeds its whole to-set from any lit unknown of
  its from-set) or in the transport (an in-entry is fed by the out-entries the hand-over and the table land on it): a reachability over
  the operators' non-zeros from the sources. An unknown that is not LIT is DARK: whatever the solve does, no light ever arrives there.
  This is exact and a property of the operators; it replaces every rule that decided a discontinuity of the light by the parts, the
  footprints or nearness. A cell that takes `DARK` gets its dark in-entries and private unknowns, and the read keeps the set
  (`FieldSolution::dark`). The rule for a cell is that what it reconstructs is defined on its surface MINUS its dark patches: a
  support (a reconstruction's, a slope's stencil) never contains a patch of the other kind (dark against not dark) and never reaches
  through one. The formula kind's patches (5.5) take it so: a patch is dark when all its leaving states are, its support is itself,
  the patches that share an edge with it and those one more shared edge away whose discs meet its disc, through patches of its own
  kind only (never a patch that is merely near: the two sides of a thin wall are near and are not neighbours); `neighbours` is the one
  list the reconstruction, the slopes and the neighbour table read.
  The LIGHT rows (a line's footprint shares among the patches, or all to the patch hit; under `deposit=weights` the reconstruction's weights; written by the lamp end and the relation before anything is known to be dark)
  use a support by the same edges that never crosses the border of a part of a face's entry pieces (`row_neighbours`): a deposit spread
  beside its hit stays on the part it hit, so that what the lamp lays never reaches a patch no line can reach (a spread over the whole
  surface would make every patch next to a lit one lit, and nothing dark). The corrections' solves (second order) are given the
  first solve's dark set (`SolveOptions::dark`): their sources are numerical and light every unknown they reach.
- **The ledger** (`FieldLedger`): put in `sum S + sum laid_in`; taken out in the cells made
  by the builder, by the builder's own losses applied to the cell's input (in-field plus
  laid-in, private values): `absorbed`, `cut`, `lost_in_cell`, `unresolved` (the weight a line
  still carried when the cell's work budget ended it, a line trapped in glass: `Answer::unresolved`, the
  builder's `FieldLosses::unresolved`; a fate of its own, never absorbed, the column's fates being absorbed,
  cut, lost, unresolved and what leaves by the out-entries); taken out in the cells that
  state no losses (`express`), their input less their output, `taken`; `sink` and
  `lost_in_transport` from the table and the hand-over's columns; and `residual`, put in
  less all of these, which is the convergence error and the builders' columns' gap
  together (`builder_gap` is the latter alone: a builder cell's input less output less its
  booked losses). With 6.5 the whole ledger of section 6 closes: emitted = the lamp side's
  sink, absorbed, cut, lost + the field's absorbed, taken, sunk, lost.
- **The differences of 6.2 on blocks** (`make_differences(scene, operators, solution)`, once
  after the solve; `d_pos` and `d_dir` by global entry, radiances). An out-entry's `D_pos` is
  6.2's first difference over its piece's neighbours (the interface's edge-sharing pieces
  of the same face, those in one grid cell left out). An out-entry's `D_dir` is made of the lights of its KEPT columns (the block
  attribute of 5.1: each column's light keeps its radiance on its own share of the
  entry) and one light of the rest: a KEPT column `j` sends `F[e,j] in_field_j` to `e`,
  which is the in-entry's radiance `L_j = in_field_j / nu_j` over the measure `sigma =
  F[e,j] nu_j`; the rest is the flux `u_e` less the KEPT fluxes over the measure
  `max(0, nu_e - sum sigma)` (MIXED blocks, the lamp side's `S`, private unknowns);
  `D_dir(e) = (sum sigma_k |L_k - Lbar_e| + sigma_rest |L_rest - Lbar_e|) / nu_e`, so an
  entry no KEPT column reaches is one light, 0 exactly. Where the specification is silent
  the rule is: a column's values are the weight of the lines that land in `e` and cannot
  be split into their number and their weight, so the whole value is the measure and a
  column's loss is a dark share of `e` (a mirror of weight `k` adds about `2 k (1 - k)` of
  its radiance to `D_dir` of an entry of one uniform light; a lossless column nothing);
  the radiance of a lossy column would need the KEPT block to carry the geometric share
  beside the flux. The builder's few lines can overfill an entry smaller than their
  spacing: counted, and bounded by the sampling noise of the entry's own shares. A KEPT
  block in the APPLY format has no columns: the cell's product `d_dir` gives its
  out-entries' `D_dir`, else they are held as not readable and `D_dir` is their mean
  radiance (counted). A KEPT block of a stored format is read by its values. An
  in-entry takes both through `H`: it is made of the lights of the out-entries handed to
  it, each over the share `phi = H[i,o] nu_o / nu_i` of its measure with its own `D`, and
  of the rest of its measure (1 less the shares, at least 0: the sink's light and the lamp
  side's laid light, radiance `laid / (rest nu_i)`, 0 where nothing is laid), so `D_pos(i)
  = sum phi D_pos(o)` and `D_dir(i) = sum phi (D_dir(o) + |L_o - Lbar_i|) + rest |L_rest -
  Lbar_i|`, `Lbar_i` the in-field `in_field_i / nu_i`. Laid light on an entry with no rest
  of measure is in `Lbar_i` and in no light (counted). The shares `phi` are those of a convex combination (where they sum above 1 they are
  divided by their sum), and an entry of no measure holds no light: its differences are 0 and nothing
  divides by it.
- **Where the specification was silent.** Callbacks are serial; `in_field` includes
  `laid_in` and `xu` does not; a cell with a
  region and neither `express` nor a ray part is refused (a cell with no operator is a
  block-less `express`).

### 6.5 The lamp side on unified cells

The lamp end of section 6 on the unified cell (module `backend/lamp`, after
`prepare_operators`), as 6.6 defines it. The mathematics is the formulation's (9.1, (ELIM)):
`b = s_F + F1 H (I - R1 H)^-1 s_R`, the line-carried light carried by lines and entering the field
where a cell's answer writes it in a row. The form is the cell's: the stage reads a source's `emit`, the
ray part's `answer` and `line`, the assembly's entries and numbering, and nothing of what a
cell is made of.

- **The lines.** The lamp side lays a source's light by its form (6.6): the sources that have a field form (an area lamp, the sky) enter as the right-hand side on their own exits, no line drawn; every cell whose source is carried by rays (a point, a spot, a directional light, which have a ray form only, and every source in the comparison setting `sources=rays`) and that has `emit` and a power (`bounds.power`) draws
  lines carrying LIGHT; the run's total `lines` is shared among the sources in proportion to
  their power, and a source's lines are a lattice of `P x P` position cells by `d x d`
  direction cells (`P` the least with `P^2 d^2` not below its share, at least one position
  cell), `emit(k, of, u, v)` with `of = P^2 d^2` and `k = (position cell) d^2 + (direction
  cell)`, `u` and `v` the cells' points jittered by numbers keyed by (run, cell, `k`). The line
  carries the weight `emit` gives (the source's power over `of`). Every count is an argument.
  A line the source starts on a face of its cell and sends outward (`Line::face >= 0`)
  leaves the cell at once; any other start is asked of the cell itself (start INSIDE); a
  source of the empty space is a world line.
- **A pencil's first segment** (option `LampCounts::pencil_first`: RASTER by default, LINES and OFF
  the comparison). The pencils are those a source declares (`Source::pencils`: the empty space's
  point lights, SPHERE, the cube; its spots of outer angle below pi / 2, CONE with the glTF law; its
  directional lights that are a delta, PARALLEL, the disc of the scene's sphere) and those given as
  `LampPencil`. A directional disc (a pencil with an angular size is declared only where it has one; one that
  declares none) is lines, the sky, the environment and every area emitter are the FIELD form by default (6.6: no line is drawn for them; in the comparison setting `sources=rays` they are lines). A declaring cell draws the lines of the rest of its source only (`Source::emit_rest` over
  `rest_power`); a cell of two parts that draws no pencil draws its ray part alone (`Source::emit_rays` over `rays_power`), never `emit`, which holds the sky too. A declared pencil's lattice is the count's: `lines` times its share of the power,
  a square of `size` a view (six for a cube; a parallel square holds the disc, pi / 4 of it lit). A
  source whose lines are a PENCIL (7.2: one origin, a point
  or a spot, or one direction, a directional light, its lines on a regular lattice) need not
  have its first segment walked line by line. With the option on, the cell's own lines are
  replaced by the pencil's lattice (one line a lattice point; its power the lattice point's
  solid angle, or area, times the strength and the angular law; a parallel lattice point
  carries the exact area of its cell inside the disc of the scene's sphere, so the lattice's power is
  the disc's to rounding, and a point that carries none is no line; the rule's pilots are coarse
  lattices of the same pencil made by lines, their error the resolution; one map by raster is made, of
  the final lattice, and a cell's lent triangles go only to the views its region meets), the map of the pencil is made once (by
  lines: the carrier's walk of each lattice line; by raster: the lent triangles rasterised, the
  cells that do not lend answered by lines and merged), and each line is resumed at the cell its
  map names, entered through the face the carrier's own slab rule gives (a line that starts
  inside that cell enters it at its start, as `Carrier::first_region` takes it); from there on
  everything is as without the map (the cell's answer, its row or its lines, the ray lines
  across cells, the sequences, the ledger). A line whose map names nothing, or a cell with no
  region, goes to the sink; a line that does not enter the cell its map names (a lattice point
  where the raster and the lines differ) is walked from its origin and counted. The map is
  kept (`LampSide::light_maps`, the frame's product `light_maps`) for the read's connections.
  **The crossings of the first segment** (`PencilMap::crossing_list`, made with `make_map(..., crossings)`): the
  faces a lattice line crosses before its first meeting count on the entries the walk counts them on (the
  in-entry of the cell it enters, the out-entry of the cell it leaves; a cell that carries light, other than
  the one the map names), with the line's power; by lines the walk's own record, by raster the fans of the
  faces' polygons rasterised into the lattice (the same edge functions and tie rule), the entry the walk's
  `find` gives at the crossing's face coordinates. The two agree entry by entry except where a lattice
  point lies on an edge of a face (counted in the hand-in).
  The map is valid across cells that lend their triangles and pass unchanged what they do not meet
  (`PASSES_UNCHANGED`, 5.1): every other cell on a line's way (a medium, a formula, a cell that lends
  nothing) is a MEETING AT ITS FACE, met where the line enters its region (a TURNED hit at that
  distance, in the raster as in the lines map), and the line is resumed there as a line, the cell
  answering it with its pass, its weight and its crossings. The key of an answer is the line's and the cell's (not the number of cells the
  line passed), so a line resumed at its first cell draws the numbers the walk would draw
  there. The lines of the other sources keep their number: the shares of `lines` are by the
  power of every source whose lines are lines, a pencil's cell included.
  A source declares its pencils (`Source::pencils`: the shape, the law, the strength, the scene's sphere
  for a parallel one) and draws the lines of the rest of its source with `emit_rest`; pencils given to the lamp
  end (`LampPencil`) cover their cell's whole source.
- **A line is LINE-CARRIED until a cell's answer writes it in a row.** The carrier takes it from cell
  to cell by the cells' answers: a PASS (free or turning: a mirror, a pane) goes on into the
  next cell with the answer's weight, a weight lost on the way booked absorbed; an EVENT's ray
  lines (`i < n`; start LEAVE, the handle, the draw's `origin`) go on as lines,
  inside the cell and through its faces into the next cells. A line that leaves every region
  goes to the sink. EMIT and ENDED absorb.
- **It enters the field where a cell's answer writes it in a row**, in the cell `c` of that event:
  - where the cell writes a row, the row (the cell's weights on its out-entries and private
    unknowns, mapped to the assembly's numbering) is added to `S`, and the line of the cell's row
    (`i = n`) is not followed: the row stands for it;
  - where it writes none, the line of the cell's row is followed inside `c` by `c`'s own answers
    (every line of that walk is field-carried and stays in `c`): a PASS adds its weight to `S` at the
    out-entry (`EntryLocator` on the answer's face, point and direction) by which it leaves
    `c`; another EVENT of the walk is the same again (its row, its lines); EMIT and ENDED
    absorb;
  - a line-carried line that enters a cell with no ray part (or a cell that gives the field
    part only, whose ray part is the framework's table) lands in the in-entry that holds its
    point and direction and is added to `laid_in` (the solve applies that cell's field part
    to it); a line held by no piece is booked `lost`.
  Nothing else is binned on leaving a cell. `S` is zero on in-entries; `laid_in` is zero except
  on in-entries.
- **Where a source's light enters the solve.** `source_carriers` says, for each cell, by which form its source's light enters, and `LampSide::carriers` returns it (the read is given it). NONE: no source. FIELD: the source has a field form (ability `SOURCE_FIELD`, `source.field` not empty, or `source.sky`): its OUT and private vectors are added to `S`, its IN vectors to `laid_in`, and its lines are not drawn: the default for every source that has a field form, an area lamp and the sky, whether or not it also has a ray form (its cell may ask for RAYS, `Declaration::source`, 5.1). RAYS: the source has only a ray form (`emit` or `toward`: a point, a spot, a directional light), or the cell asks for it, or the comparison setting forces it (`LampCounts::field_sources` 2, the programs' `sources=rays`: every source that has a ray form, the emitter points with their refinement, the hemisphere pencils and the sky's lattice drawn by the lamp end; 1 forces FIELD for every source that has a field form): the lamp side draws the lines of `emit` and the pencils. BOTH: the two forms are two PARTS of the cell's light (the sky beside a sun in the empty space, `Declaration::source` PARTS): the field part is laid as `S` and the ray part is lines and pencils. What holds in every case is that every light of a source enters the solve exactly once, as field on the exits where it emits or as its rows by lines (the two shares of one exit add to the whole, 6.6), so no light is counted twice. A point, a spot and a directional light are regular pencils, one raster each: direct light goes by the pencils' maps (exact shadows by point, no random line), and only at its first reflection does a cell split it into the field; random lines are for what cannot be declared. (Arrival classes are the solve's.)
- **The sequences** (`LampSide::sequences`, made with `S`): the line-carried light that took at
  least one ray line of an event or one PASS that turned it (the line is a RAY of the
  sequences) before it entered the field. By SEQUENCE: the source's cell and then, in order,
  the cells in which the line took a ray line or a turning pass (a cell appears once for every
  time); a sequence longer than `sequence_length` is the one sequence `{-1}`, `longer`. By
  LANDING: the global in-entry by which the line entered the cell whose answer wrote it in a row
  (or the cell with no ray part it was laid in; -1 for a line that started inside that cell). A
  landing is `(sequence, in-entry, power)`, the power a channel each: a row's sum, the weight of the
  line of the cell's row, the weight laid on the in-entry. `landed` is the power of all
  line-carried lines that entered the field, by rays or not. `summarize` gives the number of sequences,
  each one's power and the number of in-entries it reaches, and the share of `landed` that
  came through at least one ray line or turn. The sequences are the connectivity of the light
  that lines carry: which entries receive line-carried light, from which source, through which
  cells; they depend on the operators and their placement, not on the solved light. The
  landings are sorted by sequence and in-entry, and are the same for any number of threads.
- **The lines of an event.** An event that leaves several lines (the two ray lines of a smooth dielectric, a ray line beside a line of the cell's row that no row stands for) makes a tree of a line. Between interfaces that each reflect a part and pass a part, with nothing between them that mixes the light (two glass bodies touching in a plane, a glass body on a mirror: three or more such interfaces in a row), the branches above the weight cut are as many as the orders in which the reflections can be taken: their number is bounded only by `1 / walk_cut_weight` a depth, and they carry almost nothing. The rule: a line goes on by ALL the lines of its events only along its heaviest chain. At an event that leaves several lines the heaviest (by the largest channel, the first of equals) goes on as the line itself with its own weight, and each other one goes on, with its own weight, as a line that at each of ITS events takes ONE line, drawn in proportion to the lines' weights (one keyed number an event) and carrying their sum. The energy: the weight the undrawn lines would have carried is returned to the one drawn; nothing is cut and nothing is absorbed for it, the mean of everything the lines book (`S`, `laid_in`, the relation's rows, the ledger's lines) is the tree's, and no light is created (where the lines of an event differ in colour a channel of the drawn line may stand above its own share; the mean of each channel is exact); the ledger closes to rounding as before, and counts the events with a draw (`drawn`). The first line off the heaviest chain keeps its exact weight (a pane's reflection, the refraction of a grazing line): only the second order of a line's branches is drawn. A line's answers are then its heaviest chain's length times a drawn line's walk, not the number of its branches.
- **The cut.** A line is cut when its largest channel is at most `walk_cut_weight` of the weight it
  was emitted with (a scene in other units cuts at the same relative weight), and after
  `max_events` events along a chain and `max_steps` answers; the weight is booked `cut`.
- **The ledger**, to rounding: emitted = sink + absorbed + cut + unresolved +
  lost + `S`'s power + `laid_in`'s power (`unresolved`: the weight of lines a cell ended by a work budget, a line trapped in glass; the relation's ledger has the same column), with `S`'s power apart by how it got there: field forms,
  rows, and exits (the weight of a field-carried line at the out-entry it left its cell by, for a
  line of the cell's row that the cell wrote no row for). An event's removed weight is its weight less its
  row less the lines it goes on with.
- **Determinism and threads.** The lines are cut into blocks of 256 lines in the order of the
  sources; each block is summed in its own order and the blocks are added in theirs: the
  result (S, laid_in, the ledger and the sequences) is the same for any number of threads, to
  the bit.
- **The truth by particles** (module `backend/lamp`, `particle_tally`; section 8 on unified
  cells). Light particles from the same sources (random positions and directions, numbers
  keyed by run, batch, cell and particle; a source with a ray form has them, whatever carrier the
  lamp side gives its light, and one with a field form only has none) are followed by the
  WHOLE ray form, the line of the cell's row included, to the cut: the rays-only walk carrying light. A particle takes ONE line of every event, drawn among all the event's lines in proportion to their weights and carrying their sum (the mean is every line of every event followed; a particle's answers are its chain's length, where the tree of a body of glass in a closed room had hundreds of branches a particle). They are counted where they cross faces, by global entry,
  in the flux they carry across it: `before` (the particle is still line-carried: it has taken no
  line of a cell's row, only passes and ray lines, across cells), `after` (it has taken one), and by
  out-entry `first_exit`, the first exit of each particle from the cell of its first
  line of a cell's row, which is what `S` stands for. The batches are independent (each carries the
  sources' whole power) and give the mean and its standard error from their spread, for every
  entry and for any list of blocks of entries (summed per batch, so a block's error is the
  sum's). A batch is followed by one thread, so the result does not depend on their number.
  This is the independent truth of `S` here and of the solved `u` and `xu` (`after` at the
  out-entries and in-entries of the field). The lamp side's scatter is part of what is
  compared: `S` is a lattice, so a comparison adds its measured scatter to the tally's error
  (two lamp sides with other streams), and an entry that few lines reach has the scatter of a
  count of lines; the items held to the tally are those that S says the particles reach
  often enough (the tally's own value would favour the entries whose noise went up).
- **Where the specification was silent.** The line's key and the numbers an event's line
  draws are keyed by the run's stream and the line's own key; a lattice's jitter by the
  source's cell number, not its content. A turning pass is counted as a ray line of the
  channels (a plane mirror is a PASS, not an event); a cell that gives the field part only is
  a cell with no ray part for the lamp side (its table ray part is the field's, not a ray
  line), while the tally follows that table's rays.

### 6.6 The two carriers: lines and the field (TWO), and the elimination of the lines (ELIM)

Formulation 9.1 states the system. The light on the faces is carried by lines `u_R` and by the field
`u_F`; each cell gives two splits of its own operator into non-negative parts, one for light that arrives
as lines and one for light that arrives as field, and a split of its source:

    u_R = R1 H u_R + R2 H u_F + s_R,        u_F = F1 H u_R + F2 H u_F + s_F          (TWO)

Any splits are exact, and the framework holds no event and no kind of event.

A LAMP IS A LIGHTING CELL THAT EMITS, with no rule of its own, and the sources enter the solve in the form they have. An area lamp (a surface or volume emitter: its face bins emit field) and the sky (the object beyond the sink: the radiance a line that leaves the scene finds) have a FIELD form, and it is their light: the right-hand side `b` on the exits where they emit, laid once by the lamp side as `S` (an emitter's vectors on its own out-entries; the sky, in the one place `lay_sky` in `lamp_side.cpp`, as `L(q) nu(i) sink(rev(i))` on the in-entry `i` of every exposed part, from the assembly's table, with `L(q)` the sky's mean over the direction square). The lamp side lays NOTHING else for them in the default: no emitter point, no pilot refinement of a count, no hemisphere pencil, no lattice of the sky's parallel pencils, no doubling of a lattice by its boundary share. A source narrower than a direction square (a point light, a spot, a directional light, a sun) has a RAY form only and is ONE pencil, one raster (7.2), whose lattice has the rule's count `N` times the source's share of the power (6.6, the count follows the scene); nothing lower-bounds it. A cell whose two forms are two PARTS of its light (the sky beside a sun in the empty space: `Declaration::source` PARTS) has both carriers, each its own light: the field part is laid as `S`, the ray part is lines and pencils, and the cell's ray form (`toward_rays`) is the narrow sources alone. Every exit is field and rays at once, like every exit (5.2): the ray share of a source's exit is the relation's. No light is counted twice because each light has exactly ONE entry into the solve: its field form or its ray form (a source with both forms is carried by the field form, the cell may ask for its rays, and a cell of two parts says which light is which); the read looks up the maps of the pencils of a field-carried source for the direct term at a pixel's event and never counts it again (the lamp's emission term is the read's and the solved field's is the arrival, 7.1). The pencils of the field form (an area lamp's bin: one pencil at the centroid of each emitting piece, the lamp's own bins being the unit; the sky's lattice of parallel pencils, `SourcePencil::in_field`) are the READ's and live on its side: a stage of its own (`read_maps_stage`, product `light_maps`) makes their maps once by raster, and joins them with the lamp end's own maps (product `lamp_maps`) in the order of each cell's pencils. THE COMPARISON SETTING (`sources=rays`, `LampCounts::field_sources` = SOURCES_RAYS, the frontends' `sources_as_rays`, `EmitterPointCounts::pilot`) moves every source to its pencils and lines as the earlier lamp end did: emitter points refined by their pilot, hemisphere pencils with the lattice's lower bound from the pieces' size and its doubling by the boundary share, the sky's lattice drawn by the lamp end; it is for comparison, never the default. The read neither connects to a field-carried source nor counts its emission. A source with no field form (a point, a spot, a directional light) keeps its lines. The read holds the sources' light in the field from their emission: the arrival of a source at an event that is read from the field is the field's, and an event the weight is pushed through takes the sources' emission term itself (7.1 item 3). Eliminating the lines
gives the solve's equation, `u_F = A u_F + b`:

    A = (F2 + F1 H (I - R1 H)^-1 R2) H,        b = s_F + F1 H (I - R1 H)^-1 s_R          (ELIM)

`(I - R1 H)^-1` is light that stays a line through any number of cells; `F1` is where a cell writes
it in a row, that is, into the field; `R2` is field light that a cell sends on as lines. The default
and the baseline are the two ends of 5.2 (formulation 9.1): with `share=field` a cell's `R1` is the
lines its answer does not write in a row (passes and ray lines, the lines `i < n` of the contract)
and its `F1` the line of its row (the line `i = n` of the contract: the line of the cell's row); the
cell's `R2` is the lines its builder walks from a field in-entry that its answer does not write in a
row (6.7); with `share=rays` every part is `R`.

- **Light is LINE-CARRIED until a cell's answer writes it in a row, FIELD-CARRIED after.** From the
  source through the cells the light goes by lines (the ray parts, the hand-over the identity on
  lines), through every pass and every ray line of every cell, whatever cells they are. Where a
  cell's answer writes it in a row (the line of the cell's row: its row's weights at the cell's
  out-entries, else that line followed by the cell's own walk and its weight laid at the out-entry by
  which it leaves) it is field, carried by `u` from there on. Nothing in the text decides by a kind of
  event: the split is the cell's answer.
- **The lamp end makes `b`** (once, before the loop). Every source line is followed while it is
  line-carried. At an event its ray lines go on as lines, inside the cell and through its faces
  into the next cells. The line of the cell's row is where the light enters the field, in that
  event's cell `c`: by the event's row where the cell writes one (the row's weights at `c`'s
  out-entries), else that line is followed by `c`'s own walk and its weight laid at the out-entry by
  which it leaves `c`. A line-carried line that enters a cell with no ray part is laid on the
  in-entry it enters by (`laid_in`: such a cell cannot carry a line; the light becomes field there
  and nowhere else). Nothing else is binned on leaving a cell.
  **Every light of a source enters the solve exactly once** (as field on the exits where it emits, or as its rows by lines: the two shares of one exit add to the whole, and the lamp is the solve's initial value `b`; no light is counted twice). FIELD: the field form, the right-hand side `b` on the source's own exits, no line drawn (the read does not connect to such a source; its emission term at a pushed event is the maps' of its pencils): the default for every source that has a field form, an area lamp and the sky, whether or not it also has a ray form. RAYS: its lines and pencils (the read connects to them or looks their maps up): the default for a source that has only a ray form (a point, a spot, a directional light), whatever a cell asks for it, and the comparison setting `sources=rays` for every source. BOTH: the two parts of a cell's light, each its own. The lamp end returns the form of every cell's source with its products (`carriers`), and every later stage is given it and never derives it.
  **The lamp end's count follows the scene** (`LampCounts::lines` 0, `lines_a_entry`): each
  effectively lit out-entry receives as many lamp lines that stay in the scene as a builder
  column has lines (`builder_lines_a_column`: the mean of the lines the builder drew a column, 18 for
  a plain piece at the defaults, read from the built parts), `N = N_col E_eff / f_S`, with `E_eff = (sum S)^2 / sum S^2` the
  effective number of out-entries the lamp's first laying lands on and `f_S` the share of the
  emitted power in `S` (the lamp end's own ledger; what went to the sink is already outside it, so
  the lines that land in `S` are `n f_S`). They are measured by a pilot, a lamp end of its own of doubling size until it has
  at least `pilot_fraction` (1/16) of the `N` it gives; `sum S^2` of `n` lines holds their own
  weights' diagonal, which is taken out (`1 / E_eff = sum S^2 / (sum S)^2 - 1 / (n f_S)`), and a pilot
  that cannot resolve the entries (`E_eff` not below the unknowns) is doubled. The pilot that
  has `N` lines is the result; otherwise the lamp end of `N` lines is made and the pilots' lines
  are not kept: they are counted in the lamp end's lines, segments and draws (`pilot_lines`).
  An explicit count (`lines` > 0) holds as given.
- **The loop**: `u = F H u + S`, a cell's whole field part (KEPT and MIXED blocks) on its
  in-field, except in the cells whose field light goes by lines through them (6.7). The part of
  `M_RF` that is not smooth (a focusing body, an edge) stays in the bins of the field part for now;
  its size is measured after this change (6.2's `D_dir` on out-entries, the field against the
  particles) before anything is built for it.
- **The sequences** (a product of the lamp end, made with `b`): for the line-carried light that took
  at least one ray line before a cell's row wrote it, by landing (the cell of the row and the
  in-entry the line entered that cell by) and by SEQUENCE (the source's cell and the ordered cells
  whose ray lines the line took, cut at a stated length): the power that landed. It is the
  connectivity of the light that lines must carry: which entries receive it, from which source,
  through which cells. It depends on the operators and their placement, not on the solved light.
- **The read** (7.1): the field holds the light a cell's answer wrote in a row. A reader's line that
  reads the field at a face has taken the field-carried light arriving along it; the line-carried
  light arriving along it is not in the field, so the line GOES ON as a line: through passes and
  the ray lines of the events it meets, taking nothing from a cell's row (that light is field: it
  has been read), and counting the emission of a source it meets after at least one ray line. A
  source met with no ray line before it is the connection's (taken at the reader's event, as
  before): the two stay exclusive. A line the rule does not let read goes on as before. Where the
  sequences say that no line-carried light lands on the in-entry, the continuing line may be left
  out: a short cut, on by an option, held against the general path.
- **The truth by particles** (8): `before` is the crossings of particles that have taken no row
  line, `after` those of particles that have. The tally's walk is the cells' ray form and does not
  change with the setting; its LABEL does, by the same `ray_share`: at an exit after a row line
  `(1 - r)` of the particle is FIELD and `r` RAY (the part of the particle that is still the lamp's
  is `first_exit`, what `S` stands for), and at an exit with none it is RAY where the cell's
  field light goes by lines. `total` is every crossing (before + after) with no label: the solve's
  total of a face is its field (`u` on an out-entry, the in-field on an in-entry) plus the lamp
  end's rays' crossings plus the relation's crossings applied to the in-field, and that row is what
  the mechanism is judged by.
  THE FOUR BLOCKS of the definition have a truth that draws no label: a particle of the walk carries two
  weights (w_F, the light that is field, and w_R, the lamp's own rays) and at every visit of a cell, with
  beta the visit's throughput (the exit's weight over the weight it entered with) and r_F, r_R the model's
  share of lines for light that entered as field and as rays (the cell's share after a field-law event, the
  lamp end's share for the lamp's rays; whole or none where no event splits), books FF = beta (1 - r_F) w_F,
  FR = beta r_F w_F, RF = beta (1 - r_R) w_R and RR = beta r_R w_R, the entering pair kept until the exit, and goes
  on with w_F' = FF + RF and w_R' = RR. The light that came out of a visit as lines from field (FR) goes on as
  a third weight whose shares the model gives no key for: it is booked as a total only, never split. The four
  by cell and by out-face, with the standard error of independent batches and their sum against the unlabelled
  truth, are printed by `solve_truth` (`fourblocks`); the model's numbers of the cell stand beside them where
  the solve keeps them (the solved field out, the relation's lines, the lamp end's crossings).
- **The ray share in the lamp end and the relation** (5.2; the settings ALL_FIELD, ALL_RAYS, NEEDED,
  the receiver's spread `Operators::spread` is what the rule is given besides the beam; it holds the receivers'
  hand-on term, which IS added, with the factor of 5.2 (0 by default, the bound 1 and the point reader on request, `handon=`)): a line that
  leaves a cell after a
  field-law event is stopped there and recorded; a stage shares all its records by `ray_share` (the
  beam: one source's lines of the stage for the lamp end, one origin cell's lines of the stage for the relation), lays
  `(1 - r) w` on the out-entry (`S`, or G's row of the line's in-entry) and carries `r w` on, which
  makes the next stage's records. Each stage is ordered (records in the lines' order), so the result
  is the same for any number of threads. The lines count the entries they cross as rays (the lamp
  end's `crossings` by entry, the relation's `cross_*` by in-entry).

- **The four blocks of a cell, and where each is made.** The definition's operator takes field and rays
  in and gives field and rays out; every exit is both at once. None of the four is optional, and a kind
  that lacks one says so in its declaration (the run's `blocks` line prints the flux through each, so a
  block that is zero is seen at once):

  | block | a cell the framework builds by lines | a cell that expresses its own operator (the formula kind) |
  | --- | --- | --- |
  | field in, field out | the builder's MIXED block, the field share `(1 - r)` of every exit | its tables: IN to PRIVATE, PRIVATE to PRIVATE, and PRIVATE to OUT times `(1 - r_o)` |
  | field in, rays out | the ray share `r` of every exit after a field-law event, carried on by the relation `G` | the leaving lines of its private unknowns (`RayPart::leaving`), the share `r_o` of each exit carried on by the relation's rows of private unknowns (6.7) |
  | rays in, field out | the lamp end's and the relation's lines laid at their exits, `(1 - r)` | the row its answer writes at an event, times `(1 - e)` |
  | rays in, rays out | passes and ray lines; the ray share `r` of an exit after a field-law event | passes and ray lines; the share `e` of an event's field-law line, which goes on as a never-mixed line |

  `e` is the lamp end's `event_share` (`LampCounts::event_share`, with `event_depth` the number of such
  events one line may go on through; key `eshare`, `edepth`): at an event whose field law a row stands
  for, the row is written times `(1 - e)` and the event's field-law line is drawn and sent on with the
  weight times `e`; it enters the field at its next event with a row. The two shares never count a light
  twice: what `e` sends on is not in the row, and what the row holds leaves by the tables and by `r_o`.

**The share of an event with a row, by need (rays in, rays and field out).** An event with a row is field and rays at once by the same function as an exit: `e = ray_share(setting, true, bundle, spread)` (NEEDED: the smallest share at which the field share's bias is down to the lines' noise; ALL_FIELD 0; ALL_RAYS 1). The bundle is the arriving light on the patch's bin: the lines that land in one entry piece of the cell on a face's surface, from one source cell (the lamp end) or one origin in-entry (the relation), their landing weights over the piece's sub-cells and pooled grid (`BeamStat`, as for an exit's beam), and the spread is the mean over the piece's out-entries of the receivers' spread; the pilot pass (`make_event_shares`) gives `e` by cell and piece before the pass that carries the shares. A narrow bundle (a beam narrower than the piece) has `e` near 1 and goes on as the line it is; a bundle that covers the piece has `e = 0` and the row takes all. THE STATISTIC OF AN EVENT'S BUNDLE is by POSITION and BY CHANNEL: each real event is counted ONCE (its weight `w` into the sum, `w^2` into the square; `PositionCount`), in the position quarter of its point, so `n_eff = (sum w)^2 / sum w^2` is that of the events, and the degrees of freedom are those of the position classes (`position_stat`; the pooled grid is the finer version of the same estimate, the larger of the two is used, not their sum); an earlier form added each event as four entries of `w/4`, one a direction quarter, which made `n_eff` four times too large (four copies of one event counted as four independent observations, while the pooled grid counted it once). The direction quarters are used only where the event's response depends on its arriving direction (`EventRecord::directional`, a glossy lobe or a side of squares), and then the event is in ONE joint (position, direction) class, once; the follower cannot tell such an event from a uniform side by the row it receives (the rows of both are weights on the unknowns of a private set with `group` 1, and carry no arriving-direction square), so the flag is never set: a KNOWN LIMIT, events on sides of squares are recorded by position only. An exit's beam (`stage_shares`) has the same rule by channel: the statistic of each of the three channels, the share the largest. The share is made per bundle and per CHANNEL (the largest of the three), then the largest over the bundles of a piece: a red light on one half of a piece and a green on the other with equal totals is even in the channels' mean and a jump in each. WHAT ONE SHARE A PIECE CANNOT EXPRESS: the share is one number, every line of the piece scaled alike, so the field keeps (1 - e) of the arrival in the proportion of the arrival; the largest part of the arrival that is uniform over the piece (`a = min x_s / e_s`) needs a share by sub-cell, `1 - a e_s / x_s` (two equal sub-cells with arrival (0.75, 0.25): the uniform part is (0.25, 0.25), the lines (0.5, 0); a share 0.5 on every line leaves a field (0.375, 0.125), still uneven). A constant share is a bound paid in lines, never the exact split. THE LAMP END'S PILOT of these shares is thinned BY BUNDLE, not by block: it follows a regular sub-lattice of each bundle's own lines (a pencil's lattice every second point along both sides, a source's ordinary lines every fourth, a bundle of fewer than four lines whole), so every bundle has a line in it, and the bundles with no record are counted and printed in the lamp end's note (expected 0). It has `event_depth` rounds, each following with the table of the one before, since an event reached through an earlier event's field-law line is a bundle of its own (the record's bundle number carries the depth, `EVENT_BUNDLE_PER_DEPTH`); depth 1 is one round. The relation's pilot is a whole pass (no thinning) and has one round. The key `eshare=F` is a forced constant for comparison only; `edepth` bounds the chain. The row gives back exactly what the field-law line carries on: `give_back` returns the weight taken out of `S`, the line carries that weight, and where the line is not drawn the weight is put back (`LampLedger::event_given`, `event_restored`: counted, so that a leak shows in the ledger).

**The correction's solves.** A corrected solve starts from the solution it corrects (`SolveOptions::initial`) and has the first solve's structurally dark unknowns except those the correction itself lays light on; the sum of what the corrections lay over the targets is printed in the stage's note: it is zero where the table's first moments of all the targets of a column add to zero; the moments of the sink, of the lost share and of the lines the landing rule continues are laid nowhere, so where a column has those the sum is minus their part, booked in the ledger as `correction` (light the correction made or took).

### 6.7 The field light that a cell sends on as lines: the entry relation G

The elimination (ELIM, 6.6) has the second term of `A`, `F1 H (I - R1 H)^-1 R2 H`: field light that
enters a cell and that the cell sends on as lines (`R2`: a pass, a mirror's reflection, refracted
light, a narrow lobe: what the cell's answer does not write in a row). That light goes on by lines,
across cells, through every pass and ray line (`(I - R1 H)^-1`), until a cell's answer writes it in
a row, and it enters the field again at its first exit from that cell (`F1`), as 6.6 gives the lamp's
line-carried light. The default is the **entry relation** `G` (`backend/solve/relation.hpp`) for every
cell with a region and a ray part (5.1; the frame's `KEPT_CELLS`): `G` is the realisation of the second
term. The other realisation, the cell's own KEPT block (that light binned in its bins at its own
exit), is the cell's own split `R2 = 0` and holds for a cell with no ray part:

    G[global unknown <- global in-entry] : of the flux that enters by that in-entry (uniform in
    its bin, the builder's measure), the share that leaves the entry's cell as lines and is first
    written in a row by a cell onto that unknown (anywhere in the scene);

the target is ANY unknown of the field (formulation 9.1: a cell's answer writes its row on the
field's unknowns): that out-entry or that private unknown, as the lamp end's right-hand side takes
such rows. In the coarse level a value that lands on a private unknown is summed into the row of its
private set, like the blocks that end on a private set.

with, by in-entry, `kept` (the share that leaves its cell as lines) and `lost` (of that, what never
lands: absorbed on the way, sent to the sink, cut): `kept` is the row's sum plus `lost`. `G` is made
once before the loop (the frame's stage `kept relation`; by lines it is the lamp side's function,
and `relation_from_kept_blocks` makes the relation that holds exactly the chosen cells' own KEPT
blocks, `lost` 0) and applied in the loop in place of the chosen cells' KEPT blocks:

    u_out = (MIXED blocks and private blocks) x + G x_in + S ,        x = H u .

The light G lands on a private unknown of the solved field is in the private solution and in no
vector a cell's callback takes besides `RELATION_LANDED`: the frame gives it to the callbacks that declare
it (the flux landed on each private unknown, G applied to the solved `xu`). A kind whose private unknowns
are its patches' leaving light (5.5) takes it into the FIELD-carried arrival of the patch (the light of the
field's own operator that arrives by lines: 9.3; the line's row is written after the response, so the
arrival is that flux's INCIDENT twin, recorded where the relation lands it, over the patch's measure: nothing is divided by the albedo).

- **Which cells**: a vector by cell: every cell with a region and a ray part (the lines of a cell
  are its own split). The empty space is outside the relation because it declares `R2 = 0` (its
  passage is its table: the field that crosses the empty space stays field); a cell with no ray part
  has no lines to carry, its blocks stay in the bins.
- **The loop and the coarse level**: the round is `u' = T u + b` with `T = F X`, `F` holding the
  cells' other blocks and `G`; the coarse level is made from the same `T`: the rows of the skipped
  blocks are left out of `R F`, and the rows of `G` are summed into the coarse unknowns of their
  targets (an out-entry's block, a private unknown's set) like any row, so the plain and the two-level iteration solve one equation. The storage modes act
  on the blocks that stay (the MIXED ones). A cell with private unknowns or callbacks is as before.
- **The ledger**: of the light a chosen cell's in-entries sent on as lines (`kept x`), what `G` did
  not land (`lost x`) is its own line, `lost_by_lines`; with it the ledger closes. A cell's own
  `taken` is its input less its output less what left by lines.
- **The differences (6.2)**: a chosen cell's KEPT blocks are no lights of its out-entries; what `G`
  lands on an out-entry was written in a row by that entry's cell, so it is field light, one
  light over the rest of the entry's measure, already in `u_e`. An out-entry of a cell all of whose
  KEPT blocks are replaced is one light, `D_dir` 0; the in-entries follow.
- **The realisation**: `G` is the lamp side's `exit_relation` (one walk, 5.2): the builder's exits of
  an in-entry's lines, each split by `ray_share`, their ray parts carried on through every cell by
  the channels and split again at each exit after a row line (6.6, the stages), the field parts
  landing in the in-entry's row; the lines of an event as 6.5 takes them, the builder's cut
  (`builder_cut_weight` of the line's start). A chosen cell the builder did not make (`express` with
  a ray part) has its in-entries' lines walked as `kept_relation` walks them (its own row
  lines are its field part). The frame makes it from the builder's `max_events`, 64 times that for
  the segments of a walk and the builder's stream plus 2000 (the express cells' lines). The light that leaves a chosen cell as lines is not field at that
  cell's out-entries: `u` there does not hold it, and the cells where it re-enters carry it as
  their own response; the cells' absorption (`taken`) is less by what the lines book as
  `lost_by_lines`: the ledger moves light between the two lines and closes. A chosen builder cell
  is booked by its own sum in `taken`; the difference from the builder's own losses is
  `builder_gap` (the noise between two estimates).
- **The rulers of the realisation** (checks, not paths of the solve): `relation_from_kept_blocks`
  holds exactly the chosen cells' own KEPT blocks (`lost` 0), and `kept_relation` with the line
  stopped and binned at its first exit from the cell it entered (`cut_at_exit`) holds them to
  noise. With `G` from the blocks in the place of the chosen cells' blocks the loop gives the
  solve with the blocks applied, to rounding (`u`, `xu`, the ledger), for every content cell and
  for a subset.

**The incident light of a row (`Receiver::add_incident`).** A row's weight is AFTER the response (the event's weight times what the cell does with the light); a cell whose arrival is a state of its own (the formula kind's patch sides: the light that came in before the albedo) needs the light that ARRIVED at the unknown. For a line carrying LIGHT the cell writes it beside the weight: `add_incident(unknown, incident)`. The lamp side's receiver (`Follower::Rows`) holds it in a vector parallel to the right-hand side (`LampSide::incident`, product `lamp_incident`: the follower's buffer is S, laid_in, the crossings and the incident, each by unknown), and the event's share takes it back exactly as it takes the row back (`give_back`, `restore`: the share `r` that goes on as the field-law line carries its part of the incident with it). The relation's landing on a PRIVATE unknown has its incident twin the same way (`EntryRelation::inc_*`, a second value beside the landing row, made by the same lines: `take_row`'s third output), applied with the same solution as the landing (`apply_relation_incident`). Both reach the cells' callback after the solve beside the right-hand side and `RELATION_LANDED` (`CallbackTakes::INCIDENT`, `RELATION_INCIDENT`; `CellVectors::incident`, `relation_incident`), and NEITHER holds the correction's source: the incident of the lamp's lines is only what lines brought, and the field's arrival already has the correction (holding it in both would count it twice).

**The exit of a private unknown, field and rays at once (the relation's H, the scaled exits).** A cell whose operator is expressed on private unknowns (the formula kind: a patch side's leaving light) has no line of its own to share at an exit, and its private light leaves by the blocks private -> out-entry alone: field out only. The definition's exit is both: a cell that gives `RayPart::leaving` (the i-th of n lines of one private unknown, of the measure its tables were made with, weights summing to what one unit of the unknown sends out) has, for every private unknown `l` of a chosen cell, `n = l_p^2 l_d^2` leaving lines asked of their own cell as LEAVE lines in the relation's stage (the same follower, channels and cuts as G): an event in the cell is dropped (the table's private -> private part stands for it), a pass through out-entry `o` carries the share `r_o` of its weight on as a line through the cells until its first event with a row, where that cell's row writes it on its unknowns: `H[global unknown <- global private unknown]`, in the SAME relation as `G` (its source index runs over all unknowns; `kept`, `lost` and the crossings are by unknown), and `(1 - r_o)` of the exit stays the field's: the chosen cell's private -> out values are applied times `(1 - r_o)` (`EntryRelation::exit_scale`, by global out-entry, the one place of the factor: `apply_blocks`, `apply_from_cell`, the coarse level and the dark pass read it; nothing keeps a scaled copy). Per unit of `z_l`: `sum_o (1 - r_o) tau[o, l] + (the column of H + its lost) = ` the exit share of the column, to the lines' quadrature. The share `r_o` is `ray_share` of the beam (the leaving lines of the cell that pass `o`, by one pilot pass of the same lines, their `BeamStat` over the entry's grid) and the receiver's spread, as for a builder's exit; `share=field` gives H empty and the blocks unscaled (the solve is the earlier one bit for bit), `share=rays` gives `r_o = 1`. The loop is `out = (blocks, private -> out scaled) x + G x_in + H z + S`. The solution holds the flux through the four blocks of the definition (`FieldSolution::block_ff`: field in -> field out, `block_fr`: field in -> rays out, the kept share of G and H at the solved flux, `block_rf`: rays in -> field, the lamp end's `S` and what the relation landed, `block_rr`: rays in -> rays out, the crossings of the relation and of the lamp end's lines) and the loop's cost note prints them in one line.

### 6.8 The channels: the stored cell-to-cell step of a line

A line that leaves a cell through a face meets the next cell by geometry alone: where it goes
does not depend on the light it carries. A **channel** is that step STORED. For every **bundle**
(one out position piece of a face times one direction square: an out-entry of the assembly) it
is the list of the (cell, face) the lines of the bundle can enter next:
- through a shared part the list is the twin face (one entry: the line enters the other cell at
  the same point, no face is intersected);
- through the empty space the list is the faces its lines can meet FIRST: the faces the cone of
  the bundle meets that no blocker hides (below). A bundle whose cone meets no face is the sink.

The empty space's table (4) holds the same relation for the field (which in-entries an
out-entry reaches); its support is a SAMPLE of the list (it is taken at the nodes of the
quadrature, so a face seen only through a gap thinner than a node's part is missing from it).
The list is the whole of the relation, by geometry, and the table's support is contained in it: the field's cell-to-cell
relation and the rays' are ONE relation in two uses.

**The reach of a bundle** (a superset of the faces some line of the bundle meets first; the
construction errs on the side of keeping a face by `channel_pad`):
1. The cone. Every direction of the square lies in a box `B` of the face's own frame (x, y the
   face's axes, z the normal): the box of the concentric map's image of the square, widened by
   the map's reach between 9 x 9 samples, with z from the box of x and y. A face `F` can be met
   only if the box of the vectors from a point of the piece to a point of `F` (vertex minus
   vertex, in the face's frame) meets the cone over `B` (some multiple of a vector of `B`
   lies in it: per axis an interval of the multiple), and only if a direction of `B` looks
   against `F`'s outward normal (a line enters a region by a face it looks against). The square
   is taken as 4 x 4 parts, each its own `B` (a tighter cone): a face is kept if one part can
   meet it.
2. The blockers. A face `G` is met by EVERY line of the bundle when the piece lies in front of
   `G`'s plane, the 8 generators of the cone over `B` all look against `G`'s normal, and the
   points where the generators from the piece's vertices cut `G`'s plane lie inside `G`'s
   polygon (the cut of a plane with the sum of the piece and the cone is the hull of those
   points). Every face wholly behind that plane is never first and is dropped.
Since the nearest listed face a line meets is the first face it meets, the look-up gives the
live search's answer; a line that meets no listed face meets no region. One case asks the live
search: a line that misses a listed face by no more than rounding (`channel_pad`), counted as
a fall-back.

The channels are made once, by the frame, after the carrier and before every stage that carries
lines (`product::CHANNELS`, module `backend/channels`). A line finds its bundle where it leaves
(its piece and its square, by the cell's entry locator) and intersects only the listed faces,
the nearest wins (a tie by the keyed rank the carrier uses). `Channels::next` is the ONE
function by which a line finds its next cell: the lamp side's carry, the entry relation's lines
and the particle tally's lines (all the follower's) use it, and the read's ray part will use the
same. The carrier's live search (the tree over the regions, the faces across a point) is private
to it: it serves a line that has no bundle (it starts in the empty space, or no piece holds its
point) and the fall-back above. The cost table has two rows for them: the making (bundles, listed faces, seconds, in the
frame's own rows) and, under the rows of the stages that carry lines, the faces tested a line
over the steps, with how many steps were shared, listed, sink, without a bundle, fell back.

**Measured** (1,000,000 lines in random bundles against the live search, `room_glass`,
`room_fog` (a box on the floor) and two rooms with a door, hand-written cells, n 6, K 4): 0
lines differ, 0 fall back; faces tested a line 3.35, 3.42 and 3.48 against the live search's
19.3, 14.6 and 15.1 (a shared part costs none).

## 7. The read

### Split Gather (`gather=split`)

The one-push lookup separates two representations of the **same incident term**. In the general
case use the cell's own sample square and rank lattice. No private geometry is required. Stratify
the first narrow lattice as in Shared, including the next discrete response in the selected path;
keep distinct delta branches. Direct connections, emission and the receiver's segment remain local.
This is a checkpoint of an approximate quadrature, not a new transport equation.

Optional projection: use the angular plan and after-loop public reflection rows, with a distinct
split product bound to this solution. Eligible opaque axial diffuse supports use a partition with
centroid radiance. Bound other eligible unchanged-passage triangle sets by their world boxes
(up to eight); an unsupported layout or row leaves the general path. For a certified diffuse
receiver let M be the union of the boxes' angular footprints and dμ = cos θ dω/π. Compute
ρ ∫_{outside M} L_h dμ by polygon clipping, including M among the clipping cones. Compute
ρ ∫_M L dμ by tracing only in M. A box is **not** an opacity test. Project its facing sides onto
the cosine disk, subtracting previous boxes in both mass and sampling. Draw n = max(1, nearest
integer to μ(M) g²) conditional samples with weight ρ μ(M)/n. A bounded rejection batch either
succeeds before any traversal or is discarded; the independent rank fallback uses indicator(M)
with the original 1/g² weight. If projection fails, discard both parts and use the whole domain.

Share clipping plans in world tiles (side 2/5 of the source extent per square root of leaf count).
At eighth-tile spacing solve for the deterministic complement with unit reflectance on demand;
assign boundary nodes to their floor tile. Multiply by the actual receiver reflectance once.
Use point integration within three steps of another wall's bounds or a box, blending to bilinear
weights with a cubic smoothstep by five steps. Missing weights go to point integration. Nothing
random is interpolated. All plans and nodes expire with the projection; charge even first use.
Increasing g or repetitions alone cannot remove source and interpolation errors. In particular
this is not an exact shortcut for arbitrary cell laws. Use leaves=0 for the general path.

#### Shell control on split samples

`shell` bounds the inverse survival weight (integer 1–16, default 1: no thinning).
For `shell>1` the four-point fallback rule uses a shifted base-two net instead of the rank-one
rule: j/4 on the first axis and (1+bit_reverse_2(j)) mod 4 divided by four on the second.
Before the common random shift each half-by-half quadrant gets one point and each quarter
strip gets one. Each shifted sample still has uniform marginal law on the public sample square.
No change to conditional proposals, other sample counts or `shell=1`. Thus compare the two
estimators in expectation, not by matching individual directions at this budget. After the
cell has answered a gather sample with a straight PASS and its segment has been accounted for,
use the incoming entry (`xu` per measure) before crossing the gap. If not selected for control,
try the actual destination's outgoing entry (`u` per measure) on entry, excluding sources and
field-only destinations. Only the first crossing of a sampled field direction qualifies. Do not
predict internal passage, change the camera's direct term, or replace any mandatory sharp branch.
The projected complement, if present, is separate; this applies only to the remaining samples.

For a valid entry, let b be the radiance and d the sum of its position and direction differences,
both weighted by the current packet's channel weights. Exclude tails already at the walk limit.
Use p=max(1/shell, min(1, 2 max(d)/max(b))). This relative variation is a proxy, not a bound.
Missing differences, invalid or dark entries and unresolved controls continue without thinning.
At most one control is used. If p<1, B is b times the estimator share; return B
on rejection and otherwise add (1−1/p)B and continue with the share divided by p. The physical
weight and all subsequent sample keys stay unchanged. Thus B+Z(F−B)/p targets the same continuation
F even when the field contains light also sampled by connection. The finite sample can be signed.
The shell lookup and coin are additional operations, not free saved segments. This is an approximation
of the original read in expectation, not a correction of errors already in the solved field.

### Shared observations (`gather=shared`)

The optional shared camera lookup at one push reconstructs an indirect observation, not the pixel
colour. Keep the local row as a fallback. At an eligible surface reached by a primary or a
sharp continuation, evaluate the direct term locally and gather the indirect term from
sparse sites. A site uses the rank quadrature of a single expansion with the same source
ownership as the ordinary push. A terminal row already includes direct light: replace it
by direct plus reconstructed indirect, never add that sum to the row. Do not interpolate
emission, throughputs, discrete branches or the direct visibility. Use cell-authorized
surface responses only. A non-eligible event keeps its own field and ray parts.

Select sites on the camera lattice and by keyed thinning after sharp continuations. Within
a repetition, reconstruct in world space with a compact, normalized distance and normal
kernel over compatible sites of the same cell and side. No support means the original row.
The finite reconstruction introduces spatial error; it is not an exact replacement for
per-event quadrature. Refinement must reduce site spacing as well as refine quadrature.
There is no change to the operator, the solve, or the products a cell publishes.

For a parallel source, an unresolved overflowing visibility cell may still prove a shadow.
A retained plane with constant opaque coverage over the whole cell blocks the segment if its
endpoints are strictly on opposite sides beyond the map's roundoff allowance. Other planes
may be missing, so this cannot establish visibility. Keep the ordinary ramp after the centre
test and the exact transmission fallback for undecided segments. This changes only the read.

**Conditional sharing (`exchange=1`, experimental; off by default).** Within one repetition,
retain the contribution `c` of each root direction (all descendants included) and distance
`d` to its first event. A missing event stays local. Let `h` be the seventh neighbour distance
used by the reconstruction before masking. The far fraction is `a = clamp((d/h-2)/4,0,1)`
(zero if h vanishes). Form a symmetric graph from the positive site-to-site kernel weights;
scale each edge by 0.9 divided by the larger endpoint weighted degree. Multiple directed
observations of an edge count separately. Let `b` be one averaging step on this graph of the
mean RGB component per quadrature draw. Split off `F = sum a c max(0,1-1.5 b/mean(c))`
for positive mean(c), with `M = sum a`. **Retain the remainder** of every contribution at
its site. Apply eight simultaneous pair exchanges of F. For endpoints i and j each exchange
adds `w min(Mi,Mj) (Fj/Mj - Fi/Mi)` to i and subtracts it from j; skip zero masses. Here
`w` is the scaled weight times `exp(-40 ((bi-bj)/(bi+bj))²)` with zero contrast at zero sum.
Thus the unweighted site sum is preserved before interpolation, not necessarily the pixel
sum. This is a spatial approximation, not an unbiased estimator. No extra direction or
visibility query is requested. Spacing one bypasses exchange.

The read is (READ2) of the formulation (9.3), written as code: `y = s + R H y + F H u_F + F H u_R`.
A camera line is constant in free flight, so it asks the first cell it meets, and the cell ANSWERS
(5.1): its emission (`s`), the lines that go on (`R H y`: the same question to the next cell) and a ROW
(`F`). The row reads the arrival at the point from the solved field, which holds all the light (every light of a source enters the solve exactly once, 6.6), so a row read from the field misses none and counts none twice:

| term | what it is | who computes it |
| --- | --- | --- |
| `s` | the emission the answer gives (`value`, or an `EMIT`) | the cell; the read adds it by the classical rule (a line that is connected and meets a source with `toward` counts none) |
| `R H y` | each line the answer gives goes on as a line (a mirror, a refraction, a pass that turns): the existing walk | the cell's `line(h, i, u)`; the read follows it as a camera line |
| `F H u_F` | the FIELD-carried arrival: the row's weights times the solution (a look-up) | the cell writes the row; the read multiplies it by the solved field (`xu` at an in-entry through the reconstruction, `u` at the out-entry of a face the line ends on, a named product or a private unknown as the cell wrote it) |
| the sources' emission term at a PUSHED event | by `arrival=`: `map` (a source that declares a pencil: the lamp end's visibility map looked up at the event's point, exact edges, no line), `connect` (connections from the camera's side), a source with no `toward` by the lines; nothing at an event whose arrival is read from the solved field, which holds all the light | the lamp end's maps (`product::LIGHT_MAPS`) or the read's own connections |

The default is the read by look-up (7.1); the earlier read is kept whole as **the read by lines (the
fallback and the comparison)**, below it. A camera event whose answer has no row (a cell that gives
rays only) is read by lines, and the output says which cells were read by which path.

**The error of a picture, and what is read of it.** The error of a picture is the terms of 8.2 seen: a fixed bias
(the field's) plus the random deviation of the lines that are drawn, so a range: a centre (by refinement) and, with the runs of a
configuration, a width; the test is statistical (formulation 9.4).

- **(a) the reconstruction's own term** (an image), from the look-up's reconstruction, a FIRST-ORDER ESTIMATE and not a bound. For
  an in-entry `j` of the row (weight `w_j`) the reading line of the entry is reconstructed over the entries
  `s` around it (convex weights `c_s`, 7.1): `delta = sum_j w_j (sum_s c_s v_s - v_j)` (signed, with `v` the
  radiance times the entry's own measure: the reconstructed read less the read of one value an entry) and
  `span = sum_j |w_j| max_s |v_s - v_j|` (the weights times the largest difference between the neighbouring
  values the row combines). For a row on a named product or a private unknown the cell reconstructs itself
  and `span` is the row's total weight times half the range of the values it combines. `span` is the term
  reported (the size of what the one-value read can differ from the continuous field by, at first order);
  it assumes nothing of the sign.
- **The drawn lines' width in one run**: the standard error of the pixel's mean over `reps` repetitions, each with
  other keys, of the parts made by lines with a random number (a connection's lattice, the draws of a chain,
  the reader lines of an event with no row; `read=lines`: the samples' standard error). A pixel none of whose
  parts is drawn has 0.
- **The fixed bias, by refinement.** The error of a picture is a FIXED bias (what the bins cannot hold) plus the RANDOM deviation of
  the lines that are drawn: a centre and a width. The centre is estimated by refinement: the same scene at bins twice as fine,
  `centre = f x (picture at n - picture at 2n)` with `f` = 2 (the first-order factor; 4/3 the second-order one), `read_stats finer=`.
  (The earlier estimate from the curvature of the solved light, (CURV) and (PRED), is withdrawn: it integrated by parts as if the
  response were smooth inside an entry and dropped the first-order term, which is the corners, the parts' edges and the jumps; its
  stage and its pictures are removed.)
- **The width and the test (9.4, (Z)).** The width is the standard deviation, by pixel, of R runs of one configuration with different
  `batch=` keys (the lamp's lines, the lattices' shifts, the pixel's samples); the reference has its batches and its standard error.
  `read_stats` gives by pixel `z = (m - r - centre) / sqrt(v/R + sigma_r^2)` and `z0` without the centre, the shares of pixels with
  `|z|` below 1, 2 and 3 beside Student's of R - 1 degrees of freedom, and the slope and the correlation of `m - r` against the
  centre. The in-run `error` of one picture (`reps` repetitions) is that run's own width only.
- **The instruments of the acceptance (`read_stats`, `read_table`; each prints one line and writes its maps).** (a) THE ERROR BY
  SCALE: `m - r` split into its Gaussian low-pass part (`lowpass=` pixels, default 4: what no filter repairs) and the rest, the rms of
  each over the mean (`SCALES`, `_lowpass`, `_rest`). (b) WHAT MOVES WITH THE DISCRETISATION, with no reference: two pictures of the
  same scene at slightly different discretisations (`other=`: n and n + 1, a pencil count and the next): the low-pass rms of their
  difference over the mean (`_moves`): structure of ours moves, the scene's does not. (b2) THE PERIODIC PART (`band=`, `cols=`, `other=`): along a wall the profile of the picture at n and at n + 1: its strongest period and amplitude; the structure of ours has the period of the elements, which moves with n (`PERIODIC`). (c) THE ORDER: the low-pass error at n and 2n
  and its ratio (2 first order, 4 second), for the pixels within `edge_px` of a change of the cell met first (a part's edge) and the
  rest (`ORDER`). (e) ERROR AGAINST COST BESIDE PATH TRACING (`read_table`): per picture its cost (`_cost.txt`: line segments of the
  frame and of the read, geometric operations, multiply-adds, their combined count) and its low-pass and high-pass error against the
  reference; path tracing is `read=lines share=rays e=0 g=1 gd=1` at 1, 4, 16 samples a pixel.

What the read does not see: a jump of the light inside an entry (a shadow's edge across a piece), the light that turned
after a mirror or a refraction (`map` and `connect` take the lamps' direct light; the field holds the rest). With a reference the program writes
the signed difference.

### The read by lines (the fallback)

A camera ray is followed through the cells by the contract's question (the hand-over is the
identity on rays: at a face the ray continues into the cell on the other side with nothing
changed) to its first surface event at `p`, in cell `c`. The pixel is

    L = Le(p) + (rho / pi) (E_dir + E_ind)                                      (READ, EIND)

- `E_dir` (class 1): next-event estimation. A lattice of points on every emitter, each
  connected to `p` by a shadow ray followed through the cells; the emitter's own radiance.
  The points are drawn uniform in the SOLID ANGLE the emitter's triangle subtends at `p`
  (the area-preserving map of the unit square onto a spherical triangle), not uniform in its
  area: a point then carries `Le x cos x solid angle`, bounded however close the emitter is,
  where a point drawn by area carries `1 / r^2` and has no finite variance at an emitter
  that touches the surface it lights. This is the cell's answer to "a point of your emitter
  as seen from `p`" (the contract), so every reader has it.
  **A two-sided emitter** (a surface of a double-sided material that emits) is an emitter
  seen from both sides: its radiance `Le` leaves by its back as by its front. The connection
  therefore draws a point of it for a receiver BEHIND it as it does for one in front (the same map
  on the triangle with its front turned to the receiver), with the same density and the same
  choice of the emitter; a shadow line that reaches the emitter's plane at its back, with the
  emitter first met there, ends on it (it is the one met from behind first, section 2), and the walk's
  own hit of the emitter's back weighs against the connection's density from that side. Without this
  the light of a two-sided emitter toward its back is counted by the walk and by no connection, and
  a furnace that holds one (a perforated plate of the room's own material) reads dark.
  **A surface in the plane of the receiver, facing the other way** (the back of a partly covered plate
  and the wall it lies on: the two surfaces of section 2 at two depths) is seen from the receiver over a
  whole hemisphere at no distance: the connection has no solid angle for it (the receiver is in the
  triangle's plane). Its emission is the walk's own hit: a line that leaves a smoothing event and meets
  first a surface of the event's plane counts that surface's emission as the walk's form does, and the
  connection draws nothing there, so the light is counted once.
- `E_ind` (classes 2 and up): a lattice of `g x g` directions about the normal, uniform in
  projected solid angle. Each is followed inside `c`; at a surface event `q` the walk adds
  `(rho_q / pi) E_dir(q)` (one emitter point) and continues with weight `rho_q`; when the ray
  exits `c` through a face it **reads the field**: the mean radiance of `xu` at the in-entry
  that holds the exit (the same rays, seen from the other side: the out-entry of the neighbour
  handed over; unreflected light is never read from a table: it is the direct light already
  taken at the last event).
- **The boundary between field and rays, one number `e >= 0`.** Bins decide only WHERE a
  line stops being a ray and reads the field; they never decide what the picture is. Coarse
  or badly cut bins mean that more lines go on as rays (a cost), never a picture with the
  bins in it. The rule is the identity of a field read: an entry `E` holds the mean of the
  light over it, and a reader of weight `w` that reads the mean instead of the light errs by

      I - I_field = sum over E of  integral over E of (w - mean_E w)(L - mean_E L)

  exactly: the covariance of reader and light INSIDE each entry, zero when either is uniform
  there. That error is a bias with the entry's outline (neighbouring pixels read the same
  entry with the same sign), so it is not traded against noise: a line reads an entry only
  where its bias stays below `e`, the fraction at which an outline is seen, and goes on as a
  ray otherwise: through the face into the next cell, by the same walk, reading where the
  rule next allows. `e` is a QUALITY KNOB of this fallback (not part of the definition: the look-up has none),
  and `D_pos`, `D_dir` are first-order ESTIMATES of the covariance (COV), not bounds (6.2). For a line that would read
  in-entry `E` after a last segment `d`:

      w ( b_pos(t) D_pos(E) + D_dir(E) ) <= e L(p),     t = d / sqrt(area of E's piece)

  channel by channel (a line reads only if every channel allows it).

  - `b_pos(t) = 1 - (t^2 / (t^2 + 1/2))^(3/2)` is what the piece cannot hold of the READER
    in position: the fall of a point reader's density from the centre to the corner of a
    square piece seen head-on at `t` sides (1 at the face itself, 0.46 at one side, 0.16 at
    two, 0.05 at four). In direction a point reader is never uniform in a square (from one
    point every position of the piece is seen in one direction), so the direction term
    carries no such factor.
  - `D_pos(E)` and `D_dir(E)` are what the entry cannot hold of the LIGHT, in position and
    in direction, as radiances: products of the solve (6.2), looked up by the read.
  - `w` is the line's weight: 1 for a line of the lattice at `p`, times the albedo of every
    event the walk has passed since.
  - `L(p)` is the reader's own light, the thing the bias is a fraction of:
    `(E_dir(p) + E_ind(p) of the bare field) / pi`, the second term being what `e = inf`
    gives for the same lines (each read at its first face: a look-up along segments the
    walk makes anyway). A pixel in a dark place is therefore held to the same fraction of
    its own value as a pixel in a bright one, and no scale belongs to a cell or a face.
  - `e = 0` never reads: path tracing with next-event estimation, followed through the
    cells. `e = inf` reads at the first face: the bare field, a diagnostic and not a
    read-out. There is no other number: no distance in bin widths is given by hand.
  - The lattice of directions is shifted for each pixel by a keyed offset, so that the place
    where lines change from reading to going on is never the same line for a row of pixels.

**The control's walk ends by an unbiased roulette** (the cell-free reference tracer). After every
event, a smoothing one or a sharp one, let `w` be the largest channel of the weight the path
carries after it. The first `N` events of a path never end by the roulette (`N` is the argument
`--roulette-from`, default 3: the best of N = 3, 4, 5 by the time for 1 % a pixel in the measured table); the largest channel of the weight after event `N` is `w_N` (1 for
`N = 0`, the weight a path starts with). From event `N + 1` on the path goes on with probability
`q = min(1, w / w_N)`, decided by one more keyed number of the sample (its event and purpose), and
with the weight `weight / q`, so that after a roulette the weight's largest channel is `w_N` and it
never falls below it; a path whose weight is 0 ends (it adds nothing). The events are counted in the order the path meets them: every smoothing
event and every sharp event of a passage (a mirror, a smooth dielectric's branch) is one, a free
passage through a partly covered surface is none. For `N = 0` this is the rule with `w_N = 1`: the
weight never falls below 1. The expectation of everything the path
adds afterwards is unchanged (what it would have added with weight `w` is `q` times what it adds with
weight `w / q`): the picture's mean is the integral with nothing cut, and the cost of a path is its
expected number of events, `1 / (1 - rho)` for a diffuse walk, not the `N` below. There is no
cut by `rho_max` and no cut by weight in the control. Two things end a path otherwise: `--events=N`
(a cut after `N` surface vertices, for comparisons with the cells' paths, reported as the weight
it cut), and the stop of a chain of sharp events: a line whose weight does not fall (a drawn dielectric
branch keeps 1; a line trapped by total reflection inside a body) cannot be ended by the roulette.
It is absorbed at the `N`-th sharp event of a passage, `N` the least number with `rho_max^N <=
sharp_chain_cut_weight` for the scene's largest albedo, and the weight it absorbs is TALLIED: the sum of
the largest channel of the weight absorbed by the stop over the sum of the samples' camera weight (1 a
sample), printed with the batch and kept beside it. A line trapped carries nothing out, so ending it
is exact; a long chain that would have escaped is the only bias, and the tally bounds it.

**The walk's cut** (the traced estimator, through the cells). A path is cut after `N` events, `N`
the least number with `rho_max^N <= 1e-9` (`walk_cut_weight`) for the scene's largest albedo
`rho_max` (the law's largest albedo for a surface of the metallic-roughness law, 13.1): what
the cut leaves out of a path is at most its carried weight, `rho_max^N <= 1e-9`, times the
largest radiance a line can bring over `1 - rho_max`. In a scene with no such surface that is
the whole rule: the cut is the number of events alone (so a mirror's weight `k` leaves a
picture and its twin scaled by `k` equal to rounding). In a scene with one, `rho_max` is the
surface's (0.996 of a metal, against 0.7 of a wall: 2,000 events against 60), and a path also
ends the moment the weight it carries is at most `1e-9`: what it could add after that is
bounded by the same quantity, the weight times the largest radiance over `1 - rho_max`, that
the cut by events leaves out. Both report the weight they cut.

**The walk's own form of the direct light (for checks).** The same integral without next-event
estimation: the emitted radiance is counted wherever the walk meets it, at every event, and
no emitter point is drawn. It is the control's and the traced estimator's second form and is
used by checks only: in the furnace every path is then `Le (1 + rho + rho^2 + ...)` exactly,
with no variance, whereas next-event estimation by area has no finite variance where emitter
and receiver meet at an edge; and on the scenes the two forms must agree within their noise.

Three pictures are made of every scene, by one program:
1. **path tracing**: one list of all surfaces, no cell (the control);
2. **traced**: the same estimator with every ray followed through the cells by the contract
   (`e = 0`); with the same random numbers it must equal 1 path by path;
3. **field**: `e` in {0.01, 0.02, 0.05}, and `e = inf` as the diagnostic.

### 7.1 The read on unified cells

**The read by look-up (the default, `read=lookup`).** The read (`backend/read/`: `camera_read`, `reader`, `reconstruct`,
`lights`) sees a cell only as a unified cell. It is given the assembly, the solution (`u`, `xu`, the cells' named products),
the lamp end's light maps (`product::LIGHT_MAPS`), the carrier of every source, and, when it is made, the predicted error.

1. **The camera is a pencil (7.2).** The pixels' lines are the regular lines of one origin: a fixed lattice of `lat x lat`
   positions in each pixel, no random number (the camera at `lat` times the pixels, its pixel centres). Their first
   meeting is found ONCE by the pencil's map for all cells that lend triangles and pass unchanged
   (`PASSES_UNCHANGED`); a cell that does not is a MEETING AT ITS FACE: met where the line enters its region, it answers the
   line itself; a cell with no ray part, or that gives the field only, is where the line ends (its region is its
   visibility). The line is resumed from the meeting (the entering face of the map's crossings, or by the region's planes for
   a meeting at a face); no cell before it is walked. A line the map has no entry for is walked from the camera and
   counted (`walked from the camera`). By lines the map is the comparison (equal entry by entry, 7.2).
2. **The cell answers and the read follows the answer and nothing else.** The value is added by the classical rule; each
   line the answer gives (`line(h, i, u)`) goes on as a camera line; the row is read:
   - the unknowns of a named product or a private set: weight times the value as the cell wrote them;
   - an in-entry (or, at a cell the line ends on, the out-entry of its face): through the RECONSTRUCTION (below), or as
     one value an entry with `recon=0` (the comparison).
   An event whose answer has no row is read by lines (the fallback below), for that event only.
   The read by look-up asks every cell with `Line::rows` true (5.1): a cell whose row stands for what a line does at
   random (a medium's collisions) answers the camera's line with no draw, the weight `e^{-sigma_t L}` and the collided
   part in the row; the read by lines asks with it false and is given the collisions as lines.
3. **The sources' emission term at an event the weight is pushed through (`arrival=`).** The solved field holds ALL the light,
   the sources' first flight too (an area lamp and the sky as field; a point, a spot, a directional light by their rows of the
   lamp end). An event whose arrival is READ from the field (the camera's event at `push=0`, a fragment of the first pass of the
   gather, the end of a pushed line) takes nothing besides the row times the solution: no map, no connection, no deposit. An
   event the weight is PUSHED through (formulation 9.3.1, (PUSH): the camera's event at `push >= 1`, a fragment of a later pass,
   a reader's event on a pushed line) takes the emission term itself: `map` (the default) for every source cell all of whose
   pencils have a light map: the kernel toward the source (`kernel`), the source's declared strength and law (`Source::pencils`),
   and the map's SEEN or HIDDEN at the event's point (`visible_exact`: a point the map is not sure of is resolved by one line of
   the general path, so the answer is exact); no line. Every other source that has `toward` is taken by connections (a lattice of
   `gd x gd` points a source at the camera's event, one point at a reader's event, by a keyed offset, the event's kernel, the
   segment's `transmit`); `connect` takes every source so. A source with no `toward` is taken by the lines: its emission is
   counted where a line meets it (`Reader::counted`: not when the line left an event that took the sources and has not been
   turned since; a turning pass clears that, with `mapped_taken`). The light the relation landed on a side of squares is leaving
   light, read as a row item on the kind's product `leaving_landed` (5.5): ONE VALUE A SQUARE; the read evaluates it as any named
   product's item.
   **A closed solid displaces the medium.** The medium does not exist inside a closed solid that transmits (glass): the optical
   length of a segment is its length less the intervals inside such a solid, the same for the tables, the lines, the connections
   and the gather. Along a segment the formula kind finds them as the tables do (`State::solid_intervals`: the entering and
   leaving crossings of the same closed mesh, a tree over the pieces of those meshes; a mesh whose first crossing along the segment
   is from behind began inside). A segment that starts on a surface of such a solid has a hit on that surface's own piece at the rounding of the point's distance from its plane (the tables' lines exclude it by the plane of the start piece, which the connections' and the gather's segments, starting at an event whose piece they do not carry, cannot do, and no tolerance is written for it): a segment that leaves the solid meets that hit from behind and the interval it opens, because the segment began inside by the rule above, is closed by it at once, a length of the rounding (about 1e-17 in double: 3.6 million calls of a glass ball in fog, 1.1 million with such a hit, the picture equal to 4e-16); a segment that goes into the solid has it from the front and opens the interval where it should. The connection's `transmit` takes `exp(-sigma x optical length)` of the chord inside the region;
   `RayPart::medium_row` leaves the pieces inside a solid out and counts each box piece's collided part by the optical depth at its
   ends; an answer's own row also cuts by them (a line that leaves a piece of a solid toward its back began inside).

   **Lines a cell ended by its work budget** (`Answer::unresolved`, a line trapped in glass) are counted (`unresolved_lines`) and
   their flux is booked: the pixel's share of the line times the weight the answer says it still carried (`unresolved_weight`, a
   channel each), printed beside the count, so that the picture's missing light is a number.

   **The emission of a source is counted once, path class by path class.** (1) The camera's own line meets an emitter (`connected`
   false): the emitter's value, once. (2) A pushed event `x` and a node line that reaches an emitting surface `y`: the event took the
   source's emission by its map or connection (`D = T E`: only a source with `toward`, from a cell with a kernel), and the gather reads
   from `y` its light WITHOUT that emission, `U = L - E` (a fragment's run counts neither the emission of a source the line's event
   took nor a mapped one; the emission it left out is kept beside it, `GatherFragment::emitted`); an emitting and reflecting surface
   gives its reflection `U`, never the whole `L`, never nothing; an event with no kernel (nothing connects from it) adds the kept
   emission, so it is counted once there too. (3) A source with no `toward` (nothing connects to it) has no `D`: the fragment or the
   line that meets it counts its emission. (4) A point light, a spot, a directional light have no surface: `D` only. (5) After a
   mirror or a refraction (a change of direction) the connection did not cover the turned path: `connected` is decided anew and the
   source met there is counted; a straight null pass (a partly covered surface's pass line, weight `1 - a`) keeps it, and the product
   of `1 - cover` is the connection's own (`transmit`) and the map's SEEN. (6) In a medium the connection carries the extinction
   and the scattering is a new event: a box takes the sources' term itself (`build_boxes`) and its node lines read the fragments as
   in (2); the in-scatter along a line is the boxes' SOLVED value, the field's, which holds the first flight, and no emission is added
   to it. (7) A node whose line leaves the scene: the environment's radiance only where no source term takes it (a source with no
   `toward`). The mark `connected` means "on this straight chain the emitting end points were already taken by the connection": it
   suppresses only the emission (`Reader::counted`), never a surface's reflection.
   **The row of an answer that is not an event** (a medium's in-scatter along the segment a line crosses: formulation 9.5, "the
   read"): the rows of PASS, EMIT and ENDED answers are read like an event's (row times the solution, `segment_rows`), along the
   camera's segment, along every reader line and along a pushed line; at an event the weight is pushed through, the first
   `Answer::segment_row_items` items of its row are the segment's and are read, the rest is the event's own and is not. The push
   through the collisions of the medium: a medium's collision is an integrating event over the whole sphere (the phase function its
   kernel), and the direction lattice covers the sphere, so THE MEDIUM'S BOXES ARE GATHER NODES (`Reader::build_boxes`; the cell gives
   them by `RayPart::medium_boxes`: centre, the index and the number of its arriving states, the albedo, whether the phase function is
   isotropic; `collision_handle`; and `medium_row`, the cell's own row for a straight segment). A box stores the gather's radiance at its
   centre BY DIRECTION NODE: for each node of the lattice the light of the next fragment (or the environment's) times the transmittance
   of the node's segment (every cell it crosses: `segment_transmittance`) plus the in-scatter of the boxes that segment crosses (below),
   once after the passes. For an ISOTROPIC phase function the box keeps one value, the mean incident radiance,
   `(1 / 4 pi)` the sum of the node's solid angle times that radiance, plus the sources' emission term at the box (maps and
   connections through the collision's kernel) over the albedo (the row has it): SPACE 3 numbers a box. For a phase function that
   depends on the direction (a box of squares) the box keeps the radiance of every node: SPACE 3 x the lattice's nodes a box
   (`box_values`, printed), and a segment that crosses it reads, with the sum of the row's weights on the box's states, the value
   `sum_k p_k L_k dOmega_k / sum_k p_k dOmega_k`, `p_k` the phase function (the cell's kernel of a collision, along `-d_k` toward the
   line's reverse) of the node's direction toward the line, `L_k` the node's stored radiance, `dOmega_k` its solid angle (a constant
   radiance reads exactly itself), plus the sources' term toward the line over the albedo. A segment of the read that crosses a box
   reads this value with the row's weight `(e^{-sigma t1} - e^{-sigma t2}) varpi` instead of the solution's (PIXEL `box_reads`), at
   `push >= 1`: no box keeps the solution's value, no `k = 0` read is left inside the picture. THE MEDIUM ON A GATHER LINE: between a
   node's point and the fragment it sees the medium attenuates and in-scatters: the fragment's value is multiplied by the
   transmittance of the cells crossed and each box crossed adds its row weight times the box's SOLVED value (the solution's product,
   the `k = 0` read of that box: at `push = 1` the gather reads the field, so this is the field's value, never a stored gather: no
   circular definition). The raster realisation takes the boxes crossed along the node's direction from the medium's regular boxes
   directly, through the cell's row for the segment (`RayPart::medium_row`, the same function that writes the row of an answer: the
   cell's walk over its box lattice, with its phase function), the lines realisation gets them from the cell's answer as before
   (`segment_row_items`). The gather is usable with a cell that holds a medium (its triangles are lent). EVERY landing of every form
   (the node's centre, `share`'s fragment across, a `levels` child, a patch's node of `nodes=M`) is given its WHOLE value along ITS OWN
   segment by one function (`Reader::landing_value`, and `escape_value` for a node that leaves the scene): the fragment's light, the
   emission the fragment left out put back where the event has no kernel (nothing connects from it: an area lamp's, and an environment
   that has `toward`), the transmittance of the cells crossed and the in-scatter of the boxes crossed. **What a box is read from, one
   rule:** the passes over the fragments (the fragments' own runs and the in-scatter along a node's line) read a box's SOLVED value (the
   `k = 0` read: the stored gathers of the boxes are made from the fragments, after the passes, so a pass cannot read them); the
   camera's side (its pushed events and the lines that go on from them) reads the box's STORED gather. **A source with a rest** (the part
   of an emitter that is no pencil, `Source::emit_rest`, `rest_power`) is not MAPPED: the maps carry the pencils only, so such a cell is
   taken by its own connection (the whole source), and every light of a source is taken once.
4. **The reconstruction (9.3), with linear precision.** The value of a field at a reading line is
   `u(x) = sum_q phi_q(x) (u_q + g_q . (x - c_q))`, `phi_q = psi_q / sum psi`, over the entry's piece and the pieces of the same
   part near it (its neighbours and theirs, `CellEntries::neighbours`, and across a part's border
   `CellEntries::across`, the pieces of the same face and another part that share an edge, UNLESS one of the two is STRUCTURALLY
   DARK (6.4: nothing can ever put light on it; a piece is dark when all its entries are): light is continuous across a part's border
   where both sides can be lit and discontinuous where one cannot, and the read follows that, not the parts), `psi_q = max(0, 1 - d_q / h_q)`
   (`d_q` the distance of the point to the piece `q`, `h_q` half the side of the square of the mean of the area of `q` and of the piece the point is read in: the weight one piece gives the other is the weight the other gives it), `c_q` the piece's centre and
   `u_q` the entry's radiance; `g_q` its slope, per axis of the face from the neighbours found along it (the centres' line, the longest
   shared edge): centred where both exist, one-sided where one is missing (a part's EDGE: a room's corner, an object's edge), 0 where
   none, LIMITED MONOTONE (`monotone_scale`, `core/slope_limit.hpp`: the one limiter of the empty table's correction, the formula kind's
   slopes and this): along each axis the linear light about `u_q` over the reach of `psi_q` stays within the range of `u_q` and its
   neighbours' values along the axis, so a plateau beside a jump (`u_q` at an end of the range) has slope 0 and nothing overshoots;
   the axes together stay within `u_q` (non-negative). The weights alone (a convex combination) read an exactly linear field with an error
   that is periodic with the pieces (0.083 of the difference of two neighbours at a quarter of a piece with this `psi`): a FIRST-order
   ripple over every surface with a gradient; the nodal form is exact for every linear field (`sum phi = 1`), continuous, second order,
   non-negative, and a jump is cut by the limiter; the one-sided slope is what continues the field linearly at a part's edge, where the
   held nearest value was first order exactly where the light varies fastest. In direction the bilinear tent between the squares'
   centres has linear precision and is kept (the product of the two); at the hemisphere's edge it continues linearly from the two nearest
   squares, limited the same way. `recon=` is 1 (this, the default), 0 (one value an entry) or 2 (the earlier convex weights with the edge
   held, for comparison). It serves the in-entry rows, the out-field of a cell a line ends on and the direction squares; it does NOT serve the
   formula kind's rows (their reconstruction over patches is the kind's own and carries its own ripple: the camera's receiver adds weight x
   value for ANY named product's unknowns, so the kind's `slopes` product, with the weights `phi_r (x - c_r)`, is read by the same row) nor a
   medium's boxes (the kind's). The reconstruction changes the read's own term only.
5. **No random number of the pencil.** In the default path the lines walked a pixel are the chains' (the lines an answer gives),
   the connections of a source with no map, and, for an event with no row, the fallback's lattice; the output
   counts each, per pixel, beside the row entries a pixel.

6. **The direct term of an area lamp (`dform=`, `dm=`).** An area lamp's pencils are its BINS (the centres of the `p^2`
   congruent triangles of a piece's edge subdivision, one pencil and one map a bin, 7.2); the lamp's light at a pushed
   event `x` is the sum `E(x) = sum_k L_k G(x, y_k) a_k v_k(x)` over the bins, the kernel, the strength and `1 / r^2` at
   the bin's centre `y_k`, and `v_k(x)` the share of the bin that `x` sees. A point sees part of the lamp: bins wholly
   seen (`v = 1`), wholly hidden (`v = 0`) and the bins that an occluder's edge cuts as seen from `x` (`0 < v < 1`).
   The five forms differ only in `v_k`; `dform=` names one (`point`, `ramp`, `share`, `march`, `lines`; the default is
   `ramp`, today's), each is tested apart, and in each `v_k` is in `[0, 1]`; in `march` and `lines` a bin that no neighbouring
   bin's map disagrees with is its centre's 1 or 0 with no work beyond the look-up (`share` reads the edge in the bin's own map
   for every hard bin and asks no neighbour), the per-patch list and the maps' products are
   as before, and the statistics line prints per pixel the bins summed, the bins cut, the bins undecided and the lines
   sent, counted alike in every form: a bin resolved by lines (the form `lines`, or the undecided bin of another) is
   undecided, its lines are sent, and it is cut when the share that arrives is fractional; a bin resolved by the form's
   geometry is cut when its share is fractional. Only the pencils of an emitter group are bins: a sky's node, a point and a spot are read as before.
   - `point`: `v_k` is the centre's map, 0 or 1 (a point the map is not sure of is resolved by one line, 7.2). The sum
     is `K` hard shadows, order one in the bins' pitch: the penumbra is a staircase of `K` steps of the lamp's share
     `a_k / A`, the bins' outline.
   - `ramp`: the edge ramp of 7.2 (the share by the nearest change of the map, the span from the point's own depth).
   - `share`: the bin's exposed share by the edge's position. In the map of bin `k` the nearest boundary between the
     lattice cells that are lit for `x` and those that are shadow for it is the shadow's edge, found as 7.2 says and
     fitted by a straight line through the boundary pieces within two and a half cells of the nearest (the staircase
     of the cells averages out); the signed angle `theta` from the direction of `x` to it (positive on the lit side,
     along the unit vector `n` perpendicular to the direction, toward the lit cells; the edge's normal in the lattice goes to the
     angular plane by the inverse transpose of the lattice's map `J` (index step to angular displacement), `n' = J (J^T J)^-1 n`,
     so that `n' . (J t) = 0` for a tangent `t` of the edge, and `theta` is the distance in cells over `|n'|`, never `J n`) and the blocker's distance `d_b`,
     that of the shadow cell next to the edge, belong to the EDGE: nothing of the point's own depth or the receiver's
     enters them, so both sides of an edge find the same one (the ramp's one-sided penumbra and its span from each
     point's own depth are gone). Moving the lamp point by `delta` along `n` turns the direction to `x` by `delta / d_x`
     and the direction to the blocker's edge by `delta / d_b` (`d_x` the distance from `y_k` to `x`), so the angle
     becomes `theta + kappa delta`, `kappa = 1 / d_b - 1 / d_x`: the shadow edge on the receiver moves by
     `delta (d_x - d_b) / d_b` and the bin sees `x` where `(y - y_k) . n > -theta / kappa`. `v_k` is the share of the
     bin's triangle on that side, exact (a half plane cutting a triangle); for a bin whose width across the edge is
     uniform it is `clamp(1/2 + theta d_b d_x / ((d_x - d_b) a), 0, 1)` with `a` the width, the form of (PEN). It is
     ANTISYMMETRIC about the edge as a sum (the same edge and blocker from both sides), and the sum over the bins of
     `a_k v_k` is the lamp's exposed area for ONE STRAIGHT EDGE (a straight blocker edge, a planar lamp) exactly; the
     errors are the edge's curvature and the change of `d_b` across the bin (second order in `a / d_b`) and the
     position of the edge read from a lattice (a fraction of a cell, of mean zero over the keyed shifts). The first-order
     law needs the blocker farther than `edge_first_order` spacings; where a blocker is nearer, where a second change of
     state lies within the band (the cells along the edge's normal through the point change state twice: a slit, a thin
     blocker) or where the band leaves the view that holds the point, the bin is UNDECIDED and goes to `lines`.
   - `march`: the border of the lamp's exposed part, as seen from `x`, between the bins' centres, with no blocker's
     depth. Where a neighbouring bin's centre map disagrees about `x` (one sees it, one does not), take each centre's
     signed angle to its map's edge (the `share` form's `theta`, positive where that map sees `x`, negative where not)
     and, in the bin's own plane, the linear field through its centre and its neighbours' centres (the least-squares
     slope of the differences, of at least two neighbours that span the plane); the bin's `v_k` is the area of its triangle where that field is positive over its area. Where a centre's
     angle is the same linear function of the lamp point, as it is for one straight edge (it is `theta + kappa delta`
     above), the border is the true one: EXACT for one straight edge across a bin and its neighbours, whatever the
     blocker's depth. The model is one linear field a bin (not continuous across bins); its error is the edge's
     curvature over the bins and the quantisation of the angles (as `share`); a bin with a neighbour that disagrees
     and no edge in the neighbour's band is undecided and goes to `lines`. The model has two unknowns (the gradient): a bin
     with fewer than two usable neighbours, or neighbours whose centres lie on one line with its own, is undecided and goes to
     `lines`, never fitted by the minimum-norm slope (which knows one projection of the gradient only: on the triangle
     (0,0),(1,0),(0,1) with the complement's centre as the one neighbour and the value `x - 1/2` it gives `(x + y - 1)/2`, a
     positive share of 0 where the truth is 1/4).
   - `lines`: a bin whose centre map disagrees with a neighbouring bin's about `x` sends `m x m` regular lines (`dm`,
     default 2) from `x` to the centres of the `m^2` congruent triangles of the bin's own subdivision, each resolved by
     the general path (a connection's transmittance of the segment, as a look-up's unsure point is resolved), `v` the
     share that arrive; the other bins are their centre's. Any occluder, any number of edges, a curved edge: the error
     of a cut bin is the share of its sub-triangles that the edge crosses, first order in `1 / m`, of no sign in the
     mean of many points, and the cost is `m^2` lines a cut bin.

**The read by lines on unified cells (the fallback, `read=lines`; its mathematics as before).**
Section 7 gives the mathematics of this read; this is its form on unified cells (5.1). The
read (`backend/read/`) sees a cell only as a unified cell: it never reads a triangle, a material or
an albedo, never asks what kind a cell is and never refuses a legal operator. It is given
the assembly (the global numbering, each cell's entries) and the solve's solution (`u`,
`xu`, `d_pos`, `d_dir` by entry, the cells' products), after `prepare_operators` has bound
every cell to the assembly's entries. `xu` holds the FIELD-carried light only (formulation 9.1: light
that a cell's answer has written in a row), never light that is still carried by lines; its radiance
at an in-entry is its flux over the measure.

A pixel is one sample of the following, the mean of its samples (each with its own keyed
shift of every lattice) and the standard error of that mean.

- **The camera line** carries radiance and is carried from cell to cell (a pass keeps or
  turns it; the empty space is crossed to the next region; a line that has left every region
  is the empty space's, whose answer is the environment's emission). It never reads.
- **An event** of handle `h` met by a camera line takes (i) its emission, by the classical
  rule (counted unless the line is connected and the cell's source has `toward`); (ii) the
  direct light by connection: every cell with a source and `toward`, a lattice of
  `gd x gd` points a source shifted by a keyed offset, the event's kernel, the transmittance
  of the straight segment through every cell it crosses (the product of their `transmit`),
  over the density in the source's measure; (iii) each of its `n` ray lines goes on as a
  camera line (the sharp chain: weight by the draw, not connected, a new event of its own
  later); (iv) the part of its response that its answer writes no row for: the lattice of `g x g` draws of
  the response drawn as one line by the cell's own law, `line(h, n, u)`, `u` shifted by a keyed offset, each a **reader line**: connected where the
  event has a kernel, weight by the draw, standing for `1/g^2` of the event (a draw of weight
  0 is not carried). **The work along one path is bounded by its length.** A lattice is drawn
  only at an event met by a CAMERA line, and a camera line is the camera's own line and the
  ray lines (iii) of the events of that chain: so there is at most one lattice an event of the
  camera's own chain (a mirror seen by the camera, then a wall: the wall's event is the first
  event with a field law and gets the lattice that integrates the pixel's light). Every line of
  a lattice and every line that descends from one, ray lines of its events included, is a
  reader line of that lattice's tree and takes ONE draw an event (an event of a reader's line
  never starts a lattice, whatever its kind: a medium that scatters every line along a ray
  line, a glass ball). The estimator is the same sum (each line of the walk's tree is
  followed, each with its weight by the draw); only the lines spent differ: along one path the
  work is the number of events of its chain times `g^2`, plus one draw an event in each tree,
  and it does not grow with the events a path may take.
- **A reader line** may read only while it is connected (its unreflected light was taken by
  connection at its last event and nothing has turned it since; a pass that changes the
  direction turns it; the read also needs every source of the scene to have `toward`, else no
  line reads). Where it leaves a cell by a face it asks the rule of section 7 for the in-entry
  of that cell that holds (the point, the reverse direction): `w (b_pos(t) D_pos + D_dir) <=
  e L(p)`, channel by channel, `w` the line's weight relative to its event's, `t` the path
  length since the last event over the root of the entry's piece area, `L(p)` the reader's
  own light per unit weight. If it allows, the line adds weight times the radiance of `xu`
  (the mixed light that arrives along it) and goes on as a **ray-only line** (below): the
  never-mixed light that arrives along it is not in the field. Otherwise it goes on as a ray:
  through the next cells to its next event or emitter. At an event of a reader line the direct
  light is taken by ONE connection, its ray lines go on in the same reader's tree (one draw
  an event: a lattice at each would multiply at every sharp event), and the line continues by
  ONE draw `line(h, n, u)` (a new last event: `t` restarts; `w` and `L(p)` stay those of the
  reader's first event). At `e = 0` it never reads: path tracing through the cells, which
  equals the rays-only walk in expectation. At `e = inf` it reads at the first face (the bare
  field).
- **A ray-only line** is a reader's line after a read. It goes on from the face it read
  through the cells: through passes (a pass that turns it makes it not connected) and the ray
  lines of the events it meets (each a ray-only line of its weight by the draw, not
  connected). It takes nothing from a field law: no connection, no lattice, no field read at an
  event (that light is mixed and has been read). It counts the emission of a source it meets
  by the classical rule: after a turning pass or a ray line the line is not connected and the
  emission counts; a source met with no ray line before it (the line still connected) stays the
  connection's, taken at the reader's event, so the two are exclusive. An environment's
  emission at the sink counts by the same rule. It ends at an event with no ray line, at a
  cell with no ray part (what it would take there is in the field it has read), at the cut the
  walk has (weight, events, answers), at an answer that ends. The counters: the answers of
  ray-only lines and their share of all answers (`tail_steps`), and by global in-entry the
  light they found (`tail_light`: where never-mixed light lands).
- **The form a source's light enters the solve by** is given to the read by the lamp side (6.6: every light of a source enters the solve exactly once, as field on the exits where it emits or as its rows by lines; the read never derives it: `ReadInputs::source_in_field`, by cell). A source carried by RAYS (a point, a spot, a directional light; every source in the comparison setting): everything as above. A source carried by FIELD (an area lamp, the sky): its light is in the solved field from its emission (the lamp side laid it on its own exits as `S`): (a) no connection is made to it at any event; (b) the emission term at an event the weight is pushed through is the maps' of its pencils (7.1), and the arrival read from the solved field holds all of its light, so a line that has read the field counts no emission of it again, also after ray lines (that light went through the bins); (c) the camera's own line that sees the emitter counts its emission as always. The read may read only if every RAYS-carried source can be connected to.
- **The short cut** (off by default, `ReadOptions::skip_ray_only`): where the lamp side's
  sequences (6.6) say that no never-mixed light that took a ray line lands on the in-entry the
  line read (`ReadInputs::never_mixed_landed`, by global in-entry, empty when not given), the
  ray-only line is left out (`tail_skipped`). The picture equals the general path within noise
  (measured on mirror_wall and room_glass with the lamp side's sequences).
- **`L(p)`**, the reader's own light, is the event's direct light by connection per unit
  weight plus the mean of the same lattice's lines read at `e = inf` (each line's value, its
  later events' direct light included, per unit weight): made for `0 < e < inf` only, by a
  pass of the same lines that has its own count (`bare_steps`).
- **The row**, the optional realisation: a cell whose event's row points at private unknowns
  or products (the cell made what the read needs: no bin is read) is read by `row . solution`
  instead of the lattice (iv): the receiver adds weight times the solution of each unknown
  (an in-entry: the flux of `xu`; an out-entry or private unknown: `u`; a product: the
  cell's named vector). A row on in-entries is the bare field at the surface itself (t = 0)
  and is taken only where `bare_rows` is set (a diagnostic). An event with an empty row
  (a rays-only cell) has no row mode: it draws its lattice. The mode is a cell's choice
  (`ReadOptions::mode`); both modes of a cell that offers both give the same picture within
  noise.
- **A camera line that reaches a cell with no ray part** (it has no edges) reads that cell's
  out-field: the radiance of `u` at the out-entry that holds (the point, the direction back
  toward the camera), and ends. Its picture is the bins' mean: constant over an out-entry's
  piece and direction square, so a bin's outline shows in it wherever the light is not
  uniform there; that is the cell's declaration (a cell that wants no outline gives rays).
- **A cell that gives the field part only** (`Gives::FIELD_ONLY`) has declared that its light
  is its bins (the same statement as a field-carried source: its light enters the solve as field), whatever stand-in
  ray part the framework bound to it (the table ray part, 5.1). At any finite `e` a camera
  line or a reader's line that meets it is read as a cell with no ray part: it reads the
  out-field at the entry it would leave by, reversed, and ends; the rule of section 7 is not
  asked (the declaration is the premise: its bins are its resolution), and its ray-only
  continuation does not exist (a cell that gives the field only has no never-mixed light: what
  the lamp side lays there is field). At `e = 0` nothing changes: every line is a ray and the
  stand-in ray part is walked (the rays-only equivalent).
- **Cuts.** A line is cut when the largest channel of its weight is at most
  `walk_cut_weight`, or after `max_events` events or `max_steps` answers.
- **Determinism.** Every random number is keyed by (pixel, sample, line's key, purpose).

A closed-form example: in a closed room of diffuse slabs with a constant in-field `L0`
and no source, the expected pixel radiance is `rho L0`. For `e = 0`, compare the read by
blocks with the rays-only walk on the same cells and camera.

### 7.1.1 The expanded read and its gather (`push`, `gather`)

The read by look-up is expanded `push` times (formulation 9.3.1, (PUSH)); the default of `read_scene` is `push=1`,
`gather=raster`. `push=0` is the row of the camera's own event (the raster alone); `gather=lines` is the reference
realisation (below). `ReadOptions::push`, `gather`, `gather_k`, `gather_cells`, `gather_max_fragments`, `nodes`.

**A. The lattice of directions** (`direction_lattice`, `backend/read/gather.hpp`): the nodes of a `K_r x K_r` lattice on each
face of the direction cube (`gk`, default 4: 96 nodes), each with its exact solid angle (the sum is 4 pi). The same nodes for
every pixel, so the lines of one node are parallel.

**B. One layered parallel raster a direction** (`GatherField`): the triangles the cells lend (a region's cells that lend and
pass unchanged what they do not meet, or hold a medium: its boxes are the gather's nodes, see the medium below; any other content makes the field unusable and the read goes by lines)
are rasterised along the node's direction over the square of half side the scene's radius (edge functions, one tie rule); EVERY
surface fragment is kept, sorted by depth in each raster cell (a fragment: depth, the lending cell, its key of the triangle, the
triangle's plane, whether it is the back of a one-sided surface, which absorbs). The raster has `gr` cells a side; by default
the cell is the footprint of the median pixel (the camera's angular pixel at the distance of the scene's centre), between 64 and
256 cells (the rule is scale free). The solved light `B(y, d)` leaving a fragment toward the line is made ONCE a fragment
(`Reader::build_gather`, `fragment_light`): the read's own answer at an event. A fragment of a surface lying in a face of its
cell (a wall of a slab room, a face of a tight box) is asked as a line that ENTERS the cell through that face at the fragment's
own point (1.1), never from a point outside the region; a fragment in the cell's interior from a point a little before it along
the node, inside the region (`numerics`: `gather_start_back`, `gather_in_face`). A run whose first answer is not an event at the
fragment's own surface (its key) is counted (`gather_missed`) and not followed on. The fragment's light: emission where the line counts it and the row
times the solution (the field holds all the light; nothing else is added). A fragment whose event lets a line go on (a branch of a mirror or glass, a narrow lobe's line) is not
integrating: it is MARKED, not a terminal.

**C. The gather at a point** (`Reader::gather`): at a camera event that is integrating (a line that has only been turned has
not pushed: the chain goes on until one), the sum over the nodes of `w_c(x, d) B(next fragment beyond x along d)`. The weight
`w_c` is the cell's private answer: the contract's question `RayPart::density(handle, direction)` (`LawDensity`: the field-law
line's density toward the direction times the weight the line carries there, per unit arriving weight; `known` false where
the cell cannot say, and then the event takes its lines: no refusal), normalised so the lattice's weights sum to the line's mass
(the mean weight of its draws over a regular 4 x 4 lattice of its numbers) exactly. The formula kind answers from its kernel
where the wide density part of the event is the field-law line alone. The fragment beyond `x` (`GatherField::beyond`): a fragment is the point's OWN only by IDENTITY (the same cell and the same key of
what the cell's answer met: a triangle, for a point of a patch the patch's triangles; never by a distance to a plane: a point on
one wall is near the plane of the wall it meets at a corner and that wall is beyond it); any other fragment, a coplanar neighbour
included, is a candidate where the line from the point along the node meets its plane AHEAD, at `t = n . (p - x) / (n . d)` (the depth
along the QUERY LINE, not the cell centre line's depth compared with the query's), the least `t` over the cell's fragments (no layer is
skipped for another). The four raster cells around the point's line each give their first candidate; where all four hold one and the
depths along the query line differ by at most `gather_blend_cells` cells (the slope of a surface seen at up to about 72 degrees) the
raster proves cover and order, and the node takes the four with bilinear weights; where none holds a candidate the line leaves the
scene (proved by all four); otherwise (a cell empty where another is not, two layers: an edge or a silhouette) the raster cannot prove
it and the node is followed by one line from the event, counted. A node that lands on a marked fragment is followed by one line from
the event (`gather_fallback_lines`); a node whose line leaves the scene is followed by none: its light is the environment's radiance toward
the node where no source term of the event takes that source (a source with no `toward`), nothing otherwise.

**The forms of the gather (`gform`, each tested separately; the default is `point`).** The gather is `E(x) = sum_d w_d B(y_d, d)`;
a node stands for a solid angle `4 pi / N` and takes the value along its centre. Where a silhouette edge of a nearer object (the two
sides differ by `dB`) crosses a node, the true value is `f B_near + (1 - f) B_far`, `f` the node's share on the near side, and the
centre's side is wrong by `w K dB (f - [the centre's side])`: a step along the object's projection along `d`, so `N` overlapping
outlines of height contrast x cos x 4 / N (7.9, 2.1, 0.87 % at 24, 96, 384 nodes). The forms:
`point` the node's centre. `share` (the node's EXPOSED SHARE): in the node's raster the first fragment beyond the point in the cell
nearest the point's line and in its eight neighbours; a neighbour whose first fragment is not one surface with it (a depth apart by
more than `gather_blend_cells` cells, or none) is a change, its edge at the middle between the two cells' centres, at the distance
`s` from the point's projection (positive on the centre's side) and the depth `D` across it; a turn of the direction by `delta` inside
the node moves the edge by `D delta` relative to the point, so the node's share on the centre's side is
`f = clamp(1/2 + s / (D h), 0, 1)`, `h = sqrt(solid angle)`, and its value `f B(centre's fragment) + (1 - f) B(the fragment across)`
(`GatherField::exposure`; nothing is kept beyond the rasters). Exact for one straight edge in the node; two changes of different
directions inside it (the node is covered when `s < D h / 2`), a change into nothing, or a marked fragment across: UNDECIDED, given to
`lines`. `levels`: the rasters of the lattice of twice the side are built too (SPACE, in step with the coarse ones: both gather over
the pass before); a node that is cut is replaced by its four children, each by its own raster, the node's weight shared among them by
their own density times solid angle; the finer look-ups only for cut nodes (counted). `lines`: a cut node sends `gm x gm` regular lines
inside its solid angle (by the direction cube's view), each with the weight `w / gm^2`, each carried to its next event as `gather=lines`.
`gdetect` finds a node cut for `levels` and `lines`: `map` geometrically (the same exposure test: the first fragment beyond the point
in this cell and its neighbours' are not one surface at one depth) and `value` by the read's inequality (the node differs from a
neighbouring node, one within one and a half node widths, by more than `e` times the event's gathered sum). `share` uses neither. The
forms act at the pixel's own point (`nodes=0`); the nodes of `nodes=M` keep the centre's value. The statistics line prints, a pixel:
nodes cut, nodes undecided, sub-lines sent, finer look-ups.

**E. The expansion count** is a number of passes over the fragments: `B_1` the answer on the solution, `B_{k+1}` the fragment's
emission and landed light plus the gather of its own point over `B_k` (the same maps, `Reader::build_gather`); the camera reads
`B_push`. A line that a fragment takes by lines (a marked next fragment) reads the solution at its end, whatever the pass.

**F. Chain lines** (a mirror, glass, a narrow lobe) stay lines until their first integrating event; there the same gather applies
(the event's point, the same rasters).

**G. The cost**, in the cost file and on the `gather:` line of `read_scene`, SPACE against PIXEL: SPACE `gather_raster_cells`
(nodes x cells), `gather_fragments`, `gather_answers` (rows read once a fragment), `gather_marked`; PIXEL `gather_events`,
`gather_lookups` (one a node in the event's hemisphere), `gather_fallback_lines`, `gather_unknown` (events whose cell could not say
its density, taken by lines); the segments of the wide part are zero by construction (the fallback lines' segments are in
`segments_read`).

**The reference realisation** (`gather=lines`): at the camera's integrating event a `g x g` lattice of the event's own field-law
draws, each followed by the carrier to its next event, where the row is read (look-up).

**Angular gather** (experimental, `read=lookup gather=angular push=2 g=2 leaves=1024`). The same camera
functional (PUSH, formulation 9.3.1); the expansion count and its quadrature are separate choices. Before the loop
record the public product names. After the loop bind their fields from the retained solution, never a trial solve.
A camera event keeps the ordinary emission, connection and discrete slots. Only the continuous term below changes.

* General path. Integrate the field law on the cell's own sample square with its weights, not uniform solid angle.
  At two pushes use `(2g)^2` equal-weight shifted rank points. The next wide draws use a digitally shifted 2-D net
  per next cell, in order of arrival, independent of the first shift. Slots keep their own keys. At other positive
  expansion counts probe two halves of each of `g^2` tiles, split the half of the tiles with greatest squared RGB
  contrast into three strips each, and draw independently on every final domain with its area weight. Probes count
  as work, not light. A table ends the line by its boundary values. The usual line, source and segment rules apply.
* Optional finite-domain quadrature, two pushes only. `leaves=0` disables it. DIFFUSE_SUPPORT certifies an opaque
  Lambert reflection law with the geometric normal and a constant albedo per lent triangle, including reflection
  on emitting surfaces. It does **not** certify constant lighting. Only use complete supports with unchanged passes
  and complete analytic surface emission, no participating medium. The formula kind certifies untextured uniform
  surfaces with `certify=1`. A point certificate alone cannot certify the intervening area.
  Before the loop split at contacts and refine the largest areas up to half the requested leaf count. After the
  loop sample a public RADIANCE reflection row on each support. For each new point integrate these reflected values
  and the separately declared emitters with their visible projected solid angles divided by pi, times the local
  albedo. Split where two children of areas A,B and values u,v remove the most integrated squared variation,
  `AB/(A+B) |u-v|^2`. At a certified camera point integrate the resulting piecewise constant reflection, again
  with projected solid angle. A shared candidate list only excludes geometrically impossible pairs; individual
  visibility and light are evaluated at the pixel. Eligibility failure takes the entire general integral, not a
  second point-sampled complement. These are different finite approximations, not identical finite pictures.
  Compare with `gather=rank push=2 g=4` at the same first draw count as angular `g=2` without projection; the
  shipping rank setting has one push. Count the post-loop projection and the printed pixel geometric units as well
  as the lines. The raw combined count alone is not a work comparison.

**Shifted rank-one gather** (`read=lookup push=1 gather=rank g=8 lat=1 reps=1`). Like `lines`, but use `N=g^2` points
in the cell's own sample square. Point `j` is `((j+1/2)/N, ((j*a mod N)+1/2)/N)` plus a common keyed shift, modulo one.
The stride `a` is 3 for `g=2,4`, 27 for `g=8,16` and `g+1` otherwise. Each projection visits every stratum before the
shift. For the growing family `a=g+1`, no fixed nonzero integer frequency `(u,v)` satisfies `u+a*v=0 mod N` for all
large `g`; each fixed nonconstant Fourier mode eventually integrates to zero. This concerns the sample square, not
convergence of the solved field. Each draw still calls the event's own law and has share `1/N`. No neighbouring
radiance or visibility is reused. This requires expansion (`push >= 1`); `gk`, `gform` and patch `nodes` are raster
controls, not rank settings. The default CLI lookup uses `reader=flight` with `gather=split g=2 gd=1 reps=1 leaves=0 lobes=1 shell=1`
(`shell=2` for Ray and Hybrid);
explicit legacy `gather=split` without a reader retains `leaves=1024 gd=4 shell=1`.
Shared remains available with `gather=shared g=8 reps=1 spacing=8 lobes=4`.
Use `gather=rank` for independent quadrature. Shared sites use the centre of each spacing-square tile
(including clipped edge tiles). A secondary hit is sampled with probability `1/(2 spacing²)`;
`spacing=1` instead evaluates each eligible hit at itself. The nearest 24 samples set the support,
with radius 1.5 times the seventh distance (last if fewer), subject to same cell, side, normal
cosine above 0.8, normal-offset test and compatible public kernel response along the geometric
normal (per channel, the lesser at least 90% of the greater). Weights are the product of squared distance and
normal tapers. These masks are not connectivity proofs: lighting can still bleed across thin gaps.
After seven candidates, the current seventh distance can only decrease. Its scaled radius is
therefore an upper bound on final support. Reject points and far subtrees strictly beyond
that bound, retaining ties, without changing the contributing sites or summation order.
A first lattice of narrow slots is divided into at most `lobes` strata (`0`: full lattice). Choose
one slot uniformly within each stratum and multiply by its size. The selected path also estimates
its next discrete response, without spawning the other slots again. This changes the variance.
Explicit settings take precedence. With no `gather`, giving any of `gk`, `gr`, `gm`, `gform`, `gdetect` or `nodes`
selects the legacy raster path. For old runs specify `gather=raster reps=4`; `push=0`, `read=lines` and explicit
`gather=lines` keep their previous defaults. This changes no solved-field equations.

Use `g=16` for a higher quality still with rare reflected lamp hits. With `reps>1` each shifted gather is repeated even
if its first draws all have zero weight. Repetitions can resample direct lighting too; `g=8 reps=4` is therefore not
the same work or the same point set as `g=16 reps=1`. The reported standard error concerns repetitions only, not
bias or field discretisation; one repetition gives no estimate. Count real carried lines including fallback and
repeated work, not just lattice positions. Bright outliers can remain; this is not a denoiser.

**D. The gather at nodes on the visible patches** (`nodes=M`, `ReadOptions::nodes`; 0, the default, keeps every pixel's own
point): a PATCH is a connected set of at least two coplanar lent triangles of one cell with one orientation (joined across the
edges they share; `Reader::build_patches`), with its own frame (origin, two unit axes in its plane, the normal) and the rectangle
of its corners in it. At the first event that meets a patch a table of nodes is made, once (`std::call_once`; `Reader::make_nodes`):
an `M x M` lattice over the rectangle, corners included, in the patch's own coordinates; a node outside the patch's triangles is
DROPPED (an event whose interpolation needs it gathers at its own point, counted). A node stores, for every direction of the
lattice (`N_d` values a node), the light of the next fragment beyond the node along it (the gather's `beyond`), or the flag that
that line is followed by lines. A pixel's integrating event on the patch takes the cell's weights `w_c(x, d)` at ITS OWN point (the
cell's `density`, so a law that depends on the view direction is applied by the pixel; for a diffuse surface they sum to the law
at the pixel) and the light of each direction interpolated bilinearly in the patch's coordinates between the four nodes around it
(never across the patch's border: the nodes of a patch are its own); a direction flagged at one of the four is followed by one line
from the event. The maps' narrow light (pencils) stays at the pixel's own point. The patch is the interior surface's own unit
(coplanar triangles), not the Reconstruction's face pieces (the camera's events are on interior surfaces, whose rows are not on
those pieces), so the Reconstruction's neighbour relation is not used. The tables depend on the solution and on the fragments, not on
the camera: with `gr` fixed they survive a camera move (the patches too). Cost: `gather_nodes_made`, `gather_node_lookups` (SPACE),
`gather_node_events` (pixel interpolations), `gather_node_misses` (events that gathered at their own point).

### 7.2 A pencil of regular lines: its visibility, once, for all the cells that lend triangles

**Local shadows behind a parallel map's first layer.** When a finite-width parallel pencil has a blocked centre recorded in another cell, its map may still open a fraction of the node. For a receiver lending triangles and passing unchanged, intersect the map's visible strips with the complement of the opaque shadows in the receiver cell. Each triangle projects from the receiver onto the same linearized square of directions as the map footprint. Subtract the union in direction space, so overlaps cost light only once. The work envelope is one view's lattice count each for mesh entries and polygon vertices visited by clipping; if either is exhausted the original node estimate stands, with no partial result. Classification probes retain the original ramp; only the actual event subtracts cones, restricted to the front geometric hemisphere. The far map still uses one edge depth. Neighbouring samples may already contain a projection of a local blocker at another depth; the two masks can then remove different directions and overestimate shadow. If the blocked centre instead records the receiver cell itself, the map already includes that layer. Its sampled estimate may still exceed the fraction of the whole angular square left open by that cell's opaque geometry. Use the smaller of those fractions, without subtracting two misregistered shadows. Cells without the geometry contract keep the original estimate. No additional transmission lines are launched.

A line asked alone is "where does this line go?", and the walk (5.1, carry) answers it by going from cell to cell. A **pencil** is a whole set of REGULAR lines that share one origin (a point light, a spot, the camera) or one direction (a directional light), laid on a regular lattice. Its visibility is not many independent questions: it is ONE MAP from the lattice to what each line meets first, and for the cells whose content is triangles it can be made at once, by rasterisation. The result is a picture that is kept and looked up (an identity and a distance a lattice point), its error is the lattice's resolution (never noise) and its cost is known before it runs (triangles times the lattice points they cover). This is what the ability `LENDS_TRIANGLES` (5.1) is for: a cell whose content is triangles lends them with their pose and their keys, and the short cut across its boundary is this map; the general path (the walk) stays, and every use of the map has the identity below against it.

**The pencil.** A pencil is a list of VIEWS, each a lattice of `W x H` lines: a frustum (the camera, a spot) is one view, a full sphere about an origin six (the faces of a cube, each a frustum of 90 degrees), parallel lines (a directional light) one view. The lattice point `(i, j)` has the coordinates `a = -1 + h_a (i + 1/2) + s_a`, `b = b_lo + h_b (j + 1/2) + s_b` (rows from the top; `h_a = 2 / W`, `h_b = (b_hi - b_lo) / H` the steps, the FACE `a in [-1, 1]`, `b in [b_lo, b_hi]` with `[-1, 1]` for a whole face, `[-1, 0]` for the half face of a hemisphere's cube, and `s_a, s_b` the offset of the pencil, below), and its line starts at the origin `O` along `D = f + a A_x + b A_y` (perspective) or at `C + a A_x + b A_y` along `f` (parallel), with `f`, `A_x`, `A_y` mutually orthogonal (a perspective view's `A_x`, `A_y` are the tangent-plane vectors at unit distance, so that the camera's pencil is exactly the camera's pixel-centre lines). A lattice point stands for a solid angle (perspective: the exact solid angle of its lattice cell cut to the face, which sums to `4 pi` over a cube) or an area across the lines (parallel). A HEMISPHERE's cube is oriented about its axis: ONE WHOLE FACE (the face about the axis, `W x W`) and FOUR HALF FACES (the four side faces cut at the horizon, `W x W/2`, `b in [-1, 0]`, the cells square): every direction above the horizon is on one view and none below it, and the cells' solid angles sum to `2 pi`. EVERY PENCIL IS OFFSET BY A KEY: the lamp end shifts each pencil's lattice along both coordinates by `s_a, s_b` in `[-1/W, 1/W)` (half a cell either way), keyed by (stream, cell, pencil), and adds one border row and column (`W + 1` points, the first at the face's edge) so that the cells' union covers the face whatever the offset; the points' coordinates, the lines' starts and directions, the exact solid angles and the disc overlaps (a border cell's part outside the face carries nothing), the raster's coordinate arrays, the map's look-up and the read's ramp all go by these coordinates, so no two pencils alias an edge the same way.

**The map.** For every lattice point the first thing its line meets, and nothing else: no light is computed from it. It is `SURFACE` (an event of a cell: the cell, the cell's key of what was met (`Visibility::key`: the lent triangle), the distance along the line (perspective: the distance along the line from the origin, not the depth of a projection), the side met and the unit normal of that side), `ABSORBED` (the cell took the line: the back of a one-sided surface, or a cell with no ray part), `TURNED` (a cell's pass that turns the line: the pencil ends there, for the lines after it share no origin or direction), `EMITTER`, `UNRESOLVED` (the cell ended the line by a work budget, a line trapped in glass: `Answer::unresolved`, the weight it still carried, counted apart and neither absorbed nor lost), or `NONE` (the line leaves every region). One interface, `make_map(carrier, pencil, mode)`, two realisations of the same object:

- **BY LINES** is the carrier's walk of every lattice line (the general path, every cell): from the cell that holds the origin or from the empty space, to the first answer that is not a pass that keeps the direction. It is what a camera line does in `carry/walk` stopped at its first meeting.
- **BY RASTER** takes the lent triangles of every cell with `LENDS_TRIANGLES`, placed by the cell's pose, and rasterises them into the lattice. For a triangle `p_0 p_1 p_2` with `n = (p_1 - p_0) x (p_2 - p_0)` the line of direction `D` from `O` meets it ahead of `O` exactly when the three edge functions `E_k(D) = D . ((p_k - O) x (p_{k+1} - O))` all have the sign of `V = n . (p_0 - O)`. Each `E_k` is affine in `(a, b)` (its coefficients are three dot products), `S = n . D = E_0 + E_1 + E_2`, `E_k / S` are the barycentric coordinates and the distance along the line is `|D| V / S`, exact: the intersection of the line with the triangle's plane. For parallel lines the same with `E_k(o) = f . ((p_k - o) x (p_{k+1} - o))` (affine in the lattice coordinates too), the sign of `n . f`, and the distance `n . (p_0 - o) / (n . f)`, which must be positive. Nothing is clipped: the signs say where the triangle is ahead of the origin, so a triangle that crosses the plane through the origin across the axis is simply tested on the whole lattice and one that lies wholly behind it is set aside. Of the lattice only the box of the triangle's projection is tested (widened by one point, so that no rounding of the bound decides a point).
  - *One tie rule.* The edge function of the edge `(q, p)` is exactly the negative of that of `(p, q)` (the cross product, the dot products and the affine form are antisymmetric in rounding), so of two triangles that share an edge the gradients of the edge functions over `(a, b)` are opposite, and a lattice point on the edge (an edge function exactly 0) belongs to the triangle whose gradient increases along `a` (along `b` where it does not move along `a`): to exactly one of the two, never to both and never to neither (a half-open fill rule). Of two hits at the same distance (a line through a seam, two surfaces in contact in one plane) the back side wins, because the line reaches it from inside the cell it travels in before it reaches the cell behind, then the lower cell and key; so the result does not depend on the order of the triangles.
  - *The cells that do not lend* (an analytic sphere, a medium, the hand-written cells: `holds_unlent_content`) are answered by lines for the lattice lines that cross their region (a test on the region's planes) and merged by distance: the cell's answer depends only on the line and the cell, so it is what the walk would meet in that cell. The map of the two realisations is the same object.

**The identity (9).** Raster against lines on the same lattice: the same kind, cell and key (where both know it: an `ENDED` answer carries no record, so the back of a one-sided surface has no key by lines), the same side and the distance to rounding (`pencil_distance_round`), at every lattice point except those on an edge. A lattice point of another class is counted: TIED (the same distance, another piece: a seam shared by two pieces, where the two realisations' tie rules differ), BAND (different, and a lattice point within one step of it holds another piece, in either map: the line passes within the lattice's spacing of an edge as the lattice sees it) and UNEXPLAINED (a fault: none). Because both realisations ask the same question of the same lattice lines, the classes TIED and BAND hold only the lines that pass exactly through an edge or a vertex (rounding decides there; the walk's strict test can pass through the crack between two triangles where the raster, which owns every edge point, hits one): their share is 0 on most scenes, 1.5e-4 on dining's camera lattice and 6.9e-4 on the light cube of `two_boxes`, whose edges lie on rational planes through the light (below).

Measured (`pencil_camera`, `pencil_light`, `pencil_lamp_end`; `room`, `steps` and the glass-ball arrangement): a lattice point is AGREE, TIED, BAND or UNEXPLAINED. The camera's lattice is 480 x 300 (dining 960 x 540), the light's cube `6 x n x n`, the lamp end's `6 x 128 x 128`; the sides agree wherever the distances do (0 sides wrong), the worst relative difference of two distances is about 1e-14 (fp64; 1e-6 under fp32 with the fp32 numerics file). `room + glass ball` is the arrangement that mixes cells that lend with one that does not (a hand-written glass ball on the floor: the raster answered the 21 438 camera lines and 694 light lines that cross its region by lines and merged them).

| scene | camera lattice: points, agree, tied, band | light cube 6 x n x n: points, agree, tied, band | lamp lattice 6 x 128 x 128: points, agree, tied, band |
| --- | --- | --- | --- |
| room | 480 x 300: 144 000, 144 000, 0, 0 | n = 64: 24 576, 24 576, 0, 0 | 98 304, 98 304, 0, 0 |
| steps | 480 x 300: 144 000, 144 000, 0, 0 | n = 96: 55 296, 55 295, 1, 0 | 98 304, 98 304, 0, 0 |
| slit | 480 x 300: 144 000, 144 000, 0, 0 | n = 64: 24 576, 24 576, 0, 0 | 98 304, 98 304, 0, 0 |
| two_boxes | 480 x 300: 144 000, 144 000, 0, 0 | n = 64: 24 576, 24 559, 1, 16 | 98 304, 98 300, 1, 3 |
| mirror_wall | 480 x 300: 144 000, 144 000, 0, 0 | n = 64: 24 576, 24 576, 0, 0 | 98 304, 98 304, 0, 0 |
| rough_row (10 balls) | 480 x 300: 144 000, 144 000, 0, 0 | n = 64: 24 576, 24 576, 0, 0 | 98 304, 98 304, 0, 0 |
| dining | 960 x 540: 518 400, 518 322, 78, 0 | n = 64: 24 576, 24 576, 0, 0 | 98 304, 98 304, 0, 0 |
| room + glass ball | 480 x 300: 144 000, 144 000, 0, 0 | n = 64: 24 576, 24 576, 0, 0 | 98 304, 98 304, 0, 0 |

The classes are as empty on the other lattices the check runs: the floor's two triangles under parallel lines whose lattice falls on the floor's diagonals (8 x 8, dyadic numbers: 3 points exactly on the shared edge are TIED, the other 61 AGREE, no point falls in a crack and each is covered by exactly one of the two triangles), a point light inside a closed mesh (6 144 lines start inside the cell and are absorbed by back faces: all AGREE) and the camera of `steps` at widths 64, 128 and 256 (no edge point at all). The edge share is therefore a property of the scene's coincidences: `two_boxes` (whose edges lie on rational planes through the light) has 17 of 24 576 at `n = 64` and 4 of 98 304 at `n = 128`; dining's 78 are in 518 400.

**The look-up (the stored channel of a pencil): three values and a resolve.** `visible(map, carrier, point)`: is the point seen from the pencil's origin (along its direction)? The map answers SEEN, HIDDEN or UNSURE, and `visible_exact` resolves an UNSURE point by ONE line of the general path (the transmittance of the segment from the point's own cell to the origin, as a connection takes it; counted). The map with its resolve is therefore exact: an identity against lines on every point, not a premise that falls with the size; the lattice's size is only a cost knob, since a finer map leaves fewer points to resolve.

What lets the map say "not sure" is that the raster keeps more than the line of each lattice point. For every lattice CELL (the rectangle `(a, b) +- (1 / W, 1 / H)` about a lattice point, in the lattice coordinates) it records what ALL the lines through the cell may meet among the lent triangles. A triangle overlaps the cell when its three edge functions, each taken at its extreme over the cell (the centre value plus the reach of its gradient, plus a rounding slack of `pencil_distance_round`), are not all negative: a test that never misses an overlap. The cell keeps two summaries of the triangles that overlap it, the point's lattice cell being the one that holds its projection. Every triangle that the segment from the origin to the point crosses projects into that cell, so it is among them.

*By plane.* The planes of the triangles (coplanar to rounding, either way up; up to `PENCIL_CELL_PLANES` = 8, then `overflow`), and for each plane whether ONE triangle of it has the four corners of the cell strictly inside (then every line through the cell crosses that triangle). For each plane: if the point is not behind it (the origin's side holds the point, or the point is on it: it is on that surface) the segment from the origin to the point does not cross the plane and the plane does not matter; if it is behind, the segment crosses the plane, which blocks when one triangle covers the cell and may when none does.

*By surface.* A facet edge inside a smooth surface is not an edge of visibility. For one pencil the lent triangles are joined across the edges that two of them share EXACTLY (every coordinate of the two corners equal, the two triangles running the edge in opposite directions) when they face the origin alike (the side of its plane the origin or, for parallel lines, the direction is on): the CONNECTED SAME-FACING COMPONENTS, the surfaces the pencil sees. An edge of a component that has no neighbour (a boundary), a neighbour that faces the other way (a silhouette) or a neighbour edge-on to the origin is CUT. The adjacency is found once for the lent triangles of a map (the edges sorted by their corners; the counts below), the components once a view. For each surface that reaches the cell the raster keeps (up to `PENCIL_CELL_GROUPS` = 6): `open`, a cut edge of the surface crosses the cell (the line of its plane through the origin passes within the cell's reach: a bound that never misses); `sheets`, how many times the line through the centre of the cell meets the surface (0, 1, 2 for two or more); and bounds, never narrower than the truth, on the distance at which the lines through the cell meet the planes of its triangles there (the nearest and the farthest of the four corner lines' meeting points, the nearest point of the quadrangle they make to the origin if the foot of the plane's perpendicular lies outside it; for parallel lines the distance is linear and the corners give it exactly).

*Why the surface rule is sound.* Take a surface with no cut edge across the cell. Seen from the origin all its triangles face alike, so the projection of the surface onto the lines through the cell is a local one-to-one map (orientation-preserving, with every fan around a corner closing, since all its edges are shared), and the part of the surface inside the cone of the cell is compact with its boundary on the cone's sides (no boundary or silhouette edge inside). Such a map onto the cone, a disc, has one degree: every line of the cone meets the surface as many times as the centre's line does, `sheets`. When that is once, the map is one to one, and the line from the origin to a point of the surface that lies in the cell meets the surface first, and only, at that point: a connected patch that faces the origin without a silhouette cannot hide a point of itself. (A surface met twice, such as the turns of a spiral ramp seen along its axis, can: that is `sheets` = 2, and the rule says UNSURE.) Then, for the point `x` at the distance `d` and its own triangle given (the cell's key of what the point lies on): SEEN when its own surface has no cut edge across the cell, is met once, and every other surface that reaches the cell is wholly beyond `x` (its nearest bound is at least `d`); HIDDEN when another surface that has no cut edge across the cell, and is met at least once, is wholly nearer than `x` (its farthest bound is below `d`: it covers every line of the cell, so the segment crosses it); UNSURE otherwise. HIDDEN needs no key. The plane rule is the case of a component that is one plane; each rule is sound alone and the answer is the first that is SEEN or HIDDEN.

*Else UNSURE*, by reason: `silhouette` (the point's own surface is cut in the cell, or by plane: a plane is crossed and no triangle covers the cell), `other surface` (another surface may stand between), `overflow` (more planes or surfaces than the cell keeps), `fold` (the own surface is met more than once), `no key` (the point's triangle is not given or is not a lent one), `unlent` (the segment crosses the region of a cell that holds content and does not lend: the map carries their list, and the segment is tested against their regions), uncovered (no view holds the point), `no cells` (a map by lines knows the lines of the lattice points, not the cells between them).

*What it assumes:* a cell of the kind that lends answers a line with the first of its lent triangles it meets (what `LENDS_TRIANGLES` states: the identity of the two realisations, above, and the table below check it); that triangles which share an edge share the two corners exactly (a mesh clipped by the regions' planes has its clip points computed apart, so its pieces do not match across a clip and the clip is a boundary: more UNSURE, never a wrong answer); and that a lent triangle edge-on to the origin has zero projected area from it: the lines that meet it are a null set of the lattice's lines (A5), so the raster skips it and its neighbours' edges are cut. A feature thinner than the lattice is no longer a way to be wrong: a rod between the lines of the lattice still overlaps a cell and makes it `other surface`, `silhouette` or `overflow`. There is no tolerance (an earlier form compared the distance with a bound derived from the lattice's spacing and the slope of the surface met, and disagreed with the general path at 0.3 to 4 percent of the points).

Measured (`pencil_light`; an earlier comparison used 40 000 points sampled on the surfaces of `steps`, `slit`, `two_boxes`, `room` with the glass ball and a sphere of 36 000 triangles, and 20 000 on `rough_row`, at cube sizes 32, 64, 128: 0 wrong sure answers and 0 wrong exact answers in all 18 rows): the camera's first hits of each scene, asked of the map of a light's pencil at three sizes (`n x n` a view; the point light's cube six views; a point the spot does not reach is not asked). "Wrong sure" are SEEN or HIDDEN answers that differ from the general path's, "wrong exact" the look-up with its resolve against the general path. The share resolved by a line is given as it is by the surface rule and, in brackets, as it was by the plane rule alone (the previous table). Over the 45 rows both are 0.

| scene, light | n | asked | SEEN | HIDDEN | UNSURE: resolved by a line | share now (before) | share x n now | why UNSURE now | wrong sure | wrong exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| steps, point | 32 | 144 000 | 115 168 | 1 551 | 27 281 | 1.89e-01 (1.97e-01) | 6.06 | overflow 4232, silhouette 13950, other surface 9099 | 0 | 0 |
| steps, point | 64 | 144 000 | 135 024 | 2 484 | 6 492 | 4.51e-02 (8.49e-02) | 2.88 | overflow 1348, silhouette 1316, other surface 3828 | 0 | 0 |
| steps, point | 128 | 144 000 | 137 821 | 3 081 | 3 098 | 2.15e-02 (3.41e-02) | 2.75 | overflow 659, silhouette 745, other surface 1694 | 0 | 0 |
| steps, spot | 48 | 77 409 | 67 532 | 1 191 | 8 686 | 1.12e-01 (2.12e-01) | 5.39 | overflow 3216, silhouette 1967, other surface 3503 | 0 | 0 |
| steps, spot | 96 | 77 409 | 71 788 | 1 897 | 3 724 | 4.81e-02 (1.03e-01) | 4.62 | overflow 1250, silhouette 761, other surface 1713 | 0 | 0 |
| steps, spot | 192 | 77 409 | 73 210 | 2 419 | 1 780 | 2.30e-02 (5.14e-02) | 4.42 | overflow 561, silhouette 449, other surface 770 | 0 | 0 |
| steps, directional | 48 | 144 000 | 45 591 | 84 090 | 14 319 | 9.94e-02 (2.24e-01) | 4.77 | overflow 7087, silhouette 1263, other surface 5969 | 0 | 0 |
| steps, directional | 96 | 144 000 | 46 891 | 92 577 | 4 532 | 3.15e-02 (1.08e-01) | 3.02 | overflow 1539, silhouette 563, other surface 2430 | 0 | 0 |
| steps, directional | 192 | 144 000 | 46 891 | 95 193 | 1 916 | 1.33e-02 (4.37e-02) | 2.56 | overflow 416, silhouette 371, other surface 1129 | 0 | 0 |
| slit, point | 32 | 144 000 | 3 542 | 131 752 | 8 706 | 6.05e-02 (1.46e-01) | 1.94 | silhouette 2783, other surface 5923 | 0 | 0 |
| slit, point | 64 | 144 000 | 5 293 | 134 279 | 4 428 | 3.07e-02 (7.20e-02) | 1.97 | silhouette 1523, other surface 2905 | 0 | 0 |
| slit, point | 128 | 144 000 | 6 469 | 135 019 | 2 512 | 1.74e-02 (3.74e-02) | 2.23 | silhouette 1044, other surface 1468 | 0 | 0 |
| two_boxes, point | 32 | 144 000 | 115 454 | 19 876 | 8 670 | 6.02e-02 (8.69e-02) | 1.93 | silhouette 4341, other surface 4329 | 0 | 0 |
| two_boxes, point | 64 | 144 000 | 118 765 | 21 513 | 3 722 | 2.58e-02 (4.73e-02) | 1.65 | silhouette 1778, other surface 1944 | 0 | 0 |
| two_boxes, point | 128 | 144 000 | 119 493 | 21 845 | 2 662 | 1.85e-02 (3.00e-02) | 2.37 | silhouette 1458, other surface 1204 | 0 | 0 |
| rough_row (10 balls), point | 32 | 144 000 | 82 813 | 6 201 | 54 986 | 3.82e-01 (5.21e-01) | 12.22 | silhouette 24237, other surface 30749 | 0 | 0 |
| rough_row (10 balls), point | 64 | 144 000 | 104 089 | 9 590 | 30 321 | 2.11e-01 (4.23e-01) | 13.48 | silhouette 17597, other surface 12724 | 0 | 0 |
| rough_row (10 balls), point | 128 | 144 000 | 113 383 | 11 633 | 18 984 | 1.32e-01 (3.83e-01) | 16.88 | silhouette 13506, other surface 5478 | 0 | 0 |
| open_sky, point | 48 | 144 000 | 116 382 | 24 818 | 2 800 | 1.94e-02 (5.02e-02) | 0.93 | silhouette 2135, other surface 665 | 0 | 0 |
| open_sky, point | 96 | 144 000 | 116 684 | 25 975 | 1 341 | 9.31e-03 (2.41e-02) | 0.89 | silhouette 1022, other surface 319 | 0 | 0 |
| open_sky, point | 192 | 144 000 | 116 716 | 26 651 | 633 | 4.40e-03 (1.18e-02) | 0.84 | silhouette 476, other surface 157 | 0 | 0 |
| open_sky, spot | 48 | 8 282 | 7 238 | 712 | 332 | 4.01e-02 (4.01e-02) | 1.92 | silhouette 332 | 0 | 0 |
| open_sky, spot | 96 | 8 282 | 7 238 | 843 | 201 | 2.43e-02 (2.43e-02) | 2.33 | silhouette 201 | 0 | 0 |
| open_sky, spot | 192 | 8 282 | 7 238 | 940 | 104 | 1.26e-02 (1.26e-02) | 2.41 | silhouette 104 | 0 | 0 |
| open_sky, directional | 48 | 144 000 | 112 544 | 13 094 | 18 362 | 1.28e-01 (1.70e-01) | 6.12 | silhouette 15527, other surface 2835 | 0 | 0 |
| open_sky, directional | 96 | 144 000 | 113 643 | 22 820 | 7 537 | 5.23e-02 (8.57e-02) | 5.03 | silhouette 6073, other surface 1464 | 0 | 0 |
| open_sky, directional | 192 | 144 000 | 114 389 | 24 581 | 5 030 | 3.49e-02 (5.64e-02) | 6.71 | silhouette 4307, other surface 723 | 0 | 0 |
| room + glass ball, point | 32 | 144 000 | 126 146 | 0 | 17 854 | 1.24e-01 (1.24e-01) | 3.97 | unlent 17854 | 0 | 0 |
| room + glass ball, point | 64 | 144 000 | 126 146 | 0 | 17 854 | 1.24e-01 (1.24e-01) | 7.93 | unlent 17854 | 0 | 0 |
| room + glass ball, point | 128 | 144 000 | 126 146 | 0 | 17 854 | 1.24e-01 (1.24e-01) | 15.87 | unlent 17854 | 0 | 0 |
| room + glass ball, spot | 32 | 22 011 | 18 067 | 0 | 3 944 | 1.79e-01 (1.79e-01) | 5.73 | unlent 3944 | 0 | 0 |
| room + glass ball, spot | 64 | 22 011 | 18 067 | 0 | 3 944 | 1.79e-01 (1.79e-01) | 11.47 | unlent 3944 | 0 | 0 |
| room + glass ball, spot | 128 | 22 011 | 18 067 | 0 | 3 944 | 1.79e-01 (1.79e-01) | 22.93 | unlent 3944 | 0 | 0 |
| room + glass ball, directional | 32 | 144 000 | 80 039 | 43 422 | 20 539 | 1.43e-01 (2.66e-01) | 4.56 | unlent 4645, silhouette 7175, other surface 498, no key 8221 | 0 | 0 |
| room + glass ball, directional | 64 | 144 000 | 82 148 | 46 328 | 15 524 | 1.08e-01 (1.79e-01) | 6.90 | unlent 9143, silhouette 2249, other surface 175, no key 3957 | 0 | 0 |
| room + glass ball, directional | 128 | 144 000 | 82 781 | 47 394 | 13 825 | 9.60e-02 (1.38e-01) | 12.29 | unlent 11534, silhouette 550, other surface 81, no key 1660 | 0 | 0 |
| dining, point | 64 | 99 705 | 59 128 | 5 435 | 35 142 | 3.52e-01 (3.98e-01) | 22.56 | overflow 20178, silhouette 2401, other surface 12563 | 0 | 0 |
| dining, point | 128 | 99 705 | 67 988 | 11 463 | 20 254 | 2.03e-01 (3.20e-01) | 26.00 | overflow 10206, silhouette 1513, other surface 8535 | 0 | 0 |
| dining, point | 256 | 99 705 | 73 759 | 15 694 | 10 252 | 1.03e-01 (2.80e-01) | 26.32 | overflow 5064, silhouette 1171, other surface 4017 | 0 | 0 |
| dining, spot | 64 | 51 439 | 18 906 | 6 146 | 26 387 | 5.13e-01 (6.12e-01) | 32.83 | overflow 16421, silhouette 1118, other surface 8848 | 0 | 0 |
| dining, spot | 128 | 51 439 | 25 105 | 11 217 | 15 117 | 2.94e-01 (5.11e-01) | 37.62 | overflow 8542, silhouette 1190, other surface 5385 | 0 | 0 |
| dining, spot | 256 | 51 439 | 28 824 | 14 744 | 7 871 | 1.53e-01 (4.65e-01) | 39.17 | overflow 4393, silhouette 933, other surface 2545 | 0 | 0 |
| dining, directional | 64 | 99 705 | 55 770 | 5 123 | 38 812 | 3.89e-01 (4.19e-01) | 24.91 | overflow 26289, silhouette 1837, other surface 10686 | 0 | 0 |
| dining, directional | 128 | 99 705 | 68 230 | 9 432 | 22 043 | 2.21e-01 (2.63e-01) | 28.30 | overflow 14386, silhouette 1618, other surface 6039 | 0 | 0 |
| dining, directional | 256 | 99 705 | 73 315 | 12 703 | 13 687 | 1.37e-01 (2.12e-01) | 35.14 | overflow 7391, silhouette 2134, fold 222, other surface 3940 | 0 | 0 |

The cost of a row is the map made once (its triangles submitted and lattice points tested, which the table of counts below gives) plus the look-ups, which cost no line where the map answers, plus one line of the general path for each UNSURE point, against one line a point (the `asked` column). `steps` with a point light at `n = 128` resolves 3 098 of 144 000 (2.2 percent) by a line, `open_sky` at 192 633 (0.4 percent), `rough_row` 18 984 (13 percent) and dining at 256 10 252 of 99 705 (10 percent). The adjacency costs once a map: dining's 1 380 096 edges are looked up for a neighbour and 1 373 224 of them (99.5 percent) found one with the opposite direction, the 5 040 components (summed over the six faces of the cube; 917 in the camera's view) once a view; `rough_row`'s 1 094 580 edges 1 094 546; `steps`'s 210 edges 156 (the others have no neighbour: boundaries).

What the surface rule changed, and what stays. On meshes finer than the lattice the share resolved by a line is now that of the other scenes up to a factor: the cells that a facet edge crossed are no longer unsure. `rough_row` (balls of 36 000 triangles) fell from 52, 42, 38 percent at `n` = 32, 64, 128 to 38, 21, 13 and dining (point) from 40, 32, 28 percent at 64, 128, 256 to 35, 20, 10 (spot 61, 51, 47 to 51, 29, 15). The planar scenes fell too (`steps` 20, 8.5, 3.4 to 19, 4.5, 2.2; `slit` 15, 7.2, 3.7 to 6.1, 3.1, 1.7), because the diagonal seam of a quadrangle is no longer a gap. What remains is by reason: for `rough_row` the silhouette of each ball (a curve: the cells that its outline crosses, 24 237, 17 597, 13 506) and the surface behind it where it is thin along the line (`other surface`, 30 749, 12 724, 5 478): the sum falls by 2.9 for four times the lattice, not yet by four (share times `n` 12.2, 13.5, 16.9), so the premise "a curve" is only approached at these sizes. For dining it is `overflow` (the chairs' rods and frames put more than six surfaces, or eight planes, in a cell: 20 178, 10 206, 5 064 of the point light's 35 142, 20 254, 10 252, about half) and the share falls by 3.4 for four times the lattice (times `n` 22.6, 26.0, 26.3). Raising `PENCIL_CELL_GROUPS` is the known way to take part of that; it is not done. `fold` is rare (222 of 13 687 for dining's directional light at 256) and the glass ball (a cell that does not lend) stays resolved by a line at any `n`, 12.4 percent of the `room + glass ball`'s first hits.

**Where it is used.** *Once before the solve, for the lights*: a point light's pencil is the cube about it, a spot's the square lattice that holds its cone, a directional light's the square across its direction on the scene's sphere; the lamp end's first segment (6.6) of every source line is the map's entry at its lattice point, with the power a point carries (the intensity times the exact solid angle of its cell, times the spot's law; the irradiance times the cell's area) laid on the piece it names, and the lines go on from that piece by the walk. The power laid on each piece by the map equals that by lines to the edge band (`pencil_lamp_end`). The same map answers the connection toward the light at a camera event: `visible_exact` replaces the walk of the shadow segment (a point, a spot and a directional light are delta sources: one pencil each): the map answers where it can and one line of the walk resolves the rest. The lamp end also takes from the map the faces a lattice line crosses before its first meeting (`crossings`: by lines the walk's record, by raster the faces' polygons rasterised as fans of triangles; the same lattice, entry by entry equal but at a lattice point on a face's edge, 6.6), and the rule's pilots are made by lines on a coarse lattice, one map by raster being made of the final lattice. *The read, for the camera*: the camera's pencil gives each pixel's first event (the cell, the key, the distance) at once; the camera's lines are the pixel centres.

**What it is not used for.** The builder's lines inside a cell (they start at points drawn on each in-entry and go in drawn directions: no shared origin or direction, and the cell's content may not lend). Area lamps (every point of the emitter is an origin: a family of pencils, not one). Lines after a curved sharp surface (a sphere's reflection has no common origin or direction: a caustic). Lines after a turning pass.

**The image source of a plane mirror is the next pencil of a channel** (built for perfect flat mirror pieces). The lines of a pencil that meet a plane mirror of a cell leave it as the lines of ANOTHER pencil: those from the image of the origin in the mirror's plane (perspective), or parallel along the reflected direction (the rectangle and the axis reflected), carrying the mirror's reflectance times the strength; it is again a regular lattice, so its visibility is the same map. A cell declares its perfect flat mirror pieces by the ability `FLAT_MIRRORS` (a triangle with no shading normal whose material is a perfect mirror: one reflected line, no spread, the weight of its reflectance; `Abilities::mirrors`). The lamp end makes, for every pencil and every such piece that its lines meet from the front, the IMAGE pencil: the lattice points that carry light are those whose line crosses the piece's triangle ahead of its start at a point the original pencil sees (the original map's exact look-up of the point), its raster leaves out the geometry on the far side of the plane (the triangles with no corner strictly in front of it: `PencilClip`) and its crossings of faces before the plane are dropped; the original pencil's lines that meet the piece are not followed (the image's carry what it reflects), so the light the mirror lands is laid by a regular lattice, not by lines landing where they fall. Covered: perfect flat mirror pieces, by the raster. **A lattice cell whose lines turn is laid over the image of the cell (A5).** Where a pencil's lattice meets a ray line that turns (a mirror branch of a curved or smooth-shaded mirror, a refraction, any pass that turns) and is followed on (a flat mirror piece with an image pencil is the case above and stays), the lamp end does not lay each lattice point's light at the one point its centre line lands. The CELL is the rectangle of lattice coordinates about the point, cut to the face, its power the cell's exact measure times the pencil's radiance (the lattice point's power). The centre line is probed first (followed through its turning events to its first event that writes a row, nothing booked): a line that does not turn, or does not land, is followed as a point as before. Otherwise the four corner lines of the cell are probed the same way: they share the cell's key, so at an event with several lines they draw the same ONE line (drawn in proportion to the weights, carrying their sum), and a landing is the cell, the piece (`Visibility::key`), the point, the normal, the arriving direction and weight. When the four land on one piece of one cell by one sequence of turns (the sequence of turning cells, the count of events) and the quad of the landing points is not FOLDED (its two triangles, in corner order, turn the same way about the piece's normal; a degenerate quad, a point or a line, is not folded), the cell's power, exactly the corners' mean arriving weight, is laid by a `k x k` lattice of bilinear points of the quad, each a line arriving along the bilinear direction with weight (that power) / `k^2`, started inside the landing cell ahead of the event by half the least flight the corners had in it, and followed as any line (the landing cell's own answer writes the row, and goes on as it does for a line); `k` is the quad's extent over the landing piece's side over `quad_points_per_piece` (4), at least 1 and at most `quad_k_max` (16), so that a cell that spreads lands spread and a cell that focuses lands as one. No light is made at a caustic: the quad's area says only where. When the four do not land together (another piece, another cell, another sequence, a folded quad, one lost) the cell is SPLIT in four (its power shared in proportion to the density of the cell's measure at the sub-cells' centres) and tried again, down to `quad_split_depth` (2) splits, and below that the part's centre line is laid as today, one point. The lamp end's ledger counts the cells laid over quads, the splits and the parts laid as points (the cost table's note). Covered: one or several turning events followed corner by corner as long as the four stay on one sequence and one piece; at an event with several lines (a refraction and its reflection) the drawn line is the one the four share, so the cell goes by one branch (unbiased over cells; a cell whose corners draw different branches is split). Not covered: a cell with no ray part or a landing that writes no row (the lines are followed as points), the crossings of faces by the corner lines (only the centre line's first segment is counted), a quad that straddles two pieces (split, then points), the landing event's own further lines (they follow the sub-lines as any line's). Not covered, and kept as lines: curved (smooth-shaded) and rough mirrors, the image of an image (a line of an image pencil that meets a mirror is followed), a pencil whose origin lies in the mirror's plane, a map by lines. THE LEDGER: the image's lattice declares the power `rho x` (the sum of what the original's lines that meet the piece carried), so its lattice carries exactly that (the points' powers are scaled to it) and the emitted power is the source's exactly, not in expectation; each original line that meets the piece is booked at its skip, its emission and its absorption the share `1 - rho` the mirror takes.

**A partly covered surface in a map (13.5).** The visibility along a segment is the product of `1 - a_k` over the surfaces it crosses, `a_k` the coverage at the crossing. A lent triangle carries its coverage (`LentTriangle::cover`, the constant of a BLEND surface with no texture that passes straight; `cover_varies` for an alpha-tested one, a textured alpha or a surface that does not pass straight). A partly covered triangle is NEVER a covering plane of a lattice cell: its plane is kept apart from the opaque planes (triangles of one plane share an entry only when covered alike) with its coverage; where a triangle of a constant-coverage plane covers the cell and the segment crosses it, the look-up multiplies the transmittance by `1 - cover` (`LookupResult::factor`, `visible_exact`'s transmittance); where the coverage varies, or the plane does not cover the cell, the cell is not decidable and the one line of the general path resolves it. A cell with a partly covered plane does not take the surfaces' rule, which takes every lent triangle for an opaque blocker.

**The beam of a lamp end's line.** A line of a pencil's lattice carries the footprint it stands for (the contract's `Line::beam_u`, `beam_v`, `beam_growth_u`, `beam_growth_v`: the parallelogram perpendicular to the direction and centred on the line, of the cross-section at the line's start in the cell it is asked of, and its change per unit length): the CELL of the lattice the line stands for, cut to the face. A parallel pencil's is the two half sides across the lines, constant; a point pencil's (a cone, a hemisphere, a cube) is nothing at its origin and grows with the distance by the angular cell, the change of the unit direction across the cell taken perpendicular to its central direction. It is the same for the raster's map and the walked one, for it is the lattice cell's and not the map's. The packet carries it from the first segment to the cell the map resumes the line in (advanced by the length flown), through every straight pass from cell to cell (the next cell's start section is the section at the crossing), and drops it (zero) at any event and after any turn: a continued line has no footprint. A lattice cell laid over the quad of its corners (A5) or split (its parts' centre lines) has the part's cell as its beam. The cell's own ordinary lines (a source's `emit`) have none.

**What the lamp end says before it makes the maps.** One flushed line: the number of maps, their sides, the lattice points and the bytes they will hold (a hit and a cell record a point, an upper bound), the largest map and, in the comparison setting where the side is doubled, the old and the new map of the largest pencil held together; the read's maps are said the same way. No resolution is lowered.

**The emission's own crossing, the memory of a map and its work.** A pencil source that lies on a face of its own cell leaves it at its origin: the emission is the crossing of that face's out-entry at distance 0, counted by `emission_crossing` as the cell's own lines count it, and the map's crossing list leaves it out. The crossings of a map are used point by point and released with the lamp end (a map keeps what the read looks up: the hits, the lattice cells' records, the components, the index of the triangles; the walk's lists of crossings are moved into one list and released at once). The lattice cells' records are made in bands of rows, in parallel, only for the bands a triangle reaches; the empty band answers the empty record. What does not depend on the pencil (the lent triangles in the world, their adjacency, the index of the triangles, the cells answered by lines) is made once for a `PencilWork` and shared by every map made with it that asks the same way (the lamp end's, or the read's: no faces' crossings are made for the maps the lamp end does not use); the faces' crossings are made only for a map the lamp end uses, and the boundary-share pass runs in parallel (the comparison setting).

**Counts** (a table for each use; no timing). By lines the cost is the segments walked (the answers of cells asked, and the stretches through the empty space, each a search for the next region) and the cells crossed. By raster it is the triangles submitted (the lent triangles, once a view), set aside (behind the origin, outside the lattice, edge-on), the lattice points tested (the sum of the boxes) and the lattice points covered (the sum over triangles: the lattice points plus the overdraw), and for the cells that do not lend the lattice lines that crossed them. They are known before the map is made, from the triangles' projected boxes.

Camera's pencil (A), a point light's cube `6 x 64 x 64` (B; `steps` 96) and the lamp end's lattice `6 x 128 x 128` (C). "Segments walked" is the answers of cells plus the stretches through the empty space (each a search for the next region); "triangles submitted" is the lent triangles once a view (a cube six times), "points tested" the sum of the boxes of their projections, "points covered" the sum over triangles of the lattice points inside (the lattice points plus the overdraw). Dining's 460 032 triangles are the pieces its 458 853 triangles are cut into by the regions.

A, the camera:

| scene | lines | segments walked (answers + empty stretches) | cells crossed | triangles submitted (set aside) | points tested | points covered | merged lines |
| --- | --- | --- | --- | --- | --- | --- | --- |
| room | 144 000 | 288 000 (144 000 + 144 000) | 144 000 | 20 (8) | 1 355 961 | 144 000 | 0 |
| steps | 144 000 | 288 000 (144 000 + 144 000) | 144 000 | 70 (13) | 1 953 063 | 214 035 | 0 |
| slit | 144 000 | 288 000 (144 000 + 144 000) | 144 000 | 40 (16) | 1 629 244 | 279 263 | 0 |
| two_boxes | 144 000 | 288 000 (144 000 + 144 000) | 144 000 | 48 (12) | 2 099 049 | 205 476 | 0 |
| mirror_wall | 144 000 | 288 000 (144 000 + 144 000) | 144 000 | 28 (8) | 1 362 115 | 144 000 | 0 |
| rough_row (10 balls) | 144 000 | 347 146 (179 370 + 167 776) | 179 370 | 364 860 (40) | 11 128 232 | 226 612 | 0 |
| dining | 518 400 | 1 416 698 (561 998 + 854 700) | 561 998 | 460 032 (187) | 15 337 586 | 324 939 | 0 |
| room + glass ball | 144 000 | 307 925 (154 775 + 153 150) | 154 775 | 20 (8) | 1 355 961 | 144 000 | 21 438 |

B, the point light:

| scene | lines | segments walked (answers + empty stretches) | cells crossed | triangles submitted (set aside) | points tested | points covered | merged lines |
| --- | --- | --- | --- | --- | --- | --- | --- |
| room | 24 576 | 49 152 (24 576 + 24 576) | 24 576 | 120 (28) | 311 444 | 24 576 | 0 |
| steps | 55 296 | 110 592 (55 296 + 55 296) | 55 296 | 420 (204) | 846 962 | 61 598 | 0 |
| slit | 24 576 | 49 152 (24 576 + 24 576) | 24 576 | 240 (93) | 426 635 | 34 382 | 0 |
| two_boxes | 24 576 | 49 152 (24 576 + 24 576) | 24 576 | 288 (132) | 374 904 | 27 316 | 0 |
| mirror_wall | 24 576 | 49 152 (24 576 + 24 576) | 24 576 | 168 (58) | 345 700 | 24 576 | 0 |
| rough_row (10 balls) | 24 576 | 50 915 (25 563 + 25 352) | 25 563 | 2 189 160 (1 805 428) | 31 017 465 | 26 580 | 0 |
| dining | 24 576 | 70 063 (25 517 + 44 546) | 25 517 | 2 760 192 (2 292 491) | 29 979 238 | 8 190 | 0 |
| room + glass ball | 24 576 | 49 993 (25 019 + 24 974) | 25 019 | 120 (28) | 311 444 | 24 576 | 694 |

C, the lamp end's lattice:

| scene | lines | segments walked (answers + empty stretches) | cells crossed | triangles submitted (set aside) | points tested | points covered | merged lines |
| --- | --- | --- | --- | --- | --- | --- | --- |
| room | 98 304 | 196 608 (98 304 + 98 304) | 98 304 | 120 (28) | 1 234 594 | 98 304 | 0 |
| steps | 98 304 | 196 608 (98 304 + 98 304) | 98 304 | 420 (204) | 1 497 098 | 109 406 | 0 |
| slit | 98 304 | 196 608 (98 304 + 98 304) | 98 304 | 240 (93) | 1 688 613 | 137 790 | 0 |
| two_boxes | 98 304 | 196 608 (98 304 + 98 304) | 98 304 | 288 (132) | 1 480 998 | 109 413 | 0 |
| mirror_wall | 98 304 | 196 608 (98 304 + 98 304) | 98 304 | 168 (58) | 1 368 512 | 98 304 | 0 |
| rough_row (10 balls) | 98 304 | 203 504 (102 165 + 101 339) | 102 165 | 2 189 160 (1 811 464) | 105 771 667 | 106 460 | 0 |
| dining | 98 304 | 280 542 (102 039 + 178 503) | 102 039 | 2 760 192 (2 292 856) | 96 998 982 | 32 254 | 0 |
| room + glass ball | 98 304 | 199 940 (100 075 + 99 865) | 100 075 | 120 (28) | 1 234 594 | 98 304 | 2 767 |

The lamp end's tables (`pencil_lamp_end`: the power the lattice lays on each piece its lines meet first, a point light of intensity 1: `4 pi`; a spot: its law's integral over the lattice; a directional light of irradiance 1: the area of the square): the power by the map and by lines differ only by the power of the lattice points on which the two hits differ (the sum of the absolute differences over pieces is at most twice that power, which the program checks), 0 on every scene but `two_boxes` and `open_sky` and dining's spot, and the totals agree to rounding (1e-13 of the source's power):

| scene, light | lattice | total power | on pieces (number, power) | absorbed | escaped | sum of absolute differences | power of the points whose hits differ | difference / total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| room, point | 128 | 12.5664 | 20 pieces 12.566 | 0 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| steps, point | 128 | 12.5664 | 45 pieces 12.566 | 0 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| steps, spot | 128 | 0.980297 | 14 pieces 0.9803 | 0 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| steps, directional | 128 | 39.29 | 0 pieces 0 | 16.21 | 23.084 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| slit, point | 128 | 12.5664 | 36 pieces 12.566 | 0 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| two_boxes, point | 128 | 12.5664 | 38 pieces 12.566 | 0 | 0 | 1.70e-03 | 8.49e-04 | 1.351e-04 |
| mirror_wall, point | 128 | 12.5664 | 28 pieces 12.566 | 0 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| rough_row (10 balls), point | 128 | 12.5664 | 4134 pieces 12.566 | 0 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| open_sky, point | 128 | 12.5664 | 14 pieces 9.6916 | 0 | 2.8748 | 8.44e-03 | 4.22e-03 | 6.714e-04 |
| open_sky, spot | 128 | 0.980297 | 5 pieces 0.9803 | 0 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| open_sky, directional | 128 | 58.76 | 12 pieces 18.847 | 6.527 | 33.386 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| room + glass ball, point | 128 | 12.5664 | 21 pieces 12.566 | 0 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| dining, point | 128 | 12.5664 | 1816 pieces 3.0918 | 0.003961 | 9.4706 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| dining, spot | 128 | 0.980297 | 2597 pieces 0.77344 | 0.001514 | 0.20535 | 3.46e-05 | 1.73e-05 | 3.528e-05 |
| dining, directional | 128 | 29.4649 | 709 pieces 8.3446 | 1.797 | 19.324 | 0.00e+00 | 0.00e+00 | 0.000e+00 |
| box_inside, point | 64 | 12.5664 | 0 pieces 0 | 12.57 | 0 | 0.00e+00 | 0.00e+00 | 0.000e+00 |

## 8. The truth for the stages

- **Particles.** Light particles from the emitters, followed by the control's own walk, are
  counted where they cross faces: flux by entry, apart for "no surface event yet" and "at
  least one". The lamp end `S` (the particles' first exit after a surface event, by out-entry),
  `u` and `xu` are held against these counts entry by entry, with the counts' own standard
  errors. `S` must hold within the noise at every `n` and `K`: its lines blur nothing. S lies on the unknowns a cell's row names (the formula kind's rows name its private unknowns), the particles count a first exit on the out-entries: the model of that comparison is S on the out-entry plus the cell alone solved with S as its source (its blocks, the private -> out blocks of a chosen cell scaled by its exit share, no other cell), and a cell's operator alone is held with the relation applied on every unknown, the private ones included.
  The particles' sources are drawn in proportion to their power: an emitter's triangle by its
  area times the channels' sum of its emission (the tracer's own source table), a point uniform
  on it, so that every lamp particle is born carrying one constant flux, `pi P / count` in the
  channels' sum (`P` the sum over the emitters of area times that sum), in the colour of its
  emitter; the environment's particles are born with one constant flux likewise, `L pi R^2 4 pi
  / count`. A particle's weight at birth is therefore one constant, and the weights a count
  meets after it are the laws' alone. (Drawn by area, a small bright lamp among large dim
  emitters is a rare particle about a hundred times heavier than the rest: an entry it lights
  is a few rare heavy crossings, its mean right and its batch error far under-read.)
  The particles are the cell-free ruler of every stage that works on the faces: they follow the
  Scene's own triangles, materials and media (the path tracer's laws, 13), never a cell, and
  count what crosses a region's face. A crossing is one record handed to a callback, in the order
  along each particle, all of one particle's crossings on one thread: the region and face, the
  point in the face's own two coordinates and in the world, the direction (unit, the way the line
  goes), the flux (linear, three channels), the particle's index (the number it is keyed by) and
  the crossing's ordinal among its own (0 for its first), whether the particle has had a
  smoothing surface event or a scattering in a medium since it started (`scattered`: a sharp
  surface or free passage is not one), the sharp surfaces since its last smoothing event, and
  what happened in the visit to the region. A particle's start is its ordinal 0, wherever its
  emitter lies (in a face, inside a region): nothing is inferred from the first crossing. `S` is
  the flux of a particle's first exit after it is `scattered`, `u` of every exit and `xu` of
  every entry after it; they are tallied from these records alone. Three identities hold the
  particles themselves: (1) on every scene of the list (the rooms, the kit's stages, the
  textured, rough and mirror scenes, the medium and the environment) the ledger closes (global,
  by region, and against the callback's own sum, to 1e-12 of the power), `count_particles`
  accepts the scene and places every crossing on an entry, and its `S`, `u`, `xu` by region
  equal a second tally of the same particles keyed by the particle's number; (2) law by law,
  the flux through a face of a region is an integral the path tracer's estimator can also take,
  the adjoint, `A pi mean(L)` over points uniform on the face and directions cosine-weighted
  about its normal with `L` the estimator's own estimate of the radiance that arrives there
  (its next-event estimation and its walk, the law of every surface and medium it meets), and
  the particles' count of it (batches give its error) agrees by face, into and out of the region,
  within 4.5 standard errors of the difference, on one small scene a law: Lambert, mirror, the
  metallic-roughness law at two roughnesses, a texture, smooth and frosted glass, the medium at
  g = 0 and g = 0.7; (3) a face a surface lies in is left out of (2) (the radiance at its plane
  is the surface's own).
- **The reference of a scene is made once and read.** The cell-free particles of a scene are
  traced once (`reference_store SCENE OUT`) and every crossing of a region's face is written to a
  file (`pathtracer/reference_store`): the point on the face in the face's own axes, the
  direction, the flux by channel, the ordinal among its particle's crossings, the region, the
  face and the flags (into, scattered, environment, born here), 40 bytes in 32-bit reals, a
  particle's crossings one after another; a header holds the scene's name and a digest of its
  regions, triangles and materials, so that another scene or another build is refused by a
  sentence, and a block a batch (its source, its particles, its crossings, its ledger). Nothing
  of `n`, `K` or a cutting is in it: any binning is made from it afterwards, by the same
  tally (`EntryTally`) that counts live particles, to the bit when read in the order of the
  same stream. A store is at most about 2 GB (a ruler reads it in
  seconds): the count of particles is the fewest of one million, what fits the bound at the
  crossings a particle a probe measures, and what fits twenty minutes of the cores, in 8
  batches; the block header says it. The ruler that counts cell-free particles (`ray_form_truth`)
  reads the store and traces nothing; a ruler with no store says in one sentence
  how to make it. The rulers that follow the cells' own ray form (`particle_tally`) do not
  read it: their classes (line-carried, or past a line of a cell's row) are the cells'.
- **Lines for the table.** `G` is held against dense deterministic lines from each out-entry.
- **Analytic cases.** The furnace, a closed room with uniform emission and albedo: every
  pixel is `Le (1 - rho^N) / (1 - rho)` for walks cut after `N` events, to rounding, by the
  walk's own form of the direct light; every entry's radiance of `u` is `Le rho / (1 - rho)`
  (the reflected part), to the lattices' noise, its mean over the entries to rounding. Two parallel faces: the table's entries are the form factors' bin
  integrals.

## 9. Checks, in the order the stages are built

**How to read the evidence.** The table describes physical expectations and past
experiments, not a list of CTest targets or universal pass thresholds. Implementation
checks live in `cpp/checks`; property programs under `cpp/apps` report measurements.
Inspect the unfiltered picture at fixed exposure as well as its error statistics.
- **Exact identities** hold to rounding and say only that the bookkeeping is right:
  conservation (a column's sum, a ledger), one thing computed two ways with the same random
  numbers, a rigid motion. They are kept where exactness is the claim and are never the
  evidence that a stage is right.
- **Against an independent truth.** Every stage's product is compared with the same quantity
  obtained by another route (particles counted on the faces; the picture of the same unified
  cells followed by lines only), with the standard error of both and by blocks, so that a
  shape is told from scatter. This is the evidence that a stage is right.
- **Over operators, not over one kind.** Every stage of the back end runs on the hand-written
  unified cells (a table alone, a mirror, glass, a narrow lobe, scattering inside a volume, a
  source alone, private unknowns, one part alone, one operator placed twice) as well as on
  the kinds of the front end.
- **The premise of every approximation is measured.** Where a stage treats light as uniform
  over a piece or a square, a test gives it light that is not, states the error it should
  make, and measures it at two or three counts of bins: an error that does not fall as the
  bins get finer calls for checking the discretisation, reference and active refinement limits.
  For the empty table, vary the actual subdivision bound `c` in `empty_table(itf, s, c)`
  at fixed `s`, reporting directions and cap hits. Vary `s` separately at fixed `c`.
  Report weighted reciprocity and uniform-radiance row error separately from column
  closure. Neither error is required to decrease strictly at every step.


| stage | expectation or comparison |
| --- | --- |
| geometry | polygon intersection and difference areas add up to 1e-12; the square map's `mu` is `pi / K^2`; a direction and its reverse are in mirrored squares |
| ownership | every surface point has exactly one owner; clipped pieces' areas sum to the triangle's |
| traced = control | same random numbers: the two pictures agree path by path (to 1e-9 of a pixel); the furnace by the walk's own form is exact to rounding; next-event estimation and the walk's own form agree within their noise on every scene; in this comparison, and in the comparison of a moved scene's picture with the plain one, the walks are cut after 32 events (the check's own number): two computations of one path differ by rounding, a diffuse bounce multiplies that difference (about 1.6 times an event, measured), and beyond some forty events it has grown to the size of a piece: a longer comparison would measure that growth and not the code |
| interface | parts of a face sum to its area; pieces of a part sum to its open support; hand-over columns sum to 1; the direction hand-over is a permutation for the eight symmetries; a scene turned and moved as a whole gives the same entries and tables to rounding |
| empty table | `sum G + sink = 1` for every out-entry, to 1e-12 in units of the entry's grid cell (`abs(sum - 1) x area(piece) / area(grid cell)`: rounding scales with the face's coordinates, not with a piece that is a small share of its grid cell; the number a piece is printed when above 1e-12); measure the departure of `G nu` from symmetry under reversal (reciprocity) and the difference from dense lines |
| field form | columns sum to 1 with `absorbed`; non-negative; a rigid motion of the cell gives the same table |
| solve | the ledger closes; entries agree with the particles within their errors; the furnace box is `Le / (1 - rho)` |
| read | `e = 0` equals the control; `e` in {0.01, 0.02, 0.05} are shown beside it with their counts of segments; in the furnace every `D` is 0 to the field form's own noise |
| invariance | the whole chain on a scene scaled by 10 and turned by 37 degrees gives the same pictures |

**The bench of the read's forms** (`read_bench`, `apps/backend/read/read_bench.cpp`). A read has forms (the gather's, the direct light's: keys of `read_scene`'s table, each value a form that stands apart from the others), and a form is judged by the error it leaves against what it costs, on one and the same solved field. The bench solves ONE frame once (the frame's keys, as `read_scene`) and makes the read many times on it, one setting each (a comma list of read keys: `gform=share,gk=4`), after a reference setting chosen by the user (`gather=lines,lat=4,reps=64`, or the same form at a finer lattice); so every difference between two pictures is the read's alone, with no change of the field, the lamps or the random numbers of the frame. For each setting it writes the picture and the signed difference to the reference (the whole picture, both as `.npy`) and one row of a table (printed and written as text): the ratio of the means, the rms of the relative difference, the same after a low-pass of 4 pixels (the systematic part, which averaging does not remove), the largest low-pass deviation, the read's cost in the cost table's classes (segments, raster cells, look-ups, lines; SPACE, made once for the frame, apart from PIXEL, growing with the pixels) and the read's seconds, and the forms' counts a pixel (the gather's nodes cut, undecided, sub-lines sent and finer look-ups; the direct term's bins summed, cut, undecided and lines sent). Errors are on the sum of the channels and relative to the mean of the reference in the region; `box=x0,y0,x1,y1` restricts the table to a region (a wall above an object, a penumbra). The keys of the settings, their defaults and their refusals are the table of `apps/common/read_keys.hpp`, which `read_scene` reads as well; a key that made the frame is refused in a setting.

## 10. Scenes, from plain to hard

1. A closed room (six slab cells), one emitting panel lying in the ceiling's face.
2. A box standing on the floor (its bottom in the floor cell's top face: a sealed contact).
3. A sphere resting on the floor (a tight region; the surface far from the faces in places,
   touching them in others).
4. Two rooms with a wall between and a door.
5. One wall that passes through two cells (clipped content), and a box whose region is turned
   by 30 degrees against the floor's bins.

The second set, the scenes on which faults were hunted (diffuse and emitting only; a room is
slab cells, every object a tight region of its own, a wall with a door or a slit one region a
part): a lamp as large as the ceiling over a box and a ball; a very small bright lamp (hard
shadows); two lamps and a slim pillar; staggered steps under an overhanging slab; a wall with
a floor-to-ceiling slit before a narrow lamp; three rooms in a row lit through two doorways;
an emitting box standing on the floor; a room open to a constant environment with no lamp.

**A pencil's power, its lattice and its edge.** (1) The lattice holds exactly the power its pencil declares: the points' powers (the solid angle or area times the strength and the law) are scaled, a channel each, by declared / sum, so a lattice too coarse for the law (a cosine cone near the horizon) never mis-integrates it; the lamp end's first hits and the read's look-up are the same light. (2) The lattice's size follows what the map must resolve: a lattice cell across the lines about the median area `A` of the exposed pieces (the receivers' bins), so a PARALLEL pencil needs `pi R^2 / A` points over the disc of the scene's sphere, a point's sphere `4 pi R^2 / A`, never fewer than `pencil_lattice_side_min` (8) squared nor more than `pencil_lattice_side_max` (192) squared a view (named numbers, set by `--numerics=FILE`; ONE cap, the side a view, so a pencil's points are at most the views' worth of it), and never fewer than its share of the line count gives. THIS LOWER BOUND AND THE DOUBLING THAT FOLLOWS ARE THE COMPARISON SETTING's (6.6): by default a pencil's lattice has the rule's `N` times the source's share of the power as its point count, and nothing else (one raster for a point, a spot, a directional light). In the comparison setting this side is the LOWER BOUND, and the side is then DOUBLED from the map of that side while the share of BOUNDARY cells among the lit cells (a lit cell with an unlit neighbour or a neighbour that is not one continuous surface with it) is above `pencil_boundary_share` (0.03: a ratio of cell counts, of the order of the edges' length times the cell side over the lit area, so 3 % bounds the cells an edge can alias to a few in a hundred lit cells, each wrong by at most one cell and, the lattice being offset by a key, by zero on average), up to the maximum (a slit narrower than a few cells aliases the fixed lattice and lands light that is not there; the doubling and the offset are for that); the maps are always by raster (a pilot's maps by lines are made again by raster). A look-up is unsure only where a silhouette or a boundary crosses its lattice cell or more surfaces than the cell keeps meet it. (3) The penumbra by the edge's position (order 1 to 2): a soft shadow is `K` hard shadows laid over one another, and interpolating brightness changes nothing; what is interpolated is the edge's position inside the node. THE COUNT FOLLOWS THE GEOMETRY (the comparison setting; by default an emitting piece is one bin of its lamp, one pencil at its centroid, for the read's map): the points of an emitter are chosen so that the spacing `a` stays within `emitter_join` (0.08) of the distance `d_b` to the nearest BLOCKER the emitter sees, `p = ceil(longest edge / (emitter_join d_b))` between the declared least count (4) and `emitter_max_points` (16), keys `ejoin` and `emax`. The blocker is read where it is seen: the back end makes a PILOT raster of the piece's centre (a hemisphere pencil of `pilot_size` 48, by the carrier's map, before the stages: `refine_emitter_points`), and `d_b` is the nearer side of the nearest DEPTH DISCONTINUITY above the horizon, a pair of neighbouring lattice points that meet nothing and something, or whose hits are not on one plane (each off the other's by more than `plane_steps` 2 lattice steps at its distance: a silhouette edge; a floor, a wall meeting a floor and a contact are none); no discontinuity keeps the least count. The cell then replaces the piece's points by its generator's at `p`. The first-order law joins the copies only while `a / d_b` is small (the slit's wedges stand at p 4 and 8 and are gone at 16). A pencil declares the width it stands for (`SourcePencil::width`, the node's angular extent for a PARALLEL pencil of a lattice of directions; `spacing`, the lattice's spacing on the emitter, for a point; none: a true point, spot or sun, whose shadow is hard in truth). Turning the direction by `delta` moves a shadow's edge on the receiver by `d_b delta` (`d_b` the blocker's distance from the point), so a point at the signed distance `t` from the map's edge (across it, lit positive, in the lattice plane) sees the share `clamp(1/2 + t / (d_b width), 0, 1)` of the node; for a point of spacing `a` on an emitter the ramp's angular width is `a (1 / d_b - 1 / d_x)` (`d_x` the point's distance from the emitter's point), valid while the blocker is farther than two spacings. For a PARALLEL pencil the edge is found by the point's own STATE: a lattice cell is lit for the point when what its line first meets is not nearer than the point, shadow when nearer, and the edge is the nearest cell whose state is not the point's own, searched by rings outward from the point's cell as far as the most a ramp can reach (the distance transform of the cells whose first meeting differs only bounds where to look: the nearest change of any kind need not be an edge of light for this point). The map gives, once, for each lattice cell the distance (a distance transform) to the nearest cell whose first meeting differs (another cell of the scene) and that meeting's depth; `LightMaps::direct` returns the share; the program key `edge=1|0` (default 1) turns it off to compare. It is exact for one straight edge with the light uniform in the node (error `O(width^2)`: the edge's curvature, the change of `d_b`); where a blocker is thinner than the ramp or a corner is rounded the shape is plausible and inexact; a shadow between two parts of one cell (a self-shadow) keeps its hard edge. For a PARALLEL pencil the edge is ONE object found the same from both sides: the boundary between a lit and a shadowed lattice cell (lit against the plane of the receiver's triangle through the point), half way between their centres, and the span is the SHADOWED side's blocker gap times the width, used from both sides, the share `clamp(1/2 + t / span, 0, 1)` with `t` the signed distance to that boundary. THE PER-PATCH LIST (`ReadInputs::patch_split`, key `patch`, default 16; 0: none): the receiver's triangle is cut into `split^2` patches (its barycentric lattice) and, once for each patch and pencil, from one look-up at the patch's centre and the map's own cells (no look-up) at its corners and edge middles, the pencil is classified WHOLLY LIT, WHOLLY IN SHADOW or MIXED: wholly when no cell of the map changes (the distance transform of the cells whose first meeting differs) within the patch's footprint in the lattice, the ramp's reach and a cell and a half, and the corners hold the centre's state against the triangle's plane. A pencil that is constant over the patch is taken ONCE a patch (its transmittance 1, or skipped); the law (the kernel, the strength, `1 / r^2`) is still evaluated at the pixel's own point; only a MIXED pencil is looked up for the pixel. The look-ups of the list's own classification are counted beside the pixels'. The lamp end's first hits (the rows of the solve's source) stay as they are.

### 10.1 The scene kit's scenes

Scenes of the kit's own descriptions (sizes, colours, lamps and cameras as data), cut as the
kit cuts and made of this repository's parts (`scene/kit/`): a wall, floor or ceiling
is a slab, a closed box that is its own box region; a wall with an opening is cut into slabs
around it; an object is in the box round it grown by 2 cm on every side but its bottom
(standing) or on every side (floating); a lamp is a rectangle 2 mm under the ceiling in a 2 cm
box touching it, of radiance emission / pi where the kit gives an exitance. A kit diffuse
surface is a Lambert surface of rho the base colour; its metal of roughness 0 a mirror of
rho the colour; its emitter has rho 0. Balls are tessellated 96 x 192 and carry the sphere's own normal at every corner (a ball
is a smooth surface: 13.4); a camera's field of view is the kit's vertical one, the horizontal one follows the
picture's aspect. Scenes: mat_diffuse (the stage with a box, a ball and a drum),
contact_stage, cell_contact (blocks sharing faces), cell_turned (an oriented box region),
cell_motion_a and _b, cell_motion_free_a and _b (the two poses of a move, each a static scene),
env_constant, blog_mirror, blog_bleed, blog_nextroom, blog_swap_room, blog_readout_room. The scenes of the metallic-roughness surface (13.1) are cut the same way: mat_plastic, mat_metal,
mat_rough_row, cell_instances (and cell_instances_unique: the same surfaces; the kit's two differ in
how the host shares an operator), blog_phen_metal, blog_phen_mixed, blog_ladder; tex_base has
the textures of 1.2's reader on its surfaces; light_rect an emitting rectangle in a cell of
its own. A base colour channel of 1 in the kit's description is taken as 0.99 (a base colour is
below 1). The scenes of opacity, the clear coat and the normal map are written by the kit as glTF files and
read by the reader (1.2), so that what the reader fills is what the scene holds: opacity_leaf (a card
of alphaMode MASK in front of a ball, its texture an ellipse with a vein and alpha 0 outside),
opacity_pane (a BLEND pane, alpha 0.4, in front of the trio), coat_ball (a red base under a
coat of factor 1, a blue base under a coat whose factor is a checker texture), normal_plate (a
plate with a normal map of tiles and a TANGENT attribute, and a second without tangents). The goal's four complex scenes (`scene/kit/complex/kit_reading_room.cpp`, `kit_arcade.cpp`, `kit_workshop.cpp`, `scene/kit/props.cpp`: the shapes are this
repository's own, written from the sizes and profiles of the kit's descriptions, the textures its
own patterns with the kit's colours and scales; a textured material's picture is divided by its
largest value a channel and the base colour factor is that value, so that the albedo bound is the
colour's): reading_room (two rooms, a window in the west wall and a doorway in the partition cut
into slabs; a table, five chairs, a glass vase and a metal bowl with fruit, two shelves with books
in rows and jars, an armchair, a side table, a table lamp whose bulb is the emitter, a rug, two
paintings; the sun through the window as a directional lamp and a sky map of 512 x 256 pixels; the
floor carries a plank normal map: its data is read, the kind's event for it is built separately from the scene),
arcade (a gallery behind nine fluted columns and eight arches, urns on plinths with a coated glaze,
benches, two glass orbs on pedestals, the low sun and the sky map; 1.39 million triangles in 38
regions), workshop (a closed room, a bench with tools, a copper pot and green glass bottles with an
attenuation colour, a pegboard of alphaMode MASK, a wall shelf with jars and bottles and a glowing
strip, crates, two stools, a pendant, a spot light over the bench, an area lamp as the skylight; the
brick walls carry a tile normal map; the glass bottles, the strip and the pegboard touch exactly what carries them) and blog_contract_room (the cell contract's toy room; the water is a closed body of
glass of index 1.33 between the basin's boards whose top is a height surface of two sines, a
64 x 64 grid with vertex normals from the height's gradient (`Kit::height_body`); the body floats a millimetre off the boards on every side, since glass in exact contact with a diffuse board is a contact the path tracer does not cross; the fog
cell that holds a cube, optical thickness 1 across, albedo .9, isotropic, stands between the mirror and the basin). The exact-contact scenes touch_glass, touch_emit and touch_mask (`touching` in kit_scenes.cpp): a closed room of 1 m with one lamp panel and one pair of contents that touch or stand a gap apart (a glass block on a diffuse pedestal, an emitting slab under a diffuse board, a card with an opacity mask in front of the back wall), each with the gap 0 (suffix _g0), 1e-3 (_g3) and 1e-5 (_g5) of the room's unit. The glass scenes (13.2), in the kit's cutting with clear glass of base colour .99 (a channel of 1
is refused as a base colour) and index 1.5: mat_glass_solid (a ball, a block and a ball tinted by an
attenuation colour over a striped board), contact_plate (index 1, on the floor) and
contact_plate_lifted (0.05 above it), the gs_ scenes of glass touching glass, a diffuse box or a
mirror in a plane (gs_block, gs_plate, gs_glass_stack, gs_glass_beside, gs_glass_by_box,
gs_mirror_cell, gs_glass_wall), a block lifted off the floor by 1e-5, 1e-3 and 1e-2 of its size
(gs_block_lifted, gs_block_lifted2, gs_block_lifted3), gs_ball_near, blog_spheres and
blog_phen_spheres. A glass body that rests on a surface in the plane of one of its faces is the
settled case (2) of 13.2: its reference shows what the law gives there (a resting plate is dark).
The thin-walled glass of mat_glass_thin (a sheet of no thickness: one interface pair, the line
goes on straight) is an open sheet, which 13.2 refuses until it has its own law. The fault page's
second group, in `scene/rooms/fault_page_rooms.cpp`: glint_ball (a rough metal ball
under a small lamp over a diffuse floor), mirror_patch (a mirror throwing a patch of light onto
a diffuse wall, a screen keeping the lamp's own light off it) and colour_balls_wall (coloured
diffuse balls 5 cm from a wall). A name
ending `.gltf` or `.glb` is that file with its regions file (1.2).

**The toy scenes** (`src/scene/toy/`, `toy_` names, run by `read_scene` and `read_bench` like any scene). Each is a few surfaces whose right answer is known in closed form, and the closed form is written beside the scene that has it and printed by the programs as the expected values (the bench prints them again above its table): `toy_uniform` (a closed box whose every wall emits and reflects: every patch reads e / (1 - rho)); `toy_ramp` (a strip whose base colour is a linear texture under a sun: a linear ramp); `toy_narrow_beam` and `toy_identity_10` (a spot beam narrower than a patch laid across a patch seam, and the same beam through ten empty cells: the flux I 2 pi (1 - cos alpha), the centroid on the axis and the mean squared distance d^2 (1 - cos alpha) / cos alpha, unchanged by the identity interfaces); `toy_corner_layers` (a floor, a wall and a layer behind it: the floor's first-bounce radiance rho_F L_B F(s), F the view factor of the finite wall, with no colour of the layer, and an upper end first / (1 - rho_B rho_F / 4) for all the bounces); `toy_two_sheets` and `toy_two_sheets_mirror` (two partly covered sheets, plain black Lambert surfaces that only cover, before a lamp: the direct coefficient (1 - .25)(1 - .5) = .375, exactly what the picture holds; and in the mirror scene the irradiance at P by a lamp on the floor through a mirror and the sheets twice, plus the floor -> mirror -> floor trips, as a series closed by quadrature with the sheets' exact crossings: the first term 0.0025188, all trips 0.0026643); `toy_occluders_none|slits|overlap|small_lamp` (an area lamp over a floor under plates: the irradiance fraction at three named floor points, the lamp's lit part (its area less the union of the plates' intervals projected on the lamp's plane) weighted by h^2 / (h^2 + d^2)^2 over the whole lamp's, by a written quadrature, with the area fraction beside it); `toy_fog_slab` and `toy_fog_sheet` (a fog path with a closed clear glass slab, exp(-sigma (D - L)), or a thin sheet, exp(-sigma D)); `toy_black_channel` (a wall of base colour (0, x, x) beside an emitting black patch: the red channel is exactly 0, the patch exactly its emission). Every toy scene also MEASURES its expected lines in the picture the read wrote (`toy_measured`): a radiance at a named point is the mean of the pixels lying wholly on the measured face (a pixel whose footprint reaches outside the face sees something else), each weighted by the share of its footprint inside a small window of the point, and a pixel wider than the window is no measure of the point (the line is n/a, with the footprint and the window in its note), a flux, a centroid and a mean squared distance on a lit face are sums over the pixels that see the face of E = pi L / rho times the area each covers (the camera's geometry and a known plane: no ray is traced), and `read_scene` and `read_bench` print `measured NAME = value  expected value  relative difference` and a last line `toy NAME: worst relative difference X at LINE`: numbers only, no threshold; a band (the corner's first bounce and all bounces) is judged by whether the measured value lies between its ends. The camera of `look_at` looking exactly along the world's y axis (the cross product with +y is exactly zero) takes -z (looking down) or +z (looking up) as the second reference, so that its right is +x. The frame keys `handon=none|bound|point` and `deposit=footprint|hit|weights` (the exits' hand-on weight; how the formula kind spreads a line's light over the patches) are in the programs' key table, and every stage of the programs prints one flushed line when it begins, with the seconds since the program started.

## 11. Sharp events (the stage after the diffuse chain)

Formulation 6.4: a vertex is **sharp** when its response is a finite set of branches (free
passage, a mirror, a smooth dielectric) and **smoothing** otherwise (a diffuse surface). Free
passage is the first sharp event and the chain above already treats it by the rules below;
this stage adds the sharp surfaces. The first kind is the **mirror**: one branch, the
reflected direction, weight `k` in [0, 1) per channel.

**One principle.** Light that has met no smoothing event since its source (class 0, the sharp
carrier) is carried by lines, never by bins; the field carries only light that has met one.
Everything below is that sentence applied at each stage.

- **The mark.** A line carries its weight and a mark: the number of smoothing events so far
  and the number of sharp surface events since the last smoothing event (free passage does
  not count: next-event estimation sees through it).
- **A cell's ray form.** The contract's question is unchanged: a line enters, starts or leaves
  a surface, and the cell answers exit, surface or absorbed. A sharp surface inside the cell is
  the cell's own matter: the cell follows the branch itself, multiplies the weight, counts the
  sharp event, and goes on, so that the "surface" it answers is always a SMOOTHING vertex. The
  answer carries the weight and the count of sharp events passed. Nothing outside `frontend/`
  learns what a mirror is.
- **Emission met by a line** is counted when the line has met no smoothing event yet, or has
  passed at least one sharp surface since its last smoothing event; otherwise it was already
  counted by the next-event estimate of that smoothing event (the classical rule).
- **The control** is path tracing with that rule: at a mirror the path continues with weight
  `k` and draws no emitter point.
- **A cell's field form.** `F0` holds the exits that met no smoothing event inside the cell,
  free passage and mirror branches alike (the cell's sharp part in bins: it carries only light
  that is already smooth); `F1` the exits after at least one smoothing event.
- **The lamp end.** A source's lines are walked through free passage and through sharp
  surfaces to their first SMOOTHING event, and on through that cell to its out-entry: a
  caustic's light enters the field there. No change of form.
- **The read, camera end** (CAM): the camera's line follows sharp branches with its weight to
  the first smoothing vertex and reads there; a chain that ends on an emitter adds its
  weight times the emitted radiance.
- **The read, the gather.** A gather line that passes a sharp surface has light on it that no
  one else reads: the unreflected light of a lamp arriving through the mirror (the caustic
  seen at `p`). So after a sharp surface the line is followed as a line to its first
  smoothing event, emitter or the sink, and adds the emitted radiance (or `L_env`) it finds,
  with its weight; where it crosses a face and the rule of section 7 lets it read, it also adds the
  field there, once. Before any sharp surface the rule of section 7 stands (the lamps'
  straight light is `E_dir`'s).
- **Identities.** Traced = control path by path, mirrors in the scene. The mirror furnace:
  every surface, diffuse or mirror, emits `Le` and returns the share `rho`: by the walk's own
  form every pixel is `Le (1 - rho^N) / (1 - rho)` to rounding. A mirror flush in a wall: the
  picture seen in it equals, in the control, the picture of the reflected room through the
  reflected camera times `k` (within noise). The lamp end against particles within the noise
  (particles follow the branches). The ledger. The read's walk on the traced estimator's
  numbers equals it.
- **Cases settled with the ray half (on main).** A mirror lying in a face shared by two
  cells belongs to the cell its front looks out of (the ownership rule, unchanged); its back,
  if it is one-sided, absorbs, as any surface's back does. A chain of sharp events is cut at
  its `(N+1)`-th, `N` the walk's cut for the largest weight in the scene, mirrors' `k`
  included: the weight lost is at most `k^N <= 1e-9`; the cut holds across cells (the counts
  of the passages a line composes add). A mirror that emits emits as a diffuse emitter does,
  but no next-event estimate draws it (a shadow ray cannot pass a sharp surface): its light
  is counted where a line meets it, and the cells' emitter lists hold smoothing emitters
  only. The mirror furnace holds every pixel in `[Le (1 - rho^N) / (1 - rho), Le / (1 -
  rho)]`: a path may pass more than `N` events in all (smoothing and sharp are cut apart),
  so the series' own value is a bound, not an equality.
- **Scenes.** A mirror lying in a wall's face; a mirror box standing on the floor; a tilted
  mirror that throws the lamp's light onto the floor (a caustic with a hard outline, seen
  directly and in a second mirror).

Not in this stage: a smooth dielectric (two branches: the same rules, the branch drawn by its
Fresnel share), and a lobe that is neither a finite set of branches nor wider than a
direction square (rough reflection): the formulation names it a gap of the representation,
and it gets its own stage.

## 12. What is not here yet

The sections above are built; what is left is by reason, each a refusal by name where it is met:

- A two-sided surface in a face's plane is built (section 2: two one-sided surfaces, each owned by
  the cell its side looks out of), and a two-sided emitter emits, connects and is counted from both
  sides. A surface that lies in a face is one-sided in the cell that owns it.
- Rough and mirror surfaces, glass, frosted glass, media, textures, opacity, the clear coat, shading
  normals and normal maps are built (section 13), and an environment that varies with direction is
  the sky (1.3). Not built: a transmission factor other than 1 (a transmitting surface is the smooth
  or the frosted dielectric, of metallic 0), a clear coat over a mirror or a dielectric (13.6), a
  medium that emits in the formula kind (5.5; the line-built kind has it), the earlier cell kind
  (`TriangleCell`: Lambert and mirror surfaces only, kept beside the unified kind as the contract's
  first form).
- The cut of a chain of events inside a glass body has no weight to derive it from: a reflection
  beyond the critical angle carries 1. A line trapped in glass ends by a named work budget and its
  weight is booked as unresolved (13.2); a cell's proof that a closed class cannot reach its exit,
  or a periodic sum over it, is not built.
- A cutting of found scenes is not part of the algorithm (1.2): a scene comes with its regions.
- Stored sides inside a cell and their look-up, instances sharing one operator beyond what the
  builder's cache shares by the equal numbers of the cell in its own frame: each would enter as one
  cell kind or one module behind the contract, with its own identity.

## 13. The ray end's materials

### A homogeneous medium (fog)

Formulation 6.4: unscattered passage through a medium is a sharp branch, a scattering in it
a smoothing vertex. Here the medium is written for the ray end only, the path tracer (the
control) and the particles that share its walk: they are what the cell side of a medium is
later held against. The cell side is not built yet (a scene with a medium is refused by
`make_cells`: "the cell side of a medium is not built yet"), and so is the field side. The
medium's law is a module of its own (`material/medium.hpp`), pure functions of the
medium's numbers that the path tracer and any later cell kind ask.

- **What it is.** A medium fills one region of the scene (a region holds at most one). Its
  parameters, as the scene kit's documents give them: the **extinction** `sigma` (per unit
  length, one number for the three channels, so a free flight is one distance), the
  **albedo** `alpha`, a channel in `[0, 1)` (the share of a collision that scatters), and a
  **phase function of one parameter**. The documents do not name the law: it is taken to be
  the Henyey-Greenstein law of mean cosine `g` in `(-1, 1)`,
  `p(cos) = (1 - g^2) / (4 pi (1 + g^2 - 2 g cos)^(3/2))`, `cos` between the direction the
  line arrived along and the one it leaves along (it integrates to 1 over the sphere and
  its mean cosine is `g`). One more number, `Le`, a radiance a collision adds: the medium
  emits `sigma Le` per unit length, the emission rule below. `sigma` is content, not a
  parameter of the algorithm: a scene scaled by `s` has its extinctions divided by `s` (rule
  0.2 holds). A surface inside a medium's region is walked as always: the path tracer needs
  no ownership.
- **The free flight.** A line carries the optical depth `tau` it may still travel before it
  scatters, drawn once for the line as `tau = -ln(1 - u)`, `u` keyed by (the path, the
  event, the purpose `flight`); its density is `exp(-tau)`, and in length `sigma exp(-sigma
  t)`. A medium crossed over a length `l` consumes `sigma l` of it; when `tau < sigma l` the
  line scatters at the distance `tau / sigma` from where it entered the medium's region (or
  started in it). The rest goes on to the next medium in order, past surfaces met and
  sharp branches: by the exponential law's lack of memory this is the free-flight law along
  the whole piecewise line. A line given no depth (a shadow line, the formulation's
  `transmit`) never scatters: each medium it crosses multiplies the weight of its passage by
  `exp(-sigma l)`. Unscattered passage is not a sharp event of the mark (next-event
  estimation sees through it with that weight), so the emission rule of section 11 is
  unchanged.
- **A scattering** is a smoothing event at a point inside the region where the flight ends;
  it has no normal and keeps the direction the line arrived along. Its weight (`rho`) is
  `alpha`: the new direction is drawn from `p` itself, about the arrival direction
  (`cos = (c + g (c^2 + 3) / 2 + g^2 c + g^3 (c^2 - 1) / 2) / (1 + g c)^2`, `c = 2 u - 1`, the
  classical inversion written without the division by `g`, so `g = 0` is the uniform sphere
  with no branch; the turn about the arrival direction is `2 pi` times a second number), so
  `f / density = alpha`. `1 - alpha` of the flux is absorbed in the medium. The walk's cut
  counts a scattering as an event, and the walk's largest albedo includes a medium's
  albedo when its extinction is above 0 (a medium that cannot scatter returns no event).
- **The event's law toward a direction** (what next-event estimation asks): `pi` times the
  density with which the event draws that direction, a Lambert side's cosine (not positive
  behind it), `pi p(cos)` for a scattering; the event returns `rho` times this over `pi`
  toward that direction.
- **The direct light at a scattering.** The same estimate as at a surface: a point uniform
  in the solid angle of an emitter chosen by area; its value is `alpha p(cos) (omega / P) Le
  T`, `T` the weight of the shadow line (the product of the transmittances of every medium
  it crosses from the point to the emitter, the scattering's own region included). At a
  surface event the same `T` multiplies the estimate (1 where the line crosses no medium).
- **The emission rule.** The medium's collision emits `Le` (a flight of density `sigma exp(-
  sigma t)` times `Le` is the emission `sigma Le` per unit length with its attenuation). No
  next-event estimate draws a medium, so it is counted wherever a line meets a collision,
  as a sharp surface's emission is (the emission rule of section 11 for surfaces is
  unchanged).
- **The particles** draw a flight for each segment, keyed by the particle and the event; at
  a scattering the flux takes `alpha` and `1 - alpha` of it is booked as absorbed in the
  medium's region (its crossings are the faces it passes). A particle's walk is the
  control's. Particles from an emitting medium are not built (refused).
- **Identities.** (a) The law (`check_medium_law`): the phase function integrates to 1 and
  has mean cosine `g` by quadrature; the sampler's binned shares equal the integral of its
  density, its mean cosine is `g`, a drawn direction is a unit vector at the cosine drawn
  with a uniform turn; the free-flight sampler's mean is `1 / sigma`, its share beyond `l`
  is `exp(-sigma l)`, its binned shares are the density's integrals. (b) A medium of zero
  extinction: every picture is the same to the bit as the scene's without the medium. (c)
  The medium furnace: every surface and the medium return the share `rho` and emit `Le`; by
  the walk's own form every pixel is `Le (1 - rho^N) / (1 - rho)` to rounding, the camera
  outside the medium and inside it, and the furnace with the medium's albedo changed is
  not that value. (d) The particles' ledger: emitted = absorbed in surfaces + absorbed in
  the medium + sink + cut, and every region's net flux out is its emission less its
  absorption. (e) Next-event estimation and the walk's own form agree within their noise
  on a scene with fog (this holds `sample` against `response` and the free flight against
  the transmittance).
- **Scene.** `fog`: scene 1's room and a block of fog standing on the floor under the
  lamp, its own region (`sigma` 1.2, `alpha` 0.8, `g` 0.3), seen from the room's camera.

#### The medium as a kind of cell of the front end

The medium kind (`frontend/medium/`) holds a convex region filled with the medium of the
paragraphs above and has one method that makes its unified cell (5.1). It takes the law from
`material/medium.hpp` (the flight, the transmittance, the phase function and its sampler, the
half-power solid angle of its lobe) and writes no formula of the law itself.

- **Geometry.** The region's faces with their own axes, polygons and position grid (a count
  `n` along the longest edge), the cell's `K`; nothing is blocked (the medium is no opaque
  content). The cell's own frame has the region's centre as origin and the world's axes.
- **The ray part.** A line that enters through a face, starts inside, or leaves an event of
  the cell flies the distance the law draws for its own key, its start and its direction
  (the exponential law again for every answer: by its lack of memory the draws of the
  cells and answers a line passes are the free flight of the whole line). If the flight
  ends before the region's face the answer is an EVENT at that point: no row (the medium is
  a rays-only cell), the handle holds the point and the direction the line arrived along
  (the point in three words, the direction as the octahedral map of the sphere in the
  fourth, each coordinate a signed 32-bit number: a unit vector's error is below `1e-9`),
  and the value `Le` times the line's weight where the medium emits; otherwise it is a
  PASS with the weight of the line (the chance of that is the transmittance, which is why
  the pass carries no factor). `kernel` toward a direction or a point is `alpha p(cos)` with
  the density `p(cos)` (the law's own, per steradian) and the segment that leaves the cell;
  `transmit` of a whole segment is the law's transmittance over the length of the part that
  lies in the region (the planes of its faces clip the segment, however far outside it
  starts or ends).
- **Which line is the line of the cell's row.** The formulation (6.4) calls a lobe sharp when its
  half-power solid angle is below a direction bin, `2 pi / K^2` for a cell of `K x K`
  squares; the half-power solid angle of the Henyey-Greenstein lobe, from the law, is
  `2 pi (1 - c)` with `c` the cosine at which `p` falls to half its peak (`4 pi` while it
  never does: `|g|` below 0.119). A lobe wider than a square (the isotropic phase function,
  `g = 0.3` at `K = 4`: 3.0 against 0.39) is smooth and an event has `n = 0` lines: the
  line of the cell's row (`i = 0`) is the phase function drawn about the arrival direction, with
  weight `alpha` and density `p`, and the kernel is given: what the connection stands for is
  that line, so its emission is counted by the connection and not again by the line. A
  lobe narrower than a square (`g = 0.9` at `K = 4`: 0.02; `g = -0.9`, a backward lobe, the
  same) is a sharp event: the whole phase function is one ray line (`n = 1`, `i = 0`, the
  same draw, weight `alpha`, density `p`), the line of the cell's row (`i = 1`) carries nothing,
  and no kernel is given (a connection would count again what the ray line meets). The
  rule is the formulation's and sits in the cell: the back end sees only `lines` and a
  kernel present or absent. A sharp lobe puts all scattered light into the KEPT block (the
  lobe keeps its direction through the cell), a smooth one only the unscattered passage;
  what scattered goes to the MIXED block.
- **The field part** is the framework's builder on the ray part: the cell declares that it
  gives the rays only, with `costs.max_event_lines` 1 for a sharp lobe and 0 for a smooth one.
- **Emission.** Where the medium emits (`Le` above 0) the value at an event is its emission
  and the cell has no source: the light the medium emits is met by lines (a collision),
  never put into the field and never drawn by a connection. A volume emitter in the source
  (lines starting at points of the volume, a lattice over three numbers, and a source
  `toward` in a volume measure) is not built.
- **Cases settled.** The draw of a flight is keyed by the line's key and its own start and
  direction, so that lines that carry one key (the probes of `legal()`) still draw their
  own flights. A line that starts on a face of the region and a line that leaves an event
  are the same question. The handle's direction is quantised (above); the point is exact.
- **Medium-cell comparisons** (the law is checked separately by `check_medium_law`): `legal()` on a thin, a default
  and a thick medium (optical depth 0.2, 1.8, 5 across the box), an isotropic one, a
  forward- and a backward-peaked one and a box with a corner cut off; the share of lines
  that pass is `exp(-sigma chord)` by the region's own planes; `transmit` of whole
  segments against a count of points inside; the cosines the event draws, binned, against
  the integral of the kernel's density (the law's density for a sharp lobe); the field
  part of the builder, 12 builds apart, against light particles walked analog in the
  region (the share leaving through each face, apart for what never scattered and what
  scattered: the standard error of a block is the spread of the builds, measured and not
  computed from the lines' number) and the KEPT block against the closed
  form, the mean of `exp(-sigma chord)` where the exit is that face; the emission a line
  meets against its closed form. Through the room (`apps/frontend/medium/fog_kind.cpp`): the rays-only picture against the path tracer's;
  and the pictures of the whole back end (the frame, then the read) at `e = 0` and `0.02`
  against the rays-only picture of the same cells, by blocks, for the default, the
  forward-peaked (`g = 0.9`) and the backward-peaked (`g = -0.9`) medium: a sharp lobe
  goes through the read as every other kind does (its ray lines go on as camera lines, one
  chain a line); at `e = inf` the forward- and backward-peaked pictures are within the
  noise, and the default medium's bare field has the bins' own deviation, which falls with
  the cells' bins (`n 3, K 2` to `n 6, K 4`).

### The surface model (a material's law)

The ray end (the control, the particles and the scenes with their reference pictures) holds
every material the goal names before the cells and the field hold it: without a reference
nothing can be judged. A material enters in three steps. Its LAW is a set of pure functions
of the material, the side met and two directions (`material/`: evaluate, draw with its
weight, the density; it depends on no cell, no scene and no tracer). The control (a path
tracer over one list of triangles) takes it from there, with the direct light by both its
forms combined as stated below, and the particles follow the same walk. Its scenes have
reference pictures made by the control. The cell side of a material comes later, behind the
unified cell of section 5, as another piece: until then a cell made from a scene that holds
the material refuses it, in words ("the cell side of this material is not built yet").

### 13.1 Rough surfaces (the metallic-roughness surface)

**The material.** `gltf` set: base colour `c` (in [0, 1) a channel), `metallic` `m` and
`roughness` `r` in [0, 1]. It does not emit (refused at load: an emitter is a Lambert
emitter). `alpha = max(r^2, alpha_min)`, `alpha_min` a truncation (1e-4): a lobe narrower
than that is drawn at `alpha_min`, a mirror is the sharp law of section 11.

**Its kind of event.** A lobe is not a finite set of branches, however narrow: the event is
SMOOTHING in the rule of section 11 (it resets the count of sharp events; emission met after
it is counted by its own next-event estimate).

**The law.** `n` the normal of the side met, `wo` toward the viewer, `wi` toward the light,
both above that side, `mu_o = n.wo`, `mu_i = n.wi`, `h = normalize(wo + wi)`, `x = wo.h`:

- `D(h) = alpha^2 / (pi ((n.h)^2 (alpha^2 - 1) + 1)^2)` (GGX) and `V = 1 / (2 (mu_i
  sqrt(mu_o^2 (1 - alpha^2) + alpha^2) + mu_o sqrt(mu_i^2 (1 - alpha^2) + alpha^2)))`
  (Smith's height-correlated visibility, `G2 / (4 mu_o mu_i)`, with `G2 = 1 / (1 + L_o +
  L_i)`, `L` Smith's Lambda, and `G1 = 1 / (1 + L)`); the denominator of `D` is EVALUATED as
  `q = alpha^2 (n.h)^2 + s^2` with `s^2` the squared length of the part of `h` perpendicular
  to `n` (`h - (n.h) n`, taken from the vector), the same number as `(n.h)^2 (alpha^2 - 1) + 1`
  in exact arithmetic, never as `1 - (n.h)^2`: for a lobe narrower than the type's step of
  `1 - c^2` (`alpha` below about 0.01 in single precision) that difference cancels and the
  density that is evaluated is no longer the law that the visible-normal draw samples. Every
  place that evaluates `D` (the metallic-roughness law, the clear coat's lobe, the frosted
  dielectric's reflection and transmission) is the one function `ggx::ggx_d(n, h, alpha^2)`;
- the Fresnel terms of Schlick, `F_m(x) = c + (1 - c)(1 - x)^5` (the metal lobe) and `F_d(x) =
  0.04 + 0.96 (1 - x)^5` (the dielectric layer over the base: index 1.5, the index enters with
  the smooth dielectric, 13.2);
- `f = D V (m F_m(x) + (1 - m) F_d(x))`, the single-scattering reflections;
- `+ K (m F_ms,m + (1 - m) F_ms,d)`, their multiple scattering (Kulla and Conty 2017), `K =
  (1 - A1(mu_o)) (1 - A1(mu_i)) / (pi (1 - A1_avg))`, `F_ms = F_avg^2 A1_avg / (1 - F_avg (1 -
  A1_avg))`, `F_avg = F0 + (1 - F0) / 21` (`F0 = c` of the metal, 0.04 of the dielectric);
- `+ (1 - m) c (1 - E(mu_o)) (1 - E(mu_i)) / (pi (1 - E_avg))`, the diffuse base under the
  dielectric layer: it takes what the layer leaves. `E(mu) = 0.04 (A1 - A5) + A5 + F_ms,d (1 -
  A1)` is the layer's directional albedo at `mu` (multiple scattering included), `E_avg` the
  same formed of the means below.

`A1(mu, r)` is the albedo of the single-scattering GGX lobe for `F = 1`, `integral D V mu_i
dwi = E[G2 / G1]` over the normals visible from `wo` (0 where the reflection falls below the
side), and `A5` the same weighted by `(1 - x)^5`; `A_avg` is the cosine-weighted mean `2
integral A mu d mu`. They are TABLES made once, at the first use: nodes `mu = (i / 47)^2`,
`r = (j / 47)^2` (48 x 48, dense where the lobes change fastest), each by a midpoint grid of
96 x 96 points of the square taken through the visible-normal map (Heitz 2018) to a
reflection; read bilinearly in the node coordinates `47 sqrt(mu)`, `47 sqrt(r)`; the means
are integrals of the interpolation in `mu` (exact: a piecewise linear function times `mu`)
and linear in `r`. A node at `mu = 0` has `G2 / G1 = 1`. Where `1 - A1_avg` or `1 - E_avg`
is 0 the term it divides is 0 (a lobe that loses nothing has nothing to restore).

**Why this law and not the appendix's literal mix.** The glTF appendix weights the diffuse
term by `1 - F(wo.h)` per direction; at a grazing view of a narrow lobe the reflection takes
`F(mu_o)` of the light near the mirror direction and the diffuse term, evaluated at its own
half vector, is not reduced by it: the literal mix returns 1.31 in a channel (plastic,
roughness 0.15, `mu_o` 0.1, brute-force quadrature of its own `f`), energy from nowhere.
The law above is the coupling that cannot: it is reciprocal (`K`, the coupling and the
reflections are symmetric in `wo, wi`) and passive, because its albedo is
`m [E_ss,m + F_ms,m (1 - A1)] + (1 - m) [E + c (1 - E)]` with `E_ss,m <= A1`, `F_ms <= 1`
and `E <= 1`, hence at most 1 in every channel. What survives the tables is their error:
the specular term is exact and `E` is the tables' quadrature and interpolation; the check
bounds the albedo's excess above 1 and the closed form's distance to the brute-force
quadrature by one named threshold (`check_rough_tables`, 2e-3 absolute), and measures them
(no albedo of the grid is above 1: the largest is 0.996; the closed form is within 1.5e-3 of
the quadrature).

**The law prepared.** What the law reads of the material and of the viewer alone (the layers' constants, the viewer's albedos
A1 and A5 at `mu_o`, the dielectric layer's `E` there and at the means, the multiple scattering's and the diffuse base's
factors of the viewer, the techniques' shares at `mu_o`, `G1(mu_o)`, the scatter normaliser) is made ONCE for an event
(`rough_prepare(material, side, wo)`: `RoughPrepared`) and read by `rough_response`, `rough_sample` and `rough_density_bound`
for every direction of that event; the plain signatures prepare and call the same overload (one implementation), and every
value is the one the formulas give, with the same operations in the same order and in the same precision: bit for bit. The
form lives with its event: nothing is kept across events.

**Drawing a direction.** Three techniques, one for each term of the law, each drawing by a density
proportional to its term:

- the reflections: the GGX normals visible from `wo`, reflected (density `p_s = G1(mu_o) D(h) /
  (4 mu_o)`); the term over `p_s` is `F G2 / G1`, at most 1 in a channel;
- the multiple scattering: its shape in `wi` is `(1 - A1(mu_i)) mu_i` (the rest of `K` and `F_ms`
  are constants of `wo`), so its density is `p_m = (1 - A1(mu_i)) mu_i / (pi N)`, `N = 2 integral (1
  - A1) mu d mu` through the table's own interpolation; the term over `p_m` is the constant
  `(1 - A1(mu_o)) F_ms N / (1 - A1_avg)`. It is drawn by inversion, exactly, not by a fit: in `s =
  sqrt(mu)` the tables are linear (read bilinearly in `47 sqrt(mu)`), the density in `s` is `4 (1 -
  A1) s^3` and its cumulative over an interval between two nodes is a quintic polynomial; the
  tables carry the cumulative at every node (a 48 x 48 array made with them, blended in roughness as
  `A1` is), the interval is found by bisection over the 48 nodes and the position in it by Newton
  steps held in the interval's bracket, then `mu = s^2`; the azimuth is uniform. `N` over `1 -
  A1_avg` is within 6e-3 of 1 over roughness 0.05 to 1 (the mean of `K` is the integral of the
  interpolation as linear in `mu`, a little different from the one the tables are read by: the
  response keeps it, the draw uses its own `N`, and the draw's weight carries the ratio);
- the diffuse base: the cosine (`mu_i / pi`); the term over it is `c (1 - E(mu_o))(1 - E(mu_i)) /
  (1 - E_avg)`, at most `c (1 - E(mu_o)) / (1 - E_avg)` in a channel.

The shares `P_s, P_m, P_d` are the albedos of the three terms at `mu_o` (the channel means:
`m (c (A1 - A5) + A5) + (1 - m)(0.04 (A1 - A5) + A5)`; `(1 - A1)(m F_ms,m + (1 - m) F_ms,d)`; `(1 -
m) c (1 - E)`) over their sum (`P_s = 1` when all are 0; `P_m = 0` where `A1_avg = 1`, which has no
multiple-scattering term). The density is the mixture's, `p = P_s p_s + P_m p_m + P_d mu_i / pi`,
the weight `f mu_i / p`, 0 where the draw falls below the side. One keyed number decides the
technique (purpose `LOBE`), the two of the direction are the technique's (the inversion takes the
first), the two of a Lambert surface are unchanged.

*The weight is bounded.* Each term is at most `B_t p_t` (the three bounds above: `B_s = 1`, `B_m =
(1 - A1(mu_o)) F_ms N / (1 - A1_avg)`, `B_d = c (1 - E(mu_o)) / (1 - E_avg)`, the largest channel),
so `f mu_i / p <= sum B_t p_t / sum P_t p_t <= max_t B_t / P_t` (a mediant), a number of `mu_o` and
the material, `rough_weight_bound`. A term with share 0 has no `f` (its albedo is the share). The
bound is tight where one technique carries nearly all (a metal: about 1 / albedo-share, near 1);
it is large where a technique carries little and its term is not constant (a plastic at normal
incidence: `1 / P_s`, 25 and more, the reflections' Fresnel factor reaching 1 only at `wo . h`
near 0, which a draw seldom meets: measured 1.1). Measured (check `rough_law`, 2^18 draws a case after, 2^21 before,
largest weight over the mean weight, before this draw: the multiple scattering drawn by the cosine;
after: its own density), grey metal 0.9, metallic 1:

| roughness | cos_o 0.05 | cos_o 0.2 | cos_o 0.5 | cos_o 1 |
| --- | --- | --- | --- | --- |
| 0.05 | 189 / 1.00 | 36 / 1.02 | 2.7 / 1.01 | 1.00 / 1.00 |
| 0.10 | 120 / 1.02 | 22 / 1.01 | 6.7 / 1.01 | 1.00 / 1.00 |
| 0.15 | 35 / 1.07 | 19 / 1.01 | 4.1 / 1.01 | 1.00 / 1.00 |
| 0.20 | 12 / 1.10 | 9.9 / 1.02 | 5.0 / 1.01 | 1.00 / 1.00 |
| 0.25 | 4.3 / 1.10 | 5.0 / 1.04 | 3.3 / 1.01 | 1.13 / 1.00 |
| 0.50 | 1.1 / 1.06 | 1.2 / 1.15 | 1.2 / 1.15 | 1.08 / 1.09 |

and the largest weight over its bound is below 1 in every case of the check (4 materials, 7
roughnesses 0.05 to 1, 4 cosines; largest 0.998). What does not move: `f` (the response is the same
code: reciprocity 5.5e-15, the albedo grid's closed form against the quadrature 1.46e-3, as before)
and the density's integral (the check of the sampler against its density, below).

**The direct light at such an event: both forms, combined.** Next-event estimation draws
a point uniform in the solid angle its emitter subtends (section 7), density `p_l = P(emitter)
/ Omega`; the walk draws `wi` by the mixture, density `p`. A narrow lobe under a wide lamp is
estimated well by the walk, a wide lobe under a small lamp by next-event estimation; the two
are combined by multiple importance sampling with the power heuristic (Veach 1997): the
emitter point of next-event estimation adds `f mu_i Le / p_l` times `w_l = p_l^2 / (p_l^2 +
p^2)`, `p` the mixture's density at that direction; the emitter met by the walk's own next
line with no sharp surface between adds its weight times `Le` times `w_b = p^2 / (p_l^2 +
p^2)`, `p_l` that emitter's density seen from the event (the triangle's share of the emitters'
area over its solid angle there). `w_l + w_b = 1` for every direction both can draw, so the sum
equals each alone in expectation: next-event estimation alone (`w_l = 1`, the walk's hit not
counted) and the walk's own form (every emission met counted, no point drawn). A path cut after
`N` events still follows the line leaving its last event for that hit, so that the combined form
holds the same classes as next-event estimation alone. A Lambert event keeps next-event
estimation alone (nothing moves where there is no rough surface); an emitter met after a sharp
surface counts whole, as before.

**The control and the particles.** The control draws and weighs by the law and combines the
direct light as above; the walk's cut takes the largest albedo of the law (its closed form's
largest over a grid of cosines) as a Lambert surface's `rho_max`; the cut that follows is the
one of section 7 ("The walk's cut"). A light particle follows the same walk: at a rough event the direction is drawn by the mixture with the arriving direction
as `wo` (the law is reciprocal) and the flux is multiplied by the weight; the light tracer of
the caustic's truth connects a particle at such an event to the pinhole with the law's `f`
for (toward the eye, toward where the particle came from).

**Identities (law check `rough_law`; property program `rough_control`).**
- the law: reciprocity to rounding; the albedo at most 1 in every channel over a grid of
  roughness (0.05 to 1), metallic (0, 0.5, 1), a bright and a coloured base and `mu_o` (0.05
  to 1), by brute-force quadrature where its grid resolves the lobe and by the sampler's draws
  everywhere, the draws' albedo equal to the quadrature's within 4 standard errors; the
  sampler's draws follow the density they report (two moments, a histogram of nine polar by
  eight azimuthal cells, the integral of the density against the share of draws that fall below
  the surface); the literal mix's excess is printed as a row;
- the control: a ball of a rough material in a room whose every surface emits 1 and reflects
  nothing shows `A(wo)` at each pixel (the quadrature's, at the facet) by each of the three
  forms of the direct light; on two scenes with lamps from large to small and lobes from wide
  to narrow the three forms agree within their standard errors on the light of the paths of at
  most three events before the emitter.

**Scenes.** A row of balls by roughness, metal and plastic, in a room (a wide ceiling lamp and a
small bright one); the glossy case of the fault page: a gold ball (metal, roughness 0.2) under a
ceiling lamp, its highlight, beside a mirror ball and a diffuse ball.

### 13.2 The smooth dielectric (glass)

**The material.** `gltf` set with `transmission` 1, `roughness` 0 and `metallic` 0: base colour
`c` in [0, 1), `ior` `n` (glTF's default 1.5), and a volume `attenuation` `sigma` (per unit
length a channel, `-ln(c_att) / d` of the volume extension, 0 for none). It does not emit. Its
surface is a closed mesh with outward normals: the front side is the outside (index 1), the
back side the inside (index `n`); a transmitting surface of any other kind (transmission below
1, a rough one, an open sheet) is refused by the control in words until it is built
(13.3 for the rough one).

**Its kind of event.** SHARP in the rule of section 11: a finite set of branches. A line that
meets it follows ONE branch, drawn (below), counts one sharp event, and goes on to the next
event of its line; the chain is cut at its `(N + 1)`-th sharp event as section 11 says, `N`
for the largest weight a branch carries (the crossing colour `sqrt(c)`, for the glass: a chain
of reflections carries 1 and ends by the probability of the reflection, which falls with every
internal reflection except beyond the critical angle, where it is 1 and the chain is the cut's).

**The law.** For a line arriving along `d` at a side of normal `n` (facing the line) with the
indices `n_i` (the side it comes from) and `n_t`: `eta = n_t / n_i`, `cos_i = -d.n`,
`sin_t^2 = (1 - cos_i^2) / eta^2`. Beyond the critical angle (`sin_t^2 > 1`) the whole is
reflected, `F = 1`. Else `cos_t = sqrt(1 - sin_t^2)` and the exact unpolarised Fresnel term is
`F = (r_s^2 + r_p^2) / 2`, `r_s = (n_i cos_i - n_t cos_t) / (n_i cos_i + n_t cos_t)`, `r_p =
(n_t cos_i - n_i cos_t) / (n_t cos_i + n_i cos_t)`. The reflected direction is `d - 2 (d.n) n`,
the refracted `d / eta + (cos_i / eta - cos_t) n` (Snell's law). `F` is reciprocal in the sense
that the term of the refracted line seen from the other side is the same: `F(cos_t, 1 / eta) =
F(cos_i, eta)`, and `F + T = 1` with `T` the transmitted share by the flux of the amplitude
coefficients (`T_s = n_t cos_t t_s^2 / (n_i cos_i)`, likewise `T_p`).

**The branches.** A reflection is drawn with probability `F` and carries 1 (a reflection is
untinted); a refraction with probability `1 - F` and carries `sqrt(c)` (the base colour's
square root at each crossing of a body: a body takes `c` once, in and out) times the factor
of radiance across a refraction, `(n_i / n_t)^2` for a line that carries radiance toward the
camera (the radiance divided by the square of the index is the invariant: a line that enters
and leaves a body has taken 1). One keyed number draws the branch (purpose `BRANCH`); a passage
that meets several glass surfaces draws the next numbers from the first by the same hash.
A light particle follows the same branches with the flux form, which has no factor of the
index.

**Inside.** A line that has entered a body is inside it until it leaves by a refraction;
over each of its segments inside it takes the Beer-Lambert factor `exp(-sigma l)` of the
body's volume (a glass reflected from inside stays inside). In the cells the same factor is taken
over the WHOLE path inside the body, cell after cell: a line inside the body (it entered by a face
at a point of the body's cross-section there, or left a transmitting surface toward its inside)
takes `exp(-sigma l)` for its path `l` in the cell when it passes out by a face, and the surface
it meets takes it for the path since it entered or started in that cell.

**The direct light.** A shadow ray does not pass a sharp surface (section 11): the light that a
glass body carries to a smoothing event is found by the line that leaves that event and passes
the glass to the emitter, and counts whole (an emitter met after a sharp surface counts
whole): the bright spot below a glass ball under a lamp is such a caustic, noisy by its
nature. The truth of the family `L S+ D` (the light tracer of the caustic) follows the same
branches.

**The budget of a trapped line.** Total internal reflection carries weight exactly 1, so no
albedo bound ends a line trapped between the flat faces of a body, and none is invented: no
absorption is added to make it converge. The chain inside a body ends after a work budget, the
numerics' `glass_chain_budget` (a number of consecutive events of a transmitting body's surfaces in
one cell; a work budget, not a physical bound): the cell answers ENDED with `Answer::unresolved`, the
weight the line still carries. A stage books it in its own ledger entry `unresolved` (flux: not
absorbed, not cut, not lost) and counts the lines ended so; the reads count them too. A picture
or a table that has unresolved lines says how many, and the flux they hold bounds what they could
add.

**Cases settled.** (1) A body whose faces are flat traps the line that enters it near the
silhouette (it meets the faces inside past the critical angle, again and again): a smooth ball
never does; such a ball's judged pixels are those met at a cosine of 0.5 or more, and shading
normals (13.4) remove the trapping. (2) A smooth dielectric on a surface in the
plane of one of its faces: in the control a line that leaves the face goes on to meet the surfaces
of that plane that face the other way and hold the point (section 2), so the light that leaves a slab's
bottom face meets the floor beneath it and the light the floor scatters up meets the slab; the cells' side does not hold it (a cell skips the plane), and a scene for the
cells keeps the two apart (a ball touches its floor in a point only). (3) The cell side of the glass is not built: a
scene that holds it is refused by the cells, and the caustic's light tracer follows the pinhole's
lines by the control. (4) The particles' ledger books the flux cut at the walk's cut in the
region where it stands (a line trapped in a flat-faced body), so that a region's flux out less
in equals its emitted less absorbed less cut; a line that leaves a surface lying in a face of its
region goes inward without leaving the region.

**Identities and comparisons (law check `glass_law`; property programs `glass_control` and `particles_ledger_glass`).**
- the law: `F` against an independent computation by the amplitude coefficients, `F + T = 1`,
  `F(cos_t, 1 / eta) = F(cos_i, eta)` and `F = 1` beyond the critical angle; the refracted
  direction obeys Snell's law and is a unit vector; the branch frequencies of the drawn
  branches equal `F`.
- the glass furnace: a clear glass ball in a room whose every surface emits 1 and reflects
  nothing shows at each of its pixels `F + (1 - F) c` (every line that enters leaves, however
  many internal reflections lie between, and the factors of the index cancel), with `F` the
  term at the pixel's facet; a slab of attenuating glass facing the camera shows at each
  pixel it covers `F + (1 - F)^2 c T / (1 - F T)`, `T = exp(-sigma d / cos_t)` (`d` the
  thickness): the series of its internal reflections, `F` the same at both faces. A pixel's
  own standard error holds on the whole (rms z below 1.25, no channel beyond 5).
- the three forms of the direct light agree on a scene with glass in it (the light that
  passes the glass is the walk's whichever form).
- a reference comparison for caustics: the family `L S+ D E` through the glass ball by the estimator, on a
  picture 12 times finer (the faceted ball's caustic has structure that 6 x 6 lines of a
  pixel miss), against the light tracer: the totals and the pixels within their errors.
- the particles' ledger closes with glass in the room (a ball, a slab).

**Scenes.** A glass ball under a ceiling lamp, the bright spot on the floor below it, in the room
with a diffuse ball beside it; a slab of tinted glass standing before a red and a green box.

### 13.3 The frosted dielectric (rough glass)

**The material.** `gltf` set with `transmission` 1, `metallic` 0 and `roughness` above 0 (at
0 it is the smooth dielectric of 13.2): base colour `c`, index `n`, volume `sigma`, the body a
closed mesh as in 13.2 (the front the outside, index 1; the back the inside, index `n`).
`alpha = max(r^2, alpha_min)` as in 13.1.

**Its kind of event.** SMOOTHING (a lobe, however narrow): a line that meets it ends its passage
there, and next-event estimation and the walk's own next line share the direct light by the
power heuristic of 13.1, now over both sides of the surface. A line meets the surface from
either side; from behind it is inside the body.

**The law.** One microfacet normal `h` at a time, with the exact Fresnel term `F(wo.h)` of the
two indices (`n_o` of the side `wo` is on, `n_t` of the other), the distribution `D`, Smith's
masking and the visibility of 13.1; `wo` toward the viewer, `wi` toward the light.
- Reflection (`wi` on the side of `wo`): `h = normalize(wo + wi)`, `f_r = F D G2 / (4 |n.wo|
  |n.wi|)`, untinted; density `F G1(wo) D / (4 n.wo)`.
- Transmission (`wi` on the other side): the generalised half vector `h = +- (n_o wo + n_t wi) /
  |..|` taken to the side of the normal, which must have `wo.h > 0` and `wi.h < 0` and `F < 1`
  (past the critical angle of that microfacet there is no transmission); with `v = n_o wo + n_t
  wi` (Walter et al. 2007)

      f_t = |wi.h| |wo.h| / (|n.wo| |n.wi|) (1 - F) D G2 k / |v|^2 x sqrt(c),
      k = n_o^2 (radiance) or n_t^2 (flux),

  density `(1 - F) G1(wo) (wo.h) D / (n.wo) x n_t^2 |wi.h| / |v|^2`. `k` is the form: a
  line that carries radiance takes the factor of the refraction in `f`, a particle (flux) does
  not; the two are one law, `f_radiance / n_o^2 = f_flux / n_t^2`, and `f` is reciprocal in the
  form `f(wo, wi) / n_o^2 = f(wi, wo) / n_t^2` across the surface and symmetric for a
  reflection.
- The law is single scattering: its albedo (the flux form, `integral f |cos| dwi` over both
  sides) is the mean over the visible normals of `(F + (1 - F) sqrt(c)) G2 / G1`, at most 1,
  and what the microfacets shadow is lost, as the surface model's own quadrature of a white
  body of index 1.5 has it (cosine means 0.972, 0.952, 0.887, 0.798 at roughness 0.5, 0.6, 0.8,
  1). Nothing makes it up.
- the budget of the formula kind (5.1, THE BUDGET of a lobe): the albedo above at the arrival, split into
  its reflection `R(mu_o) = mean F G2 / G1` and its refraction `T(mu_o) = mean (1 - F) G2 / G1` (the
  draws that fall on the wrong side are 0), tables over the cosine made once for each roughness, index
  and side of a material from the law's own sampler (`rough_dielectric_budget`); the line's budget is
  `volume (R + T x the form's factor (n_o / n_t)^2 for radiance, 1 for flux x sqrt(c))`, times the coverage.

**Drawing a direction.** The normals visible from `wo` (Heitz 2018), then the reflection with
probability `F(wo.h)` or the refraction: the weight is `G2 / G1` (reflection) or `sqrt(c)
(n_o / n_t)^2 G2 / G1` (transmission, radiance; without the factor of the index for flux), 0
where the draw lies on the wrong side (a reflection below the surface or a transmission above it
has no lobe in the density). The density is the one above, whichever lobe drew it.

**Inside the body.** A line that meets the surface from behind has travelled inside the body
since its last event: it takes the Beer-Lambert factor `exp(-sigma l)` of that segment (a smooth
glass takes it the same way). The line's weight carries the factors of the index of each
crossing; a body entered and left has taken 1.

**The direct light.** At an event of this surface next-event estimation draws a point of an
emitter on either side of the surface: the cosine is the one against the facing normal, `f`
the law's, the density the law's, and the shadow line starts on the surface and goes into the
body if the point lies below it, where the body's own other surface is the first event and blocks
it (the light through a body is found at the events of its two faces and by the walk). A
Lambert surface's rule and a metal's are unchanged.

**Cases settled.** (1) A flat-faced ball is judged as in 13.2 (the furnace's pixels met at a
cosine of 0.5 or more). (2) The surface model's cosine mean at roughness 0.3 (0.977) does not
follow its own sequence (0.005 below that at 0.5, then 0.020 at 0.6): the quadrature and the
draws of the law give 0.992 there; printed, not judged. (3) A line with a transmission that
leaves the body at a grazing angle is lost to the microfacets' shadowing as the law has it.

**Identities (law check `frosted_law`; property programs `frosted_control` and `particles_ledger_glass`).**
- the law: reciprocity in the radiance form to rounding at 13,824 pairs (a reflection
  symmetric); the flux albedo at most 1 in every case of roughness 0.3, 0.6, 1, viewer
  outside and inside, cosines 0.3 to 1; the draws' albedo equal to the quadrature's within 4
  standard errors; the histogram of the drawn directions over the whole sphere (nine polar by
  eight azimuthal cells in each hemisphere) equal to the density's mass in each cell within 4.5
  standard errors of a count; the density integrates to 1 less the draws of the wrong side;
  the cosine mean outside against the surface model's quadrature (0.972, 0.952, 0.887, 0.798).
- the furnace: a frosted ball in the room whose every surface emits 1 shows, as the roughness
  falls (0.1, 0.05, 0.02), the smooth value `F + (1 - F) c` (mean over the pixels within 1e-3 of
  it), and below it, by the loss of the law, as it rises (0.3, 0.6: 0.971 and 0.716 of it), no
  pixel above 1.
- the three forms of the direct light agree on a frosted slab before a red box and a green
  ball (the light through the frosted glass is found by next-event estimation at its two
  faces and by the walk).
- the particles' ledger closes with frosted glass in the room.

**Scenes.** Three frosted balls (roughness 0.1, 0.3, 0.6) before a red box and a green ball under
a ceiling panel; a frosted slab before the same box and ball.

### 13.4 Shading normals (smooth-shaded meshes, normal maps)

**The data.** A surface point may carry a shading normal `n_s`: from vertex normals (a triangle's `normal`:
`n_s = normalize(w_0 n_0 + w_1 n_1 + w_2 n_2)`, `w` the barycentric weights; a mesh gets them from
`smooth_shade`, the average of the area-weighted face normals around a vertex within a crease angle of the
face: a ball's all, a cylinder's side but not its caps) or from a normal map (13.7, which carries the
interpolated normal through the texture). A flat triangle with no map has none, and its behaviour is
unchanged to the bit.

**What the geometry decides and what the lobes take.** The geometric normal decides the side (front or back,
inside or outside), the hits and every offset-free rule of the earlier sections; the lobes (their cosines,
their sampling, the Fresnel angles) take the normals below, all turned to the geometric normal's side, `n_g`
the one facing the line, `wo` the direction toward the viewer. This is the standard shading-normal rule: the
base law is evaluated about the shading normal, as for any renderer.
- The diffuse normal `n_d`: `n_s` turned to `n_g`'s side; where the viewer lies below its horizon (`wo . n_s <
  0` with `wo . n_g > 0`: the silhouette of a smooth mesh) bent toward the viewer in their plane until the
  viewer is `b` above the horizon, `n_d = b wo + sqrt(1 - b^2) q`, `q` the unit vector orthogonal to
  `wo` in the plane of `wo` and `n_s`, on `n_s`'s side; `b` is the numerics' `shading_bend_cosine` (0.01).
- The glossy normal `n_l`: `n_d` raised where the mirror reflection `R = 2 (n.wo) n - wo` of the viewer would
  leave below the geometric surface by less than `t = min(f wo.n_g, h)` (`R . n_g < t`; `f` the numerics'
  `shading_raise_fraction` (0.9), `h` its `shading_raise_height` (0.01)): rotated toward
  `n_g`, in their plane, just far enough that `R' . n_g = t`. With `X` the unit part of `n_d` across `n_g`,
  `I_x = wo . X`, `I_z = wo . n_g`, `a = I_x^2 + I_z^2`, `b = 2 (a + I_z t)`, `c = (I_z + t)^2`: `n' = N_x X +
  N_z n_g`, `N_z^2 = (b - sqrt(b^2 - 4 a c)) / (4 a)` for `I_x >= 0` (plus for `I_x < 0`), `N_x = sqrt(1 -
  N_z^2)`.
A Lambert surface with no clear coat takes `n_d`; every other law takes `n_l`: a mirror, a smooth dielectric
(its reflection and refraction about `n_l`), a metal, the metallic-roughness law as a whole (its diffuse base
too: one normal for the law), both lobes of a frosted dielectric, and a clear coat with its base (one normal
for the law, 13.6). The cosine of a lobe, in a weight or a kernel, is taken against that normal.

**The rule for a direction.** A direction `w` that the lobe puts on one side of the surface (`w . n_lobe` of
one sign) while it lies on the other side of the geometric surface (`w . n_g` of the other) is dropped,
wherever it comes from: a drawn continuation or a branch (a mirror's, a glass's reflection or refraction)
ends the path (the line is absorbed; a particle's flux is booked absorbed), a point of an emitter that
next-event estimation draws gives nothing, a kernel toward it is 0. This keeps light from leaking through a
surface the geometry does not open and from lighting a front from an emitter behind it. What it costs is
darkening: nothing is made. For a Lambert surface the lobe's cosine-weighted share that falls below the
geometric surface when the two normals make the angle `tau` is `(1 - cos tau) / 2`, so a smooth-shaded Lambert
ball in a room that emits 1 and reflects nothing shows `rho (1 + cos tau) / 2` at a pixel whose viewer lies
above the shading horizon, and `rho` as the mesh is refined (`tau` falls with the facet's angle); a mirror ball
shows `k` at every pixel, silhouette included, because the raised normal keeps the reflection above the
surface; and a smooth-shaded ball of glass has no total reflection trapped between facets.

**Energy.** Every line carries the base law's own weight (`rho` for a Lambert surface, the metallic-roughness
law's, the Fresnel branches'), at most its bound, and a direction the rule drops carries 0, so a line never
carries more than arrives and no clamp is needed; the kernel is the expectation of the line of the cell's row (the base
law's cosine about the same normal), so lines and kernel are one law. The law is not reciprocal where the
shading normal is tilted (the rule depends on the viewer's side); the energy rule is what is kept.

**The same in the cell.** The triangle kind takes the rule at a point with a shading normal (a smooth triangle,
a normal map): the lines and the kernel of Lambert, mirror, metallic-roughness, clear-coated and transmitting
surfaces are the base law's about `n_d` or `n_l`, the dropped direction has weight 0 and no kernel. The
path tracer calls the same functions (`material/shading`: `shading_normals`, `raised_normal`, `same_side`).

**Identities (law check `shading_law`; property programs `shading_control` and `particles_ledger_rough`).**
- the law: `raised_normal` unit, `R' . n_g = t` where it acts and the identity where it does not, never farther
  from `n_g` than the normal it raises; the bend puts the viewer at `shading_bend_cosine`.
- the furnace: the smooth-shaded Lambert ball shows `rho (1 + cos tau) / 2` per pixel (the angle from the
  interpolated normal at the hit), its mean falling toward `rho` as the facets shrink (8 x 16, 16 x 32, 32 x 64
  facets) and no pixel above `rho`; the mirror ball `k` at every pixel; the smooth-shaded glass ball the smooth
  value `F + (1 - F) c` at the pixels met at a cosine of 0.5 or more, where the flat-faced ball traps and
  misses it.
- the three forms of the direct light agree on a scene of a smooth-shaded Lambert ball and cylinder and a
  smooth-shaded rough ball (the rule of the dropped direction is the same in sampling and in next-event
  estimation).
- the particles' ledger closes with the dropped flux booked absorbed.
- a flat-faced scene's picture is bit-identical to the one before.

**Scenes.** `shading_normals`: a coarse smooth-shaded ball (12 x 24 facets), a smooth-shaded cylinder (24
sides) and a smooth-shaded rough ball in the room, and `shading_normals_flat`, the same meshes with their flat
normals (the picture beside it); the balls of the scenes of 13.1 to 13.3 are smooth-shaded; `shaded_furnace`
is the furnace room with a ball of chosen facets and material.

### 13.5 Opacity (alpha masked and blended surfaces)

**The material.** Any surface of a material with `alphaMode` MASK or BLEND (glTF 2.0): the alpha of
its base colour at a point is `alpha = factor x texture alpha` (the base colour factor's alpha
times the alpha channel of the base colour texture, linear, filtered as the colour is; 1 where
there is none). `cutoff` (default 0.5) belongs to MASK. A material of alphaMode OPAQUE (the
default) has coverage 1 everywhere and is every other section's.

**The law.** A surface point is THERE with a coverage `a`: MASK `a = 1` where `alpha >= cutoff`,
else 0; BLEND `a = alpha` (clamped to [0, 1]); OPAQUE `a = 1`. What `a` means: the fraction of the
area around the point, below the scale of a piece, that the surface covers: a line that arrives
meets the covering part with probability `a` and the empty part with probability `1 - a`, and
a line that meets the empty part goes on as if nothing were there. The operator of the surface is
therefore the sum of two: the surface's own response times `a`, and the pass, the identity along
the line, times `1 - a`. Energy: the two parts carry `a` and `1 - a` of the arriving weight; the
surface's own part is the surface's own (at most 1 per column, as without opacity), so a column of
the whole sums to at most `a x (the surface's) + (1 - a)`, at most 1. Emission is the surface's
and is covered the same way: a emitted radiance `a Le`. Both sides of the surface are met (a
partly covered one-sided surface is covered from behind too: the back of the covering part
absorbs as the back of every one-sided surface does, the empty part goes on). Not here: a
coverage that varies inside a piece (it is the texture's at the point the line meets), MASK's
anti-aliasing (coverage by area at the scale of a texel).

**In the control** a line that passes an uncovered point of a partly covered surface CROSSES its
plane: the surfaces of that plane that face the other way and hold the point lie ahead of it (section 2:
a pegboard's back face lies in the plane of the wall behind it: through a hole the line meets the wall,
and the light the wall scatters into the room meets the board's back face where it is partly covered). A shadow line is stopped by an opaque one of them.

**Its kind of event** (docs 5.4): the surface's own event with every weight (its ray lines, its
line of the cell's row, its kernel, its emission) times `a`, plus ONE ray line that goes on straight,
weight `1 - a`, and no kernel for it (the pass line leaves in the line's own direction, bit for bit: the event's handle keeps the arriving direction whole, its three components as given, for a surface that passes straight, not on the 2^-31 fixed point of the other handles; a direction rebuilt within rounding was a turn to the walk, which then counted the emission its connection had already taken: a factor two of the light through two sheets); where `a = 0` the cell goes on as if the surface were not
there (no event). A shadow segment that crosses the surface is multiplied by `1 - a` (and by 0
where the surface is opaque). The field part is the framework's: the straight light is KEPT.
The coverage `a` is a function of the point met (the texture at the point), never drawn: no
number is spent on it.

### 13.6 The clear coat (KHR_materials_clearcoat)

**The material.** A surface of any of the laws of this document with a clear coat: a dielectric
layer of index 1.5 over it, of `factor` `k` and `roughness` `r_c` in [0, 1] (each a factor times
the red or green channel of its texture: the extension's two textures), `k = 0` no coat. The
coat's normal is the surface's.

**The law.** With `f_b(wo, wi)` the base surface's response (Lambert's `rho / pi`, or the law of
13.1), `h = normalize(wo + wi)`, `F_c(x) = 0.04 + 0.96 (1 - x)^5` and the coat's own GGX of `alpha_c =
max(r_c^2, alpha_min)` (13.1's distribution, visibility and masking), the extension layers the coat
over the base as

    f_ext(wo, wi) = f_b(wo, wi) (1 - k F_c(wo.h)) + k F_c(wo.h) D_c V_c

the coat's specular lobe times its factor, and the base beneath it attenuated by what the coat
reflects at the half vector. It is reciprocal, but it CREATES LIGHT at grazing: the attenuation is
the Fresnel term of the half vector, not the coat's albedo toward the viewer, so a white Lambert
base under a coat of `k = 1` and roughness 0.3 has the albedo 1.325 at the cosine 0.05 (measured,
`check_clearcoat_law`). A cell with a column above 1 is not a legal operator (5.1), so this
document's law replaces the attenuation by the largest one that is symmetric in the two directions
and cannot create light:

    f(wo, wi) = f_b(wo, wi) (1 - k max(E_c(mu_o), E_c(mu_i))) + k F_c(wo.h) D_c V_c

with `mu` the cosines against the normal and `E_c(mu) = 0.04 A1 + 0.96 A5` the albedo of the coat's
single-scattering lobe for `k = 1` (the tables of 13.1 at the coat's roughness: `A1` the GGX
lobe's albedo for `F = 1`, `A5` the same weighted by `(1 - x)^5`). Why this is the one: the albedo is
`A_b (1 - k E_c(mu_o)) + k E_c(mu_o)` at most, for ANY base of albedo `A_b <= 1`, because an
attenuation that is symmetric and must not exceed `1 - k E_c(mu_o)` for every `wi` is at most `1 - k
max(E_c(mu_o), E_c(mu_i))`; the sum is at most 1. Reciprocal (symmetric in `wo, wi`); linear in the
base; `k = 0` is the base. What it loses: the single-scattering coat loses what its microfacets
shadow (the albedo of the coat's lobe is `E_c`, not `F`), and the base is attenuated by the larger
of the two albedos, so a white Lambert base under a coat of `k = 1` shows the albedo 0.952 at normal
incidence (coat roughness 0.05; 0.966 at 0.3) and 0.9999 at most at any angle (measured: the white bases of
the check, every roughness; the tables' own error, 2e-3, is the bound of the check).

**The budgets of the lobes (what the formula kind reads).** The coat's lobe has the flux `k E_c(mu_o)`. The base under the coat has, for each of its lobes, the law's integral with the attenuation inside it: the albedo of the lobe minus `k` times the integral of the lobe's `f cos max(E_c(mu_o), E_c(mu_i))`, which is NOT `1 - k E_c(mu_o)` times the albedo (that is a bound: the base would carry more than the law gives it). A Lambert base keeps `1 - k 2 integral max(E_c(mu_o), E_c(mu)) mu dmu`, exact over the interpolation of `E_c` (linear in `s = sqrt(mu)` between the nodes: each interval cut where `E_c` crosses `E_c(mu_o)`, a Gauss rule on each piece), made once over (cos, `r_c`) and looked up. For the metallic-roughness base the terms that depend on `mu_i` alone (the multiple scattering's density `(1 - A1(mu_i)) mu_i`, the diffuse base's `(1 - E(mu_i)) mu_i`) keep one minus `k` the mean of the max over their density, the same integration, made once over (cos, base roughness, `r_c`); the single-scattering reflections keep `F0 (A1 - k M1) + (1 - F0)(A5 - k M5)`, `M1` and `M5` the means over the visible normals (the tables' own 96 x 96 midpoint draws) of the draw's weight `G2 / G1` and `G2 / G1 (1 - o.h)^5` times `max(E_c(mu_o), E_c(mu_i))`, made once over (cos, base roughness, `r_c`) like `A1` and `A5` and looked up trilinearly. `F0` is the colour (the metal's base colour, 0.04 for the dielectric), so a textured base colour enters the budget through the colour at the point and nothing else; the coat's factor and roughness may be textures too (the tables are over `r_c`, the factor is a multiplier).

**Drawing.** The law's own draw (the one the checks hold to the density): the coat's visible normal
reflected with probability `k / 2`, the base's own draw otherwise; weight `f cos / p`, `p` the
mixture's density `(k / 2) p_c + (1 - k / 2) p_b`. Its weight is bounded by `w_b / (1 - k / 2) + 2`,
`w_b = f_b cos / p_b` at the direction drawn (1 for a Lambert base at most; the metallic-roughness
law's own weight otherwise, bounded by `rough_weight_bound` of 13.1, the base's stated bound
`B_b(mu_o)`): the base's part is at most `w_b / (1 - k / 2)` because the attenuation is at most 1, the
coat's part is `k F_c G2 / G1 / (k / 2) <= 2`; with the base's draw bounded the coat's draw is bounded
by `B_b(mu_o) / (1 - k / 2) + 2` (`B_b = 1` for a Lambert base). Measured: the largest weight over
the pointwise bound 0.57 and over this stated bound in every case (a half million draws at six
cosines).

**Its kind of event.** The two forms of the law (docs 5.4, the rule of the rough metal's lobe):
the coat's lobe is a RAY line: the coat's visible normal reflected, weight `k F_c(x) G2 / G1`
(at most `k`, 0 below the surface), no kernel of its own; the base beneath keeps its own lines
(the Lambert line of the cell's row, the rough metal's ray line and its line of the cell's row), each weight
times `1 - k F_c(x)` at the direction the line was drawn along, and the base's kernel (a Lambert
surface's, the rough metal's diffuse base) times the same factor toward its direction. The two
forms sum to the law. The coat lobe is a ray line whatever its width: the kind has no width
rule for a lobe (the medium kind has one for its phase function, 13).

### 13.7 Normal maps (a shading normal from a texture)

A normal map gives the SHADING NORMAL of 13.4 at a hit from a tangent-space texture. Everything after
that is 13.4's rule (its normals, its dropped direction, its energy); nothing else is invented here.

**The data.** A material may name a normal texture (RGB; its bytes are read as they are, linear, not
sRGB-decoded; wrap and filter as the texture says) and a scale (glTF's `normalTexture.scale`, 1 by
default). A triangle always has texture coordinates `uv`; it may have vertex tangents (a unit direction
and a sign `w` = +-1 at each corner).

**The tangent frame at a hit.** `n` is the unit normal before the map: the interpolated vertex normal of
13.4 for a smooth triangle, the geometric normal of a flat one, in the orientation the triangle's front
looks out of. The frame `(t, b, n)`:
- where the mesh gives vertex tangents: `t` the barycentric interpolation of their directions, `w` the sign
  of the interpolated sign;
- else derived per triangle from the corners' positions `P` and coordinates `(u, v)` (glTF's: `v` runs
  down the image): `t = dP/du` and `up = -dP/dv` (the direction of falling `v`, the image's +Y) solved
  from the two edges against the two coordinate differences, `w = +1` if `cross(n, t) . up >= 0`, else
  `-1` (the handedness of the coordinates);
- then `t` made orthogonal to `n` and unit (`t - (n . t) n`, normalised), and `b = w cross(n, t)`.
This is the same frame as glTF's `bitangent = cross(normal, tangent.xyz) tangent.w`.

**The texel's decoding.** With `rgb` the texture's linear colour at the interpolated `uv` in [0, 1] and `s`
the scale, `v = (s (2 r - 1), s (2 g - 1), 2 b - 1)` and the mapped normal `n_map = normalize(v_x t + v_y b
+ v_z n)`. The result is unit. It is `n` to the bit where `v_x = v_y = 0` and `v_z > 0` (the flat map
(0.5, 0.5, 1) at any scale, and scale 0) and `-n` where `v_x = v_y = 0` and `v_z < 0`.

**Degenerate frames.** There is no frame where the coordinates give no vertex tangents and span nothing (a
zero determinant: the three corners' coordinates on a line or a point) and where the tangent has no part
across `n` (a vertex tangent along the normal). The mapped normal is then `n`, whatever the texel; so it
is for the zero texel `v = 0` (nothing to renormalise). A map that leaves the normal as it was (a flat map,
no frame) leaves the event as it was, bit for bit.

**What follows (13.4).** `n_map` is the point's shading normal `n_s` of 13.4 (a back-side hit takes the front's
perturbed normal; 13.4 turns it to the side the line meets, which is glTF's flip of `N`, `T` and `B`): the
standard rule of that section, for opaque, coated and transmitting surfaces alike.

**In the triangle kind.** Where the material has a normal texture the event reads `n_map` at its point (the
texel by the barycentric `uv`, the vertex normals and tangents by the barycentrics of the parent triangle), and
takes 13.4's rule from it, as it does for a smooth triangle's interpolated normal. A material with no map on a
flat triangle is as before.

**Identities (check `normal_map_law`).** A flat map gives `n` bit for bit at every scale; the texel of a unit
vector gives that vector in the frame (rounding, 2e-15) and with the scale the vector with `x`, `y` times `s`,
renormalised; the result is unit; the derived frame is orthonormal (2000 random triangles, 7e-15), is `(+x,
+y, +z)` for `u` along `x` and `v` against `y`, keeps `b` up when `u` is mirrored; vertex tangents are used
where given, `w < 0` turns `b`; the degenerate cases above.

**Scenes.** `mapped_plate`: a screen of the room under its lamp with a 2 x 2 map (tilts toward +x, -x, +y,
-y of the tangent frame, 30 degrees); `mapped_furnace`: the furnace's room with a lossless reflecting screen
of one tilted texel; `mapped_flat`: the same screen at scale 0; the kit's `normal_plate`.

**The reference.** The path tracer reads the map by the same two functions (`tangent_frame`, `mapped_normal`) and takes
13.4's law from it (13.4, "The reference end").
