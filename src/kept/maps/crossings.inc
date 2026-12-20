struct TaggedCrossing {
    int point;
    PencilCrossing crossing;
};

// The crossings of the faces of the cells that carry light, by lattice point (a
// list per view in the map, ordered by distance): the faces' polygons are fans of
// triangles rasterised into the lattice by the same edge functions as the lent triangles
// (one tie rule, the distance exact), every lattice point a triangle covers a crossing
// ahead of the origin, whichever way it is crossed.
void faces_of_view(const Carrier& carrier, const PencilView& v, std::size_t w, PencilMap* map, PencilCounts* counts) {
    // Only the cells a line crosses unasked: those that are no meeting at their face.
    struct FaceTriangle {
        Flat flat;
        bool flip = false;
    };
    std::vector<FaceTriangle> faces;
    for (int c = 0; c < carrier.count(); ++c) {
        const UnifiedCell& cell = carrier.cell(c);
        if (!cell.geometry.has_region() || !cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY ||
            meets_at_face(cell) || !region_meets_view(cell, v)) {
            continue;
        }
        for (std::size_t f = 0; f < cell.geometry.faces.size(); ++f) {
            const FaceGeometry& fg = cell.geometry.faces[f];
            if (fg.polygon.size() < 3) {
                continue;
            }
            const Vec3 outward = cell.placement.to_world_direction(fg.normal());
            for (std::size_t k = 1; k + 1 < fg.polygon.size(); ++k) {
                FaceTriangle t;
                t.flat.cell = c;
                t.flat.key = static_cast<std::uint64_t>(f);
                t.flat.w = {cell.placement.to_world(fg.point(fg.polygon[0])),
                            cell.placement.to_world(fg.point(fg.polygon[k])),
                            cell.placement.to_world(fg.point(fg.polygon[k + 1]))};
                t.flip = dot(cross(t.flat.w[1] - t.flat.w[0], t.flat.w[2] - t.flat.w[0]), outward) < 0.0;
                faces.push_back(t);
            }
        }
    }
    const bool perspective = v.kind == PencilKind::PERSPECTIVE;
    std::vector<Setup> setups(faces.size());
    for (std::size_t t = 0; t < faces.size(); ++t) {
        setups[t] = make_setup(View(v), faces[t].flat);
    }
    counts->face_triangles += static_cast<long>(faces.size());
    const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
    // A band owns all crossings of its points. Only local sorts are needed,
    // and the final scatter copies complete contiguous ranges.
    constexpr int rows = PENCIL_BAND_ROWS;
    const int bands = (v.height + rows - 1) / rows;
    std::vector<std::vector<TaggedCrossing>> chunks(bands);
    std::vector<int> first(v.width * v.height + 1);
    long my_tested = 0, my_covered = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : my_tested, my_covered)
    for (int band = 0; band < bands; ++band) {
        auto& mine = chunks[band];
        for (size_t t = 0; t < faces.size(); ++t) {
            const Setup& s = setups[t];
            if (!s.valid)
                continue;
            const auto& cell = carrier.cell(s.cell);
            const auto& fg = cell.geometry.faces[s.key];
            for (int j = std::max(s.j0, band * rows); j <= std::min(s.j1, (band + 1) * rows - 1); ++j) {
                const Real b = v.coord_b(j);
                for (int i = s.i0; i <= s.i1; ++i) {
                    my_tested += 1;
                    const Real a = v.coord_a(i);
                    bool inside = true;
                    for (int k = 0; k < 3 && inside; ++k) {
                        const Real e = s.e0[k] + a * s.ex[k] + b * s.ey[k];
                        inside = e == 0.0 ? s.owned[k] : s.sign * e > 0.0;
                    }
                    if (!inside) {
                        continue;
                    }
                    Real distance, denominator;
                    if (perspective) {
                        denominator = s.s0 + a * s.sx + b * s.sy;
                        if (!(s.sign * denominator > 0.0)) {
                            continue;
                        }
                        distance = std::sqrt(1.0 + a * a * xx + b * b * yy) * (s.n0 / denominator);
                    } else {
                        denominator = s.s0;
                        const Real tt = (s.n0 - a * s.nx - b * s.ny) / denominator;
                        if (!(tt > 0.0)) {
                            continue;
                        }
                        distance = tt;
                    }
                    my_covered += 1;
                    const Vec3 start = v.start(i, j), dir = v.direction(i, j);
                    PencilCrossing x;
                    x.cell = s.cell;
                    x.face = static_cast<int>(s.key);
                    // The outward normal against the line: the line enters.
                    x.entering = (faces[t].flip ? -denominator : denominator) < 0.0;
                    x.distance = distance;
                    x.st = fg.coords(cell.placement.to_local(start + distance * dir));
                    int p = j * v.width + i;
                    ++first[p + 1];
                    mine.push_back({p, x});
                }
            }
        }
    }
    counts->face_points_tested += my_tested;
    counts->face_points_covered += my_covered;
    for (size_t i = 1; i < first.size(); ++i)
        first[i] += first[i - 1];
    auto cursor = first;
    std::vector<PencilCrossing> list(first.back());
#pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < bands; ++b) {
        for (auto& x : chunks[b])
            list[cursor[x.point]++] = x.crossing;
        for (int j = b * rows * v.width; j < std::min(v.height, (b + 1) * rows) * v.width; ++j)
            if (first[j + 1] > first[j] + 1)
                std::sort(list.begin() + first[j], list.begin() + first[j + 1], [](const auto& x, const auto& y) {
                    return std::tie(x.distance, x.cell, x.face) < std::tie(y.distance, y.cell, y.face);
                });
    }
    map->crossing_first[w] = std::move(first);
    map->crossing_list[w] = std::move(list);
}
