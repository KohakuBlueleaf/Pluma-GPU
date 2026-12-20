// Whether the region of the cell may meet the view's lattice lines: its corners in the
// lattice coordinates (a bound that never misses: a corner behind the origin keeps the
// cell, a region wholly behind or wholly outside the lattice leaves it out).
bool region_meets_view(const UnifiedCell& cell, const PencilView& v) {
    const bool perspective = v.kind == PencilKind::PERSPECTIVE;
    const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
    Real alo = std::numeric_limits<Real>::infinity(), ahi = -alo, blo = alo, bhi = -alo;
    bool any_ahead = false;
    for (const FaceGeometry& f : cell.geometry.faces) {
        for (const Vec2& st : f.polygon) {
            const Vec3 rel = cell.placement.to_world(f.point(st)) - v.origin;
            Real a, b;
            if (perspective) {
                const Real lambda = dot(rel, v.forward);
                if (!(lambda > 0.0)) {
                    continue;
                }
                any_ahead = true;
                a = dot(rel, v.ax) / (lambda * xx);
                b = dot(rel, v.ay) / (lambda * yy);
            } else {
                any_ahead = true;
                a = dot(rel, v.ax) / xx;
                b = dot(rel, v.ay) / yy;
            }
            alo = std::min(alo, a);
            ahi = std::max(ahi, a);
            blo = std::min(blo, b);
            bhi = std::max(bhi, b);
        }
    }
    if (!any_ahead) {
        return false;
    }
    // A corner behind the origin: the projection is not bounded by the others.
    if (perspective) {
        for (const FaceGeometry& f : cell.geometry.faces) {
            for (const Vec2& st : f.polygon) {
                const Vec3 rel = cell.placement.to_world(f.point(st)) - v.origin;
                if (!(dot(rel, v.forward) > 0.0)) {
                    return true;
                }
            }
        }
    }
    int i0, i1, j0, j1;
    index_range(v.index_i(alo), v.index_i(ahi), v.width, &i0, &i1);
    index_range(v.index_j(blo), v.index_j(bhi), v.height, &j0, &j1);
    return i0 <= i1 && j0 <= j1;
}
