// The Field read of a camera event (backend/read/reader.cpp read_row and surface_row, frontend/formula/formula_cell.cpp
// the row of a uniform patch): the arrival the row names, weighted by the base colour, and the emission of the surface.
// A diffuse patch is read; the classes the device does not read yet are named, never approximated.
#pragma once
#include "src/read/physics/event.cuh"
#include "src/read/physics/fit.cuh"
#include "src/read/physics/lines.cuh"
#include "src/read/physics/material.cuh"
#include "src/read/physics/patch.cuh"
#include "src/read/physics/read_products.cuh"

namespace bcu {

    // The radiance a line that left the scene along d sees: the sum of the environments (frontend/empty/items.cpp seen): a
    // constant sky is its radiance, a map the pixel under the direction (environment_map.cpp radiance). A directional lamp
    // is seen only where it has a disc (half angle above 0): not read yet, *known is false; a delta sun is not seen.
    BCU_FN float3 sky_radiance(const SceneView& s, float3 d, bool* known) {
        float3 sum = make3(0.0f, 0.0f, 0.0f);
        *known = true;
        const int items = s.empty_items;
        for (int k = 0; k < items; ++k) {
            const int kind = s.empty_item_i[3 * k];
            const float* f = s.empty_item_f + 16 * k;
            if (kind == 3) {
                sum = sum + make3(f[6], f[7], f[8]);
            } else if (kind == 4) {
                const int width = s.empty_item_i[3 * k + 1], height = s.empty_item_i[3 * k + 2];
                const float theta = acosf(fminf(1.0f, fmaxf(-1.0f, d.y)));
                float phi = atan2f(d.z, d.x);
                if (phi < 0.0f) {
                    phi += 2.0f * PI;
                }
                const int j = interval_of(theta / PI, height), i = interval_of(phi / (2.0f * PI), width);
                const float* px = s.empty_rgb + s.empty_rgb_first[k] + 3 * (static_cast<long long>(j) * width + i);
                sum = sum + make3(px[0], px[1], px[2]);
            } else if (kind == 2 && f[11] > 0.0f) {
                *known = false;  // a sun with a disc: seen in its cap
            }
        }
        return sum;
    }

    // What a patch of squares is, by its material: the metallic-roughness law is read, the rest is named.
    BCU_FN RowClass directional_class(const SceneView& s, int material) {
        const float* f = s.material_f + material_col::F * material;
        const int* i = s.material_i + material_col::I * material;
        if (i[material_col::GLTF] == 0 && i[material_col::MIRROR] != 0) {
            return ROW_MIRROR;
        }
        if (i[material_col::GLTF] != 0 && f[material_col::TRANSMISSION] > 0.0f) {
            return ROW_GLASS;
        }
        return ROW_DIRECTIONAL;
    }

    struct Classified {
        int queue;
        int klass;  // the RowClass of a counted event (queue none)
        int patch;  // the patch the event lies on, the cell's local number
    };

    // The entry piece of the face a camera event's line crosses (the locator's answer; -1 where the piece is off the faces or the locator names none; LOCATE_LATER where
    // a thread alone, with `few` >= 0, would go through more pieces than that).
    template <class Team>
    BCU_FN int event_entry_piece(const Team& team, const SceneView& s, int cell, int piece, float3 point, float3 direction, int few = -1) {
        const int face = s.piece_face[s.piece_first[cell] + piece];
        if (face < 0) {
            return -1;
        }
        const float2 st = face_coords(load_face(s, cell, face), point);
        return line_entry_piece(team, s, cell, face, st, direction, s.entry_settle, few);
    }

    // The class of an event on the patch p of its piece (-1: the piece has no patch there).
    BCU_FN Classified classify_patch(const SceneView& s, int cell, int piece, int p) {
        const int prow = s.piece_first[cell] + piece;
        if (p < 0) {
            return Classified{Q_NONE, ROW_NO_PATCH, -1};
        }
        const int row = s.patch_first[cell] + p;
        const RowClass k = directional_class(s, s.piece_mat[prow]);
        // A uniform patch is a diffuse row when the surface has nothing but its diffuse base (a coat adds a lobe of its own).
        if (s.patch_i[patch_col::I * row + patch_col::UNIFORM] != 0 && !sharp_layout(s, s.piece_mat[prow]).coat) {
            return Classified{Q_DIFFUSE, 0, p};
        }
        if (k == ROW_DIRECTIONAL) {
            return Classified{Q_DIRECTIONAL, 0, p};
        }
        return Classified{Q_NONE, k, p};
    }

    // The class of a camera event of a formula cell: its piece, the side met, the point (cell frame) and the line's direction in the cell frame. Looks up the entry
    // piece and the patch (PatchSet::find), which the kernel of the class then uses. The team (a thread alone, or the lanes of a warp) goes through the lists of the
    // lookups together; a thread alone with `few` >= 0 gives false where a list is longer than that (the event is left to a warp).
    template <class Team>
    BCU_FN bool classify_event(const Team& team, const SceneView& s, int cell, int piece, bool back, float3 point, float3 direction, Classified* out, int few = -1) {
        const int entry = event_entry_piece(team, s, cell, piece, point, direction, few);
        if (entry == LOCATE_LATER) {
            return false;
        }
        const int fragment = find_fragment(team, s, cell, piece, point, entry, few);
        if (fragment == FRAGMENT_LATER) {
            return false;
        }
        *out = classify_patch(s, cell, piece, fragment_patch(s, cell, fragment, back ? -1 : 1));
        return true;
    }

    // The base colour of the piece's material at the world point of an event.
    BCU_FN float3 event_base_colour(const SceneView& s, int cell, int piece, float3 world) {
        const int prow = s.piece_first[cell] + piece;
        const int triangle = s.piece_tri[prow];
        const float2 b = triangle_barycentric(s.tri_p + 9 * triangle, world);
        return base_colour(s, triangle, s.piece_mat[prow], make3(1.0f - b.x - b.y, b.x, b.y));
    }

    // The weight of the row of a uniform patch: (1 / pi) times the base colour (one node, phi = 1, the patch itself).
    BCU_FN float3 diffuse_row_weight(const SceneView& s, int cell, int piece, float3 world) {
        const float3 rho = event_base_colour(s, cell, piece, world);
        const float k = 1.0f / PI;
        return make3(k * rho.x, k * rho.y, k * rho.z);
    }

    // The event on a uniform patch (the row of a diffuse surface): the arrival the row names, weighted by (1 / pi) times the base colour,
    // read by the surface fit of `table` (the Field reader's; none: not asked), else by the products with the patch's slopes.
    BCU_FN RowClass read_diffuse(const SceneView& s, const FitTable* table, int cell, int piece, int p, float3 point, float3 world, float3* value) {
        const int row = s.patch_first[cell] + p;
        const int* pi = s.patch_i + patch_col::I * row;
        const float* pf = s.patch_f + patch_col::F * row;
        const float3 weight = diffuse_row_weight(s, cell, piece, world);
        const int j = pi[patch_col::ARRIVING_FIRST];
        float3 field;
        RowClass klass = ROW_READ;
        const int fit = table != nullptr ? fit_of_term(*table, cell, j) : -1;
        float3 fitted;
        if (fit >= 0 && surface_value(*table, fit, point, &fitted)) {
            field = make3(weight.x * fitted.x, weight.y * fitted.y, weight.z * fitted.z);
        } else {
            klass = ROW_READ_PRODUCTS;
            const int arrival = product_set_of(s, cell, s.product_arrival), slopes = product_set_of(s, cell, s.product_slopes);
            const float3 a = product_item(s, cell, arrival, j);
            field = make3(weight.x * a.x, weight.y * a.y, weight.z * a.z);
            const float3 centroid = make3(pf[patch_col::CENTROID], pf[patch_col::CENTROID + 1], pf[patch_col::CENTROID + 2]);
            const float3 t1 = make3(pf[patch_col::T1], pf[patch_col::T1 + 1], pf[patch_col::T1 + 2]);
            const float3 t2 = make3(pf[patch_col::T2], pf[patch_col::T2 + 1], pf[patch_col::T2 + 2]);
            const float dx = dot(point - centroid, t1), dy = dot(point - centroid, t2);
            if (s.slope_order > 0 && (dx != 0.0f || dy != 0.0f)) {
                const float3 sx = product_item(s, cell, slopes, 2 * j), sy = product_item(s, cell, slopes, 2 * j + 1);
                field = field + make3(dx * weight.x * sx.x, dx * weight.y * sx.y, dx * weight.z * sx.z) +
                        make3(dy * weight.x * sy.x, dy * weight.y * sy.y, dy * weight.z * sy.z);
            }
        }
        *value = field;
        return klass;
    }

    // The row of a uniform patch read by the Flight reader's complement (reader.cpp surface_row, flight): the weight times the surface fit of
    // the flight's table; false where the table has no term or no mass there (the event is not ready: it is read as the Ray reader's).
    BCU_FN bool read_diffuse_complement(const SceneView& s, int cell, int piece, int p, float3 point, float3 world, float3* value) {
        const int j = s.patch_i[patch_col::I * (s.patch_first[cell] + p) + patch_col::ARRIVING_FIRST];
        const int fit = fit_of_term(s.flight_fit, cell, j);
        float3 fitted;
        if (fit < 0 || !surface_value(s.flight_fit, fit, point, &fitted)) {
            return false;
        }
        const float3 weight = diffuse_row_weight(s, cell, piece, world);
        *value = make3(weight.x * fitted.x, weight.y * fitted.y, weight.z * fitted.z);
        return true;
    }

    // The leaving state of a patch of squares for the line that arrived along `direction`: the square of the patch's frame the
    // direction away from the surface falls in, through the edge of the hemisphere for a direction below the patch's mean plane
    // (PatchSet::state_of); -1 where there is none.
    BCU_FN int landed_state(const SceneView& s, int cell, int p, float3 direction) {
        const int row = s.patch_first[cell] + p;
        const float* pf = s.patch_f + patch_col::F * row;
        const Frame frame{make3(pf[patch_col::T1], pf[patch_col::T1 + 1], pf[patch_col::T1 + 2]),
                          make3(pf[patch_col::T2], pf[patch_col::T2 + 1], pf[patch_col::T2 + 2]),
                          make3(pf[patch_col::M], pf[patch_col::M + 1], pf[patch_col::M + 2])};
        const float3 away = -1.0f * direction;
        const int Kp = s.patchset_i[5 * cell + 1];
        int square;
        if (!(dot(away, frame.m) > 0.0f)) {
            const float3 tangential = away - dot(away, frame.m) * frame.m;
            if (!(dot(tangential, tangential) > 0.0f)) {
                return -1;
            }
            square = frame_square_of(frame, normalize(tangential), Kp);
        } else {
            square = frame_square_of(frame, away, Kp);
        }
        return s.patch_i[patch_col::I * row + patch_col::LEAVING_FIRST] + square;
    }

}  // namespace bcu
