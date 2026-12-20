// The surfaces the table's rays are traced against, as triangles (table_rays.hpp, Surfaces): the pieces that have
// entries, and behind them the faces, which a ray meets where no such piece is.
#include "../device_memory.hpp"
#include "table_geometry.cuh"
#include "table_rays.hpp"

namespace bolt::device_table {

    namespace {

        // The corners in the order that is counter-clockwise seen from outside the region.
        __device__ Triangle facing(const V3* at, int a, int b, int c, V3 out) {
            const bool turned = dot(cross(at[b] - at[a], at[c] - at[a]), out) < 0;
            return {a, turned ? c : b, turned ? b : c};
        }

        // A polygon of n vertices is a fan of n - 2 triangles, so the triangles before it are the vertices before it
        // less two a polygon. A piece with no entry gets corners that are no numbers: triangles OptiX leaves out.
        __global__ void pieces_kernel(TableScene sc, Surfaces to) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= sc.piece_count) {
                return;
            }
            const Piece& piece = sc.pieces[i];
            const Face& f = sc.faces[piece.face];
            for (int p = piece.polygon; p < piece.polygon + piece.polygons; ++p) {
                const Loop loop = sc.polygons[p];
                for (int k = loop.vertex; k < loop.vertex + loop.vertices; ++k) {
                    to.corners[k] = piece.shared ? V3{NAN, NAN, NAN} : point(f, sc.vertices[k]);
                }
                const int first = loop.vertex - 2 * p;
                for (int k = 0; k + 2 < loop.vertices; ++k) {
                    to.triangles[first + k] =
                        facing(to.corners, loop.vertex, loop.vertex + k + 1, loop.vertex + k + 2, f.normal);
                    to.surface[first + k] = i;
                }
            }
        }

        // The faces lie behind their pieces by entry_settle of their region's size, so that a piece is met first. Each
        // has the room of FACE_ROOM vertices; what it does not use is its last one again (triangles of no area).
        __global__ void faces_kernel(TableScene sc, Surfaces to) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= sc.face_count) {
                return;
            }
            const Face& f = sc.faces[i];
            const V3 back = (sc.entry_settle * sc.regions[f.region].size) * f.normal;
            const int corner = sc.vertex_count + i * FACE_ROOM;
            const int first = sc.vertex_count - 2 * sc.polygon_count + i * (FACE_ROOM - 2);
            for (int k = 0; k < FACE_ROOM; ++k) {
                to.corners[corner + k] = f.vertex[k < f.vertices ? k : f.vertices - 1] - back;
            }
            for (int k = 0; k + 2 < FACE_ROOM; ++k) {
                to.triangles[first + k] = facing(to.corners, corner, corner + k + 1, corner + k + 2, f.normal);
                to.surface[first + k] = ~i;
            }
        }

    }  // namespace

    void make_surfaces(const TableScene& scene, const Surfaces& to, cudaStream_t s) {
        pieces_kernel<<<(scene.piece_count + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, to);
        faces_kernel<<<(scene.face_count + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, to);
    }

}  // namespace bolt::device_table
