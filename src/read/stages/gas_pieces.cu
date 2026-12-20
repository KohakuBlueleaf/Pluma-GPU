// What the world's acceleration structure holds (src/host/optix_walk.cpp): the pieces with a plane, their corners moved to world space and their planes in the
// order of the structure's primitives (the opaque pieces in the order of their rows, then the partly covering ones). All of it is made on the device from the container's
// piece sections in one pass of kernels (the flags, their scans, the extent of the cells' boxes, the rows, the corners): the host waits once, for the counts.
#include <cub/cub.cuh>
#include <algorithm>
#include <cstring>
#include "src/read/physics/face_offset.cuh"
#include "src/read/physics/scene.cuh"
#include "src/read/host/device_memory.hpp"
#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        // The places of the work's counts: the opaque and the partly covering pieces, the refusal (the number of pieces less the first refused row, 0: none), the largest
        // coordinate of the cells' boxes (as bits of a float, which order as integers where they are not negative) and the offset of the pieces in a face (as bits).
        enum GasCount : int { GC_OPAQUE = 0, GC_PARTIAL = 1, GC_REFUSED = 2, GC_EXTENT = 3, GC_OFFSET = 4, GC_COUNT = 8 };

        __global__ void gas_flag_kernel(const int* piece_i, const std::uint8_t* partial, int pieces, int* opaque, int* partly, int* counts) {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row < pieces) {
                const bool kept = piece_i[5 * row + col::PIECE_PLANE] != -1;
                opaque[row] = kept && partial[row] == 0 ? 1 : 0;
                partly[row] = kept && partial[row] != 0 ? 1 : 0;
                if (piece_i[5 * row + col::PIECE_BACK_ACROSS] != 0) {
                    atomicMax(&counts[GC_REFUSED], pieces - row);
                }
            }
        }

        // The largest coordinate of the cells' boxes (the finite ones): what the pieces lying in a face are put inside their cells by (device/face_offset.cuh).
        __global__ void gas_extent_kernel(const float* boxes, std::size_t floats, int* counts) {
            for (std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < floats; k += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
                const float v = boxes[k];
                if (isfinite(v)) {
                    atomicMax(reinterpret_cast<unsigned*>(&counts[GC_EXTENT]), __float_as_uint(fabsf(v)));
                }
            }
        }

        __global__ void gas_totals_kernel(int pieces, const int* opaque, const int* partly, const int* opaque_at, const int* partly_at, int* counts) {
            counts[GC_OPAQUE] = opaque_at[pieces - 1] + opaque[pieces - 1];
            counts[GC_PARTIAL] = partly_at[pieces - 1] + partly[pieces - 1];
            counts[GC_OFFSET] = __float_as_int(face_offset(__uint_as_float(static_cast<unsigned>(counts[GC_EXTENT]))));
        }

        // The rows of the primitives: the opaque pieces in the order of their rows, then the partly covering ones.
        __global__ void gas_rows_kernel(int pieces, const int* opaque, const int* partly, const int* opaque_at, const int* partly_at, const int* counts, int* rows) {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row < pieces) {
                if (opaque[row] != 0) {
                    rows[opaque_at[row]] = row;
                }
                if (partly[row] != 0) {
                    rows[counts[GC_OPAQUE] + partly_at[row]] = row;
                }
            }
        }

        // The corners of piece rows[i] in world space (the cell's frame: world = origin + sum axis_k local_k) and its plane. A piece lying in a face of its cell is put
        // `offset` inside the cell (against its front normal, which looks out of the cell). The launch is for every piece; the threads past the primitives return.
        __global__ void gas_gather_kernel(const float* corners, const float* placement, const int* piece_first, int cells, const int* piece_i, const int* piece_face,
                                          const float* piece_frame, const int* counts, const int* rows, float* out, int* plane) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= 3 * (counts[GC_OPAQUE] + counts[GC_PARTIAL])) {
                return;
            }
            const float offset = __int_as_float(counts[GC_OFFSET]);
            const int row = rows[i / 3];
            int lo = 0, hi = cells;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                if (piece_first[mid] <= row) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            const float* c = corners + 9 * static_cast<std::size_t>(row) + 3 * (i % 3);
            const float* p = placement + 12 * lo;
            const float* m = piece_frame + 9 * static_cast<std::size_t>(row) + 6;
            const bool in_face = piece_face[row] >= 0;
            for (int k = 0; k < 3; ++k) {
                float x = p[9 + k] + (c[0] * p[k] + c[1] * p[3 + k] + c[2] * p[6 + k]);
                if (in_face) {
                    x -= offset * (m[0] * p[k] + m[1] * p[3 + k] + m[2] * p[6 + k]);
                }
                out[3 * static_cast<std::size_t>(i) + k] = x;
            }
            if (i % 3 == 0) {
                plane[i / 3] = piece_i[5 * static_cast<std::size_t>(row) + col::PIECE_PLANE];
            }
        }

        std::size_t scan_bytes_of(int pieces) {
            std::size_t bytes = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr), std::max(pieces, 1));
            return (bytes + 255) & ~static_cast<std::size_t>(255);
        }

    }  // namespace

    std::size_t gas_work_bytes(int pieces) {
        const std::size_t n = static_cast<std::size_t>(std::max(pieces, 1));
        return 256 + 4 * ((n * sizeof(int) + 255) & ~static_cast<std::size_t>(255)) + scan_bytes_of(pieces);
    }

    GasRows gas_make_rows(const GasInput& in, char* work, float* corners, int* rows, int* planes) {
        GasRows out{0, 0, -1, 0.0f};
        const int pieces = in.pieces;
        if (pieces <= 0) {
            return out;
        }
        const std::size_t ints = (static_cast<std::size_t>(pieces) * sizeof(int) + 255) & ~static_cast<std::size_t>(255);
        int* const counts = reinterpret_cast<int*>(work);
        int* const opaque = reinterpret_cast<int*>(work + 256);
        int* const partly = reinterpret_cast<int*>(work + 256 + ints);
        int* const opaque_at = reinterpret_cast<int*>(work + 256 + 2 * ints);
        int* const partly_at = reinterpret_cast<int*>(work + 256 + 3 * ints);
        void* const temp = work + 256 + 4 * ints;
        const std::size_t temp_bytes = scan_bytes_of(pieces);
        cudaMemset(counts, 0, GC_COUNT * sizeof(int));
        const int blocks = (pieces + 127) / 128;
        gas_flag_kernel<<<blocks, 128>>>(in.piece_i, in.partial, pieces, opaque, partly, counts);
        gas_extent_kernel<<<std::min(1024, static_cast<int>((in.box_floats + 127) / 128) + 1), 128>>>(in.cell_box, in.box_floats, counts);
        std::size_t bytes = temp_bytes;
        cub::DeviceScan::ExclusiveSum(temp, bytes, opaque, opaque_at, pieces);
        bytes = temp_bytes;
        cub::DeviceScan::ExclusiveSum(temp, bytes, partly, partly_at, pieces);
        gas_totals_kernel<<<1, 1>>>(pieces, opaque, partly, opaque_at, partly_at, counts);
        gas_rows_kernel<<<blocks, 128>>>(pieces, opaque, partly, opaque_at, partly_at, counts, rows);
        // (the corners are made for every piece's thread: those past the primitives return)
        gas_gather_kernel<<<(3 * pieces + 127) / 128, 128>>>(in.piece_p, in.placement, in.piece_first, in.cells, in.piece_i, in.piece_face, in.piece_frame, counts, rows, corners, planes);
        int host[GC_COUNT];
        cudaMemcpy(host, counts, sizeof host, cudaMemcpyDeviceToHost);  // (the one wait)
        out.opaque = host[GC_OPAQUE];
        out.partial = host[GC_PARTIAL];
        out.refused = host[GC_REFUSED] != 0 ? pieces - host[GC_REFUSED] : -1;
        std::memcpy(&out.offset, &host[GC_OFFSET], sizeof(float));
        return out;
    }

}  // namespace bcu
