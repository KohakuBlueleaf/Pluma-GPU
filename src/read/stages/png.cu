// The picture as a PNG, made on the card: the 8-bit rows (the project's tone rule, 255 clip(x, 0, 1)^(1 / 2.2), rounded), the zlib stream of stored blocks around them, the
// two checksums (Adler-32 of the rows, CRC-32 of the data chunk, each by one kernel over pieces and one that joins the pieces) and the file's bytes assembled in one buffer; the host only writes the file.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/read/stages/stages.hpp"

namespace bcu {

    namespace {

        constexpr int BLOCK = 65535;       // the largest stored block
        constexpr int PIECE = 4096;        // bytes a thread sums or checksums
        constexpr std::uint32_t POLY = 0xedb88320u;
        constexpr unsigned ADLER = 65521u;

        struct PngPlan {
            int width, height;
            std::uint64_t raw, blocks, idat_len;  // the rows' bytes (with the filter bytes), the stored blocks, the data chunk's length
            std::uint64_t idat_at, data_at, adler_at;  // where the chunk's length, its data (the zlib header) and its Adler-32 lie in the file
            std::uint64_t file;
        };

        __device__ __forceinline__ std::uint8_t shown(float x, float divisor) {
            const float v = fminf(fmaxf(x / divisor, 0.0f), 1.0f);
            return static_cast<std::uint8_t>(255.0f * powf(v, 1.0f / 2.2f) + 0.5f);
        }

        // The i-th byte of the rows: a row is a filter byte 0 and then the pixel's three channels.
        __device__ __forceinline__ std::uint8_t row_byte(const float4* pixels, int width, std::uint64_t i, float divisor) {
            const std::uint64_t stride = 1 + 3ull * static_cast<std::uint64_t>(width);
            const std::uint64_t y = i / stride, x = i % stride;
            if (x == 0) {
                return 0;
            }
            const float4 p = pixels[y * static_cast<std::uint64_t>(width) + (x - 1) / 3];
            const int c = static_cast<int>((x - 1) % 3);
            return shown(c == 0 ? p.x : c == 1 ? p.y : p.z, divisor);
        }

        __device__ __forceinline__ std::uint64_t where_in_file(const PngPlan& plan, std::uint64_t i) {
            return plan.data_at + 2 + (i / BLOCK + 1) * 5 + i;  // after the zlib header and the headers of the blocks up to this one
        }

        __global__ void rows_kernel(const float4* pixels, PngPlan plan, float divisor, std::uint8_t* file) {
            for (std::uint64_t i = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x; i < plan.raw; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
                file[where_in_file(plan, i)] = row_byte(pixels, plan.width, i, divisor);
            }
        }

        // The fixed parts of the file: signature, IHDR (with its CRC from the host: 13 bytes), the chunk's length and type, the zlib header, each block's header, the end chunk.
        __global__ void frame_kernel(PngPlan plan, const std::uint8_t* head, std::uint64_t head_bytes, std::uint8_t* file) {
            const std::uint64_t t = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x;
            if (t < head_bytes) {
                file[t] = head[t];
            }
            if (t < plan.blocks) {
                const std::uint64_t start = t * BLOCK;
                const std::uint64_t len = plan.raw - start < BLOCK ? plan.raw - start : BLOCK;
                std::uint8_t* h = file + plan.data_at + 2 + t * (5 + BLOCK);
                h[0] = t + 1 == plan.blocks ? 1 : 0;
                h[1] = static_cast<std::uint8_t>(len & 255);
                h[2] = static_cast<std::uint8_t>(len >> 8);
                h[3] = static_cast<std::uint8_t>(~len & 255);
                h[4] = static_cast<std::uint8_t>((~len >> 8) & 255);
            }
        }

        // Adler-32 by pieces: the piece's sum of bytes and its sum of j * byte (j from the piece's start).
        __global__ void adler_pieces(const float4* pixels, PngPlan plan, float divisor, unsigned long long* sums, unsigned long long* weighted) {
            const std::uint64_t piece = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x;
            const std::uint64_t pieces = (plan.raw + PIECE - 1) / PIECE;
            if (piece >= pieces) {
                return;
            }
            const std::uint64_t from = piece * PIECE, to = from + PIECE < plan.raw ? from + PIECE : plan.raw;
            unsigned long long s = 0, w = 0;
            for (std::uint64_t i = from; i < to; ++i) {
                const unsigned long long b = row_byte(pixels, plan.width, i, divisor);
                s += b;
                w += (i - from) * b;
            }
            sums[piece] = s;
            weighted[piece] = w;
        }

        // The pieces joined (one thread): A = 1 + sum d, B = n + n sum d - sum i d, both modulo 65521; written big-endian after the data.
        __global__ void adler_join(PngPlan plan, const unsigned long long* sums, const unsigned long long* weighted, std::uint8_t* file) {
            if (blockIdx.x != 0 || threadIdx.x != 0) {
                return;
            }
            const std::uint64_t pieces = (plan.raw + PIECE - 1) / PIECE;
            unsigned long long sd = 0, wi = 0;
            for (std::uint64_t c = 0; c < pieces; ++c) {
                sd += sums[c];
                wi = (wi + (c * PIECE % ADLER) * (sums[c] % ADLER) + weighted[c]) % ADLER;
            }
            const unsigned long long n = plan.raw % ADLER;
            const unsigned long long a = (1 + sd) % ADLER;
            const unsigned long long b = (n + n * (sd % ADLER) % ADLER + ADLER - wi) % ADLER;
            const std::uint32_t adler = static_cast<std::uint32_t>((b << 16) | a);
            std::uint8_t* at = file + plan.adler_at;
            at[0] = static_cast<std::uint8_t>(adler >> 24);
            at[1] = static_cast<std::uint8_t>(adler >> 16);
            at[2] = static_cast<std::uint8_t>(adler >> 8);
            at[3] = static_cast<std::uint8_t>(adler);
        }

        __device__ std::uint32_t crc_table_entry(std::uint32_t n) {
            std::uint32_t c = n;
            for (int k = 0; k < 8; ++k) {
                c = c & 1 ? POLY ^ (c >> 1) : c >> 1;
            }
            return c;
        }

        // The CRC-32 of a piece of the chunk (type and data), as zlib's crc32(0, piece).
        __global__ void crc_pieces(const std::uint8_t* file, std::uint64_t from, std::uint64_t bytes, std::uint32_t* crcs) {
            const std::uint64_t piece = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x;
            const std::uint64_t pieces = (bytes + PIECE - 1) / PIECE;
            if (piece >= pieces) {
                return;
            }
            const std::uint64_t a = piece * PIECE, b = a + PIECE < bytes ? a + PIECE : bytes;
            std::uint32_t c = 0xffffffffu;
            for (std::uint64_t i = a; i < b; ++i) {
                c = crc_table_entry((c ^ file[from + i]) & 255) ^ (c >> 8);
            }
            crcs[piece] = c ^ 0xffffffffu;
        }

        // zlib's crc32_combine: multiplication modulo the polynomial (reflected) and x^(2^k) by squaring.
        __device__ std::uint32_t multmodp(std::uint32_t a, std::uint32_t b) {
            std::uint32_t m = 1u << 31, p = 0;
            for (;;) {
                if (a & m) {
                    p ^= b;
                    if ((a & (m - 1)) == 0) {
                        break;
                    }
                }
                m >>= 1;
                b = b & 1 ? (b >> 1) ^ POLY : b >> 1;
            }
            return p;
        }

        __global__ void crc_join(std::uint64_t bytes, const std::uint32_t* crcs, std::uint64_t tail_at, std::uint8_t* file) {
            if (blockIdx.x != 0 || threadIdx.x != 0) {
                return;
            }
            std::uint32_t x2n[32];
            x2n[0] = 1u << 30;
            for (int k = 1; k < 32; ++k) {
                x2n[k] = multmodp(x2n[k - 1], x2n[k - 1]);
            }
            const std::uint64_t pieces = (bytes + PIECE - 1) / PIECE;
            std::uint32_t crc = crcs[0];
            for (std::uint64_t c = 1; c < pieces; ++c) {
                const std::uint64_t len2 = c + 1 == pieces ? bytes - c * PIECE : PIECE;
                std::uint32_t p = 1u << 31;  // x^0
                std::uint64_t n = len2;
                int k = 3;  // x^(8 len2): the squares start at x^8
                while (n) {
                    if (n & 1) {
                        p = multmodp(x2n[k & 31], p);
                    }
                    n >>= 1;
                    ++k;
                }
                crc = multmodp(p, crc) ^ crcs[c];
            }
            std::uint8_t* at = file + tail_at;
            at[0] = static_cast<std::uint8_t>(crc >> 24);
            at[1] = static_cast<std::uint8_t>(crc >> 16);
            at[2] = static_cast<std::uint8_t>(crc >> 8);
            at[3] = static_cast<std::uint8_t>(crc);
        }

        std::uint32_t crc32_host(const std::uint8_t* data, std::size_t n) {
            std::uint32_t c = 0xffffffffu;
            for (std::size_t i = 0; i < n; ++i) {
                std::uint32_t t = (c ^ data[i]) & 255;
                for (int k = 0; k < 8; ++k) {
                    t = t & 1 ? POLY ^ (t >> 1) : t >> 1;
                }
                c = t ^ (c >> 8);
            }
            return c ^ 0xffffffffu;
        }

        void put32(std::vector<std::uint8_t>& v, std::uint32_t x) {
            for (int s = 24; s >= 0; s -= 8) {
                v.push_back(static_cast<std::uint8_t>(x >> s));
            }
        }

    }  // namespace

    void write_png_from_card(const std::string& path, const float4* pixels, int width, int height, float divisor, cudaStream_t stream) {
        PngPlan plan{};
        plan.width = width;
        plan.height = height;
        plan.raw = static_cast<std::uint64_t>(height) * (1 + 3ull * static_cast<std::uint64_t>(width));
        plan.blocks = (plan.raw + BLOCK - 1) / BLOCK;
        plan.idat_len = 2 + plan.blocks * 5 + plan.raw + 4;
        // The head: signature, IHDR chunk (length, type, 13 bytes, CRC), the data chunk's length and type.
        std::vector<std::uint8_t> head = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
        put32(head, 13);
        const std::size_t ihdr_type = head.size();
        for (const char c : std::string("IHDR")) {
            head.push_back(static_cast<std::uint8_t>(c));
        }
        put32(head, static_cast<std::uint32_t>(width));
        put32(head, static_cast<std::uint32_t>(height));
        for (const std::uint8_t b : {8, 2, 0, 0, 0}) {
            head.push_back(b);
        }
        put32(head, crc32_host(head.data() + ihdr_type, head.size() - ihdr_type));
        plan.idat_at = head.size();
        put32(head, static_cast<std::uint32_t>(plan.idat_len));
        for (const char c : std::string("IDAT")) {
            head.push_back(static_cast<std::uint8_t>(c));
        }
        head.push_back(0x78);  // the zlib header: deflate, 32 KB window, no preset dictionary, fastest level
        head.push_back(0x01);
        plan.data_at = head.size() - 2;
        plan.adler_at = plan.data_at + 2 + plan.blocks * 5 + plan.raw;
        const std::uint64_t crc_at = plan.adler_at + 4;
        plan.file = crc_at + 4 + 12;
        std::vector<std::uint8_t> tail;  // the end chunk: length 0, IEND, its CRC
        put32(tail, 0);
        for (const char c : std::string("IEND")) {
            tail.push_back(static_cast<std::uint8_t>(c));
        }
        put32(tail, crc32_host(tail.data() + 4, 4));

        std::uint8_t *file = nullptr, *head_dev = nullptr;
        unsigned long long *sums = nullptr, *weighted = nullptr;
        std::uint32_t* crcs = nullptr;
        const std::uint64_t raw_pieces = (plan.raw + PIECE - 1) / PIECE;
        const std::uint64_t crc_from = plan.idat_at + 4, crc_bytes = 4 + plan.idat_len;
        const std::uint64_t crc_pieces_count = (crc_bytes + PIECE - 1) / PIECE;
        cudaMalloc(reinterpret_cast<void**>(&file), plan.file);
        cudaMalloc(reinterpret_cast<void**>(&head_dev), head.size() + tail.size());
        cudaMalloc(reinterpret_cast<void**>(&sums), raw_pieces * 8);
        cudaMalloc(reinterpret_cast<void**>(&weighted), raw_pieces * 8);
        cudaMalloc(reinterpret_cast<void**>(&crcs), crc_pieces_count * 4);
        cudaMemcpyAsync(head_dev, head.data(), head.size(), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(file + crc_at + 4, tail.data(), tail.size(), cudaMemcpyHostToDevice, stream);
        frame_kernel<<<static_cast<unsigned>((std::max<std::uint64_t>(plan.blocks, head.size()) + 255) / 256), 256, 0, stream>>>(plan, head_dev, head.size(), file);
        rows_kernel<<<static_cast<unsigned>(std::min<std::uint64_t>((plan.raw + 255) / 256, 1u << 20)), 256, 0, stream>>>(pixels, plan, divisor, file);
        adler_pieces<<<static_cast<unsigned>((raw_pieces + 127) / 128), 128, 0, stream>>>(pixels, plan, divisor, sums, weighted);
        adler_join<<<1, 1, 0, stream>>>(plan, sums, weighted, file);
        crc_pieces<<<static_cast<unsigned>((crc_pieces_count + 127) / 128), 128, 0, stream>>>(file, crc_from, crc_bytes, crcs);
        crc_join<<<1, 1, 0, stream>>>(crc_bytes, crcs, crc_at, file);
        std::vector<std::uint8_t> out(plan.file);
        cudaMemcpyAsync(out.data(), file, plan.file, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        cudaFree(file);
        cudaFree(head_dev);
        cudaFree(sums);
        cudaFree(weighted);
        cudaFree(crcs);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) {
            throw std::runtime_error("cannot write " + path);
        }
        std::fwrite(out.data(), 1, out.size(), f);
        std::fclose(f);
    }

}  // namespace bcu
