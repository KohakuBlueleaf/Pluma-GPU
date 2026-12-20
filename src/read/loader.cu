#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include <cuda_runtime.h>

#include "src/read/bcu/container.hpp"
#include "src/read/bcu/loader.hpp"

namespace bcu {

    namespace {

        void cuda_check(cudaError_t e, const char* what) {
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
            }
        }

        // The i-th value of a section as a signed 64-bit integer.
        __device__ long long value_at(const std::uint8_t* p, Type t, std::uint64_t i) {
            switch (t) {
                case Type::I8: return reinterpret_cast<const std::int8_t*>(p)[i];
                case Type::U8: return p[i];
                case Type::I16: return reinterpret_cast<const std::int16_t*>(p)[i];
                case Type::U16: return reinterpret_cast<const std::uint16_t*>(p)[i];
                case Type::I32: return reinterpret_cast<const std::int32_t*>(p)[i];
                case Type::U32: return reinterpret_cast<const std::uint32_t*>(p)[i];
                case Type::I64: return reinterpret_cast<const std::int64_t*>(p)[i];
                default: return static_cast<long long>(reinterpret_cast<const std::uint64_t*>(p)[i]);
            }
        }

        struct WalkArgs {
            const std::uint8_t* data;
            Type type;
            Ref ref;
            std::uint64_t elements;
            std::uint64_t cols;
            std::uint64_t rows;
            std::uint64_t target_rows;
            std::uint64_t owner_rows;
        };

        __global__ void walk_kernel(WalkArgs a, unsigned long long* bad, unsigned long long* first_bad) {
            for (std::uint64_t i = blockIdx.x * (std::uint64_t)blockDim.x + threadIdx.x; i < a.elements;
                 i += (std::uint64_t)gridDim.x * blockDim.x) {
                const long long v = value_at(a.data, a.type, i);
                bool ok = true;
                switch (a.ref) {
                    case Ref::INDEX: ok = v >= 0 && static_cast<std::uint64_t>(v) < a.target_rows; break;
                    case Ref::INDEX_OR_NEG: ok = v >= -1 && v < static_cast<long long>(a.target_rows); break;
                    case Ref::FLAG: ok = v == 0 || v == 1; break;
                    case Ref::FIRST:
                    case Ref::FIRST_LISTS: {
                        // rows owner + 1: the first value 0, never down, the last the row count of the list.
                        if (a.rows != a.owner_rows + 1) {
                            ok = false;
                        } else if (i == 0) {
                            ok = v == 0;
                        } else {
                            ok = value_at(a.data, a.type, i - 1) <= v;
                        }
                        if (i + 1 == a.elements) {
                            ok = ok && static_cast<std::uint64_t>(v) + (a.ref == Ref::FIRST_LISTS ? 1 : 0) == a.target_rows;
                        }
                        break;
                    }
                    default: break;
                }
                if (!ok) {
                    atomicAdd(bad, 1ull);
                    atomicMin(first_bad, static_cast<unsigned long long>(i));
                }
            }
        }

    }  // namespace

    void load_container(const std::string& path, int device, DeviceContainer* out) {
        const FileIndex idx = read_index(path);
        out->header = idx.header;
        out->entries = idx.entries;
        out->by_name = idx.by_name;
        cuda_check(cudaSetDevice(device), "cudaSetDevice");
        out->bytes = idx.header.file_bytes;
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&out->base), out->bytes), "cudaMalloc of the container");
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            throw std::runtime_error("cannot read " + path);
        }
        // The whole file in chunks: the header and the table too, so a file offset is a device offset.
        constexpr std::uint64_t CHUNK = 64ull << 20;
        std::uint8_t* staging = nullptr;
        cuda_check(cudaMallocHost(reinterpret_cast<void**>(&staging), CHUNK), "cudaMallocHost");
        std::uint64_t done = 0;
        while (done < out->bytes) {
            const std::uint64_t n = std::min(CHUNK, out->bytes - done);
            if (std::fread(staging, 1, n, f) != n) {
                std::fclose(f);
                cudaFreeHost(staging);
                throw std::runtime_error(path + ": the file is shorter than its header says");
            }
            cuda_check(cudaMemcpy(out->base + done, staging, n, cudaMemcpyHostToDevice), "cudaMemcpy to the device");
            done += n;
        }
        std::fclose(f);
        cudaFreeHost(staging);
    }

    void load_container_from_sink(Sink& sink, int device, DeviceContainer* out) {
        const Plan plan = plan_container(sink);
        out->header = plan.h;
        out->entries = plan.entries;
        out->by_name.clear();
        for (std::size_t i = 0; i < plan.entries.size(); ++i) {
            out->by_name[entry_name(plan.entries[i])] = static_cast<int>(i);
        }
        cuda_check(cudaSetDevice(device), "cudaSetDevice");
        out->bytes = plan.h.file_bytes;
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&out->base), out->bytes), "cudaMalloc of the container");
        cuda_check(cudaMemset(out->base, 0, out->bytes), "cudaMemset of the container");  // (the padding between sections reads as zeros, as the file's)
        cuda_check(cudaMemcpy(out->base, &plan.h, sizeof(Header), cudaMemcpyHostToDevice), "cudaMemcpy of the header");
        cuda_check(cudaMemcpy(out->base + plan.h.table_offset, plan.entries.data(), plan.entries.size() * sizeof(Entry), cudaMemcpyHostToDevice), "cudaMemcpy of the table");
        const auto& bufs = sink.all();
        cuda_check(cudaDeviceSynchronize(), "the card before the sections that live on it are copied");
        for (std::size_t i = 0; i < bufs.size(); ++i) {
            if (bufs[i]->device_bytes != 0) {
                // (made on the card in the container's layout: copied on the card, piece after piece)
                std::size_t at = 0;
                for (const auto& piece : bufs[i]->device) {
                    cuda_check(cudaMemcpy(out->base + plan.entries[i].offset + at, piece.ptr, piece.bytes, cudaMemcpyDeviceToDevice), "cudaMemcpy on the card of a section");
                    at += piece.bytes;
                }
            } else if (bufs[i]->size_bytes() != 0) {
                cuda_check(cudaMemcpy(out->base + plan.entries[i].offset, bufs[i]->data(), bufs[i]->size_bytes(), cudaMemcpyHostToDevice), "cudaMemcpy of a section");
            }
        }
    }

    namespace {
        void realize_from_card(Buf& b) {
            cuda_check(cudaDeviceSynchronize(), "the card before a section is brought down");
            b.bytes.assign(b.device_bytes, 0);
            std::size_t at = 0;
            for (const auto& piece : b.device) {
                cuda_check(cudaMemcpy(b.bytes.data() + at, piece.ptr, piece.bytes, cudaMemcpyDeviceToHost), "cudaMemcpy of a section to the host");
                at += piece.bytes;
            }
            b.used = b.device_bytes;
            b.device.clear();
            b.device_bytes = 0;
        }
        struct HookSetter {
            HookSetter() { realize_host_hook = realize_from_card; }
        } hook_setter;
    }  // namespace

    void free_container(DeviceContainer* c) {
        if (c->base != nullptr) {
            cudaFree(c->base);
            c->base = nullptr;
        }
    }

    std::vector<std::uint8_t> download_section(const DeviceContainer& c, int i) {
        const Entry& e = c.entries[static_cast<std::size_t>(i)];
        std::vector<std::uint8_t> out(e.bytes);
        if (!out.empty()) {
            cuda_check(cudaMemcpy(out.data(), c.base + e.offset, e.bytes, cudaMemcpyDeviceToHost),
                       "cudaMemcpy to the host");
        }
        return out;
    }

    RangeResult walk_ranges(const DeviceContainer& c, int i) {
        const Entry& e = c.entries[static_cast<std::size_t>(i)];
        RangeResult r;
        const Ref ref = static_cast<Ref>(e.ref);
        if (ref == Ref::NONE) {
            r.rule = "no reference";
            return r;
        }
        WalkArgs a{};
        a.data = c.base + e.offset;
        a.type = e.type;
        a.ref = ref;
        a.elements = e.rows * e.cols;
        a.cols = e.cols;
        a.rows = e.rows;
        a.target_rows = e.target ? c.entries[e.target - 1].rows : 0;
        a.owner_rows = e.owner ? c.entries[e.owner - 1].rows : 0;
        switch (ref) {
            case Ref::INDEX: r.rule = "0 <= v < rows(" + entry_name(c.entries[e.target - 1]) + ")"; break;
            case Ref::INDEX_OR_NEG: r.rule = "-1 <= v < rows(" + entry_name(c.entries[e.target - 1]) + ")"; break;
            case Ref::FLAG: r.rule = "v in {0, 1}"; break;
            default:
                r.rule = std::string(ref == Ref::FIRST_LISTS ? "first of lists: " : "first: ") + "rows = rows(" + entry_name(c.entries[e.owner - 1]) + ") + 1, 0, never down, ends at rows(" +
                         entry_name(c.entries[e.target - 1]) + ")";
                break;
        }
        r.values = a.elements;
        if (a.elements == 0) {
            // A first array has at least its 0 (rows owner + 1); an empty one is wrong unless owner has -1 rows.
            if (ref == Ref::FIRST || ref == Ref::FIRST_LISTS) {
                r.bad = 1;
                r.first_bad = 0;
            }
            return r;
        }
        unsigned long long* d = nullptr;
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&d), 2 * sizeof(unsigned long long)), "cudaMalloc");
        unsigned long long init[2] = {0ull, ~0ull};
        cuda_check(cudaMemcpy(d, init, sizeof init, cudaMemcpyHostToDevice), "cudaMemcpy");
        const int blocks = static_cast<int>(std::min<std::uint64_t>((a.elements + 255) / 256, 4096));
        walk_kernel<<<blocks, 256>>>(a, d, d + 1);
        cuda_check(cudaGetLastError(), "the range walk");
        unsigned long long out[2];
        cuda_check(cudaMemcpy(out, d, sizeof out, cudaMemcpyDeviceToHost), "cudaMemcpy");
        cudaFree(d);
        r.bad = out[0];
        r.first_bad = out[1];
        return r;
    }

}  // namespace bcu
