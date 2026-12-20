#include "src/read/bcu/container.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <fcntl.h>
#include <unistd.h>

namespace bcu {

    namespace {

        std::uint64_t align_up(std::uint64_t v) { return (v + ALIGN - 1) / ALIGN * ALIGN; }

        const char* ref_name(Ref r) {
            switch (r) {
                case Ref::NONE: return "none";
                case Ref::INDEX: return "index";
                case Ref::INDEX_OR_NEG: return "index_or_-1";
                case Ref::FIRST: return "first";
                case Ref::FIRST_LISTS: return "first_of_lists";
                default: return "flag";
            }
        }

    }  // namespace

    std::string entry_name(const Entry& e) { return std::string(e.name, strnlen(e.name, NAME_BYTES)); }

    Plan plan_container(Sink& sink) {
        if (!sink.has("meta.spec")) {
            // The documentation section, made last from every section's declaration.
            std::string spec;
            for (const auto& b : sink.all()) {
                spec += b->name + "\t" + type_name(b->type) + "\t" + std::to_string(b->cols) + "\t" + b->doc.shape + "\t" +
                        b->doc.meaning + "\t" + b->doc.unit + "\t" + b->doc.frame + "\t" + ref_name(b->doc.ref) + "\t" +
                        b->doc.target + "\t" + b->doc.owner + "\t" + b->doc.source + "\n";
            }
            Doc d;
            d.meaning = "the documentation of every section, one line each, tab separated: name, type, columns, rows, meaning, "
                        "unit, frame, reference kind, target, owner, CPU source";
            d.shape = "text";
            sink.text("meta.spec", spec, d);
        }

        const auto& bufs = sink.all();
        std::map<std::string, int> index;
        for (std::size_t i = 0; i < bufs.size(); ++i) {
            index[bufs[i]->name] = static_cast<int>(i);
        }
        std::vector<Entry> entries(bufs.size());
        std::uint64_t at = align_up(sizeof(Header) + bufs.size() * sizeof(Entry));
        for (std::size_t i = 0; i < bufs.size(); ++i) {
            const Buf& b = *bufs[i];
            Entry& e = entries[i];
            std::memset(&e, 0, sizeof e);
            if (b.name.size() >= NAME_BYTES) {
                throw std::logic_error("section name too long: " + b.name);
            }
            std::memcpy(e.name, b.name.data(), b.name.size());
            e.type = b.type;
            e.cols = static_cast<std::uint32_t>(b.cols);
            const std::uint64_t elements = b.size_bytes() / type_size(b.type);
            if (elements % static_cast<std::uint64_t>(b.cols) != 0) {
                throw std::logic_error("section " + b.name + ": the element count is not a multiple of its width");
            }
            e.rows = elements / static_cast<std::uint64_t>(b.cols);
            e.offset = at;
            e.bytes = b.size_bytes();
            e.ref = static_cast<std::uint32_t>(b.doc.ref);
            const auto link = [&](const std::string& name, const char* what) -> std::uint32_t {
                if (name.empty()) {
                    return 0;
                }
                const auto it = index.find(name);
                if (it == index.end()) {
                    throw std::logic_error("section " + b.name + ": " + what + " " + name + " does not exist");
                }
                return static_cast<std::uint32_t>(it->second + 1);
            };
            e.target = link(b.doc.target, "target");
            e.owner = link(b.doc.owner, "owner");
            if ((b.doc.ref == Ref::INDEX || b.doc.ref == Ref::INDEX_OR_NEG || b.doc.ref == Ref::FIRST || b.doc.ref == Ref::FIRST_LISTS) && e.target == 0) {
                throw std::logic_error("section " + b.name + ": a reference without a target");
            }
            if ((b.doc.ref == Ref::FIRST || b.doc.ref == Ref::FIRST_LISTS) && e.owner == 0) {
                throw std::logic_error("section " + b.name + ": a first array without an owner");
            }
            at = align_up(at + e.bytes);
        }
        Header h{};
        std::memcpy(h.magic, MAGIC, 8);
        h.version = VERSION;
        h.sections = static_cast<std::uint32_t>(bufs.size());
        h.table_offset = sizeof(Header);
        h.file_bytes = at;
        Plan plan;
        plan.h = h;
        plan.entries = std::move(entries);
        return plan;
    }

    void write_container(const std::string& path, Sink& sink) {
        for (const auto& b : sink.all()) {
            realize_host(*b);  // (a section that lives on the card is brought down for a file)
        }
        const Plan plan = plan_container(sink);
        const Header& h = plan.h;
        const std::vector<Entry>& entries = plan.entries;
        const auto& bufs = sink.all();
        // The file is made at its size (the padding between sections is then a hole, which reads as zeros) and the header, the table and the
        // sections are written at their offsets by several threads: a section is written in pieces of at most 32 MB, a piece a task.
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            throw std::runtime_error("cannot write " + path);
        }
        const auto put = [&](const void* data, std::uint64_t bytes, std::uint64_t offset) {
            const char* p = static_cast<const char*>(data);
            while (bytes > 0) {
                const ssize_t n = ::pwrite(fd, p, bytes, static_cast<off_t>(offset));
                if (n <= 0) {
                    throw std::runtime_error("cannot write " + path);
                }
                p += n;
                bytes -= static_cast<std::uint64_t>(n);
                offset += static_cast<std::uint64_t>(n);
            }
        };
        if (::ftruncate(fd, static_cast<off_t>(h.file_bytes)) != 0) {
            ::close(fd);
            throw std::runtime_error("cannot size " + path);
        }
        put(&h, sizeof h, 0);
        put(entries.data(), sizeof(Entry) * entries.size(), sizeof h);
        struct Piece {
            const std::uint8_t* data;
            std::uint64_t bytes, offset;
        };
        std::vector<Piece> pieces;
        constexpr std::uint64_t PIECE = 32ull << 20;
        for (std::size_t i = 0; i < bufs.size(); ++i) {
            for (std::uint64_t at_byte = 0; at_byte < bufs[i]->size_bytes(); at_byte += PIECE) {
                pieces.push_back({bufs[i]->data() + at_byte, std::min<std::uint64_t>(PIECE, bufs[i]->size_bytes() - at_byte), entries[i].offset + at_byte});
            }
        }
        std::atomic<std::size_t> next{0};
        std::atomic<bool> failed{false};
        const auto work = [&] {
            try {
                for (std::size_t k = next++; k < pieces.size(); k = next++) {
                    put(pieces[k].data, pieces[k].bytes, pieces[k].offset);
                }
            } catch (...) {
                failed = true;
            }
        };
        const unsigned threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < threads; ++t) {
            pool.emplace_back(work);
        }
        work();
        for (std::thread& t : pool) {
            t.join();
        }
        if (::close(fd) != 0 || failed) {
            throw std::runtime_error("cannot finish " + path);
        }
    }

    FileIndex read_index(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            throw std::runtime_error("cannot read " + path);
        }
        FileIndex out;
        if (std::fread(&out.header, sizeof(Header), 1, f) != 1 || std::memcmp(out.header.magic, MAGIC, 8) != 0 ||
            out.header.version != VERSION) {
            std::fclose(f);
            throw std::runtime_error(path + ": not a container of this version");
        }
        out.entries.resize(out.header.sections);
        std::fseek(f, static_cast<long>(out.header.table_offset), SEEK_SET);
        if (std::fread(out.entries.data(), sizeof(Entry), out.entries.size(), f) != out.entries.size()) {
            std::fclose(f);
            throw std::runtime_error(path + ": the section table is cut");
        }
        std::fclose(f);
        for (std::size_t i = 0; i < out.entries.size(); ++i) {
            out.by_name[entry_name(out.entries[i])] = static_cast<int>(i);
        }
        return out;
    }

    std::vector<std::uint8_t> read_section(const std::string& path, const Entry& entry) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            throw std::runtime_error("cannot read " + path);
        }
        std::vector<std::uint8_t> out(entry.bytes);
        std::fseek(f, static_cast<long>(entry.offset), SEEK_SET);
        if (!out.empty() && std::fread(out.data(), 1, out.size(), f) != out.size()) {
            std::fclose(f);
            throw std::runtime_error(path + ": a section is cut");
        }
        std::fclose(f);
        return out;
    }

}  // namespace bcu
