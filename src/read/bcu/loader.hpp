// The container on the device: one allocation holding every section at its file offset, and the walk that
// checks every reference array for range.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "src/read/bcu/format.hpp"
#include "src/read/bcu/sink.hpp"

namespace bcu {

    struct DeviceContainer {
        Header header{};
        std::vector<Entry> entries;
        std::map<std::string, int> by_name;
        // The allocation: file offset `o` is at `base + o`.
        std::uint8_t* base = nullptr;
        std::uint64_t bytes = 0;

        const std::uint8_t* section(int i) const { return base + entries[static_cast<std::size_t>(i)].offset; }
    };

    // Reads the file onto the device `device`. Throws std::runtime_error on a file or a CUDA error.
    void load_container(const std::string& path, int device, DeviceContainer* out);
    // The same from the sections of a sink, in memory: the layout of the file it would make (plan_container), each section copied to its place; no file is made.
    void load_container_from_sink(Sink& sink, int device, DeviceContainer* out);
    void free_container(DeviceContainer* c);

    // The bytes of a section, copied back.
    std::vector<std::uint8_t> download_section(const DeviceContainer& c, int i);

    // The result of the range walk of one section.
    struct RangeResult {
        std::uint64_t values = 0;  // checked
        std::uint64_t bad = 0;     // out of range
        std::uint64_t first_bad = ~0ull;  // element index of one of them
        std::string rule;          // what was checked
    };

    // Walks every value of the section on the device against its reference (none: the section is not walked).
    RangeResult walk_ranges(const DeviceContainer& c, int i);

}  // namespace bcu
