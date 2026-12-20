// Writing a container from a Sink, and reading one back on the host.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "src/read/bcu/format.hpp"
#include "src/read/bcu/sink.hpp"

namespace bcu {

    // The header and the table of the file the sink would make (and its `meta.spec`, added to the sink): each section's offset in the file.
    struct Plan {
        Header h{};
        std::vector<Entry> entries;
    };
    Plan plan_container(Sink& sink);

    // Writes every section of the sink, then `meta.spec` (the tab-separated documentation of each section).
    void write_container(const std::string& path, Sink& sink);

    // The header and the table of a file, and a section's bytes.
    struct FileIndex {
        Header header{};
        std::vector<Entry> entries;
        std::map<std::string, int> by_name;
    };
    FileIndex read_index(const std::string& path);
    std::vector<std::uint8_t> read_section(const std::string& path, const Entry& entry);

    std::string entry_name(const Entry& e);

}  // namespace bcu
