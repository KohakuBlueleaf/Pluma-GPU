// check_bcu FILE.bcu [--device=N]: loads the container on the device, copies every section back and compares it
// with the file's bytes, and walks every reference array for range. One line per section.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "bcu/container.hpp"
#include "bcu/loader.hpp"

int main(int argc, char** argv) {
    std::string path;
    int device = 0;
    for (int k = 1; k < argc; ++k) {
        if (std::strncmp(argv[k], "--device=", 9) == 0) {
            device = std::atoi(argv[k] + 9);
        } else {
            path = argv[k];
        }
    }
    if (path.empty()) {
        std::fprintf(stderr, "usage: check_bcu FILE.bcu [--device=N]\n");
        return 2;
    }
    try {
        bcu::DeviceContainer dc;
        bcu::load_container(path, device, &dc);
        int bad = 0;
        for (std::size_t i = 0; i < dc.entries.size(); ++i) {
            const bcu::Entry& e = dc.entries[i];
            const std::vector<std::uint8_t> back = bcu::download_section(dc, static_cast<int>(i));
            const std::vector<std::uint8_t> file = bcu::read_section(path, e);
            const bool same = back == file;
            const bcu::RangeResult r = bcu::walk_ranges(dc, static_cast<int>(i));
            const bool ok = same && r.bad == 0;
            std::printf("%-30s %-3s %10llu x %-3u %12llu B  device: %-4s range: %s%s\n", bcu::entry_name(e).c_str(), bcu::type_name(e.type),
                        static_cast<unsigned long long>(e.rows), e.cols, static_cast<unsigned long long>(e.bytes), same ? "same" : "BAD",
                        r.rule == "no reference" ? "-" : (r.bad == 0 ? "ok " : "BAD "),
                        r.rule == "no reference" ? "" : (r.rule + (r.bad ? " (" + std::to_string(r.bad) + " bad, first " + std::to_string(r.first_bad) + ")" : "")).c_str());
            bad += ok ? 0 : 1;
        }
        std::printf("%zu sections, %d bad\n", dc.entries.size(), bad);
        bcu::free_container(&dc);
        return bad == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "check_bcu: %s\n", e.what());
        return 3;
    }
}
