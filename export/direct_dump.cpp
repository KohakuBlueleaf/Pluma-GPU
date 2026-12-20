#include "direct_dump.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "bolt/backend/read/camera_read.hpp"

namespace exporter {

    namespace {
        struct Record {
            std::uint64_t key;
            float connected[3], mapped[3];
            std::int64_t counts[12];
        };
    }  // namespace

    void write_direct_dump(const std::string& path, const bolt::Reader& reader, const bolt::Carrier& carrier,
                           const bolt::CarryCamera& camera) {
        std::vector<Record> records;
        std::mutex lock;
        reader.direct_hook = [&](std::uint64_t key, const bolt::Colour& connected, const bolt::Colour& mapped,
                                  const std::array<long long, 12>& counts) {
            Record r{key, {connected.x, connected.y, connected.z}, {mapped.x, mapped.y, mapped.z}, {}};
            for (std::size_t k = 0; k < counts.size(); ++k) {
                r.counts[k] = counts[k];
            }
            const std::lock_guard<std::mutex> guard(lock);
            records.push_back(r);
        };
        bolt::lookup_render(reader, carrier, camera, 1, 1, bolt::PencilMode::RASTER);
        reader.direct_hook = nullptr;
        std::sort(records.begin(), records.end(), [](const Record& a, const Record& b) { return a.key < b.key; });
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            throw std::runtime_error("cannot write " + path);
        }
        const std::int64_t n = static_cast<std::int64_t>(records.size());
        std::fwrite(&n, sizeof n, 1, f);
        std::fwrite(records.data(), sizeof(Record), records.size(), f);
        std::fclose(f);
    }

}  // namespace exporter
