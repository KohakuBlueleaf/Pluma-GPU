#include "field_dump.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

#include "bolt/backend/read/camera_read.hpp"

namespace exporter {

    void write_field_dump(const std::string& path, const bolt::Reader& reader, const bolt::Carrier& carrier,
                          const bolt::CarryCamera& camera) {
        const bolt::LookupPicture pic = bolt::lookup_render(reader, carrier, camera, 1, 1, bolt::PencilMode::RASTER);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            throw std::runtime_error("cannot write " + path);
        }
        const std::int32_t head[2] = {pic.width, pic.height};
        std::fwrite(head, sizeof head, 1, f);
        for (int p = 0; p < pic.width * pic.height; ++p) {
            const float mean[3] = {pic.mean[3 * p], pic.mean[3 * p + 1], pic.mean[3 * p + 2]};
            const std::int32_t tail[2] = {pic.path[p], pic.cell[p]};
            std::fwrite(mean, sizeof mean, 1, f);
            std::fwrite(tail, sizeof tail, 1, f);
        }
        std::fclose(f);
    }

}  // namespace exporter
