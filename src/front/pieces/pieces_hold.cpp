// The numbered pieces the host made, held on the device as the device's own are (device_pieces.hpp).
#include "../device_steps.hpp"
#include "held_pieces.hpp"

namespace bolt {

    std::shared_ptr<HeldPieces> device_hold_pieces(const Interface& itf) {
        std::vector<int> face, part, iu, iv, polygon_first{0}, corner_first{0};
        std::vector<Real> area;
        std::vector<device_pieces::V2> corners;
        for (const PositionPiece& p : itf.pieces) {
            face.push_back(itf.face_index(p.cell, p.face));
            part.push_back(p.part);
            iu.push_back(p.iu);
            iv.push_back(p.iv);
            area.push_back(p.area);
            for (const Polygon& polygon : p.polygons) {
                for (const Vec2 v : polygon) {
                    corners.push_back({v.x, v.y});
                }
                corner_first.push_back(static_cast<int>(corners.size()));
            }
            polygon_first.push_back(static_cast<int>(corner_first.size()) - 1);
        }
        auto out = std::make_shared<HeldPieces>();
        out->count = static_cast<int>(itf.pieces.size());
        out->polygons = static_cast<int>(corner_first.size()) - 1;
        out->corners = static_cast<int>(corners.size());
        device_steps::Upload up;
        const std::size_t at_face = up.place(face), at_part = up.place(part), at_iu = up.place(iu),
                          at_iv = up.place(iv), at_area = up.place(area), at_twin = up.place(itf.twin),
                          at_polygon = up.place(polygon_first), at_corner = up.place(corner_first),
                          at_xy = up.place(corners);
        up.send(*out->block, out->stream, "the pieces up");
        char* b = out->block->data;
        out->at = {reinterpret_cast<int*>(b + at_face),
                   reinterpret_cast<int*>(b + at_part),
                   reinterpret_cast<int*>(b + at_iu),
                   reinterpret_cast<int*>(b + at_iv),
                   reinterpret_cast<Real*>(b + at_area),
                   reinterpret_cast<int*>(b + at_twin),
                   reinterpret_cast<int*>(b + at_polygon),
                   reinterpret_cast<int*>(b + at_corner),
                   reinterpret_cast<device_pieces::V2*>(b + at_xy)};
        out->wait();
        return out;
    }

}  // namespace bolt
