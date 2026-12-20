#include "src/read/host/piece_keys.hpp"

#include <vector>

#include "src/read/host/device_memory.hpp"
#include "src/read/host/scene_view.hpp"

namespace bcu {

    void build_piece_keys(const DeviceContainer& c, SceneView* scene) {
        const auto piece_first = download_ints(c, "piece.first");
        const auto key = download_ints(c, "patchset.by_entry.key"), key_first = download_ints(c, "patchset.by_entry.key.first");
        const std::size_t cells = piece_first.size() - 1, rows = static_cast<std::size_t>(piece_first.back());
        // first[row + 1] counts the keys of the row; the sums are the places (the keys of a cell are the places key_first[cell] .. key_first[cell + 1], rows in order).
        std::vector<int> first(rows + 1, 0);
        for (std::size_t cell = 0; cell < cells; ++cell) {
            for (int k = key_first[cell]; k < key_first[cell + 1]; ++k) {
                ++first[static_cast<std::size_t>(piece_first[cell] + key[2 * static_cast<std::size_t>(k)]) + 1];
            }
        }
        first[0] = key_first[0];
        for (std::size_t row = 0; row < rows; ++row) {
            first[row + 1] += first[row];
        }
        int* d = device_array<int>(first.size());
        cudaMemcpy(d, first.data(), first.size() * sizeof(int), cudaMemcpyHostToDevice);
        scene->piece_key_first = d;
    }

}  // namespace bcu
