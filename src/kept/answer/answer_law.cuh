// Upload all immutable inputs of a cell once. Source arrays returned by
// rough_table_data and coat_table_data live for the lifetime of the host program.
#pragma once
#include "bolt/unified/answer_law_tables.hpp"

namespace bolt::law {
    template <class Copy> inline bool upload_tables(const Tables& host, View* device, Copy copy) {
        *device = host.view();
        if (!device->numbers) {
            return true;
        }
        if (!copy(device->numbers, host.numbers.size()) || !copy(device->materials, host.materials.size()) ||
            !copy(device->smooth, host.smooth.size())) {
            return false;
        }
        auto& r = device->rough;
        constexpr std::size_t square = nodes * nodes, cube = square * nodes;
        if (r.nodes && !(copy(r.a1, square) && copy(r.a5, square) && copy(r.mean1, nodes) && copy(r.mean5, nodes) &&
                         copy(r.cumulative, square) && copy(r.total, nodes))) {
            return false;
        }
        auto& c = device->coat;
        return !c.m1 || (copy(c.m1, cube) && copy(c.m5, cube) && copy(c.scatter, cube) && copy(c.diffuse, cube) &&
                         copy(c.lambert, square));
    }
}  // namespace bolt::law
