#include "bolt/frontend/handmade/product_slab.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

#include "diffuse_surface.hpp"

namespace bolt {

    using namespace detail;

    HandmadeCell diffuse_slab_with_product(Vec3 half, int n, int K, int face, Colour rho,
                                           const FieldBuildCounts& passage) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        // The product: the irradiance of each piece, E = (the in-flux of the piece) /
        // area.
        Callback irradiance;
        irradiance.when = CallbackWhen::AFTER_SOLVE;
        irradiance.independent = true;
        irradiance.takes = {CallbackTakes::IN_FIELD};
        irradiance.products = {"irradiance"};
        irradiance.run = [box](CellVectors& v) {
            const CellEntries& e = box->entries;
            std::vector<Colour> E(e.pieces.size());
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const EntryGroup g = e.in_group[p];
                Colour sum{};
                for (int k = 0; k < g.count; ++k) {
                    sum = sum + v.in_field[static_cast<std::size_t>(g.first + k)];
                }
                E[p] = (1.0 / e.pieces[p].area) * sum;
            }
            (*v.products)["irradiance"] = std::move(E);
        };
        h.cell.callbacks.add("irradiance", irradiance);
        const int product = 0;  // the index of "irradiance" in product_names()
        const RayPart rays = diffuse_rays(box, rho, product, true);
        h.cell.rays = rays;
        h.cell.declaration.content = content_id(4, *box, rho, 0.0);
        h.cell.declaration.gives = Gives::BOTH;
        h.cell.callbacks.express = [box, rays, rho, passage](const CellEntries& e) {
            box->rebind(e);
            return diffuse_field(*box, rays, rho, passage, e, nullptr);
        };
        h.cell.field = diffuse_field(*box, rays, rho, passage, h.entries, &h.field_rays);
        return h;
    }

}  // namespace bolt
