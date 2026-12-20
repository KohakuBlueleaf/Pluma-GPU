// The sources of the empty space, one class each (private to frontend/empty): what a
// line
// of the lamp side carries, what a connection of the read draws, and what the sink
// shows.
#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "bolt/frontend/empty/empty_space.hpp"
#include "bolt/xport/views.hpp"

namespace bolt {

    namespace empty_detail {

        // The scene's bounding sphere.
        struct Sphere {
            Vec3 centre;
            Real radius = 0.0;
        };

        // A source of the empty space.
        class Item {
        public:
            virtual ~Item() = default;
            // The power it emits, a channel each.
            virtual Colour power() const = 0;
            // Export only: the source's parameters.
            virtual void describe(xport::SourceItemV*) const = 0;
            // One line of the lamp side from the number pairs u (the place) and v (the
            // direction). Its weight is a colour share: its expectation is power() over
            // the sum of power()'s channels, so the cell sets the line's scale.
            virtual Line emit(Vec2 u, Vec2 v) const = 0;
            // The source toward x for the pair u; the density is the source's own.
            virtual SourceToward toward(Vec3 x, Vec2 u) const = 0;
            // The radiance a line that leaves the scene along d finds, and the density
            // with which toward() would have drawn d (both 0 for a source no line
            // meets).
            virtual Colour seen(Vec3) const { return {}; }
            virtual Real density(Vec3) const { return 0.0; }
            virtual bool at_sink() const { return false; }
            // Whether it is an environment: a boundary value of the empty space whose field
            // form is the table's sink (Source::sky).
            virtual bool environment() const { return false; }
            // For an environment, its data as a SkyEnvironment (what seen() looks up); false for another source.
            virtual bool sky_environment(SkyEnvironment*) const { return false; }
            // Whether its lines are a pencil, and then the pencil.
            virtual bool pencil(SourcePencil*) const { return false; }
            // Whether its light is a list of pencils, and then the pencils: a delta in direction
            // is its one pencil; an environment is a regular lattice of parallel pencils
            // (`sky_d` > 0: 2 d^2 directions, equal in solid angle), none for sky_d 0 (the sampled sky, or its
            // lines in the comparison setting).
            virtual bool pencils(int sky_d, std::vector<SourcePencil>* out) const {
                (void)sky_d;
                SourcePencil one;
                if (pencil(&one)) {
                    out->push_back(std::move(one));
                    return true;
                }
                return false;
            }
        };

        std::unique_ptr<Item> make_item(const PointSource& s, const Sphere& scene);
        std::unique_ptr<Item> make_item(const SpotSource& s, const Sphere& scene);
        std::unique_ptr<Item> make_item(const DirectionalSource& s, const Sphere& scene);
        std::unique_ptr<Item> make_item(const ConstantEnvironment& s, const Sphere& scene);
        std::unique_ptr<Item> make_item(const EnvironmentMap& s, const Sphere& scene);

    }  // namespace empty_detail

}  // namespace bolt
