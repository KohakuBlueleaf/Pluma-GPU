// An environment map (docs/implementation.md 4.1): the radiance that reaches the scene
// from every direction, given as a table by direction and held as it is given: one
// radiance a pixel, constant over the pixel's solid angle. Looking up a direction and
// drawing one by the table's own luminance are the same function of the same pixels, so
// the line that reaches the sink and the connection that draws the map agree exactly.
#pragma once

#include "bolt/xport/access.hpp"
#include <vector>

#include "bolt/core/colour.hpp"

namespace bolt {

    // The table. `width` x `height` pixels of linear rgb, rows from the top: row j
    // holds
    // the polar angles from the +y axis, pi j / height to pi (j + 1) / height; column i
    // holds the azimuths 2 pi i / width to 2 pi (i + 1) / width of the angle phi =
    // atan2(z, x) taken in [0, 2 pi). The value of a pixel is the radiance seen when
    // looking ALONG a direction of the pixel (a line that leaves the scene along d
    // finds radiance(d)). The image arrives as an array; no file format is read here.
    class EnvironmentMap {
        friend struct xport::Access;
    public:
        // Throws std::invalid_argument for a size below 1, an array that is not 3 x
        // width x height, or a value below 0.
        EnvironmentMap(int width, int height, std::vector<Real> rgb);

        // A direction drawn from the map and what it carries.
        struct Draw {
            Vec3 direction{};
            Colour radiance{};
            // The density per solid angle with which the direction was drawn.
            Real density = 0.0;
        };

        // The radiance seen looking along the unit direction d.
        Colour radiance(Vec3 d) const;
        // A direction drawn with a probability proportional to a pixel's luminance
        // times
        // its solid angle, uniform in the pixel's solid angle: u.x chooses the row (and
        // places the draw in it), u.y the column given the row (and places it there).
        Draw draw(Vec2 u) const;
        // The density per solid angle with which draw() draws the pixel that holds d
        // (0 for a pixel of no luminance).
        Real density(Vec3 d) const;
        // The integral of the radiance over the sphere of directions, a channel each
        // (exact for the table), and the integral of the luminance.
        Colour integral() const { return integral_; }
        Real luminance_integral() const { return luminance_integral_; }

        // The table as it is held (the same pixels radiance() looks up).
        const std::vector<Colour>& pixels() const { return pixel_; }

        int width() const { return width_; }
        int height() const { return height_; }
        // The solid angle of one pixel of row j.
        Real pixel_solid_angle(int row) const;

    private:
        int width_, height_;
        std::vector<Colour> pixel_;
        // The marginal over rows and the conditional over columns of the luminance
        // times
        // the solid angle, as cumulative sums from 0 to 1.
        std::vector<Real> row_cdf_, column_cdf_;
        std::vector<Real> row_weight_;
        Colour integral_{};
        Real luminance_integral_ = 0.0;
    };

}  // namespace bolt
