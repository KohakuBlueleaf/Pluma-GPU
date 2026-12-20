// The order the camera's lines are made in: tiles of 8 x 8 pixels (a tile row at a time, left to right, a tile row by row inside), so the lines a warp holds
// are neighbours on the screen. A line's number is its place in this order; the pixel (and with it the line's own random numbers) does not depend on it.
#pragma once
#include "src/read/physics/math.cuh"

namespace bcu {

    constexpr int TILE = 8;

    // The pixel (row-major index) of the g-th camera line of a width x height picture. The tiles at the right and the bottom edge are the pixels left.
    BCU_FN int tile_pixel(int g, int width, int height) {
        const int tile_row = g / (TILE * width);
        const int left = height - TILE * tile_row, rows = left < TILE ? left : TILE;
        const int r = g - tile_row * TILE * width;
        const int full = width / TILE;
        int x, y;
        if (r < full * rows * TILE) {
            const int tile = r / (rows * TILE), in = r - tile * rows * TILE;
            x = TILE * tile + in % TILE;
            y = in / TILE;
        } else {
            const int in = r - full * rows * TILE, edge = width - full * TILE;
            x = full * TILE + in % edge;
            y = in / edge;
        }
        return (TILE * tile_row + y) * width + x;
    }

}  // namespace bcu
