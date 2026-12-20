// The first hits of the picture: for each pixel (in the pixel's own order) the piece row the camera's line through it meets first (-1: none) and the distance
// to it. A line depends on its pixel only, so it is traced once for a picture size; every camera line of every sample makes its first event from the pixel's entry.
// `order`: the camera's list, the pixel of the g-th camera line (the pixels whose first hit is a smooth material first, then the others, each part in the tiles' order).
#pragma once

namespace bcu {

    struct FirstHits {
        int* row;
        float* distance;
        int* order;
        int width, height;
    };

}  // namespace bcu
