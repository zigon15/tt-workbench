// SPDX-License-Identifier: Apache-2.0
// Host-only selection checks. No device or simulator is needed.
#include <ttnn/operations/conv/conv2d/halo_segments.hpp>

#include <stdexcept>

int main() {
    using ttnn::operations::conv::needs_image_segments;
    const std::array<uint32_t, 4> pad{2, 1, 2, 1};
    const std::array<uint32_t, 2> unit{1, 1};
    // All output positions fit in one tile: the span covers the entire batch.
    if (needs_image_segments(3, 85, 257, 2, 1, {}, unit) ||
        !needs_image_segments(2, 128, 256, 2, 1, {}, unit)) {
        throw std::runtime_error("Expected 65,535 pages to fit and 65,536 to require segments");
    }
    if (!needs_image_segments(3, 224, 224, 11, 11, pad, unit) ||
        !needs_image_segments(3, 224, 224, 7, 7, {3, 2, 3, 2}, unit)) {
        throw std::runtime_error("Expected a boundary-crossing halo");
    }
    if (needs_image_segments(1, 224, 224, 11, 11, pad, unit) ||
        needs_image_segments(3, 224, 224, 8, 8, pad, unit) ||
        needs_image_segments(3, 224, 224, 11, 11, pad, {2, 1}) ||
        needs_image_segments(3, 64, 64, 11, 11, pad, unit) ||
        needs_image_segments(3, 256, 256, 11, 11, pad, unit) ||
        needs_image_segments(3, 250, 250, 11, 11, pad, unit)) {
        throw std::runtime_error("Expected the ordinary convolution path");
    }
}
