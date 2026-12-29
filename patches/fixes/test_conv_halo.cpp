// Host-only regression for TT-NN's tiled convolution halo. No device or allocation.
#include <ttnn/operations/sliding_window/sliding_window.hpp>

#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace sw = ttnn::operations::sliding_window;

void check(const sw::SlidingWindowConfig& config, uint32_t height, uint32_t width,
           uint32_t expected_pages) {
    const auto output = config.get_output_shape();
    const auto shards = sw::generate_shard_boundaries(config);
    const auto pages = sw::generate_max_out_nsticks_per_core(shards);
    std::cout << config.batch_size << " x " << output[1] << " x " << output[2]
              << ": " << pages << " halo pages per core (max)\n";
    if (output[1] != height || output[2] != width || pages != expected_pages) {
        throw std::runtime_error("Unexpected output geometry or halo extent");
    }
}

int main() {
    // One tile of flattened output per core. A tile can cross an image boundary.
    sw::SlidingWindowConfig config{
        .batch_size = 3,
        .input_hw = {224, 224},
        .window_hw = {55, 55},
        .padding = {2, 1, 2, 1},
        .dilation_hw = {4, 4},
        .num_cores_nhw = 12,
        .core_range_set = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {11, 0})),
        .snap_to_tile = true,
    };
    check(config, 11, 11, 98960);  // TTNN Conv2d: top, bottom, left, right.
    auto reordered = config;
    reordered.padding = {2, 2, 1, 1};
    check(reordered, 12, 10, 98528);  // Historical query before TT-MLIR 09.

    config.batch_size = 1;
    config.num_cores_nhw = 4;
    config.core_range_set = tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {3, 0}));
    check(config, 11, 11, 49928);

    // Test the extent calculation on either side of the local CB counter limit.
    sw::SlidingWindowConfig boundary{.batch_size = 1, .input_hw = {255, 257}, .snap_to_tile = true};
    check(boundary, 255, 257, 65535);
    boundary.input_hw = {256, 256};
    check(boundary, 256, 256, 65536);
}
