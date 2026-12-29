// Host-only TT-NN runtime oracle for OpModelTest.Conv2dPaddingOrder.
#include <ttnn/operations/conv/conv2d/conv2d_utils.hpp>
#include <ttnn/operations/sliding_window/sliding_window.hpp>

#include <iostream>
#include <stdexcept>

using Pair = std::array<uint32_t, 2>;
using Quad = std::array<uint32_t, 4>;

void check(std::variant<Pair, Quad> padding, Pair expected) {
    auto pads = ttnn::operations::sliding_window::get_pair_n4_padding(padding);
    auto [h, w] = ttnn::operations::conv::calculate_output_image_size(
        {32, 64}, {3, 3}, {1, 1}, pads, {1, 1});
    std::cout << h << " x " << w << "\n";
    if (Pair{h, w} != expected) {
        throw std::runtime_error("Unexpected TT-NN convolution shape");
    }
}

int main() {
    check(Quad{1, 0, 2, 0}, {31, 64});
    check(Quad{1, 2, 0, 0}, {33, 62});  // Reordered a second time.
    check(Quad{1, 1, 1, 1}, {32, 64});
    check(Pair{1, 2}, {32, 66});
}
