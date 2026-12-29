// Host diagnostic for test_conv_halo_single.py. Include the pinned implementation
// to query its private preparation config before any transfer to the mock device.
#include <ttnn/operations/conv/conv2d/prepare_conv2d_weights.cpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace conv = ttnn::operations::conv;
using namespace tt::tt_metal;
using conv::Conv2dSliceConfig;
using SliceType = Conv2dSliceConfig::SliceType;
using Device = distributed::MeshDevice;

struct Case {
    uint32_t kernel, size, dilation, channels, slices;
    Layout layout;
    uint32_t reader_channels;
    std::array<uint32_t, 4> padding{};
    SliceType axis = SliceType::DRAM_HEIGHT;
};

auto prepare(Device* device, const Case& test) {
    conv::Conv2dConfig config;
    config.weights_dtype = DataType::BFLOAT16;
    config.act_block_h_override = 1024;
    config.enable_kernel_stride_folding = false;
    config.config_tensors_in_dram = true;
    ttnn::DeviceComputeKernelConfig compute{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4, .math_approx_mode = false,
        .fp32_dest_acc_en = true, .packer_l1_acc = true};
    return conv::conv2d::setup_conv_prep_config(
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}, test.layout,
        test.channels, 64, 1, test.size, test.size, {test.kernel, test.kernel}, {1, 1}, test.padding,
        {test.dilation, test.dilation}, false, 1, device, config, compute, DataType::BFLOAT16, DataType::BFLOAT16,
        Conv2dSliceConfig{test.axis, test.slices});
}

// Read the host-packed one-hot filters using the activation block dimensions
// from bce25f39. Each nonzero selects one input sample or a padding zero.
bool replay(const conv::conv2d::Conv2dWeightsBiasPrepConfig& params, bool reproduce) {
    constexpr int kernel = 55, channels = 64, size = 224, output = 11;
    constexpr int stick = 8, block = 14 * 32;
    constexpr int positions[] = {0, 8, 15, 23, 31, 39, 46, 54};
    const auto padded = params.input_channels_alignment;
    if (padded != stick) {
        throw std::runtime_error("Expected eight channels per input stick");
    }
    std::vector<bfloat16> weights(channels * padded * kernel * kernel);
    for (int c = 0; c < channels; ++c) {
        weights[(c * padded * kernel + positions[c / 8]) * kernel + positions[c % 8]] = bfloat16(1.f);
    }
    ttnn::Tensor host(HostBuffer(std::move(weights)), Shape{channels, padded, kernel, kernel},
                      DataType::BFLOAT16, Layout::ROW_MAJOR);
    auto packed = conv::conv2d::convert_conv_weight_tensor_to_special_padding_tiled_layout(
        host, params.weight_block_h_ntiles, params.weight_block_w_ntiles);
    if (packed.padded_shape() != Shape{1, 1, kernel * params.weight_block_h_ntiles * 32, channels}) {
        throw std::runtime_error("Unexpected packed weight shape");
    }
    auto matrix = packed.to_vector<bfloat16>();
    std::array<int, channels> offsets;
    offsets.fill(-1);
    for (size_t i = 0; i < matrix.size(); ++i) {
        if (float(matrix[i]) == 0) {
            continue;
        }
        auto& offset = offsets[i % channels];
        if (float(matrix[i]) != 1 || offset != -1) {
            throw std::runtime_error("Not one-hot");
        }
        offset = i / channels;
    }
    auto sample = [](int y, int x, int r, int s) {
        y += 4 * r - 2;
        x += 4 * s - 2;
        return y < 0 || x < 0 || y >= size || x >= size ? 0 : (y * size + x) % 251 + 1;
    };
    int errors = 0, maximum = 0;
    int channel8 = 0, channel33 = 0;
    for (int c = 0; c < channels; ++c) {
        const int offset = offsets[c];
        if (offset < 0 || offset % stick) {
            throw std::runtime_error("Missing or misaligned tap");
        }
        const int r = offset / block, s = (offset % block) / stick;
        for (int y = 0; y < output; ++y) {
            for (int x = 0; x < output; ++x) {
                const int expected = sample(y, x, positions[c / 8], positions[c % 8]);
                const int actual = r < kernel && s < kernel ? sample(y, x, r, s) : 0;
                if (y == 0 && x == 0 && c == 8) {
                    channel8 = actual - expected;
                }
                if (y == 0 && x == 0 && c == 33) {
                    channel33 = actual - expected;
                }
                errors += actual != expected;
                maximum = std::max(maximum, std::abs(actual - expected));
            }
        }
    }
    std::cout << "packed rows=" << matrix.size() / channels << ", mismatches=" << errors
              << "/7744, max abs=" << maximum << std::endl;
    // The saved pytest failure reports infinite relative error at (0,0,0,8)
    // and the maximum absolute error at (0,0,0,33).
    if (reproduce) {
        return errors == 6493 && maximum == 251 && channel8 != 0 && channel33 == -251;
    }
    return errors == 0;
}

int main(int argc, char** argv) {
    const bool reproduce = argc == 2 && std::string_view(argv[1]) == "--reproduce";
    if (argc != 1 && !reproduce) {
        throw std::runtime_error("Usage: packing [--reproduce]");
    }
    if (!std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH")) {
        throw std::runtime_error("Requires P150 mock");
    }
    auto device = Device::create_unit_mesh(0);
    const Case cases[] = {
        // 32-wide output: no width rounding, padding or dilation required.
        {2, 33, 1, 1, 1, Layout::TILE, 32},
        {2, 33, 1, 1, 2, Layout::TILE, 8},
        {2, 33, 1, 1, 2, Layout::ROW_MAJOR, 8},
        {2, 33, 1, 32, 2, Layout::TILE, 32},
        // Channel alignment boundaries and a width-sliced 64-wide output.
        {5, 36, 1, 8, 2, Layout::TILE, 8},
        {5, 36, 1, 9, 2, Layout::TILE, 16},
        {5, 36, 1, 17, 2, Layout::TILE, 24},
        {5, 36, 1, 25, 2, Layout::TILE, 32},
        {2, 65, 1, 1, 2, Layout::TILE, 8, {}, SliceType::DRAM_WIDTH},
        // Automatic slice selection from the Python one-hot reproducer.
        {3, 16, 4, 1, 0, Layout::TILE, 32, {2, 1, 2, 1}},
        {55, 224, 4, 1, 0, Layout::TILE, 8, {2, 1, 2, 1}},
        {55, 224, 4, 1, 2, Layout::ROW_MAJOR, 8, {2, 1, 2, 1}},
    };
    bool ok = true;
    for (const auto& test : cases) {
        auto params = prepare(device.get(), test);
        if (params.input_parallel_config.value().shard_scheme != TensorMemoryLayout::HEIGHT_SHARDED ||
            params.enable_activation_reuse) {
            throw std::runtime_error("Unexpected convolution path");
        }
        const auto reader = tt::div_up(test.reader_channels * test.kernel, 32u);
        // The faulty block calculation assumes a full tile of channels per tap.
        const bool mismatch = reproduce && test.layout == Layout::TILE && test.reader_channels < 32;
        const auto expected = mismatch ? test.kernel : reader;
        std::cout << "kernel=" << test.kernel << " layout=" << test.layout << " channels=" << test.channels
                  << " axis=" << (test.axis == SliceType::DRAM_WIDTH ? "width" : "height")
                  << " requested slices=" << test.slices << " alignment=" << params.input_channels_alignment
                  << " block tiles=" << params.weight_block_h_ntiles << " reader=" << reader << std::endl;
        ok &= tt::round_up(test.channels, params.input_channels_alignment) == test.reader_channels;
        ok &= params.weight_block_h_ntiles == expected;
        if (test.kernel == 55) {
            ok &= replay(params, mismatch);
        }
    }
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
