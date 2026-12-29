"""Isolate a single native dilated Conv2d before any split or concatenation."""

import os

import pytest
import torch
import torch.nn.functional as F


def operands(kernel):
    # One nonzero dY per output channel makes every result one exact BF16
    # input sample or a padding zero. Include both boundaries and the interior.
    size = 4 * kernel + 4
    pixels = (torch.arange(size * size).reshape(1, 1, size, size) % 251 + 1).bfloat16()
    dy = torch.zeros(64, 1, kernel, kernel, dtype=torch.bfloat16)
    indices = torch.linspace(0, kernel - 1, 8).round().long()
    dy[torch.arange(64), 0, indices.repeat_interleave(8), indices.repeat(8)] = 1
    expected = F.conv2d(F.pad(pixels.float(), (2, 1, 2, 1)), dy.float(), dilation=4)
    return pixels, dy, expected.bfloat16()


@pytest.mark.parametrize("kernel", [3, 55])
def test_single_image_filter_gradient(kernel):
    pixels, dy, expected = operands(kernel)
    weight = torch.zeros(64, 1, 11, 11, requires_grad=True)
    output = F.conv2d(pixels.float(), weight, padding=2, stride=4)
    (gradient,) = torch.autograd.grad(output, weight, dy.transpose(0, 1).float())
    torch.testing.assert_close(expected.transpose(0, 1).float(), gradient, atol=0, rtol=0)


@pytest.mark.skipif(os.getenv("TEST_TTNN_HALO") != "1", reason="requires Blackhole TT-Sim")
@pytest.mark.parametrize("kernel", [3, 55])
def test_single_image_native_conv(kernel):
    import ttnn

    pixels, dy, expected = operands(kernel)
    size = pixels.shape[-1]
    device = ttnn.open_device(device_id=0)
    try:
        x = pixels.reshape(1, 1, size * size, 1)
        activation = ttnn.from_torch(
            x, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        torch.testing.assert_close(ttnn.to_torch(activation), x, atol=0, rtol=0)
        weights = ttnn.from_torch(dy, layout=ttnn.ROW_MAJOR_LAYOUT)
        torch.testing.assert_close(ttnn.to_torch(weights), dy, atol=0, rtol=0)
        kwargs = {
            "device": device,
            "in_channels": 1,
            "out_channels": 64,
            "batch_size": 1,
            "input_height": size,
            "input_width": size,
            "kernel_size": (kernel, kernel),
            "stride": (1, 1),
            "padding": (2, 1, 2, 1),
            "dilation": (4, 4),
            "groups": 1,
            "conv_config": ttnn.Conv2dConfig(
                weights_dtype=ttnn.bfloat16,
                act_block_h_override=1024,
                enable_kernel_stride_folding=False,
                config_tensors_in_dram=True,
            ),
            "compute_config": ttnn.init_device_compute_kernel_config(
                device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            ),
            "slice_config": ttnn.Conv2dSliceConfig(
                slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=0
            ),
        }
        prepared = ttnn.prepare_conv_weights(
            weight_tensor=weights,
            input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            input_layout=ttnn.TILE_LAYOUT,
            weights_format="OIHW",
            has_bias=False,
            input_dtype=ttnn.bfloat16,
            output_dtype=ttnn.bfloat16,
            **kwargs,
        )
        result = ttnn.conv2d(
            input_tensor=activation,
            weight_tensor=ttnn.to_device(prepared, device),
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **kwargs,
        )
        actual = ttnn.to_torch(result).reshape(1, 11, 11, 64)
        torch.testing.assert_close(actual, expected.permute(0, 2, 3, 1), atol=0, rtol=0)
    finally:
        ttnn.close_device(device)
