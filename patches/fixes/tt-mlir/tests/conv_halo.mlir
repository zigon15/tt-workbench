// Run with ttmlir-opt --split-input-file --ttir-to-ttnn-backend-pipeline="mock-system-desc-arch=blackhole optimization-level=2 compute-cfg-math-fidelity=hifi4 compute-cfg-fp32-dest-acc-en=true"
// The output grid is 11x11 per image. Separate the single-image control from
// the three-image gradient so validation failures can be attributed to each.
func.func @single_image(%x: tensor<224x224x1x1xbf16>, %dy: tensor<64x1x55x55xbf16>) -> tensor<11x11x1x64xbf16> {
  %0 = "ttir.conv2d"(%x, %dy) <{
    batch_dim = 2 : i64, channel_dim = 3 : i64, height_dim = 0 : i64, width_dim = 1 : i64,
    dilation = array<i32: 4, 4>, stride = array<i32: 1, 1>,
    padding = array<i32: 2, 2, 1, 1>, groups = 1 : i32
  }> : (tensor<224x224x1x1xbf16>, tensor<64x1x55x55xbf16>) -> tensor<11x11x1x64xbf16>
  return %0 : tensor<11x11x1x64xbf16>
}

// -----

func.func @cross_image(%x: tensor<224x224x3x1xbf16>, %dy: tensor<64x1x55x55xbf16>) -> tensor<11x11x3x64xbf16> {
  %0 = "ttir.conv2d"(%x, %dy) <{
    batch_dim = 2 : i64, channel_dim = 3 : i64, height_dim = 0 : i64, width_dim = 1 : i64,
    dilation = array<i32: 4, 4>, stride = array<i32: 1, 1>,
    padding = array<i32: 2, 2, 1, 1>, groups = 1 : i32
  }> : (tensor<224x224x3x1xbf16>, tensor<64x1x55x55xbf16>) -> tensor<11x11x3x64xbf16>
  return %0 : tensor<11x11x3x64xbf16>
}
