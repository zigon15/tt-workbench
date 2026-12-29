// Blackhole P150 mock. Check the DRAM-height fallback from conv_halo.mlir.
// Compile as the TestOpModelLib translation unit in a disposable TT-MLIR tree.
#include "OpModelFixture.h"
#include "ttmlir/Dialect/TTNN/Utils/Conv2dConfigParams.h"
#include "ttmlir/OpModel/TTNN/TTNNOpModel.h"

namespace mlir::tt::ttnn::op_model {
class HaloMemoryTest : public OpModelFixture {};

TEST_F(HaloMemoryTest, SingleImageDramHeight) {
  const auto interleaved = TensorMemoryLayout::Interleaved;
  const llvm::SmallVector<int64_t> inputShape{1, 1, 224 * 224, 1};
  const llvm::SmallVector<int64_t> weightShape{64, 1, 55, 55};
  auto input = CreateTiledLayout(inputShape, BufferType::DRAM, interleaved);
  auto weight = CreateRowMajorLayout(weightShape, BufferType::SystemMemory,
                                     interleaved);
  auto output = CreateTiledLayout({1, 1, 121, 64}, BufferType::DRAM, interleaved);
  Conv2dConfigParams config;
  config.weightsDtype = ttcore::DataType::BFloat16;
  config.actBlockHOverride = 1024;
  config.enableKernelStrideFolding = false;
  config.configTensorsInDram = true;
  auto compute = DeviceComputeKernelConfigAttr::get(
      &context, MathFidelity::HiFi4, nullptr, builder.getBoolAttr(true),
      builder.getBoolAttr(true), nullptr);
  auto slice = Conv2dSliceConfigAttr::get(&context, Conv2dSliceType::DramHeight, 0);
  auto result = OpModel<Conv2dOp>::getOpConstraints(
      inputShape, input, weightShape, weight, std::nullopt, std::nullopt,
      1, 64, 1, 224, 224, {55, 55}, {1, 1}, {2, 1, 2, 1}, {4, 4}, 1,
      config.buildConv2dConfigAttr(&context), compute, slice, output);
  if (!result) {
    FAIL() << llvm::toString(result.takeError());
  }
  ASSERT_EQ(result->outputLayouts.size(), 1u);
  ExpectLayoutsEQ(output, result->outputLayouts.front());
  llvm::outs() << "L1 bytes per core: peak=" << result->peakL1MemorySize
               << ", scratch=" << result->cbL1PeakSize
               << ", tensors=" << result->tensorL1PeakSize << "\n";
  EXPECT_GT(result->peakL1MemorySize, 0u);
  // Usable bytes reported by TT-NN for this mock, before live allocations.
  EXPECT_LE(result->peakL1MemorySize, 1395712u);
}
} // namespace mlir::tt::ttnn::op_model
