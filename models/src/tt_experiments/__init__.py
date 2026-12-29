"""Lightweight experiment catalogue. Import model code only inside workers."""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path


@dataclass(frozen=True)
class CapturePolicy:
    memory_gib: int = 3
    noc_program_count: int | None = None
    training_warning: str = ""
    serial_training: bool = False
    device_constants_gib: int | None = None
    full_inference_gib: int | None = None
    native_training_gib: int | None = None

    def inference_gib(self, *, size, precision, noc, options):
        if options.get("const_eval_cpu") is False and self.device_constants_gib:
            return self.device_constants_gib
        if noc and self.full_inference_gib:
            return self.full_inference_gib
        return self.memory_gib


class ResNet18Policy(CapturePolicy):
    def inference_gib(self, *, size, precision, noc, options):
        # 224px full traces peaked at 19.00 GiB with device constants and
        # 8.06 GiB without folding (8632dd43). Screening is much lighter.
        full_224 = noc and size == 224
        if options.get("const_eval_cpu") is False:
            if full_224:
                return 22
            return self.device_constants_gib or self.memory_gib
        folded = options.get("conv_multiply_fusion") and options.get("const_eval", True)
        if full_224 and not folded:
            return 9
        # BF16 folded 64px full traces peaked at 4.17 GiB (9866ef32).
        if size in (32, 64) and precision == "bfloat16" and folded:
            return 5
        return self.memory_gib


@dataclass(frozen=True)
class ModelSpec:
    title: str
    module: str
    class_name: str
    sizes: tuple[int, ...]
    channels: int | None = None  # Images use `size` as their spatial extent.
    tokens: int | None = None  # Sequences use `size` features per token.
    training_batch_size: int = 1
    backward_paths: tuple[str, ...] = ("native", "none")
    benchmark: bool = True
    training_help: str = "Record input and parameter gradients through the original model."
    policy: CapturePolicy = CapturePolicy()
    submodule: str | None = None
    standalone_diagnostic: bool = False

    @property
    def source(self):
        return Path(__file__).with_name(self.module + ".py")

    def input_shape(self, size, training):
        batch = self.training_batch_size if training else 1
        if self.tokens is not None:
            return (batch, self.tokens, size)
        return (batch, size) if self.channels is None else (batch, self.channels, size, size)

    def create(self, size):
        cls = getattr(import_module(f".{self.module}", __name__), self.class_name)
        if self.submodule:
            # Use the original initialisation and weights, but trace only this layer.
            return cls().get_submodule(self.submodule)
        if self.tokens is not None:
            return cls(size, self.tokens)
        return cls(size) if self.channels is None else cls()


def pointwise(title, cls, *, benchmark=True, native_training_gib=None):
    return ModelSpec(
        title,
        "cnn",
        cls,
        (8, 16, 32),
        channels=32,
        benchmark=benchmark,
        backward_paths=("native", "matmul", "none"),
        training_help="One convolution backward operation computes both input and weight gradients.",
        policy=CapturePolicy(
            native_training_gib=native_training_gib,
            training_warning=(
                "Native 1×1 backward can exceed the TT-Sim circular buffer limit. "
                "Choose matmul to decompose gradients or inference only to skip backward."
            ),
        ),
    )


MODELS = {
    "tiny_cnn": pointwise("Tiny CNN", "TinyCNN", native_training_gib=5),
    "tiny_mlp": ModelSpec("Tiny MLP", "tiny_mlp", "TinyMLP", (128, 32, 64)),
    "alexnet": ModelSpec(
        "AlexNet",
        "alexnet",
        "AlexNet",
        (224,),
        channels=3,
        policy=CapturePolicy(9, 8000, serial_training=True),
    ),
    "resnet18": ModelSpec(
        "ResNet-18",
        "resnet18",
        "ResNet18",
        (64, 32, 224),
        channels=3,
        training_batch_size=2,
        training_help="Train with two images. At 64×64 the last BatchNorm layers see eight values per channel.",
        policy=ResNet18Policy(
            6,
            8000,
            (
                "ResNet-18 backward is experimental on TT-Sim. At 32×32 the last BatchNorm "
                "layers have only two values per channel, which can amplify rounding errors."
            ),
            serial_training=True,
            # 224×224 device constant evaluation peaked at 8.11 GiB (6ed36642).
            device_constants_gib=9,
        ),
    ),
    "residual_cnn": ModelSpec(
        "Residual CNN",
        "residual_cnn",
        "ResidualCNN",
        (16, 8, 32),
        channels=32,
        policy=CapturePolicy(full_inference_gib=4, native_training_gib=5),
    ),
    "encoder_decoder_cnn": ModelSpec(
        "Encoder-decoder CNN",
        "encoder_decoder_cnn",
        "EncoderDecoderCNN",
        (32, 16, 64),
        channels=3,
        policy=CapturePolicy(full_inference_gib=4, native_training_gib=5),
    ),
    "simple_transformer": ModelSpec(
        "Simple Transformer",
        "transformers",
        "SimpleTransformer",
        (64, 32, 128),
        tokens=32,
        training_help="Encode 32 tokens with two attention heads. Size selects features per token.",
        policy=CapturePolicy(4, 8000),
    ),
    "vit": ModelSpec(
        "Vision Transformer (ViT)",
        "transformers",
        "VisionTransformer",
        (32,),
        channels=3,
        training_help="Classify an RGB image using 64 patches and two transformer blocks.",
        policy=CapturePolicy(4, 8000),
    ),
    "transformer_mlp": ModelSpec(
        "Simple Transformer · feed-forward block",
        "transformers",
        "SimpleTransformer",
        (64,),
        tokens=32,
        benchmark=False,
        submodule="block.mlp",
        training_help="Check both linear weight gradients around GELU with 32 tokens.",
        policy=CapturePolicy(5),
    ),
    "vit_mlp": ModelSpec(
        "ViT · feed-forward block",
        "transformers",
        "VisionTransformer",
        (64,),
        tokens=64,
        benchmark=False,
        submodule="blocks.1.mlp",
        training_help="Check both linear weight gradients around GELU with 64 tokens.",
        policy=CapturePolicy(5),
    ),
    "single_conv": pointwise("Single convolution", "SingleConv", benchmark=False),
    "bf16_roundtrip": ModelSpec(
        "BF16 rounding check",
        "roundtrip",
        "BF16Roundtrip",
        (32,),
        benchmark=False,
        standalone_diagnostic=True,
        training_help="Check explicit FP32 → BF16 → FP32 rounding in the output and gain gradient.",
    ),
    "resnet18_batchnorm": ModelSpec(
        "ResNet-18 · BatchNorm",
        "resnet18",
        "ResNet18",
        (8, 16),
        channels=64,
        training_batch_size=2,
        benchmark=False,
        submodule="layer1.0.bn1",
        training_help="Check BatchNorm outputs and input, scale and bias gradients without convolution.",
        policy=CapturePolicy(5),
    ),
    "resnet18_final_batchnorm": ModelSpec(
        "ResNet-18 · final BatchNorm",
        "resnet18",
        "ResNet18",
        (1, 2),
        channels=512,
        training_batch_size=2,
        benchmark=False,
        submodule="layer4.1.bn2",
        training_help="Check midpoint rounding with two values per channel at spatial size 1×1.",
        policy=CapturePolicy(5),
    ),
    "resnet18_maxpool": ModelSpec(
        "ResNet-18 · max pooling",
        "resnet18",
        "ResNet18",
        (16, 32),
        channels=64,
        training_batch_size=2,
        benchmark=False,
        submodule="maxpool",
        training_help="Check routing of input gradients through tied maxima. No parameters.",
        policy=CapturePolicy(5),
    ),
    "decoder_upsample": ModelSpec(
        "Encoder-decoder CNN · nearest upsampling",
        "encoder_decoder_cnn",
        "EncoderDecoderCNN",
        (8, 16, 32),
        channels=32,
        benchmark=False,
        submodule="decoder.0",
        training_help="Check input gradients through nearest-neighbour upsampling. No parameters.",
        policy=CapturePolicy(5),
    ),
    "resnet18_block": ModelSpec(
        "ResNet-18 · first residual block",
        "resnet18",
        "ResNet18",
        (8, 16),
        channels=64,
        training_batch_size=2,
        benchmark=False,
        submodule="layer1.0",
        training_help="Isolate two convolutions, BatchNorm, ReLU and the shortcut in layer1.0.",
        policy=CapturePolicy(6),
    ),
    "resnet18_transition": ModelSpec(
        "ResNet-18 · 128 to 256 channel block",
        "resnet18",
        "ResNet18",
        (8,),
        channels=128,
        training_batch_size=2,
        benchmark=False,
        submodule="layer3.0",
        training_help="Check the shared input to the stride-2 convolution and projection in layer3.0.",
        policy=CapturePolicy(8),
    ),
    "resnet18_transition_conv": ModelSpec(
        "ResNet-18 · stride-2 3×3 convolution",
        "resnet18",
        "ResNet18",
        (8,),
        channels=128,
        training_batch_size=2,
        benchmark=False,
        submodule="layer3.0.conv1",
        training_help="Isolate the 1152-row weight gradient before BatchNorm and ReLU.",
        policy=CapturePolicy(8),
    ),
    "resnet18_projection": ModelSpec(
        "ResNet-18 · stride-2 projection",
        "resnet18",
        "ResNet18",
        (2, 4),
        channels=256,
        training_batch_size=2,
        benchmark=False,
        submodule="layer4.0.downsample.0",
        training_help="Isolate the 256 → 512 channel projection and its transpose convolution.",
        policy=CapturePolicy(6),
    ),
    "resnet18_filter": ModelSpec(
        "ResNet-18 · input convolution",
        "resnet18",
        "ResNet18",
        (224,),
        channels=3,
        training_batch_size=2,
        benchmark=False,
        submodule="conv1",
        training_help="Check the 7×7 filter gradient without downstream normalisation.",
        policy=CapturePolicy(9, serial_training=True),
    ),
    "alexnet_filter": ModelSpec(
        "AlexNet · input convolution",
        "alexnet",
        "AlexNet",
        (224,),
        channels=3,
        benchmark=False,
        submodule="features.0",
        training_help="Check the 11×11 filter gradient without the downstream classifier.",
        policy=CapturePolicy(9, serial_training=True),
    ),
    "alexnet_classifier": ModelSpec(
        "AlexNet · output classifier",
        "alexnet",
        "AlexNet",
        (4096,),
        benchmark=False,
        submodule="classifier.5",
        training_help="Check the batch-one reduction for the 1,000 output bias gradients.",
        policy=CapturePolicy(9, serial_training=True),
    ),
    "batchnorm_check": ModelSpec(
        "BatchNorm statistics check",
        "batchnorm_check",
        "BatchNormCheck",
        (1,),
        channels=32,
        training_batch_size=2,
        backward_paths=("native",),
        benchmark=False,
        standalone_diagnostic=True,
        training_help="Compare two layers' saved statistics, updates, evaluation and native gradients.",
    ),
    "dynamic_mlp": ModelSpec(
        "Dynamic MLP",
        "dynamic_mlp",
        "DynamicMLP",
        (32, 64, 128),
        training_batch_size=32,
        benchmark=False,
        training_help="Branch on the input mean in Python. Use eager or regional execution.",
    ),
}


def benchmark_names():
    return [name for name, spec in MODELS.items() if spec.benchmark]


def make_model(name, size):
    return MODELS[name].create(size)
