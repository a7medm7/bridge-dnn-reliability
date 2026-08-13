"""
ONNX Model Summary
------------------
For each model reports:
  - File size (bytes and MB)
  - #Params  = sum of element counts over all graph initializers
  - #Layers  = number of ONNX nodes that carry learned weights
                (Conv, Gemm, MatMul — same convention as the "28" you already
                 use for MobileNetV1; change WEIGHTED_OPS to include more if needed)
  - All nodes = total ONNX node count (for reference)

Convention used:  weighted layers only  (Conv + Gemm/MatMul)
Arithmetic check: Size >= 4 * #Params  (FP32 = 4 bytes/param)
"""

import os
import numpy as np
import onnx

ONNX_FILES = {
    "LeNet-MNIST":        "models/lenet_mnist/lenet_mnist.onnx",
    "ResNet-8-CIFAR10":   "models/resnet8_cifar10/resnet8_cifar10.onnx",
    "MobileNetV1-VWW":    "models/mobilenetv1_vww/mobilenetv1_vww.onnx",
    "MobileNetV2-ImgNet": "models/MobilenetV2_imagenet/mobilenetv2_imagenet.onnx",
    "AutoEncoder-AD":     "models/auto_encoder_ad/auto_encoder_ad.onnx",
    "DS-CNN-KWS":         "models/ds_cnn_kws/ds_cnn_kws_folded.onnx",
}

# Op-types that are counted as "weighted layers"
WEIGHTED_OPS = {"Conv", "Gemm", "MatMul", "ConvTranspose", "LSTM", "GRU", "RNN"}

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

header = f"{'Model':<22} {'File (KB)':>10} {'#Params':>12} {'>=4×Params?':>12} {'#WeightedLayers':>16} {'#AllNodes':>10}"
print(header)
print("-" * len(header))

for name, rel_path in ONNX_FILES.items():
    path = os.path.join(WORKSPACE, rel_path)

    if not os.path.exists(path):
        print(f"{name:<22}  FILE NOT FOUND: {path}")
        continue

    # ── file size ──────────────────────────────────────────────────────────
    size_bytes = os.path.getsize(path)
    size_kb    = size_bytes / 1024

    # ── load once ──────────────────────────────────────────────────────────
    model = onnx.load(path)
    graph = model.graph

    # ── #params: sum element counts of every initializer ──────────────────
    n_params = sum(int(np.prod(init.dims)) for init in graph.initializer)

    # ── #layers: ONNX nodes whose op_type is in WEIGHTED_OPS ──────────────
    n_weighted = sum(1 for n in graph.node if n.op_type in WEIGHTED_OPS)
    n_all      = len(graph.node)

    # ── arithmetic self-check ─────────────────────────────────────────────
    check = "✓" if size_bytes >= 4 * n_params else "✗ (WARN)"

    print(f"{name:<22} {size_kb:>10.1f} {n_params:>12,} {check:>12} {n_weighted:>16} {n_all:>10}")

print()
print("Convention : weighted layers = Conv / Gemm / MatMul / ConvTranspose / LSTM / GRU / RNN")
print("Size check : file_bytes >= 4 × #params  (FP32 = 4 bytes per parameter)")
