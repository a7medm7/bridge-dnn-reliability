"""Load pretrained MobileNetV1 0.25 (Visual Wake Words) from MLPerf Tiny and convert to ONNX."""

import tf2onnx

# Convert TFLite float32 directly to ONNX
model_proto, _ = tf2onnx.convert.from_tflite(
    'vww_96_float.tflite',
    output_path='mobilenetv1_vww.onnx'
)
print("Model saved to mobilenetv1_vww.onnx")
