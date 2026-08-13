"""Load pretrained Auto-Encoder (Anomaly Detection) reference model from MLPerf Tiny and convert to ONNX."""

import tf2onnx

# Convert TFLite float32 directly to ONNX
model_proto, _ = tf2onnx.convert.from_tflite(
    'ad01_fp32.tflite',
    output_path='auto_encoder_ad.onnx'
)
print("Model saved to auto_encoder_ad.onnx")

