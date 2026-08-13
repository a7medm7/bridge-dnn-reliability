"""Load pretrained DS-CNN (Keyword Spotting) reference model from MLPerf Tiny and convert to ONNX."""

import tf2onnx

# Convert TFLite float32 directly to ONNX
model_proto, _ = tf2onnx.convert.from_tflite(
    'kws_ref_model_float32.tflite',
    output_path='ds_cnn_kws.onnx'
)
print("Model saved to ds_cnn_kws.onnx")

