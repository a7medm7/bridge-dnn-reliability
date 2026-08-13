import tf2onnx
import tensorflow as tf

model = tf.keras.models.load_model('mobilenetv2_imagenet.keras')

# Convert to ONNX
spec = (tf.TensorSpec(model.input_shape, tf.float32, name="input"),)
output_path = "mobilenetv2_imagenet.onnx"

model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, output_path=output_path)
print(f"Model saved to {output_path}")
