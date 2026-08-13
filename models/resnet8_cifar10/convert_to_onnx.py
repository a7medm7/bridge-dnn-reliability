"""Load pretrained ResNet-8 (CIFAR-10) from MLPerf Tiny and convert to ONNX."""

import tensorflow as tf
import tf2onnx

model = tf.keras.models.load_model('pretrainedResnet.h5')

# Convert to ONNX
spec = (tf.TensorSpec(model.input_shape, tf.float32, name="input"),)
model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, output_path="resnet8_cifar10.onnx")
print("Model saved to resnet8_cifar10.onnx")
