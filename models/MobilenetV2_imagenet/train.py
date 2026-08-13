import tensorflow as tf

# Download MobileNetV2 pretrained on ImageNet
model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    weights='imagenet',
    alpha=0.35,
    include_top=True
)

# Save the model
model.save('mobilenetv2_imagenet.keras')
print("Model saved to mobilenetv2_imagenet.keras")
