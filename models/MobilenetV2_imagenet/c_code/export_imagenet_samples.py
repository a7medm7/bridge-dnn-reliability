"""Export ImageNet validation samples as a C header file for MobileNetV2 inference."""

import numpy as np
from pathlib import Path
import tensorflow as tf

OUTPUT_PATH = Path(__file__).resolve().parent / "imagenet_test_data.h"
NUM_SAMPLES = 1

# Download a few ImageNet-compatible images using Keras preprocessing
# We use images from tf.keras.applications test utilities
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

# Load the MobileNetV2 model to verify predictions
model = tf.keras.applications.MobileNetV2(weights='imagenet')

# Use ImageNet validation images from tensorflow_datasets or generate representative samples
# Here we use sample images that ship with Keras documentation examples
import urllib.request
import json

# Download ImageNet class index
CLASS_INDEX_URL = "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
class_index_path = tf.keras.utils.get_file("imagenet_class_index.json", CLASS_INDEX_URL)
with open(class_index_path) as f:
    class_index = json.load(f)

# Use Keras built-in sample image (elephant)
img_path = tf.keras.utils.get_file(
    "elephant.jpg",
    "https://storage.googleapis.com/tensorflow/keras-applications/tests/elephant.jpg"
)

img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
img_array = tf.keras.preprocessing.image.img_to_array(img)
img_preprocessed = preprocess_input(img_array.copy())

# Get model prediction to find the correct label
pred = model.predict(np.expand_dims(img_preprocessed, axis=0), verbose=0)
top_class = np.argmax(pred[0])
decoded = decode_predictions(pred, top=1)[0][0]

images = [img_preprocessed]
labels = [int(top_class)]
label_names = [decoded[1]]
print(f"  Loaded elephant -> class {top_class} ({decoded[1]}, {decoded[2]:.2%})")

NUM_SAMPLES = len(images)
print(f"\nExporting {NUM_SAMPLES} samples...")

with open(OUTPUT_PATH, "w") as f:
    f.write("/* ImageNet test samples for MobileNetV2 - auto-generated */\n")
    f.write(f"/* {NUM_SAMPLES} samples, 224x224x3, float32, preprocessed [-1,1] */\n\n")
    f.write("#ifndef IMAGENET_TEST_DATA_H\n")
    f.write("#define IMAGENET_TEST_DATA_H\n\n")
    f.write(f"#define NUM_TEST_SAMPLES {NUM_SAMPLES}\n")
    f.write(f"#define NUM_CLASSES 1000\n\n")

    # Expected labels
    f.write(f"static const int expected_labels[{NUM_SAMPLES}] = {{\n  ")
    for i in range(NUM_SAMPLES):
        f.write(f"{labels[i]}")
        if i < NUM_SAMPLES - 1:
            f.write(", ")
    f.write("\n};\n\n")

    # Label names as comment
    f.write("/* Label names:\n")
    for i in range(NUM_SAMPLES):
        f.write(f"   Sample {i}: class {labels[i]} = {label_names[i]}\n")
    f.write("*/\n\n")

    # Image data as flat float arrays [224*224*3]
    IMG_SIZE = 224 * 224 * 3
    f.write(f"static const float test_images[{NUM_SAMPLES}][{IMG_SIZE}] = {{\n")
    for s in range(NUM_SAMPLES):
        print(f"  Writing sample {s}/{NUM_SAMPLES} (class {labels[s]}: {label_names[s]})...")
        f.write(f"  /* Sample {s}: label={labels[s]} ({label_names[s]}) */\n  {{")
        flat = images[s].flatten()
        for j, val in enumerate(flat):
            if val == 0.0:
                f.write("0")
            else:
                f.write(f"{val:.6f}f")
            if j < len(flat) - 1:
                f.write(",")
        f.write("}")
        if s < NUM_SAMPLES - 1:
            f.write(",")
        f.write("\n")
    f.write("};\n\n")
    f.write("#endif /* IMAGENET_TEST_DATA_H */\n")

print(f"Exported {NUM_SAMPLES} samples to {OUTPUT_PATH.name}")
