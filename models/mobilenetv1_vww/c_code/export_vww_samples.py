"""Export 1 Visual Wake Words test sample as a C header file for MobileNetV1 inference."""

import numpy as np
from pathlib import Path
import tensorflow as tf

OUTPUT_PATH = Path(__file__).resolve().parent / "vww_test_data.h"
NUM_SAMPLES = 1

VWW_CLASSES = ['no_person', 'person']

# Use Keras built-in sample image (contains a person — elephant rider)
img_path = tf.keras.utils.get_file(
    "elephant.jpg",
    "https://storage.googleapis.com/tensorflow/keras-applications/tests/elephant.jpg"
)

img = tf.keras.preprocessing.image.load_img(img_path, target_size=(96, 96))
img_array = tf.keras.preprocessing.image.img_to_array(img).astype("float32") / 255.0

# Verify prediction with TFLite model
tflite_path = Path(__file__).resolve().parent.parent / "vww_96_float.tflite"
interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_data = np.expand_dims(img_array, axis=0)
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()
pred = interpreter.get_tensor(output_details[0]['index'])[0]
top_class = int(np.argmax(pred))
print(f"  Prediction: class {top_class} ({VWW_CLASSES[top_class]}, confidence={pred[top_class]:.4f})")

images = [img_array]
labels = [top_class]

with open(OUTPUT_PATH, "w") as f:
    f.write("/* Visual Wake Words test samples for MobileNetV1 - auto-generated */\n")
    f.write(f"/* {NUM_SAMPLES} samples, 96x96x3, float32, normalized [0,1] */\n\n")
    f.write("#ifndef VWW_TEST_DATA_H\n")
    f.write("#define VWW_TEST_DATA_H\n\n")
    f.write(f"#define NUM_TEST_SAMPLES {NUM_SAMPLES}\n")
    f.write(f"#define NUM_CLASSES 2\n\n")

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
        f.write(f"   Sample {i}: class {labels[i]} = {VWW_CLASSES[labels[i]]}\n")
    f.write("*/\n\n")

    # Image data as flat float arrays [96*96*3]
    IMG_SIZE = 96 * 96 * 3
    f.write(f"static const float test_images[{NUM_SAMPLES}][{IMG_SIZE}] = {{\n")
    for s in range(NUM_SAMPLES):
        f.write(f"  /* Sample {s}: label={labels[s]} ({VWW_CLASSES[labels[s]]}) */\n  {{")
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
    f.write("#endif /* VWW_TEST_DATA_H */\n")

print(f"Exported {NUM_SAMPLES} samples to {OUTPUT_PATH.name}")
