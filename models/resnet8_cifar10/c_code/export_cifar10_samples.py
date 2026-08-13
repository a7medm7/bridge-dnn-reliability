"""Export 1 CIFAR-10 test sample as a C header file for ResNet-8 inference."""

import numpy as np
from pathlib import Path
from tensorflow.keras.datasets import cifar10

OUTPUT_PATH = Path(__file__).resolve().parent / "cifar10_test_data.h"
NUM_SAMPLES = 1

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

(_, _), (x_test, y_test) = cifar10.load_data()
x_test = x_test.astype("float32") / 255.0
y_test = y_test.flatten()

with open(OUTPUT_PATH, "w") as f:
    f.write("/* CIFAR-10 test samples for ResNet-8 - auto-generated */\n")
    f.write(f"/* {NUM_SAMPLES} samples, 32x32x3, float32, normalized [0,1] */\n\n")
    f.write("#ifndef CIFAR10_TEST_DATA_H\n")
    f.write("#define CIFAR10_TEST_DATA_H\n\n")
    f.write(f"#define NUM_TEST_SAMPLES {NUM_SAMPLES}\n")
    f.write(f"#define NUM_CLASSES 10\n\n")

    # Expected labels
    f.write(f"static const int expected_labels[{NUM_SAMPLES}] = {{\n  ")
    for i in range(NUM_SAMPLES):
        f.write(f"{int(y_test[i])}")
        if i < NUM_SAMPLES - 1:
            f.write(", ")
    f.write("\n};\n\n")

    # Label names as comment
    f.write("/* Label names:\n")
    for i in range(NUM_SAMPLES):
        f.write(f"   Sample {i}: class {y_test[i]} = {CIFAR10_CLASSES[y_test[i]]}\n")
    f.write("*/\n\n")

    # Image data as flat float arrays [32*32*3]
    IMG_SIZE = 32 * 32 * 3
    f.write(f"static const float test_images[{NUM_SAMPLES}][{IMG_SIZE}] = {{\n")
    for s in range(NUM_SAMPLES):
        f.write(f"  /* Sample {s}: label={y_test[s]} ({CIFAR10_CLASSES[y_test[s]]}) */\n  {{")
        flat = x_test[s].flatten()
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
    f.write("#endif /* CIFAR10_TEST_DATA_H */\n")

print(f"Exported {NUM_SAMPLES} samples to {OUTPUT_PATH.name}")
