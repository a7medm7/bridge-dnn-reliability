"""Export 100 real MNIST test samples as a C header file with arrays."""

import numpy as np
from pathlib import Path
from tensorflow.keras.datasets import mnist

OUTPUT_PATH = Path(__file__).resolve().parent / "mnist_test_data.h"
NUM_SAMPLES = 10

(_, _), (x_test, y_test) = mnist.load_data()
x_test = x_test.astype("float32") / 255.0

with open(OUTPUT_PATH, "w") as f:
    f.write("/* Real MNIST test samples - auto-generated */\n")
    f.write(f"/* {NUM_SAMPLES} samples, 28x28x1, float32, normalized [0,1] */\n\n")
    f.write("#ifndef MNIST_TEST_DATA_H\n")
    f.write("#define MNIST_TEST_DATA_H\n\n")
    f.write(f"#define NUM_TEST_SAMPLES {NUM_SAMPLES}\n\n")

    # Expected labels
    f.write(f"static const int expected_labels[{NUM_SAMPLES}] = {{\n  ")
    for i in range(NUM_SAMPLES):
        f.write(f"{int(y_test[i])}")
        if i < NUM_SAMPLES - 1:
            f.write(", ")
        if (i + 1) % 20 == 0:
            f.write("\n  ")
    f.write("\n};\n\n")

    # Image data as flat float arrays
    f.write(f"static const float test_images[{NUM_SAMPLES}][28 * 28] = {{\n")
    for s in range(NUM_SAMPLES):
        if s % 100 == 0:
            print(f"  Exporting sample {s}/{NUM_SAMPLES}...")
        f.write(f"  /* Sample {s}: label={y_test[s]} */\n  {{")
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
    f.write("#endif /* MNIST_TEST_DATA_H */\n")

print(f"Exported {NUM_SAMPLES} samples to {OUTPUT_PATH.name}")
