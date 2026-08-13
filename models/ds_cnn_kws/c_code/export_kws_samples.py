"""Export 1 Keyword-Spotting test sample as a C header file for DS-CNN inference.

MLPerf Tiny's KWS reference model expects a [49, 10, 1] MFCC feature map
(49 time frames x 10 MFCC coefficients x 1 channel) as input, and predicts
one of 12 classes:
  0: _silence_, 1: _unknown_, 2: yes, 3: no, 4: up, 5: down,
  6: left, 7: right, 8: on, 9: off, 10: stop, 11: go

This mirrors models/mobilenetv1_vww/c_code/export_vww_samples.py: it loads
a real 1-second audio clip, computes the exact MFCC features the model was
trained on, verifies the prediction against the TFLite model, and dumps the
feature map + expected label as a C header.
"""

import numpy as np
from pathlib import Path
import tensorflow as tf

OUTPUT_PATH = Path(__file__).resolve().parent / "kws_test_data.h"
NUM_SAMPLES = 1

# MLPerf Tiny KWS training script (train.py) defines the label order as:
#   word_labels = ["Down", "Go", "Left", "No", "Off", "On", "Right",
#                  "Stop", "Up", "Yes", "Silence", "Unknown"]
KWS_CLASSES = [
    "down", "go", "left", "no", "off", "on",
    "right", "stop", "up", "yes", "_silence_", "_unknown_",
]

# --- 1. Get a real 1-second, 16kHz keyword audio clip -----------------------
# Google Speech Commands v2 is only published as a full archive (there is no
# per-file download endpoint), so fetch+extract the archive once (cached by
# keras under ~/.keras/datasets after the first run) and pick one "yes" clip
# from it.
archive_url = (
    "https://storage.googleapis.com/download.tensorflow.org/data/"
    "speech_commands_v0.02.tar.gz"
)
archive_path = tf.keras.utils.get_file(
    "speech_commands_v0.02.tar.gz",
    archive_url,
    extract=True,
)
data_dir = Path(archive_path).with_suffix("").with_suffix("")  # strip .tar.gz
yes_dir = data_dir / "yes"
wav_path = sorted(yes_dir.glob("*.wav"))[0]
print(f"Using sample: {wav_path}")

audio_binary = tf.io.read_file(str(wav_path))
audio, sample_rate = tf.audio.decode_wav(audio_binary, desired_channels=1)
audio = tf.squeeze(audio, axis=-1)  # [num_samples]

# Pad/truncate to exactly 1 second (16000 samples @ 16kHz)
target_len = 16000
audio_len = tf.shape(audio)[0]
audio = tf.cond(
    audio_len < target_len,
    lambda: tf.pad(audio, [[0, target_len - audio_len]]),
    lambda: audio[:target_len],
)

# Normalize by max value, exactly matching get_dataset.py's
# prepare_processing_graph(): wav_decoder = wav_decoder / reduce_max(wav_decoder)
audio = audio / tf.reduce_max(audio)

# --- 2. Compute MFCC features (10 coefficients, 49 frames) -----------------
# Exact MLPerf Tiny KWS front-end (kws_util.py defaults / get_dataset.py):
# window_size_ms=30 -> frame_length=480, window_stride_ms=20 -> frame_step=320,
# fft_length=None (defaults to 512, the next power of 2 >= frame_length),
# 40 mel bins over [20Hz, 4000Hz], keep first 10 MFCC coefficients.
frame_length = 480   # 30ms @ 16kHz
frame_step = 320     # 20ms @ 16kHz
fft_length = 512      # tf.signal.stft's default for frame_length=480

stft = tf.signal.stft(
    audio, frame_length=frame_length, frame_step=frame_step,
    fft_length=fft_length, window_fn=tf.signal.hann_window,
)
spectrogram = tf.abs(stft)

num_mel_bins = 40
linear_to_mel = tf.signal.linear_to_mel_weight_matrix(
    num_mel_bins=num_mel_bins,
    num_spectrogram_bins=spectrogram.shape[-1],
    sample_rate=16000,
    lower_edge_hertz=20.0,
    upper_edge_hertz=4000.0,
)
mel_spectrogram = tf.tensordot(spectrogram, linear_to_mel, 1)
log_mel_spectrogram = tf.math.log(mel_spectrogram + 1e-6)

mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel_spectrogram)
mfccs = mfccs[:, :10]  # keep first 10 coefficients -> [num_frames, 10]

# Ensure exactly 49 frames (pad/truncate defensively)
mfccs = mfccs.numpy().astype("float32")
if mfccs.shape[0] < 49:
    mfccs = np.pad(mfccs, ((0, 49 - mfccs.shape[0]), (0, 0)))
else:
    mfccs = mfccs[:49]

feature_map = mfccs.reshape(49, 10, 1)  # NHWC, C=1

# --- 3. Verify prediction with the TFLite model -----------------------------
tflite_path = Path(__file__).resolve().parent.parent / "kws_ref_model_float32.tflite"
interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_data = np.expand_dims(feature_map, axis=0)  # [1, 49, 10, 1]
interpreter.set_tensor(input_details[0]["index"], input_data)
interpreter.invoke()
pred = interpreter.get_tensor(output_details[0]["index"])[0]
top_class = int(np.argmax(pred))

# The clip is drawn from the "yes" folder, so the ground-truth label is
# "yes" regardless of what the reference model predicts.
true_class = KWS_CLASSES.index("yes")
print(f"  True label: class {true_class} ({KWS_CLASSES[true_class]})")
print(f"  Model prediction: class {top_class} ({KWS_CLASSES[top_class]}, confidence={pred[top_class]:.4f})"
      + ("  <-- model misclassified this clip!" if top_class != true_class else ""))

features = [feature_map]
labels = [true_class]

# --- 4. Dump to C header ----------------------------------------------------
with open(OUTPUT_PATH, "w") as f:
    f.write("/* Keyword Spotting (DS-CNN) test samples - auto-generated */\n")
    f.write(f"/* {NUM_SAMPLES} samples, 49x10x1 MFCC features, float32 */\n\n")
    f.write("#ifndef KWS_TEST_DATA_H\n")
    f.write("#define KWS_TEST_DATA_H\n\n")
    f.write(f"#define NUM_TEST_SAMPLES {NUM_SAMPLES}\n")
    f.write(f"#define NUM_CLASSES 12\n\n")

    f.write(f"static const int expected_labels[{NUM_SAMPLES}] = {{\n  ")
    for i in range(NUM_SAMPLES):
        f.write(f"{labels[i]}")
        if i < NUM_SAMPLES - 1:
            f.write(", ")
    f.write("\n};\n\n")

    f.write("/* Label names:\n")
    for i in range(NUM_SAMPLES):
        f.write(f"   Sample {i}: class {labels[i]} = {KWS_CLASSES[labels[i]]}\n")
    f.write("*/\n\n")

    FEAT_SIZE = 49 * 10 * 1
    f.write(f"static const float test_features[{NUM_SAMPLES}][{FEAT_SIZE}] = {{\n")
    for s in range(NUM_SAMPLES):
        f.write(f"  /* Sample {s}: label={labels[s]} ({KWS_CLASSES[labels[s]]}) */\n  {{")
        flat = features[s].flatten()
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
    f.write("#endif /* KWS_TEST_DATA_H */\n")

print(f"Exported {NUM_SAMPLES} sample(s) to {OUTPUT_PATH.name}")
