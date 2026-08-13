"""Export 1 real Anomaly-Detection test sample as a C header file, for the
MLPerf Tiny auto-encoder (ad01_fp32.tflite).

Downloads real ToyCar .wav clips directly from the DCASE2020/MLPerf Tiny
Zenodo dataset (dev_data_ToyCar.zip, ~1.8GB) using HTTP Range requests, so
only the bytes for the specific files we need are fetched -- never the
full archive. This script is fully self-contained: it implements its own
tiny range-request zip reader and its own log-mel feature extraction.

The auto-encoder has no softmax/class output -- it reconstructs its own
640-d input ([1,640] -> [1,640]). Anomaly detection works by thresholding
the reconstruction error (MSE): low error -> "normal", high error ->
"anomaly". To make an actual normal/anomaly *prediction* (not just an MSE
number), we calibrate a threshold from a handful of real normal *training*
clips (mean + 3*std of their reconstruction MSE, same approach as the
DCASE2020 baseline), then classify our test sample against it -- mirroring
how the KWS script does `predicted = argmax(...)` vs `expected`.

Feature extraction matches the DCASE2020 baseline / MLPerf Tiny AD training
recipe (common.py / baseline.yaml):
  n_mels=128, frames=5, n_fft=1024, hop_length=512, power=2.0
  log_mel = (20.0 / power) * log10(mel_spectrogram + eps)
  central crop: log_mel[:, 50:250]
  sliding window of `frames` consecutive columns concatenated -> 640-d vectors
"""

import io
import zipfile

import numpy as np
import requests
import librosa
import tensorflow as tf
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent / "ad_test_data.h"

ZENODO_ZIP_URL = "https://zenodo.org/records/3678171/files/dev_data_ToyCar.zip"

N_MELS = 128
FRAMES = 5
N_FFT = 1024
HOP_LENGTH = 512
POWER = 2.0
FEATURE_SIZE = N_MELS * FRAMES  # 640

# The real test clip we export as our single sample.
WAV_MEMBER = "ToyCar/test/normal_id_01_00000000.wav"
TRUE_LABEL = 0  # normal

# Real normal *training* clips used only to calibrate the anomaly threshold.
CALIBRATION_TRAIN_MEMBERS = [
    "ToyCar/train/normal_id_01_00000000.wav",
    "ToyCar/train/normal_id_01_00000001.wav",
    "ToyCar/train/normal_id_01_00000002.wav",
    "ToyCar/train/normal_id_01_00000003.wav",
    "ToyCar/train/normal_id_01_00000004.wav",
]


class _HTTPRangeFile:
    """Minimal read+seek file-like object backed by HTTP Range requests, so
    zipfile can lazily read only the bytes it actually needs (central
    directory + selected members) from the large remote ZIP."""

    def __init__(self, url):
        self._url = url
        self._session = requests.Session()
        resp = self._session.head(url, allow_redirects=True, timeout=30)
        resp.raise_for_status()
        self._size = int(resp.headers["Content-Length"])
        self._pos = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        return self._pos

    def tell(self):
        return self._pos

    def read(self, n=-1):
        if n is None or n < 0:
            start, end = self._pos, self._size - 1
        else:
            if n == 0:
                return b""
            start, end = self._pos, min(self._pos + n - 1, self._size - 1)
        if start > end:
            return b""
        resp = self._session.get(self._url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
        resp.raise_for_status()
        data = resp.content
        self._pos += len(data)
        return data


def open_remote_toycar_zip():
    """Returns a zipfile.ZipFile over the remote dev_data_ToyCar.zip,
    without downloading the full 1.8GB archive."""
    return zipfile.ZipFile(_HTTPRangeFile(ZENODO_ZIP_URL))


def wav_bytes_to_feature_vectors(wav_bytes):
    """Exact DCASE2020/MLPerf-Tiny AD feature extraction: decode wav ->
    log-mel spectrogram -> central crop -> sliding-window 640-d feature
    vectors. Returns array of shape [num_vectors, 640]."""
    y, sr = librosa.load(io.BytesIO(wav_bytes), sr=None, mono=False)

    mel_spectrogram = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, power=POWER,
    )
    log_mel_spectrogram = (20.0 / POWER) * np.log10(mel_spectrogram + np.finfo(float).eps)
    log_mel_spectrogram = log_mel_spectrogram[:, 50:250]  # central part only

    vector_array_size = log_mel_spectrogram.shape[1] - FRAMES + 1
    if vector_array_size < 1:
        return np.empty((0, FEATURE_SIZE), dtype="float32")

    vector_array = np.zeros((vector_array_size, FEATURE_SIZE), dtype="float32")
    for t in range(FRAMES):
        vector_array[:, N_MELS * t: N_MELS * (t + 1)] = log_mel_spectrogram[:, t: t + vector_array_size].T
    return vector_array


# --- 1. Load the TFLite reference model -------------------------------------
tflite_path = Path(__file__).resolve().parent.parent / "ad01_fp32.tflite"
interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


def run_model(feature_vec):
    input_data = np.expand_dims(feature_vec, axis=0)  # [1, 640]
    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]["index"])[0]  # [640]


def reconstruction_mse(feature_vec, output_vec):
    return float(np.mean((feature_vec - output_vec) ** 2))


print("Opening remote ToyCar zip (range requests, no full-archive download)...")
zf = open_remote_toycar_zip()

# --- 2. Calibrate an anomaly threshold from a handful of real normal training clips
print("Calibrating anomaly threshold from real normal training clips...")
calibration_mses = []
for member in CALIBRATION_TRAIN_MEMBERS:
    wav_bytes = zf.read(member)
    vectors = wav_bytes_to_feature_vectors(wav_bytes)
    feat = vectors[vectors.shape[0] // 2].astype("float32")
    out = run_model(feat)
    mse = reconstruction_mse(feat, out)
    print(f"  [calibration] {member}: MSE = {mse:.6f}")
    calibration_mses.append(mse)

calibration_mses = np.array(calibration_mses)
threshold = float(calibration_mses.mean() + 3.0 * calibration_mses.std())
print(f"Anomaly threshold (mean + 3*std of calibration MSEs) = {threshold:.6f}")

# --- 3. Download the real test wav and compute its feature vector ----------
print(f"\nDownloading {WAV_MEMBER}...")
wav_bytes = zf.read(WAV_MEMBER)
print(f"  Fetched {len(wav_bytes)} bytes")

vectors = wav_bytes_to_feature_vectors(wav_bytes)  # [196, 640]
feature_vec = vectors[vectors.shape[0] // 2].astype("float32")

# --- 4. Verify against the TFLite reference model, make a prediction -------
ref_output = run_model(feature_vec)
mse = reconstruction_mse(feature_vec, ref_output)
predicted = 1 if mse > threshold else 0

print(f"  Sample: {WAV_MEMBER}  (true label: {'anomaly' if TRUE_LABEL else 'normal'})")
print(f"  Reconstruction MSE (reference model) = {mse:.6f}")
print(f"  Predicted: {'anomaly' if predicted else 'normal'}"
      + ("  <-- mismatch!" if predicted != TRUE_LABEL else ""))

# --- 5. Dump to C header -----------------------------------------------------
with open(OUTPUT_PATH, "w") as f:
    f.write("/* Anomaly Detection (Auto-Encoder) test sample - auto-generated */\n")
    f.write(f"/* 1 real ToyCar sample ({WAV_MEMBER}), {FEATURE_SIZE}-d log-mel feature, float32 */\n\n")
    f.write("#ifndef AD_TEST_DATA_H\n")
    f.write("#define AD_TEST_DATA_H\n\n")
    f.write("#define NUM_TEST_SAMPLES 1\n")
    f.write(f"#define FEATURE_SIZE {FEATURE_SIZE}\n")
    f.write(f"#define ANOMALY_THRESHOLD {threshold:.6f}f\n\n")

    f.write(f"/* True label (0=normal, 1=anomaly), from filename: {WAV_MEMBER} */\n")
    f.write(f"static const int true_labels[1] = {{ {TRUE_LABEL} }};\n\n")

    f.write(f"static const float test_features[1][{FEATURE_SIZE}] = {{\n  {{")
    for j, val in enumerate(feature_vec):
        f.write(f"{val:.6f}f")
        if j < len(feature_vec) - 1:
            f.write(",")
    f.write("}\n};\n\n")

    f.write("#endif /* AD_TEST_DATA_H */\n")

print(f"\nExported 1 sample to {OUTPUT_PATH.name}")
