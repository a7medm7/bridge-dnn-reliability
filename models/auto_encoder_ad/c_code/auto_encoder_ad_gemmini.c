/**
 * Auto-Encoder Anomaly Detection inference test (MLPerf Tiny)
 * Loads real ToyCar test sample(s) from header, runs the Gemmini/onnx2c
 * generated auto-encoder, computes the reconstruction MSE (input vs
 * C-computed output), classifies normal/anomaly against ANOMALY_THRESHOLD
 * (calibrated offline from real normal training clips -- see
 * export_ad_samples.py), and prints predicted vs true_labels[], mirroring
 * the KWS harness's predicted=argmax(...) vs expected pattern.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "./../gemmini_params_fp32.h"
#include "auto_encoder_ad_gemmini.h"
#include "ad_test_data.h"


static float reconstruction_mse(const float in[], const float out[], int n)
{
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = in[i] - out[i];
        sum += d * d;
    }
    return sum / (float)n;
}

int main(void)
{
    float input[1][FEATURE_SIZE];
    float output[1][FEATURE_SIZE];

    printf("Auto-Encoder Anomaly Detection Inference Test (%d samples)\n", NUM_TEST_SAMPLES);

    for (int s = 0; s < NUM_TEST_SAMPLES; s++) {
        memcpy(input, test_features[s], FEATURE_SIZE * sizeof(float));
        entry(input, output);

        /* Reconstruction MSE, based on the C/Gemmini output */
        float mse = reconstruction_mse(input[0], output[0], FEATURE_SIZE);
        int predicted = (mse > ANOMALY_THRESHOLD) ? 1 : 0;
        int true_label = true_labels[s];

        printf("Sample %d: predicted=%s  true=%s\n",
               s,
               predicted ? "anomaly" : "normal",
               true_label ? "anomaly" : "normal");
    }

    return 0;
}
