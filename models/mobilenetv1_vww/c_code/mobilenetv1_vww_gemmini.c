/**
 * MobileNetV1 0.25 Visual Wake Words inference test (MLPerf Tiny)
 * Loads test samples from header and validates predictions.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "./../gemmini_params_fp32.h"
#include "mobilenetv1_vww_gemmini.h"
#include "vww_test_data.h"

static int argmax(const float arr[], int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (arr[i] > arr[best])
            best = i;
    return best;
}

int main(void)
{
    float input[1][96][96][3];
    float output[1][2];

    printf("MobileNetV1 VWW Inference Test (%d samples)\n", NUM_TEST_SAMPLES);

    for (int s = 0; s < NUM_TEST_SAMPLES; s++) {
        memcpy(input, test_images[s], 96 * 96 * 3 * sizeof(float));
        entry(input, output);

        int predicted = argmax(output[0], NUM_CLASSES);
        int expected = expected_labels[s];

        printf("Sample %d: predicted=%d  expected=%d\n", s, predicted, expected);

    }

    return 0;
}
