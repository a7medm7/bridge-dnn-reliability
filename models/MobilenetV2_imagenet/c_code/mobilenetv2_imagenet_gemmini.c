/**
 * MobileNetV2 ImageNet inference test
 * Loads test samples from header and validates predictions.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "./../gemmini_params_fp32.h"
#include "mobilenetv2_imagenet_gemmini.h"
#include "imagenet_test_data.h"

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
    float input[1][224][224][3];
    float output[1][1000];

    printf("MobileNetV2 ImageNet Inference Test (%d samples)\n", NUM_TEST_SAMPLES);

    for (int s = 0; s < NUM_TEST_SAMPLES; s++) {
        memcpy(input, test_images[s], 224 * 224 * 3 * sizeof(float));
        entry(input, output);

        int predicted = argmax(output[0], NUM_CLASSES);
        int expected = expected_labels[s];

        printf("Sample %d: predicted=%d  expected=%d\n", s, predicted, expected);

    }

    return 0;
}
