/**
 * LeNet-5 MNIST inference test
 * Loads 10 real MNIST test samples from binary files and validates predictions.
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "./../gemmini_params_fp32.h"
// Switch to lenet_mnist_gemmini.h when running on Gemmini hardware. */
#include "lenet_mnist_gemmini.h"
#include "mnist_test_data.h"

static int argmax(const float arr[10])
{
    int best = 0;
    for (int i = 1; i < 10; i++)
        if (arr[i] > arr[best])
            best = i;
    return best;
}

int main(void)
{
    float input[1][28][28][1];
    float output[1][10];
    int correct = 0;
    int mismatches = 0;

    printf("LeNet-5 MNIST Inference Test (%d samples)\n", NUM_TEST_SAMPLES);

    for (int s = 0; s < NUM_TEST_SAMPLES; s++) {
        /* Copy flat array into [1][28][28][1] shape */
        memcpy(input, test_images[s], 28 * 28 * sizeof(float));

        /* Run inference */
        entry(input, output);

        /* Get prediction */
        int predicted = argmax(output[0]);
        int expected = expected_labels[s];

        if (predicted == expected) {
            correct++;
        } else {
            mismatches++;
            printf("[MISMATCH] Sample %d: expected=%d  predicted=%d\n", s, expected, predicted);
        }
    }

    printf("Accuracy: %d/%d (%.1f%%)\n", correct, NUM_TEST_SAMPLES,
           100.0 * correct / NUM_TEST_SAMPLES);

    if (mismatches == 0)
        printf("All predictions are correct!\n");
    else
        printf("%d mismatches found.\n", mismatches);

    return 0;
}