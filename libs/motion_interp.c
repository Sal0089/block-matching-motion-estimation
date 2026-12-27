#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <limits.h>
#include "motion_interp.h"

unsigned char* rgb_to_gray(const unsigned char* rgb_frame, int width, int height) {
    unsigned char* gray_frame = malloc(width * height);
    if (!gray_frame) {
        fprintf(stderr, "Error during dynamic allocation of gray_frame\n");
        return NULL;
    }

    for (int i = 0; i < width * height; i++) {
        int r = rgb_frame[i * CHANNELS];
        int g = rgb_frame[i * CHANNELS + 1];
        int b = rgb_frame[i * CHANNELS + 2];
        gray_frame[i] = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b); // luminance formula
    }
    return gray_frame;
}

// Utility function that can be used to print the motion vectors from the motion field generated after block matching
void print_motion_vectors(const MotionVector *motion_vectors, int blocks_x, int blocks_y) {
    for (int by = 0; by < blocks_y; by++) {
        for (int bx = 0; bx < blocks_x; bx++) {
            int idx = by * blocks_x + bx;
            printf("Block (%d, %d) [idx %d]: dx=%d, dy=%d\n", bx, by, idx, motion_vectors[idx].x, motion_vectors[idx].y);
        }
    }
}

// Function used to estimate PSNR between output interpolated frame and ground truth from the dataset, to determine the quality of the output
double compute_psnr(unsigned char *interp_frame, unsigned char *true_frame, int width, int height) {
    // Calculate SSE
    double sse = 0.0;
    size_t num_pixels = (size_t)width * height * CHANNELS;
    for (size_t i = 0; i < num_pixels; i++) {
        double diff = (double)interp_frame[i] - (double)true_frame[i];
        sse += diff * diff;
    }
    if (sse == 0.0) return INFINITY;
    return 10.0 * log10((255.0 * 255.0) / (sse / (double)num_pixels));
}

// Utility function used to check the correctness of the block matching output, using cpu_result as ground truth
bool verifyBlockMatching(MotionVector *cpu_result, MotionVector *gpu_result, size_t size) {
    for (size_t i = 0; i < size; i++) {
        if (cpu_result[i].x != gpu_result[i].x || cpu_result[i].y != gpu_result[i].y) {
            printf("Mismatch at index %zu: CPU=(%d, %d), GPU=(%d, %d)\n",
                   i, cpu_result[i].x, cpu_result[i].y, gpu_result[i].x, gpu_result[i].y);
            return false;
        }
    }
    return true;
}

// Utility function used to check the correctness of the warping output
bool verifyWarping(unsigned char *cpu_output, unsigned char *gpu_output, size_t size) {
    int threshold = 0;
    for (size_t i = 0; i < size; i++) {
        if (abs(cpu_output[i] - gpu_output[i]) > threshold) {
            printf("Mismatch at pixel %zu, channel %zu: CPU=%d, GPU=%d\n", 
                   i / CHANNELS, i % CHANNELS, cpu_output[i], gpu_output[i]);
            return false;
        }
    }
    return true;
}