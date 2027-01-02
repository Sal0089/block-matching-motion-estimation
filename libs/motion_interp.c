#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <limits.h>
#include "motion_interp.h"
#include "motion_utils.h"

unsigned char* rgb_to_gray(const unsigned char* rgba_frame, int width, int height) {
    size_t num_pixels = (size_t)width * height;
    unsigned char* gray_frame = malloc(num_pixels);
    if (!gray_frame) {
        fprintf(stderr, "Error during dynamic allocation of gray_frame\n");
        return NULL;
    }

    for (int i = 0; i < width * height; i++) {
        int R = rgba_frame[i * CHANNELS];
        int G = rgba_frame[i * CHANNELS + 1];
        int B = rgba_frame[i * CHANNELS + 2];
        gray_frame[i] = (unsigned char)(0.299f * R + 0.587f * G + 0.114f * B); // luminance formula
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
bool verify_block_matching(MotionVector *cpu_result, MotionVector *gpu_result, size_t size) {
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
bool verify_warping(unsigned char *cpu_output, unsigned char *gpu_output, size_t size) {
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

// Naive implementation of Block Matching Motion Estimation, based on the Exhaustive Search algorithm 
void block_matching_cpu(unsigned char *curr_frame, unsigned char *next_frame, MotionVector *motion_vectors, int width, int height) {
    int pixel_x, pixel_y, dx, dy;

    // Determines the number of macroblocks per row
    int num_mb_x = (width + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;

    // Iterates over all macroblocks of the current frame
    for (pixel_y = 0; pixel_y < height; pixel_y += DIM_MACRO_BLOCK) {
        for (pixel_x = 0; pixel_x < width; pixel_x += DIM_MACRO_BLOCK) {

            // Initializes the best candidate for the current macroblock
            int best_sad = INT_MAX;
            int best_dist = INT_MAX;
            int best_dx = 0;
            int best_dy = 0;

            // Exhaustively explores all candidate displacements within the search window
            for (dy = -DIM_SEARCH_WINDOW; dy <= DIM_SEARCH_WINDOW; dy++) {
                for (dx = -DIM_SEARCH_WINDOW; dx <= DIM_SEARCH_WINDOW; dx++) {

                    // Computes the SAD and the squared displacement magnitude
                    int candidate_sad = compute_sad(curr_frame, next_frame, pixel_x, pixel_y, dx, dy, width, height);
                    int candidate_dist = dx * dx + dy * dy;

                    // Updates the best candidate using a deterministic tie-breaking strategy:
                    // 1. Minimum SAD
                    // 2. Minimum squared displacement magnitude
                    // 3. Minimum dy, then minimum dx
                    if (candidate_sad < best_sad ||
                       (candidate_sad == best_sad && candidate_dist < best_dist) ||
                       (candidate_sad == best_sad && candidate_dist == best_dist &&
                       (dy < best_dy || (dy == best_dy && dx < best_dx)))) {
                        best_sad = candidate_sad;
                        best_dist = candidate_dist;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }

            // Converts the macroblock origin into a linear motion field index
            int mv_idx = (pixel_y / DIM_MACRO_BLOCK) * num_mb_x + (pixel_x / DIM_MACRO_BLOCK);

            // Stores the best motion vector for the current macroblock
            motion_vectors[mv_idx].x = best_dx;
            motion_vectors[mv_idx].y = best_dy;
        }
    }
}

// Naive implementation of Motion Compensation (Warping) 
void warping_cpu(unsigned char *start_frame, unsigned char * end_frame, MotionVector *motion_vectors, unsigned char *output_buffer, int width, int height) {
    float t = 0.5f;
    int x, y, bx, by;
    int blocks_x = (width + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK; // Use "ceil" logic
    MotionVector motion_vector;
    float p0, p1, p2; //p0 from frame0, p1 from output_frame, p2 from frame2
    int rounded_p1;
    for (y = 0; y < height; y++) {
        by = y / DIM_MACRO_BLOCK;
        for (x = 0; x < width; x++) {
            bx = x / DIM_MACRO_BLOCK; 
            motion_vector = motion_vectors[by * blocks_x + bx];
            //for each channel color
            for(int c = 0; c < CHANNELS; c++){
                // Extracts pixel intensities from the frames
                p0 = bilinear_interpolation(start_frame, x - t * (float)motion_vector.x,          y - t * (float)motion_vector.y,          width, height, c);
                p2 = bilinear_interpolation(end_frame,   x + (1.0f - t) * (float)motion_vector.x, y + (1.0f - t) * (float)motion_vector.y, width, height, c);
                // Weighted sum of the pixels with t as weight
                p1 = (1.0f - t) * p0 + t * p2;
                rounded_p1 = (int)(p1 + 0.5f);
                output_buffer[(y * width + x) * CHANNELS + c] = (unsigned char)clamping(rounded_p1, 256);
            }
        }
    }
}
