#include <stdio.h>
#include <stdlib.h>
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

// This function replicates the pixel in the border of the image if the current coordinate (x/y) is less than 0 or greater than width/height
int clamping(int coordinate, int max_len) {
    if(coordinate < 0) {
        return 0;
    } else if (coordinate >= max_len) {
        return max_len-1; 
    } else {
        return coordinate;
    }
}

// Performs bilinear interpolation at sub-pixel coordinates (target_x, target_y)
float bilinear_interpolation(unsigned char *frame, float target_x, float target_y, int width, int height, int channel) {
    // Clamps floating-point coordinates within image boundaries
    if (target_x < 0.0f) {
        target_x = 0.0f;
    } else if (target_x > (float)(width - 1)) {
        target_x = (float)(width - 1);
    }

    if (target_y < 0.0f) {
        target_y = 0.0f;
    } else if (target_y > (float)(height - 1)) {
        target_y = (float)(height - 1);
    }

    // Integer coordinates of the 2x2 neighborhood around (target_x, target_y)
    int left_x   = (int)target_x;
    int top_y    = (int)target_y;
    int right_x  = clamping(left_x + 1, width);
    int bottom_y = clamping(top_y + 1, height);

    // Fractional distances used as interpolation weights
    float weight_x = target_x - (float)left_x;
    float weight_y = target_y - (float)top_y;

    // Horizontal linear interpolations along the top and bottom rows
    float interpolated_top    = (1.0f - weight_x) * (float)frame[(top_y * width + left_x) * CHANNELS + channel]    + weight_x * (float)frame[(top_y * width + right_x) * CHANNELS + channel];
    float interpolated_bottom = (1.0f - weight_x) * (float)frame[(bottom_y * width + left_x) * CHANNELS + channel] + weight_x * (float)frame[(bottom_y * width + right_x) * CHANNELS + channel];

    // Vertical linear interpolation between the two horizontal results
    return (1.0f - weight_y) * interpolated_top + weight_y * interpolated_bottom;
}

// Evaluation function
int compute_sad(unsigned char *frame0, unsigned char *frame1, int bx, int by, int dx, int dy, int width, int height) {
    int abs_dif = 0;
    // Computes absolute difference
    for (int j = 0; j < DIM_MACRO_BLOCK; j++) {
        int y0 = clamping(by + j, height);
        int y1 = clamping(by + dy + j, height);
        int row0 = y0 * width;
        int row1 = y1 * width;

        for (int i = 0; i < DIM_MACRO_BLOCK; i++) {
            int x0 = clamping(bx + i, width);
            int x1 = clamping(bx + dx + i, width);

            int p0 = frame0[row0 + x0];
            int p1 = frame1[row1 + x1];
            abs_dif += abs(p0 - p1);
        }
    }
    return abs_dif;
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