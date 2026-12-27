#ifndef MOTION_UTILS_H
#define MOTION_UTILS_H

#include <stdlib.h>
#include "motion_interp.h"

#ifdef __CUDACC__
    #define MOTION_HD __host__ __device__
#else
    #define MOTION_HD
#endif

// This function replicates the pixel in the border of the image if the current coordinate (x/y) is less than 0 or greater than width/height
MOTION_HD static inline int clamping(int coordinate, int max_len) {
    if (coordinate < 0) {
        return 0;
    } else if (coordinate >= max_len) {
        return max_len - 1;
    } else {
        return coordinate;
    }
}

// Performs bilinear interpolation at sub-pixel coordinates (target_x, target_y)
MOTION_HD static inline float bilinear_interpolation(unsigned char *frame, float target_x, float target_y, int width, int height, int channel) {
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
MOTION_HD static inline int compute_sad(unsigned char *frame0, unsigned char *frame1, int bx, int by, int dx, int dy, int width, int height) {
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

#undef MOTION_HD

#endif