#ifndef MOTION_UTILS_H
#define MOTION_UTILS_H

#include <stdlib.h>
#include "motion_interp.h"
#include <math.h>

#ifdef __CUDACC__
    #define MOTION_HD __host__ __device__
#else
    #define MOTION_HD
#endif

MOTION_HD static inline int clamp(int coordinate, int max_len) {
    int val = coordinate < 0 ? 0 : coordinate;
    return val > (max_len - 1) ? (max_len - 1) : val;
}
MOTION_HD static inline float fclampf(float coordinate, int max_len) {
    max_len--;
    return fminf(fmaxf(0.0f, coordinate), (float)max_len); // built-in CUDA, più veloce
}

// Performs bilinear interpolation at sub-pixel coordinates (target_x, target_y)
MOTION_HD static inline float bilinear_interpolation(unsigned char *frame, float target_x, float target_y, int width, int height, int channel) {
    // Clamps floating-point coordinates within image boundaries
    target_x = fclampf(target_x, width);

    target_y = fclampf(target_y, height);

    // Integer coordinates of the 2x2 neighborhood around (target_x, target_y)
    int left_x   = (int)target_x;
    int top_y    = (int)target_y;
    int right_x  = clamp(left_x + 1, width);
    int bottom_y = clamp(top_y + 1, height);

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
        int y0 = clamp(by + j, height);
        int y1 = clamp(by + dy + j, height);
        int row0 = y0 * width;
        int row1 = y1 * width;

        for (int i = 0; i < DIM_MACRO_BLOCK; i++) {
            int x0 = clamp(bx + i, width);
            int x1 = clamp(bx + dx + i, width);

            int p0 = frame0[row0 + x0];
            int p1 = frame1[row1 + x1];
            abs_dif += abs(p0 - p1);
        }
    }
    return abs_dif;
}

MOTION_HD static inline int compute_sad_v2(unsigned char *reference_block, unsigned char *search_window, int candidate_x, int candidate_y) {
    int abs_dif = 0;

    // Computes absolute difference
    for (int j = 0; j < DIM_MACRO_BLOCK; j++) {
        int row0 = j * DIM_MACRO_BLOCK;
        int row1 = (candidate_y + j) * DIM_SEARCH_REGION;

        for (int i = 0; i < DIM_MACRO_BLOCK; i++) {
            int p0 = reference_block[row0 + i];
            int p1 = search_window[row1 + candidate_x + i];

            abs_dif += abs(p0 - p1);
        }
    }

    return abs_dif;
}

MOTION_HD static inline int compute_sad_packed(const unsigned int *reference_words, const unsigned int *search_words, int candidate_x, int candidate_y) {

    static_assert(DIM_MACRO_BLOCK % 4 == 0, "Macroblock side must be a multiple of 4");

    int sad = 0;
    int words_per_row = DIM_MACRO_BLOCK / 4;

    for (int j = 0; j < DIM_MACRO_BLOCK; j++) {
        // Determines the position and alignment of the candidate row
        int base = (candidate_y + j) * DIM_SEARCH_REGION + candidate_x;
        int word_idx = base / 4;
        int shift = (base % 4) * 8;

        unsigned int lo = search_words[word_idx];

        for (int i = 0; i < words_per_row; i++) {
            unsigned int hi = search_words[word_idx + i + 1];

            // Reconstructs four consecutive candidate pixels
            unsigned int candidate = (shift == 0) ? lo : (lo >> shift) | (hi << (32 - shift));

            unsigned int reference = reference_words[j * words_per_row + i];

            // Computes the SAD for the four packed pixels
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int p0 = (reference >> (k * 8)) & 0xFF;
                int p1 = (candidate >> (k * 8)) & 0xFF;
                sad += abs(p0 - p1);
            }

            // Reuses the previously loaded word
            lo = hi;
        }
    }
    return sad;
}

#undef MOTION_HD

#endif