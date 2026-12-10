#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#define STB_IMAGE_IMPLEMENTATION
#include "libs/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "libs/stb_image_write.h"

// Using values described as "typical" in Wikipedia
#define DIM_MACRO_BLOCK   16
#define DIM_SEARCH_WINDOW 16
#define STANDARD          0
#define BILINEAR          1
#define CHANNELS          3

// Motion Vector struct
typedef struct {
    int x;
    int y;
} MotionVector;

unsigned char* rgb_to_gray(const unsigned char* rgb_frame, int width, int height) {
    unsigned char* gray_frame = malloc(width * height);
    if (!gray_frame) {
        fprintf(stderr, "Error during dynamic allocation of gray_frame\n");
        return NULL;
    }

    for (int i = 0; i < width * height; i++) {
        int r = rgb_frame[i * 3];
        int g = rgb_frame[i * 3 + 1];
        int b = rgb_frame[i * 3 + 2];
        gray_frame[i] = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b);
        // luminance formula
    }
    return gray_frame;
}

// Utility function used to print the motion vectors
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

// NON MIA - PROPOSTA DI CLAUDE MIGLIORARE L'OUTPUT (cambia di poco) 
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

// Evaluation function (Mean Absolute Difference)
float compute_mad(unsigned char *frame0, unsigned char *frame1, int bx, int by, int dx, int dy, int width, int height) {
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
    return (float)abs_dif / (float)(DIM_MACRO_BLOCK * DIM_MACRO_BLOCK);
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

// Naive implementation of Block Matching Motion Estimation, based on the Exhaustive Search algorithm 
void block_matching(unsigned char *curr_frame, unsigned char *next_frame, MotionVector *motion_vectors, int width, int height) {
    float current_mad;
    float min_mad;
    int bx, by, dx, dy;
    int motion_vectors_idx = 0;

    for (by = 0; by < height; by += DIM_MACRO_BLOCK) {
        for (bx = 0; bx < width; bx += DIM_MACRO_BLOCK) {
            min_mad = FLT_MAX;
            for (dy = -DIM_SEARCH_WINDOW; dy <= DIM_SEARCH_WINDOW; dy++) {
                for (dx = -DIM_SEARCH_WINDOW; dx <= DIM_SEARCH_WINDOW; dx++) {
                    current_mad = compute_mad(curr_frame, next_frame, bx, by, dx, dy, width, height);
                    if (current_mad < min_mad) {
                        min_mad = current_mad;
                        motion_vectors[motion_vectors_idx].x = dx;
                        motion_vectors[motion_vectors_idx].y = dy;
                    }
                }
            }
            motion_vectors_idx++;
        }
    }
}

// Naive implementation of Motion Compensation (Warping) 
void warping(unsigned char *start_frame, unsigned char * end_frame, MotionVector *motion_vectors, unsigned char *output_buffer, int width, int height, int mode) {
    float t = 0.5f;
    int x, y, bx, by;
    int blocks_x = (width + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK; // Use "ceil" logic
    for (y = 0; y < height; y++) {
        by = y / DIM_MACRO_BLOCK;
        for (x = 0; x < width; x++) {
            bx = x / DIM_MACRO_BLOCK; 
            MotionVector motion_vector = motion_vectors[by * blocks_x + bx];
            //for each channel color
            for(int c = 0; c < CHANNELS; c++){
                // Extracts pixel intensities from the frames
                float p0, p1, blended;
                int rounded;
                if (mode == STANDARD) {
                    // Computes motion-compensated coordinates for start and end frames at time t, clamped to image bounds
                    int compensated_x0 = clamping((int)roundf(x - t * motion_vector.x), width);
                    int compensated_y0 = clamping((int)roundf(y - t * motion_vector.y), height);
                    int compensated_x1 = clamping((int)roundf(x + (1.0f - t) * motion_vector.x), width);
                    int compensated_y1 = clamping((int)roundf(y + (1.0f - t) * motion_vector.y), height);
                    p0 = (float)start_frame[(compensated_y0 * width + compensated_x0) * CHANNELS + c];
                    p1 = (float)end_frame[(compensated_y1 * width + compensated_x1) * CHANNELS + c];
                } else if (mode == BILINEAR) {
                    // Bilinear approach
                    p0 = bilinear_interpolation(start_frame, x - t * (float)motion_vector.x, y - t * (float)motion_vector.y, width, height, c);
                    p1 = bilinear_interpolation(end_frame,   x + (1.0f - t) * (float)motion_vector.x, y + (1.0f - t) * (float)motion_vector.y, width, height, c);
                }

                // Weighted sum of the pixels with t as weight
                blended = (1.0f - t) * p0 + t * p1;
                rounded = (int)(blended + 0.5f);
                output_buffer[(y * width + x) * CHANNELS + c] = (unsigned char)clamping(rounded, 256);
            }
        }
    }
}

int main(int argc, char** argv) {
    int width0, width1, height0, height1, channels0, channels1; 

    // Loads the frames
    unsigned char *starting_frame = stbi_load("frames/frame0.png", &width0, &height0, &channels0, CHANNELS);
    if (!starting_frame) {
        fprintf(stderr, "Error loading starting frame\n");
        return 1;
    }
    printf("Starting frame loaded: %dx%d with %d channels\n", width0, height0, channels0);
    
    unsigned char *true_frame = stbi_load("frames/frame1.png", &width1, &height1, &channels1, CHANNELS);
    if (!true_frame) {
        fprintf(stderr, "Error loading ground truth frame\n");
        stbi_image_free(starting_frame);
        return 1;
    }
    printf("Ground Truth frame loaded: %dx%d with %d channels\n", width1, height1, channels1);

    unsigned char *ending_frame = stbi_load("frames/frame2.png", &width1, &height1, &channels1, CHANNELS);
    if (!ending_frame) {
        fprintf(stderr, "Error loading ending frame\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        return 1;
    }
    printf("Ending frame loaded: %dx%d with %d channels\n", width1, height1, channels1);

    // Optional control when images with different sizes are used
    if (width0 != width1 || height0 != height1) {
        fprintf(stderr, "Error: frames have different size\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        return 1;
    }

    // Array of motion vectors
    int blocks_x = (width0 + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;
    int blocks_y = (height0 + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;
    // Uses size_t (64 bit) cast to avoid int (32 bit) overflow, since multiplication can give huge values  
    MotionVector *motion_vectors = malloc(sizeof(*motion_vectors) * (size_t)blocks_x * blocks_y);
    if (motion_vectors == NULL) {
        fprintf(stderr, "Error during dynamic allocation of motion_vectors\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        return 1;
    }

    unsigned char *gray0 = rgb_to_gray(starting_frame, width0, height0);
    unsigned char *gray2 = rgb_to_gray(ending_frame, width0, height0);
    if (gray0 == NULL || gray2 == NULL) {
        fprintf(stderr, "Error converting frames to grayscale\n");
        free(gray0);
        free(gray2);
        free(motion_vectors);
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        return 1;
}

    // Execute Block Matching Motion Estimation
    block_matching(gray0, gray2, motion_vectors, width0, height0);
    free(gray0);
    free(gray2);
    // Checks the ouput of block_matching()
    // print_motion_vectors(motion_vectors, blocks_x, blocks_y);

    // Execute Motion Compensations (Backward Warping)
    unsigned char *output_frame = malloc(sizeof(unsigned char) * (size_t)width0 * height0 * CHANNELS);
    if (output_frame == NULL) {
        fprintf(stderr, "Error during dynamic allocation of output_frame buffer\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        free(motion_vectors);
        return 1;
    }

    // STANDARD TEST:
    double psnr;
    warping(starting_frame, ending_frame, motion_vectors, output_frame, width0, height0, STANDARD);
    // Calculates and prints PSNR between generated frame and ground truth
    psnr = compute_psnr(output_frame, true_frame, width0, height0);
    printf("The PSNR between the standard interpolated frame and ground truth is: %f\n", psnr);
    stbi_write_png("frames/frame1_standard.png", width0, height0, CHANNELS, output_frame, width0 * CHANNELS);

    // BILINEAR TEST:
    warping(starting_frame, ending_frame, motion_vectors, output_frame, width0, height0, BILINEAR);
    // Calculates and prints PSNR between generated frame and ground truth
    psnr = compute_psnr(output_frame, true_frame, width0, height0);
    printf("The PSNR between the bilinear interpolated frame and ground truth is: %f\n", psnr);
    stbi_write_png("frames/frame1_bilinear.png", width0, height0, CHANNELS, output_frame, width0 * CHANNELS);

    // Frees memory allocated for frames and motion vectors
    free(motion_vectors);
    free(output_frame);
    stbi_image_free(starting_frame);
    stbi_image_free(true_frame);
    stbi_image_free(ending_frame);

    return 0;
}