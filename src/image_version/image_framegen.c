#include <stdio.h>
#include <stdlib.h>
#define STB_IMAGE_IMPLEMENTATION
#include "libs/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "libs/stb_image_write.h"
#include "algorithms/motion_interp.h"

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
                p0 = bilinear_interpolation(start_frame, x - t * (float)motion_vector.x, y - t * (float)motion_vector.y, width, height, c);
                p1 = bilinear_interpolation(end_frame,   x + (1.0f - t) * (float)motion_vector.x, y + (1.0f - t) * (float)motion_vector.y, width, height, c);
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
    unsigned char *starting_frame = stbi_load("data/frames/frame0.png", &width0, &height0, &channels0, CHANNELS);
    if (!starting_frame) {
        fprintf(stderr, "Error loading starting frame\n");
        return 1;
    }
    printf("Starting frame loaded: %dx%d with %d channels\n", width0, height0, channels0);
    
    unsigned char *true_frame = stbi_load("data/frames/frame1.png", &width1, &height1, &channels1, CHANNELS);
    if (!true_frame) {
        fprintf(stderr, "Error loading ground truth frame\n");
        stbi_image_free(starting_frame);
        return 1;
    }
    printf("Ground Truth frame loaded: %dx%d with %d channels\n", width1, height1, channels1);

    unsigned char *ending_frame = stbi_load("data/frames/frame2.png", &width1, &height1, &channels1, CHANNELS);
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
    // Uses size_t (64 bit) cast to avoid int (32 bit) overflow, since multiplication can yield huge values  
    MotionVector *motion_vectors = malloc(sizeof(*motion_vectors) * (size_t)blocks_x * blocks_y);
    if (motion_vectors == NULL) {
        fprintf(stderr, "Error during dynamic allocation of motion_vectors\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        return 1;
    }

    // Human eye detects variation in motion through luminance
    // hence the frames are converted to grayscale to reduce workload by one third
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
    block_matching_cpu(gray0, gray2, motion_vectors, width0, height0);
    // The motion vectors calculated will be now applied to all 3 of the RGB channels
    // grayscale frames are no longer useful and can now be freed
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

    // WARPING TEST:
    warping_cpu(starting_frame, ending_frame, motion_vectors, output_frame, width0, height0);
    // Calculates and prints PSNR between generated frame and ground truth
    double psnr = compute_psnr(output_frame, true_frame, width0, height0);
    printf("The PSNR between the bilinear interpolated frame and ground truth is: %f\n", psnr);
    stbi_write_png("data/frames/frame1_bilinear.png", width0, height0, CHANNELS, output_frame, width0 * CHANNELS);

    // Frees memory allocated for frames and motion vectors
    free(motion_vectors);
    free(output_frame);
    stbi_image_free(starting_frame);
    stbi_image_free(true_frame);
    stbi_image_free(ending_frame);

    return 0;
}