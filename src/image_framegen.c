#include <stdio.h>
#include <stdlib.h>
#define STB_IMAGE_IMPLEMENTATION
#include "libs/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "libs/stb_image_write.h"
#include "algorithms/motion_interp.h"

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
    block_matching(gray0, gray2, motion_vectors, width0, height0);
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