#ifndef MOTION_INTERP_H
#define MOTION_INTERP_H

#include <stdbool.h>
#include <stddef.h>

#define DIM_MACRO_BLOCK   16
#define DIM_SEARCH_WINDOW 63
#define DIM_SEARCH_REGION (DIM_MACRO_BLOCK + 2 * DIM_SEARCH_WINDOW)
#define STANDARD          0
#define BILINEAR          1
#define CHANNELS          4

// Motion Vector struct
typedef struct {
    int x;
    int y;
} MotionVector;

#ifdef __cplusplus
extern "C" {
#endif

unsigned char* rgb_to_gray(const unsigned char* rgba_frame, int width, int height);
void print_motion_vectors(const MotionVector *motion_vectors, int blocks_x, int blocks_y);
double compute_psnr(unsigned char *interp_frame, unsigned char *true_frame, int width, int height);
void block_matching_cpu(unsigned char *curr_frame, unsigned char *next_frame, MotionVector *motion_vectors, int width, int height);
void warping_cpu(unsigned char *start_frame, unsigned char *end_frame, MotionVector *motion_vectors, unsigned char *output_buffer, int width, int height);
bool verify_block_matching(MotionVector *cpu_result, MotionVector *gpu_result, size_t size);
bool verify_warping(unsigned char *cpu_output, unsigned char *gpu_output, size_t size);

#ifdef __cplusplus
}
#endif

#endif
