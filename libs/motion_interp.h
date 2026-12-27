#ifndef MOTION_INTERP_H
#define MOTION_INTERP_H

#define DIM_MACRO_BLOCK   16
#define DIM_SEARCH_WINDOW 63
#define STANDARD          0
#define BILINEAR          1
#define CHANNELS          3

// Motion Vector struct
typedef struct {
    int x;
    int y;
} MotionVector;

unsigned char* rgb_to_gray(const unsigned char* rgb_frame, int width, int height);
void print_motion_vectors(const MotionVector *motion_vectors, int blocks_x, int blocks_y);
int clamping(int coordinate, int max_len);
float bilinear_interpolation(unsigned char *frame, float target_x, float target_y, int width, int height, int channel);
int compute_sad(unsigned char *frame0, unsigned char *frame1, int bx, int by, int dx, int dy, int width, int height);
double compute_psnr(unsigned char *interp_frame, unsigned char *true_frame, int width, int height);
void block_matching_cpu(unsigned char *curr_frame, unsigned char *next_frame, MotionVector *motion_vectors, int width, int height);
void warping_cpu(unsigned char *start_frame, unsigned char *end_frame, MotionVector *motion_vectors, unsigned char *output_buffer, int width, int height);
bool verifyBlockMatching(MotionVector *cpu_result, MotionVector *gpu_result, size_t size);
bool verifyWarping(unsigned char *cpu_output, unsigned char *gpu_output, size_t size);

#endif