#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <limits.h>
#include <time.h>
#include "libs/motion_interp.h"
#include "libs/motion_utils.h"
#define STB_IMAGE_IMPLEMENTATION
#include "libs/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "libs/stb_image_write.h"

// New structure to support block matching
typedef struct {
    int sad;
    int distance;
    int dx;
    int dy;
} Candidate;

// Error checking macro
#define CHECK(call) { \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__); \
        fprintf(stderr, "code: %d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

__device__ static inline float bilinear_interpolation_v2(unsigned char *frame, float target_x, float target_y, int width, int height, int channel){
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

// Block matching parallel implementation: a thread block is mapped to a macroblock
// In v2 we use shared memory to store the reference blocks and the search_tile for every thread block/macroblock
__global__ void block_matching_gpu(unsigned char *curr_frame, unsigned char *next_frame, MotionVector *motion_vectors, int width, int height) {
    // Determines thread idx (local)
    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    // Gets the dimension of the search window side
    int side = (2 * DIM_SEARCH_WINDOW + 1);
    int num_candidates = side * side;

    // Determines macroblock origin in pixel coordinates
    int pixel_x = blockIdx.x * DIM_MACRO_BLOCK;
    int pixel_y = blockIdx.y * DIM_MACRO_BLOCK;

    // Variable that tracks the minimum value of SAD found by a single thread (if it computes more than one SAD)
    int best_sad = INT_MAX;
    int best_dist = INT_MAX;
    int best_dx = 0;
    int best_dy = 0;

    // Buffers used to store reusable data in shared memory
    __shared__ unsigned char reference_block[DIM_MACRO_BLOCK * DIM_MACRO_BLOCK];
    __shared__ unsigned char search_window[DIM_SEARCH_REGION * DIM_SEARCH_REGION];

    // Cooperative loading of reference block
    for (int i = tid; i < DIM_MACRO_BLOCK * DIM_MACRO_BLOCK; i += num_threads) {
        // Local pixel coordinates inside the reference block
        int local_x = i % DIM_MACRO_BLOCK;
        int local_y = i / DIM_MACRO_BLOCK;

        // Global pixel coordinates 
        int global_x = clamp(pixel_x + local_x, width);
        int global_y = clamp(pixel_y + local_y, height); 
        
        // Determines global linear index
        int pixel_global_idx = global_y * width + global_x;

        // Loads the assigned pixel into shared memory
        reference_block[i] = curr_frame[pixel_global_idx];
    }

    // Cooperative loading of search region
    for (int i = tid; i < DIM_SEARCH_REGION * DIM_SEARCH_REGION; i += num_threads) {
        // Local pixel coordinates inside the search window
        int local_x = i % DIM_SEARCH_REGION;
        int local_y = i / DIM_SEARCH_REGION;

        // Global pixel coordinates 
        int sw_origin_x = pixel_x - DIM_SEARCH_WINDOW;
        int sw_origin_y = pixel_y - DIM_SEARCH_WINDOW;
        int global_x = clamp(sw_origin_x + local_x, width);
        int global_y = clamp(sw_origin_y + local_y, height); 

        // Determines global linear index
        int pixel_global_idx = global_y * width + global_x;

        // Loads the assigned pixel into shared memory
        search_window[i] = next_frame[pixel_global_idx];
    }

    __syncthreads(); // waits for loading completion

    // Array of candidates to store the best one for each macroblock
    extern __shared__ Candidate local_best[];   

    // For more clarity the computation of the coordinates of the motion vectors have been separated in two substages
    for (int c = tid; c < num_candidates; c += num_threads) {
        // 1: computes the coordinates of current candidate into the search window
        int candidate_x = c % side;
        int candidate_y = c / side;

        // 2: computes the motion vector coordinates by subtracting the radius of the search window
        int dx = candidate_x - DIM_SEARCH_WINDOW;
        int dy = candidate_y - DIM_SEARCH_WINDOW;

        // Computes SAD for the related candidate
        int sad = compute_sad_v2(reference_block, search_window, candidate_x, candidate_y);

        // If needed, updates thread-local minimum, eventually using same tie-breaking strategy as CPU
        int dist = dx * dx + dy * dy; // uses quadratic distance to avoid sqrt
        if (sad < best_sad ||
           (sad == best_sad && dist < best_dist) ||
           (sad == best_sad && dist == best_dist && (dy < best_dy || (dy == best_dy && dx < best_dx)))) 
        {
            best_sad = sad;
            best_dist = dist;
            best_dx = dx;
            best_dy = dy;
        }
    }
    local_best[tid].sad = best_sad;
    local_best[tid].distance = best_dist;
    local_best[tid].dx = best_dx;
    local_best[tid].dy = best_dy;
    __syncthreads(); // ensures that all thread have written the respective candidates in shared memory

    // Tree-based parallel reduction with O(log(N)) parallel steps
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            Candidate a = local_best[tid];
            Candidate b = local_best[tid + stride];
            if (b.sad < a.sad ||
               (b.sad == a.sad && b.distance < a.distance) ||
               (b.sad == a.sad && b.distance == a.distance && (b.dy < a.dy || (b.dy == a.dy && b.dx < a.dx)))) 
            {
                local_best[tid] = b;
            } 
        } 
        __syncthreads();
    }

    // Only one thread of the block can update the array motion_vectors (for example tid=0)
    if (tid == 0) {
        int mv_idx = blockIdx.y * gridDim.x + blockIdx.x;
        motion_vectors[mv_idx].x = local_best[0].dx;
        motion_vectors[mv_idx].y = local_best[0].dy;
    }
}

__global__ void warping_gpu(unsigned char *start_frame, unsigned char *end_frame, MotionVector *motion_vectors, unsigned char *output_buffer, int width, int height, int num_mb_x) {
    
    const int idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx_x < width && idx_y < height){

        // Gets coordinates of the associated pixel
        const int mb_x = idx_x / DIM_MACRO_BLOCK;
        const int mb_y = idx_y / DIM_MACRO_BLOCK;

        // Pixels from frame0, output_frame, frame2
        float p0, p1, p2;
        // weight
        const float t = 0.5f;

        // idx of correspondent motion vector
        const MotionVector mv = motion_vectors[mb_y * num_mb_x + mb_x];
        const float weight_f = (1.0f - t);
        const int output_idx = (idx_y * width + idx_x) * CHANNELS;
        const float target_x0 = idx_x - t * (float)mv.x;
        const float target_y0 = idx_y - t * (float)mv.y;
        const float target_x2 = idx_x + weight_f * (float)mv.x;
        const float target_y2 = idx_y + weight_f * (float)mv.y;


        // Performs bilinear interpolation for each channel
        #pragma unroll
        for (int c = 0; c < CHANNELS; c++) {
            p0 = bilinear_interpolation(start_frame, target_x0, target_y0, width, height, c);
            p2 = bilinear_interpolation(end_frame,   target_x2, target_y2, width, height, c);
            p1 = (1.0f - t) * p0 + t * p2;

            output_buffer[output_idx + c] = (unsigned char)clamp((int)(p1 + 0.5f), 256);
        }
    }
}

int main(int argc, char** argv) {
    // Gets kernel launch configuration parameters
    if (argc != 4) {
        fprintf(stderr, "Usage: %s bm_blocks warp_x warp_y\n", argv[0]);
        return 1;
    }
    
    const int bm_blocks = atoi(argv[1]);
    const int warp_block_x = atoi(argv[2]);
    const int warp_block_y = atoi(argv[3]);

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

    const size_t frame_size = (size_t)width0 * height0 * CHANNELS;
    const size_t gray_size  = (size_t)width0 * height0;

    // Array of motion vectors
    int blocks_x = (width0 + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;
    int blocks_y = (height0 + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;
    // This variable is used to store the resulting motion field from the CPU version of block matching algorithm
    MotionVector *h_mv_cpu = (MotionVector *)malloc(sizeof(MotionVector) * (size_t)blocks_x * blocks_y);
    // This variable is used to store the resulting motion field from GPU computation host-side, useful for checking its correctness
    MotionVector *h_mv_gpu = (MotionVector *)malloc(sizeof(MotionVector) * (size_t)blocks_x * blocks_y);
    if (!h_mv_cpu || !h_mv_gpu) {
        fprintf(stderr, "Error during dynamic allocation of motion_vectors\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        return 1;
    }

    /* KERNEL CONFIGURATIONS */
    dim3 block_bm(bm_blocks); // no need to have 2D blocks
    dim3 grid_bm(blocks_x, blocks_y); // same structure of the frames
    size_t shared_mem_size = block_bm.x * sizeof(Candidate);

    dim3 block_warp(warp_block_x, warp_block_y);
    dim3 grid_warp(
        (width0 + block_warp.x - 1) / block_warp.x,
        (height0 + block_warp.y - 1) / block_warp.y
    );

    // Human eye detects variation in motion through luminance
    // hence the frames are converted to grayscale to reduce workload by one third
    unsigned char *gray0 = rgb_to_gray(starting_frame, width0, height0);
    unsigned char *gray2 = rgb_to_gray(ending_frame, width0, height0);
    if (gray0 == NULL || gray2 == NULL) {
        fprintf(stderr, "Error converting frames to grayscale\n");
        free(gray0);
        free(gray2);
        free(h_mv_cpu);
        free(h_mv_gpu);
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        return 1;
    }

    // Allocates memory on the device
    unsigned char *d_prev_frame, *d_curr_frame, *d_prev_gray, *d_curr_gray, *d_interp_frame;
    MotionVector *d_motion_vectors;

    CHECK(cudaMalloc((void **)&d_prev_frame, frame_size));
    CHECK(cudaMalloc((void **)&d_curr_frame, frame_size));
    CHECK(cudaMalloc((void **)&d_prev_gray, gray_size));
    CHECK(cudaMalloc((void **)&d_curr_gray, gray_size));
    CHECK(cudaMalloc((void **)&d_interp_frame, frame_size));
    CHECK(cudaMalloc((void **)&d_motion_vectors, sizeof(MotionVector) * (size_t)blocks_x * blocks_y));

    // Transfers input data to device
    CHECK(cudaMemcpy(d_prev_frame, starting_frame, frame_size, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_curr_frame, ending_frame, frame_size, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_prev_gray, gray0, gray_size, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_curr_gray, gray2, gray_size, cudaMemcpyHostToDevice));

    /* BLOCK MATCHING ALGORITHM */
    // Uses cudaEvents to measure the kernel's execution time
    cudaEvent_t start_gpu, end_gpu;

    // Initializes cudaEvents
    CHECK(cudaEventCreate(&start_gpu));
    CHECK(cudaEventCreate(&end_gpu));

    CHECK(cudaEventRecord(start_gpu)); // tracks starting time
    // Motion estimation between previous and current frame -- GPU
    block_matching_gpu<<<grid_bm, block_bm, shared_mem_size>>>(d_prev_gray, d_curr_gray, d_motion_vectors, width0, height0);
    CHECK(cudaEventRecord(end_gpu)); // tracks ending time
    CHECK(cudaEventSynchronize(end_gpu));

    // Computes elapsed time for block matching
    float bm_gpu_time;
    CHECK(cudaEventElapsedTime(&bm_gpu_time, start_gpu, end_gpu));

    CHECK(cudaGetLastError()); // checks for errors

    // Motion estimation between previous and current frame -- CPU
    clock_t start_cpu = clock();
    block_matching_cpu(gray0, gray2, h_mv_cpu, width0, height0);
    clock_t end_cpu = clock();
    double bm_cpu_time = (double)(end_cpu - start_cpu) / CLOCKS_PER_SEC * 1000.0;
    
    // Waits for the output of the GPU and gets the results
    CHECK(cudaMemcpy(h_mv_gpu, d_motion_vectors, sizeof(MotionVector) * (size_t)blocks_x * blocks_y, cudaMemcpyDeviceToHost));
    
    // Verifies the correctness of GPU's motion vectors
    printf("\nChecks for correctness of block matching...\n");
    bool correct = verify_block_matching(h_mv_cpu, h_mv_gpu, (size_t)blocks_x * blocks_y);
    printf(correct ? "Motion Vectors are identical between GPU and CPU\n" : "ERROR: Motion Vectors are NOT identical between GPU and CPU\n");

    // Execute Motion Compensations (Backward Warping)
    unsigned char *h_output_frame_cpu = (unsigned char*)malloc(frame_size);
    if (h_output_frame_cpu == NULL) {
        fprintf(stderr, "Error during dynamic allocation of output_frame (CPU) buffer\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        free(h_mv_cpu);
        free(h_mv_gpu);
        return 1;
    }

    // Variable used to store the interpolated frame from GPU
    unsigned char *h_output_frame_gpu = (unsigned char*)malloc(frame_size);
    if (h_output_frame_gpu == NULL) {
        fprintf(stderr, "Error during dynamic allocation of output_frame (GPU) buffer\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        free(h_mv_cpu);
        free(h_mv_gpu);
        free(h_output_frame_cpu);
        return 1;
    }

    /* WARPING ALGORITHM */
    // Uses cudaEvents to measure the kernel's execution time
    // Generates middle interpolated frame -- GPU
    CHECK(cudaEventRecord(start_gpu));
    warping_gpu<<<grid_warp, block_warp>>>(d_prev_frame, d_curr_frame, d_motion_vectors, d_interp_frame, width0, height0, blocks_x);
    CHECK(cudaEventRecord(end_gpu));
    CHECK(cudaGetLastError());
    // Tracks ending time
    CHECK(cudaEventSynchronize(end_gpu));

    // Computes elapsed time for block matching
    float warp_gpu_time;
    CHECK(cudaEventElapsedTime(&warp_gpu_time, start_gpu, end_gpu));

    // Generates middle interpolated frame -- CPU
    start_cpu = clock();
    warping_cpu(starting_frame, ending_frame, h_mv_cpu, h_output_frame_cpu, width0, height0);
    end_cpu = clock();
    double warp_cpu_time = (double)(end_cpu - start_cpu) / CLOCKS_PER_SEC * 1000.0;

    // Waits for the output of the GPU and gets the results
    CHECK(cudaMemcpy(h_output_frame_gpu, d_interp_frame, frame_size, cudaMemcpyDeviceToHost));

    // Verifies the correctness of GPU's motion vectors
    printf("\nChecks for correctness of warping...\n");
    correct = verify_warping(h_output_frame_cpu, h_output_frame_gpu, frame_size);
    printf(correct ? "Interpolated frames are identical between GPU and CPU\n" : "ERROR: Interpolated frames are NOT identical between GPU and CPU\n");

    // Calculates and prints PSNR between generated frame and ground truth
    double psnr = compute_psnr(h_output_frame_gpu, true_frame, width0, height0);
    printf("The PSNR between the bilinear interpolated frame and ground truth is: %f\n", psnr);

    // Prints interpolated frames
    stbi_write_png("data/frames/frame1_interp_cpu.png", width0, height0, CHANNELS, h_output_frame_cpu, width0 * CHANNELS);
    stbi_write_png("data/frames/frame1_interp_gpu.png", width0, height0, CHANNELS, h_output_frame_gpu, width0 * CHANNELS);

    // Prints statistics
    printf("BLOCK MATCHING STATISTICS:\n");
    printf("Block matching CPU time: %.3f\n", bm_cpu_time);
    printf("Block matching GPU time: %.3f\n", bm_gpu_time);
    printf("Block matching Speedup: %.2f\n", bm_cpu_time / bm_gpu_time);
    printf("BACKWARD WARPING STATISTICS:\n");
    printf("Backward Warping CPU time: %.3f\n", warp_cpu_time);
    printf("Backward Warping GPU time: %.3f\n", warp_gpu_time);
    printf("Warping Speedup: %.2f\n", warp_cpu_time / warp_gpu_time);

    // Frees memory allocated for frames and motion vectors
    free(gray0);
    free(gray2);
    free(h_mv_cpu);
    free(h_mv_gpu);
    free(h_output_frame_cpu);
    free(h_output_frame_gpu);
    stbi_image_free(starting_frame);
    stbi_image_free(true_frame);
    stbi_image_free(ending_frame);

    // Device cleanup
    CHECK(cudaEventDestroy(start_gpu));
    CHECK(cudaEventDestroy(end_gpu));
    CHECK(cudaFree(d_prev_frame));
    CHECK(cudaFree(d_curr_frame));
    CHECK(cudaFree(d_prev_gray));
    CHECK(cudaFree(d_curr_gray));
    CHECK(cudaFree(d_interp_frame));
    CHECK(cudaFree(d_motion_vectors));

    return 0;
}