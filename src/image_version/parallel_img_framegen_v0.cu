#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <limits.h>
#define STB_IMAGE_IMPLEMENTATION
#include "libs/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "libs/stb_image_write.h"
#include "algorithms/motion_interp.h"

#define BM_THREADS_PER_BLOCK 256

// Error checking macro
#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__); \
        fprintf(stderr, "code: %d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

// TODO: BISOGNA CREARE UNA LIBRERIA NUOVA PER LE FUNZIONI CUDA (MOLTE FUNZIONI DEVONO DIVENTARE __host__ __device__
typedef struct {
    int sad;
    int distance;
    int dx;
    int dy;
} Candidate;

// Block matching naive parallel implementation: a thread block is mapped to a macroblock
__global__ void block_matching_gpu(unsigned char *prev_frame, unsigned char *curr_frame, MotionVector *motion_vectors, int width, int height) {
    // Determines thread idx
    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    // Gets the dimension of the search window side 
    int side = (2 * DIM_SEARCH_WINDOW + 1); 
    int num_candidates = side * side;

    // Computes the coordinates of the current macroblock
    int bx = blockIdx.x * DIM_MACRO_BLOCK;
    int by = blockIdx.y * DIM_MACRO_BLOCK;

    // Variable that tracks the minimum value of SAD found by a single thread (if it computes more than one SAD)
    int local_minimum = INT_MAX;
    int best_distance = INT_MAX;
    int best_dx = 0;
    int best_dy = 0;

    // Array of candidates to store the best one for each macroblock
    __shared__ Candidate local_best[BM_THREADS_PER_BLOCK];

    // For more clarity the computation of the coordinates of the motion vectors have been separated in two substages
    for (int c = tid; c < num_candidates; c += num_threads) {
        // Computes the coordinates of current candidate
        int candidate_x = c % side;
        int candidate_y = c / side;
        // Computes the motion vector coordinates by subtracting the radius of the search window
        int dx = candidate_x - DIM_SEARCH_WINDOW;
        int dy = candidate_y - DIM_SEARCH_WINDOW;

        // Computes SAD for the related candidate
        int candidate_sad = compute_sad(prev_frame, curr_frame, bx, by, dx, dy, width, height);

        // If needed, updates thread-local minimum, eventually using same tie-breaking strategy as CPU
        int dist = dx * dx + dy * dy;

        if (candidate_sad < local_minimum ||
           (candidate_sad == local_minimum && dist < best_distance) ||
           (candidate_sad == local_minimum && dist == best_distance &&
           (dy < best_dy || (dy == best_dy && dx < best_dx)))) {

            local_minimum = candidate_sad;
            best_distance = dist;
            best_dx = dx;
            best_dy = dy;
        }
        
        local_best[c].distance = best_distance;
        local_best[c].dx = dx;
        local_best[c].dy = dy;
        local_best[c].sad = local_minimum;
    }

    // At this point each thread has computated its local best candidate
    // Use tree-based parallel reduction to lower the complexity from O(N^2) to O(log(N))
    for (int stride = blockDim.x; stride > 0; stride /= 2) {
        if (tid < stride ) {
            // TODO
        }
        __syncthreads();
    }
}

__global__ void warping_gpu(unsigned char *start_frame, unsigned char *end_frame, MotionVector *motion_vectors, unsigned char *output_buffer, int width, int height) {

}

// Utility function used to check the correctness of the block matching output, using cpu_result as ground truth
bool verifyBlockMatching(MotionVector *cpu_result, MotionVector *gpu_result, size_t size) {
    for (size_t i = 0; i < size; i++) {
        if (cpu_result[i].x != gpu_result[i].x || cpu_result[i].y != gpu_result[i].y) {
            printf("Mismatch at index %zu: CPU=(%d, %d), GPU=(%d, %d)\n",
                   i, cpu_result[i].x, cpu_result[i].y, gpu_result[i].x, gpu_result[i].y);
            return false;
        }
    }
    return true;
}

// TODO
bool verifyWarping() {
    return true;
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

    /* KERNEL CONFIGURATIONS -- TEMPORARY VALUES */
    dim3 block_bm(BM_THREADS_PER_BLOCK); // 1D configuration
    dim3 grid_bm((blocks_x + block_bm.x - 1) / block_bm.x,
            (blocks_y + block_bm.y - 1) / block_bm.y);

    dim3 block_warp(1, 1);
    dim3 grid_warp(1, 1);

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
    // Motion estimation between previous and current frame -- GPU
    block_matching_gpu<<<grid_bm, block_bm>>>(d_prev_gray, d_curr_gray, d_motion_vectors, width0, height0);
    CHECK(cudaGetLastError());
    // Motion estimation between previous and current frame -- CPU
    block_matching_cpu(gray0, gray2, h_mv_cpu, width0, height0);
    
    // Waits for the output of the GPU and gets the results
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_mv_gpu, d_motion_vectors, sizeof(MotionVector) * (size_t)blocks_x * blocks_y, cudaMemcpyDeviceToHost));
    
    // Verifies the correctness of GPU's motion vectors
    printf("\nChecks for correctness of block matching...\n");
    bool correct = verifyBlockMatching(h_mv_cpu, h_mv_gpu, (size_t)blocks_x * blocks_y);
    printf(correct ? "Motion Vectors are identical between GPU and CPU\n" : "ERROR: Motion Vectors are NOT identical between GPU and CPU\n");

    // The motion vectors calculated will be now applied to all 3 of the RGB channels
    // grayscale frames are no longer useful and can now be freed
    free(gray0);
    free(gray2);
    // Execute Motion Compensations (Backward Warping)
    unsigned char *output_frame = (unsigned char*)malloc(frame_size);
    if (output_frame == NULL) {
        fprintf(stderr, "Error during dynamic allocation of output_frame buffer\n");
        stbi_image_free(starting_frame);
        stbi_image_free(true_frame);
        stbi_image_free(ending_frame);
        free(h_mv_cpu);
        free(h_mv_gpu);
        return 1;
    }

    // TODO -- aggiungere variabile in cui salvare risultato del warping della GPU per poi fare controllo 
    // con una verifyWarping() da implementare

    /* WARPING ALGORITHM */
    // Generates middle interpolated frame -- GPU
    warping_gpu<<<grid_warp, block_warp>>>(d_prev_frame, d_curr_frame, d_motion_vectors, d_interp_frame, width0, height0);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    // Generates middle interpolated frame -- CPU
    warping_cpu(starting_frame, ending_frame, h_mv_cpu, output_frame, width0, height0);

    // Calculates and prints PSNR between generated frame and ground truth
    double psnr = compute_psnr(output_frame, true_frame, width0, height0);
    printf("The PSNR between the bilinear interpolated frame and ground truth is: %f\n", psnr);
    stbi_write_png("data/frames/frame1_bilinear.png", width0, height0, CHANNELS, output_frame, width0 * CHANNELS);

    // Frees memory allocated for frames and motion vectors
    free(h_mv_cpu);
    free(h_mv_gpu);
    free(output_frame);
    stbi_image_free(starting_frame);
    stbi_image_free(true_frame);
    stbi_image_free(ending_frame);

    // Device cleanup
    CHECK(cudaFree(d_prev_frame));
    CHECK(cudaFree(d_curr_frame));
    CHECK(cudaFree(d_prev_gray));
    CHECK(cudaFree(d_curr_gray));
    CHECK(cudaFree(d_interp_frame));
    CHECK(cudaFree(d_motion_vectors));

    return 0;
}