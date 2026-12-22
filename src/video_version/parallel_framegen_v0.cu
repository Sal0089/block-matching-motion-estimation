#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <limits.h>
#include "algorithms/motion_interp.h"

#define BM_THREADS_PER_BLOCK 256

// On Windows popen/pclose start with "_"
#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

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
        
        local_best[tid].distance = best_distance;
        local_best[tid].dx = dx;
        local_best[tid].dy = dy;
        local_best[tid].sad = local_minimum;
    }

    // At this point each thread has computated its local best candidate
    // Use tree-based parallel reduction to lower the complexity from O(N) to O(log(N))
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

// Utility function to get video dimensions using ffprobe
int get_video_dimensions(const char *filename, int *width, int *height) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 \"%s\"", filename);

    FILE *fp = popen(cmd, "r");
    if (!fp) return 0;

    int ok = (fscanf(fp, "%dx%d", width, height) == 2);
    pclose(fp);
    return ok;
}

int main(int argc, char** argv) {

    const char *input_path = "data/test_vid30fps.mp4";
    const char *output_path = "data/test_vid60fps.mp4";
    int width = 0, height = 0;

    if (get_video_dimensions(input_path, &width, &height) == 0) {
        fprintf(stderr, "Error loading video dimensions\n");
        return 1;
    }
    
    if (width <= 0 || height <= 0) {
        fprintf(stderr, "Invalid video dimensions\n");
        return 1;
    }

    const size_t frame_size = (size_t)width * height * CHANNELS;
    const size_t gray_size  = (size_t)width * height;

    // Decoding video
    char cmd_in[512];
    snprintf(cmd_in, sizeof(cmd_in), "ffmpeg -i \"%s\" -f image2pipe -pix_fmt rgb24 -vcodec rawvideo -", input_path);

    // Encoding video ror 60fps
    char cmd_out[512];
    snprintf(cmd_out, sizeof(cmd_out), "ffmpeg -y -f rawvideo -vcodec rawvideo -pix_fmt rgb24 -s %dx%d -r 60 -i - -c:v libx264 -pix_fmt yuv420p -crf 18 -preset fast \"%s\"", width, height, output_path);

    FILE *pipe_in = popen(cmd_in, "rb");
    if (!pipe_in) {
        fprintf(stderr, "Error opening FFmpeg input pipe\n");
        return 1;
    }

    FILE *pipe_out = popen(cmd_out, "wb");
    if (!pipe_out) {
        fprintf(stderr, "Error opening FFmpeg output pipe\n");
        pclose(pipe_in);
        return 1;
    }

    // Allocates memory for frames on host
    unsigned char *h_prev_frame = (unsigned char*)malloc(frame_size);
    unsigned char *h_curr_frame = (unsigned char*)malloc(frame_size);
    unsigned char *h_interp_frame = (unsigned char*)malloc(frame_size);
    // TODO -- aggiungere variabile in cui salvare risultato del warping della GPU per poi fare controllo 
    // con una verifyWarping() da implementare

    int blocks_x = (width + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;
    int blocks_y = (height + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;
    // This variable is used to store the resulting motion field from the CPU version of block matching algorithm
    MotionVector *h_mv_cpu = (MotionVector *)malloc(sizeof(MotionVector) * (size_t)blocks_x * blocks_y);
    // This variable is used to store the resulting motion field from GPU computation host-side, useful for checking its correctness
    MotionVector *h_mv_gpu = (MotionVector *)malloc(sizeof(MotionVector) * (size_t)blocks_x * blocks_y);
    if (!h_prev_frame || !h_curr_frame || !h_interp_frame || !h_mv_cpu || !h_mv_gpu) {
        fprintf(stderr, "Error during the memory allocation on CPU\n");
        return 1;
    }

    /* KERNEL CONFIGURATIONS -- TEMPORARY VALUES */
    dim3 block_bm(BM_THREADS_PER_BLOCK); // 1D configuration
    dim3 grid_bm((blocks_x + block_bm.x - 1) / block_bm.x,
            (blocks_y + block_bm.y - 1) / block_bm.y);

    dim3 block_warp(1, 1);
    dim3 grid_warp(1, 1);

    // Reads the first frame (Frame 0)
    if (fread(h_prev_frame, 1, frame_size, pipe_in) != frame_size) {
        fprintf(stderr, "Error reading first frame\n");
        return 1;
    }

    // Converts the first frame from RGB to grayscale
    unsigned char *h_prev_gray = rgb_to_gray(h_prev_frame, width, height);
    if (!h_prev_gray) {
        fprintf(stderr, "Error in grayscale conversion\n");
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

    long frame_count = 0;

    // Now reading in loop
    while (fread(h_curr_frame, 1, frame_size, pipe_in) == frame_size) {
        unsigned char *h_curr_gray = rgb_to_gray(h_curr_frame, width, height);
        if (!h_curr_gray) {
            fprintf(stderr, "Error in grayscale conversion\n");
            break;
        }

        // Transfers input data to device
        CHECK(cudaMemcpy(d_prev_frame, h_prev_frame, frame_size, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_curr_frame, h_curr_frame, frame_size, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_prev_gray, h_prev_gray, gray_size, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_curr_gray, h_curr_gray, gray_size, cudaMemcpyHostToDevice));

        /* BLOCK MATCHING ALGORITHM */
        // Motion estimation between previous and current frame -- GPU
        block_matching_gpu<<<grid_bm, block_bm>>>(d_prev_gray, d_curr_gray, d_motion_vectors, width, height);
        CHECK(cudaGetLastError());
        // Motion estimation between previous and current frame -- CPU
        block_matching_cpu(h_prev_gray, h_curr_gray, h_mv_cpu, width, height);
        
        // Waits for the output of the GPU and gets the results
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(h_mv_gpu, d_motion_vectors, sizeof(MotionVector) * (size_t)blocks_x * blocks_y, cudaMemcpyDeviceToHost));
        
        // Verifies the correctness of GPU's motion vectors
        printf("\nChecks for correctness of block matching...\n");
        bool correct = verifyBlockMatching(h_mv_cpu, h_mv_gpu, (size_t)blocks_x * blocks_y);
        printf(correct ? "Motion Vectors are identical between GPU and CPU\n" : "ERROR: Motion Vectors are NOT identical between GPU and CPU\n");

        /* WARPING ALGORITHM */
        // Generates middle interpolated frame -- GPU
        warping_gpu<<<grid_warp, block_warp>>>(d_prev_frame, d_curr_frame, d_motion_vectors, d_interp_frame, width, height);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        // Generates middle interpolated frame -- CPU
        warping_cpu(h_prev_frame, h_curr_frame, h_mv_cpu, h_interp_frame, width, height);

        // Writing in output the previous and newly generated frame
        fwrite(h_prev_frame, 1, frame_size, pipe_out);
        fwrite(h_interp_frame, 1, frame_size, pipe_out);

        unsigned char *temp_rgb = h_prev_frame;
        h_prev_frame = h_curr_frame;
        h_curr_frame = temp_rgb;

        free(h_prev_gray);
        h_prev_gray = h_curr_gray;

        frame_count++;
        if (frame_count % 30 == 0) {
            printf("Completed %ld seconds of video (%ld original frames)...\r", frame_count / 30, frame_count);
            fflush(stdout);
        }
    }

    // Writes last frame
    fwrite(h_prev_frame, 1, frame_size, pipe_out);
    printf("\n Frame generation completed! Total original frames processed: %ld\n", frame_count + 1);

    // Host cleanup
    free(h_prev_gray);
    free(h_prev_frame);
    free(h_curr_frame);
    free(h_interp_frame);
    free(h_mv_cpu);
    free(h_mv_gpu);

    pclose(pipe_in);
    pclose(pipe_out);
    
    // Device cleanup
    CHECK(cudaFree(d_prev_frame));
    CHECK(cudaFree(d_curr_frame));
    CHECK(cudaFree(d_prev_gray));
    CHECK(cudaFree(d_curr_gray));
    CHECK(cudaFree(d_interp_frame));
    CHECK(cudaFree(d_motion_vectors));

    return 0;
}