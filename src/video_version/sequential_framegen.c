#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "libs/motion_interp.h"
#include "libs/motion_utils.h"

// On Windows popen/pclose start with "_"
#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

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

    if(get_video_dimensions(input_path, &width, &height) == 0) {
        fprintf(stderr, "Error loading video dimensions\n");
        return 1;
    }
    
    if (width <= 0 || height <= 0) {
        fprintf(stderr, "Invalid video dimensions\n");
        return 1;
    }

    size_t frame_size = (size_t)width * height * CHANNELS;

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

    // Allocating memory for frames
    unsigned char *prev_frame = malloc(frame_size);
    unsigned char *curr_frame = malloc(frame_size);
    unsigned char *interp_frame = malloc(frame_size);

    int blocks_x = (width + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;
    int blocks_y = (height + DIM_MACRO_BLOCK - 1) / DIM_MACRO_BLOCK;
    MotionVector *motion_vectors = malloc(sizeof(*motion_vectors) * (size_t)blocks_x * blocks_y);

    if (!prev_frame || !curr_frame || !interp_frame || !motion_vectors) {
        fprintf(stderr, "Error allocating memory\n");
        return 1;
    }

    // Reads the first frame (Frame 0)
    if (fread(prev_frame, 1, frame_size, pipe_in) != frame_size) {
        fprintf(stderr, "Error reading first frame\n");
        return 1;
    }

    // Converte subito in scala di grigi il primo frame
    unsigned char *prev_gray = rgb_to_gray(prev_frame, width, height);
    if (!prev_gray) {
        fprintf(stderr, "Error in grayscale conversion\n");
        return 1;
    }

    long frame_count = 0;

    // Now reading in loop
    while (fread(curr_frame, 1, frame_size, pipe_in) == frame_size) {
        unsigned char *curr_gray = rgb_to_gray(curr_frame, width, height);
        if (!curr_gray) {
            fprintf(stderr, "Error in grayscale conversion\n");
            break;
        }

        // Motion estimation between previous and current frame
        block_matching_cpu(prev_gray, curr_gray, motion_vectors, width, height);

        // Generating middle interpolated frame
        warping_cpu(prev_frame, curr_frame, motion_vectors, interp_frame, width, height);

        // Writing in output the previous and newly generated frame
        fwrite(prev_frame, 1, frame_size, pipe_out);
        fwrite(interp_frame, 1, frame_size, pipe_out);

        unsigned char *temp_rgb = prev_frame;
        prev_frame = curr_frame;
        curr_frame = temp_rgb;

        free(prev_gray);
        prev_gray = curr_gray;

        frame_count++;
        if (frame_count % 30 == 0) {
            printf("Completed %ld seconds of video (%ld original frames)...\r", frame_count / 30, frame_count);
            fflush(stdout);
        }
    }

    // Writes last frame
    fwrite(prev_frame, 1, frame_size, pipe_out);
    printf("\n Frame generation completed! Total original frames processed: %ld\n", frame_count + 1);

    free(prev_gray);
    free(prev_frame);
    free(curr_frame);
    free(interp_frame);
    free(motion_vectors);

    pclose(pipe_in);
    pclose(pipe_out);

    return 0;
}