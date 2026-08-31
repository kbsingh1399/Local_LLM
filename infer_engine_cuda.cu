/**
 * Bare-Metal CUDA Acceleration Kernels for NVIDIA GTX 1650 (Turing sm_75)
 * Vectorized GEMV Matrix-Vector Multiplication & Quantized Tensor Offloading
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdint.h>

#define WARP_SIZE 32

// Warp reduction sum helper
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// Block reduction sum helper
__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

// FP16 to FP32 converter on device
__device__ __forceinline__ float d_fp16_to_fp32(uint16_t h) {
    half* ph = (half*)&h;
    return __half2float(*ph);
}

// CUDA Kernel: FP32 GEMV Matrix-Vector Multiply: y = W * x
__global__ void gemv_f32_cuda_kernel(
    float* __restrict__ y,
    const float* __restrict__ W,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    const float* row_ptr = W + row * cols;

    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        sum += row_ptr[col] * x[col];
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        y[row] = sum;
    }
}

// CUDA Kernel: Q4_0 Quantized GEMV Matrix-Vector Multiply
__global__ void gemv_q4_0_cuda_kernel(
    float* __restrict__ y,
    const uint8_t* __restrict__ W_bytes,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    // In Q4_0, block size is 32 elements (18 bytes: 2 bytes d + 16 bytes qs)
    int nb = cols / 32;
    size_t row_bytes = (size_t)nb * 18;
    const uint8_t* row_base = W_bytes + (size_t)row * row_bytes;

    float sum = 0.0f;

    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const uint8_t* block_ptr = row_base + b * 18;
        uint16_t d_fp16 = *(const uint16_t*)block_ptr;
        float d = d_fp16_to_fp32(d_fp16);
        const uint8_t* qs = block_ptr + 2;
        const float* px = x + b * 32;

        #pragma unroll
        for (int i = 0; i < 16; i++) {
            uint8_t byte = qs[i];
            int8_t v0 = (int8_t)(byte & 0x0F) - 8;
            int8_t v1 = (int8_t)(byte >> 4) - 8;
            sum += ((float)v0 * d) * px[i];
            sum += ((float)v1 * d) * px[i + 16];
        }
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        y[row] = sum;
    }
}

// Host C-Linkable Launchers
extern "C" {

void cuda_gemv_f32(float* d_y, const float* d_W, const float* d_x, int rows, int cols, cudaStream_t stream) {
    int threads = (cols < 256) ? 128 : 256;
    int blocks = rows;
    gemv_f32_cuda_kernel<<<blocks, threads, 0, stream>>>(d_y, d_W, d_x, rows, cols);
}

void cuda_gemv_q4_0(float* d_y, const uint8_t* d_W_bytes, const float* d_x, int rows, int cols, cudaStream_t stream) {
    int threads = (cols / 32 < 256) ? 128 : 256;
    int blocks = rows;
    gemv_q4_0_cuda_kernel<<<blocks, threads, 0, stream>>>(d_y, d_W_bytes, d_x, rows, cols);
}

bool check_cuda_device(int* vram_mb) {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        return false;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (vram_mb) {
        *vram_mb = (int)(prop.totalGlobalMem / (1024 * 1024));
    }
    printf("[*] CUDA Device Detected: %s (Compute %d.%d, %d MB VRAM)\n", 
           prop.name, prop.major, prop.minor, (int)(prop.totalGlobalMem / (1024 * 1024)));
    return true;
}

}
