// P19 lab, step E · Reading CUDA (2/3): the softmax of each row, one BLOCK of 256 threads per row.
//
// The 256 threads of a block share a small array in shared memory (__shared__) to combine
// their partial results; __syncthreads() waits until every thread of the block has arrived.
// Compare with softmax_kernel of your kata P19.6: Triton hides the threads and the shared
// memory, and keeps the whole row in registers (this kernel reads the row three times).

#include <cuda_runtime.h>
#include <math.h>  // expf, fmaxf, INFINITY

constexpr int THREADS = 256;  // threads per block: a power of 2, for the tree reduction

__global__ void softmax_rows(const float* in, float* out, int n_cols) {
    __shared__ float scratch[THREADS];  // one value per thread, shared by the block
    const float* row_in = in + (size_t)blockIdx.x * n_cols;  // block b handles row b
    float* row_out = out + (size_t)blockIdx.x * n_cols;
    int t = threadIdx.x;

    // 1. Each thread takes the maximum of its columns t, t + 256, t + 512, ...
    float m = -INFINITY;
    for (int c = t; c < n_cols; c += THREADS) m = fmaxf(m, row_in[c]);
    scratch[t] = m;
    __syncthreads();
    // 2. Tree reduction: 256 values -> 128 -> 64 -> ... -> 1, in scratch[0].
    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (t < stride) scratch[t] = fmaxf(scratch[t], scratch[t + stride]);
        __syncthreads();
    }
    float row_max = scratch[0];
    __syncthreads();  // every thread has read scratch[0] before it is overwritten

    // 3. The same for the sum of exp(x - max).
    float s = 0.0f;
    for (int c = t; c < n_cols; c += THREADS) s += expf(row_in[c] - row_max);
    scratch[t] = s;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    float row_sum = scratch[0];

    // 4. Each thread writes its columns.
    for (int c = t; c < n_cols; c += THREADS) row_out[c] = expf(row_in[c] - row_max) / row_sum;
}

// ----- Host side: the launch, called from Python with ctypes ---------------------------------
extern "C" int launch_softmax_rows(const float* in, float* out, int n_rows, int n_cols) {
    softmax_rows<<<n_rows, THREADS>>>(in, out, n_cols);  // n_rows blocks of 256 threads
    return (int)cudaGetLastError();
}
