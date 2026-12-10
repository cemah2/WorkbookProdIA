// P19 lab, step E · Reading CUDA (1/3): the addition of two vectors, one THREAD per element.
//
// Compiled and run on a GPU by run_cuda.py (Kaggle). Compare with add_kernel of your kata
// P19.5: there, one PROGRAM handles a whole block of values; here, each thread handles one.

#include <cuda_runtime.h>

// __global__: a kernel, launched from the CPU and run on the GPU by many threads at once.
__global__ void vector_add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // the global number of this thread
    if (i < n) {                                     // the mask of CUDA: a plain if
        out[i] = x[i] + y[i];
    }
}

// ----- Host side: the launch, called from Python with ctypes ---------------------------------
// extern "C": keep the plain name "launch_vector_add" in the compiled library.
extern "C" int launch_vector_add(const float* x, const float* y, float* out, int n) {
    int threads = 256;                          // threads per block (a multiple of 32: warps)
    int blocks = (n + threads - 1) / threads;   // ceil(n / 256) blocks: the grid
    vector_add<<<blocks, threads>>>(x, y, out, n);
    return (int)cudaGetLastError();             // 0 if the launch went well
}
