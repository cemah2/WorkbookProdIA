// P19 lab, step E · Reading CUDA (3/3): C = A @ B by tiles of 16 x 16, in shared memory.
//
// A block of 16 x 16 threads computes a 16 x 16 tile of C, one element per thread. Along K,
// the block copies a tile of A and a tile of B into shared memory (each thread copies ONE
// value of each), waits, multiplies them, waits again. Compare with matmul_kernel of your kata
// P19.7: in Triton, tl.load of a tile and tl.dot do all this, and the compiler picks the
// threads, the shared memory and the Tensor Core instructions.

#include <cuda_runtime.h>

constexpr int TILE = 16;

__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];  // a tile of A, shared by the 256 threads of the block
    __shared__ float Bs[TILE][TILE];  // a tile of B
    int row = blockIdx.y * TILE + threadIdx.y;  // the element of C computed by this thread
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;                           // in a register, private to the thread

    for (int k0 = 0; k0 < K; k0 += TILE) {
        int ka = k0 + threadIdx.x;  // the column of A copied by this thread
        int kb = k0 + threadIdx.y;  // the row of B copied by this thread
        As[threadIdx.y][threadIdx.x] = (row < M && ka < K) ? A[(size_t)row * K + ka] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (kb < K && col < N) ? B[(size_t)kb * N + col] : 0.0f;
        __syncthreads();  // the two tiles are complete
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();  // everyone is done with these tiles before the next ones are copied
    }
    if (row < M && col < N) C[(size_t)row * N + col] = acc;
}

// ----- Host side: the launch, called from Python with ctypes ---------------------------------
extern "C" int launch_matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(TILE, TILE);                                   // 16 x 16 = 256 threads per block
    dim3 blocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);  // x: tiles of columns, y: of rows
    matmul_tiled<<<blocks, threads>>>(A, B, C, M, N, K);
    return (int)cudaGetLastError();
}
