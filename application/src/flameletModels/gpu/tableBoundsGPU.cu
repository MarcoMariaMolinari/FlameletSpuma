#include "tableBoundsGPU.H"
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

#define BOUNDS_CUDA(call) do { const cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "tableBounds CUDA error: %s\n", cudaGetErrorString(err)); \
        std::abort(); } } while (0)

namespace
{
constexpr int threads = 128;
// One workspace per MPI process/device, reused for all internal/patch blocks.
// Calls use the default stream and return only after the five results are copied.
double* workspace = nullptr;
int capacity = 0;
__global__ void chiBoundsKernel
(
    const double* values, int n, double lower, double upper, double* blocks
)
{
    __shared__ double scratch[5][threads];
    const int lane = threadIdx.x;
    double below = 0, above = 0, bad = 0, lo = DBL_MAX, hi = -DBL_MAX;
    for (int i = blockIdx.x*blockDim.x + lane; i < n; i += gridDim.x*blockDim.x)
    {
        const double v = values[i];
        if (!isfinite(v)) { bad += 1; continue; }
        below += v < lower;
        above += v > upper;
        lo = fmin(lo, v); hi = fmax(hi, v);
    }
    scratch[0][lane] = below; scratch[1][lane] = above; scratch[2][lane] = bad;
    scratch[3][lane] = lo; scratch[4][lane] = hi;
    __syncthreads();
    for (int offset = threads/2; offset; offset /= 2)
    {
        if (lane < offset)
        {
            for (int j = 0; j < 3; ++j) scratch[j][lane] += scratch[j][lane+offset];
            scratch[3][lane] = fmin(scratch[3][lane], scratch[3][lane+offset]);
            scratch[4][lane] = fmax(scratch[4][lane], scratch[4][lane+offset]);
        }
        __syncthreads();
    }
    if (!lane)
        for (int j = 0; j < 5; ++j) blocks[5*blockIdx.x+j] = scratch[j][0];
}
// Keep the final reduction on device. Counts are exact integers representable
// as double; min/max retain the original finite-value and empty-input rules.
__global__ void finishBoundsKernel(const double* partial, int n, double* result)
{
    __shared__ double scratch[5][threads];
    const int lane = threadIdx.x;
    double below=0, above=0, bad=0, lo=DBL_MAX, hi=-DBL_MAX;
    for (int i=lane; i<n; i+=threads)
    {
        below += partial[5*i]; above += partial[5*i+1]; bad += partial[5*i+2];
        lo=fmin(lo,partial[5*i+3]); hi=fmax(hi,partial[5*i+4]);
    }
    scratch[0][lane]=below; scratch[1][lane]=above; scratch[2][lane]=bad;
    scratch[3][lane]=lo; scratch[4][lane]=hi;
    __syncthreads();
    for (int offset=threads/2; offset; offset/=2)
    {
        if (lane<offset)
        {
            for (int j=0;j<3;++j) scratch[j][lane]+=scratch[j][lane+offset];
            scratch[3][lane]=fmin(scratch[3][lane],scratch[3][lane+offset]);
            scratch[4][lane]=fmax(scratch[4][lane],scratch[4][lane+offset]);
        }
        __syncthreads();
    }
    if (!lane) for (int j=0;j<5;++j) result[j]=scratch[j][0];
}
}

extern "C" void flameletGPU_finalizeBounds()
{
    if (workspace) BOUNDS_CUDA(cudaFree(workspace));
    workspace=nullptr; capacity=0;
}

extern "C" void flameletGPU_chiBounds
(
    const double* values, int n, double lower, double upper, double* stats
)
{
    stats[0] = stats[1] = stats[2] = 0;
    stats[3] = DBL_MAX; stats[4] = -DBL_MAX;
    if (n <= 0) return;
    const int blocks = std::min(4096, (n+threads-1)/threads);
    if (blocks > capacity)
    {
        if (workspace) BOUNDS_CUDA(cudaFree(workspace));
        BOUNDS_CUDA(cudaMalloc(&workspace, 5*(blocks+1)*sizeof(double)));
        capacity=blocks;
    }
    double* result=workspace+5*capacity;
    chiBoundsKernel<<<blocks, threads>>>(values, n, lower, upper, workspace);
    BOUNDS_CUDA(cudaGetLastError());
    finishBoundsKernel<<<1, threads>>>(workspace, blocks, result);
    BOUNDS_CUDA(cudaGetLastError());
    // This synchronous copy is the only host/device hand-off: five scalars.
    BOUNDS_CUDA(cudaMemcpy(stats, result, 5*sizeof(double), cudaMemcpyDeviceToHost));
}
