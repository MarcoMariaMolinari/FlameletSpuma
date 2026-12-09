/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | FlameletSpuma: a GPU flamelet solver for SPUMA
   \\    /   O peration     | (OpenFOAM v2512 GPU fork by CINECA)
    \\  /    A nd           | Copyright (C) 2026 Sapienza University of Rome
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of FlameletSpuma (GPL v3); see the LICENSE file.

Description
    Layer: library (3 of 3). CUDA code, compiled by nvcc; no OpenFOAM
    headers. Called only through flameletTableGPU_bridge.C.

    CUDA kernel and extern "C" host wrappers for the flamelet table lookup
    (single fused kernel, GPU-only; there is no CPU lookup path).

    Interpolation in (Z, S, chi), with the per-node mean local chi of every
    flamelet as chi coordinate (search and weights in flameletInterpolation.H).
    The uploaded axes are Z and S; S has a single node for a 2-D table.
    Property layout per node (nProps = 5 + nSp):

        [0] T       temperature                 [K]
        [1] psi     compressibility rho/p        [s^2/m^2]
        [2] mu      dynamic viscosity            [kg/m/s]
        [3] D       molecular diffusivity        [m^2/s]
        [4] chi     mean local scalar dissipation rate of the node [1/s]
        [5..4+nSp]  species mass fractions       [-]

    The kernel processes a contiguous BLOCK of N entries (internal cells, or the
    faces of one boundary patch) given input/output device pointers, so the same
    code path serves both the internal field and every boundary patch — there is
    no CPU look-up anywhere in the time loop. The table is device-resident and
    read-only (loaded through __ldg). OpenFOAM field storage is CUDA managed
    memory under SPUMA, so field .data() pointers (internal and per-patch) are
    passed straight to the kernel.

\*---------------------------------------------------------------------------*/

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "flameletInterpolation.H"

static constexpr int BLOCK_SIZE = 128;

// Species pointer arrays live on device, one per persistent field block.
// Host shadows detect reallocation without touching device/managed storage.
struct SpeciesPointerBlock
{
    const double* key;
    std::vector<double*> host;
    double** device;
};
static std::vector<SpeciesPointerBlock> speciesBlocks;


using flamelet::P_T; using flamelet::P_PSI; using flamelet::P_MU;
using flamelet::P_D; using flamelet::P_Y0;

//- An unsuccessful lookup must never leave stale thermochemical fields in use.
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "[flameletTableGPU] CUDA error '%s' at %s:%d\n",\
                         cudaGetErrorString(_e), __FILE__, __LINE__);          \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ========================== device memory ==================================

static double* d_tableData = nullptr;   // [nChi*nZvar*nZ * nProps], read-only
static double* d_Z_axis    = nullptr;   // [nZ]
static double* d_Zvar_axis = nullptr;   // [nZvar]  (1 node in 2-D mode)
// Entries whose chi lies below / above the mean-chi range of a (Z, S) corner
// with non-zero weight (saturated lookups), accumulated while counting is on.
static unsigned long long* d_saturation = nullptr;   // [2]

// Species count of the uploaded table; pointer blocks are cached above.
static int      d_Y_cap     = 0;

// Axis sizes are read uniformly by every thread -> constant memory.
__constant__ int c_nChi;
__constant__ int c_nZ;
__constant__ int c_nZvar;
__constant__ int c_nSp;
__constant__ int c_nProps;

// ========================== fused lookup kernel ============================

//
// For each of the N block entries: lookup over (Z, S, chi), then write
// the thermo properties, close density with rho = psi*p, write D into its
// transport field and scatter the species — all in one pass.

__global__
void __launch_bounds__(BLOCK_SIZE, 4)
flameletLookupKernel
(
    const double* __restrict__ tableData,
    const double* __restrict__ Z_axis,
    const double* __restrict__ Zvar_axis,
    const double* __restrict__ Z_in,
    const double* __restrict__ Chi_in,
    const double* __restrict__ Svar_in,
    const double* __restrict__ p_in,
    double* __restrict__ T_out,
    double* __restrict__ psi_out,
    double* __restrict__ mu_out,
    double* __restrict__ rho_out,
    double* __restrict__ D_out,
    double** __restrict__ Y_ptrs,
    unsigned long long* __restrict__ saturation,
    int n
)
{
    const int nProps = c_nProps;
    const int nSp    = c_nSp;
    const int nZ     = c_nZ;
    const int nZvar  = c_nZvar;

    for (int i = blockIdx.x*blockDim.x + threadIdx.x;
         i < n;
         i += gridDim.x*blockDim.x)
    {
        const double Z   = Z_in[i];
        const double Chi = Chi_in[i];
        // Normalised subgrid variance: only meaningful for a 3-D table. In 2-D
        // mode (nZvar==1, Svar_in==nullptr) it uses the single Dirac node and
        // the S weights are (1, 0), so the lookup is bilinear in (Z, chi).
        const double Svar = (Svar_in && nZvar > 1) ? Svar_in[i] : 0.0;

        int    idx[8];
        double w[8];
        bool below, above;
        flamelet::stencil(tableData, Z_axis, nZ, Zvar_axis, nZvar, c_nChi, nProps,
                          Z, Svar, Chi, idx, w, below, above);
        if (saturation)
        {
            if (below) atomicAdd(&saturation[0], 1ull);
            if (above) atomicAdd(&saturation[1], 1ull);
        }

        double T = 0, psi = 0, mu = 0, D = 0;
        for (int k = 0; k < 8; ++k)
        {
            const double wk  = w[k];
            const int    base = idx[k]*nProps;
            T   += wk*__ldg(&tableData[base + P_T]);
            psi += wk*__ldg(&tableData[base + P_PSI]);
            mu  += wk*__ldg(&tableData[base + P_MU]);
            D   += wk*__ldg(&tableData[base + P_D]);
        }

        // Safety clamp of psi to [1e-8, 5e-5] s^2/m^2: keeps rho = psi*p in
        // range if a degenerate interpolation gives an out-of-scale psi. It is
        // inactive for physical gas-phase values.
        psi = fmin(fmax(psi, 1.0e-8), 5.0e-5);

        // Thermo + ideal-gas closure + transport copy, fused.
        T_out[i]        = T;
        psi_out[i]      = psi;
        mu_out[i]       = mu;
        rho_out[i]      = psi*p_in[i];   // ideal gas: rho = psi*p (clamped psi)
        D_out[i]        = D;

        // Species scatter (coalesced across entries for a fixed species).
        for (int sp = 0; sp < nSp; ++sp)
        {
            double y = 0;
            for (int k = 0; k < 8; ++k)
                y += w[k]*__ldg(&tableData[idx[k]*nProps + P_Y0 + sp]);
            Y_ptrs[sp][i] = y;
        }
    }
}

// ========================== host wrappers (extern "C") =====================

extern "C"
{

void flameletGPU_uploadTable
(
    const double* h_tableData,
    const double* h_Z_axis,
    const double* h_Zvar_axis,
    int nZ, int nChi, int nZvar, int nSp, int nProps
)
{
    CUDA_CHECK(cudaMemcpyToSymbol(c_nChi,   &nChi,   sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_nZ,     &nZ,     sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_nZvar,  &nZvar,  sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_nSp,    &nSp,    sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_nProps, &nProps, sizeof(int)));

    const size_t nNodes     = (size_t)nChi*nZvar*nZ;
    const size_t tableBytes  = nNodes*nProps*sizeof(double);

    CUDA_CHECK(cudaMalloc(&d_tableData, tableBytes));
    CUDA_CHECK(cudaMemcpy(d_tableData, h_tableData, tableBytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&d_Z_axis,    nZ   *sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Zvar_axis, nZvar*sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_Z_axis,    h_Z_axis,    nZ   *sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Zvar_axis, h_Zvar_axis, nZvar*sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_saturation, 2*sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_saturation, 0, 2*sizeof(unsigned long long)));

    // Invalidate pointer blocks when the uploaded table changes.
    for (auto& b : speciesBlocks) CUDA_CHECK(cudaFree(b.device));
    speciesBlocks.clear();

    d_Y_cap = nSp;
}

//- Look up one block of n entries (internal cells or one boundary patch).
//  Yptrs_host[0..nSp-1] are the species field data pointers for this block.
void flameletGPU_lookupBlock
(
    const double* Z_in, const double* Chi_in, const double* Svar_in,
    const double* p_in,
    double* T_out, double* psi_out, double* mu_out,
    double* rho_out, double* D_out,
    double** Yptrs_host, int nSp, int countSaturation, int n
)
{
    if (n <= 0) return;

    // Reuse the device-resident species-pointer table for this block.
    if (nSp != d_Y_cap)
    {
        std::fprintf(stderr, "Species pointer count does not match uploaded table\n");
        std::abort();
    }
    double** blockSpecies = nullptr;
    if (nSp)
    {
        auto it=std::find_if(speciesBlocks.begin(),speciesBlocks.end(),
            [=](const SpeciesPointerBlock& b){return b.key==Z_in;});
        if (it==speciesBlocks.end())
        {
            SpeciesPointerBlock b{Z_in, std::vector<double*>(Yptrs_host,Yptrs_host+nSp), nullptr};
            CUDA_CHECK(cudaMalloc(&b.device,nSp*sizeof(double*)));
            CUDA_CHECK(cudaMemcpy(b.device,Yptrs_host,nSp*sizeof(double*),cudaMemcpyHostToDevice));
            speciesBlocks.push_back(std::move(b));
            it=speciesBlocks.end()-1;
        }
        else if (!std::equal(it->host.begin(),it->host.end(),Yptrs_host))
        {
            // Each previous lookup completed before returning, as in SPUMA.
            it->host.assign(Yptrs_host,Yptrs_host+nSp);
            CUDA_CHECK(cudaMemcpy(it->device,Yptrs_host,nSp*sizeof(double*),cudaMemcpyHostToDevice));
        }
        blockSpecies=it->device;
    }

    const int nBlocks = (n + BLOCK_SIZE - 1)/BLOCK_SIZE;
    flameletLookupKernel<<<nBlocks, BLOCK_SIZE>>>
    (
        d_tableData, d_Z_axis, d_Zvar_axis,
        Z_in, Chi_in, Svar_in, p_in,
        T_out, psi_out, mu_out,
        rho_out, D_out, blockSpecies,
        countSaturation ? d_saturation : nullptr,
        n
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

//- Saturated-lookup counters (below, above) accumulated since the last reset.
void flameletGPU_saturationCounts(double* counts, int reset)
{
    unsigned long long h[2] = {0, 0};
    CUDA_CHECK(cudaMemcpy(h, d_saturation, sizeof h, cudaMemcpyDeviceToHost));
    counts[0] = double(h[0]); counts[1] = double(h[1]);
    if (reset) CUDA_CHECK(cudaMemset(d_saturation, 0, sizeof h));
}

void flameletGPU_finalize()
{
    if (d_tableData) CUDA_CHECK(cudaFree(d_tableData));
    if (d_Z_axis)    CUDA_CHECK(cudaFree(d_Z_axis));
    if (d_saturation) CUDA_CHECK(cudaFree(d_saturation));
    d_saturation = nullptr;
    if (d_Zvar_axis) CUDA_CHECK(cudaFree(d_Zvar_axis));
    for (auto& b : speciesBlocks) CUDA_CHECK(cudaFree(b.device));
    speciesBlocks.clear();
    d_tableData = d_Z_axis = d_Zvar_axis = nullptr;
    d_Y_cap = 0;
}

} // extern "C"
