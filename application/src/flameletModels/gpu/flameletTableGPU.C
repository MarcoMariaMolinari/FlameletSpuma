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
    Layer: library (2 of 2). Implements flameletTableGPU.H with the SPUMA
    executor: one foamExecutor::parallelFor per block of entries, compiled
    like the rest of SPUMA (no .cu file, no extern "C").

    Interpolation in (Z, S, chi), with the per-node mean local chi of every
    flamelet as chi coordinate (search and weights in flameletInterpolation.H).
    The stored axes are Z and S; S has a single node for a 2-D table.
    Property layout per node (nProps = 5 + nSp):

        [0] T       temperature                 [K]
        [1] psi     compressibility rho/p        [s^2/m^2]
        [2] mu      dynamic viscosity            [kg/m/s]
        [3] D       molecular diffusivity        [m^2/s]
        [4] chi     mean local scalar dissipation rate of the node [1/s]
        [5..4+nSp]  species mass fractions       [-]

    The table, its axes, the cached species pointers of each block and the
    saturation counters live in SPUMA pool memory (managed under CUDA), so their raw pointers are
    valid inside the lambda, like the field data() pointers.

\*---------------------------------------------------------------------------*/

#include "flameletTableGPU.H"
#include "flameletInterpolation.H"
#include "executors.H"
#include "Atomics.H"
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

// * * * * * * * * * * * * * * * * Local data  * * * * * * * * * * * * * * * //

namespace
{

using Foam::List;
using Foam::label;
using Foam::poolSwitch;

//- Device-visible copy of the table and the saturation counters.
struct deviceTable
{
    List<double> data;          // [nChi*nZvar*nZ * nProps]
    List<double> zAxis;         // [nZ]
    List<double> sAxis;         // [nZvar]  (1 node in 2-D mode)
    // Entries whose chi lies below / above the mean-chi range of a (Z, S)
    // corner with non-zero weight, accumulated while counting is on.
    // Counted as doubles: exact up to 2^53, unlike a 32-bit label.
    List<double> saturation;    // [2]
    int nZ, nChi, nZvar, nSp, nProps;

    // Species field pointers per block (internal field, each patch), keyed
    // on the block's Z pointer and rewritten only when the pointers change,
    // so the hot path does no pool allocation.
    struct speciesBlock
    {
        const double* key;
        List<double*> ptrs;
        speciesBlock(const double* k, label n)
        :
            key(k), ptrs(n, nullptr, poolSwitch(true))
        {}
    };
    std::vector<std::unique_ptr<speciesBlock>> speciesBlocks;

    deviceTable(const Foam::flameletTable& t)
    :
        data(label(t.nChi()*t.nZvar()*t.nZ()*t.nProps()), poolSwitch(true)),
        zAxis(t.nZ(), poolSwitch(true)),
        sAxis(t.nZvar(), poolSwitch(true)),
        saturation(2, 0.0, poolSwitch(true)),
        nZ(t.nZ()), nChi(t.nChi()), nZvar(t.nZvar()),
        nSp(t.nSpecies()), nProps(t.nProps())
    {
        std::copy(t.data(), t.data() + data.size(), data.begin());
        std::copy(t.zAxis(), t.zAxis() + nZ, zAxis.begin());
        std::copy(t.zvarAxis(), t.zvarAxis() + nZvar, sAxis.begin());
    }
};

deviceTable* table_ = nullptr;

} // End anonymous namespace


// * * * * * * * * * * * * * * * * Functions * * * * * * * * * * * * * * * * //

void Foam::flameletTableGPU::initializeGPU(const flameletTable& table)
{
    delete table_;
    table_ = new deviceTable(table);
}


void Foam::flameletTableGPU::finalizeGPU()
{
    delete table_;
    table_ = nullptr;
}


void Foam::flameletTableGPU::lookupBlock
(
    const double* Z_in,
    const double* Chi_in,
    const double* Svar_in,
    const double* p_in,
    double* T_out,
    double* psi_out,
    double* mu_out,
    double* rho_out,
    double* D_out,
    const UList<double*>& Yptrs,
    const label n,
    const bool countSaturation
)
{
    if (n <= 0) return;

    if (!table_ || Yptrs.size() != table_->nSp)
    {
        FatalErrorInFunction
            << "Table not initialised or species pointer count "
            << Yptrs.size() << " does not match the table"
            << abort(FatalError);
    }

    // Species field pointers of this block, in device-visible memory
    // (cached per block, see deviceTable::speciesBlocks).
    deviceTable::speciesBlock* blk = nullptr;
    for (auto& b : table_->speciesBlocks)
    {
        if (b->key == Z_in) { blk = b.get(); break; }
    }
    if (!blk)
    {
        table_->speciesBlocks.emplace_back
        (
            new deviceTable::speciesBlock(Z_in, Yptrs.size())
        );
        blk = table_->speciesBlocks.back().get();
    }
    List<double*>& Ylist = blk->ptrs;
    if (!std::equal(Yptrs.cbegin(), Yptrs.cend(), Ylist.cbegin()))
    {
        std::copy(Yptrs.cbegin(), Yptrs.cend(), Ylist.begin());
    }

    // Everything the lambda uses is captured by value.
    const double* tableData = table_->data.cdata();
    const double* Z_axis    = table_->zAxis.cdata();
    const double* Zvar_axis = table_->sAxis.cdata();
    double* const* Y_ptrs   = Ylist.cdata();
    double* saturation = countSaturation ? table_->saturation.data() : nullptr;
    const int nChi   = table_->nChi;
    const int nZ     = table_->nZ;
    const int nZvar  = table_->nZvar;
    const int nSp    = table_->nSp;
    const int nProps = table_->nProps;

    using flamelet::P_T; using flamelet::P_PSI; using flamelet::P_MU;
    using flamelet::P_D; using flamelet::P_Y0;

    // For entry i: lookup over (Z, S, chi), then write the thermo properties,
    // close density with rho = psi*p, write D and scatter the species.
    auto lookup = [=](label i)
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
        flamelet::stencil(tableData, Z_axis, nZ, Zvar_axis, nZvar, nChi, nProps,
                          Z, Svar, Chi, idx, w, below, above);
        if (saturation)
        {
            if (below) foamAtomic::AtomicAdd(saturation[0], 1.0);
            if (above) foamAtomic::AtomicAdd(saturation[1], 1.0);
        }

        double T = 0, psi = 0, mu = 0, D = 0;
        for (int k = 0; k < 8; ++k)
        {
            const double wk  = w[k];
            const int    base = idx[k]*nProps;
            T   += wk*tableData[base + P_T];
            psi += wk*tableData[base + P_PSI];
            mu  += wk*tableData[base + P_MU];
            D   += wk*tableData[base + P_D];
        }

        // Safety clamp of psi to [1e-8, 5e-5] s^2/m^2: keeps rho = psi*p in
        // range if a degenerate interpolation gives an out-of-scale psi. It is
        // inactive for physical gas-phase values.
        psi = fmin(fmax(psi, 1.0e-8), 5.0e-5);

        T_out[i]   = T;
        psi_out[i] = psi;
        mu_out[i]  = mu;
        rho_out[i] = psi*p_in[i];   // ideal gas: rho = psi*p (clamped psi)
        D_out[i]   = D;

        for (int sp = 0; sp < nSp; ++sp)
        {
            double y = 0;
            for (int k = 0; k < 8; ++k)
                y += w[k]*tableData[idx[k]*nProps + P_Y0 + sp];
            Y_ptrs[sp][i] = y;
        }
    };

    foamExecutor exec;
    exec.parallelFor(lookup, n);    // returns after the device has finished
}


void Foam::flameletTableGPU::saturationCounts(double counts[2], const bool reset)
{
    counts[0] = counts[1] = 0;
    if (!table_) return;
    List<double>& s = table_->saturation;
    counts[0] = s[0]; counts[1] = s[1];
    if (reset) s[0] = s[1] = 0;
}


// ************************************************************************* //
