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
    Layer: library (2 of 3). Implements flameletTableGPU.H on the OpenFOAM
    side; the .cu is compiled by nvcc, which cannot include OpenFOAM headers,
    so the two sides talk through extern "C" functions.

    Foam-facing bridge between the solver and the CUDA wrappers in
    flameletTableGPU.cu. Marshals the host flat table / axes and the managed
    field pointers across the extern "C" boundary. The flat tensor is already
    produced in device layout by Foam::flameletTable, so the upload is a direct
    forward — no flattening is needed here.

\*---------------------------------------------------------------------------*/

#include "flameletTableGPU.H"

// * * * * * * * * * * * * * extern "C" CUDA wrappers  * * * * * * * * * * * //

extern "C"
{
    void flameletGPU_uploadTable
    (
        const double* h_tableData,
        const double* h_Z_axis,
        const double* h_Zvar_axis,
        int nZ, int nChi, int nZvar, int nSp, int nProps
    );

    void flameletGPU_lookupBlock
    (
        const double* Z_in, const double* Chi_in, const double* Svar_in,
        const double* p_in,
        double* T_out, double* psi_out, double* mu_out,
        double* rho_out, double* D_out,
        double** Yptrs_host, int nSp, int countSaturation, int n
    );

    void flameletGPU_saturationCounts(double* counts, int reset);

    void flameletGPU_finalize();
}


// * * * * * * * * * * * * * * Foam bridge functions  * * * * * * * * * * * * //

void Foam::flameletTableGPU::initializeGPU(const flameletTable& table)
{
    flameletGPU_uploadTable
    (
        table.data(),
        table.zAxis(),
        table.zvarAxis(),
        int(table.nZ()),
        int(table.nChi()),
        int(table.nZvar()),
        int(table.nSpecies()),
        int(table.nProps())
    );
}


void Foam::flameletTableGPU::lookupBlock
(
    const double* Z,
    const double* Chi,
    const double* Svar,
    const double* p,
    double* T,
    double* psi,
    double* mu,
    double* rho,
    double* D,
    const UList<double*>& Yptrs,
    const label n,
    const bool countSaturation
)
{
    flameletGPU_lookupBlock
    (
        Z, Chi, Svar, p,
        T, psi, mu,
        rho, D,
        const_cast<double**>(Yptrs.cdata()),
        int(Yptrs.size()), int(countSaturation), int(n)
    );
}


void Foam::flameletTableGPU::saturationCounts(double counts[2], const bool reset)
{
    flameletGPU_saturationCounts(counts, int(reset));
}


void Foam::flameletTableGPU::finalizeGPU()
{
    flameletGPU_finalize();
}


// ************************************************************************* //
