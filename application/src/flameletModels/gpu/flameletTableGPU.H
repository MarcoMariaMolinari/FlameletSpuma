/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | FlameletSpuma: a GPU flamelet solver for SPUMA
   \\    /   O peration     | (OpenFOAM v2512 GPU fork by CINECA)
    \\  /    A nd           | Copyright (C) 2026 Sapienza University of Rome
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of FlameletSpuma.

    FlameletSpuma is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    FlameletSpuma is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
    or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with FlameletSpuma.  If not, see <http://www.gnu.org/licenses/>.

Namespace
    Foam::flameletTableGPU

Description
    Layer: library (2 of 2). Called by the solver
    (lookupTable/updateFromTable.H); implemented in flameletTableGPU.C with
    one SPUMA foamExecutor::parallelFor per block.

    GPU API for the flamelet table lookup.

    The host-resident table (\c Foam::flameletTable) is copied once into SPUMA
    pool memory as a single read-only flat tensor plus the Z and
    normalised-variance (S) axes; S has a single node for a 2-D table. The chi
    coordinate is the per-node mean local chi stored in the tensor, so no chi
    axis is stored. Thereafter a SINGLE fused parallelFor (\c lookupBlock),
    for a contiguous block of entries (the internal field, or the faces of one
    boundary patch), in parallel:

      - trilinear-interpolates \f$(Z,S,\chi)\to(T,\psi,\mu,D,Y_k)\f$, writing
        T/psi/mu straight into the (managed-memory) thermo field pointers;
      - closes density with the ideal-gas EoS \f$\rho = \psi\,p\f$;
      - writes \f$D\f$ into its transport field; and
      - scatters the species into the per-species field pointers.

    Both internal cells and every boundary patch are processed this way,
    so there is NO CPU look-up in the time loop. No \c thermo.correct() and no
    host<->device copy of the fields take place: SPUMA allocates every OpenFOAM
    field in CUDA managed memory, so the raw \c data() pointers (internal and
    per-patch) are valid on the device.

SourceFiles
    flameletTableGPU.C

\*---------------------------------------------------------------------------*/

#ifndef flameletTableGPU_H
#define flameletTableGPU_H

#include "UList.H"
#include "flameletTable.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

namespace flameletTableGPU
{

// ---- lifecycle ------------------------------------------------------------

//- Copy the host flat table + axes to pool memory (called once at start-up).
void initializeGPU(const flameletTable& table);

//- Free the table copy.
void finalizeGPU();

// ---- per-block fused look-up ----------------------------------------------

//- Fused look-up for one block of \p n entries (internal cells, or the faces
//  of a single boundary patch). Writes T/psi/mu, sets rho = psi*p, writes
//  D and scatters the species.
//  All pointers are managed-memory device pointers for this block; \p Yptrs
//  holds the nSpecies species field data pointers for the same block.
//- Fused lookup; Svar selects the normalized subgrid variance.
//  A null Svar pointer selects the Dirac slice.
void lookupBlock
(
    const scalar* Z,
    const scalar* Chi,
    const scalar* Svar,
    const scalar* p,
    scalar* T,
    scalar* psi,
    scalar* mu,
    scalar* rho,
    scalar* D,
    const UList<scalar*>& Yptrs,
    const label n,
    const bool countSaturation = false
);

//- Saturated lookups since the last reset: [0] entries with chi below and
//  [1] above the mean-chi range of a (Z, S) corner with non-zero weight.
//  Only lookups made with countSaturation are counted.
void saturationCounts(label counts[2], const bool reset);

//- Forget the cached species pointers of every block. Call it when the mesh
//  changes (the field storage, hence the pointers, may be reallocated), as
//  fvMesh clears its own device caches on a mesh change.
void clearBlockCache();

} // End namespace flameletTableGPU

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
