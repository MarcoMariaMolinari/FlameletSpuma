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

Application
    flameletSpumaFoam

Group
    grpCombustionSolvers

Description
    GPU-accelerated, ideal-gas steady-laminar-flamelet solver for SPUMA (the GPU
    fork of OpenFOAM v2512 by CINECA).

    Solves the compressible PIMPLE pressure-velocity system together with
    transport equations for the mean mixture fraction Z and, for the
    turbulent (RANS) and LES closures, its variance Zvar. The scalar
    dissipation rate chi is closed algebraically (chiModel: molecular
    chi = 2 D |grad Z|^2, or a resolved + SGS form based on Zvar, with D
    tabulated). All thermochemistry (T, psi, mu, D, species) is obtained from
    a pre-integrated flamelet manifold phi = phi(Z, S, chi), S = Zvar/(Z(1-Z))
    (phi(Z, chi) for the molecular closure), by a
    device-resident trilinear interpolation
    (Foam::flameletTableGPU); there is no online chemistry and no
    thermo.correct() of an equation of state.

    Density closes the compressible loop through rho = psi*p with
    psi = rho_tab/pRef, rho_tab being the harmonic Favre-PDF mean of the
    flamelet density; psi = 1/(R T) holds only at zero variance.

    GPU strategy:
      * every field lives in CUDA managed memory, so field .data() pointers are
        passed straight to the look-up kernel — no host/device copies;
      * the manifold is uploaded once and stays device-resident, read-only;
      * a single fused kernel does the look-up, rho = psi*p and the species
        scatter per PIMPLE iteration;
      * the pressure Poisson and scalar systems are solved by the SPUMA GPU
        linear solvers selected in fvSolution (e.g. PCG+aDIC).

\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "deviceInits.H"
#include "turbulentFluidThermoModel.H"
#include "psiThermo.H"
#include "pimpleControl.H"
#include "pressureControl.H"
#include "fvOptions.H"
#include "localEulerDdtScheme.H"
#include "fvcSmooth.H"

// Host-side table reader and GPU lookup interface.
#include "flameletTable.H"
#include "flameletTableGPU.H"
#include "tableBoundsGPU.H"
#include "gpuMappedFvPatchVectorField.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    argList::addNote
    (
        "GPU-accelerated ideal-gas steady-laminar-flamelet solver"
    );

    #include "postProcess.H"

    #include "addCheckCaseOptions.H"
    #include "addMemoryPoolOptions.H"
    #include "setRootCaseLists.H"
    #include "initDevice.H"
    #include "createMemoryPool.H"
    #include "createTime.H"
    #include "createMesh.H"
    #include "createControl.H"
    #include "createTimeControls.H"
    #include "initialization/createFields.H"
    #include "initialization/createFieldRefs.H"
    #include "initialization/createBuoyancyFields.H"
    #include "initContinuityErrs.H"

    turbulence->validate();

    // ===== GPU: upload the device-resident table, then set the initial
    //       thermochemical state from it on the device (no CPU look-up) =====
    Foam::flameletTableGPU::initializeGPU(manifold);

    #include "combustion/lookupTableGPU.H"   // initial GPU look-up: T,psi,mu,rho,Y,D

    // Initial scalar dissipation rate, from the same closure as the in-loop
    // ZEqn.H (combustion/computeChi.H). For a fresh start Zvar = 0 -> chi is
    // the resolved part only; on restart it follows the read Zvar. The
    // normalised segregation S is NOT set here: it is formed on-the-fly in
    // lookupTableGPU.H (which already ran the initial look-up above and runs
    // every PIMPLE iteration), so there is one guard-consistent definition and
    // no stale/duplicated Svar.
    {
        const volScalarField magSqrGradZ(magSqr(fvc::grad(Z)));
        #include "combustion/computeChi.H"
    }
    Chi.clamp_min(0.0);

    if (buoyancy)
    {
        // buoyantPimpleFoam createFields.H: force p_rgh consistent with p,
        // here with the tabulated density of the initial look-up.
        p_rghPtr() = p - rho*ghPtr();
    }

    // compressibleCreatePhi.H already reads phi when present. Preserve that
    // pressure-corrected flux on restart; rho*U is not its face equivalent.
    // With no saved phi, initialise after the table has supplied the density.
    if (phi.typeHeaderOk<surfaceScalarField>(true))
    {
        Info<< "Preserving phi read from " << phi.instance() << endl;
    }
    else
    {
        phi = linearInterpolate(rho*U) & mesh.Sf();
        Info<< "Initialising phi from tabulated rho and U" << endl;
    }

    if (!LTS)
    {
        #include "compressibleCourantNo.H"
        #include "setInitialDeltaT.H"
    }

    // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

    Info<< "\nStarting time loop\n" << endl;

    while (runTime.run())
    {
        #include "readTimeControls.H"

        if (LTS)
        {
            #include "equations/setRDeltaT.H"
        }
        else
        {
            #include "compressibleCourantNo.H"
            #include "setDeltaT.H"
        }

        ++runTime;
        Info<< "Time = " << runTime.timeName() << nl << endl;

        #include "rhoEqn.H"

        while (pimple.loop())
        {
            #include "equations/UEqn.H"
            #include "equations/ZEqn.H"    // Z, Zvar and the chi closure

            // GPU table look-up: T, psi, mu, D, Y (+ rho = psi*p), fused.
            #include "combustion/lookupTableGPU.H"

            // --- Pressure corrector loop
            while (pimple.correct())
            {
                if (pimple.consistent())
                {
                    #include "equations/pcEqn.H"
                }
                else if (buoyancy)
                {
                    #include "equations/p_rghEqn.H"
                }
                else
                {
                    #include "equations/pEqn.H"
                }
            }

            if (pimple.turbCorr())
            {
                turbulence->correct();
            }
        }

        runTime.write();
        runTime.printExecutionTime(Info);
    }

    flameletGPU_finalizeBounds();
    Foam::flameletTableGPU::finalizeGPU();

    Info<< "End\n" << endl;

    return 0;
}


// ************************************************************************* //
