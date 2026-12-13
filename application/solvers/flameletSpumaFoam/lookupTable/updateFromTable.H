// Layer: solver (1 of 2). Prepares the OpenFOAM fields and calls
// flameletTableGPU::lookupBlock (src/flameletModels/gpu/flameletTableGPU.H).
// Included by flameletSpumaFoam.C (initial state and every outer iteration).
//
// Flamelet table look-up, phi = phi(Z, S, chi) (2-D phi(Z, chi) for the
// molecular closure) — GPU only.
//
// A single fused kernel processes the INTERNAL field and then EVERY boundary
// patch: it interpolates T, psi, mu, D and the species, writes T/psi/mu
// into the managed-memory thermo fields, closes density with rho = psi*p,
// writes D into its transport field and scatters the
// species — all on the device. There is no CPU look-up and no host<->device
// field copy. Used both for the initial state and every PIMPLE iteration.

{
    // The look-up inputs (Z, Zvar, Chi, p) are used on every boundary face as
    // their patch fields hold them: SPUMA evaluates zeroGradient patches when
    // they are constructed (zeroGradientFvPatchField.C, extrapolateInternal)
    // and after every solve, Chi gets its face values from the chi closure
    // (computeChi.H), p from the pressure equation.

    // Normalised segregation S = Zvar/(Z(1-Z)) formed ON-THE-FLY here, at its
    // single point of consumption (this file is included both at initialisation
    // and every PIMPLE iteration); the normalised variance is a local
    // temporary, never advected or persisted. Pure-stream guard (the test on Z
    // is made before dividing): within Zeps_ of a pure
    // stream the PDF is a Dirac -> S = 0; divide ONLY in the strict interior, so
    // the ratio of two vanishing numbers can never peg S to SvarMax at Z->0/1.
    // Boundary faces are filled by the field algebra from the boundary values
    // of Z and Zvar, so the fuel inlet (Z=1) correctly gets S = 0.
    if (usePDF)
    {
        Svar =
            pos0(Z - Zeps_)*pos0((1.0 - Zeps_) - Z)
          * ( Zvar/max(Z*(1.0 - Z), Zeps_) );
        Svar.clamp_min(0.0);
        Svar.clamp_max(SvarMax);
    }

    // Table-bound monitors (monitors/*.H): every diagInterval time steps, as
    // the other diagnostics; each costs GPU reductions and MPI reductions.
    const bool monitorNow =
        monitorTableBounds && (runTime.timeIndex() % diagInterval == 0);

    #include "monitors/monitorChiInput.H"
    label satCells[2] = {0, 0}, satBoundary[2] = {0, 0};

    // Field storage, hence the cached species pointers, may move when the
    // mesh changes.
    if (mesh.changing()) Foam::flameletTableGPU::clearBlockCache();

    // --- internal field ---
    {
        const label n = Z.primitiveField().size();
        List<scalar*> Yptrs(Y.size());
        forAll(Y, s) Yptrs[s] = Y[s].primitiveFieldRef().data();

        Foam::flameletTableGPU::lookupBlock
        (
            Z.primitiveField().cdata(),
            Chi.primitiveField().cdata(),
            Svar.primitiveField().cdata(),
            p.primitiveField().cdata(),
            thermo.T().primitiveFieldRef().data(),
            psiRef.primitiveFieldRef().data(),
            muRef.primitiveFieldRef().data(),
            rho.primitiveFieldRef().data(),
            D.primitiveFieldRef().data(),
            Yptrs, n, monitorNow
        );
        if (monitorNow) Foam::flameletTableGPU::saturationCounts(satCells, true);
    }

    // --- boundary patches (same kernel, per patch) ---
    forAll(Z.boundaryField(), patchI)
    {
        const label nf = Z.boundaryField()[patchI].size();
        if (nf == 0) continue;

        List<scalar*> Yptrs(Y.size());
        forAll(Y, s) Yptrs[s] = Y[s].boundaryFieldRef()[patchI].data();

        Foam::flameletTableGPU::lookupBlock
        (
            Z.boundaryField()[patchI].cdata(),
            Chi.boundaryField()[patchI].cdata(),
            Svar.boundaryField()[patchI].cdata(),
            p.boundaryField()[patchI].cdata(),
            thermo.T().boundaryFieldRef()[patchI].data(),
            psiRef.boundaryFieldRef()[patchI].data(),
            muRef.boundaryFieldRef()[patchI].data(),
            rho.boundaryFieldRef()[patchI].data(),
            D.boundaryFieldRef()[patchI].data(),
            Yptrs, nf, monitorNow
        );
    }
    if (monitorNow) Foam::flameletTableGPU::saturationCounts(satBoundary, true);
    #include "monitors/monitorTableSaturation.H"

    if (runTime.timeIndex() % diagInterval == 0)
    {
        Info<< "T   min/max = " << min(thermo.T()).value() << ", "
            << max(thermo.T()).value() << nl
            << "rho min/max = " << min(rho).value() << ", "
            << max(rho).value() << endl;
    }
}
