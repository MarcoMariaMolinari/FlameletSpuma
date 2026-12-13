// Compressible pressure equation: split ddt form of SPUMA rhoPimpleFoam/pEqn.H,
// flux fvc::flux(rho*HbyA) and corrector ordering of reactingFoam/pEqn.H:
//   fvc::ddt(rho) + psi*correction(fvm::ddt(p)) - fvm::laplacian(rhorAUf, p)
//
// psi = rho_tab/pRef is d(rho)/dp at fixed composition: pressure enters the
// thermochemical state only through rho = psi*p in the lookup kernel, while
// T, psi, mu, D and Y depend on (Z, S, chi) only. The implicit operator is
// the same as with fvm::ddt(psi, p); the split form anchors the explicit
// part on the tabulated density. On entry rho = psi*p holds (set by the
// lookup or by the end of the previous corrector).

volScalarField rAU(1.0/UEqn.A());

// Arithmetic face interpolation of rho*rAU, as in rhoPimpleFoam.
surfaceScalarField rhorAUf("rhorAUf", fvc::interpolate(rho*rAU));
volVectorField HbyA(constrainHbyA(rAU*UEqn.H(), U, p));

if (pimple.nCorrPISO() <= 1)
{
    tUEqn.clear();
}

if (pimple.transonic())
{
    // Transonic form, as in reactingFoam.
    surfaceScalarField phid
    (
        "phid",
        fvc::interpolate(psi)
       *(
            fvc::flux(HbyA)
          + MRF.zeroFilter
            (
                rhorAUf*fvc::ddtCorr(rho, U, phi)/fvc::interpolate(rho)
            )
        )
    );

    MRF.makeRelative(fvc::interpolate(psi), phid);

    while (pimple.correctNonOrthogonal())
    {
        fvScalarMatrix pEqn
        (
            fvm::ddt(psi, p)
          + fvm::div(phid, p)
          - fvm::laplacian(rhorAUf, p)
         ==
            fvOptions(psi, p, rho.name())
        );

        pEqn.solve(p.select(pimple.finalInnerIter()));

        if (pimple.finalNonOrthogonalIter())
        {
            phi == pEqn.flux();
        }
    }
}
else
{
    surfaceScalarField phiHbyA
    (
        "phiHbyA",
        fvc::flux(rho*HbyA)
      + MRF.zeroFilter(rhorAUf*fvc::ddtCorr(rho, U, phi))
    );

    MRF.makeRelative(fvc::interpolate(rho), phiHbyA);

    constrainPressure(p, rho, U, phiHbyA, rhorAUf, MRF);

    // Split form: explicit fvc::ddt(rho) from the tabulated density plus the
    // implicit correction psi*correction(fvm::ddt(p)).
    fvScalarMatrix pDDtEqn
    (
        fvc::ddt(rho) + psi*correction(fvm::ddt(p))
      + fvc::div(phiHbyA)
     ==
        fvOptions(psi, p, rho.name())
    );

    while (pimple.correctNonOrthogonal())
    {
        fvScalarMatrix pEqn(pDDtEqn - fvm::laplacian(rhorAUf, p));

        pEqn.solve(p.select(pimple.finalInnerIter()));

        if (pimple.finalNonOrthogonalIter())
        {
            phi = phiHbyA + pEqn.flux();
        }
    }
}

#include "rhoEqn.H"
#include "compressibleContinuityErrs.H"

// Explicitly relax pressure for momentum corrector
p.relax();

U = HbyA - rAU*fvc::grad(p);
U.correctBoundaryConditions();
fvOptions.correct(U);

// Pressure limiter. It clips cells individually after phi and U have been
// updated, so it is not conservative; it is meant to act only as a safeguard.
if (pressureControl.limit(p))
{
    p.correctBoundaryConditions();
}

rho = psi*p;
