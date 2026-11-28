// Compressible pressure equation for p_rgh = p - rho*gh (buoyancy on).
// Form of SPUMA v2512 buoyantPimpleFoam/pEqn.H, with the same split-form
// fvc::ddt(rho) + psi*correction(fvm::ddt(p_rgh)) and arithmetic rhorAUf as
// pEqn.H. Differences from buoyantPimpleFoam, all inherited from pEqn.H:
//   * rho = psi*p from the table (no thermo.correctRho(psi*p - psip0));
//   * no pRefCell / initialMass branch (open, compressible domains);
//   * pressureControl acts on p; if it clips, p_rgh is re-synchronised.
// Only the consistent no / transonic no branch exists (checked at start-up).

{
const volScalarField& gh = ghPtr();
const surfaceScalarField& ghf = ghfPtr();
volScalarField& p_rgh = p_rghPtr();

volScalarField rAU(1.0/UEqn.A());
surfaceScalarField rhorAUf("rhorAUf", fvc::interpolate(rho*rAU));
volVectorField HbyA(constrainHbyA(rAU*UEqn.H(), U, p_rgh));

if (pimple.nCorrPISO() <= 1)
{
    tUEqn.clear();
}

surfaceScalarField phig(-rhorAUf*ghf*fvc::snGrad(rho)*mesh.magSf());

surfaceScalarField phiHbyA
(
    "phiHbyA",
    (
        fvc::flux(rho*HbyA)
      + MRF.zeroFilter(rhorAUf*fvc::ddtCorr(rho, U, phi))
    )
  + phig
);

MRF.makeRelative(fvc::interpolate(rho), phiHbyA);

// Update the pressure BCs to ensure flux consistency
constrainPressure(p_rgh, rho, U, phiHbyA, rhorAUf, MRF);

fvScalarMatrix p_rghDDtEqn
(
    fvc::ddt(rho) + psi*correction(fvm::ddt(p_rgh))
  + fvc::div(phiHbyA)
 ==
    fvOptions(psi, p_rgh, rho.name())
);

while (pimple.correctNonOrthogonal())
{
    fvScalarMatrix p_rghEqn
    (
        p_rghDDtEqn
      - fvm::laplacian(rhorAUf, p_rgh)
    );

    p_rghEqn.solve(p_rgh.select(pimple.finalInnerIter()));

    if (pimple.finalNonOrthogonalIter())
    {
        // Calculate the conservative fluxes
        phi = phiHbyA + p_rghEqn.flux();

        // Explicitly relax pressure for momentum corrector
        p_rgh.relax();

        // Correct the momentum source with the pressure gradient flux
        // calculated from the relaxed pressure
        // reconstructCached = fvc::reconstruct with cached inverse tensor
        U = HbyA + rAU*reconstructCached((phig + p_rghEqn.flux())/rhorAUf);
        U.correctBoundaryConditions();
        fvOptions.correct(U);
    }
}

p = p_rgh + rho*gh;

// Backstop clamp on the static pressure (see pEqn.H); keep p_rgh consistent.
if (pressureControl.limit(p))
{
    p_rgh = p - rho*gh;
    p_rgh.correctBoundaryConditions();
}

#include "rhoEqn.H"
#include "compressibleContinuityErrs.H"

rho = psi*p;
}
