// Momentum predictor. Effective viscosity uses the tabulated laminar mu
// (thermo.mu, written by the table look-up) plus the turbulent contribution; no thermo.correct() is involved.
// buoyancy on: pressure + gravity source in the p_rgh form of buoyantPimpleFoam.

MRF.correctBoundaryVelocity(U);

// Effective viscosity built once. Constructed from the tmp, so it keeps the
// expression name and the laplacian/div scheme keys do not change.
const volScalarField muEff(muRef + rho*turbulence->nut());

tmp<fvVectorMatrix> tUEqn
(
    fvm::ddt(rho, U) + fvm::div(phi, U)
  + MRF.DDt(rho, U)
  - fvm::laplacian(muEff, U)
  - fvc::div(muEff*dev2(fvc::grad(U)().T()))
 ==
    fvOptions(rho, U)
);
fvVectorMatrix& UEqn = tUEqn.ref();

UEqn.relax();
fvOptions.constrain(UEqn);

if (pimple.momentumPredictor())
{
    if (buoyancy)
    {
        // buoyantPimpleFoam UEqn.H; reconstructCached = fvc::reconstruct
        // with the mesh-only inverse tensor cached (reconstructCached.H)
        solve
        (
            UEqn
         ==
            reconstructCached
            (
                (
                  - ghfPtr()*fvc::snGrad(rho)
                  - fvc::snGrad(p_rghPtr())
                )*mesh.magSf()
            )
        );
    }
    else
    {
        solve(UEqn == -fvc::grad(p));
    }
    fvOptions.correct(U);
}
