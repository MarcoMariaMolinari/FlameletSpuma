// Legacy transport is preserved. lesConsistent uses rho*(D+nut/Sct), with D the
// tabulated Favre-PDF mean of lambda/(rho*cp) (unity Lewis number).
// Its filtered chi=2*D*|grad Z|^2+Cchi*(nut/Sct)*Zvar/delta^2 is looked up
// directly: the table chi axis is the PDF-averaged local scalar dissipation rate.

{
    fvScalarMatrix ZEqn
    (
        fvm::ddt(rho, Z)
      + fvm::div(phi, Z)
      - fvm::laplacian
        (
            consistentChi
          ? (rho*(D + turbulence->nut()/Sct))
          : ((muRef + rho*turbulence->nut())/Sct),
            Z
        )
     ==
        fvOptions(rho, Z)
    );

    ZEqn.relax();
    fvOptions.constrain(ZEqn);
    ZEqn.solve();
    fvOptions.correct(Z);

    // |grad Z|^2, computed once per outer iteration and
    // shared by ZvarEqn.H (production) and computeChi.H (resolved chi).
    const volScalarField magSqrGradZ(magSqr(fvc::grad(Z)));

    // Subgrid variance transport (ZvarEqn.H) and scalar dissipation Chi
    // (computeChi.H): resolved molecular part D|grad Z|^2 plus the SGS part,
    // with no lower clip. The normalised segregation S = Zvar/(Z(1-Z)) is
    // formed at its point of use (lookupTableGPU.H) with the pure-stream guard.
    if (usePDF)
    {
        #include "equations/ZvarEqn.H"
    }
    #include "combustion/computeChi.H"

    if (runTime.timeIndex() % diagInterval == 0)
    {
        Info<< "Z    min/max = " << min(Z).value() << ", " << max(Z).value() << nl
            << "Zvar min/max = " << min(Zvar).value() << ", " << max(Zvar).value() << nl
            << "Svar min/max = " << min(Svar).value() << ", " << max(Svar).value() << nl
            << "Chi  min/max = " << min(Chi).value() << ", " << max(Chi).value()
            << endl;
    }
}
