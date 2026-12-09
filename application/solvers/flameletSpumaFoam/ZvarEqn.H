// Mixture-fraction variance transport (subgrid/turbulent). Production Cg*mut*|grad Z|^2,
// dissipation Cd*rho*omega*Zvar with omega = nu_sgs/delta^2 (LES) or eps/k (RANS).
//
// The scalar dissipation Chi fed to the table is computed separately
// (computeChi.H) and does not enter this equation.
//
// Realizability: 0 <= Zvar <= Z(1-Z). The Svar pure-stream guard in updateFromTable.H
// removes the S-pegging that clamp could cause at Z->1.
{
    const volScalarField mut(turbulence->mut());

    tmp<volScalarField> tomega =
        lesChi
      ? (turbulence->nut()/delta2)
      : (turbulence->epsilon()/(turbulence->k() + kSmall));
    const volScalarField& omega = tomega();

    // Dissipation coefficient made CONSISTENT with the chi closure fed to the table
    // (see ZEqn.H). LES: sink = rho*chi_SGS = (Cchi/Sct)*rho*omega*Zvar, with
    // chi_SGS = Cchi*(nut/Sct)*Zvar/delta^2 in the convention chi = 2*D*|grad Z|^2 of
    // lesConsistent (= 2*rho*chi_SGS in the half convention of the legacy les model);
    // for RANS chi = Cchi*(eps/k)*Zvar is itself the variance dissipation (Cd=Cchi).
    const scalar CdEff = lesChi ? (Cchi_/Sct) : Cchi_;

    fvScalarMatrix ZvarEqn
    (
        fvm::ddt(rho, Zvar)
      + fvm::div(phi, Zvar)
      - fvm::laplacian
        (
            consistentChi
          ? (rho*D + mut/Sct)
          : ((muRef + mut)/Sct),
            Zvar
        )
     ==
        (consistentChi ? 2.0/Sct : Cg_)*mut*magSqrGradZ
      - fvm::Sp(CdEff*rho*omega, Zvar)
      + fvOptions(rho, Zvar)
    );

    ZvarEqn.relax();
    fvOptions.constrain(ZvarEqn);
    ZvarEqn.solve();
    fvOptions.correct(Zvar);

    Zvar.clamp_min(0.0);
    Zvar = min(Zvar, max(Z*(1.0 - Z), dimensionedScalar(dimless, Zero)));
}
