/*---------------------------------------------------------------------------*\
  createBuoyancyFields.H  (flameletSpumaFoam)

  Optional gravity: standard p_rgh formulation of buoyantPimpleFoam (v2512).
  Switched by flameletProperties 'buoyancy' (default off). When off, none of
  the objects below exists, constant/g is NOT read and the solver runs the
  original p formulation unchanged (UEqn.H / pEqn.H else-branches).
  When on: g from constant/g (meshObjects::gravity, readGravitationalAcceleration.H),
  hRef from constant/hRef (READ_IF_PRESENT, readhRef.H), gh/ghf as in gh.H,
  p_rgh MUST_READ (its boundary conditions are required).
  NB: hRef here is a height; the table pressure pRefTable is unrelated.
\*---------------------------------------------------------------------------*/

const Switch buoyancy =
    flameletProperties.getOrDefault<Switch>("buoyancy", false);

autoPtr<uniformDimensionedScalarField> hRefPtr;
autoPtr<volScalarField> ghPtr;
autoPtr<surfaceScalarField> ghfPtr;
autoPtr<volScalarField> p_rghPtr;

if (buoyancy)
{
    if (pimple.dict().getOrDefault<bool>("consistent", false))
    {
        FatalIOErrorInFunction(flameletProperties)
            << "buoyancy on is implemented for consistent no only (p_rghEqn.H)"
            << exit(FatalIOError);
    }
    if (pimple.dict().getOrDefault<bool>("transonic", false))
    {
        FatalIOErrorInFunction(flameletProperties)
            << "buoyancy on is implemented for transonic no only (p_rghEqn.H)"
            << exit(FatalIOError);
    }

    #include "readGravitationalAcceleration.H"

    // readhRef.H, kept registered for the lifetime of the run (prghPressure
    // and prghTotalPressure look "hRef" up in the mesh database)
    Info<< "\nReading hRef" << endl;
    hRefPtr.reset
    (
        new uniformDimensionedScalarField
        (
            IOobject
            (
                "hRef",
                runTime.constant(),
                mesh.thisDb(),
                IOobject::READ_IF_PRESENT,
                IOobject::NO_WRITE
            ),
            dimensionedScalar(word::null, dimLength, Zero)
        )
    );
    const uniformDimensionedScalarField& hRef = hRefPtr();

    // gh.H
    Info<< "Calculating field g.h\n" << endl;
    dimensionedScalar ghRef
    (
        mag(g.value()) > SMALL
      ? g & (cmptMag(g.value())/mag(g.value()))*hRef
      : dimensionedScalar("ghRef", g.dimensions()*dimLength, 0)
    );
    const auto oldConsistency = FieldBase::localBoundaryConsistency(0);
    ghPtr.reset(new volScalarField("gh", (g & mesh.C()) - ghRef));
    ghfPtr.reset(new surfaceScalarField("ghf", (g & mesh.Cf()) - ghRef));
    FieldBase::localBoundaryConsistency(oldConsistency);

    Info<< "Buoyancy on: g = " << g.value() << ", hRef = " << hRef.value()
        << " m; solving for p_rgh = p - rho*gh" << endl;

    Info<< "Reading field p_rgh\n" << endl;
    p_rghPtr.reset
    (
        new volScalarField
        (
            IOobject
            (
                "p_rgh",
                runTime.timeName(),
                mesh,
                IOobject::MUST_READ,
                IOobject::AUTO_WRITE
            ),
            mesh
        )
    );
    // p_rgh = p - rho*gh is set after the initial table look-up
    // (flameletSpumaFoam.C), when rho is the tabulated density.
    mesh.setFluxRequired(p_rghPtr().name());
}

#include "initialization/reconstructCached.H"
