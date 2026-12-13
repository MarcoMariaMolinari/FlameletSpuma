/*---------------------------------------------------------------------------*\
  setRDeltaT.H  (flameletSpumaFoam)

  Local-time-stepping (LTS) reciprocal time-step from the flow Courant number.
  Chemistry time scales are not applicable (tabulated chemistry). Based on the
  OpenFOAM rhoPimpleFoam LTS template (GPL v3).
\*---------------------------------------------------------------------------*/

{
    volScalarField& rDeltaT = trDeltaT.ref();

    const dictionary& pimpleDict = pimple.dict();

    const scalar maxCo(pimpleDict.get<scalar>("maxCo"));
    const scalar maxDeltaT(pimpleDict.getOrDefault<scalar>("maxDeltaT", GREAT));
    const scalar rDeltaTSmoothingCoeff
    (
        pimpleDict.getOrDefault<scalar>("rDeltaTSmoothingCoeff", 0.1)
    );
    const scalar rDeltaTDampingCoeff
    (
        pimpleDict.getOrDefault<scalar>("rDeltaTDampingCoeff", 1.0)
    );

    Info<< "Time scales min/max:" << endl;

    volScalarField rDeltaT0("rDeltaT0", rDeltaT);

    // Flow time scale
    {
        rDeltaT.ref() =
        (
            fvc::surfaceSum(mag(phi))()()
           /((2*maxCo)*mesh.V()*rho())
        );

        // Limit the largest time scale (=> smallest reciprocal time)
        rDeltaT.clamp_min(1/maxDeltaT);

        Info<< "    Flow        = "
            << 1/gMax(rDeltaT.primitiveField()) << ", "
            << 1/gMin(rDeltaT.primitiveField()) << endl;
    }

    rDeltaT.correctBoundaryConditions();

    if (rDeltaTSmoothingCoeff < 1)
    {
        fvc::smooth(rDeltaT, rDeltaTSmoothingCoeff);
    }

    if
    (
        rDeltaTDampingCoeff < 1
     && runTime.timeIndex() > runTime.startTimeIndex() + 1
    )
    {
        rDeltaT = max(rDeltaT, (scalar(1) - rDeltaTDampingCoeff)*rDeltaT0);
    }

    rDeltaT.correctBoundaryConditions();

    Info<< "    Overall     = "
        << 1/gMax(rDeltaT.primitiveField())
        << ", " << 1/gMin(rDeltaT.primitiveField()) << endl;
}
