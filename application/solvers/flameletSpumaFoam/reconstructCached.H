/*---------------------------------------------------------------------------*\
  reconstructCached.H  (flameletSpumaFoam, buoyancy on only)

  Why: fvc::reconstruct (SPUMA v2512 src/finiteVolume/finiteVolume/fvc/
  fvcReconstruct.C:78) evaluates
      inv(fvc::surfaceSum(SfHat*mesh.Sf())) & surfaceSum(SfHat*ssf)
  at EVERY call. In SPUMA inv(tensorField) is NOT ported to the GPU
  (tensorField.C:58-63: serial TFOR_ALL_F_OP_F_FUNC loop calling
  Tensor::safeInv, which is not FOAM_DEVICE): the mesh-only tensor field
  migrates device->host->device through unified memory at each call.
  Here the inverse tensor depends on the mesh only, so it is
  evaluated ONCE, with the same expression, types and patch types as
  fvcReconstruct.C:64,78-79, and reused.

  Numerics: identical to fvc::reconstruct, hence to buoyantPimpleFoam
  (UEqn.H, pEqn.H): same SfHat, same surfaceSum, same safeInv (host, in both
  cases), same dot product, extrapolatedCalculated patches and
  correctBoundaryConditions (fvcReconstruct.C:79,83). Only memoisation of
  a mesh-only quantity. Static meshes only: FatalError if the mesh moves or
  changes (the cached tensor would be stale).

  Used by UEqn.H and p_rghEqn.H in the buoyancy branch only; the buoyancy
  off path keeps fvc::grad(p) and is untouched.
\*---------------------------------------------------------------------------*/

autoPtr<volTensorField> invReconPtr;

if (buoyancy)
{
    if (mesh.moving() || mesh.changing())
    {
        FatalErrorInFunction
            << "buoyancy on caches inv(fvc::surfaceSum(SfHat*Sf)) for "
            << "fvc::reconstruct: static meshes only"
            << exit(FatalError);
    }

    // fvcReconstruct.C:64,78 (tensor part), evaluated once
    const surfaceVectorField SfHat(mesh.Sf()/mesh.magSf());
    invReconPtr.reset
    (
        new volTensorField
        (
            "invRecon",
            inv(fvc::surfaceSum(SfHat*mesh.Sf()))
        )
    );
    Info<< "Buoyancy on: inverse reconstruct tensor cached ("
        << returnReduce(invReconPtr().size(), sumOp<label>())
        << " cells)" << nl << endl;
}

// fvc::reconstruct(ssf) of fvcReconstruct.C:55-86 with the cached inverse
auto reconstructCached =
    [&](const tmp<surfaceScalarField>& tssf) -> tmp<volVectorField>
{
    if (mesh.moving() || mesh.changing())
    {
        FatalErrorInFunction
            << "reconstructCached: mesh moved or changed after caching"
            << exit(FatalError);
    }

    const surfaceScalarField& ssf = tssf();

    surfaceVectorField SfHat(mesh.Sf()/mesh.magSf());

    tmp<volVectorField> treconField
    (
        new volVectorField
        (
            IOobject
            (
                "volIntegrate("+ssf.name()+')',
                ssf.instance(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            invReconPtr()&fvc::surfaceSum(SfHat*ssf),
            fvPatchFieldBase::extrapolatedCalculatedType()
        )
    );

    treconField.ref().correctBoundaryConditions();

    tssf.clear();

    return treconField;
};
