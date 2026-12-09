/*---------------------------------------------------------------------------*\
  createFields.H  (flameletSpumaFoam)

  Primary fields: thermo backbone (psiThermo, pureMixture), density, the flamelet
  controlling variable (mean mixture fraction Z), the scalar dissipation rate
  (Chi), velocity, pressure and turbulence. All thermochemical state is filled
  later from the table look-up; the thermo package here is only the carrier of
  T/p/psi/mu/alpha storage (no thermo.correct()).
\*---------------------------------------------------------------------------*/

#include "createRDeltaT.H"

Info<< "Reading thermophysical properties\n" << endl;
// Single pseudo-species carrier thermo (pureMixture): it owns the T/p/psi/mu/
// alpha field storage. All thermochemistry is overwritten by the flamelet
// table; the carrier's coefficients are never used (no thermo.correct()). The
// flamelet output species are created separately in createFieldRefs.H.
autoPtr<psiThermo> pThermo(psiThermo::New(mesh));
psiThermo& thermo = pThermo();
thermo.validate(args.executable(), "h", "e");

volScalarField rho
(
    IOobject
    (
        "rho",
        runTime.timeName(),
        mesh,
        IOobject::NO_READ,
        IOobject::AUTO_WRITE
    ),
    thermo.rho()
);

Info<< "Reading flamelet controlling variable (Z)\n" << endl;

volScalarField Z
(
    IOobject("Z", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

//- Scalar dissipation rate (1/s), from the closure selected by chiModel
//  (computeChi.H). Set after the initial look-up in flameletSpumaFoam.C.
volScalarField Chi
(
    IOobject("Chi", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("Chi", dimensionSet(0, 0, -1, 0, 0), 1.0)
);

//- Mixture-fraction variance (transported when chiModel = turbulent/les; read
//  if present, else 0). Dimensionless. See ZvarEqn.H / createFieldRefs.H.
volScalarField Zvar
(
    IOobject("Zvar", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("Zvar", dimless, 0.0)
);

//- Normalised subgrid variance / segregation S = Zvar/(Z(1-Z)) in [0,SvarMax].
//  Third controlling variable of the 3-D presumed-beta-PDF table (LES/RANS);
//  ignored by the 2-D table of the laminar (molecular) closure. DERIVED, not a
//  state variable: recomputed on-the-fly from (Z, Zvar) at the point of use
//  (updateFromTable.H) with the pure-stream guard. NO_READ so a restart never
//  reloads a stale value; AUTO_WRITE only so it can be inspected in
//  post-processing.
volScalarField Svar
(
    IOobject("Svar", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("Svar", dimless, 0.0)
);

volVectorField U
(
    IOobject("U", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

// Preserve the standard mapped file format while using a local GPU gather
// when the map permits it. The BC retains the original implementation as a
// fallback.
{
    auto& patches=U.boundaryFieldRef();
    forAll(patches,patchi)
    {
        if (patches[patchi].type()=="mapped")
        {
            const auto& original=refCast<const mappedFixedValueFvPatchField<vector>>(patches[patchi]);
            patches.set(patchi,new gpuMappedFvPatchVectorField(original,U.internalField()));
        }
    }
}

volScalarField& p = thermo.p();

#include "compressibleCreatePhi.H"

pressureControl pressureControl(p, rho, pimple.dict(), false);
mesh.setFluxRequired(p.name());

Info<< "Creating turbulence model\n" << endl;
autoPtr<compressible::turbulenceModel> turbulence
(
    compressible::turbulenceModel::New(rho, U, phi, thermo)
);

// No dpdt and no kinetic energy K: there is no energy equation (T, psi and
// the transport properties come from the table), so neither field is read.
#include "createMRF.H"
#include "createFvOptions.H"
