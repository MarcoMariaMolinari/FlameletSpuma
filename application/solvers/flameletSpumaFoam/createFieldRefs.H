/*---------------------------------------------------------------------------*\
  createFieldRefs.H  (flameletSpumaFoam)

    * const_cast writable references to the thermo fields so the table look-up
      can overwrite them with NO thermo.correct();
    * read the flamelet manifold and the model constants (chi closure,
      variance guard, LES filter width);
    * build the solver-owned species and transport fields. The initial
      thermochemical state is set later by the GPU look-up.
    * optional gravity (buoyancy on): g, hRef, gh, ghf, p_rgh and the cached
      reconstruct of reconstructCached.H.
\*---------------------------------------------------------------------------*/

// =====================================================================
//  1) Writable references to thermo fields (overwritten by the table)
// =====================================================================

const volScalarField& psi = thermo.psi();
volScalarField& psiRef   = const_cast<volScalarField&>(thermo.psi());
volScalarField& muRef    = const_cast<volScalarField&>(thermo.mu()());

// =====================================================================
//  2) Flamelet model properties
// =====================================================================

Info<< "Reading flameletProperties\n" << endl;
IOdictionary flameletProperties
(
    IOobject
    (
        "flameletProperties",
        runTime.constant(),
        mesh,
        IOobject::MUST_READ,
        IOobject::NO_WRITE,
        false
    )
);

const fileName libraryName
(
    flameletProperties.getOrDefault<fileName>("libraryPath", "PDF-Library")
);
const fileName libraryDir
(
    libraryName.isAbsolute() ? libraryName : (runTime.globalPath()/libraryName)
);

const scalar pRefTable =
    flameletProperties.getOrDefault<scalar>("pRef", 101325.0);
const scalar Sct = flameletProperties.getOrDefault<scalar>("Sct", 0.7);

// =====================================================================
//  Scalar-dissipation closure. The table chi axis is the PDF-averaged local
//  scalar dissipation rate.
//   - molecular (default): chi = 2 D |grad Z|^2, 2-D table (laminar)
//   - turbulent          : transported Zvar, chi = Cchi (eps/k) Zvar (RANS)
//   - les, lesConsistent : transported Zvar, chi = resolved + SGS part (LES)
// =====================================================================
const word chiModel =
    flameletProperties.getOrDefault<word>("chiModel", "molecular");
if
(
    chiModel != "molecular" && chiModel != "turbulent"
 && chiModel != "les" && chiModel != "lesConsistent"
)
{
    FatalIOErrorInFunction(flameletProperties)
        << "Unknown chiModel " << chiModel
        << ". Choose molecular, turbulent, les (legacy), or lesConsistent."
        << exit(FatalIOError);
}
const bool consistentChi = (chiModel == "lesConsistent");
const bool turbulentChi = (chiModel == "turbulent");   // RANS beta-PDF (eps/k)
const bool lesChi       = (chiModel == "les" || consistentChi);
// Both variance-based closures index the 3-D presumed-beta-PDF table; the
// laminar "molecular" closure stays on the 2-D Dirac table.
const bool usePDF = (turbulentChi || lesChi);
if (usePDF && !Zvar.typeHeaderOk<volScalarField>(true))
{
    FatalIOErrorInFunction(flameletProperties)
        << "chiModel " << chiModel << " requires a Zvar field with transport boundary conditions."
        << exit(FatalIOError);
}
const scalar Cg_   = flameletProperties.getOrDefault<scalar>("Cg",   2.86);  // Zvar production coeff (~2/Sct); USED in ZvarEqn.H
const scalar Cchi_ = flameletProperties.getOrDefault<scalar>("Cchi", 2.0);
const dimensionedScalar kSmall("kSmall", dimensionSet(0, 2, -2, 0, 0), SMALL);

if (Sct <= 0 || Cchi_ <= 0 || pRefTable <= 0)
{
    FatalIOErrorInFunction(flameletProperties)
        << "Require Sct>0, Cchi>0 and pRef>0." << exit(FatalIOError);
}
if (consistentChi && flameletProperties.found("Cg"))
{
    FatalIOErrorInFunction(flameletProperties)
        << "lesConsistent derives variance production as 2/Sct; remove Cg."
        << exit(FatalIOError);
}

// Floor on the SGS filter width squared. This is not a floor on Chi: it only
// guards the 1/delta^2 in the SGS scalar-dissipation term. Chi is left
// unclamped (resolved + SGS); the resolved term D|grad Z|^2 keeps it physical.
const dimensionedScalar deltaMin_("deltaMin", sqr(dimLength), SMALL);
Info<< "Flamelet scalar-dissipation model: " << chiModel
    << " (Cg=" << (consistentChi ? 2.0/Sct : Cg_) << ", Cchi=" << Cchi_
    << ", usePDF=" << usePDF << ")" << endl;

// =====================================================================
//  3) Flamelet output species (solver-owned) + the manifold
// =====================================================================

// Species to extract from the table and carry as fields. The set is generic —
// defined entirely by the flameletProperties dictionary.
const wordList flameletSpecies(flameletProperties.get<wordList>("species"));

PtrList<volScalarField> Y(flameletSpecies.size());
forAll(flameletSpecies, s)
{
    Y.set
    (
        s,
        new volScalarField
        (
            IOobject
            (
                flameletSpecies[s],
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::AUTO_WRITE
            ),
            mesh,
            dimensionedScalar(flameletSpecies[s], dimless, 0.0)
        )
    );
}

Info<< "Reading flamelet manifold from " << libraryDir << endl;
flameletTable manifold(libraryDir, flameletSpecies, pRefTable, usePDF);

const Switch monitorTableBounds =
    flameletProperties.getOrDefault<Switch>("monitorTableBounds", false);

// The min/max lines printed by ZEqn.H and updateFromTable.H cost one global
// reduction per field and per patch. Print them every diagInterval time steps
// (default 1: every outer iteration, as before).
const label diagInterval =
    flameletProperties.getOrDefault<label>("diagInterval", 1);
if (diagInterval < 1)
{
    FatalIOErrorInFunction(flameletProperties)
        << "Require diagInterval >= 1" << exit(FatalIOError);
}

// Upper bound of the table's normalised-variance (segregation) axis (~0.98);
// 1 for a 2-D table where the axis is a single Dirac node.
const scalar SvarMax =
    (manifold.nZvar() > 1) ? manifold.zvarAxis()[manifold.nZvar() - 1] : 1.0;

// Pure-stream half-width for the normalised-variance (segregation) guard: within
// Zeps of a pure stream (Z <= Zeps or Z >= 1-Zeps) the presumed PDF is a Dirac,
// so S = 0; the test on Z is made before dividing by Z(1-Z). A finite band is
// used because the transported (absolute) Zvar can be advected into regions
// where Z(1-Z) vanishes (e.g. a fuel-jet core edge), where Zvar/(Z(1-Z)) would
// otherwise peg S to SvarMax. Tunable in flameletProperties.
const dimensionedScalar Zeps_
(
    "Zeps", dimless,
    flameletProperties.getOrDefault<scalar>("Zeps", 1e-3)
);
Info<< "Normalised-variance guard: Zeps = " << Zeps_.value()
    << ", SvarMax = " << SvarMax << endl;

// LES filter width = cube-root cell volume (cubeRootVol, deltaCoeff = 1), used
// by the SGS variance/chi closure. turbulence->delta() is not exposed on the
// base momentum-transport interface, so it is built explicitly here.
volScalarField delta
(
    IOobject
    (
        "flameletDelta", runTime.timeName(), mesh,
        IOobject::NO_READ, IOobject::NO_WRITE
    ),
    mesh,
    dimensionedScalar("delta", dimLength, 0.0),
    zeroGradientFvPatchScalarField::typeName
);
delta.ref() = cbrt(mesh.V());
delta.correctBoundaryConditions();

// delta is set once from the mesh volumes and never changes, so its square
// and the floored square of the SGS closure (ZvarEqn.H, computeChi.H) are
// computed once here instead of at every outer iteration.
const volScalarField delta2(sqr(delta));
const volScalarField delta2Lim(max(delta2, deltaMin_));

// =====================================================================
//  4) Transport field: the tabulated molecular diffusivity D [m2/s] of Z and
//     Zvar (Favre PDF mean of lambda/(rho cp)). The laminar mu is thermo.mu
//     (muRef), written directly by the table look-up.
// =====================================================================

volScalarField D
(
    IOobject("D", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("D", dimViscosity, 0.0)
);

// The initial thermochemical state (T, psi, mu, D, Y, rho) and the scalar
// dissipation rate Chi are set on the GPU in the solver, right after the table
// is copied into SPUMA pool memory (see flameletSpumaFoam.C) — there is no CPU look-up.

// =====================================================================
//  5) Optional gravity: standard p_rgh formulation of buoyantPimpleFoam
//     (v2512), as in its createFields.H. Switched by flameletProperties
//     'buoyancy' (default off). When off, none of the objects below exists,
//     constant/g is NOT read and the solver runs the original p formulation
//     unchanged (UEqn.H / pEqn.H else-branches).
//     When on: g from constant/g (readGravitationalAcceleration.H), hRef from
//     constant/hRef (READ_IF_PRESENT, as readhRef.H), gh/ghf as in gh.H,
//     p_rgh MUST_READ (its boundary conditions are required).
//     NB: hRef here is a height; the table pressure pRefTable is unrelated.
// =====================================================================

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

    // A closed domain (no fixed-value or mixed p_rgh patch) needs the
    // pRefCell/initialMass treatment of buoyantPimpleFoam, which p_rghEqn.H
    // does not have: stop instead of letting the mass drift.
    if (p_rghPtr().needReference())
    {
        FatalErrorInFunction
            << "p_rgh has no fixed-value or mixed boundary (closed domain):"
            << " not supported with buoyancy on (p_rghEqn.H)"
            << exit(FatalError);
    }
}

#include "reconstructCached.H"
