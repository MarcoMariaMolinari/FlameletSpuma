// Monitor of the chi values that enter the table look-up (internal and
// boundary values, before the look-up): number of non-finite values (NaN, +-Inf; stops
// the run) and min/max of the finite values. Log line "tableBounds".
// Included by lookupTable/updateFromTable.H; active with monitorTableBounds on, every
// diagInterval time steps (monitorNow, updateFromTable.H).
// The look-ups that fall outside the table are reported after the look-up by
// monitors/monitorTableSaturation.H.
// The reductions run on the GPU through the SPUMA executor (foamExecutor),
// as SPUMA min(), max() and sum() do (FieldFunctions.C), for fields in the
// memory pool; other fields use the same expressions on the host.
if (monitorNow)
{
    scalar bad = 0, chiMin = DBL_MAX, chiMax = -DBL_MAX;
    const auto inspectChi = [&](const scalarField& values)
    {
        const label n = values.size();
        if (n == 0) return;
        const scalar* v = values.cdata();
        // finite: v == v excludes NaN, mag(v) <= DBL_MAX excludes +-Inf
        auto nonFinite = [=](label i)
        {
            const scalar x = v[i];
            return (x == x && x <= DBL_MAX && x >= -DBL_MAX) ? scalar(0) : scalar(1);
        };
        auto finiteOrMax = [=](label i)
        {
            const scalar x = v[i];
            return (x == x && x <= DBL_MAX && x >= -DBL_MAX) ? x : scalar(DBL_MAX);
        };
        auto finiteOrMin = [=](label i)
        {
            const scalar x = v[i];
            return (x == x && x <= DBL_MAX && x >= -DBL_MAX) ? x : scalar(-DBL_MAX);
        };
        auto minOf = [](scalar a, scalar b) { return a < b ? a : b; };
        auto maxOf = [](scalar a, scalar b) { return a > b ? a : b; };
        scalar nb = 0, lo = DBL_MAX, hi = -DBL_MAX;
        if (values.usePool())
        {
            foamExecutor exec;
            exec.reductionSum(nonFinite, &nb, n);
            exec.reductionCompare(finiteOrMax, minOf, &lo, n);
            exec.reductionCompare(finiteOrMin, maxOf, &hi, n);
        }
        else
        {
            for (label i = 0; i < n; ++i)
            {
                nb += nonFinite(i);
                lo = minOf(lo, finiteOrMax(i));
                hi = maxOf(hi, finiteOrMin(i));
            }
        }
        bad += nb;
        chiMin = Foam::min(chiMin, lo);
        chiMax = Foam::max(chiMax, hi);
    };
    inspectChi(Chi.primitiveField());
    forAll(Chi.boundaryField(), patchI)
    {
        inspectChi(Chi.boundaryField()[patchI]);
    }
    // Every rank executes the same collectives, irrespective of its patch count.
    reduce(bad, sumOp<scalar>());
    reduce(chiMin, minOp<scalar>()); reduce(chiMax, maxOp<scalar>());
    Info<< "tableBounds nonFinite=" << bad
        << " chiMin=" << chiMin << " chiMax=" << chiMax << endl;
    if (bad > 0)
    {
        FatalErrorInFunction << "Non-finite chi in table lookup inputs"
            << exit(FatalError);
    }
}
