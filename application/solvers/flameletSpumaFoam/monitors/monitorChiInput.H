// Monitor the actual lookup inputs after boundary seeding, before the lookup:
// non-finite chi (stops the run) and the chi range. The saturated lookups are
// reported after the lookup by monitorTableSaturation.H.
if (monitorTableBounds)
{
    scalar bad = 0, chiMin = DBL_MAX, chiMax = -DBL_MAX;
    const auto inspectChi = [&](const scalarField& values)
    {
        double stats[5];
        flameletGPU_chiBounds(values.cdata(), values.size(), -DBL_MAX, DBL_MAX, stats);
        bad += stats[2];
        chiMin = Foam::min(chiMin, scalar(stats[3]));
        chiMax = Foam::max(chiMax, scalar(stats[4]));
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
