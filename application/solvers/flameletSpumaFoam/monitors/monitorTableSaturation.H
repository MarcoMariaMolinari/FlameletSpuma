// Layer: solver. Reads the counters of flameletTableGPU::saturationCounts
// (src/flameletModels/gpu). Included by lookupTable/updateFromTable.H.
//
// Saturated lookups counted by the kernel (flameletInterpolation.H): an entry
// is "below"/"above" when its chi lies outside the mean-chi range of the
// flamelets at a (Z, S) corner with non-zero weight (the lookup then takes the
// first/last flamelet there). Boundary counts are lookup entries (including
// coupled/processor patches), not unique physical faces.
if (monitorTableBounds)
{
    scalar cells = Chi.primitiveField().size(), boundaryEntries = 0;
    forAll(Chi.boundaryField(), patchI)
    {
        boundaryEntries += Chi.boundaryField()[patchI].size();
    }
    // Summed as scalars: the global totals may exceed a 32-bit label.
    scalar sat[4] =
    {
        scalar(satCells[0]), scalar(satCells[1]),
        scalar(satBoundary[0]), scalar(satBoundary[1])
    };
    reduce(cells, sumOp<scalar>()); reduce(boundaryEntries, sumOp<scalar>());
    for (scalar& s : sat) reduce(s, sumOp<scalar>());
    Info<< "tableBounds cells=" << cells << " boundaryEntries=" << boundaryEntries
        << " below=" << sat[0] + sat[2] << " above=" << sat[1] + sat[3]
        << " cellsBelow=" << sat[0] << " cellsAbove=" << sat[1] << endl;
}
