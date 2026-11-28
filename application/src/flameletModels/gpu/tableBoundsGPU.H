#ifndef tableBoundsGPU_H
#define tableBoundsGPU_H
#include <cfloat>
// Read-only reduction on the raw chi values consumed by a table lookup.
// stats: finite below, finite above, nonfinite, finite minimum, finite maximum.
// Exact endpoints are in range. Empty/all-nonfinite inputs use +/- DBL_MAX.
extern "C" void flameletGPU_chiBounds
(
    const double* values, int n, double lower, double upper, double* stats
);
// Release reusable reduction workspace (safe to call repeatedly).
extern "C" void flameletGPU_finalizeBounds();
#endif
