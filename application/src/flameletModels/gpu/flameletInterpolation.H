/*---------------------------------------------------------------------------*\
  flameletInterpolation.H  (FlameletSpuma)

  Layer: library (2 of 2). Host/device functions (FOAM_DEVICE_I) called
  inside the parallelFor lambda of flameletTableGPU.C.

  Search and interpolation of the SLFM table.

  Table layout: node (k, iS, iZ) with flat index (k*nS + iS)*nZ + iZ, k the
  flamelet of the family (ordered by its chi_st label), nProps scalars per
  node. Property P_CHI of every node is the Favre beta-PDF mean of the local
  scalar dissipation rate of flamelet k at (S, Z): the lookup coordinate.

  Lookup of (Z, S, chi): Z and S are bracketed on their axes; at each of the
  four (Z, S) corners the flamelet is bracketed in that corner's own mean chi,
  c_0 <= ... <= c_{K-1} (non-decreasing; checked by generator and reader):
    chi <= c_0       -> flamelet 0, weight 1         (saturation, "below")
    chi >= c_{K-1}   -> flamelet K-1, weight 1        (saturation, "above")
    otherwise        -> lo = largest k with c_k <= chi, hi = lo + 1, so that
                        c_hi > chi >= c_lo and c_hi - c_lo > 0 strictly, also
                        where adjacent flamelets have equal mean chi;
                        w = (chi - c_lo)/(c_hi - c_lo) lies in [0, 1].
  A non-finite chi propagates as NaN (the bounds monitor stops the run).
\*---------------------------------------------------------------------------*/

#ifndef flameletInterpolation_H
#define flameletInterpolation_H

#include "deviceM.H"
#include "scalar.H"

namespace flamelet
{

using Foam::scalar;

// Property column indices (must match Foam::flameletTable::propIndex).
constexpr int P_T   = 0;
constexpr int P_PSI = 1;
constexpr int P_MU  = 2;
constexpr int P_D   = 3;
constexpr int P_CHI = 4;
constexpr int P_Y0  = 5;

//- Bracket val on an ascending axis (Z or S): lower jL, upper jH, weights.
FOAM_DEVICE_I void bracketAxis
(
    const scalar* __restrict__ axis, int n, scalar val,
    int& jL, int& jH, scalar& wL, scalar& wH
)
{
    if (n <= 1)            { jL = 0;   jH = 0;   wL = 1.0; wH = 0.0; return; }
    if (val <= axis[0])    { jL = 0;   jH = 1;   wL = 1.0; wH = 0.0; return; }
    if (val >= axis[n-1])  { jH = n-1; jL = n-2; wL = 0.0; wH = 1.0; return; }

    int lo = 0, hi = n - 1;
    while (hi - lo > 1)
    {
        int mid = (lo + hi) >> 1;
        if (axis[mid] <= val) lo = mid; else hi = mid;
    }
    jL = lo; jH = hi;
    scalar d = axis[jH] - axis[jL];
    wH = (d > 1e-30) ? (val - axis[jL])/d : 0.0;
    wL = 1.0 - wH;
}

//- Bracket chi among the K flamelets of one (S, Z) node. c points at the
//  P_CHI entry of flamelet 0 of that node; consecutive flamelets are 'stride'
//  scalars apart. Returns -1 (below), +1 (above) or 0 (inside).
FOAM_DEVICE_I int bracketChi
(
    const scalar* __restrict__ c, long stride, int K, scalar chi,
    int& lo, int& hi, scalar& w
)
{
    const scalar c0 = *c;
    if (chi <= c0) { lo = hi = 0; w = 0.0; return -1; }
    const scalar cK = *(c + (K - 1)*stride);
    if (chi >= cK) { lo = hi = K - 1; w = 0.0; return 1; }
    int a = 0, b = K - 1;                       // c_a <= chi < c_b
    while (b - a > 1)
    {
        const int m = (a + b) >> 1;
        if (*(c + m*stride) <= chi) a = m; else b = m;
    }
    const scalar ca = *(c + a*stride);
    lo = a; hi = b;
    w = (chi - ca)/(*(c + b*stride) - ca);
    return 0;
}

//- Eight interpolation nodes (flat node index) and weights for (Z, S, chi).
//  below/above: true if a (Z, S) corner with non-zero weight saturated.
FOAM_DEVICE_I void stencil
(
    const scalar* __restrict__ table,
    const scalar* __restrict__ zAxis, int nZ,
    const scalar* __restrict__ sAxis, int nS,
    int K, int nProps,
    scalar Z, scalar S, scalar chi,
    int idx[8], scalar w[8], bool& below, bool& above
)
{
    int jZ, iZ, jS, iS;
    scalar wLz, wHz, wLs, wHs;
    bracketAxis(zAxis, nZ, Z, jZ, iZ, wLz, wHz);
    bracketAxis(sAxis, nS, S, jS, iS, wLs, wHs);
    const int    zI[2] = {jZ, iZ};  const scalar wZ[2] = {wLz, wHz};
    const int    sI[2] = {jS, iS};  const scalar wS[2] = {wLs, wHs};
    const long   stride = long(nS)*nZ*nProps;   // flamelet k -> k+1 at a fixed node
    below = above = false;
    int n = 0;
    for (int v = 0; v < 2; ++v)
    for (int d = 0; d < 2; ++d)
    {
        const int node = sI[v]*nZ + zI[d];      // node of flamelet 0
        const scalar wc = wS[v]*wZ[d];
        int lo, hi; scalar wh;
        const int side = bracketChi(table + long(node)*nProps + P_CHI, stride, K, chi, lo, hi, wh);
        if (wc > 0) { below = below || side < 0; above = above || side > 0; }
        idx[n] = lo*nS*nZ + node;  w[n] = wc*(1.0 - wh);  ++n;
        idx[n] = hi*nS*nZ + node;  w[n] = wc*wh;          ++n;
    }
}

} // namespace flamelet

#endif
