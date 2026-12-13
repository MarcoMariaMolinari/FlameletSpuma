/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | FlameletSpuma: a GPU flamelet solver for SPUMA
   \\    /   O peration     | (OpenFOAM v2512 GPU fork by CINECA)
    \\  /    A nd           | Copyright (C) 2026 Sapienza University of Rome
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of FlameletSpuma.

    FlameletSpuma is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    FlameletSpuma is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
    or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with FlameletSpuma.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "flameletTable.H"
#include "error.H"
#include "IOstreams.H"

#include <fstream>
#include <iterator>
#include <cstring>
#include <cstdint>
#include <cctype>
#include <cmath>
#include <algorithm>
#include <utility>

// * * * * * * * * * * * * * * Static / file-local * * * * * * * * * * * * * //

namespace
{

//- Fixed width of every textual tag in the flamelet binary format.
constexpr int OS_TAG = 40;

//- Lower-case copy of a string (ASCII), for case-insensitive species matching.
std::string toLower(const std::string& s)
{
    std::string r(s);
    std::transform(r.begin(), r.end(), r.begin(),
                   [](unsigned char c){ return std::tolower(c); });
    return r;
}

//- Stop with a FatalError if n more bytes are not available at pos
//  (truncated or corrupt SR_k.bin).
void osCheck(const std::vector<char>& buf, std::size_t pos, std::size_t n)
{
    if (pos + n > buf.size())
    {
        FatalErrorInFunction
            << "Unexpected end of flamelet file: need " << n << " bytes at offset "
            << pos << ", file has " << buf.size() << " bytes (truncated SR_k.bin?)"
            << Foam::exit(Foam::FatalError);
    }
}

//- Read a NUL-terminated tag of OS_TAG bytes from a byte cursor.
std::string osTag(const std::vector<char>& buf, std::size_t& pos)
{
    osCheck(buf, pos, OS_TAG);
    const char* p = buf.data() + pos;
    std::size_t len = 0;
    while (len < std::size_t(OS_TAG) && p[len] != '\0') ++len;
    pos += OS_TAG;
    return std::string(p, len);
}

//- Read a little-endian int32 from a byte cursor (memcpy: no aliasing UB).
std::int32_t osInt(const std::vector<char>& buf, std::size_t& pos)
{
    std::int32_t v;
    osCheck(buf, pos, sizeof(v));
    std::memcpy(&v, buf.data() + pos, sizeof(v));
    pos += sizeof(v);
    return v;
}

//- Read a little-endian double from a byte cursor.
double osDouble(const std::vector<char>& buf, std::size_t& pos)
{
    double v;
    osCheck(buf, pos, sizeof(v));
    std::memcpy(&v, buf.data() + pos, sizeof(v));
    pos += sizeof(v);
    return v;
}

//- Parse "chi <n>  v1 .. vn" from the library index LookUpTable.out (ASCII).
std::vector<double> readChiAxis(const Foam::fileName& libDir)
{
    std::ifstream is((libDir/"LookUpTable.out").c_str());
    if (!is)
    {
        FatalErrorInFunction
            << "Cannot open library index " << (libDir/"LookUpTable.out") << Foam::nl
            << "Expected a flamelet library directory (format 0.4) written by"
            << " flameGenerator/makeTable.py." << Foam::exit(Foam::FatalError);
    }
    std::string tok;
    std::vector<double> chi;
    while (is >> tok)
    {
        if (tok == "chi")
        {
            int n = 0; is >> n;
            chi.resize(n);
            for (int k = 0; k < n; ++k) is >> chi[k];
            break;
        }
    }
    if (chi.empty())
    {
        FatalErrorInFunction
            << "No chi axis in " << (libDir/"LookUpTable.out") << Foam::nl
            << "Format 0.4 expects LookUpTable.out ('Adiabatic', 'nc', 'chi')"
            << " next to SR_1.bin .. SR_n.bin. Regenerate the library."
            << Foam::exit(Foam::FatalError);
    }
    return chi;
}

} // End anonymous namespace


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

void Foam::flameletTable::interp1D
(
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    const std::vector<double>& xq,
    std::vector<double>& yq
)
{
    const std::size_t n = xs.size();
    yq.resize(xq.size());
    for (std::size_t q = 0; q < xq.size(); ++q)
    {
        const double x = xq[q];
        if (x <= xs.front())      { yq[q] = ys.front(); continue; }
        if (x >= xs.back())       { yq[q] = ys.back();  continue; }
        std::size_t lo = 0, hi = n - 1;
        while (hi - lo > 1)
        {
            const std::size_t mid = (lo + hi) >> 1;
            if (xs[mid] <= x) lo = mid; else hi = mid;
        }
        const double d = xs[hi] - xs[lo];
        const double t = (d > 0.0) ? (x - xs[lo])/d : 0.0;
        yq[q] = ys[lo] + t*(ys[hi] - ys[lo]);
    }
}


void Foam::flameletTable::readBinHeader
(
    const fileName& file,
    label& nc,
    std::vector<double>& zGrid,
    label& nVar,
    std::vector<double>& vGrid
)
{
    std::ifstream is(file.c_str(), std::ios::binary);
    if (!is)
    {
        FatalErrorInFunction
            << "Cannot open flamelet binary file " << file
            << exit(FatalError);
    }
    // Header is small; read the whole file and parse only the leading records.
    std::istreambuf_iterator<char> beg(is), end;
    std::vector<char> buf(beg, end);
    std::size_t pos = 0;
    osTag(buf, pos);                       // "version"
    osTag(buf, pos);                       // version string
    osTag(buf, pos);                       // "nc"
    nc = osInt(buf, pos);
    osTag(buf, pos);                       // "mf"
    const label nZ = osInt(buf, pos);
    zGrid.resize(nZ);
    for (label i = 0; i < nZ; ++i) zGrid[i] = osDouble(buf, pos);
    osTag(buf, pos);                       // "mfv"
    nVar = osInt(buf, pos);
    vGrid.resize(nVar);
    for (label i = 0; i < nVar; ++i) vGrid[i] = osDouble(buf, pos);
}


void Foam::flameletTable::readFlameletBin
(
    const fileName& file,
    const label kChi
)
{
    std::ifstream is(file.c_str(), std::ios::binary);
    if (!is)
    {
        FatalErrorInFunction
            << "Cannot open flamelet binary file " << file
            << exit(FatalError);
    }
    std::istreambuf_iterator<char> beg(is), end;
    std::vector<char> buf(beg, end);
    std::size_t pos = 0;

    // ---- header ----
    osTag(buf, pos);                       // "version"
    const std::string ver = osTag(buf, pos);
    if (ver != "0.4")
    {
        FatalErrorInFunction
            << "Flamelet binary version '" << ver << "' in " << file
            << ": version 0.4 is required."
            << " Regenerate the library." << exit(FatalError);
    }
    osTag(buf, pos);                       // "nc"
    const label ncSpecies = osInt(buf, pos);
    osTag(buf, pos);                       // "mf"
    const label nZsrc = osInt(buf, pos);
    std::vector<double> zSrc(nZsrc);
    for (label i = 0; i < nZsrc; ++i) zSrc[i] = osDouble(buf, pos);
    osTag(buf, pos);                       // "mfv"
    const label nVarSrc = osInt(buf, pos);
    for (label j = 0; j < nVarSrc; ++j) osDouble(buf, pos);   // variance grid (axis set in ctor)

    // Each stored field is a [nVarSrc][nZsrc] block (variance-major, Z-fastest):
    // node (jVar,iZ) sits at block offset jVar*nZsrc + iZ. In 2-D mode only the
    // zeta=0 slice (jVar=0) is stored; in 3-D (PDF) mode every slice is kept.
    const std::size_t blk = std::size_t(nZsrc)*std::size_t(nVarSrc);
    const label nVarStore = usePDF_ ? nVarSrc : 1;

    if (usePDF_ && nVarSrc != nZvar_)
    {
        FatalErrorInFunction
            << "Variance-grid size mismatch in " << file << ": file has "
            << nVarSrc << " nodes, table axis has " << nZvar_
            << exit(FatalError);
    }

    // Read the whole [nVarSrc][nZsrc] block of a field (advances the cursor).
    auto readBlock = [&](std::vector<double>& dst)
    {
        osTag(buf, pos);                   // field name tag
        dst.resize(blk);
        for (std::size_t i = 0; i < blk; ++i) dst[i] = osDouble(buf, pos);
    };

    std::vector<double> Tb, rhob, mub, Db, Chib;
    readBlock(Tb);      // temperature
    readBlock(rhob);    // density
    readBlock(mub);     // mu
    {
        const std::string name = osTag(buf, pos);
        if (name != "diffusivity")
        {
            FatalErrorInFunction
                << "Expected block 'diffusivity', found '" << name << "' in "
                << file << exit(FatalError);
        }
        Db.resize(blk);
        for (std::size_t i = 0; i < blk; ++i) Db[i] = osDouble(buf, pos);
    }
    {
        const std::string name = osTag(buf, pos);
        if (name != "mean_chi")
        {
            FatalErrorInFunction
                << "Expected block 'mean_chi', found '" << name << "' in "
                << file << exit(FatalError);
        }
        Chib.resize(blk);
        for (std::size_t i = 0; i < blk; ++i) Chib[i] = osDouble(buf, pos);
    }

    // Ideal-gas compressibility for every node of the block (all variance slices).
    std::vector<double> Psib(blk);
    for (std::size_t i = 0; i < blk; ++i)
    {
        Psib[i] = rhob[i]/pRef_;
    }

    // Resample (if needed) along Z onto the common grid, then scatter every
    // stored variance slice (a slice is contiguous at block offset iV*nZsrc).
    const bool sameZ =
        (nZsrc == nZ_)
     && std::equal
        (
            zSrc.begin(), zSrc.end(), z_.begin(),
            [](double a, double c){ return std::fabs(a - c) <= 1e-9 + 1e-6*std::fabs(c); }
        );

    std::vector<double> rowSrc, rowDst;
    auto scatter = [&](const std::vector<double>& Fblk, const label slot)
    {
        for (label iV = 0; iV < nVarStore; ++iV)
        {
            const std::size_t off = std::size_t(iV)*std::size_t(nZsrc);
            if (sameZ)
            {
                for (label iZ = 0; iZ < nZ_; ++iZ)
                    data_[nodeBase(kChi, iV, iZ) + slot] = Fblk[off + iZ];
            }
            else
            {
                rowSrc.assign(Fblk.begin() + off, Fblk.begin() + off + nZsrc);
                interp1D(zSrc, rowSrc, z_, rowDst);
                for (label iZ = 0; iZ < nZ_; ++iZ)
                    data_[nodeBase(kChi, iV, iZ) + slot] = rowDst[iZ];
            }
        }
    };

    scatter(Tb,     iT);
    scatter(Psib,   iPsi);
    scatter(mub,    iMu);
    scatter(Db,     iD);
    scatter(Chib,   iChi);

    // ---- species: read all, keep those present in the thermo mixture ----
    std::vector<double> spb;
    std::vector<bool> foundSpecies(nSp_, false);
    for (label k = 0; k < ncSpecies; ++k)
    {
        const std::string spName = osTag(buf, pos);

        const auto it = specieIndex_.find(toLower(spName));
        if (it != specieIndex_.end())
        {
            foundSpecies[it->second] = true;
            spb.resize(blk);
            for (std::size_t i = 0; i < blk; ++i) spb[i] = osDouble(buf, pos);
            scatter(spb, iY0 + it->second);
        }
        else
        {
            pos += blk*sizeof(double);   // skip the whole block
        }
    }
    for (label k = 0; k < nSp_; ++k)
    {
        if (!foundSpecies[k])
        {
            FatalErrorInFunction
                << "Requested species " << speciesNames_[k]
                << " is missing in " << file << exit(FatalError);
        }
    }
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::flameletTable::flameletTable
(
    const fileName& libraryPath,
    const wordList& species,
    const scalar pRef,
    const bool usePDF
)
:
    pRef_(pRef),
    usePDF_(usePDF),
    nChi_(0), nZ_(0), nZvar_(1),
    nSp_(species.size()),
    nProps_(nFixedProps + nSp_),
    speciesNames_(species)
{
    for (label j = 0; j < nSp_; ++j)
    {
        specieIndex_[toLower(speciesNames_[j])] = j;
    }

    Info<< "flameletTable: reading "
        << (usePDF_ ? "3-D (Z,Zvar,chi)" : "2-D (Z,chi)")
        << " library " << libraryPath << endl;

    // ---- (Z, Zvar, chi) axes: index and SR_*.bin directly in libraryPath ----
    chi_  = readChiAxis(libraryPath);
    nChi_ = label(chi_.size());

    label ncHdr, nVarHdr;
    std::vector<double> vGridHdr;
    readBinHeader(libraryPath/"SR_1.bin", ncHdr, z_, nVarHdr, vGridHdr);
    nZ_ = label(z_.size());

    if (usePDF_)
    {
        zvar_  = vGridHdr;          // normalised-variance axis (e.g. 30 nodes)
        nZvar_ = label(zvar_.size());
    }
    else
    {
        zvar_  = {0.0};             // single Dirac node; length == nZvar_
        nZvar_ = 1;
    }

    // ---- allocate the flat tensor and read every chi flamelet ----
    data_.assign(std::size_t(nChi_)*nZvar_*nZ_*nProps_, 0.0);

    for (label k = 0; k < nChi_; ++k)
    {
        readFlameletBin(libraryPath/("SR_" + Foam::name(k+1) + ".bin"), k);
    }

    // The lookup brackets chi among the flamelets of each (S, Z) node: the
    // mean local chi must be non-decreasing along the family at every node.
    for (label k = 0; k + 1 < nChi_; ++k)
    for (label iV = 0; iV < nZvar_; ++iV)
    for (label iZ = 0; iZ < nZ_; ++iZ)
    {
        const double c0 = data_[nodeBase(k, iV, iZ) + iChi];
        const double c1 = data_[nodeBase(k + 1, iV, iZ) + iChi];
        if (!(c1 >= c0) || !(c0 >= 0))
        {
            FatalErrorInFunction
                << "Mean local chi not non-decreasing along the flamelet family at "
                << "flamelet " << k << ", S index " << iV << ", Z index " << iZ
                << ": " << c0 << " -> " << c1 << exit(FatalError);
        }
    }

    summary();
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void Foam::flameletTable::summary() const
{
    // Range of a stored property over the whole table (read-back check).
    auto range = [this](const label slot)
    {
        double lo = GREAT, hi = -GREAT;
        for (std::size_t n = slot; n < data_.size(); n += nProps_)
        {
            lo = std::min(lo, data_[n]);
            hi = std::max(hi, data_[n]);
        }
        return std::make_pair(lo, hi);
    };
    const auto Tr = range(iT);
    const auto Cr = range(iChi);

    Info<< "flameletTable summary ("
        << (usePDF_ ? "3-D presumed-beta-PDF" : "2-D ideal-gas laminar")
        << "):" << nl
        << "    axes  : Chi=" << nChi_ << "  Zvar=" << nZvar_
        << "  Z=" << nZ_ << nl
        << "    props : " << nProps_ << " (" << nFixedProps
        << " fixed [T,psi,mu,D,chi] + " << nSp_ << " species)" << nl
        << "    flamelets: " << nChi_ << ", chi_st labels ["
        << (nChi_ ? chi_.front() : 0) << ", " << (nChi_ ? chi_.back() : 0)
        << "] 1/s; lookup coordinate = per-node mean local chi" << nl
        << "    Zvar  : [" << (nZvar_ ? zvar_.front() : 0) << ", "
        << (nZvar_ ? zvar_.back() : 0) << "]" << nl
        << "    Z     : [" << (nZ_ ? z_.front() : 0) << ", "
        << (nZ_ ? z_.back() : 0) << "]" << nl
        << "    T     : [" << Tr.first << ", " << Tr.second << "] K" << nl
        << "    chi   : [" << Cr.first << ", " << Cr.second << "] 1/s (per-node mean)" << nl
        << "    table size = "
        << (data_.size()*sizeof(double))/(1024.0*1024.0) << " MB" << endl;
}


// ************************************************************************* //
