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

Class
    Foam::flameletTable

Description
    Layer: library. Constructed by the solver (createFieldRefs.H); passed to
    flameletTableGPU::initializeGPU, which copies it into SPUMA pool memory.

    Host-side reader and storage for SLFM tables.

    Reads an adiabatic flamelet library (format version 0.4, written by
    flameGenerator/makeTable.py: LookUpTable.out and SR_1.bin .. SR_n.bin in
    the library directory), optionally retaining the normalised-variance axis
    for presumed-PDF lookup.

    Exposes flat arrays and metadata for gpu/flameletTableGPU.C. Resampling performed
    while reading a file is initialization work, not runtime field lookup.
    Cell and boundary-face property lookup is performed by the parallelFor
    in gpu/flameletTableGPU.C.
    This class has no CPU runtime lookup API.

SourceFiles
    flameletTable.C

\*---------------------------------------------------------------------------*/

#ifndef flameletTable_H
#define flameletTable_H

#include "fileName.H"
#include "scalar.H"
#include "label.H"
#include "word.H"
#include "wordList.H"
#include <vector>
#include <map>
#include <string>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                        Class flameletTable Declaration
\*---------------------------------------------------------------------------*/

class flameletTable
{
public:

    // Public Data Types

        //- Property column order of the flat tensor.
        //  The first \c nFixedProps entries are fixed; species follow.
        enum propIndex
        {
            iT     = 0,   //!< temperature [K]
            iPsi   = 1,   //!< compressibility psi = rho/p [s^2/m^2]
            iMu    = 2,   //!< dynamic viscosity [kg/m/s]
            iD     = 3,   //!< molecular diffusivity, Favre mean of lambda/(rho cp) [m^2/s]
            iChi   = 4,   //!< mean local scalar dissipation rate of the node [1/s] (lookup coordinate)
            iY0    = 5    //!< first species mass fraction
        };

        //- Number of non-species (fixed) properties stored per node.
        static constexpr int nFixedProps = 5;


private:

    // Private Data

        //- Reference pressure used to convert tabulated density to
        //  compressibility psi = rho/p_ref [Pa].
        scalar pRef_;

        //- Presumed-PDF (3-D) mode: keep the normalised-variance axis.
        //  false -> 2-D (Z,chi) table from the zero-variance (Dirac) slice,
        //  nZvar_=1; true -> 3-D (Z,Zvar,chi) beta-PDF table.
        bool usePDF_;

        // Controlling-variable axes (ascending breakpoints)

            std::vector<double> chi_;    //!< chi_st labels of the flamelets [1/s]
            std::vector<double> z_;      //!< mixture-fraction axis [-]
            std::vector<double> zvar_;   //!< normalised-variance axis S [-]

            label nChi_;
            label nZ_;
            label nZvar_;                //!< 1 in 2-D mode, n(mfv) in 3-D mode

        // Properties

            //- Number of species stored (matches the thermo mixture).
            label nSp_;

            //- Number of properties per node (= nFixedProps + nSp_).
            label nProps_;

            //- Thermo species names, in thermo (storage) order.
            wordList speciesNames_;

            //- Case-insensitive map: lower-case species name -> thermo index.
            std::map<std::string, label> specieIndex_;

            //- Flat property tensor, length nChi_*nZvar_*nZ_*nProps_, laid out
            //  as base = ((iChi*nZvar_ + iV)*nZ_ + iZ)*nProps_  (chi slowest,
            //  variance middle, Z fastest — matching the on-disk block order).
            std::vector<double> data_;


    // Private Member Functions

        //- Read a single SR_<k>.bin flamelet file and scatter its Z-profile(s)
        //  into data_ at flamelet index \p kChi. In 2-D mode only the
        //  zeta=0 slice is stored; in 3-D (PDF) mode every variance slice is
        //  kept. Files on a different Z grid are linearly resampled onto z_.
        void readFlameletBin(const fileName& file, const label kChi);

        //- Peek only the header of an SR_*.bin file: species count, Z grid and
        //  the normalised-variance grid.
        static void readBinHeader
        (
            const fileName& file,
            label& nc,
            std::vector<double>& zGrid,
            label& nVar,
            std::vector<double>& vGrid
        );

        //- Linear interpolation of ys(xs) onto query abscissae xq (clamped).
        static void interp1D
        (
            const std::vector<double>& xs,
            const std::vector<double>& ys,
            const std::vector<double>& xq,
            std::vector<double>& yq
        );

        //- Flat base offset of node (iChi, iV, iZ): chi slowest, variance
        //  middle, Z fastest. With nZvar_==1 this is (iChi*nZ_ + iZ)*nProps_.
        inline label nodeBase
        (
            const label iChi,
            const label iV,
            const label iZ
        ) const
        {
            return ((iChi*nZvar_ + iV)*nZ_ + iZ)*nProps_;
        }

        //- No copy
        flameletTable(const flameletTable&) = delete;
        void operator=(const flameletTable&) = delete;


public:

    // Constructors

        //- Construct from a library path and the list of species to extract.
        //  \param libraryPath  directory with LookUpTable.out and SR_*.bin
        //  \param species      species names to read, in solver storage order
        //                       (case-insensitive match against the table columns)
        //  \param pRef         reference pressure for psi = rho/pRef [Pa]
        //  \param usePDF       true -> 3-D (Z,Zvar,chi) presumed-beta-PDF table;
        //                      false -> 2-D (Z,chi) Dirac slice (default)
        flameletTable
        (
            const fileName& libraryPath,
            const wordList& species,
            const scalar pRef = 101325.0,
            const bool usePDF = false
        );


    // Member Functions

        // Access (for gpu/flameletTableGPU.C)

            inline const double* data() const noexcept { return data_.data(); }
            inline label nProps() const noexcept { return nProps_; }
            inline label nSpecies() const noexcept { return nSp_; }

            inline const double* zAxis() const noexcept { return z_.data(); }
            inline const double* zvarAxis() const noexcept { return zvar_.data(); }

            inline label nChi() const noexcept { return nChi_; }
            inline label nZ()   const noexcept { return nZ_; }
            inline label nZvar() const noexcept { return nZvar_; }

        // Diagnostics

            //- Print a one-line summary of the loaded table.
            void summary() const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
