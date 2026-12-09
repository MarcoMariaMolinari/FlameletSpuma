# src

`flameletModels`: the library `libflameletModels.so`, built by `../../Allwmake`
into `$FOAM_USER_LIBBIN`. It holds the table tools; the solver
(`../solvers/flameletSpumaFoam`) holds how they are used on its fields. The
library does not know the solver fields (`Z`, `Chi`, `U`); the solver does not
know how the table is stored on disk or on the GPU.

## Library contents

| File | What it does |
|---|---|
| `io/flameletTable.C/.H` | Reads the table from disk (`LookUpTable.out`, `SR_k.bin`), checks it and stores it as one flat array in GPU layout |
| `gpu/flameletTableGPU.cu`, `.H`, `_bridge.C` | Uploads the table to the GPU; CUDA kernel that interpolates T, psi, mu, D and the species from (Z, S, chi) for all cells and faces in one call |
| `gpu/flameletInterpolation.H` | Search and interpolation run inside the kernel: which flamelet, which weight, count of look-ups outside the table |
| `gpu/tableBoundsGPU.cu/.H` | GPU reduction giving min, max and non-finite values of chi, used by the solver monitors |
| `boundaryConditions/gpuMapped/` | GPU version of the `mapped` velocity condition, for the recycled pipe of DLR-A when source and target are on the same rank |

## How the solver calls it

1. `createFieldRefs.H`: `flameletTable manifold(...)` reads the table.
2. `flameletSpumaFoam.C`: `flameletTableGPU::initializeGPU(manifold)` uploads it to the GPU.
3. `lookupTable/lookupTableGPU.H`, every outer iteration: `flameletTableGPU::lookupBlock`
   with the solver fields `Z`, `Zvar`, `Chi`, `p`; writes T, psi, mu, rho, D and the
   species. Boundary seeding before the call and the printed output are in the solver.
4. `monitors/monitorTableBounds.H`: `flameletGPU_chiBounds`; the solver decides whether
   to stop the run.
5. `createFields.H`: replaces the `mapped` velocity patches with `gpuMappedFvPatchVectorField`.
6. End of `flameletSpumaFoam.C`: frees the GPU memory.

The `.cu` files are compiled by `nvcc` through the SPUMA `wmake` CUDA rules, so they
live in a library, as `combustionModels` and `thermophysicalModels` do for the
OpenFOAM solvers.
