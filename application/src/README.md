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
| `boundaryConditions/gpuMapped/` | GPU version of the `mapped` velocity condition, for the recycled pipe of DLR-A when source and target are on the same rank |

## How the solver calls it

The table look-up crosses three layers:

```
solver   lookupTable/updateFromTable.H      prepares the OpenFOAM fields, calls lookupBlock(...)
   |
library  gpu/flameletTableGPU.H + _bridge.C  OpenFOAM side: passes raw pointers to the CUDA code
   |
library  gpu/flameletTableGPU.cu             CUDA kernel (with gpu/flameletInterpolation.H)
```

The middle layer exists because the `.cu` files are compiled by `nvcc`, which
cannot include the OpenFOAM headers: the two sides talk through `extern "C"`
functions. Each file states its layer in its header comment.

Calls, in order:

1. `createFieldRefs.H`: `flameletTable manifold(...)` reads the table.
2. `flameletSpumaFoam.C`: `flameletTableGPU::initializeGPU(manifold)` uploads it to the GPU.
3. `lookupTable/updateFromTable.H`, every outer iteration: `flameletTableGPU::lookupBlock`
   with the solver fields `Z`, `Zvar`, `Chi`, `p`; writes T, psi, mu, rho, D and the
   species. Boundary seeding before the call and the printed output are in the solver.
4. `monitors/monitorChiInput.H`: min, max and non-finite count of chi with the SPUMA
   GPU reductions (`foamExecutor`), no library call; stops the run on non-finite chi.
5. `createFields.H`: replaces the `mapped` velocity patches with `gpuMappedFvPatchVectorField`.
6. End of `flameletSpumaFoam.C`: frees the GPU memory.

The `.cu` files are compiled by `nvcc` through the SPUMA `wmake` CUDA rules, so they
live in a library, as `combustionModels` and `thermophysicalModels` do for the
OpenFOAM solvers.
