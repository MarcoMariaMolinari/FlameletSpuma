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
| `gpu/flameletTableGPU.C`, `.H` | Copies the table to SPUMA pool memory; one `foamExecutor::parallelFor` interpolates T, psi, mu, D and the species from (Z, S, chi) for all cells and faces of a block |
| `gpu/flameletInterpolation.H` | Search and interpolation called inside the `parallelFor` lambda (`FOAM_DEVICE_I`): which flamelet, which weight, count of look-ups outside the table |
| `boundaryConditions/gpuMapped/` | GPU version of the `mapped` velocity condition, for the recycled pipe of DLR-A when source and target are on the same rank |

## How the solver calls it

The table look-up crosses two layers:

```
solver   lookupTable/updateFromTable.H   prepares the OpenFOAM fields, calls lookupBlock(...)
   |
library  gpu/flameletTableGPU.H + .C     parallelFor lambda (with gpu/flameletInterpolation.H)
```

Each file states its layer in its header comment.

Calls, in order:

1. `createFieldRefs.H`: `flameletTable manifold(...)` reads the table.
2. `flameletSpumaFoam.C`: `flameletTableGPU::initializeGPU(manifold)` copies it to pool memory.
3. `lookupTable/updateFromTable.H`, every outer iteration: `flameletTableGPU::lookupBlock`
   with the solver fields `Z`, `Zvar`, `Chi`, `p`; writes T, psi, mu, rho, D and the
   species. Boundary seeding before the call and the printed output are in the solver.
4. `monitors/monitorChiInput.H`: min, max and non-finite count of chi with the SPUMA
   GPU reductions (`foamExecutor`), no library call; stops the run on non-finite chi.
5. `createFields.H`: replaces the `mapped` velocity patches with `gpuMappedFvPatchVectorField`.
6. End of `flameletSpumaFoam.C`: frees the table copy.

All sources are plain `.C` files, compiled like the rest of SPUMA (`nvc++ -cuda`
for the GPU build); there is no `.cu` file and no `nvcc` step.
