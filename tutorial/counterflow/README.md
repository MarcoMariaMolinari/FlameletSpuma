counterflow
===========

Synthetic reacting counterflow used as the performance and scaling benchmark of
flameletSpumaFoam. It is not a validation case: the flow is laminar-like and not
compared with experiments.

Case: 20 mm cube, N^3 uniform hexahedra. Pure fuel (Z = 1) enters at x = -10 mm at
1 m/s, oxidizer (Z = 0) at x = +10 mm at -1 m/s; the four lateral faces are pressure
inlet/outlet boundaries at 99 000 Pa. LES (WALE) with the lesConsistent chi closure
and the SLFM table of tutorial/DLR_A (libraryPath "../DLR_A/PDF-Library"). Buoyancy
is on with g = 0, so the p_rgh code path of the production case is exercised.

Initial fields (writeInitialFields.py, Python 3 standard library): strain field
U = (-100 x, 50 y, 50 z) m/s plus a divergence-free 0.05 m/s perturbation, a tanh
mixing layer of 1 mm thickness for Z (slightly corrugated), Zvar = 0.01 Z (1 - Z),
T = 292 K, p = 99 000 Pa. The U value on the lateral faces is set to the same analytic
field at the face centres, so the initial outflow matches the interior. The boundary
conditions in 0.orig are the final ones (Z and Zvar zero gradient on the lateral
faces); 0.orig is copied to 0 by Allrun. SPUMA v2512 setExprFields and
setExprBoundaryFields create no device memory pool and abort on the first field
allocation, which is why the fields are written by a script.


Run
---
The table is tutorial/DLR_A/PDF-Library, included in the repository. With the
SPUMA environment loaded, on a GPU node:

  ./Allrun [N] [NPROCS]        # defaults N = 64, NPROCS = 1 (one MPI rank per GPU)
  ./Allclean

Allrun:
  1. copies 0.orig to 0, writes system/meshSize (N), runs blockMesh and
     writeInitialFields.py;
  2. for NPROCS > 1, writes system/decomposeSize (hierarchical, nx >= ny >= nz) and
     runs decomposePar;
  3. conditioning run from t = 0 to 0.04 s (two transit times at 1 m/s) with an
     adaptive time step (maxCo 0.4, maxDeltaT 5e-5 s), log.conditioning;
  4. timed benchmark: restart from 0.04 s, 10 warm-up + 100 timed steps at the fixed
     time step 7e-7 s, no writes (system/benchmarkControl), log.benchmark;
  5. prints the wall-clock time of each step and the mean over the 100 timed steps,
     (t110 - t10)/100, also saved in log.timing. The times come from the arrival of the
     step-end lines of the solver output (log.benchmark.stamps), as in the published
     campaign; ExecutionTime in the log is process CPU time and reads a few percent
     below wall time on GPU.

Environment variables: POOL_SIZE (GiB of the device memory pool per rank,
-poolSize, default 8), MPIRUN (launcher, default mpirun; add the options your
system needs to bind one rank per GPU).

Schemes and linear-solver settings are those of the DLR_A production LES
(p 1e-10 with relTol 0.01, U/Z/Zvar 1e-12 with relTol 0.1, final correctors relTol 0),
with nNonOrthogonalCorrectors 0 because the cube mesh is orthogonal. Allrun prints the
mean wall time and the mean total p_rgh iterations per step of the first and
second half of the timed steps, and warns if either differs by more than 10 %.


Scaling
-------
Cells per side used for the measurements: N = 64 (0.26 M cells), 216 (10.1 M),
272 (20.1 M) and 344 (40.7 M). Example:

  POOL_SIZE=56 ./Allrun 272 4

A pool of 56 GiB per rank was used on 64 GB GPUs for N = 216-344, except N = 344 on
a single GPU, which needed POOL_SIZE=80 together with the memset fix below: with
62 GiB the pool allocation failed, and with 80 GiB but without the fix the run produced
non-finite values after the first step.

Protocol of the published large-N points: this Allrun conditions every N on its own
mesh from the analytic fields to 0.04 s. The conditioning run takes about 1000 steps
at N = 64 and the number of steps grows roughly linearly with N (the time step is set
by the cell size), so at N = 344 it costs thousands of steps. The published 216, 272
and 344 measurements instead mapped the conditioned N = 64 state at 0.020014 s onto
the N^3 mesh (mapFields -consistent -mapMethod cellPointInterpolate), advanced it 25
steps at 7e-7 s to make a per-mesh seed, and timed 5 + 20 steps from that seed. The
state at large N therefore differs (a flame resolved on the fine mesh instead of the
interpolated N = 64 flame), and pressure iteration counts and seconds per step can
differ from the published ones. The mapping was done with a standard OpenFOAM
mapFields: in SPUMA v2512 mapFields, like setExprFields, creates no memory pool.

The published measurements also used an earlier table and solver build with the same
table axes (32 chi nodes, nZ 259); the tabulated state for a given chi differs from
the format 0.4 table of tutorial/DLR_A, so absolute seconds per step may differ
slightly.

Device buffers larger than 2 GiB: in SPUMA v2512 the device memset kernels
(memSetKernel and memSetOneKernel, src/OpenFOAM/device/memoryExecutor/memoryKernels.H)
compute the thread index and grid stride as 32-bit int, which overflows when a
single device buffer exceeds 2^31 bytes. The largest buffer of this case is a volume
tensor field, 72 bytes per cell, so the limit is passed above about 29.8 M cells per
rank (N = 344 on one GPU: 2.93e9 bytes); change these two variables to uint64_t in
SPUMA before building.


Published results
-----------------
results/summary_N216-344.csv (N = 216, 272, 344; CPU 112/224 cores and 1-16 GPUs) and
results/summary_N432.csv (N = 432, 80.6 M cells, 4-16 GPUs) are the measured points of
the published CPU/GPU campaign. They were obtained with the previous solver build and
table, the benchmark tolerances (p 1e-12, U/Z/Zvar 1e-14, relTol 0, one
non-orthogonal corrector), the mapped large-N seeds described above and 5 + 20 steps.
They are a reference for the trends, not values this Allrun reproduces exactly.
Columns: seconds_per_step is the wall-clock mean over the timed steps,
pressure_iterations the mean pressure-solver iterations per step (all solves),
memory_executor_fix the memset fix below when it was needed, component_J_per_step the
measured energy per step of the GPUs or CPU sockets. Each point is the mean of the
repeats column.
