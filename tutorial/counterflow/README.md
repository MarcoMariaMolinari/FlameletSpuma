# counterflow

Synthetic reacting counterflow: GPU performance and scaling benchmark of
flameletSpumaFoam. Not a validation case.

![Counterflow cube](counterflow.svg)

## Case

- 20 mm cube, N³ uniform cells.
- Fuel (Z = 1) at x = −10 mm, 1 m/s; oxidizer (Z = 0) at x = +10 mm, −1 m/s.
- Lateral faces open at 99 kPa.
- LES WALE, `chiModel lesConsistent`, table `../DLR_A/PDF-Library`.
- Buoyancy on with g = 0, as the production path.
- Initial fields from `writeInitialFields.py` (SPUMA v2512 `setExprFields` aborts).

## Run

```sh
./Allrun [N] [NPROCS]     # default N = 64, NPROCS = 1 (one rank per GPU)
./Allclean
POOL_SIZE=56 ./Allrun 272 4
```

Allrun:

1. Mesh and initial fields; `decomposePar` (hierarchical) for NPROCS > 1.
2. Conditioning run to 0.04 s, adaptive time step (`log.conditioning`).
3. 10 warm-up + 100 timed steps at dt = 7e-7 s (`log.benchmark`).
4. Prints the wall time per step (`log.timing`) and checks that the two halves
   of the timed steps differ by less than 10 % in time and p_rgh iterations.

Reference: N = 64 on one A100 64 GB, 0.138 s per step.

Variables: `POOL_SIZE` (GiB per rank, default 8), `MPIRUN` (default `mpirun`).

## Notes

- Above about 29.8 M cells per rank, SPUMA v2512 needs a fix: the device memset
  kernels (`memSetKernel`, `memSetOneKernel` in
  `src/OpenFOAM/device/memoryExecutor/memoryKernels.H`) use 32-bit `int`
  indices; change them to `uint64_t`.
- `results/`: published CPU/GPU campaign (N = 216–432). Obtained with the
  previous build and table, tighter tolerances, seeds mapped from N = 64 and
  5 + 20 timed steps. Use them for trends, not for exact comparison.
