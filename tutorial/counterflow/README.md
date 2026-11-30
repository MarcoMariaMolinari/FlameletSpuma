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

Reference: N = 64 on one A100 64 GB, 0.140 s per step.

## Scaling (A100 64 GB, 4 per node, `POOL_SIZE=56`)

Seconds per step; in brackets the parallel efficiency against the smallest
GPU count of that row. Full data: `results/scaling_20261130.csv`.

| N   | cells  | 1 GPU | 2 GPU        | 4 GPU (1 node) | 8 GPU (2 nodes) | 16 GPU (4 nodes) |
|-----|--------|-------|--------------|----------------|-----------------|------------------|
| 216 | 10.1 M | 1.703 | 0.981 (87 %) | 0.607 (70 %)   |                 |                  |
| 272 | 20.1 M | 3.824 | 2.037 (94 %) | 1.181 (81 %)   | 0.735 (65 %)    |                  |
| 344 | 40.7 M |       | 4.336        | 2.308 (94 %)   | 1.347 (80 %)    | 0.840 (64 %)     |
| 432 | 80.6 M |       |              | 4.788          | 2.593 (92 %)    | 1.551 (77 %)     |

p_rgh iterations per step: 162 (N = 216), 235 (272), 280 (344), 338 (432),
almost independent of the GPU count. The two halves of every run agree within
0.5 %. N = 272–432 start from the N = 216 state at 0.04 s, interpolated with
`mapFields -consistent` (OpenFOAM v2312, CPU) to t = 0.036 s and run to 0.04 s
on their own mesh; N = 216 is conditioned from t = 0 as in Allrun.

Variables: `POOL_SIZE` (GiB per rank, default 8), `MPIRUN` (default `mpirun`).

## Notes

- Above about 29.8 M cells per rank, SPUMA v2512 needs a fix: the device memset
  kernels (`memSetKernel`, `memSetOneKernel` in
  `src/OpenFOAM/device/memoryExecutor/memoryKernels.H`) use 32-bit `int`
  indices; change them to `uint64_t`.
- `results/summary_N216-344.csv`, `results/summary_N432.csv`: previous
  CPU/GPU campaign, with the previous build and table, seeds mapped from
  N = 64 and 5 + 20 timed steps. It is 2.1–2.6 times slower per step than the
  table above, mainly because of its pressure settings: tolerance 1e-12 and
  relTol 0 in every p_rgh solve, plus one non-orthogonal corrector (useless on
  this cube). That gives about 3.4 times more p_rgh iterations per step (560
  against 162 at N = 216, counted the same way); the cost per iteration is the
  same. Use it for CPU numbers and trends only.
