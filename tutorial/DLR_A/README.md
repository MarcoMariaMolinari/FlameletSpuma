# DLR-A

Reacting LES of the DLR-A CH4/H2/N2 jet flame (TNF workshop) with flameletSpumaFoam.

![Computational domain](domain.svg)

![Injector tip, to scale](injector_tip.svg)

## Case

| Boundary | Position | Condition |
|---|---|---|
| `fuelInlet` | pipe start, x = −124.5 mm | Z = 1, 292 K; velocity mapped from 100.5 mm downstream, rescaled to 42.15 m/s (turbulent pipe flow, Re ≈ 15 200) |
| `pipeWall`, `pipeOuter` | pipe, d = 8 mm; nozzle lip | no-slip |
| `coflowInlet` | x = −8 mm, 5 < r < 400 mm | air, 0.3 m/s, 292 K, Z = 0 |
| `lateral` | r = 400 mm (50 d) | slip; T, Z inflow values where flow enters |
| `outlet` | x = 1200 mm (150 d) | p_rgh waveTransmissive, 99 kPa |

- Fuel CH4/H2/N2 = 22.1/33.2/44.7 % vol; air O2/N2/H2O = 20.8/78.4/0.8 % vol.
- Gravity 9.81 m/s² along −x (`buoyancy on`, p_rgh).
- O-grid, 43.6 M cells. LES WALE, `chiModel lesConsistent`, Sct 0.4.
- Table: `PDF-Library` (included, made by `flameGenerator/makeTable.py`).

## Run

```sh
blockMesh            # large-memory node
decomposePar         # 8 subdomains = 2 nodes x 4 GPUs
mpirun -np 8 flameletSpumaFoam -parallel -pool fixedSizeMemoryPool -poolSize 46
```

- endTime 0.5 s. Averages from 0.25 s (`system/favreAverage`).
- About 1.25 s per step on 8 A100 64 GB GPUs, time step about 0.85 µs.

## Output

- `postProcessing/extrema`: field min/max every 100 steps.
- `postProcessing/sampling`: Favre and Reynolds means on the axis and on radial
  lines at x/d = 0.125, 5, 10, 20, 40, 60, 80 (the TNF stations).
