# verification

Installation check: 128 cells and a synthetic table (`constant/PDF-Library`).
It is not a combustion case.

```sh
./Allrun        # on a GPU node, SPUMA environment loaded
```

Pass: Allrun prints `verification: table read-back check passed` and
`log.solver` ends with `End`.
