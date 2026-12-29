# Changelog

## v1.0.0 (2026-12)

First public release:

- natural atomic orbitals constructed from Gaussian (`.fchk`), ORCA (Molden), Turbomole
  (`mos`/`alpha`/`beta`) and (Open)Molcas output, two-stage checkpoint pipeline
- Green's-function elements between atoms for the `s`, `p` and `d` families, per plane,
  shell sum and axis-projected σ/π/δ decomposition, restricted and unrestricted
- spectral input from Kohn–Sham, TD-DFT (Gaussian, ORCA, Turbomole), Turbomole G0W0 and BSE,
  and CASSCF Dyson orbitals with CASPT2 poles from (Open)Molcas
- Psychopompos pathway router (`hodopoios/`)
- benchmark inputs and outputs under `hermai/`
