# hermai — benchmark inputs and outputs

Example inputs and outputs for the benchmark systems of the HERMES paper (in preparation), one folder per system,
one subfolder per program. They are the runs the paper's couplings come from:

- `gaussian/`: B3PW91/def2-SVP single points with NBO 7 (`pop=nbo7read`). Every Gaussian input carries `nosymm`,
  so Gaussian keeps the input orientation and works in the same coordinate frame as ORCA and Turbomole.
- `orca/`: ORCA single points and the molden file HERMES reads. For the amino acids these are the single points
  at the Gaussian geometry (`{AA}_SP.*`).
- `turbomole/`: `control`, `coord` and the orbital file(s) HERMES reads.
- `metal_containing/README.md` lists the charges and spin states of the iron complexes.
- `sigma_pi/` holds the structures of the donor–bridge–acceptor systems.

The complete data behind every table and figure of the paper, with the scripts that generate them, are deposited
at Digital Commons Data of Babeș–Bolyai University (DOI 10.17632/kgkwk4d5sn.1, public after curation).
