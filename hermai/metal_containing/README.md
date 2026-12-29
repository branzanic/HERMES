# Metal-containing benchmark — deposited inputs

**These are the corrected ground states.** An earlier version of this deposit carried
the states the 2026-08 revision withdrew, and would have handed a reader the wrong
electronic structure with no way to tell that the deposit rather than the code was at
fault. Refreshed 2026-09-10.

| system | charge | mult | state | note |
|---|---|---|---|---|
| ferrocene          | 0 | 1 | singlet | unchanged |
| ferrocenium        | 1 | 2 | doublet | added in this revision; was absent from the deposit entirely |
| porphyrinFe2       | 0 | 3 | triplet | **was deposited as `0 1`** — that singlet is unstable by 1.015 eV |
| porphyrinFe3       | 1 | 4 | quartet | **was deposited as `0 1`** |
| porphyrinFe_2Imid  | 0 | 1 | singlet | unchanged |

`nosymm` is load-bearing on the two porphyrins and on ferrocenium and is present in
their decks. Without it a 143° rotation about *z* mixes p_x and p_y and drops the
cross-framework ρ from 0.99 to 0.66.

## Reading the directories

    <system>/gaussian/    Gaussian 16 C.02 input + output; the .log carries the NBO7
                          NAOMO block, so the NBO7 reference leg is regenerable from
                          the deposit without rerunning Gaussian.
    <system>/orca/        ORCA 6.1.0 input, output and Molden export (corrected state)
    <system>/turbomole/   Turbomole V7.8.1 coord / control / mos (corrected state)

## One caveat a reader will hit

`ferrocenium/gaussian/*.com` uses `guess=read geom=check`, so it reads a checkpoint from
the preceding optimisation rather than standing alone. The geometry it resumes is the
Jahn–Teller-distorted minimum (ten Fe–C distances spread to 2.060–2.146 Å after 0.085 eV
of relaxation, following 0.532 eV of electronic instability at the symmetric geometry).
Run the `spin_opt` stage first, or take the geometry from the `.log`.

## What is not here

The primary `G_rs` outputs (`*_XY.txt`) and their companion parameter records
(`*_XY.out`, which carry plane, orbital family, MO count, HOMO/LUMO indices, summation
window, E_F to eight decimals and the |G_rs| threshold for every published number) are
not in this deposit. They are what would let a reader verify a table without a
commercial licence.
