# HERMES Developer Guide

This guide is for anyone changing the HERMES code: fixing a bug, adding an option, adding a
quantum-chemistry program, or adding a new energy level or routing score. It explains how the
pieces fit together, which interfaces must stay stable, and what to check before a change is
considered done.

For using HERMES, read `docs/Manual.md`. For every command and option, read
`docs/INPUT_INDEX.md`. Known pitfalls are collected in the Manual, section 12, and the
history of every change is in `CHANGELOG.md`. Read those before investigating anything that
looks like a bug, because most surprises are already documented there with their cause.

---

## 1. Architecture

A run has three stages. Each communicates with the next through files on disk, not through
Python objects, so each stage can be rerun alone.

```
program output ──► Stage 1: NAO checkpoint ──► Stage 2: G_rs tables ──► Psychopompos routes
 (bomos/)          hermes_nao_save_*.py        hermes_grs_from_          psychopompos.py
                   + compute_nao_from_*.py     checkpoint.py
                   writes  <name>.npz/.json    writes <tag>_<plane>.txt  writes route.* reports
```

- **Stage 1** is expensive: it builds the natural atomic orbitals (NAOs) and rewrites every
  molecular orbital in that basis. It runs once per wavefunction.
- **Stage 2** is cheap: it sums over a window of orbitals for every atom pair. It is rerun
  freely with different windows, planes, orbital families and energy levels.
- **Psychopompos** reads only the Stage 2 tables. It knows nothing about orbitals.

The `hermes` launcher at the repository root does no chemistry. Its `COMMANDS` table maps
each subcommand to a script, and it forwards the remaining arguments.

### Where the code lives

| Path | Role |
|---|---|
| `hermes` | Launcher: interactive menu, subcommand dispatch, `COMMANDS` and `FRAMEWORK_SIGNATURES` tables |
| `ergasterion/organon/compute_nao_from_turbomole.py` | The NAO algorithm (`compute_nao_from_density`) and the Turbomole reader. Every other reader imports the algorithm from here |
| `ergasterion/organon/compute_nao_from_{fchk,orca,molcas}.py` | Readers for Gaussian, ORCA and Molcas: build the density, overlap and basis, then call the shared algorithm |
| `ergasterion/organon/hermes_nao_save_*.py` | Stage 1 entry points: find the files, call a reader, write the checkpoint |
| `ergasterion/organon/hermes_grs_from_checkpoint.py` | Stage 2: the one G_rs driver, including GW, TD-DFT and BSE energies and the axis decomposition |
| `ergasterion/organon/compute_greens_function_*.py` | Older one-shot interactive drivers (both stages at once), kept for the menu path |
| `ergasterion/hodopoios/psychopompos.py` | The router |
| `ergasterion/hodopoios/render_pathways.py` | PyMOL figure rendering of routes |
| `ergasterion/techne/` | Comparison tools against NBO7 and Multiwfn |
| `ergasterion/mechane/` | Batch validation |
| `tools/make_input_index.py` | Generates `docs/INPUT_INDEX.md` |

---

## 2. Interfaces that must stay stable

Three file formats connect the stages. Changing one breaks every result directory and
script written before the change, so extend them, do not alter them.

### 2.1 The NAO checkpoint (`.npz` + `.json`, same base name)

`.npz` arrays, one set per spin (`_alpha`, `_beta`; identical for restricted runs):

| Key | Shape | Meaning |
|---|---|---|
| `mo_in_nao_*` | n_NAO × n_MO | MO coefficients in the NAO basis |
| `mo_energies_*` | n_MO | orbital energies (Ha) for the stored MOs |
| `full_energies_*` | n_all | orbital energies of every MO, preferred by Stage 2 when present |
| `nao_occ_*` | n_NAO | NAO occupancies |
| `nao_tiers_*` | n_NAO | 0 core, 1 valence, 2 Rydberg, from the NAO construction |

`.json` metadata: `version`, `source`, `is_unrestricted`, `n_atoms`, `n_ao`, `n_mo_*`,
`n_occ_*`, `homo_idx_*`, `lumo_idx_*`, `atoms` (number, element, x, y, z), `ao_basis`
(atom_idx, element, angular_momentum, magnetic_quantum, contraction_idx), `ecp`.

NAO index i in the arrays corresponds to entry i of `ao_basis`. Stage 2 relies on that
correspondence to know which atom and which angular type each NAO belongs to.

Valence functions are selected by `nao_tiers`. Older checkpoints without tiers fall back to an
occupancy cut with a printed warning. Do not remove that fallback, and do not reintroduce the
occupancy cut as the default (see `organize_coefficients` for why).

### 2.2 The G_rs table (`<tag>_<plane>.txt`)

One pair per line, whitespace-separated: atom r, atom s (1-based), signed G_rs in Ha⁻¹,
distance in Å. Sorted by |G| descending. Unrestricted runs write `_alpha` and `_beta`
files. The plane is `XY`, `YZ`, `XZ`, `SHELL_SUM` or `axis`. Signs are part of the result,
because the router uses them for coherent sums.

`SHELL_SUM` was called `P_SUM` before 2026-09-17. Readers must keep accepting the old name,
because many existing result files use it.

### 2.3 The command line

Option names are an interface too: scripts and the paper's reproduction recipes call them.
Rename an option only with an alias that keeps the old spelling working.

---

## 3. Common tasks

### 3.1 Add or change an option of the G_rs driver

1. Add it to the `argparse` setup in `main()` of `hermes_grs_from_checkpoint.py`, with help
   text that states the default and the unit.
2. If the option has an interactive counterpart (window, planes, family, threshold), make
   sure a script that passes the flag never reaches the prompt.
3. Describe it in `docs/Manual.md` if it changes how users work.
4. Regenerate the option index and confirm it is current:
   ```
   python3 tools/make_input_index.py
   python3 tools/make_input_index.py --check
   ```
5. Add a `CHANGELOG.md` entry naming the files changed and what an existing user would see
   differently.

### 3.2 Add a quantum-chemistry program

1. Write `ergasterion/organon/compute_nao_from_<program>.py`. Its job is to produce the AO
   density P, the overlap S and the `ao_basis` list in HERMES ordering, then call
   `compute_nao_from_density(P, S, ao_basis, return_tiers=True)` and
   `transform_mos_to_nao_basis()` from `compute_nao_from_turbomole.py`. Do not copy the
   algorithm. The basis ordering is where most reader bugs live (d-function order, spherical
   versus Cartesian functions, normalisation). Compare against an existing reader on the same
   molecule.
2. Write `ergasterion/organon/hermes_nao_save_<program>.py`, writing exactly the checkpoint
   keys of section 2.1.
3. Add `("nao", "<program>")` and, if relevant, `("grs", "<program>")` to `COMMANDS` in
   `hermes`, and a `FRAMEWORK_SIGNATURES` entry so the interactive mode recognises the files.
4. Validate (section 4): NAO occupancies against NBO7 with
   `ergasterion/techne/compare_nao_coefficients.py`, then G_rs against an existing program
   on the same geometry.
5. Regenerate `docs/INPUT_INDEX.md`.

### 3.3 Add an energy level or a pole rule

Every level shares one checkpoint: only the energies in the denominators change. New levels
should follow the same pattern.

- Replace energies in the energy array and leave the coefficients alone.
- Fix E_F before any substitution that depends on it. `apply_spectral_poles` builds its
  effective energies from E_F, so taking E_F from those energies afterwards would be circular.
  The code computes `ef_canonical` first for this reason.
- Print what was done: which orbitals were replaced, by what, and the E_F used. Every level
  in the driver does this, and it is the only way to audit a result later.
- If the new level reads a program's output file, test the parser on the real file format,
  including the fixed-width Fortran fields that some programs write without separators. A
  regex for one number can read across a field boundary (see section 6).

### 3.4 Add a routing score or router

Scores live in `psychopompos.py` as a `SCORE_*` constant, an accumulator `_acc_*` and an entry
in `rank_key()`. An exact router may be offered for a score only where Dijkstra's algorithm
gives the true optimum. Where it does not, requesting the exact router must stop with an
error, never fall back silently to the greedy walk. Run the router regression (section 4)
after any change to this file.

---

## 4. Checks before a change is done

None of these is optional for a change to Stage 1, Stage 2 or the router.

| Check | What must hold | How |
|---|---|---|
| NAO orthonormality | NAOᵀ S NAO = 1, so over all MOs Σ_k C_rk C_sk = δ_rs for any two NAOs, to ~1e-11 (2e-11 on a 304-function checkpoint) | not printed by the driver: load `mo_in_nao_*` from a checkpoint that stores all MOs and check `C @ C.T` against the identity |
| Axis reconstruction | σ + π + δ equals the full s+p+d coupling to 1e-6 Ha⁻¹ for every pair | compare `--decompose axis` with the plane total |
| Symmetry | benzene's symmetry-equivalent pairs agree to a few 1e-3 Ha⁻¹ at every level, including TD-DFT and BSE | benzene benchmark, class spreads |
| Completeness | with a complete set of excited states, every virtual collects a weight equal to the number of active holes | the `weight … over N states` lines of the spectral rule |
| Cross-program agreement | Gaussian, ORCA and Turbomole give the same couplings on the same geometry, within the published tolerance | `ergasterion/techne/compare_greens_function.py` |
| Router regression | output byte-identical to the goldens apart from timestamp and source hash | `ergasterion/hodopoios/tests/check_goldens.sh`, plus `crosscheck_lex.py` and `crosscheck_series.py` |

When a check changes a published number, say so in `CHANGELOG.md` with old and new values.

---

## 5. Conventions

- **No silent fallbacks.** When a requested method does not apply, stop with an error that
  says why. A silent fallback produces a plausible number from a different method.
- **Record what was used.** Reports carry every setting that affects the numbers. Psychopompos
  writes a provenance block with input hashes and its own source hash. Keep both habits in new
  code.
- **Generated files say so.** A file produced by a script starts with
  `GENERATED by <script> -- do not edit by hand`, and the script is the place to change it.
- **Old names keep working.** When something is renamed, the old spelling stays accepted
  (for example `P_SUM` for `SHELL_SUM`).
- **Frames.** Plane-projected couplings depend on molecular orientation. Gaussian reference
  calculations are run with `nosymm` so all programs share one frame. The axis decomposition
  is orientation-independent and is used whenever one route per system is reported.
- **Numerics in loops.** Prefer numpy over Python loops when an array can grow with system size.
  Complete excited-state manifolds reach 10⁴ states and 10⁸ configuration weights.

---

## 6. Known gaps and lessons

- **Tests need data that is not in the repository.** The router goldens, the cross-checks and
  `ergasterion/mechane/validate_grs_benchmark.py` read benchmark files from a development
  tree outside this repository, by absolute path. They do not run on a fresh clone yet. Moving
  a small benchmark subset into `hermai/` and resolving paths relative to the repository would
  make them portable.
- **`render_pathways.py` falls back to a local PyMOL path** when PyMOL is not on the `PATH`.
  Set the PyMOL executable explicitly on other machines.
- **Fixed-width fields.** Until 2026-11-26 the Turbomole `sing_a` reader used a regex that read
  a following field's leading zero as part of the exponent. Every amplitude below 0.1 that
  preceded a positive one came out 10⁹ or more times too small, while each state still summed
  to about 0.999, so the error was invisible in totals. It was found through the completeness
  check of section 4. The lesson: parse fixed-width output by width, and test parsers against
  an invariant, not only against a printed total.
- **Interactive prompts in batch runs.** A missing flag makes the driver ask for the value. In
  a script without a terminal that ends in `EOFError`. Batch scripts should pass every setting.

---

## 7. Releasing

1. Update the version in `hermes` (`VERSION`) and in `CITATION.cff`.
2. Make sure `CHANGELOG.md` describes every change since the last release.
3. Run `python3 tools/make_input_index.py --check` and the checks of section 4.
4. Tag the release.
