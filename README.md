# HERMES

![HERMES — a coupling route across a linked macrocycle dimer, above the hole and particle terms of the Green's function](docs/assets/HERMES_Stone.png)

```
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║              ἙΡΜῆΣ Ὁ ΤΡΙΣΜΈΓΙΣΤΟΣ                           ║
║              ΤᾺΣ ὉΔΟῪΣ ἌΡΧΕΙ                                ║
║                                                              ║
║  Hierarchical Electronic Route Mapping                        ║
║  via Eigenstate Summation                                    ║
║                                                              ║
║  Three instruments · One path · The routes revealed          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
```

A Python program that computes Green's-function elements between atoms, G_rs, in natural atomic orbitals:
how the electronic coupling of an electron-transfer system is distributed over atom pairs and orbital channels.
It reads the output of Gaussian, ORCA, Turbomole and (Open)Molcas, and takes its spectral input from
Kohn–Sham theory up to CASSCF/CASPT2 Dyson orbitals.

---

## What HERMES Does

In the single-determinant (Kohn–Sham or Hartree–Fock) form,

```
G_rs = Sum_k C_rk C*_sk / (E_F - eps_k)
```

where **C_rk** are the coefficients of molecular orbital k on the natural atomic orbitals (NAOs) of atom r,
**eps_k** the orbital energies and **E_F** the Fermi energy. Beyond that level, the same expression takes
quasiparticle or excitation energies as poles, or Dyson orbitals with their pole strengths as residues.

### Key Features

- **Four programs, one result**: NAOs constructed by HERMES itself from Gaussian (`.fchk`), ORCA (Molden),
  Turbomole (`mos`) and (Open)Molcas (RASSI Dyson orbitals); no NBO license required
- **s, p and d families**: couplings involving hydrogen atoms, saturated bridges and transition metals,
  including metal–metal couplings
- **Open shells**: separate α and β spin channels from unrestricted calculations
- **Levels of theory**: Kohn–Sham, TD-DFT (Gaussian, ORCA, Turbomole), G₀W₀ and Bethe–Salpeter (Turbomole),
  and CASSCF Dyson orbitals with CASPT2 poles ((Open)Molcas)
- **Axis-projected σ/π/δ decomposition**: each coupling resolved by symmetry about the atom-pair axis,
  exact and independent of the orientation of the molecule
- **Validated**: identical to Multiwfn on the same NBO7 NAOs; own NAOs reproduce NBO7 to 0.015 Ha⁻¹;
  Gaussian, ORCA and Turbomole agree to 0.0008 Ha⁻¹ over 43 molecules
- **Two-stage pipeline**: NAOs computed once (43 min on one core for the 1736 atoms of cytochrome c),
  then G_rs for any window, plane, family or spin in seconds
- **Psychopompos**: pathway routing on the |G_rs| graph

---

## Quick Start

### 1. Place your files on the bomos (altar)

```bash
# Copy your quantum chemistry output into the bomos directory
cp molecule.fchk HERMES/bomos/          # Gaussian
cp coord control mos HERMES/bomos/      # Turbomole
cp molecule.molden.input HERMES/bomos/  # ORCA
```

### 2. Invoke Hermes

```bash
./hermes
```

Hermes descends, scans the bomos for offerings, and presents the available rituals interactively. Choose your workflow, answer the prompts, and results appear in `kerygma/`.

### 3. Direct commands

```bash
# Interactive G_rs computation (reads from bomos/)
./hermes grs gaussian
./hermes grs turbomole
./hermes grs orca

# Molcas CASSCF/CASPT2 + Dyson orbitals (argparse only, explicit file arguments)
./hermes grs molcas o2.rasscf.molden --dyson Dyson.SF.molden.1 \
    --output-molcas o2_dyson.output --anion-output o2_anion.output --decompose axis

# Two-stage pipeline (recommended for large systems)
./hermes nao gaussian                   # Stage 1: NAO checkpoint, saved to bomos/
./hermes grs chk --window HOMO-10:LUMO+10 --planes XY YZ XZ   # Stage 2: fast G_rs

# Beyond Kohn-Sham (Stage 2 flags, no interactive equivalent)
./hermes grs chk --td-poles td.out --td-pole-rule spectral --window 0:LUMO+7 --planes XY        # TD-DFT
./hermes grs chk --qpenergies qpenergies.dat --td-poles bse.out --td-pole-rule spectral \
    --window 0:LUMO+7 --planes XY                                                               # G0W0 + BSE (Turbomole)

# Pathway discovery (reads G_rs from kerygma/)
./hermes route -s 1270-1279 -t 1660-1736 --pdb protein.pdb --pymol

# Check sanctuary state
./hermes status
```

### Standalone use

Each script in `ergasterion/` also works independently — copy any script and run it directly with your own paths. The sanctuary architecture is a convenience, not a requirement.

> Every `./hermes ...` line above is run from the repository root, where the wrapper,
> `bomos/` and `kerygma/` live. Without the wrapper, invoke the scripts directly from a
> directory holding the calculation files.

---

## Sacred Architecture

```
HERMES/
├── hermes                    The god himself — master CLI
│
├── bomos/                    βωμός (altar)
│   └── place input files here: .fchk, .log, .gjf, coord, control, mos, .molden.input
│
├── kerygma/                  κήρυγμα (proclamation)
│   └── results appear here: G_rs .txt, checkpoints .npz, pathway reports
│
├── hermai/                   ἕρμαι (crossroad pillars)
│   └── benchmark molecules for validation
│
├── ergasterion/              ἐργαστήριον (workshop)
│   ├── organon/              ὄργανον — the three instruments
│   │   ├── compute_greens_function_gaussian.py
│   │   ├── compute_greens_function_turbomole.py
│   │   ├── compute_greens_function_orca.py
│   │   ├── compute_greens_function_molcas.py
│   │   ├── compute_nao_from_fchk.py
│   │   ├── compute_nao_from_turbomole.py
│   │   ├── compute_nao_from_orca.py
│   │   ├── hermes_nao_save_gaussian.py
│   │   ├── hermes_nao_save_turbomole.py
│   │   ├── hermes_nao_save_orca.py
│   │   └── hermes_grs_from_checkpoint.py
│   ├── hodopoios/            ὁδοποιός — the path-maker
│   │   └── psychopompos.py
│   ├── techne/               τέχνη — interpretive craft
│   │   ├── compare_greens_function.py
│   │   └── compare_nao_coefficients.py
│   └── mechane/              μηχανή — mechanical utilities
│       └── validate_grs_benchmark.py
│
├── docs/                     Full manual, technical docs, validation reports
├── LICENSE                   MIT License
└── README.md
```

The naming follows the symbolic architecture of Hermes Trismegistos — the Thrice-Great. Three instruments (Gaussian, ORCA, Turbomole) rise in the organon. Three paths of knowledge, one revelation of conductance.

---

## The NAO Algorithm

HERMES reimplements the NBO7 Natural Atomic Orbital algorithm (January 2017 standard) using a three-step inter-atomic Lowdin orthogonalization:

1. **Overlap matrix recovery** from MO coefficients: `S = inv(C @ C.T)`
2. **Per-atom Lowdin orthogonalization**: `W_A = S_AA^{-1/2}`
3. **Density matrix in OAO basis**: `P_partial = W @ P @ W`
4. **Block diagonalization** per (atom, l, m_l) — eigenvalues = occupancies
5. **Three-step Lowdin**: core, then valence (project out core), then Rydberg (project out core+valence)
6. **MO coefficients in NAO basis**: `C_nao = nao_coeffs.T @ (S @ C_ao)`

The three-step separation is critical — applying Lowdin to all NAOs simultaneously gives ~11% error.

---

## Orbital Basis Comparison

| Method | Basis | Localization bias | Reproducibility |
|--------|-------|-------------------|-----------------|
| NBO7 (Gaussian) | Natural Atomic Orbitals | None | Gold standard |
| **HERMES NAO** | Natural Atomic Orbitals | None | Reproduces NBO7 to 0.015 Ha⁻¹ |
| Multiwfn | NAO (from NBO7 density) | None | Literature reference |
| Boys | Spatially localized MOs | Local minima | Program-dependent |
| Pipek-Mezey | Atom-localized MOs | Kekule degeneracy | Program-dependent |
| IBO | Intrinsic bond orbitals | Local minima | Program-dependent |

NAOs are unique and unambiguous — computed by diagonalizing atomic blocks of the density matrix. No iterative optimization, no local minima.

---

## Plane Selection

G_rs is computed using orbitals perpendicular to the chosen analysis plane:

| Plane | s-orbitals | p-orbitals | d-orbitals |
|-------|------------|-----------|------------|
| XY | s | pz | dxz, dyz, dz2 |
| YZ | s | px | dxy, dxz, dx2-y2 |
| XZ | s | py | dxy, dyz, dx2-y2 |
| SHELL_SUM | s | px, py, pz | all five |

**SHELL_SUM is a validation checksum, not a fourth plane.** It sums |G_rs| per angular
component, which makes it independent of NAO sign conventions (so the same molecule
can be compared across programs) and destroys rotation invariance at the same time,
since |x|+|y|+|z| is an L1 norm and not a trace. Never quote it as a coupling and
never route a pathway through it; Psychopompos excludes it from its default plane
set for that reason. Use `--decompose axis` for a genuine orientation-free measure.

---

## Levels of Theory

The same expression accepts poles and residues from several levels of theory:

| Level | Programs | Input |
|-------|----------|-------|
| Kohn–Sham (default) | Gaussian, ORCA, Turbomole | orbital energies and coefficients |
| TD-DFT | Gaussian, ORCA, Turbomole | `--td-poles` with `--td-pole-rule spectral`: each excited state contributes poles weighted by its amplitudes |
| G₀W₀ | Turbomole | `--qpenergies qpenergies.dat`: quasiparticle energies replace the orbital energies |
| BSE | Turbomole | `--qpenergies` plus the BSE output as `--td-poles`: optical excitations rebuild the particle channel |
| CASSCF/CASPT2 Dyson | (Open)Molcas | `hermes grs molcas`: RASSI Dyson orbitals (cation and anion) with CASPT2 or MS-CASPT2 poles |

For the multireference case, the reference `$Project.rasscf.molden`, the Dyson-orbital Molden files and the
Molcas output are given explicitly:

```bash
./hermes grs molcas mol.rasscf.molden --dyson Dyson.SF.molden.1 \
    --output-molcas mol_dyson.output --anion-output mol_anion.output \
    --poles caspt2 --decompose axis
```

See the [Manual](docs/Manual.md) (sections 7, 8 and 16) and [Lesson 05](lessons/05_gw_quasiparticle.html).

---

## Orbital Families and Decomposition

For planar aromatics in the XY plane, select **XY / pz** to capture pi-system transport. Metal-containing molecules require **p+d** family. Saturated bridges and protein backbones benefit from **s+p**, which makes hydrogen atoms visible to the analysis.

When using a multi-channel family (s+p, p+d, s+p+d), HERMES automatically decomposes G_rs into per-channel contributions — showing how much coupling flows through σ(s), π(p), and δ(d) pathways separately.

For the true chemical σ/π/δ distinction, use `--decompose axis`. This projects each atom pair's orbital coefficients onto the internuclear axis: for p-orbitals, p∥ → σ (head-on), p⊥ → π (sideways); for d-orbitals, the Wigner D² rotation matrix classifies contributions by magnetic quantum number in the bond frame — dz2' → σ (m=0), dxz'/dyz' → π (|m|=1), dxy'/dx2-y2' → δ (|m|=2). The δ channel resolves face-on d–d overlap in metal–metal pairs, as between the two irons of an [Fe₂S₂] cluster.

---

## Validation

- **Evaluation**: on the same NBO7 NAOs of the Gaussian output, HERMES and Multiwfn give identical couplings.
- **NAO construction**: the NAOs built by HERMES reproduce the NBO7 couplings to 0.015 Ha⁻¹ over 43 closed-shell
  molecules (11 aromatic hydrocarbons, 4 heterocycles, 28 amino acids) and in every spin channel of six open-shell
  iron complexes; the iron 3d NAO occupancies agree to 0.004 e.
- **Across programs**: Gaussian, ORCA and Turbomole give couplings that agree to 0.0008 Ha⁻¹.

The benchmark inputs and outputs are in [`hermai/`](hermai/).

---

## Psychopompos — Electron Pathway Router

Psychopompos traces optimal electron transfer pathways through molecular systems using G_rs spectral conductance weights.

```bash
./hermes route -s 1-12 -t 40-52 \
    --planes XY --decompose axis --scoring lex --router exact
```

- **Walk modes**: `noreturn` (block visited atoms) or `free` (block only previous)
- **Scoring**: `product`, `bottleneck`, `widest`, `lex`, `series`, `pprod` (the number)
- **Router**: `greedy` or `exact` (how the route is found) — independent of the scoring
- **Via routing**: force paths through intermediate atoms
- **Output**: text, HTML, Excel, Word, PyMOL PML

---

## Requirements

- Python 3.7+
- NumPy

**Optional:**
- `python-docx` (Word report generation)
- `openpyxl` (Excel report generation)
- `scipy` (validation statistics)

**Quantum chemistry programs** (at least one):
- Gaussian 16 (with or without NBO7)
- ORCA 6.x
- Turbomole
- (Open)Molcas, for CASSCF/CASPT2 Dyson orbitals

---

## Documentation

- [Full Manual](docs/Manual.md) — theory, usage, interactive menus, troubleshooting
- [Input Index](docs/INPUT_INDEX.md) — every command and option
- [NAO Algorithm](docs/NAO_IMPLEMENTATION_TECHNICAL.md) — implementation details
- [Psychopompos](ergasterion/hodopoios/README.md) — pathway router documentation
- [Quick Start](QUICKSTART.md) — getting started guide

---

## Citation

If you use HERMES, please cite the paper and the software version you used:

> A. M. V. Brânzanic and U. Ryde, *HERMES: A Cross-Framework Green's Function Analyzer for Electron-Transfer
> Propagator Elements*, J. Chem. Theory Comput., submitted (2026).

> A. M. V. Brânzanic and U. Ryde, *HERMES: Hierarchical Electronic Route Mapping via Eigenstate Summation*,
> version 1.0.0, https://github.com/branzanic/HERMES (2026).

Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub shows it under "Cite this repository".

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

*Built collaboratively by Adrian Branzanic and Claude (Anthropic) — 2025-2026*
