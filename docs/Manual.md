# HERMES Manual

**HERMES** — Hierarchical Electronic Route Mapping via Eigenstate Summation

A Python framework for computing Green's function electron transmission coefficients G_rs between atom pairs in molecules, enabling prediction of electron transport pathways through molecular junctions.

---

## Table of Contents

1. [Theory](#1-theory)
2. [Architecture](#2-architecture) — Sacred architecture, bomos/kerygma flow, standalone use
3. [Installation and Prerequisites](#3-installation-and-prerequisites)
4. [Core Scripts Reference](#4-core-scripts-reference) — organon, hodopoios, techne, mechane
5. [The NAO Algorithm](#5-the-nao-algorithm)
6. [Running a G_rs Calculation](#6-running-a-grs-calculation) — CLI and standalone workflows, Turbomole GW/BSE path
7. [TD-DFT Extension](#7-td-dft-extension)
8. [TD-DFT and BSE Particle Channel (Spectral Rule)](#8-td-dft-and-bse-particle-channel-spectral-rule) — optical-midgap E_F
9. [Output File Format](#9-output-file-format)
10. [Interactive Menu Reference](#10-interactive-menu-reference)
11. [Environment Variables](#11-environment-variables)
12. [Known Issues and Pitfalls](#12-known-issues-and-pitfalls)
13. [Psychopompos — Electron Pathway Router](#13-psychopompos--electron-pathway-router)
14. [Two-Stage NAO/G_rs Pipeline](#14-two-stage-naogrs-pipeline)
15. [Troubleshooting](#15-troubleshooting)
16. [Molcas — CASSCF/CASPT2 Dyson Orbitals](#16-molcas--casscfcaspt2-dyson-orbitals)

---

## 1. Theory

### The Green's Function Formula

HERMES computes the Yoshizawa orbital-communication electron transmission coefficient:

```
G_rs = Σ_k (C_rk · C_sk) / (E_F − ε_k)
```

where:
- **r, s** — atom indices (the atom pair being evaluated)
- **k** — molecular orbital index (summed over occupied MOs, 0 to HOMO)
- **C_rk** — coefficient of the relevant basis function on atom r in MO k
- **ε_k** — orbital energy of MO k (in Hartree)
- **E_F** — Fermi energy. Ground state: the orbital midgap (ε_HOMO + ε_LUMO) / 2. With a TD-DFT
  or BSE particle channel (`--td-poles`, §8): the optical midgap ε_HOMO + ω₁/2, which reduces to
  the orbital midgap when the response kernel vanishes. Override with `--ef` (Hartree).

### What G_rs Tells You

G_rs quantifies the strength of electron transmission between atoms r and s through the molecular orbital manifold. Large |G_rs| values identify dominant electron transport pathways — the atom pairs that contribute most to molecular conductance.

### Orbital Basis: Why NAO?

The coefficients C_rk can come from different orbital bases:

| Method | Basis | Localization bias | Reproducibility |
|--------|-------|-------------------|-----------------|
| NBO7 (Gaussian) | Natural Atomic Orbitals | None | Gold standard |
| **HERMES NAO** | Natural Atomic Orbitals | None | Matches NBO7 to <0.7% |
| Multiwfn | NAO (from NBO7 density) | None | Literature reference |
| Boys | Spatially localized MOs | Yes — local minima | Program-dependent |
| Pipek-Mezey | Atom-localized MOs | Yes — Kekulé degeneracy | Program-dependent |
| IBO | Intrinsic bond orbitals | Yes — local minima | Program-dependent |

NAOs are unique and unambiguous — computed by diagonalizing atomic blocks of the density matrix. No iterative optimization, no local minima. HERMES reimplements the NAO algorithm independently of NBO7, enabling use with any quantum chemistry program without requiring the NBO7 license.

### Plane Selection and Orbital Families

G_rs is computed using orbitals perpendicular to the chosen analysis plane:

| Plane | s-orbitals | p-orbitals | d-orbitals |
|-------|------------|------------|-----------------|
| XY | s | pz | dxz, dyz, dz2 |
| YZ | s | px | dxy, dxz, dx2-y2 |
| XZ | s | py | dxy, dyz, dx2-y2 |
| SHELL_SUM | s | px, py, pz | all five | 

The s orbital is isotropic (direction-independent), so it appears identically in every plane. Each plane is its own route — s contributions are not triple-counted.

**SHELL_SUM is a validation checksum, not a fourth plane.** It evaluates
Σ_type |G_rs(type)| — the absolute value is taken per angular component *before*
summing. That is deliberate: it makes the number independent of NAO sign/phase
conventions, which is what lets the same molecule be compared across Gaussian,
ORCA and Turbomole. The same step destroys rotation invariance, because
|x| + |y| + |z| is an L1 norm and not a trace, so SHELL_SUM changes when the molecule
is rotated. Never quote it as a coupling, and never trace a pathway through it.
For an orientation-free physical quantity use the axis-projected σ/π/δ
decomposition (`hermes_grs_from_checkpoint.py --decompose axis`), which is a
genuine invariant and satisfies G_σ + G_π + G_δ = G_total(spd).

**SHELL_SUM was called `P_SUM` before 2026-09-17.** The old name dated from a
p-only orbital family and had stopped describing the quantity, which sums every
type in the selected family. The old spelling is still accepted wherever a plane
is named (`--planes P_SUM`), and result files written before the rename --- named
`*_P_SUM.txt`, several hundred of them under `Benchmark/` --- are still discovered
automatically, spin-suffixed variants included. Nothing writes the old name any
more, so `--planes P_SUM` produces `*_SHELL_SUM.txt`: a batch script that
regenerates and then reads back `*_P_SUM.txt` will silently read a stale file.

For planar aromatic molecules lying in the XY plane, the **XY plane / pz orbitals** selection captures the π-system transport. Metal-containing molecules require the **p+d family** to include d-orbital contributions from the metal center. Saturated bridges and protein backbones benefit from the **s+p family**, which makes hydrogen atoms and σ-bonds visible to the analysis.

---

## 2. Architecture

### Sacred Architecture — The Sanctuary

HERMES is organized as a sanctuary inspired by Hermes Trismegistos (Ἑρμῆς ὁ Τρισμέγιστος — the Thrice-Great). Three instruments, one truth: the conductance pathways.

```
HERMES/
├── hermes                    The master CLI — invoke the god
│
├── bomos/                    βωμός (altar) — place input files here
│   └── .fchk, .log, .gjf, coord, control, mos, .molden.input
│
├── kerygma/                  κήρυγμα (proclamation) — results appear here
│   └── G_rs .txt, checkpoints .npz, pathway reports
│
├── hermai/                   ἕρμαι (crossroad pillars) — benchmarks
│
├── ergasterion/              ἐργαστήριον (workshop) — all Python code
│   ├── organon/              ὄργανον — the three instruments
│   │   ├── compute_greens_function_gaussian.py
│   │   ├── compute_greens_function_turbomole.py
│   │   ├── compute_greens_function_orca.py
│   │   ├── compute_greens_function_molcas.py
│   │   ├── compute_nao_from_fchk.py
│   │   ├── compute_nao_from_turbomole.py
│   │   ├── compute_nao_from_orca.py
│   │   ├── compute_nao_from_molcas.py
│   │   ├── hermes_nao_save_gaussian.py
│   │   ├── hermes_nao_save_turbomole.py
│   │   ├── hermes_nao_save_orca.py
│   │   ├── hermes_nao_save_molcas.py
│   │   └── hermes_grs_from_checkpoint.py
│   ├── hodopoios/            ὁδοποιός — the path-maker
│   │   └── psychopompos.py
│   ├── techne/               τέχνη — interpretive craft
│   │   ├── compare_greens_function.py
│   │   └── compare_nao_coefficients.py
│   └── mechane/              μηχανή — mechanical utilities
│       └── validate_grs_benchmark.py
│
├── docs/                     Full manual, NAO technical docs, validation reports
├── QUICKSTART.md             Getting started guide
├── README.md
└── LICENSE
```

### The Bomos/Kerygma Flow

When using the `hermes` CLI, the workflow is:

1. **Offer** — place quantum chemistry output files in `bomos/`
2. **Invoke** — run `./hermes` (interactive) or `./hermes grs gaussian` (direct)
3. **Proclaim** — results appear in `kerygma/`

The CLI sets `cwd=bomos/` when dispatching scripts and directs output to `kerygma/`.

### Standalone Script Use

Every script in `ergasterion/` also works independently. Copy any script to your working directory and run it directly — it will read from and write to the current directory. The sanctuary architecture is a convenience, not a requirement.

---

## 3. Installation and Prerequisites

### Required Software

| Program | Purpose | Notes |
|---------|---------|-----------------|
| Python 3.7+ | HERMES scripts | system python3 |
| NumPy | Linear algebra | `pip install numpy` |
| Gaussian 16 | DFT calculations, NBO7 | your Gaussian installation |
| formchk | Checkpoint conversion | ships with Gaussian |
| Turbomole | DFT (dscf, ridft, escf, jobex) | system PATH |
| ORCA 6.x | DFT calculations | system PATH |
| orca_2mkl | Molden file conversion | same directory as ORCA |
| Multiwfn 3.8 | Reference G_rs (literature standard) | optional, for comparison |
| OpenBabel | SMILES → 3D geometry | `obabel`, optional |

### Python Dependencies

```bash
pip install numpy
# Optional, for validation DOCX generation:
pip install python-docx scipy
```

---

## 4. Core Scripts Reference

All scripts live in `ergasterion/` and are organized by function:

### organon/ — G_rs Computation Instruments

| Script | Input | Coefficient Sources | Output |
|--------|-------|-------------------|--------|
| `compute_greens_function_gaussian.py` | `.log` + `.gjf` (NBO7) or `.fchk` (HERMES NAO) | NBO7 NAOMO, HERMES NAO | `{mol}_*_XY.txt` |
| `compute_greens_function_turbomole.py` | `coord` + `control` + `mos`/`alpha`/`beta` | NAO, AO, Boys, PM, IBO | `{mol}_turbo_XY.txt` |
| `compute_greens_function_orca.py` | `.out` + `.inp` (NBO) or `.molden.input` (HERMES NAO) | NBO/LMO, PM Molden, HERMES NAO | `{mol}_orca_*_XY.txt` |
| `compute_greens_function_molcas.py` | `.rasscf.molden` + `Dyson.SF.molden.<J>` + Molcas `.output` | CASSCF/CASPT2 Dyson orbitals | `{prefix}_XY.txt`, `{prefix}_axis.txt` |

Unlike its three siblings, the Molcas driver is **argparse-only** (no interactive
prompts) and deliberately thin — it composes `compute_nao_from_molcas` with the
G_rs engine in `hermes_grs_from_checkpoint` instead of reimplementing the
pipeline. See [section 16](#16-molcas--casscfcaspt2-dyson-orbitals).

### organon/ — NAO Computation Modules

| Script | Reads | Produces |
|--------|-------|----------|
| `compute_nao_from_fchk.py` | Gaussian `.fchk` | NAO coefficients (C_nao matrix) |
| `compute_nao_from_turbomole.py` | Turbomole `mos` + `coord` | NAO coefficients |
| `compute_nao_from_orca.py` | ORCA `.molden.input` | NAO coefficients |
| `compute_nao_from_molcas.py` | Molcas `.rasscf.molden` + RASSI Dyson export + `.output` | NAO basis, Dyson orbitals, CASPT2 poles, resolved E_F |

### organon/ — Two-Stage Pipeline

| Script | Purpose |
|--------|---------|
| `hermes_nao_save_gaussian.py` | Stage 1: Gaussian .fchk → NAO checkpoint (.npz + .json) |
| `hermes_nao_save_turbomole.py` | Stage 1: Turbomole → NAO checkpoint |
| `hermes_nao_save_orca.py` | Stage 1: ORCA .molden → NAO checkpoint |
| `hermes_nao_save_molcas.py` | Stage 1: Molcas Dyson orbitals → NAO checkpoint |
| `hermes_grs_from_checkpoint.py` | Stage 2: checkpoint → G_rs (fast, reusable) |

### techne/ — Analysis and Comparison

| Script | Purpose |
|--------|---------|
| `compare_greens_function.py` | Compare G_rs values between any two sources (interactive or CLI) |
| `compare_nao_coefficients.py` | Compare NAO coefficient matrices |

### mechane/ — Validation

| Script | Purpose |
|--------|---------|
| `validate_grs_benchmark.py` | Batch validation across all molecules |

### hodopoios/ — Pathway Router

| Script | Purpose |
|--------|---------|
| `psychopompos.py` | Greedy electron transfer pathway discovery (see Section 16) |

---

## 5. The NAO Algorithm

HERMES reimplements the NBO7 pre-NAO algorithm (January 2017 standard) using a three-step inter-atomic Löwdin orthogonalization. The implementation is identical across all three program-specific modules.

### Step 1 — Overlap Matrix Recovery

The overlap matrix S is recovered from the MO coefficient matrix C:

```
S = inv(C @ C.T)
```

This works because Turbomole and ORCA store all n_ao MOs (square C matrix), and MOs satisfy `C.T @ S @ C = I`. Gaussian reads S directly from the `.fchk` file.

### Step 2 — Per-atom Löwdin Orthogonalization

For each atom A, compute the intra-atomic Löwdin transformation:

```
W_A = S_AA^{-1/2}
```

Then transform the density matrix P = 2 · C_occ @ C_occ.T into the per-atom orthogonal AO (OAO) basis:

```
P_partial = W @ P @ W
```

where W is the block-diagonal matrix of all per-atom W_A blocks.

### Step 3 — Block Diagonalization per (atom, l, m_l)

For each group of AOs sharing the same atom index, angular momentum l, and magnetic quantum number m_l:
- Diagonalize the corresponding block of P_partial
- Sort eigenvectors by occupancy (descending) — valence before Rydberg
- Phase-normalize: largest |coefficient| is positive
- Result: pre-NAOs (n_ao × n_ao matrix)

### Step 4 — Back-transform and Three-step Inter-atomic Löwdin

Back-transform pre-NAOs to AO basis, then apply Löwdin orthogonalization **separately** to three subsets:

1. **Core pre-NAOs** (e.g., C 1s): Löwdin directly
2. **Valence pre-NAOs** (e.g., C 2s, 2p): project out core, then Löwdin
3. **Rydberg pre-NAOs** (remaining): project out core+valence, then Löwdin

**Critical**: applying Löwdin to all NAOs simultaneously gives G_rs ~11% below NBO7. The three-step separation is essential.

### NMB Identification (Element-Specific)

Natural Minimal Basis (NMB) assignments use a hardcoded dictionary, NOT an occupancy threshold:

```python
_NMB = {
    'H':  {'s': 1},
    'C':  {'s': 2, 'p': 1},   # 5 NMB per C: 1s, 2s, 2px, 2py, 2pz
    'N':  {'s': 2, 'p': 1},
    'O':  {'s': 2, 'p': 1},
    'F':  {'s': 2, 'p': 1},
    'S':  {'s': 3, 'p': 2, 'd': 0},
    'Fe': {'s': 4, 'p': 2, 'd': 1},
    # ...
}
```

Using an occupancy threshold (e.g., 0.1) fails because per-atom Löwdin inflates Rydberg occupancies above 0.1.

### Step 5 — MO Coefficients in NAO Basis

```
C_nao = nao_coeffs_ao.T @ (S @ C_ao)
```

This is an S-metric projection, since NAOs are S-orthonormal.

### Step 6 — G_rs Computation

```
G_rs = Σ_{k=0}^{HOMO} C_nao[pz_r, k] · C_nao[pz_s, k] / (E_F − ε_k)
```

### Turbomole AO Ordering

Turbomole stores angular functions in **non-standard** m_l order:

```
s: [0]
p: m = [+1, -1, 0]       → pz is at INDEX 2, not index 1
d: m = [-2, +1, -1, +2, 0]
f: m = [0, +1, -1, +2, -2, +3, -3]
```

The most common bug: selecting index 1 (py) instead of index 2 (pz) in the p-shell.

### Validated Accuracy

Over 19 molecules (11 PAH + 4 heteroatom + 4 metal):
- HERMES NAO vs NBO7: systematic ~0.5-0.7% coefficient offset (ratio ~0.993)
- Spearman ρ > 0.999 for all PAH molecules
- Topology (pair ranking) fully preserved
- Offset is irreducible without NBO7 source code; scientifically inconsequential

---

## 6. Running a G_rs Calculation

### Using the Hermes CLI (recommended)

The simplest workflow: place files on the bomos, invoke Hermes.

Run these from the **repository root**, where the `hermes` wrapper lives. Without the
wrapper, use the standalone commands in the next subsection instead.

```bash
# Gaussian
cp mol_NBO7.fchk mol_NBO7.log mol_NBO7.gjf bomos/
./hermes grs gaussian

# Turbomole
cp coord control alpha beta bomos/
./hermes grs turbomole

# ORCA
cp mol.molden.input mol.out bomos/
./hermes grs orca

# Molcas (CASSCF/CASPT2 + Dyson) — argparse only, explicit file arguments
./hermes grs molcas o2.rasscf.molden --dyson Dyson.SF.molden.1 \
    --output-molcas o2_dyson.output --anion-output o2_anion.output
#   see section 16

# Or just run ./hermes and follow the interactive menu
./hermes
```

Results appear in `kerygma/`.

### Standalone Script Use

Each script also works independently. Copy it to your calculation directory and run directly:

```bash
cd /path/to/my/gaussian/calculation/
python3 compute_greens_function_gaussian.py
```

In standalone mode, the script reads from and writes to the current directory.

### Gaussian Path (NBO7 or HERMES NAO)

#### NBO7 (Method 1) — requires NBO7 license

```bash
# 1. Run Gaussian with NBO7 keywords
cat > mol_NBO7.com << 'EOF'
%nproc=8
%mem=50GB
%chk=mol_NBO7.chk
# b3pw91/def2svp pop=nbo7read scf=maxcycle=500

Title

0 1
[geometry]

 $NBO NAOMO $END
EOF

g16 mol_NBO7.com > mol_NBO7.log

# 2. Run HERMES (via CLI or standalone)
cp mol_NBO7.log mol_NBO7.gjf bomos/
./hermes grs gaussian
# Select method 1 (NBO7)
```

#### HERMES NAO (Method 2) — no NBO7 license needed

```bash
# 1. Convert checkpoint to formatted checkpoint
formchk mol_NBO7.chk mol_NBO7.fchk

# 2. Run HERMES
cp mol_NBO7.fchk bomos/
./hermes grs gaussian
# Select method 2 (HERMES NAO)
```

### Turbomole Path

```bash
# 1. Run Turbomole ground state
define < define.input    # setup geometry, basis, DFT
dscf > dscf.out          # SCF (or ridft for RI-J)

# 2. Run HERMES
cp coord control alpha beta bomos/
./hermes grs turbomole
# NAO method (default, recommended)
```

### Turbomole GW and BSE-Rooted Path

After a standard ground-state DFT run, the orbital energies that enter the Green's
function can be upgraded to GW quasiparticle energies, and the virtual energies can
be re-anchored on BSE excitation energies. Both are **Turbomole-only** and both are
**flag-only**: they live on `hermes grs checkpoint` and have no interactive prompt,
so picking the checkpoint workflow from the `./hermes` menu silently runs a
ground-state G_rs instead.

#### GW (G₀W₀ quasiparticle corrections)

```bash
# 1. Ground-state DFT
dscf > dscf.out

# 2. Add GW settings to control:
#      $gw
#      $eigenpairs  nbf(AO)      (from $rundimensions in control)
#      $rick
# 3. Run GW
escf > escf_gw.out
#    Produces qpenergies.dat: orbital label, eps(eV), QP-eps(eV), Sigma_c, Sigma_x, Vxc

# 4a. Via the hermes CLI (checkpoint auto-found on bomos/, results to kerygma/).
#     Put qpenergies.dat on the bomos: relative paths in these flags resolve
#     against bomos/, not your shell's cwd, because that is the driver's cwd.
cp qpenergies.dat bomos/
./hermes grs chk --qpenergies qpenergies.dat \
    --window HOMO-5:LUMO+5 --planes XY YZ XZ --family p --threshold 0.001

# 4b. Standalone
python hermes_grs_from_checkpoint.py -c hermes_nao_checkpoint.npz \
    --qpenergies path/to/qpenergies.dat \
    --window HOMO-5:LUMO+5 --threshold 0.001
```

`--qpenergies` reads column 3 (`QP-eps`, in eV), converts to Hartree, and replaces
the KS eigenvalues. The corrected HOMO–LUMO gap (benzene: 6.8 eV → 10.9 eV) changes
the Fermi energy and every G_rs denominator.

> **`--qpenergies` is Turbomole-only.** The parser is written against Turbomole's
> `qpenergies.dat` column layout and assumes C1 symmetry (orbital labels `1a`, `2a`,
> …). ORCA and Gaussian GW output is not accepted and there is no converter. An ORCA
> user has no GW route through HERMES.

> **`--qpenergies` applies one QP spectrum to both spin channels.** The substitution
> writes the same array into `energies_alpha` and `energies_beta`. For a closed shell
> that is exact; for an unrestricted system the beta channel receives alpha's
> quasiparticle energies. Do not combine `--qpenergies` with `--spin both` on an
> open-shell system without checking the printed per-channel energies.

#### BSE (Bethe–Salpeter Equation)

BSE computes optical excitation energies on top of GW — the GW-level equivalent of
TD-DFT. The current route passes `escf_bse.out` to `--td-poles` together with
`--qpenergies`: the particle channel is built by the spectral rule of §8 from the BSE
amplitudes (complete vectors from `sing_a`), with ε^QP_o for the hole and E_F at the
optical midgap ε^QP_HOMO + ω₁^BSE/2. Freeze the core (`$freeze`) when all states are
computed, because the G0W0 core quasiparticle energies are unreliable and core
excitations otherwise enter the sum.

```bash
# Current route (spectral)
./hermes grs chk --qpenergies qpenergies.dat --td-poles /abs/path/BSE/escf_bse.out \
    --window HOMO-10:LUMO+10 --planes XY --family p --threshold 0.01
```

> **Legacy.** The BSE-rooted route below (`--rooted-dir`, `--excitation-energies`)
> indexes root i to LUMO+i−1 and splits degenerate virtuals. It was dropped from the
> paper on 2026-11-18 and is kept only to reproduce old numbers.

```bash
# 1. Copy the GW directory; modify control:
#      - remove $gw
#      - add    $bse
#      - keep   $scfinstab rpas, $soes all N, $rick, $cbas file=auxbasis
# 2. Run BSE
escf > escf_bse.out

# 3. BSE-Rooted — direct parse, no manual extraction.
#    The Root-file glob matches Root{i}_*.out, so symlink the BSE output under
#    that name. One Root file is enough (see note below).
mkdir -p bomos/BSE
ln -s ../escf_bse.out bomos/BSE/Root1_bse.out

# 4a. Via the hermes CLI. --rooted-dir is 'BSE', NOT 'bomos/BSE': the driver
#     already runs with the bomos as its working directory.
./hermes grs chk --qpenergies qpenergies.dat --rooted-dir BSE \
    --window HOMO-10:LUMO+10 --planes XY YZ XZ --family p --threshold 0.01

# 4b. Standalone
python hermes_grs_from_checkpoint.py -c hermes_nao_checkpoint.npz \
    --qpenergies path/to/qpenergies.dat \
    --rooted-dir BSE/rooted \
    --window HOMO-10:LUMO+10 --threshold 0.01

# …or give the eV values on the command line instead of --rooted-dir:
./hermes grs chk --qpenergies qpenergies.dat \
    --excitation-energies 4.013,4.246,5.327 \
    --window HOMO-10:LUMO+10 --threshold 0.01
```

> **Every path you hand an explicit `hermes` subcommand is relative to `bomos/`.**
> All of them run the driver with the bomos as its working directory, so
> `--rooted-dir BSE` finds `bomos/BSE/` and `--rooted-dir bomos/BSE` finds nothing.
> The same applies to `--qpenergies`, to `hermes compare`'s `--multiwfn`/`--gaussian`
> (whose G_rs files live in `kerygma/`, so prefix them `../kerygma/`) and to the
> Molcas file arguments. Absolute paths always work.

> **`--excitation-energies` takes a comma-separated list of eV numbers, not a file.**
> The values are split on commas and passed to `float()`; a path argument raises
> `ValueError`. `_parse_excitation_energies()` reads Turbomole's
> `Excitation energy: <Hartree>` lines alongside the ORCA (`STATE N: E= … au`) and
> Gaussian (`Excited State N: … eV`) formats, so the `--rooted-dir` route needs no
> manual conversion — the explicit route does.

> **One Root file supplies every ω_i.** `apply_rooted_approach()` globs for
> `Root1_*`, `Root2_*`, … only to decide that *some* Root file exists, then takes the
> whole excitation list from the first one it can parse. A BSE or TD output already
> lists all states, so `Root1_bse.out` alone is sufficient and the
> `x Missing: Root2, Root3, …` line in the log is expected, not an error.

(Legacy) BSE-Rooted sets the virtual energies to ε_HOMO^QP + ω^BSE_i, anchoring them on
physical excitation thresholds rather than on individual quasiparticle poles. This
avoids the ranking inversion that GW alone can produce at wide MO windows.

> **`--rooted-dir` defaults to the working directory.** With the flag omitted, rooted
> detection globs `Path.cwd()`. Under `hermes grs chk` (explicit subcommand) that is
> `bomos/`; under the interactive ritual it is `kerygma/`, where Root files never
> live. Name the directory explicitly rather than relying on the default.

### ORCA Path

#### NBO (Method 1)

```bash
# 1. Run ORCA with NBO
cat > mol.inp << 'EOF'
! B3PW91 def2-SVP
%nbo
  NAOMO
end
%maxcore 2000
%pal nprocs 24 end
* xyzfile 0 1 mol.xyz
EOF

orca mol.inp > mol.out

# 2. Run HERMES
cp mol.out bomos/
./hermes grs orca
# Select method 1 (NBO)
```

#### HERMES NAO (Method 2) — requires canonical Molden file

```bash
# 1. Convert ORCA GBW to Molden format
orca_2mkl mol -molden    # produces mol.molden.input

# 2. Run HERMES
cp mol.molden.input bomos/
./hermes grs orca
# Select method 2 (HERMES NAO)
# Use the NON-_loc molden file (canonical MOs)
```

**Important**: For HERMES NAO, always use the canonical `.molden.input` (not `_loc.molden.input`). The `_loc` file contains localized MOs, which is wrong for NAO computation.

### Localized Methods (Boys / PM / IBO)

#### Turbomole

```bash
# Add localization to control file
echo "\$localize boys" >> control    # or pipek-mezey, ibo
ridft > ridft_loc.out

# Run HERMES — auto-detects localization from control
python3 compute_greens_function_turbomole.py
# Method is auto-selected based on $localize keyword
```

#### ORCA

```bash
# 1. Run ORCA with localization
cat > mol_pm.inp << 'EOF'
! B3PW91 def2-SVP
%loc
  LocMet PM    # or BOYS, IBO
end
%maxcore 2000
%pal nprocs 24 end
* xyzfile 0 1 mol.xyz
EOF

orca mol_pm.inp > mol_pm.out

# 2. Convert binary .loc to Molden
cp mol_pm.loc mol_pm_loc.gbw
orca_2mkl mol_pm_loc -molden    # → mol_pm_loc.molden.input

# 3. Also convert canonical GBW (needed for LMO Fock diagonal)
orca_2mkl mol_pm -molden        # → mol_pm.molden.input

# 4. Run HERMES (both molden files in same directory)
python3 compute_greens_function_orca.py
```

---

## 7. TD-DFT Extension

### Phase I — Non-Rooted TD

Extends the G_rs sum to include virtual MOs involved in TD-DFT excitations:

```
G_rs = Σ_{k=0}^{td_max_virtual} C_rk · C_sk / (E_F − ε_k)
```

where `td_max_virtual` is the highest virtual MO participating in any of the excited states. Virtual MOs contribute with negative denominators (ε_k > E_F).

#### Gaussian TD Setup

```bash
# TD-DFT calculation (reads from ground-state checkpoint)
cat > TD_mol_NBO7.com << 'EOF'
%nproc=8
%mem=50GB
%oldchk=mol_NBO7.chk
%chk=TD/TD_mol_NBO7.chk
# b3pw91/def2svp TD(nstates=10) pop=nbo7read guess=read geom=checkpoint scf=maxcycle=500

TD-DFT for mol

0 1

 $NBO NAOMO $END
EOF

g16 TD_mol_NBO7.com > TD/TD_mol_NBO7.log
```

#### Turbomole TD Setup

```bash
# Add escf section to control file
cat >> control << 'EOF'
$scfinstab rpas
$soes
  a  10
EOF

escf > escf.out
```

### td_max_virtual Determination

From a Gaussian TD log, find the highest virtual MO involved in any excitation:

```bash
grep "occ -> virt\|Excited State" TD_mol_NBO7.log
```

The highest MO number appearing in transitions (0-indexed) is td_max_virtual.

---

## 8. TD-DFT and BSE Particle Channel (Spectral Rule)

### Concept

Every singly excited configuration (i,o,a) of the response problem gives a pole at
ε_o + ω_i with weight w = X² − Y² (Gaussian, ORCA: printed amplitudes; Turbomole: the
complete (X+Y),(X−Y) vectors from `sing_a`). Each virtual a takes the effective energy

```
ε_eff,a = E_F − 1 / ⟨ 1/(E_F − ε_o − ω_i) ⟩_w        (average over configurations of a)
```

which for a complete set of states is exact and for K = 0 reduces to ε_a. At the BSE
level ε_o is the quasiparticle energy (`--qpenergies`).

```bash
python hermes_grs_from_checkpoint.py -c ck.npz -w 0:54 --planes XY --family p+d -t 0.001 \
    --td-poles TD.log            # --td-pole-rule spectral is the default
```

| Flag | Effect |
|------|--------|
| `--td-poles FILE` | Gaussian .log, ORCA .out, Turbomole escf.out (TD-DFT or BSE) |
| `--td-pole-rule` | `spectral` (default); `lowest`, `mean` are diagnostics only |
| `--td-max-roots N` | use the lowest N states |
| `--td-amp-min F` | common relative amplitude cut for cross-program comparisons; disables the `sing_a` reader |
| `--td-weight-floor F` | rebuild a virtual only if its weight exceeds F × the largest (default 0.01) |

### Fermi energy: the optical midgap

With `--td-poles` and the spectral rule, and no `--ef`, the driver sets

```
E_F = ε_HOMO + ω₁/2
```

per spin channel for unrestricted runs, with ε^QP_HOMO at the BSE level. This is the
midpoint between the hole and the lowest effective particle energy, and it reduces to
the orbital midgap when K = 0. Using the Kohn–Sham midgap with a TD particle channel
mixes two levels of theory. `--ef-ks-midgap` restores it only to reproduce numbers from
before 2026-11-23; `--ef-optical` names the default explicitly.

### Number of states and frozen core

The sum converges with the number of states (benzene: within 0.003 Ha⁻¹ of the complete
valence manifold from 300 states). When all states are computed in Turbomole, freeze the
core (`$freeze implicit core=N`): core excitations otherwise enter the sum. The reader
recognises the frozen core from the dimension of `sing_a`.

---

## 9. Output File Format

### G_rs Text Files

All G_rs output files are plain text, one atom pair per line:

```
atom_i  atom_j  G_rs  distance
```

- Atom numbers are 1-indexed
- Sorted by |G_rs| descending
- Threshold: |G_rs| ≥ 0.001 (default)
- Distance in Angstrom

### Filename Conventions

| Source | Pattern | Example |
|--------|---------|---------|
| Gaussian NBO7 | `{mol}_NBO7_XY.txt` | `benzene_NBO7_XY.txt` |
| Multiwfn | `{mol}_multiwfn_XY.txt` | `benzene_multiwfn_XY.txt` |
| Gaussian HERMES NAO | `{mol}_gauss_HermesNAO_XY.txt` | `benzene_gauss_HermesNAO_XY.txt` |
| Turbomole (any) | `{mol}_turbo_XY.txt` | `benzene_turbo_XY.txt` |
| ORCA NBO7 | `orca_{mol}_NBO_XY.txt` | `orca_benzene_NBO_XY.txt` |
| ORCA HERMES NAO | `{mol}_orca_HermesNAO_XY.txt` | `benzene_orca_HermesNAO_XY.txt` |
| ORCA Boys/IBO/PM | `orca_{mol}_{method}_XY.txt` | `orca_benzene_boys_XY.txt` |

### TD/Rooted Output

| Phase | Directory | Pattern |
|-------|-----------|---------|
| Non-rooted TD | `gaussNBO7/TD/` | `TD_{mol}_NBO7_XY.txt` |
| Rooted (Gaussian) | `gaussNBO7/TD/Rooted/` | `TD_{mol}_NBO7_XY.txt` |
| Rooted (Turbomole) | `turbomole/TD/Rooted/` | `TD_turbo_XY.txt` |
| Rooted (ORCA PM) | `orca/pipek-mezey/TD/Rooted/` | `orca_{mol}_TD_XY.txt` |

---

## 10. Interactive Menu Reference

### Gaussian Script — Method Selection

```
Select coefficient source:
  1. NBO7 NAOMO  (from Gaussian .log file)
  2. HERMES NAO  (from .fchk file, density-matrix pre-NAO)
Method [1]:
```

### Turbomole Script — Method Selection

```
COEFFICIENT EXTRACTION METHOD
Available methods:
  1) NAO-based (Natural Atomic Orbitals) - Recommended
  2) AO-based (Atomic Orbitals)
  3) Boys/PM/IBO-localized (if detected in control file)
Select method (1 or 2, default 1):
```

If `$localize` is found in the control file, the localized method is auto-selected.

### ORCA Script — Method Selection

```
Select coefficient source:
  1. NBO / LMO / PM Molden  (from ORCA .out file)
  2. HERMES NAO             (from canonical .molden.input file)
Method [1]:
```

### Common Prompts (All Three Scripts)

**Plane selection:**
```
Select analysis plane (XY, YZ, XZ, or ALL, default XY):
```

**Orbital family:**
```
Select orbital family:
  1) p only          (π-conjugated organic systems)
  2) d only          (metal centers)
  3) p+d             (metal-organic systems)
  4) s+p             (σ-channel / saturated bridges)
  5) s+p+d           (full σ+π+δ)
  6) custom          (type any combination, e.g. 's d' or 's p')
Enter choice (1-6, default 1):
```

**Orbital range:**
```
Select orbital range:
  1) 0 to HOMO (ground state — recommended)
  2) HOMO only
  3) 0 to LUMO
  4) All orbitals
  5) Custom range
Enter choice (1-5):
```

**Fermi energy:**
```
FERMI ENERGY (E_F) CONFIGURATION:
  Midpoint of HOMO-LUMO gap: {value} H
Use midpoint as E_F? (y/n):
```

**Threshold:**
```
Only display G_rs values with |G_rs| >= threshold
Enter threshold (e.g., 1.0):
```

### Common stdin Sequences (for Scripted Runs)

Every interactive prompt in the three drivers now accepts an **empty line** and
falls back to its documented default, so a recipe is just "blank unless you want
something other than the default". The defaults are: plane → XY, family → p,
E_F → HOMO–LUMO midpoint, output mode → threshold, threshold → 0.001.

**Prompt order matters, and it is not the same on every path.** Count tokens
against the order for the path you are driving:

| Path | Prompt order |
|------|--------------|
| Gaussian NBO7 | method → plane → family → *[spin]* → **E_F** → start → end → output mode → threshold |
| Gaussian HERMES NAO | method → plane → family → **range menu** → start → end → E_F → threshold |
| ORCA NBO/LMO/PM | method → plane → family → **E_F** → start → end → output mode → threshold |
| ORCA HERMES NAO | method → plane → family → start → end → *[spin]* → E_F → threshold |
| Turbomole NAO/AO | method → plane → family → **range menu** → start → end → E_F → threshold |
| Turbomole localized | plane → family → **range menu** → start → end → E_F → threshold *(no method prompt — auto-selected from `$localize`)* |

The NBO7/LMO paths ask for **E_F before the orbital range** and take start/end
directly, with **no range menu**. The HERMES NAO and Turbomole paths ask for the
range first, through a 1–6 menu where `5` means "custom range". Mixing the two
orders is what silently desynchronises a recipe.

| Task | Gaussian | Turbomole | ORCA |
|------|----------|-----------|------|
| NBO7 / LMO GS | `1\n\n\n\n0\n{homo}\n\n\n` | — | `1\n\n\n\n0\n{homo}\n\n\n` |
| HERMES NAO GS | `2\n\n\n5\n0\n{homo}\n\n\n` | `\n\n\n5\n0\n{homo}\n\n0.001\n` | `2\n\n\n0\n{homo}\n\n0.001\n` |
| HERMES NAO GS (metals) | `2\n\n3\n5\n0\n{homo}\n\n\n` | `\n\n3\n5\n0\n{homo}\n\n0.001\n` | `2\n\n3\n0\n{homo}\n\n0.001\n` |
| Localized (auto-detect) | — | `\n\n5\n0\n{homo}\n\n0.001\n` | — |

`{homo}` is the 0-based HOMO index, so `0\n{homo}\n` means "sum over occupied MOs
only". Every recipe above is verified to consume exactly its own tokens and leave
nothing on stdin.

**Caveats.**

- **Unrestricted (UHF/UKS) inserts an extra prompt.** The Gaussian NBO7 and ORCA
  HERMES NAO paths ask for a spin channel (`1` alpha / `2` beta / blank = both)
  at the position marked *[spin]* above. Add one token there for open-shell runs.
- **A TD calculation with `Root*` files present inserts a rooted prompt**
  (`y`/`n`, default `n`) before the E_F question. Add a blank token there, or run
  in a directory without `Root*` files.
- **These recipes are positional and will break again** whenever a prompt is
  added. For anything you intend to script, prefer the two-stage pipeline
  ([section 14](#14-two-stage-naogrs-pipeline)): `hermes_nao_save_*.py` and
  `hermes_grs_from_checkpoint.py` are pure-argparse and have no stdin contract at
  all.

---

## 11. Environment Variables

| Variable | Script | Default | Purpose |
|----------|--------|---------|---------|
| `HERMES_TD_MAX_VIRTUAL` | Turbomole G_rs | parser-detected | Override td_max_virtual (force the Gaussian-derived count) |
| `HERMES_MAX_MO` | Turbomole G_rs | all MOs | Limit number of MOs read (for very large systems) |
| `HERMES_NAO_DENSITY` | Gaussian G_rs, HERMES NAO branch | `auto` | Which density the NAOs are built from: `scf`, `ci`, or `auto` |
| `HERMES_NAO_OWSO` | NAO construction (all frameworks) | `1` | OWSO variant: `0` plain Löwdin, `1` W(WσW)^-1/2 (Reed 1985), `2` W^1/2(W^1/2 σ W^1/2)^-1/2 |
| `HERMES_NAO_RAW_WEIGHTS` | NAO construction (all frameworks) | `0` | `1` = weight OWSO by raw pre-NAO occupancies instead of symmetry-averaged ones |
| `HERMES_DIR` | `SigmaPi/sigma_pi_axis_decompose.py` | a hard-coded HPC path | Sanctuary **root** (the directory containing `ergasterion/organon/`) |

Example:
```bash
HERMES_TD_MAX_VIRTUAL=51 python3 compute_greens_function_turbomole.py
```

`run_rooted_hermes.py` sets `HERMES_TD_MAX_VIRTUAL` automatically for all Turbomole rooted runs, ensuring consistent virtual MO counts across programs.

> **These four change your numbers.** `HERMES_NAO_DENSITY`, `HERMES_NAO_OWSO`,
> `HERMES_NAO_RAW_WEIGHTS` and `HERMES_MAX_MO` alter the NAO basis or the MO set
> the Green's function is built from. They are environment variables rather than
> flags because the three G_rs drivers have no argparse and their batch stdin
> contracts must not change; that makes them easy to leave set by accident.
> Unset them before a production run unless you mean them.

> **`HERMES_NAO_DENSITY` disagrees with `--density`.** The Gaussian G_rs driver
> defaults to `auto`, which silently prefers the relaxed excited-state
> `Total CI Density` when the `.fchk` carries one (i.e. when the job ran with
> `density=current`). `hermes_nao_save_gaussian.py --density` defaults to `scf`,
> which always rebuilds from the occupied MOs. The same `.fchk` can therefore give
> two different NAO bases depending on which route you take. For results that must
> match published numbers, set `HERMES_NAO_DENSITY=scf` explicitly.

> **`HERMES_DIR` must point at the repository root, not at `organon/`.** The
> SigmaPi tool appends `ergasterion/organon` itself, and its built-in default is a
> path on an HPC cluster that will not exist on your machine. See
> [section 2](#2-architecture) for the repository layout.

---

## 12. Known Issues and Pitfalls

### Turbomole pz Selection

Turbomole p-shell order is `[px, py, pz]` with m = `[+1, -1, 0]`. **pz is at index 2, not index 1.** Selecting index 1 gives py and silently produces wrong G_rs values. The `TURBO_M_ORDER` constant in `compute_nao_from_turbomole.py` handles this.

### Kekulé Degeneracy in PM Localization

Pipek-Mezey has two degenerate local minima for porphyrin ring systems. ORCA and Turbomole converge to different Kekulé structures, producing WARN/FAIL in cross-program PM comparisons. This is not a bug. Use IBO or NBO7 as reference for porphyrin systems.

### ORCA HERMES NAO: Use Canonical Molden

ORCA `orca_2mkl` creates two files:
- `{mol}.molden.input` — canonical MOs (**use this** for HERMES NAO)
- `{mol}_loc.molden.input` — localized MOs (for Boys/PM/IBO G_rs)

Using the `_loc` file for HERMES NAO gives wrong results.

### Metal Molecules: p+d Orbital Family

For ferrocene, porphyrin-Fe, and other metal-containing systems, select orbital family **3 (p+d)** — not the default p-only. Plain p-only misses Fe d-orbital contributions and gives wrong G_rs.

### Saturated Bridges and Proteins: s+p Orbital Family

For molecules with saturated (non-conjugated) bridges, protein backbones, or hydrogen-bond mediated pathways, select orbital family **4 (s+p)**. Hydrogen atoms have only s valence NAOs and are invisible to the default p-only analysis. The s+p family reveals σ-coupling channels through C-H, N-H, and O-H bonds. For metal-organic systems with saturated bridges, use **5 (s+p+d)**.

### Custom Orbital Family (Option 6)

Option **6** lets you type any combination of `s`, `p`, `d` — space- or comma-separated. This enables combinations not covered by the presets, such as `s` only (pure σ-coupling without any p contribution) or `s d` (σ + δ channels, skipping π). The input is order-independent: `d s` and `s d` produce the same result.

### Channel Decomposition

When the selected orbital family contains more than one channel type (e.g. s+p, p+d, s+p+d), HERMES automatically decomposes G_rs into per-channel contributions. Each channel corresponds to an orbital angular momentum class:

| Channel | Orbital types | Physical role |
|---------|---------------|---------------|
| σ (s) | s | Through-bond σ-coupling, H-atom bridges |
| π (p) | px, py, pz | Conjugated π-system transport |
| δ (d) | dxy, dxz, dyz, dx2-y2, dz2 | Transition-metal superexchange |

The decomposition is exact — G_rs is a linear sum over orbital types, so the per-channel subtotals add up to the total:

```
G_rs(total) = G_rs(s) + G_rs(p) + G_rs(d)
```

**Console output** shows the channel breakdown alongside each pair:

```
  Top 5:
     1-   2: G_rs=  0.023400, dist=  1.530 A  [s=+0.0198 (+85%) p=+0.0036 (+15%)]
```

**The .out summary file** includes a decomposed table with `G(s)`, `G(p)`, `G(d)` columns for each pair.

**The .txt file** is unchanged — it keeps the backward-compatible 4-column format (`atom1 atom2 G_rs distance`) for compatibility with the Psychopompos pathway router.

Single-channel families (`p`, `d`, or `s` alone) skip decomposition since every pair is trivially 100% in that channel.

**Interpretation tips:**

- When channels have the same sign, they reinforce — coupling flows through both σ and π simultaneously
- When channels have opposite signs, they partially cancel — destructive interference between pathways
- Percentages above 100% or negative percentages indicate partial cancellation (e.g. `[s=+250% p=-150%]` means the s-channel is large but partly cancelled by the p-channel)
- For organic saturated bridges (s+p family), σ dominates; for conjugated systems, π dominates
- For metal centers (p+d family), comparing π vs δ contributions reveals the superexchange mechanism

### Axis-Projected σ/π/δ Decomposition

The channel decomposition above splits G_rs by orbital **angular momentum** (s vs p vs d). This answers "which AO type?" but **not** "is the coupling σ or π?", because both σ-bonds and π-bonds are carried by p-orbitals. A saturated σ-bridge and a conjugated π-wire both read ~100% p.

The `--decompose axis` mode resolves this by projecting each orbital onto the **internuclear axis** of each atom pair:

| Component | Definition | Physical meaning |
|-----------|------------|------------------|
| σ | s + p∥(bond axis) + d(m=0) | Head-on overlap — σ-type coupling |
| π | p⊥(bond axis) + d(\|m\|=1) | Sideways overlap — π-type coupling |
| δ | d(\|m\|=2) | Face-on overlap — δ-type coupling |

For each atom pair (r, s) with unit vector **e_rs** along the bond:
- The p-coefficient vector `p_a[k] = (c_px, c_py, c_pz)` is projected onto e_rs (→σ) and the perpendicular plane (→π)
- s-orbitals are always σ (spherical → head-on by definition)
- d-orbital coefficients are rotated to the bond frame via the rank-2 Wigner D² matrix, then classified by magnetic quantum number in that frame: dz2'→σ, dxz'/dyz'→π, dxy'/dx2-y2'→δ
- The result is **rotation-invariant** — no plane selection needed

**Invariant:** `G_σ + G_π + G_δ == G_total(spd)` to machine precision.

**Usage:**

```bash
python hermes_grs_from_checkpoint.py --decompose axis \
    --window HOMO-10:LUMO+10 --threshold 0.01
```

The mode automatically uses the s+p+d family and skips plane selection. Output files use `axis` as the plane label (e.g. `mol_turbo_axis_alpha.txt`).

**Console output:**
```
  Top 5:
     1-   2: G_rs=  0.023400, dist=  1.530 A  [σ=+0.0187 (+80%) π=+0.0047 (+20%)]
    76-  78: G_rs=  2.713600, dist=  2.630 A  [σ=+1.1515 (+42%) π=+1.0389 (+38%) δ=+0.5232 (+19%)]
```

The δ channel appears only when both atoms in a pair have significant d-orbital character (e.g. metal-metal pairs). For organic pairs it is zero.

**When to use which mode:**
- `--family sp` (channel): reports s vs p AO character. Use for saturated bridges where H-atom s contributions matter.
- `--decompose axis`: reports true chemical σ/π/δ. Use to determine the bonding mechanism — is coupling flowing through σ-bonds, π-conjugation, or d-d face-on overlap?

**Example contrast** (from the SigmaPi validation set and siroheme benchmark):

| System | Bridge type | s/p channel split | **Axis σ/π/δ** |
|--------|-------------|-------------------|----------------|
| Norbornyl | Saturated (σ) | 6% s / 94% p | **49% σ / 51% π / 0% δ** |
| Tetracene OPV | Conjugated (π) | 0% s / 100% p | **2% σ / 98% π / 0% δ** |
| Siroheme Fe-Fe | d-superexchange | 95% d / 5% p | **42% σ / 38% π / 19% δ** |

The s/p split makes both organic bridges look like ~100% p. The axis projection correctly separates them. For metal-metal pairs, the δ channel resolves face-on d-d overlap that no other available analysis separates out; in the siroheme Fe-Fe pair it accounts for ~19% of the coupling.

### Turbomole dscf Exit Code 36 = SUCCESS

TmoleX2024 dscf returns exit code 36 on normal convergence, not 0. Check for the presence of the `energy` file instead of the exit code.

### Turbomole /tmp/ddens Conflict

TmoleX2024 dscf hardcodes `/tmp/ddens` regardless of `TURBOTMPDIR`. A stale file from an interrupted run causes I/O errors. Delete `/tmp/ddens` before each dscf invocation. Running multiple dscf jobs simultaneously will cause conflicts.

### ORCA NBO NAOMO Broken with TDDFT (ORCA 6.0.0)

ORCA 6.0.0 cannot write NAOMO coefficients when TDDFT is active. Workaround: use localization methods (PM/Boys/IBO) for ORCA TD validation, or run NBO as a separate ground-state calculation.

### ORCA NBO Fails for Heteroatom Molecules (ORCA 6.0.0)

ORCA 6.0.0 NBO analysis fails with "NBO fails because pure AOs of differing angular symmetry have non-negligible overlap" for molecules containing N, O, and potentially other heteroatoms when using def2-SVP (spherical harmonics). The NAOMO matrix is not produced. C/H-only molecules (PAHs) are unaffected.

**Attempted workarounds that do NOT work:**
- `%basis Cartesian true end` — ORCA 6.0.0 does not recognize this syntax
- `! 6D 10F` — not a valid ORCA keyword
- `! AllCartesian`, `! CartesianBF`, `! NoSphericalBasis` — unrecognized
- `LANG=CART` in NBO keylist — does not fix the AO transformation

**Solution: upgrade to ORCA >= 6.1.0.** The same input file (no `%basis` block, no special flags) runs clean with zero Infinity errors. Tested on glycine (C2H5NO2) and confirmed across PAH/heteroatom molecules.

Note: Multiwfn's Yoshizawa analysis cannot read ORCA NBO output — it only parses Gaussian NBO7 `.log` format. Use HERMES for ORCA G_rs calculations.

### d-orbital component ordering (fixed 2026-08-05)

The Gaussian `.fchk` and Turbomole readers assumed the wrong m_l ordering for
spherical d functions. Verified orderings, checked against NBO7 Fe 3d occupancies
for ferrocene and porphyrinFe2:

| reader | m_l order within a d shell | status |
|---|---|---|
| Gaussian `.fchk` | 0, +1, -1, +2, -2 | was `-2,-1,0,+1,+2` — **fixed** |
| ORCA / Molden | 0, +1, -1, +2, -2 | was already correct |
| Turbomole | 0, +1, -1, **-2, +2** | was `-2,+1,-1,+2,0` — **fixed** |

Turbomole differs from the other two only in writing the |m|=2 pair in the opposite
order. Note `compute_nao_from_turbomole.py` carries **two** `TURBO_M_ORDER` tables
(in `build_ao_basis_def2svp` and `build_ao_basis_turbomole`); the second is the live
path and both were corrected.

**What was affected.** The bug permuted d component *labels* while leaving the d
shell *total* correct. Any shell-summed or total-d quantity was therefore unaffected
— verified: siroheme QM/MM shell sums are identical before and after to 1e-14. What
changed is anything selecting d components by name: the plane decomposition
(`PLANE_ORBITAL_MAP`) and the axis-projected σ/π/δ. The previously documented
"69% δ" for the siroheme Fe(76)-Fe(78) pair was an artefact; the correct split is
42% σ / 38% π / 19% δ, with the same total. Per-component results produced before
this date should be regenerated; shell sums need not be.

### porphyrinFe2/Fe3 ORCA TD Failure

Small HOMO-LUMO gap (0.069 Ha) causes RPA subspace crash in ORCA TDDFT. Turbomole and Gaussian TD work fine for these molecules.

### Gaussian CPCM + geom=checkpoint Segfault

Gaussian 16 l301.exe segfaults when SCRF=(CPCM,...) is combined with `geom=checkpoint`, at any nproc value. Without CPCM, the calculation works. Current workaround: run all calculations in vacuum.

### Turbomole escf Detects Fewer Virtual MOs

Turbomole's escf.out sometimes reports fewer active virtual MOs than Gaussian. Use `HERMES_TD_MAX_VIRTUAL` to force the Gaussian-derived count.

### Turbomole Fortran Notation in escf.out

Excitation energies may appear in Fortran D/E notation (e.g., `0.5999E-01`). The regex must capture the exponent, or 0.060 H is misread as 0.600 H. Fixed in `parse_td_info()`.

### Stuck NBO Processes

After running ORCA NBO jobs, check for orphaned `nbo` processes with `ps aux | grep nbo`. They can run indefinitely at 99.9% CPU without producing output.

### ORCA tmp File Leftovers

ORCA won't start if `*.tmp` files from a previous killed run are present. Clean with `rm *.tmp *.tmp.*` before restarting.

---

## 13. Psychopompos — Electron Pathway Router

### Overview

Psychopompos (`ergasterion/hodopoios/psychopompos.py`, ~1420 lines) is the greedy electron transfer pathway router. It reads HERMES G_rs output files and traces optimal ET pathways from source to target atoms using spectral conductance weights.

Named after Hermes Psychopompos, the guide of souls — here guiding electrons through the molecular bridge. Lives in `hodopoios/` (ὁδοποιός, the path-maker). Replaces the original 11-script eRoutes pipeline (March 2025) with a single unified program.

### Algorithm

1. Auto-discover G_rs files (`*_XY.txt`, `*_YZ.txt`, `*_XZ.txt`) in input directory (or `kerygma/` when using the CLI)
2. Build weighted molecular graph per plane (edges = atom pairs, weights = |G_rs|)
3. Greedy walk: at each step, move to unvisited neighbor with highest |G_rs|
5. Score pathway: product of |G_rs| along all hops
6. Rank all source-target pairs globally by score

### Walk Modes

| Mode | Description |
|------|-------------|
| `noreturn` (default) | Block all visited atoms + entire source group. Forces exploration, guarantees termination. Original eRoutes algorithm. |
| `free` | Block only the previous atom. Allows revisiting — shows delocalization but may loop. Protected by `--max-hops`. |

### Scoring Modes

| Mode | Formula | Exactly optimisable? |
|------|---------|----------------------|
| `product` (default) | running_score = product \|G_rs\| over all hops | No — unbounded (negative cycles), NP-hard on simple paths |
| `bottleneck` | running_score starts at \|G_1\|; subsequent steps multiply only when \|G_step\| < running_score | No — admission depends on the whole prefix, so optimal substructure fails |
| `widest` | min \|G_rs\| along the route (its capacity) | Yes — widest-path Dijkstra, O(E log V) |
| `lex` | `widest`, then fewest hops among the routes that tie | Yes — widest, then BFS on the subgraph at or above C* |
| `series` | series conductance 1/sum(1/\|G_rs\|) | Yes — plain Dijkstra on 1/\|G\| |
| `pprod` | \|G_rs\| product with a fixed cost per hop, prod·exp(-mu·hops) | Only for `mu >= log(max\|G_rs\|)`, or any `mu` under `--graph-filter monotone` |

### Graph Filters

`--graph-filter monotone` keeps only hops that strictly decrease the
**geometric** distance to the acceptor set. The reachable graph is then acyclic,
which makes `product` and `pprod` exactly optimisable in O(V+E) — the product's
intractability is a property of the graph, not of the score.

The criterion is geometric and not hop count for a measured reason: these graphs
are near-complete, so under hop-count monotonicity every donor sits one hop from
an acceptor and every route collapses to the direct donor–acceptor element (all
24 benchmark pairs). Geometric distance leaves multi-hop routes available
(1–12 hops, mean 3.4 on the same benchmark).

**The restriction forbids routes that double back**, and superexchange through a
side group is exactly such a route. A monotone result is therefore a *lower
bound* on the unrestricted optimum, and that belongs in any caption reporting it.
A score with no monotone implementation refuses rather than silently ignoring the
filter.

`product` and `bottleneck` are unit-dependent and are defined here with \|G_rs\| in
Ha^-1; the other three are scale-invariant. All five are **maximised**.

Scoring and routing are independent: `--scoring` picks the number, `--router`
picks how the route is found. `--router exact` is rejected for `product` and
`bottleneck` rather than silently falling back to the greedy walk.

### Via Routing

Two modes for forcing paths through intermediate atoms:

- `--via '4 9 11'` — path must pass through at least ONE of atoms 4, 9, 11 (best is chosen)
- `--via '4 35' --via-all` — path must pass through atom 4 THEN atom 35 in that order

Implementation: segment routing with blocked-node constraints between waypoints.

### Basic Usage

```bash
# Via hermes CLI (reads G_rs from kerygma/)
./hermes route -s 1-6 -t 7-12

# Protein with PDB annotation and PyMOL output
./hermes route -s 1270-1279 -t 1660-1736 \
    --pdb cytochrome_c.pdb \
    --spin alpha --planes XY YZ XZ \
    --walk noreturn --scoring product \
    --pymol --pymol-top 5 \
    -o Phe82_to_heme

# Via routing through cubane sulfurs
./hermes route -s 8 -t 30 --via '4 9 11 15'

# Standalone (point at any directory with G_rs files)
python psychopompos.py ./my_grs_output/ -s 1-6 -t 7-12
```

### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `directory` | (required) | Directory containing G_rs files |
| `-s, --source` | — | Source atoms (e.g., `1-5 7 9-11`). Required **unless** `--manual-path` is used |
| `-t, --target` | — | Target atoms. Required **unless** `--manual-path` is used |
| `--manual-path ATOMS` | — | Draw an explicit atom sequence instead of routing, e.g. `--manual-path '79,75,84'`. First atom is the source, last the target; G_rs values are looked up from the data, only the route is manual. Repeatable. Bypasses the pathfinder entirely — use for figures and for reporting specific atom pairs |
| `--via ATOMS` | — | Intermediate waypoint atoms |
| `--via-all` | off | Force ALL via atoms in order |
| `--top N` | 1 | Paths per source-target pair |
| `--max-hops N` | 500 | Maximum hops per path |
| `--threshold F` | 0.0 | Minimum |G_rs| edge weight |
| `--walk` | `noreturn` | Walk mode: `noreturn` or `free` |
| `--scoring` | `product` | Scoring functional: `product`, `bottleneck`, `widest`, `lex`, `series`, `pprod` |
| `--router` | derived | `greedy` or `exact`; exact only for widest/lex/series (and product/pprod under `--graph-filter monotone`) |
| `--graph-filter` | `none` | `monotone` makes `product`/`pprod` exactly optimisable; forbids back-tracking routes, so the result is a lower bound |
| `--hop-penalty` (alias `--mu`) | `0.0` | Per-hop penalty $\xi$ for `pprod`. Not the chemical potential $\mu=-(\mathrm{IP}+\mathrm{EA})/2$ |
| `--spin` | — | Spin channel: `alpha` or `beta` |
| `--planes` | XY, YZ, XZ, axis — **not** SHELL_SUM | Any of `XY`, `YZ`, `XZ`, `SHELL_SUM`, `axis`, `ALL` (`P_SUM` accepted as the former name of `SHELL_SUM`). See the note below |
| `--pdb FILE` | — | PDB for atom/residue annotation |
| `-o, --output` | `psychopompos` | Output filename stem |
| `--checkpoint` | — | NAO checkpoint (.npz) for per-hop σ/π/δ |
| `--decompose axis` | — | Per-hop σ/π/δ decomposition (requires `--checkpoint`) |
| `--window` | `HOMO-10:LUMO+10` | MO window for σ/π/δ decomposition |
| `--pymol` | off | Generate PyMOL .pml (requires `--pdb`) |
| `--pymol-top N` | 10 | Pathways to show in PyMOL |
| `--label-all` | off | Label every non-hydrogen atom in the PyMOL script. The default labels only pathway atoms, which is what you want for anything larger than a small molecule |
| `--no-html` | off | Skip HTML report |
| `--no-excel` | off | Skip Excel report |
| `--no-docx` | off | Skip Word report |
| `-v, --verbose` | off | Verbose (DEBUG) logging |
| `-q, --quiet` | off | Suppress non-error output |

> **SHELL_SUM is discovered but not routed by default.** A `*_SHELL_SUM.txt` file (or a
> legacy `*_P_SUM.txt`) in the
> directory is picked up and reported, but it is left out of the routed set — by
> the plain default and by `--planes ALL` alike. SHELL_SUM is Σ_type |G_rs|: the
> absolute value is taken per angular component before summing, which makes it
> phase-robust (its purpose — a cross-framework checksum) and destroys rotation
> invariance, because |x|+|y|+|z| is an L1 norm and not a trace. Tracing a walk
> through it is the same category of error as tracing through a summed graph,
> which Psychopompos deliberately never builds. Pass `--planes SHELL_SUM` to route it
> anyway; you will get a warning and the text report will label the section as a
> validation checksum. For an orientation-free physical measure use `axis` G_rs
> files (`hermes_grs_from_checkpoint.py --decompose axis`) with `--planes axis`.

### Output Files

All outputs use the `--output` stem:

| File | Format | Notes |
|------|--------|-------|
| `.txt` | Text | Always generated. Full report with step details, crossing frequency. |
| `.html` | HTML | Styled dark-theme report with tables. |
| `.xlsx` | Excel | Pathways, crossings, per-plane sheets. Requires `openpyxl`. |
| `.docx` | Word | Formatted report. Requires `python-docx`. |
| `.pml` | PyMOL | 3D visualization with colored pathway dashes. Requires `--pymol --pdb`. |

### PDB Integration

With `--pdb`, all output is annotated with atom names, residue names/numbers, and chain IDs. The report includes a residue crossing frequency table showing which residues appear most often as relay stations in pathways.

### Per-Hop σ/π/δ Decomposition

When `--decompose axis` is used with `--checkpoint`, Psychopompos annotates each hop with the axis-projected σ/π/δ decomposition. This shows whether each step in the pathway uses σ-type (head-on), π-type (sideways), or δ-type (face-on) coupling.

```bash
python psychopompos.py ./my_output/ -s 1 -t 137 --spin alpha \
    --decompose axis --checkpoint hermes_nao_checkpoint.npz
```

**Console output** shows the pathway-level σ/π/δ summary:
```
  #1  [  YZ]  1 → 137  Score: 4.18e-02  Hops: 8  Dist: 37.4 Å  σ:21% π:79%
  #2  [  YZ]  76 → 79  Score: 1.52e+01  Hops: 1  Dist: 2.6 Å  σ:51% π:25% δ:24%
```

The δ percentage is shown only when nonzero (i.e., when the pathway traverses metal-metal hops with d-orbital overlap).

**Text report** shows the per-hop breakdown:
```
  → 15  G_rs=+1.96e+01  d=6.855 Å  cum=1.60e+00  [σ=-1.65e+00 (8%) π=+2.03e+01 (92%)]
  → 78  G_rs=+2.71e+00  d=2.630 Å  cum=3.79e+00  [σ=+1.15e+00 (42%) π=+1.04e+00 (38%) δ=+5.23e-01 (19%)]
```

The routing itself uses the plane-specific (or axis/SHELL_SUM) G_rs from the .txt files. The σ/π/δ annotation is computed separately from the NAO checkpoint using the full s+p+d basis — it tells you the physical character of each hop independent of which plane was used for routing.

Psychopompos also supports routing on axis G_rs files (`*_axis.txt`) via `--planes axis` — this is the orientation-free option you want. Routing on SHELL_SUM files (`*_SHELL_SUM.txt`) is possible with an explicit `--planes SHELL_SUM`, but SHELL_SUM is a validation checksum and not physical coupling data; it is excluded from the default plane set for that reason.

### Known Issue: Porphyrin Pi-System Trapping

When targeting a single metal atom (e.g., Fe) in a metalloporphyrin, the greedy walker reaches the porphyrin ring but loops on the conjugated system. Internal ring couplings (|G| ~ 57-79) vastly exceed Fe coupling (|G| ~ 0.07). **Fix:** use the full cofactor as target (e.g., `--target 1660-1736` for all heme atoms).

---

## 14. Two-Stage NAO/G_rs Pipeline

### Motivation

The NAO computation is expensive (~10 min for cytochrome C, 1736 atoms) but window-independent. The two-stage pipeline decouples NAO computation from G_rs evaluation: save NAOs once, reuse for many G_rs computations with different MO windows.

### Stage 1 — NAO Checkpoint (framework-specific, run once)

Three scripts in `ergasterion/organon/`, one per framework, each producing the same checkpoint format:

| Script | Input | Supports |
|--------|-------|----------|
| `hermes_nao_save_turbomole.py` | `coord` + `control` + `mos`/`alpha`/`beta` | Restricted + UHF |
| `hermes_nao_save_gaussian.py` | `.fchk` file | Restricted + UHF/UKS |
| `hermes_nao_save_orca.py` | Canonical `.molden.input` | Restricted + UHF/UKS |

```bash
# Via hermes CLI. The checkpoint is written to bomos/, NOT kerygma/ — it is a
# prepared offering, the input to Stage 2.
./hermes nao turbomole                       # no file argument; reads coord/control
./hermes nao gaussian                        # or: ./hermes nao gaussian benzene.fchk
./hermes nao orca                            # or: ./hermes nao orca benzene.molden.input

# Standalone use
python hermes_nao_save_turbomole.py                          # auto-detects in cwd
python hermes_nao_save_turbomole.py --max-mo 3273            # partial MO reading
python hermes_nao_save_gaussian.py benzene.fchk
python hermes_nao_save_orca.py benzene.molden.input
```

> **Naming the file is optional, but `hermes` will not guess between two.** With
> exactly one `.fchk` (Gaussian) or one `.molden.input`/`.molden` (ORCA) on the
> bomos, the explicit subcommand supplies it for you. With several it prints them
> and exits 1 — deliberately, because this path has to stay scriptable and silently
> picking a molecule would put the wrong number in a table. The bare interactive
> ritual (`./hermes`, then pick the menu entry) prompts with a numbered list
> instead. A `<stem>.molden` sitting beside its own `<stem>.molden.input` counts as
> one candidate, not two. `./hermes nao turbomole` never takes a file — Turbomole's
> inputs have fixed bare filenames.
>
> Paths you give are resolved **relative to `bomos/`**, not to your shell's working
> directory, because the driver is run with the bomos as its cwd.

> **A `.fchk` carrying `Total CI Density` gets a notice, not a prompt.** The
> interactive ritual offers `--density ci` when the block is present; the explicit
> subcommand prints a one-line notice naming the file and proceeds with
> `--density scf`, so scripted runs keep the ground-state behaviour that reproduces
> the published numbers. Pass `--density ci` yourself to opt in.

**Stage 1 options:**

| Option | Applies to | Default | Description |
|--------|-----------|---------|-------------|
| `-o, --output` | all | `hermes_nao_checkpoint.npz` | Checkpoint path (the CLI sets this to `bomos/hermes_nao_checkpoint`) |
| `--nao-basis` | gaussian, turbomole, orca | `shared` | Open-shell NAO basis: `shared` builds one basis from P_total — the only convention under which a cross-spin G_rs comparison is basis-controlled — or `per_spin` builds one per spin. No effect on closed shells |
| `--density` | gaussian | `scf` | `scf` rebuilds the density from occupied MOs (ground state, reproduces all published numbers); `ci` reads the `Total CI Density` block, present only with `density=current` in the route line, and for a `TD(root=N)` job gives a state-specific NAO basis; `auto` uses `ci` when available |
| `--max-mo` | turbomole | all MOs | Read only the first N MOs. S is then recovered by the identity approximation |

`--nao-basis` and `--max-mo` are **flag-only** — the interactive ritual never
prompts for them and always takes the default. `--density` is the one exception:
the ritual offers it, but only for Gaussian and only when the `.fchk` actually
carries a `Total CI Density` block.

**Output:** two files with matching stems:
- `.npz` — compressed arrays: `mo_in_nao_alpha`, `mo_in_nao_beta`, `mo_energies_alpha/beta`, `full_energies_alpha/beta`, `nao_occ_alpha/beta`
- `.json` — metadata: atoms, ao_basis, HOMO/LUMO indices, n_occ, framework info

### Stage 2 — G_rs from Checkpoint (framework-agnostic, run many times)

```bash
# Via hermes CLI (auto-finds the checkpoint on bomos/, writes results to kerygma/)
./hermes grs chk --window HOMO-10:LUMO+10 --planes XY YZ XZ --family p+d \
    --spin both --threshold 0.01

# Standalone
python hermes_grs_from_checkpoint.py -c hermes_nao_checkpoint.npz \
    --window HOMO-10:LUMO+10 --planes XY YZ XZ --family p+d \
    --spin both --threshold 0.01 --output-prefix turbo_turbo
```

**Window syntax:**
- `HOMO-10:LUMO+10` — relative to frontier orbitals
- `0:HOMO` — all occupied MOs (ground state)
- `0:LUMO` — occupied + LUMO
- `all` — all MOs
- `50:100` — raw 0-based indices

**Key options:**

| Option | Default | Description |
|--------|---------|-------------|
| `-c, --checkpoint` | `hermes_nao_checkpoint.npz` | Path to the .npz checkpoint |
| `-w, --window` | interactive | MO window, e.g. `HOMO-10:LUMO+10`, `0:HOMO`, `all`, `50:100` |
| `--mo-indices` | — | Specific MOs, e.g. `HOMO-2,HOMO,LUMO+1` or `459,461,464`. Overrides `--window` |
| `--planes` | interactive | One or more of `XY`, `YZ`, `XZ`, `SHELL_SUM`. **There is no `ALL`** — list the planes you want: `--planes XY YZ XZ` |
| `--family` | interactive | Any combination of `s`, `p`, `d` (e.g. `p`, `s+p`, `p+d`, `s+d`, `s+p+d`); `+` signs are ignored |
| `--spin` | interactive | `alpha`, `beta`, or `both` (unrestricted checkpoints) |
| `--threshold`, `-t` | interactive | Minimum \|G_rs\| for output |
| `--ef` | orbital midgap; optical midgap ε_HOMO + ω₁/2 with `--td-poles` | Custom Fermi energy **in Hartree** |
| `--ef-ks-midgap` | off | With `--td-poles`: use the orbital midgap instead (pre-2026-11-23 numbers only) |
| `--ef-optical` | (default with `--td-poles`) | Names the optical midgap explicitly |
| `--td-poles FILE` | — | TD-DFT or BSE output; particle channel by the spectral rule (§8) |
| `--td-pole-rule` | `spectral` | `lowest`, `mean`: diagnostics only |
| `--td-max-roots N` | all | Use the lowest N states |
| `--td-amp-min F` | 0 | Relative amplitude cut; disables the Turbomole `sing_a` reader |
| `--ef-alpha` / `--ef-beta` | per-spin midpoints | Custom per-spin Fermi energies, in Hartree |
| `-o, --output-prefix` | derived from directory | Output filename prefix |
| `--output-dir` | current directory | Output directory |
| `--occupation-aware` | off | Skip MOs with zero occupation inside the occupied range (fixes non-aufbau SCF solutions) |
| `--decompose axis` | — | Axis-projected σ/π/δ. Forces family `spd` and skips plane selection; writes `*_axis.txt` |
| `--valence-selection` | `auto` | How valence NAOs are picked: `tier` (core/valence/Rydberg classification — correct), `occupancy` (legacy occupancy cut), `auto` (tiers when the checkpoint has them, else occupancy with a warning) |
| `--val-threshold OCC` | `0.1` | Occupancy cut used by `--valence-selection occupancy`. Change only to reproduce an older result |
| `--rooted-dir` | auto-detect in cwd | **Legacy.** Directory holding `Root{i}_*.out` for rooted TD-DFT |
| `--no-rooted` | off | Disable rooted auto-detection |
| `--excitation-energies` | — | Explicit excitation energies in eV, comma-separated, e.g. `4.013,4.246,5.327`. Bypasses Root file parsing |
| `--qpenergies` | — | Path to a Turbomole `qpenergies.dat` from a GW run; replaces KS eigenvalues with GW quasiparticle energies |

> **`--ef` is Hartree, not eV.** Every energy on this interface is Hartree, to match
> the checkpoint. The `.out` summary prints both.

> **There is no `--planes ALL`.** Earlier revisions of this manual listed one; the
> parser rejects it. Name the planes: `--planes XY YZ XZ`. `SHELL_SUM` is accepted but
> is a validation checksum — see [section 13](#13-psychopompos--electron-pathway-router).

Any option left off the command line is prompted for interactively, so a bare
`python hermes_grs_from_checkpoint.py` walks you through window, plane, family,
spin and threshold. `--decompose`, `--valence-selection`, `--val-threshold`,
`--occupation-aware`, `--ef`/`--ef-alpha`/`--ef-beta`, `--qpenergies`,
`--mo-indices` and the rooted options (`--rooted-dir`, `--no-rooted`,
`--excitation-energies`) are **flag-only** and have no interactive equivalent.

> **The `./hermes` interactive ritual cannot reach any flag-only option.** It builds
> the command line as `hermes_grs_from_checkpoint.py -c <checkpoint> --output-dir
> kerygma/` and forwards nothing else, so a user who picks *Compute G_rs from NAO
> checkpoint (Stage 2)* from the menu gets a ground-state, plane-projected run —
> silently, with no prompt and no warning that `--decompose axis`, GW or BSE-rooted
> exist. For anything beyond window/plane/family/spin/threshold, use the explicit
> subcommand `./hermes grs chk <flags>`, which forwards them verbatim.

Output format is identical to the standard HERMES G_rs files (.txt + .out). When the family has multiple channels, the .out file includes a per-channel decomposition table (see [Channel Decomposition](#channel-decomposition)).

**Channel decomposition example:**

```bash
python hermes_grs_from_checkpoint.py -c hermes_nao_checkpoint.npz \
    --window HOMO-10:LUMO+10 --planes XY --family sp --threshold 0.01
# Output shows: G_rs=0.0234  [s=+0.0198 (+85%) p=+0.0036 (+15%)]
```

---

## 15. Troubleshooting

### "The bomos stands empty"

Place input files in the `bomos/` directory. Run `./hermes status` to see what Hermes finds.

### "Could not find atomic coordinates"

- **Gaussian**: Check that the `.log` file contains "Input orientation:" or "Standard orientation:" section
- **Turbomole**: Verify `coord` file exists with `$coord` section
- **ORCA**: Check that `.out` file contains "CARTESIAN COORDINATES (ANGSTROEM)" section

### "NAO population section not found" (Gaussian)

The `.log` file is missing NBO output. Add `pop=nbo7read` to the route line and `$NBO NAOMO $END` after the geometry section.

### HERMES NAO gives ~11% offset from NBO7

You are applying Löwdin to all NAOs simultaneously instead of the three-step core/valence/Rydberg approach. Check that the code uses the `_NMB` and `_CORE` dictionaries for subset identification.

### Wrong G_rs for heteroatom/metal molecules

1. Check orbital family selection: metals need p+d (option 3), saturated bridges need s+p (option 4)
2. Check that canonical MOs are used (not localized) for HERMES NAO
3. For Turbomole, verify the `$atoms` block matches `coord` element labels

### Turbomole define fails with "DUE TO USER SIGNAL"

The stdin sequence is wrong. define requires two leading `\n` characters: first to skip "read default control?" and second to skip "INPUT TITLE" prompts, before the geometry specification (`a coord`).

### Jobs die immediately on launch

1. Check log files for actual errors (the job may have completed quickly)
2. Verify sufficient disk space and memory
3. Check for stale files: `GEO_OPT_FAILED`, `*.tmp`, `/tmp/ddens`
4. Confirm the executable paths are correct

### Turbomole control file is 4 lines after crash

If jobex is killed mid-run, the control file may be reduced to a skeleton. Delete `control` and re-run `define` to regenerate it.

---

## 16. Molcas — CASSCF/CASPT2 Dyson Orbitals

The fourth framework driver, alongside the Gaussian, Turbomole and ORCA ones. It
computes G_rs from **Dyson orbitals** and **CASPT2 ionisation potentials** rather
than from Kohn–Sham orbitals and eigenvalues — the exact Källén–Lehmann form
rather than its Koopmans collapse:

```
G_rs = Σ_n  d_r^n d_s^n / (E_F − ε_n),    ε_n = −IP_n
```

where `d^n` is the Dyson orbital for ionisation channel *n*, expressed in the NAO
basis of the N-electron reference. This is the multireference path: it needs a new
*reader*, and nothing else, because the G_rs engine is agnostic to where its
(coefficient, energy) pairs come from.

### Scripts

| Script | Purpose |
|--------|---------|
| `compute_nao_from_molcas.py` | Reader: NAO basis from the reference density, Dyson orbitals, CASPT2 poles, E_F resolution |
| `compute_greens_function_molcas.py` | One-shot driver: reader → G_rs → `.txt`/`.out` |
| `hermes_nao_save_molcas.py` | Stage 1: Dyson orbitals → NAO checkpoint, for reuse via `hermes_grs_from_checkpoint.py` |

`compute_greens_function_molcas.py` is deliberately thin (~290 lines against
2100–2800 for its siblings): it composes `compute_nao_from_molcas` with
`organize_coefficients`, `compute_grs_*` and `write_results` from
`hermes_grs_from_checkpoint`, rather than cloning the pipeline a fourth time.
That also avoids a fourth copy of the m_l ordering table — which is how the
Gaussian and Turbomole d-ordering bugs survived undetected for months.

### Required inputs

| File | Where it comes from |
|------|---------------------|
| `$Project.rasscf.molden` | RASSCF on the N-electron state — supplies the AO basis, geometry and reference density |
| `Dyson.SF.molden.<J>` | RASSI with `DYSExport` — the Dyson orbitals |
| `$Project.output` | The Molcas output — supplies the CASPT2 (or CASSCF) state energies used as poles |

### E_F is not optional

A Dyson spectrum built from N−1 states has **removal poles only**: no LUMO, hence
no HOMO–LUMO midpoint to default to. The run aborts rather than falling back onto
the least-bound pole, where the denominator vanishes and the engine would silently
drop the dominant term. Supply exactly one of:

| Option | Meaning |
|--------|---------|
| `--anion-output FILE` | N+1 anion Molcas output; E_F = μ = −(IP+EA)/2, computed. **Preferred** |
| `--anion-energy HA` | Anion total energy in Hartree (no basis-set consistency check possible) |
| `--ea-ev EV` | Electron affinity directly, in eV. Positive = bound anion |
| `--ef HA` | Assert E_F in Hartree. Loses to a computed μ if both are given |

The usual mid-gap prescription is the Koopmans limit of μ = −(IP+EA)/2, so the
computed value is the principled one. The resolution logic lives in
`compute_nao_from_molcas.resolve_fermi_energy` and is shared with
`hermes_nao_save_molcas`, so the two cannot drift apart.

The driver warns when E_F lies below the least-bound pole (every denominator then
flips sign relative to the single-determinant convention) and when E_F is within
1e-3 Ha of any pole (G_rs will be dominated by a near-singular denominator).

### CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `reference_molden` | (required) | `$Project.rasscf.molden` of the N-electron state |
| `--dyson FILE` | (required) | `Dyson.SF.molden.<J>` |
| `--output-molcas FILE` | (required) | Molcas output carrying the state energies |
| `--poles {caspt2,casscf}` | `caspt2` | Which state energies become the poles |
| `--anion-output` / `--anion-energy` / `--ea-ev` / `--ef` | — | E_F, see above. One is mandatory |
| `--family` | `spd` | Orbital family, e.g. `p`, `sp`, `spd` |
| `--planes` | — | One or more of `XY`, `YZ`, `XZ`, `SHELL_SUM`. Give this **or** `--decompose axis` |
| `--decompose axis` | — | Axis-projected σ/π/δ (orientation-free). Writes `{prefix}_axis.txt` |
| `--valence-selection` | `auto` | `tier` / `occupancy` / `auto`, same meaning as in `hermes_grs_from_checkpoint.py` |
| `--val-threshold OCC` | `0.1` | Occupancy cut used by `--valence-selection occupancy` |
| `--threshold` | `1e-6` | Minimum \|G_rs\| for output |
| `--nelec N` | — | Expected electron count of the neutral, checked against Σ occupations |
| `--output-prefix` | `molcas_dyson` | Output filename prefix |
| `--output-dir` | `.` | Output directory |

### Usage

```bash
# Direct
python compute_greens_function_molcas.py o2_neutral.rasscf.molden \
    --dyson Dyson.SF.molden.1 --output-molcas o2_dyson.output \
    --anion-output o2_anion.output --decompose axis --family spd

# Via the hermes wrapper (from the repository root; files read from bomos/)
./hermes grs molcas o2_neutral.rasscf.molden \
    --dyson Dyson.SF.molden.1 --output-molcas o2_dyson.output \
    --anion-output o2_anion.output --decompose axis

# Two-stage: checkpoint once, then any window/plane/family
./hermes nao molcas o2_neutral.rasscf.molden \
    --dyson Dyson.SF.molden.1 --output-molcas o2_dyson.output \
    --anion-output o2_anion.output -o molcas_chk.npz
python hermes_grs_from_checkpoint.py -c molcas_chk.npz --planes XY --family spd
```

### Differences from the other drivers

- **No interactive mode.** Every setting is a flag; there is no stdin recipe and
  nothing to desynchronise.
- **No spin channels.** The Dyson path is spin-free at this level; output is
  written as `restricted`.
- **Not in the bomos auto-scanner.** `hermes` with no arguments will not offer
  Molcas: `.molden` and `.out` already resolve to ORCA in the scanner, and the
  interactive ritual has no way to supply the three required file arguments. Use
  the explicit `hermes grs molcas` / `hermes nao molcas` subcommands.
- **Degenerate multiplets are reported**, with their summed pole strength, since
  a Dyson spectrum routinely contains them.

---

*Last updated: 2026-09-17*
*HERMES — Built collaboratively by Adrian Branzanic and Claude (Anthropic)*
