# HERMES — Quick Start Guide

```
ἙΡΜῆΣ Ὁ ΤΡΙΣΜΈΓΙΣΤΟΣ — ΤᾺΣ ὉΔΟῪΣ ἌΡΧΕΙ
Hermes the Thrice-Great — He rules the paths
```

---

## How HERMES Works

HERMES computes Green's function electron transmission coefficients (G_rs) between atom pairs in molecules, then traces optimal electron transfer pathways through the molecular graph.

The workflow has three stages:

1. **Offer** — place quantum chemistry output files on the **bomos** (altar)
2. **Compute** — Hermes reads the offerings, computes G_rs or NAO coefficients
3. **Proclaim** — results appear in the **kerygma** (proclamation chamber)

Running `./hermes` with no arguments enters the interactive ritual: Hermes scans the bomos, tells you what he finds, and walks you through the available workflows.

---

## The Sanctuary — Directory Architecture

HERMES is organized as a sanctuary, following the symbolic architecture of Hermes Trismegistos. Each directory has a Greek name that reflects its role.

```
HERMES/
├── hermes              The master CLI — invoke the god
│
├── bomos/              βωμός — the altar
├── kerygma/            κήρυγμα — the proclamation chamber
├── hermai/             ἕρμαι — the crossroad pillars
├── ergasterion/        ἐργαστήριον — the workshop
│   ├── organon/        ὄργανον — the instruments
│   ├── hodopoios/      ὁδοποιός — the path-maker
│   ├── techne/         τέχνη — the craft
│   └── mechane/        μηχανή — the mechanism
│
├── docs/               Documentation and technical reports
```

### bomos/ — the Altar (βωμός)

Place your input files here. This is where Hermes looks for offerings.

**Gaussian files:** `.fchk`, `.log`, `.gjf`, `.com`
**Turbomole files:** `coord`, `control`, `mos` (or `alpha`, `beta` for unrestricted)
**ORCA files:** `.molden.input`, `.out`

```bash
# Example: copy Gaussian files to the altar
cp /path/to/benzene.fchk bomos/
cp /path/to/benzene.log bomos/
cp /path/to/benzene.gjf bomos/
```

### kerygma/ — the Proclamation Chamber (κήρυγμα)

All output appears here. You never need to specify output paths when using the `hermes` CLI — results are automatically directed to the kerygma.

**What appears here:**
- `*.npz` + `*.json` — NAO checkpoint files (Stage 1)
- `*_XY.txt`, `*_YZ.txt`, `*_XZ.txt` — G_rs pair data per analysis plane
- `*.out` — G_rs summary reports
- `psychopompos.*` — pathway reports (`.txt`, `.html`, `.xlsx`, `.docx`, `.pml`)

### hermai/ — the Crossroad Pillars (ἕρμαι)

Benchmark molecules for validation. In ancient Greece, hermai were stone pillars placed at crossroads — they mark whether Hermes walks the paths correctly.

### ergasterion/ — the Workshop (ἐργαστήριον)

All Python code lives here, organized into four sub-workshops:

| Directory | Greek | Role | Contents |
|-----------|-------|------|----------|
| `organon/` | ὄργανον (instrument) | G_rs computation | The three instruments (Gaussian, Turbomole, ORCA), NAO savers, checkpoint reader |
| `hodopoios/` | ὁδοποιός (path-maker) | Pathway routing | Psychopompos — traces electron transfer routes |
| `techne/` | τέχνη (craft) | Analysis | Compare G_rs between methods, compare NAO matrices |
| `mechane/` | μηχανή (mechanism) | Utilities | Batch validation across benchmark molecules |

The three instruments in the organon echo **Hermes Trismegistos** — the Thrice-Great. Three frameworks, one truth: the conductance pathways.

---

## Where the CLI lives

`./hermes`, `bomos/` and `kerygma/` sit at the repository root. Run the commands below
from there. Without the wrapper, call the scripts directly from a directory holding the
calculation files, as in [Standalone Script Use](#standalone-script-use).

## Using the CLI

### Interactive mode (recommended)

```bash
./hermes
```

Hermes scans the bomos, reports what offerings are present, and presents a numbered menu of available workflows. Answer the prompts and results appear in kerygma/.

### Check sanctuary state

```bash
./hermes status
```

Shows what files are on the bomos and what results are in the kerygma.

### Direct commands

```bash
# G_rs computation — reads from bomos/, writes to kerygma/
./hermes grs gaussian
./hermes grs turbomole
./hermes grs orca

# Molcas CASSCF/CASPT2 + Dyson orbitals (explicit file arguments, no prompts)
./hermes grs molcas <ref.rasscf.molden> --dyson <Dyson.SF.molden.J> \
    --output-molcas <job.output> --anion-output <anion.output> --decompose axis

# NAO checkpoint (Stage 1) — heavy computation, run once. Written to bomos/.
# The file argument is optional: with exactly one candidate on the bomos it is
# supplied for you; with several, hermes lists them and stops rather than guess.
./hermes nao gaussian                     # or: ./hermes nao gaussian mol.fchk
./hermes nao turbomole                    # no file argument — bare Turbomole names
./hermes nao orca                         # or: ./hermes nao orca mol.molden.input
./hermes nao molcas <ref.rasscf.molden> --dyson <Dyson.SF.molden.J> \
    --output-molcas <job.output> --anion-output <anion.output>
# Open shell: --nao-basis shared (default) or per_spin. Flag-only, never prompted.

# G_rs from checkpoint (Stage 2) — fast, run many times
./hermes grs chk --window HOMO-10:LUMO+10 --planes XY YZ XZ --family p+d

# Stage 2 excited-state energies — Turbomole only, flag-only (no interactive route)
# Relative paths here resolve against bomos/, not your shell's cwd: put
# qpenergies.dat and the Root directory on the bomos and name them from there.
./hermes grs chk --qpenergies qpenergies.dat          # GW quasiparticle energies
./hermes grs chk --rooted-dir BSE --window HOMO-10:LUMO+10         # rooted TD/BSE
./hermes grs chk --excitation-energies 4.013,4.246,5.327          # eV list, not a file

# Pathway discovery — reads G_rs from kerygma/
./hermes route -s 1-6 -t 7-12
./hermes route -s 1270-1279 -t 1660-1736 --pdb protein.pdb --pymol

# Comparison tools. These also run with bomos/ as cwd, so name the G_rs files
# they compare with absolute paths or with a ../kerygma/ prefix.
./hermes compare --multiwfn ../kerygma/a_XY.txt --gaussian ../kerygma/b_XY.txt
./hermes compare-nao --file1 <nbo1> --file2 <nbo2>
./hermes validate            # takes no options; hard-codes development-tree paths
```

---

---

## Typical Workflows

### Workflow 1: Small molecule, ground state

```bash
# 1. Place files on the altar
cp benzene.fchk benzene.log benzene.gjf bomos/

# 2. Invoke Hermes
./hermes grs gaussian

# 3. Follow the interactive prompts:
#    - Select orbital method (NAO recommended)
#    - Choose analysis plane (XY for planar aromatics)
#    - Set parameters (Fermi energy, threshold, etc.)

# 4. Results appear in kerygma/
ls kerygma/
#   benzene_XY.txt  benzene_XY.out
```

### Workflow 2: Large system, two-stage pipeline

For large molecules (>100 atoms), the two-stage pipeline avoids recomputing NAOs every time you change the MO window or analysis plane.

```bash
# 1. Place files on the altar
cp cytochrome_c.fchk cytochrome_c.log cytochrome_c.gjf bomos/

# 2. Stage 1: compute NAOs (expensive — minutes to hours)
./hermes nao gaussian

# 3. Stage 2: compute G_rs from checkpoint (fast — seconds)
./hermes grs chk --window HOMO-10:LUMO+10 --planes ALL --family p+d --spin both

# 4. Change window and rerun instantly
./hermes grs chk --window HOMO-5:LUMO+5 --planes XY --family p

# 5. σ-channel analysis for saturated bridges (with channel decomposition)
./hermes grs chk --window HOMO-5:LUMO+5 --planes XY --family sp
# Output shows per-channel breakdown: [s=+0.019 (+85%) p=+0.003 (+15%)]

# 6. True chemical σ/π/δ decomposition (axis-projected)
./hermes grs chk --decompose axis --window HOMO-10:LUMO+10
# Projects s/p/d orbitals onto the bond axis per pair:
#   p∥→σ, p⊥→π, d→σ/π/δ via Wigner D² rotation
# Rotation-invariant — no plane selection needed
# Organic: [σ=+0.0187 (+80%) π=+0.0047 (+20%)]
# Metal-metal: [σ=+1.1515 (+42%) π=+1.0389 (+38%) δ=+0.5232 (+19%)]
```

### Workflow 3: Pathway discovery

After computing G_rs, use Psychopompos to trace electron transfer pathways.

```bash
# G_rs files must be in kerygma/ (they are, if you used hermes to compute them)
./hermes route -s 1270-1279 -t 1660-1736 --pdb protein.pdb --spin alpha --pymol

# Output in kerygma/:
#   psychopompos.txt   — detailed text report
#   psychopompos.html  — styled HTML report
#   psychopompos.xlsx  — Excel workbook (if openpyxl installed)
#   psychopompos.docx  — Word document (if python-docx installed)
#   psychopompos.pml   — PyMOL visualization script
```

### Workflow 4: Turbomole (auto-detection)

Turbomole uses bare filenames (`coord`, `control`, `mos`), so just copy them to bomos:

```bash
cp coord control alpha beta bomos/
./hermes grs turbomole
```

### Workflow 5: GW and BSE-Rooted (Turbomole)

Upgrade the orbital energies beyond Kohn-Sham using GW quasiparticle corrections and BSE excitation energies.

```bash
# 1. Run ground-state DFT (dscf or ridft)
dscf > dscf.out

# 2. Run GW (G₀W₀ on top of DFT)
# In control: add $gw and $eigenpairs (see Turbomole manual §14.2)
escf > escf_gw.out
# Produces: qpenergies.dat

# 3. Run BSE (on top of GW — optional, for BSE-Rooted)
# In control: remove $gw, add $bse, keep $scfinstab rpas and $soes
escf > escf_bse.out
# Parse excitation energies from escf_bse.out

# 4. Compute NAO checkpoint (Stage 1 — from ground-state files)
python hermes_nao_save_turbomole.py

# 5a. GW G_rs (replaces KS eigenvalues with QP energies)
python hermes_grs_from_checkpoint.py -c hermes_nao_checkpoint.npz \
    --qpenergies qpenergies.dat --window HOMO-5:LUMO+5 --threshold 0.001

# 5b. BSE-Rooted G_rs (GW occupied + BSE-anchored virtuals)
python hermes_grs_from_checkpoint.py -c hermes_nao_checkpoint.npz \
    --qpenergies qpenergies.dat --excitation-energies bse_excitations.dat \
    --window HOMO-5:LUMO+5 --threshold 0.001
```

**Three levels of theory** for the Green's function denominator:

| Level | Occupied | Virtual | Use when |
|-------|----------|---------|----------|
| KS | KS eigenvalues | KS eigenvalues | Standard (default) |
| GW | QP energies | QP energies | Want corrected gap |
| BSE-Rooted | QP energies | ε_HOMO^QP + ω^BSE | Want physical excitation thresholds |

BSE-Rooted never inverts the para > ortho selectivity ranking, even at wide MO windows where GW alone can fail.

---

## Standalone Script Use

Every Python script in `ergasterion/` can also be used independently, without the sanctuary architecture. Copy any script to your working directory and run it directly:

```bash
# Copy the Gaussian G_rs script and run it wherever your files are
cp ergasterion/organon/compute_greens_function_gaussian.py /path/to/my/calculation/
cd /path/to/my/calculation/
python compute_greens_function_gaussian.py
```

In standalone mode, scripts read from their own directory (or cwd) and write output there. No bomos or kerygma involved — just the script and your files.

This is useful when:
- You want to run HERMES on a remote cluster without installing the full sanctuary
- You prefer a simpler workflow for a one-off calculation
- You want to integrate a single script into your own pipeline

The sanctuary architecture is a convenience layer on top of standalone scripts, not a requirement.

---

## Analysis Planes

G_rs uses orbitals perpendicular to the chosen analysis plane:

| Plane | s-orbitals | p-orbitals | d-orbitals |
|-------|------------|----------------|-----------------|
| XY | s | pz | dxz, dyz, dz2 |
| YZ | s | px | dxy, dxz, dx2-y2 |
| XZ | s | py | dxy, dyz, dx2-y2 |

**Rule of thumb:**
- Planar aromatic in XY plane → use **XY** (captures pi-system)
- Metal centers → use **p+d** orbital family
- Saturated bridges / proteins → use **s+p** (makes H atoms visible)
- Proteins / 3D systems → run **ALL** planes and compare
- Multi-channel families (s+p, p+d, s+p+d) → automatic per-channel decomposition in output
- **σ vs π vs δ bond type?** → use `--decompose axis` (projects s/p/d onto bond axis — rotation-invariant, no plane needed; δ for metal-metal d-d overlap)

---

## Requirements

- Python 3.7+
- NumPy

**Optional:**
- `python-docx` — Word pathway reports
- `openpyxl` — Excel pathway reports
- `scipy` — validation statistics

**Quantum chemistry programs** (at least one):
- Gaussian 16 (with or without NBO7)
- Turbomole 7.x+
- ORCA 6.x

---

## Troubleshooting

### "The bomos stands empty"
Place input files in the `bomos/` directory. Hermes only looks there.

### "No .fchk files found on the bomos"
For Gaussian, you need at minimum a `.fchk` file. Generate it with `formchk`:
```bash
formchk molecule.chk molecule.fchk
```

### Scripts can't find each other (import errors)
Some scripts import from sibling modules (e.g., `compute_nao_from_turbomole`). When using standalone, keep related scripts together. When using the `hermes` CLI, this is handled automatically.

### Output appears in bomos/ instead of kerygma/
This can happen if a script writes to cwd. Use the `hermes` CLI for proper bomos→kerygma routing. In standalone mode, output goes wherever the script runs.

---

*Offer your system upon the bomos. Hermes Trismegistos descends. The pathways will be revealed. The proclamation will return from the kerygma.*
