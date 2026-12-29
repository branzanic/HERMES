# Psychopompos — The Electron Pathway Router for HERMES

**Psychopompos** (Ψυχοπομπός) traces optimal electron transfer pathways through molecular systems using HERMES G_rs spectral conductance weights.

Hermes was the psychopomp who guided souls through the underworld. Here, Psychopompos guides electrons through the molecular bridge. HERMES computes the spectral weights; Psychopompos traces the routes.

---

## Quick Start

```bash
# Basic: find best path from atom 1 to atom 30
python psychopompos.py ./grs_directory/ -s 1 -t 30

# Protein: Phe82 to heme, with PDB annotation
python psychopompos.py ./cytochrome_c/ -s 1270-1279 -t 1660-1736 --pdb cyt_c.pdb

# Via routing: force path through specific atoms
python psychopompos.py . -s 8 -t 30 --via '4 9 11'

# All waypoints in order
python psychopompos.py . -s 8 -t 30 --via '4 35' --via-all
```

---

## How It Works

Psychopompos builds a weighted molecular graph from HERMES G_rs output files (one per analysis plane: XY, YZ, XZ). Each edge connects an atom pair with weight |G_rs|. The greedy pathfinder then walks from source to target, always choosing the neighbor with the highest |G_rs|.

### Algorithm

1. **Load G_rs files** — auto-discovers `*_XY.txt`, `*_YZ.txt`, `*_XZ.txt` in the input directory
2. **Build molecular graphs** — one per plane (XY, YZ, XZ)
3. **Greedy walk** — at each step, move to the unvisited neighbor with highest |G_rs|
4. **Score pathway** — one of five functionals; `widest`, `lex` and `series` are
   optimised exactly by the router rather than evaluated on a greedy walk
5. **Rank and report** — all source-target pairs ranked globally by score

---

## Input Format

Psychopompos reads HERMES G_rs output files — plain text, one atom pair per line:

```
atom_i  atom_j  G_rs  distance
```

- Atom numbers are 1-indexed
- Files must end in `_XY.txt`, `_YZ.txt`, or `_XZ.txt`
- Spin-labeled files also supported: `_XY_alpha.txt`, `_XY_beta.txt`

---

## Command-Line Reference

### Required Arguments

| Argument | Description |
|----------|-------------|
| `directory` | Directory containing HERMES G_rs output files |
| `-s, --source` | Source atom(s): single, range, or list (e.g., `1-5 7 9-11`) |
| `-t, --target` | Target atom(s): same format as source |

### Routing Options

| Option | Default | Description |
|--------|---------|-------------|
| `--via ATOMS` | — | Intermediate atoms: path must pass through at least ONE of these |
| `--via-all` | off | With `--via`: require path through ALL via atoms in order |
| `--top N` | 1 | Number of alternative paths per source-target pair |
| `--max-hops N` | 500 | Maximum hops per path (prevents infinite loops) |
| `--threshold F` | 0.0 | Minimum |G_rs| to include an edge |

### Walk and Scoring Modes

| Option | Choices | Default | Description |
|--------|---------|---------|-------------|
| `--walk` | `noreturn`, `free` | `noreturn` | Walk mode (see below) |
| `--scoring` | `product`, `bottleneck`, `widest`, `lex`, `series`, `pprod` | `product` | Scoring functional — the number (see below) |
| `--router` | `greedy`, `exact` | derived | How the route is found. Default: `exact` for widest/lex/series, `greedy` otherwise |
| `--graph-filter` | `none`, `monotone` | `none` | Restrict the graph. `monotone` makes the product exactly optimisable, at the cost of forbidding routes that double back |
| `--mu` | float | `0.0` | Per-hop penalty for `pprod` |

**Walk modes:**
- **`noreturn`** — block all visited atoms + source group throughout the walk. Forces exploration, guarantees termination. This is the original eRoutes algorithm.
- **`free`** — block only the immediately previous atom. Allows revisiting. Shows where the electron delocalizes but may loop.

**Scoring modes:**
- **`product`** — running_score = product of |G_rs| over all hops
- **`bottleneck`** — running_score starts at |G_1|; subsequent steps multiply only when |G_step| < running_score

### Spin and Plane Selection

| Option | Description |
|--------|-------------|
| `--spin {alpha,beta}` | Spin channel for UHF systems |
| `--planes {XY,YZ,XZ,ALL}` | Which planes to analyse (default: all available) |

### PDB and Output

| Option | Default | Description |
|--------|---------|-------------|
| `--pdb FILE` | — | PDB file for structural annotation (residue names, chain IDs) |
| `-o, --output STEM` | `psychopompos` | Output filename stem |
| `--no-html` | off | Skip HTML report |
| `--no-excel` | off | Skip Excel report |
| `--no-docx` | off | Skip Word document report |
| `--pymol` | off | Generate PyMOL .pml visualization script (requires `--pdb`) |
| `--pymol-top N` | 10 | Number of pathways to show in PyMOL script |
| `-v, --verbose` | off | Debug-level logging |
| `-q, --quiet` | off | Suppress non-error output |

---

## Output Files

Given `--output psychopompos` (default), the following files are produced:

| File | Format | Description |
|------|--------|-------------|
| `psychopompos.txt` | Text | Full pathway report (always generated) |
| `psychopompos.html` | HTML | Styled dark-theme report with tables |
| `psychopompos.xlsx` | Excel | Pathways, crossings, per-plane sheets |
| `psychopompos.docx` | Word | Formatted document report |
| `psychopompos.pml` | PyMOL | 3D visualization script (with `--pymol --pdb`) |

### Text Report Contents

- Molecular graph summary (atoms, edges per plane)
- Pathway statistics (best/worst/mean score, hop range, mean distance)
- Per-plane pathway listings (top 50 per plane, with step-by-step details)
- Atom crossing frequency (which atoms appear most often in pathways)
- Residue crossing frequency (which residues appear most often, requires PDB)

---

## Usage Examples

### Small molecule (benzene)

```bash
# Source: ring carbons 1-6, target: hydrogens 7-12
python psychopompos.py ./benzene/gaussNBO7/HermesNAO/ -s 1-6 -t 7-12
```

### Protein electron transfer (cytochrome C)

```bash
# Phe82 (atoms 1270-1279) to heme (atoms 1660-1736)
python psychopompos.py ./cytochrome_c/ \
    -s 1270-1279 -t 1660-1736 \
    --pdb cytochrome_c.pdb \
    --spin alpha --planes XY YZ XZ \
    --walk noreturn --scoring product \
    --pymol --pymol-top 5 \
    -o Phe82_to_heme
```

### Via routing (siroheme Fe-Fe)

```bash
# Fe(8) to Fe(30), force path through cubane sulfur atoms
python psychopompos.py ./siroheme/ -s 8 -t 30 --via '4 9 11 15'

# Force path through atoms 4 THEN 35 in that order
python psychopompos.py ./siroheme/ -s 8 -t 30 --via '4 35' --via-all
```

### Spin-specific analysis

```bash
# Use only beta-spin G_rs files
python psychopompos.py ./data/ -s 1 -t 50 --spin beta

# Analyse only XY plane
python psychopompos.py ./data/ -s 1 -t 50 --planes XY
```

### Threshold filtering

```bash
# Only use edges with |G_rs| >= 0.01
python psychopompos.py ./data/ -s 1 -t 50 --threshold 0.01
```

---

## Known Issues

### Porphyrin pi-system trapping

When targeting a single metal atom (e.g., Fe) in a metalloporphyrin, the greedy walker reaches the porphyrin ring but then loops on the conjugated system. Internal ring couplings (|G| ~ 57-79) vastly exceed Fe coupling (|G| ~ 0.07).

**Fix:** Expand the target to include all cofactor atoms (e.g., `--target 1660-1736` for the full heme group). The walker terminates as soon as it reaches any target atom.

### Free walk mode can loop

With `--walk free`, the walker can revisit atoms and potentially cycle. The `--max-hops` limit prevents infinite loops, but paths may be artificially long. Use `--walk noreturn` (default) for reliable pathfinding.

---

## Architecture

```
Router/
  psychopompos.py       ~1420 lines, single-file implementation

Classes:
  AtomInfo              PDB atom annotation (name, residue, chain, coordinates)
  Edge                  Conductance edge (atom_i, atom_j, G_rs, distance)
  PathStep              One step along a pathway (atom, G_rs, distance, cumulative score)
  Pathway               Complete pathway with scoring and display methods
  MolecularGraph        Weighted graph of atom-pair G_rs values for one plane
  Pathfinder            Greedy walk engine with walk/scoring mode selection
  PathwayAnalysis       Post-processing (crossing frequency, residue frequency, statistics)

Output writers:
  write_text_report()   Plain text
  write_html_report()   Styled HTML (dark theme)
  write_pymol_script()  PyMOL .pml visualization
  write_excel()         Excel (requires openpyxl)
  write_docx()          Word document (requires python-docx)
```

---

## Dependencies

- **Required:** `numpy`
- **Optional:** `openpyxl` (Excel output), `python-docx` (Word output)

---

*A. M. V. Branzanic & C. (Claude) -- 2025-26*
