# HERMES NAO Implementation — Technical Reference
## Reed 1985 Algorithm Adapted to NBO7 10-Step Pipeline

**Last updated**: April 2026
**Status**: Production, validated against NBO7 for 19 PAH + 28 amino acid molecules

---

## 1. Theoretical Foundation

HERMES implements the Natural Atomic Orbital (NAO) orthogonalization procedure
of Reed, Weinstock & Weinhold [J. Chem. Phys. **83**, 735-746 (1985)], adapted
to the 3-tier (core/valence/Rydberg) modification introduced in NBO 7.0
(January 2017 revision).

The algorithm transforms non-orthogonal AO basis functions into orthonormal,
atom-centered Natural Atomic Orbitals that maximize intra-atomic electron
density. NAO populations are rotationally invariant (Reed 1985, Section B).

### Key references

| Source | What it provides |
|--------|-----------------|
| Reed 1985, Appendix (pp. 743-745) | Full mathematical derivation: Eqs. A1-A29 |
| NBO 7.0 REVISIONS file (7-Jan-2017) | "Modified NAO algorithm orthogonalizes core before valence before Rydberg" |
| NBO 7.0 binary (`nbo7.i8.exe` strings) | 10-step pipeline description and subroutine names |
| NBO 7.0 manual, Section B.2.7 | RPNAO keyword: "Revises PAO to PNAO transformation by post-multiplying by T_Ryd and T_red" |

---

## 2. Mathematical Framework (Reed 1985 Equations)

### Definitions

In a non-orthogonal AO basis {chi_k}, two matrices characterize the electronic
structure (Reed 1985, Eqs. A3-A6):

- **Occupation matrix** P: P_kl = integral chi_k* rho_1(r,r') chi_l dr dr'
- **Bond-order matrix** D: rho_1(r,r') = sum_kl D_kl chi_k(r) chi_l*(r')
- **Relationship**: P = SDS (Eq. A6), where S is the AO overlap matrix

The NAO procedure finds an orthonormal transformation T such that
phi_mu = sum_k T_k,mu chi_k, where the NAOs {phi_mu} are maximally
localized on individual atoms with occupancies ordered by magnitude.

### Symmetry averaging (Eq. A11)

For each atom A and angular momentum l, the occupation and overlap matrices
are averaged over the (2l+1) magnetic quantum numbers m:

```
P_bar^(Al) = 1/(2l+1) * sum_{m=-l}^{l} P^(Alm)
S_bar^(Al) = 1/(2l+1) * sum_{m=-l}^{l} S^(Alm)
```

This ensures rotational invariance: the symmetry-averaged weights are
independent of coordinate system orientation (Reed 1985, Section B).

### Pre-NAO formation (Eq. A12)

For each (atom, l) block, solve the generalized eigenvalue problem:

```
P_bar^(Al) N^(Al) = S_bar^(Al) N^(Al) W^(Al)
```

where W^(Al) is the diagonal matrix of symmetry-averaged pre-NAO occupancies.
The eigenvectors N^(Al) are applied to all (2l+1) m_l components, with
per-m occupancies computed separately.

### Occupancy-Weighted Symmetric Orthogonalization — OWSO (Eq. A16)

The central inter-atomic orthogonalization formula:

```
O_w = W (W S W)^{-1/2}
```

where:
- S = overlap matrix of the (non-orthogonal) pre-NAOs in the current tier
- W = diagonal matrix of symmetry-averaged occupancy weights

**Proof of orthogonality**: O_w^T S O_w = (WSW)^{-1/2} W S W (WSW)^{-1/2} = I

When W = I (all weights equal), this reduces to S^{-1/2} (standard Lowdin).
The occupancy weighting biases orthogonalization toward preserving high-occupancy
orbitals, distorting low-occupancy Rydbergs instead.

**Important**: This is NOT the same as W^{1/2}(W^{1/2} S W^{1/2})^{-1/2}.
The correct formula is O_w = W(WSW)^{-1/2} as given in the paper.

### Schmidt orthogonalization (Eq. A15)

Used to project one tier out of another:

```
phi_S = phi_ir - sum_j phi_jm <phi_jm | phi_ir>
```

This removes the component of orbital phi_ir that lies in the space spanned
by the already-orthogonalized set {phi_jm}.

### Low-occupancy threshold (Reed 1985, p. 745)

Rydberg orbitals with symmetry-averaged occupancy below t_w = 10^{-4} are:
1. Removed from the OWSO (to avoid numerical instability from near-zero weights)
2. Schmidt orthogonalized to the more heavily occupied Rydbergs
3. Lowdin orthogonalized among themselves

### Final transformation (Eqs. A17-A18)

```
T = T_{d/g} * T_N
T_N = N * O_S * N_Ryd * O_w * N_Red
```

where the individual factors correspond to intra-atomic diagonalization (N),
Schmidt projections (O_S), Rydberg processing (N_Ryd), OWSO (O_w), and
rediagonalization (N_Red).

### Rotational invariance (Eqs. A19-A29)

Reed 1985 Section B proves that NAO **populations** (diagonal of P_N) are
rotationally invariant. The key result is:

```
T_w' = W(U^t WSWU)^{-1/2} = U^t T_w U     (Eq. A29)
P_N' = U^t P_N U                             (Eq. A23)
```

where U is a coordinate rotation matrix. The symmetry averaging over m
ensures W commutes with U, making the entire transformation equivariant.

**Critical caveat**: While NAO populations are invariant, individual NAO-MO
coefficients (and therefore per-orbital-type G_rs values like G_px, G_py, G_pz)
are NOT frame-independent. The labels px, py, pz refer to specific Cartesian
directions. Different coordinate frames (e.g., Gaussian Standard Orientation
vs ORCA Input Orientation) assign different labels to the same physical orbital.
See Section 7 for implications.

---

## 3. NBO7 10-Step Pipeline and HERMES Implementation

The NBO7 binary (examined via `strings nbo7.i8.exe`) reveals a 10-step
NAO pipeline. HERMES implements all 10 steps identically, with the sole
exception of the proprietary RPNAO revision.

| Step | NBO7 Description | Reed Eq. | HERMES Code |
|------|-----------------|----------|-------------|
| 0 | Pre-NAO occupancies (intra-atomic diag + symmetry averaging) | A11, A12 | `compute_nao_from_density()` lines 300-540 |
| 1 | OWSO core | A16 | `_owso()` on core subset |
| 2 | Schmidt orthogonalize valence to core | A15 | Schmidt projection |
| 3 | OWSO valence | A16 | `_owso()` on valence subset |
| 4 | Schmidt orthogonalize Rydberg to core+valence | A15 | Schmidt projection |
| 5 | Rediag Rydberg (restore natural character) | — | Added April 2026 |
| 6 | OWSO high-occupancy Rydbergs | A16 | `_owso()` on heavy Rydberg subset |
| 7 | Schmidt low-occ Rydbergs to high-occ | A15 | Schmidt projection |
| 8 | Lowdin orthogonalization of low-occ Rydbergs | — | Standard S^{-1/2} |
| 9 | Rediag all (final NAO occupancies) | — | Block rediagonalization |

### NBO7 subroutines (from binary symbol table)

| Subroutine | Role |
|------------|------|
| `naodrv_` | NAO driver (orchestrates pipeline) |
| `worth_` | OWSO (occupancy-weighted symmetric orthogonalization) |
| `rediag_` | Rediagonalization (restore natural character) |
| `redblk_` | Block rediagonalization of density matrix |
| `newryd_` | New Rydberg processing (3-tier, Jan 2017) |
| `newwts_` | New weights for OWSO |
| `atdiag_` | Atomic block diagonalization |

---

## 4. HERMES Implementation Details

### Source files

The NAO algorithm is implemented once in:

```
HERMES/nao_implem/compute_nao_from_turbomole.py   (canonical, 1041 lines)
```

Framework-specific parsers import `compute_nao_from_density` from this module:

```
HERMES/compute_nao_from_fchk.py    (Gaussian .fchk parser)
HERMES/compute_nao_from_orca.py    (ORCA canonical Molden parser)
```

All three frameworks use identical NAO math — only the input parsing differs.

### Key function: `compute_nao_from_density()`

Located at line 300 of `compute_nao_from_turbomole.py`. Takes:
- `density_matrix`: P = 2 * C_occ @ C_occ^T (spinless, from occupied MOs)
- `overlap_matrix`: S (recovered from MO coefficients or read from file)
- `ao_basis_list`: list of AOBasisFunction with atom/l/m assignments
- `ao_to_atom_map`: maps each AO index to its atom

Returns: `(nao_coeffs_ao, nao_occupancies)` — the S-orthonormal NAO basis.

### Key function: `_owso()`

Located at line 570. Implements Eq. A16:

```python
def _owso(pre_naos, S, weights):
    W = np.diag(weights)
    S_eta = pre_naos.T @ S @ pre_naos
    WSW = W @ S_eta @ W
    # Eigendecompose WSW, compute (WSW)^{-1/2}
    eigvals, eigvecs = np.linalg.eigh(WSW)
    WSW_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    # O_w = W @ (WSW)^{-1/2}
    T = W @ WSW_inv_sqrt
    return pre_naos @ T
```

### NMB and CORE identification

Element-specific dictionaries (NOT occupancy threshold):

```python
_NMB = {
    'H':  {'s': 1},
    'C':  {'s': 2, 'p': 1},  'N': {'s': 2, 'p': 1},
    'O':  {'s': 2, 'p': 1},  'F': {'s': 2, 'p': 1},
    'Si': {'s': 3, 'p': 2},  'P': {'s': 3, 'p': 2},
    'S':  {'s': 3, 'p': 2},  'Cl': {'s': 3, 'p': 2},
    'Fe': {'s': 4, 'p': 2, 'd': 1},
    # ... (see source for full list)
}

_CORE = {
    'H': {},  'C': {'s': 1},  'N': {'s': 1},  'O': {'s': 1},
    'Si': {'s': 2, 'p': 1},  'Fe': {'s': 3, 'p': 2},
    # ...
}
```

NMB = Natural Minimal Basis (ground-state configuration).
CORE = inner shells orthogonalized first (1s for 2nd row, 1s2s2p for 3rd row).

### Overlap matrix recovery

All three frameworks recover S from the full (square) MO coefficient matrix:

```
S = inv(C_ao @ C_ao.T)
```

This works because the Molden/alpha/fchk files contain all n_ao MOs, making
C_ao a square non-singular matrix. Gaussian .fchk also provides S directly
in the "Overlap Matrix" section (lower triangle, used as cross-check).

### AO m_l ordering

| Framework | p-shell m_l | d-shell m_l |
|-----------|-------------|-------------|
| Turbomole | +1, -1, 0 (px, py, pz) | -2, +1, -1, +2, 0 |
| ORCA Molden | +1, -1, 0 | 0, +1, -1, +2, -2 |
| Gaussian .fchk | +1, -1, 0 | -2, -1, 0, +1, +2 |

---

## 5. Step 5: Rydberg Rediagonalization (Added April 2026)

After Schmidt projecting Rydbergs out of core+valence space (Step 4), the
projected Rydberg functions may no longer be in natural occupancy order.
Step 5 rediagonalizes the occupation matrix within each (atom, l, m) Rydberg
sub-block, then recomputes symmetry-averaged weights for the heavy/light split.

This step is critical because:
- The Schmidt projection mixes Rydberg functions from different shells
- The heavy/light split (Steps 6-8) depends on correct occupancy ordering
- Without it, Rydberg OWSO uses wrong weights, feeding error into valence

Impact on G_rs (benzene, all pairs with |G| > 0.1):

| Plane | Before Step 5 (mean %) | After Step 5 (mean %) |
|-------|----------------------|---------------------|
| XY (pz) | 0.14 | 0.14 (unchanged — pz unaffected) |
| YZ (px) | 0.84 | 0.38 |
| XZ (py) | 0.93 | 0.41 |

---

## 6. RPNAO — Proprietary, NOT Implemented

The NBO7 binary contains: `/RPNAO/: Revise TPNAO with TRYD and TRED`

This step revises the pre-NAO eigenvectors (TPNAO) using transformations from
Step 5 (TRYD = Rydberg rediag) and Step 9 (TRED = final rediag), then re-runs
the full pipeline. It accounts for the ~0.4% residual G_rs deviation between
HERMES and NBO7.

The NBO7 manual (Section B.2.7) describes RPNAO as: "Revises PAO to PNAO
transformation matrix by post-multiplying by T_Ryd and T_red [Reed 1985]."

Multiple replication attempts failed:
- Iterative feedback (apply Step 9 rotation back to pre-NAOs): diverges
- Damped single-step: worse at all damping factors (0.1-1.0)
- Direct NBO7 rotation matching: worse (pre-NAOs and OWSO are coupled)

The exact algorithm remains proprietary (compiled Fortran, no source available).
The residual is:
- Systematic (ratio ~0.993, not random noise)
- Topology-preserving (Spearman rho > 0.999 for all molecules)
- Present identically in all three HERMES implementations (Gauss/Turbo/ORCA)

Scientific conclusions about which atom pairs dominate electron transport
are unaffected by this residual.

---

## 7. Coordinate Frame Issue: Standard Orientation vs Input Orientation

### The problem

Gaussian rotates molecules to "Standard Orientation" (principal axes of inertia)
in .fchk files. ORCA and Turbomole use Input Orientation (the coordinates
as supplied in the input file). For a given molecule, the two frames differ
by a rotation matrix U.

Because NAO labels (px, py, pz) refer to Cartesian directions, the same
physical orbital gets different labels in different frames. For example,
glycine N lone pair might be labeled "py_val" in Gaussian but "pz_val" in ORCA.

### What IS rotationally invariant

- NAO populations (Reed 1985, Eq. A23): P_N' = U^t P_N U
- Total G_rs summed over ALL orbital types with consistent signs

### What is NOT rotationally invariant

- Per-orbital-type G_rs (G_px, G_py, G_pz individually)
- Per-plane G_rs (XY, YZ, XZ planes)
- SHELL_SUM = |G_px| + |G_py| + |G_pz| (abs per type breaks invariance)

### Why the PAH benchmark was unaffected

All 19 PAH benchmark molecules are planar. For planar molecules, pz is always
perpendicular to the molecular plane regardless of in-plane rotation. The
dominant pi-transport (pz contribution) is therefore frame-independent.
Only px/py (sigma) components rotate, but these are small for PAHs.

### Why amino acids expose the issue

Amino acids are 3D non-planar molecules. All three p-orbital directions carry
significant electron density. Gaussian Standard Orientation and ORCA Input
Orientation produce completely different px/py/pz decompositions, leading to
apparent discrepancies of 12-900% in per-plane G_rs even though the underlying
SCF solutions are identical (total energies match to all digits).

### Resolution

Cross-framework comparison of per-plane or per-orbital-type G_rs requires
enforcing the same coordinate frame. Options:
1. Use `nosymm` in Gaussian to prevent Standard Orientation rotation
2. Rotate ORCA/Turbomole coordinates to match Gaussian's frame (or vice versa)
3. Implement a rotation-invariant G_rs metric in HERMES
4. Compare only within-framework (Gauss vs Gauss, ORCA vs ORCA)

Within-framework comparison works perfectly: Gauss NBO7 vs Gauss HermesNAO
agrees to < 0.35% for all molecules including amino acids.

---

## 8. Validated Results

### Benzene (after all fixes including Step 5)

| Pair | Distance | NBO7 | HERMES | Deviation |
|------|----------|------|--------|-----------|
| ortho (1-2) | 1.396 A | 2.038 | 2.037 | 0.01% |
| para (1-4) | 2.793 A | -1.973 | -1.976 | 0.15% |
| meta (1-3) | 2.418 A | -0.637 | -0.639 | 0.30% |

### Full benchmark (19 molecules, 3 planes each)

- Max absolute G_rs difference: < 0.042
- Mean deviation: 0.14% (pz), 0.38% (px), 0.41% (py)
- Spearman rank correlation: rho > 0.999 for all molecules
- Systematic ratio: ~0.993 (attributed to RPNAO)

### Cross-framework (same coordinates)

Within-framework HermesNAO comparisons (all use same coordinate frame):
- Gauss NBO7 vs Gauss HermesNAO: < 0.35% all molecules
- Turbo NBO7 vs Turbo HermesNAO: < 0.35% all molecules
- ORCA NBO7 vs ORCA HermesNAO: < 0.35% all molecules (ORCA >= 6.1.0 required for heteroatoms)

---

## 9. References

1. Reed, A. E.; Weinstock, R. B.; Weinhold, F. "Natural population analysis."
   J. Chem. Phys. **83**, 735-746 (1985). — Algorithm derivation and invariance proof.

2. NBO 7.0 Program Manual, Weinhold & Glendening. — Keyword reference (RPNAO at B-16).

3. NBO 7.0 REVISIONS file, 7-Jan-2017. — 3-tier modification announcement.

4. Yoshizawa, K.; Tada, T.; Staykov, A. "Orbital views of the electron transport
   in molecular devices." J. Am. Chem. Soc. **130**, 9406-9413 (2008). — G_rs method.
