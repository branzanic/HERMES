# NAO Implementation — HERMES Natural Atomic Orbitals

## Summary

HERMES computes Natural Atomic Orbitals (NAOs) independently from any QM
package's built-in NBO interface. The algorithm follows Reed, Weinstock &
Weinhold [J. Chem. Phys. **83**, 735 (1985)], adapted to the 3-tier
(core/valence/Rydberg) modification introduced in NBO 7.0 (January 2017).

```
G_rs = sum_k C_rk * C_sk / (E_F - eps_k)
```

All three framework parsers (Gaussian, ORCA, Turbomole) share the same NAO math
via `compute_nao_from_density()`; only input parsing differs between frameworks.

---

## Algorithm: 10-step NAO pipeline

| Step | Description | Reed 1985 Eq. |
|------|-------------|--------------|
| 0 | Pre-NAO: intra-atomic diag + symmetry averaging over m_l | A11, A12 |
| 1 | OWSO core | A16 |
| 2 | Schmidt project valence out of core | A15 |
| 3 | OWSO valence | A16 |
| 4 | Schmidt project Rydberg out of core+valence | A15 |
| 5 | Rediag Rydberg (restore natural character) | -- |
| 6 | OWSO high-occupancy Rydbergs | A16 |
| 7 | Schmidt low-occ Rydbergs to high-occ | A15 |
| 8 | Lowdin orthogonalize low-occ Rydbergs | -- |
| 9 | Final rediag (all orbitals) | -- |

**OWSO** = Occupancy-Weighted Symmetric Orthogonalization: `O_w = W(WSW)^{-1/2}`
(Reed 1985, Eq. A16). Preserves high-occupancy orbitals, distorts low-occupancy
Rydbergs. Symmetry averaging over m_l ensures rotational invariance
(Reed 1985, Section B).

### Overlap matrix

Recovered from MO coefficients: `S = inv(C @ C.T)` — valid because MO files
contain all n_ao MOs, making C square and non-singular. Gaussian `.fchk` also
provides S directly as a cross-check.

**Do NOT use an identity overlap** — NAO occupancies become meaningless.

### NMB / CORE identification

Element-specific dictionaries (NOT an occupancy threshold):

- NMB — H: {s:1}, C/N/O/F: {s:2, p:1}, Si/P/S/Cl: {s:3, p:2}, Fe: {s:4, p:2, d:1}
- CORE — H: {}, C/N/O/F: {s:1}, Si: {s:2, p:1}, Fe: {s:3, p:2}

---

## AO ordering per reader

Selecting a component by position requires the reader's own m_l order. Getting
this wrong permutes component *labels* while leaving the shell *total* correct,
so it is invisible in any shell-summed quantity and wrong in every per-component
one.

| Reader | p-shell m_l | d-shell m_l |
|--------|-------------|-------------|
| Gaussian `.fchk` | +1, -1, 0 | 0, +1, -1, +2, -2 |
| ORCA / Molden | +1, -1, 0 | 0, +1, -1, +2, -2 |
| Turbomole | +1, -1, 0 | 0, +1, -1, **-2, +2** |

**pz (m=0) is at index 2 of the p-shell, NOT index 1.** Selecting index 1 gives
py and silently produces wrong G_rs. Handled by `TURBO_M_ORDER`.

> **d ordering corrected 2026-08-05.** The Gaussian and Turbomole readers
> previously assumed `-2,-1,0,+1,+2` and `-2,+1,-1,+2,0` respectively; both were
> wrong and are fixed above, verified against NBO7 Fe 3d occupancies for
> ferrocene and porphyrinFe2. Shell sums were unaffected (siroheme QM/MM sums
> identical to 1e-14); the plane decomposition and the axis-projected σ/π/δ were
> not. Per-component results produced before that date should be regenerated.
> `compute_nao_from_turbomole.py` carries **two** `TURBO_M_ORDER` tables — in
> `build_ao_basis_def2svp` and `build_ao_basis_turbomole`; the second is the live
> path and both were corrected.

---

## def2-SVP AO counts (per atom)

| Element range | Basis | n_AO |
|---------------|-------|------|
| H, He | [2s1p] | 5 |
| Li, Be | [3s2p] | 9 |
| B-Ne | [3s2p1d] | 14 |
| Na | [4s2p1d] | 15 |
| Mg-Ar | [4s3p1d] | 18 |
| K, Ca | [5s3p2d] | 24 |
| Sc-Zn (3d TM) | [5s3p2d1f] | 31 |
| Ga-Kr | [5s4p3d] | 32 |

---

## Accuracy vs NBO7

After the full 10-step pipeline (including Step 5, April 2026):

| Plane | Mean deviation | Max deviation |
|-------|---------------|---------------|
| XY (pz) | 0.14% | 0.29% |
| YZ (px) | 0.38% | 0.95% |
| XZ (py) | 0.41% | 1.46% |

Over 19 PAH molecules: Spearman rho > 0.999, systematic ratio ~0.993. The
residual is attributed to NBO7's proprietary RPNAO step and is irreducible
without NBO7 source. It is systematic and topology-preserving, so the pair
ranking — and therefore every scientific conclusion drawn from it — is unchanged.

## RPNAO (proprietary, not implemented)

NBO7 manual B.2.7: "Revises PAO to PNAO transformation by post-multiplying by
T_Ryd and T_red." Accounts for the ~0.4% residual. Multiple replication attempts
(iterative, damped, direct matching) all diverge or worsen the result.

---

## Coordinate frame warning

NAO **populations** are rotationally invariant (Reed 1985, Eqs. A19-A29).
Per-orbital-type G_rs (G_px, G_py, G_pz) are **not** — they depend on which
Cartesian directions the labels map to.

Gaussian uses Standard Orientation (principal axes); ORCA and Turbomole use
input coordinates. For planar molecules (the PAH benchmark) pz is perpendicular
to the molecular plane regardless of in-plane rotation, so the dominant
π-transport is frame-independent. For 3D non-planar molecules (the amino acids)
cross-framework per-plane comparison requires the same coordinate frame —
enforce it with `nosymm` in Gaussian.

Within-framework comparison is always valid (< 0.35%).

For an orientation-free quantity use the axis-projected σ/π/δ decomposition
(`hermes_grs_from_checkpoint.py --decompose axis`), which is a genuine invariant
and satisfies G_σ + G_π + G_δ = G_total(spd). Note that SHELL_SUM is **not** an
alternative: taking absolute values per component before summing makes it
phase-robust but destroys rotation invariance.

---

## Usage

Called automatically by the G_rs drivers when the HERMES NAO coefficient source
is selected, and directly by the Stage-1 checkpoint writers:

```bash
# Stage 1 — NAO checkpoint (framework-specific, run once)
python hermes_nao_save_gaussian.py  benzene.fchk
python hermes_nao_save_orca.py      benzene.molden.input
python hermes_nao_save_turbomole.py                      # reads coord/control/mos

# Stage 2 — G_rs from the checkpoint (framework-agnostic, run many times)
python hermes_grs_from_checkpoint.py -c hermes_nao_checkpoint.npz \
    --window 0:HOMO --planes XY YZ XZ --family p --threshold 0.001
```

## Key files

Paths are given relative to the repository root.

```
ergasterion/organon/compute_nao_from_turbomole.py  -- canonical NAO (10-step pipeline)
ergasterion/organon/compute_nao_from_fchk.py       -- Gaussian .fchk parser
ergasterion/organon/compute_nao_from_orca.py       -- ORCA Molden parser
ergasterion/organon/compute_nao_from_molcas.py     -- Molcas Dyson-orbital reader
ergasterion/organon/hermes_grs_from_checkpoint.py  -- Stage-2 G_rs engine
ergasterion/organon/compute_greens_function_*.py   -- one-shot framework drivers
```

## Further reading

- `NAO_IMPLEMENTATION_TECHNICAL.md` — full derivation with Reed 1985 equations
- `Manual.md` — theory, CLI, known issues and pitfalls
- `Manual.md`, section 12 — known issues and design decisions
