#!/usr/bin/env python3
"""
Compute Natural Atomic Orbitals (NAOs) from a Gaussian formatted checkpoint (.fchk) file.

Implements the same pre-NAO algorithm as compute_nao_from_turbomole.py:
  - Löwdin-orthogonalise the AO basis
  - Diagonalise the density matrix block-by-block in (atom, l, m_l) shells
  - Phase-normalise eigenvectors (largest coefficient positive)
  - Sort by occupancy (descending: core/valence first, Rydberg last)

The overlap matrix is derived from MO orthonormality: S = inv(C @ C.T), valid
because the fchk always contains all n_ao MOs (square coefficient matrix).

Usage (standalone check):
    python compute_nao_from_fchk.py benzene_HermesNAO.fchk
"""

import re
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Import core NAO computation routines from Turbomole module
from compute_nao_from_turbomole import (
    AOBasisFunction,
    compute_nao_from_density,
    transform_mos_to_nao_basis,
)


# ── Gaussian m_l ordering within each shell type ──────────────────────────────
# Positive types: Cartesian.  Negative types: Spherical.
# P Cartesian (type 1): px, py, pz → m = +1, −1, 0  (same as Turbomole)
# D spherical (type −2): d0, d+1, d−1, d+2, d−2   (Gaussian writes m in the order
#   0, +1, −1, +2, −2 — the same convention Molden/ORCA use, NOT sequential −2..+2.
#   Verified against NBO7 Fe 3d occupancies for ferrocene; the sequential order
#   permutes the d labels while leaving the shell total correct.)
# F spherical (type −3): f0, f+1, f−1, f+2, f−2, f+3, f−3
GAUSS_M_ORDER = {
    0:   [0],                                        # S  (1 fn)
    1:   [+1, -1, 0],                                # P  (3 fn)  px py pz
   -1:   None,                                       # SP: handled specially
   -2:   [ 0, +1, -1, +2, -2],                       # D spherical (5 fn)
   -3:   [ 0, +1, -1, +2, -2, +3, -3],               # F spherical (7 fn)
    2:   None,                                       # D Cartesian (6 fn) — not in PAH def2-SVP
    3:   None,                                       # F Cartesian (10 fn) — not used
}

# Atomic number → element symbol (covers main-group + 3d TMs used in benchmark)
ATOMIC_NUM_TO_SYMBOL = {
    1: 'H',  2: 'He',
    3: 'Li', 4: 'Be', 5: 'B',  6: 'C',  7: 'N',  8: 'O',  9: 'F', 10: 'Ne',
    11: 'Na', 12: 'Mg', 13: 'Al', 14: 'Si', 15: 'P',  16: 'S', 17: 'Cl', 18: 'Ar',
    19: 'K',  20: 'Ca',
    21: 'Sc', 22: 'Ti', 23: 'V',  24: 'Cr', 25: 'Mn',
    26: 'Fe', 27: 'Co', 28: 'Ni', 29: 'Cu', 30: 'Zn',
    31: 'Ga', 32: 'Ge', 33: 'As', 34: 'Se', 35: 'Br', 36: 'Kr',
    37: 'Rb', 38: 'Sr',
    39: 'Y',  40: 'Zr', 41: 'Nb', 42: 'Mo', 43: 'Tc',
    44: 'Ru', 45: 'Rh', 46: 'Pd', 47: 'Ag', 48: 'Cd',
    49: 'In', 50: 'Sn', 51: 'Sb', 52: 'Te', 53: 'I',  54: 'Xe',
    55: 'Cs', 56: 'Ba',
    72: 'Hf', 73: 'Ta', 74: 'W',  75: 'Re', 76: 'Os',
    77: 'Ir', 78: 'Pt', 79: 'Au', 80: 'Hg',
}


def parse_ecp_from_fchk(fchk_data: Dict) -> Dict[str, int]:
    """
    Detect ECP core electrons from parsed .fchk data.

    Uses ECP-RNFroz (frozen core electrons per atom) or ECP-LMax (>0 means
    ECP present). Returns {element: ncore} for unique elements with ECPs.
    """
    atomic_numbers = fchk_data.get('Atomic numbers')
    if atomic_numbers is None:
        return {}

    rnfroz = fchk_data.get('ECP-RNFroz')
    lmax = fchk_data.get('ECP-LMax')

    if rnfroz is None and lmax is None:
        return {}

    result: Dict[str, int] = {}
    for i, z in enumerate(atomic_numbers):
        z = int(z)
        elem = ATOMIC_NUM_TO_SYMBOL.get(z, f'Z{z}')

        ncore = 0
        if rnfroz is not None and i < len(rnfroz):
            ncore = int(round(float(rnfroz[i])))
        elif lmax is not None and i < len(lmax) and int(lmax[i]) >= 0:
            pass

        if ncore > 0 and elem not in result:
            result[elem] = ncore

    return result


def parse_fchk(fchk_file: str) -> Dict:
    """
    Parse a Gaussian formatted checkpoint (.fchk) file.

    Returns a dict with keys matching fchk section labels.
    Scalar int/float values are stored as Python scalars.
    Array sections are stored as np.ndarray.

    Important keys for NAO:
      "Number of alpha electrons"     → int
      "Atomic numbers"                → int array (n_atoms,)
      "Shell types"                   → int array (n_shells,)
      "Shell to atom map"             → int array (n_shells,)  1-based
      "Current cartesian coordinates" → float array (3*n_atoms,)  bohr
      "Alpha Orbital Energies"        → float array (n_mo,)
      "Alpha MO coefficients"         → float array (n_mo * n_ao,)
    """
    data = {}
    with open(fchk_file, 'r') as f:
        lines = f.readlines()

    # Lines 0-1 are title and method/basis header — skip
    i = 2
    while i < len(lines):
        line = lines[i]
        # Gaussian fchk section headers: label (columns 1–40), type at column 44, rest at 45+
        # Continuation lines are all-numeric (floats / ints).
        # Detect header: first non-space char is alphabetic.
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # Is this a section header?
        if not stripped[0].isalpha() and stripped[0] != '$':
            i += 1
            continue

        if len(line) < 44:
            i += 1
            continue

        label = line[:40].strip()
        type_char = line[43].strip().upper()
        if type_char not in ('I', 'R', 'C', 'L'):
            i += 1
            continue

        rest = line[44:].strip()

        # Array section?
        n_match = re.search(r'N=\s*(\d+)', rest)
        if n_match:
            count = int(n_match.group(1))
            values = []
            i += 1
            while len(values) < count and i < len(lines):
                val_line = lines[i]
                # Stop if next section header
                if (val_line.strip() and val_line.strip()[0].isalpha()
                        and len(val_line) >= 44 and val_line[43].strip().upper() in ('I', 'R', 'C', 'L')):
                    break
                for tok in val_line.split():
                    try:
                        values.append(int(tok) if type_char == 'I' else float(tok))
                    except ValueError:
                        pass
                    if len(values) >= count:
                        break
                i += 1
            data[label] = np.array(values, dtype=(int if type_char == 'I' else float))
        else:
            # Scalar
            try:
                if type_char == 'I':
                    data[label] = int(rest)
                elif type_char == 'R':
                    data[label] = float(rest)
                else:
                    data[label] = rest
            except ValueError:
                pass
            i += 1

    return data


def build_ao_basis_gaussian(
    atomic_numbers: np.ndarray,
    shell_types: np.ndarray,
    shell_to_atom: np.ndarray,
) -> List[AOBasisFunction]:
    """
    Build a list of AOBasisFunction objects from Gaussian fchk shell information.

    Gaussian shell type codes:
       0  = S          (1 fn)
       1  = P          (3 fn, Cartesian, order px py pz → m=+1,−1,0)
      −1  = SP         (4 fn: 1 S + 3 P, combined shell)
      −2  = D spherical (5 fn)
      −3  = F spherical (7 fn)
       2  = D Cartesian (6 fn) — not used in PAH def2-SVP
       3  = F Cartesian (10 fn) — not used

    Args:
        atomic_numbers: Atomic number for each atom (1-indexed array from fchk).
        shell_types:    Shell type code for each shell.
        shell_to_atom:  Atom index (1-based) for each shell.

    Returns:
        List of AOBasisFunction, one entry per AO, in fchk ordering.
    """
    ao_list = []

    for sh_type, atom_1idx in zip(shell_types.astype(int), shell_to_atom.astype(int)):
        atom_idx = atom_1idx - 1  # → 0-based
        element = ATOMIC_NUM_TO_SYMBOL.get(int(atomic_numbers[atom_idx]))
        if element is None:
            raise ValueError(
                f"Atomic number {atomic_numbers[atom_idx]} not in ATOMIC_NUM_TO_SYMBOL. "
                "Add it to compute_nao_from_fchk.py."
            )

        if sh_type == 0:                         # S
            ao_list.append(AOBasisFunction(atom_idx, element, 0, 0, 0))

        elif sh_type == 1:                       # P (px, py, pz → m=+1,−1,0)
            for m in GAUSS_M_ORDER[1]:
                ao_list.append(AOBasisFunction(atom_idx, element, 1, m, 0))

        elif sh_type == -1:                      # SP: one S then three P
            ao_list.append(AOBasisFunction(atom_idx, element, 0, 0, 0))
            for m in GAUSS_M_ORDER[1]:
                ao_list.append(AOBasisFunction(atom_idx, element, 1, m, 0))

        elif sh_type == -2:                      # D spherical (5D)
            for m in GAUSS_M_ORDER[-2]:
                ao_list.append(AOBasisFunction(atom_idx, element, 2, m, 0))

        elif sh_type == -3:                      # F spherical (7F)
            for m in GAUSS_M_ORDER[-3]:
                ao_list.append(AOBasisFunction(atom_idx, element, 3, m, 0))

        elif sh_type == 2:                       # D Cartesian (6 fns) — not expected
            raise ValueError(
                "Cartesian D shell (type 2, 6 fns) found. "
                "Re-run Gaussian with '5D 7F' in the route to use spherical harmonics."
            )

        elif sh_type == 3:                       # F Cartesian — not expected
            raise ValueError(
                "Cartesian F shell (type 3, 10 fns) found. "
                "Re-run Gaussian with '5D 7F' in the route to use spherical harmonics."
            )

        else:
            raise ValueError(f"Unknown Gaussian shell type {sh_type} — not implemented.")

    return ao_list


def _unpack_lower_triangle(packed: np.ndarray, n: int) -> np.ndarray:
    """Expand a Gaussian fchk packed lower-triangular matrix to a full symmetric one.

    fchk stores symmetric matrices as P(1,1), P(2,1), P(2,2), P(3,1), ... i.e. row-major
    over the lower triangle, n(n+1)/2 elements.
    """
    expected = n * (n + 1) // 2
    if len(packed) != expected:
        raise ValueError(f"packed length {len(packed)} != n(n+1)/2 = {expected} for n={n}")
    M = np.zeros((n, n))
    idx = 0
    for i in range(n):
        for j in range(i + 1):
            M[i, j] = M[j, i] = packed[idx]
            idx += 1
    return M


def _density_from_fchk_block(data: Dict, key: str, n_ao: int, n_elec: int,
                             S: np.ndarray, per_spin: bool = True) -> np.ndarray:
    """Read a packed density block from the fchk.

    Gaussian always stores TOTAL (alpha+beta) densities, so tr(S P_total) = n_electrons.
    The two callers of this function work in different conventions and BOTH are correct
    for their own path, so the convention is explicit rather than assumed:

      per_spin=True  (restricted path)  -- the rest of that function works per spin with
                     tr(S P) = n_occ, so the block is halved. Valid only for a
                     closed-shell reference, where alpha and beta densities are equal.
      per_spin=False (unrestricted path) -- that function builds P_total = P_a + P_b and
                     works with tr(S P_total) = n_alpha + n_beta, so the block is used
                     as stored.

    `n_elec` is the expected electron count for the reported trace: n_occ (per spin) or
    n_alpha + n_beta (total).
    """
    P_total = _unpack_lower_triangle(np.asarray(data[key], dtype=float), n_ao)
    tr_total = float(np.trace(S @ P_total))
    P = P_total / 2.0 if per_spin else P_total
    conv = "per-spin" if per_spin else "total"
    print(f"   read '{key}': tr(S P_total) = {tr_total:.4f} "
          f"-> {conv} tr(S P) = {float(np.trace(S @ P)):.4f}  (expected {n_elec})")
    return P


def compute_nao_from_fchk(fchk_file: str, density: str = "scf") -> Dict:
    """
    Compute Natural Atomic Orbitals from a Gaussian formatted checkpoint file.

    Imports compute_nao_from_density and transform_mos_to_nao_basis from
    compute_nao_from_turbomole (the canonical NAO implementation).

    Steps:
      1. Parse fchk → MO coefficients, orbital energies, overlap, atom info
      2. Recover overlap S = inv(C_ao @ C_ao.T)  (MO orthonormality)
      3. Build density matrix P = C_occ @ C_occ.T
      4. Build AO basis list from fchk shell data
      5. Compute pre-NAOs: diagonalise (atom, l, m) blocks of P in Löwdin basis
      6. Transform MO coefficients to NAO basis

    Args:
        fchk_file: Path to Gaussian formatted checkpoint file.
        density:   Which density to build the NAOs from.
                   "scf" (default) -- rebuild P from the occupied MO coefficients, the
                        historical behaviour; reproduces every published number.
                   "ci"  -- read the 'Total CI Density' block, which Gaussian writes only
                        when the input requests density=current. For a TD(root=N)
                        calculation that block is the RELAXED EXCITED-STATE density, so
                        the resulting NAOs are state-specific. Without density=current the
                        block is absent and every root gives identical NAOs -- which is why
                        the rooted (Phase II) benchmark was not state-specific.
                   "auto" -- use "ci" when the block is present, otherwise "scf".

    Returns:
        dict with keys:
          "C_nao"           : MO coefficients in NAO basis  (n_nao × n_mo)
          "energies"        : Orbital energies (n_mo,)  [Hartree]
          "n_occ"           : Number of occupied orbitals (= n_alpha electrons)
          "ao_list"         : List of AOBasisFunction objects (length n_ao)
          "atoms"           : Atomic number array (n_atoms,)
          "coords_ang"      : Atom coordinates in Angstrom  (n_atoms × 3)
          "nao_occupancies" : NAO occupancies (n_ao,)
    """
    print(f"\n{'='*60}")
    print("HERMES NAO FROM GAUSSIAN .fchk")
    print(f"{'='*60}")
    print(f"  File: {fchk_file}")

    # ── 1. Parse fchk ──────────────────────────────────────────────────────────
    print("\n1. Parsing fchk...")
    data = parse_fchk(fchk_file)

    n_occ = int(data["Number of alpha electrons"])
    atomic_numbers = data["Atomic numbers"].astype(int)
    n_atoms = len(atomic_numbers)

    coords_bohr = data["Current cartesian coordinates"]
    coords_ang = coords_bohr.reshape(n_atoms, 3) * 0.529177249

    energies = data["Alpha Orbital Energies"]
    n_mo = len(energies)

    mo_flat = data["Alpha MO coefficients"]
    n_ao = len(mo_flat) // n_mo

    print(f"   n_atoms  = {n_atoms}")
    print(f"   n_ao     = {n_ao}")
    print(f"   n_mo     = {n_mo}")
    print(f"   n_occ    = {n_occ}")

    if n_ao != n_mo:
        raise ValueError(
            f"n_ao ({n_ao}) ≠ n_mo ({n_mo}). "
            "Need a square MO coefficient matrix to recover S = inv(C @ C.T)."
        )

    # ── 2. MO coefficient matrix: shape (n_ao, n_mo) ──────────────────────────
    # fchk stores MOs row-major: MO0_coeff0, MO0_coeff1, ..., MO1_coeff0, ...
    # Reshape to (n_mo, n_ao) then transpose → (n_ao, n_mo)
    C_ao = mo_flat.reshape(n_mo, n_ao).T
    print(f"   C_ao shape: {C_ao.shape}")

    # ── 3. Recover overlap from MO orthonormality: S = inv(C @ C.T) ───────────
    print("\n2. Recovering overlap matrix S = inv(C @ C.T)...")
    S = np.linalg.inv(C_ao @ C_ao.T)
    print(f"   S diagonal range: {S.diagonal().min():.4f} – {S.diagonal().max():.4f}")
    # Sanity check: S should be positive definite
    s_eigvals = np.linalg.eigvalsh(S)
    if s_eigvals.min() < -1e-6:
        print(f"   WARNING: S has negative eigenvalue {s_eigvals.min():.2e} — basis may be near-singular")

    # ── 4. Build density matrix ────────────────────────────────────────────────
    CI_KEY = "Total CI Density"
    mode = density.lower()
    if mode not in ("scf", "ci", "auto"):
        raise ValueError(f"density must be 'scf', 'ci' or 'auto', got {density!r}")
    if mode == "auto":
        mode = "ci" if CI_KEY in data else "scf"
    if mode == "ci" and CI_KEY not in data:
        raise ValueError(
            f"density='ci' requested but '{CI_KEY}' is absent from {fchk_file}. "
            "Gaussian writes it only when the route line contains density=current; "
            "without that keyword TD(root=N) leaves the ground-state density in place.")

    print(f"\n3. Density matrix ({'excited-state relaxed, from ' + CI_KEY if mode == 'ci' else 'ground state, from occupied MOs'})")
    if mode == "ci":
        P = _density_from_fchk_block(data, CI_KEY, n_ao, n_occ, S, per_spin=True)
    else:
        C_occ = C_ao[:, :n_occ]
        P = C_occ @ C_occ.T
        print(f"   built from {n_occ} occupied MOs")
    print(f"   tr(S P) = {np.trace(S @ P):.4f}  (should be {n_occ})")

    # ── 5. Build AO basis list from fchk shell data ────────────────────────────
    print("\n4. Building AO basis list from shell data...")
    shell_types = data["Shell types"].astype(int)
    shell_to_atom = data["Shell to atom map"].astype(int)
    ao_list = build_ao_basis_gaussian(atomic_numbers, shell_types, shell_to_atom)

    if len(ao_list) != n_ao:
        raise ValueError(
            f"AO count mismatch: built {len(ao_list)} from shell data, "
            f"expected {n_ao} from MO coefficient matrix."
        )
    print(f"   AO basis list: {len(ao_list)} functions")

    # ── 6. Compute NAOs (calls Turbomole module) ───────────────────────────────
    print(f"\n5. Computing NAOs (block-diagonalising density matrix)...")
    nao_coeffs_ao, nao_occupancies = compute_nao_from_density(P, S, ao_list)
    print(f"   NAO total occupation: {nao_occupancies.sum():.4f}  (should be ~{n_occ})")

    # ── 7. Transform MO coefficients to NAO basis ──────────────────────────────
    print("\n6. Transforming MO coefficients to NAO basis...")
    C_nao = transform_mos_to_nao_basis(C_ao, nao_coeffs_ao, S)
    print(f"   C_nao shape: {C_nao.shape}  (n_nao × n_mo)")

    print(f"\n{'='*60}")
    print("NAO COMPUTATION COMPLETE")
    print(f"{'='*60}\n")

    return {
        "C_nao":           C_nao,
        "energies":        energies,
        "n_occ":           n_occ,
        "ao_list":         ao_list,
        "atoms":           atomic_numbers,
        "coords_ang":      coords_ang,
        "nao_occupancies": nao_occupancies,
        "nao_coeffs_ao":   nao_coeffs_ao,
        "overlap":         S,
    }


def compute_nao_from_fchk_uhf(fchk_file: str, density: str = "scf",
                              nao_basis: str = "shared") -> Dict:
    """
    Compute NAOs from an unrestricted (UHF/UKS) Gaussian .fchk file.

    NAOs are computed from the TOTAL density (alpha + beta), then both
    alpha and beta MO coefficients are transformed to this common NAO basis.

    Args:
        fchk_file: Path to Gaussian formatted checkpoint file.
        density:   "scf" (default) builds the total density from the occupied alpha and
                   beta MOs, the historical behaviour. "ci" reads the 'Total CI Density'
                   block, which Gaussian writes only when the route line requests
                   density=current; for a TD(root=N) job that is the relaxed
                   excited-state density, making the NAO basis state-specific. "auto"
                   uses "ci" when the block is present.

                   Only the TOTAL density is needed: this function consumes P_total and
                   builds ONE NAO set shared by both spin channels, so the companion
                   'Spin CI Density' block (alpha-beta) is not required. It would only be
                   needed for separate per-spin NAO sets, which this function does not
                   build.

    Returns:
        dict with keys:
          "C_nao_alpha"       : Alpha MO coefficients in NAO basis (n_nao × n_mo)
          "C_nao_beta"        : Beta MO coefficients in NAO basis  (n_nao × n_mo)
          "energies_alpha"    : Alpha orbital energies (n_mo,)
          "energies_beta"     : Beta orbital energies  (n_mo,)
          "n_occ_alpha"       : Number of alpha occupied orbitals
          "n_occ_beta"        : Number of beta occupied orbitals
          "ao_list"           : List of AOBasisFunction objects
          "atoms"             : Atomic number array (n_atoms,)
          "coords_ang"        : Atom coordinates in Angstrom (n_atoms × 3)
          "nao_occupancies"   : NAO occupancies from total density (n_ao,)
    """
    print(f"\n{'='*60}")
    print("HERMES NAO FROM GAUSSIAN .fchk (UNRESTRICTED)")
    print(f"{'='*60}")
    print(f"  File: {fchk_file}")

    # ── 1. Parse fchk ────────────────────────────────────────────────────────
    print("\n1. Parsing fchk...")
    data = parse_fchk(fchk_file)

    n_occ_a = int(data["Number of alpha electrons"])
    n_occ_b = int(data["Number of beta electrons"])
    atomic_numbers = data["Atomic numbers"].astype(int)
    n_atoms = len(atomic_numbers)

    coords_bohr = data["Current cartesian coordinates"]
    coords_ang = coords_bohr.reshape(n_atoms, 3) * 0.529177249

    energies_a = data["Alpha Orbital Energies"]
    energies_b = data["Beta Orbital Energies"]
    n_mo = len(energies_a)

    mo_flat_a = data["Alpha MO coefficients"]
    mo_flat_b = data["Beta MO coefficients"]
    n_ao = len(mo_flat_a) // n_mo

    print(f"   n_atoms    = {n_atoms}")
    print(f"   n_ao       = {n_ao}")
    print(f"   n_mo       = {n_mo}")
    print(f"   n_occ_a    = {n_occ_a}")
    print(f"   n_occ_b    = {n_occ_b}")
    print(f"   unpaired   = {n_occ_a - n_occ_b}")

    if n_ao != n_mo:
        raise ValueError(
            f"n_ao ({n_ao}) != n_mo ({n_mo}). "
            "Need a square MO coefficient matrix to recover S."
        )

    # ── 2. MO coefficient matrices ──────────────────────────────────────────
    C_ao_a = mo_flat_a.reshape(n_mo, n_ao).T  # (n_ao, n_mo)
    C_ao_b = mo_flat_b.reshape(n_mo, n_ao).T
    print(f"   C_ao_alpha shape: {C_ao_a.shape}")
    print(f"   C_ao_beta  shape: {C_ao_b.shape}")

    # ── 3. Recover overlap from alpha MOs ────────────────────────────────────
    print("\n2. Recovering overlap matrix S = inv(C_alpha @ C_alpha.T)...")
    S = np.linalg.inv(C_ao_a @ C_ao_a.T)
    print(f"   S diagonal range: {S.diagonal().min():.4f} - {S.diagonal().max():.4f}")

    # ── 4. Build TOTAL density matrix ────────────────────────────────────────
    CI_KEY = "Total CI Density"
    mode = density.lower()
    if mode not in ("scf", "ci", "auto"):
        raise ValueError(f"density must be 'scf', 'ci' or 'auto', got {density!r}")
    if mode == "auto":
        mode = "ci" if CI_KEY in data else "scf"
    if mode == "ci" and CI_KEY not in data:
        raise ValueError(
            f"density='ci' requested but '{CI_KEY}' is absent from {fchk_file}. "
            "Gaussian writes it only when the route line contains density=current; "
            "without that keyword TD(root=N) leaves the ground-state density in place.")

    n_elec = n_occ_a + n_occ_b
    if mode == "ci":
        print(f"\n3. Total density matrix (excited-state relaxed, from {CI_KEY})")
        P_total = _density_from_fchk_block(data, CI_KEY, n_ao, n_elec, S, per_spin=False)
    else:
        P_a = C_ao_a[:, :n_occ_a] @ C_ao_a[:, :n_occ_a].T
        P_b = C_ao_b[:, :n_occ_b] @ C_ao_b[:, :n_occ_b].T
        P_total = P_a + P_b
        print(f"\n3. Total density matrix from {n_occ_a} alpha + {n_occ_b} beta occupied MOs")
    print(f"   tr(S P_total) = {np.trace(S @ P_total):.4f}  (should be {n_elec})")

    # ── 5. Build AO basis list ───────────────────────────────────────────────
    print("\n4. Building AO basis list from shell data...")
    shell_types = data["Shell types"].astype(int)
    shell_to_atom = data["Shell to atom map"].astype(int)
    ao_list = build_ao_basis_gaussian(atomic_numbers, shell_types, shell_to_atom)

    if len(ao_list) != n_ao:
        raise ValueError(
            f"AO count mismatch: built {len(ao_list)} from shell data, "
            f"expected {n_ao} from MO coefficient matrix."
        )
    print(f"   AO basis list: {len(ao_list)} functions")

    # ── 6. Compute NAOs ──────────────────────────────────────────────────────
    if nao_basis not in ("shared", "per_spin"):
        raise ValueError(f"nao_basis must be 'shared' or 'per_spin', got {nao_basis!r}")
    if nao_basis == "shared":
        print(f"\n5. Computing NAOs from TOTAL density (shared basis)...")
        nao_coeffs_ao, nao_occupancies, nao_tiers = compute_nao_from_density(
            P_total, S, ao_list, return_tiers=True)
        nao_occ_a = nao_occ_b = nao_occupancies
        nao_c_a = nao_c_b = nao_coeffs_ao
        nao_tier_a = nao_tier_b = nao_tiers
        print(f"   NAO total occupation: {nao_occupancies.sum():.4f}  (should be ~{n_elec})")
    else:
        if mode == "ci":
            raise ValueError("nao_basis='per_spin' needs separate spin densities, "
                             "which the CI-density path does not provide.")
        print(f"\n5. Computing NAOs per spin (SEPARATE bases)...")
        nao_c_a, nao_occ_a, nao_tier_a = compute_nao_from_density(P_a, S, ao_list, return_tiers=True)
        nao_c_b, nao_occ_b, nao_tier_b = compute_nao_from_density(P_b, S, ao_list, return_tiers=True)
        nao_coeffs_ao, nao_occupancies = nao_c_a, nao_occ_a
        print(f"   alpha occupation {nao_occ_a.sum():.4f} (~{n_occ_a}), "
              f"beta {nao_occ_b.sum():.4f} (~{n_occ_b})")
        print("   NOTE: alpha and beta are in DIFFERENT bases; a cross-spin "
              "comparison of G_rs is not basis-controlled.")

    # ── 7. Transform BOTH alpha and beta MOs to NAO basis ────────────────────
    print("\n6. Transforming alpha MO coefficients to NAO basis...")
    C_nao_a = transform_mos_to_nao_basis(C_ao_a, nao_c_a, S)
    print(f"   C_nao_alpha shape: {C_nao_a.shape}")

    print("   Transforming beta MO coefficients to NAO basis...")
    C_nao_b = transform_mos_to_nao_basis(C_ao_b, nao_c_b, S)
    print(f"   C_nao_beta  shape: {C_nao_b.shape}")

    print(f"\n{'='*60}")
    print("NAO COMPUTATION COMPLETE (UNRESTRICTED)")
    print(f"{'='*60}\n")

    return {
        "C_nao_alpha":     C_nao_a,
        "C_nao_beta":      C_nao_b,
        "energies_alpha":  energies_a,
        "energies_beta":   energies_b,
        "n_occ_alpha":     n_occ_a,
        "n_occ_beta":      n_occ_b,
        "ao_list":         ao_list,
        "atoms":           atomic_numbers,
        "coords_ang":      coords_ang,
        "nao_occupancies": nao_occupancies,
        "nao_occupancies_alpha": nao_occ_a,
        "nao_occupancies_beta":  nao_occ_b,
        "nao_tiers_alpha": nao_tier_a,
        "nao_tiers_beta":  nao_tier_b,
        "nao_basis":       nao_basis,
        "nao_coeffs_ao":   nao_coeffs_ao,
        "overlap":         S,
    }


def is_fchk_unrestricted(fchk_file: str) -> bool:
    """Check if a .fchk file contains beta MO coefficients (unrestricted)."""
    with open(fchk_file, 'r') as f:
        for line in f:
            if line.startswith("Beta MO coefficients"):
                return True
    return False


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python compute_nao_from_fchk.py <file.fchk>")
        sys.exit(1)

    fchk = sys.argv[1]
    if is_fchk_unrestricted(fchk):
        result = compute_nao_from_fchk_uhf(fchk)
        print(f"C_nao_alpha shape: {result['C_nao_alpha'].shape}")
        print(f"C_nao_beta  shape: {result['C_nao_beta'].shape}")
        print(f"n_occ_alpha: {result['n_occ_alpha']}")
        print(f"n_occ_beta:  {result['n_occ_beta']}")
    else:
        result = compute_nao_from_fchk(fchk)
        print(f"C_nao shape: {result['C_nao'].shape}")
        print(f"n_occ: {result['n_occ']}")
    print(f"n_atoms: {len(result['atoms'])}")
