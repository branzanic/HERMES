#!/usr/bin/env python3
"""
HERMES G_rs from Checkpoint — Stage 2 of the two-stage HERMES pipeline.

Loads a pre-computed NAO checkpoint (from hermes_nao_save.py) and computes G_rs
for any MO window, plane, orbital family, and threshold — without re-reading
the multi-GB MO files or recomputing NAOs.

Usage:
    # Interactive (prompts for all settings):
    python hermes_grs_from_checkpoint.py

    # Non-interactive with full control:
    python hermes_grs_from_checkpoint.py \\
        --checkpoint hermes_nao_checkpoint.npz \\
        --window HOMO-10:LUMO+10 \\
        --planes XY YZ XZ \\
        --family pd \\
        --spin both \\
        --threshold 0.01 \\
        --output-prefix turbo_turbo

    # Occupation-aware mode (skip non-aufbau empty MOs):
    python hermes_grs_from_checkpoint.py --occupation-aware

A. M. V. Branzanic — 2026
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

# HERMES imports
_hermes_dir = Path(__file__).resolve().parent
if str(_hermes_dir) not in sys.path:
    sys.path.insert(0, str(_hermes_dir))

from compute_nao_from_turbomole import AOBasisFunction

# Plane-to-orbital mapping (same as compute_greens_function_turbomole.py)
PLANE_ORBITAL_MAP = {
    'XY': {'s': ['s'], 'p': ['pz'], 'd': ['dxz', 'dyz', 'dz2']},
    'YZ': {'s': ['s'], 'p': ['px'], 'd': ['dxy', 'dxz', 'dx2y2']},
    'XZ': {'s': ['s'], 'p': ['py'], 'd': ['dxy', 'dyz', 'dx2y2']},
    'SHELL_SUM': {'s': ['s'], 'p': ['px', 'py', 'pz'], 'd': ['dxy', 'dxz', 'dyz', 'dx2y2', 'dz2']},
}
# SHELL_SUM is Sum_type |G_rs| -- the absolute value is taken per angular component
# BEFORE summing. That makes it robust to NAO sign/phase conventions, which is
# why it serves as a cross-framework checksum, and it simultaneously destroys
# rotation invariance: |x|+|y|+|z| is an L1 norm, not a trace. Validation
# quantity only. See seeds/seed_05_known_issues.md.
SHELL_SUM_WARNING = (
    "\n  !!  SHELL_SUM selected: this is \u03a3_type |G_rs|, a phase-robust VALIDATION CHECKSUM.\n"
    "      It is NOT rotation-invariant (|x|+|y|+|z| is an L1 norm, not a trace)\n"
    "      and must NOT be used as physical coupling data. For an orientation-free\n"
    "      measure use the axis-projected \u03c3/\u03c0/\u03b4 mode:\n"
    "          hermes_grs_from_checkpoint.py --decompose axis\n"
)

HA_TO_EV = 27.211386

CHANNEL_LABELS = {'s': 'σ(s)', 'p': 'π(p)', 'd': 'δ(d)'}


def parse_qpenergies(filepath: str) -> np.ndarray:
    """Parse Turbomole qpenergies.dat → array of QP energies in Hartree.

    The file has columns: eps(eV)  QP-eps(eV)  Sigma_c  Sigma_x  Vxc
    We extract column 2 (QP-eps) and convert eV → Hartree.
    Assumes C1 symmetry (orbitals labeled '1a', '2a', ...).
    """
    qp_energies = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('$'):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            label = parts[0]
            idx_match = re.match(r"(\d+)", label)
            if not idx_match:
                continue
            orb_idx = int(idx_match.group(1)) - 1  # 0-based
            qp_ev = float(parts[2])  # QP-eps in eV
            qp_energies[orb_idx] = qp_ev / HA_TO_EV  # convert to Hartree

    n_orb = max(qp_energies.keys()) + 1
    result = np.zeros(n_orb)
    for idx, energy in qp_energies.items():
        result[idx] = energy
    return result


def perp_basis(e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build orthonormal perpendicular basis {u1, u2} for bond-axis vector e."""
    tmp = np.array([1.0, 0.0, 0.0]) if abs(e[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = tmp - np.dot(tmp, e) * e
    u1 /= np.linalg.norm(u1)
    return u1, np.cross(e, u1)


def build_d_rotation_matrix(e: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """Build 5x5 Wigner D^2 rotation matrix for d-orbital axis projection.

    Transforms d-orbital coefficients from lab frame {x,y,z} to bond frame
    {u1, u2, e} where e is the bond axis (z'), u1 is perp-1 (x'), u2 is perp-2 (y').
    Derived from rank-2 symmetric traceless tensor transformation under rotation.

    Ordering: [dxy, dxz, dyz, dx2-y2, dz2] — matches HERMES convention.
    Bond-frame classification: dz2'->sigma(m=0), dxz'/dyz'->pi(|m|=1), dxy'/dx2y2'->delta(|m|=2).
    """
    R = np.array([u1, u2, e])
    D = np.empty((5, 5))
    s3 = np.sqrt(3.0)

    # Row 0: bond dxy (delta) — from x'y' = (u1.r)(u2.r)
    D[0, 0] = R[0, 0]*R[1, 1] + R[0, 1]*R[1, 0]
    D[0, 1] = R[0, 0]*R[1, 2] + R[0, 2]*R[1, 0]
    D[0, 2] = R[0, 1]*R[1, 2] + R[0, 2]*R[1, 1]
    D[0, 3] = R[0, 0]*R[1, 0] - R[0, 1]*R[1, 1]
    D[0, 4] = (-R[0, 0]*R[1, 0] - R[0, 1]*R[1, 1] + 2*R[0, 2]*R[1, 2]) / s3

    # Row 1: bond dxz (pi) — from x'z' = (u1.r)(e.r)
    D[1, 0] = R[0, 0]*R[2, 1] + R[0, 1]*R[2, 0]
    D[1, 1] = R[0, 0]*R[2, 2] + R[0, 2]*R[2, 0]
    D[1, 2] = R[0, 1]*R[2, 2] + R[0, 2]*R[2, 1]
    D[1, 3] = R[0, 0]*R[2, 0] - R[0, 1]*R[2, 1]
    D[1, 4] = (-R[0, 0]*R[2, 0] - R[0, 1]*R[2, 1] + 2*R[0, 2]*R[2, 2]) / s3

    # Row 2: bond dyz (pi) — from y'z' = (u2.r)(e.r)
    D[2, 0] = R[1, 0]*R[2, 1] + R[1, 1]*R[2, 0]
    D[2, 1] = R[1, 0]*R[2, 2] + R[1, 2]*R[2, 0]
    D[2, 2] = R[1, 1]*R[2, 2] + R[1, 2]*R[2, 1]
    D[2, 3] = R[1, 0]*R[2, 0] - R[1, 1]*R[2, 1]
    D[2, 4] = (-R[1, 0]*R[2, 0] - R[1, 1]*R[2, 1] + 2*R[1, 2]*R[2, 2]) / s3

    # Row 3: bond dx2-y2 (delta) — from (x'^2-y'^2)/2
    D[3, 0] = R[0, 0]*R[0, 1] - R[1, 0]*R[1, 1]
    D[3, 1] = R[0, 0]*R[0, 2] - R[1, 0]*R[1, 2]
    D[3, 2] = R[0, 1]*R[0, 2] - R[1, 1]*R[1, 2]
    D[3, 3] = (R[0, 0]**2 - R[1, 0]**2 - R[0, 1]**2 + R[1, 1]**2) / 2
    D[3, 4] = (-R[0, 0]**2 + R[1, 0]**2 - R[0, 1]**2 + R[1, 1]**2
               + 2*R[0, 2]**2 - 2*R[1, 2]**2) / (2*s3)

    # Row 4: bond dz2 (sigma) — from (2z'^2-x'^2-y'^2)/(2sqrt3)
    D[4, 0] = s3 * R[2, 0] * R[2, 1]
    D[4, 1] = s3 * R[2, 0] * R[2, 2]
    D[4, 2] = s3 * R[2, 1] * R[2, 2]
    D[4, 3] = s3 * (R[2, 0]**2 - R[2, 1]**2) / 2
    D[4, 4] = (3*R[2, 2]**2 - 1) / 2

    return D


@dataclass
class AtomData:
    number: int
    element: str
    x: float
    y: float
    z: float

    def distance_to(self, other: 'AtomData') -> float:
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2 + (self.z - other.z)**2)


def load_checkpoint(npz_path: str) -> Tuple[dict, dict]:
    """Load .npz arrays and .json metadata from checkpoint.

    Returns:
        (arrays_dict, metadata_dict)
    """
    npz_path = Path(npz_path)
    json_path = npz_path.with_suffix('.json')

    if not npz_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {npz_path}")
    if not json_path.exists():
        raise FileNotFoundError(f"Metadata not found: {json_path}")

    arrays = dict(np.load(npz_path))
    with open(json_path) as f:
        metadata = json.load(f)

    return arrays, metadata


def rebuild_ao_basis(ao_basis_json: List[dict]) -> List[AOBasisFunction]:
    """Reconstruct AOBasisFunction list from JSON metadata."""
    return [
        AOBasisFunction(
            atom_idx=d['atom_idx'],
            element=d['element'],
            angular_momentum=d['angular_momentum'],
            magnetic_quantum=d['magnetic_quantum'],
            contraction_idx=d['contraction_idx'],
        )
        for d in ao_basis_json
    ]


def organize_coefficients(
    mo_in_nao: np.ndarray,
    nao_occ: np.ndarray,
    ao_basis: List[AOBasisFunction],
    val_threshold: float = 0.1,
    nao_tiers: Optional[np.ndarray] = None,
    selection: str = "auto",
) -> Dict[int, Dict[str, List[float]]]:
    """Organize NAO-projected MO coefficients by atom and orbital type.

    selection:
      "tier"      -- admit an NAO iff the NAO construction classified it VALENCE
                     (tier 1). Requires nao_tiers. This is the documented
                     three-tier scheme and is the correct criterion.
      "occupancy" -- admit an NAO iff its occupancy exceeds val_threshold.
                     Legacy. This is NOT equivalent: it admits core functions
                     whose occupancy is high (Fe 2p and 3p sit near 2 e and pass
                     a 0.1 e cut, though the tiering calls them core) and it
                     rejects genuine valence functions whose occupancy happens to
                     fall below the cut. Because the cut is absolute while
                     occupancies scale with the density, an orbital near the
                     threshold changes status between the per-spin and shared
                     NAO basis conventions, which is not a physical difference.
      "auto"      -- "tier" when nao_tiers is supplied, else "occupancy" with a
                     warning. Checkpoints written before the tiers were stored
                     therefore keep their original behaviour.
    """
    """Organize NAO-projected MO coefficients by atom and orbital type.

    Same logic as organize_nao_coefficients_by_atom() but works from arrays.

    Returns:
        {atom_number(1-indexed): {orbital_type: [coeff_for_each_MO]}}
    """
    n_nao, n_mo = mo_in_nao.shape
    if selection not in ("auto", "tier", "occupancy"):
        raise ValueError(f"selection must be 'auto', 'tier' or 'occupancy', got {selection!r}")
    if selection == "tier" and nao_tiers is None:
        raise ValueError("selection='tier' requires nao_tiers; regenerate the checkpoint "
                         "with a reader that stores them.")
    _sel = selection
    if _sel == "auto":
        _sel = "tier" if nao_tiers is not None else "occupancy"
        if _sel == "occupancy":
            print("   [organize_coefficients] no NAO tiers in this checkpoint; falling back "
                  "to the legacy occupancy cut. Regenerate to use the three-tier scheme.")
    coeffs = {}

    for nao_idx, ao_func in enumerate(ao_basis):
        orb_type = ao_func.get_orbital_type()

        # Only s, p, and d orbitals
        if orb_type not in ('s', 'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2'):
            continue

        # Valence selection
        if _sel == "tier":
            if nao_tiers[nao_idx] != 1:      # 0 core, 1 valence, 2 Rydberg
                continue
        else:
            if nao_occ[nao_idx] < val_threshold:
                continue

        atom_num = ao_func.atom_idx + 1  # 1-indexed

        if atom_num not in coeffs:
            coeffs[atom_num] = {}
        if orb_type not in coeffs[atom_num]:
            coeffs[atom_num][orb_type] = np.zeros(n_mo)

        # Sum over multiple NAOs of same type on same atom
        coeffs[atom_num][orb_type] += mo_in_nao[nao_idx, :]

    # Convert numpy arrays to lists for compatibility with existing G_rs code
    for atom_num in coeffs:
        for orb_type in coeffs[atom_num]:
            coeffs[atom_num][orb_type] = coeffs[atom_num][orb_type].tolist()

    return coeffs


def compute_grs_per_spin(
    atom1_num: int, atom2_num: int,
    coeffs_spin: Dict[int, Dict[str, List[float]]],
    ef: float,
    energies: np.ndarray,
    start_idx: int, end_idx: int,
    orbital_types: List[str],
    abs_per_type: bool = False,
    occupation_aware: bool = False,
    occupations: Optional[np.ndarray] = None,
    mo_indices: Optional[List[int]] = None,
) -> Optional[float]:
    """Compute G_rs for one atom pair, one spin channel.

    Args:
        occupation_aware: If True, skip MOs with occupation < 0.5 within the
                         occupied range (fixes non-aufbau violations).
        occupations: MO occupation array (1.0 for occupied, 0.0 for virtual).
                    Required when occupation_aware=True.
        mo_indices: If provided, iterate over these specific MO indices instead
                   of range(start_idx, end_idx+1).
    """
    if atom1_num not in coeffs_spin or atom2_num not in coeffs_spin:
        return None

    total_grs = 0.0
    found_any = False

    iter_indices = mo_indices if mo_indices is not None else range(start_idx, end_idx + 1)

    for orb_type in orbital_types:
        if orb_type not in coeffs_spin[atom1_num] or orb_type not in coeffs_spin[atom2_num]:
            continue

        c1 = coeffs_spin[atom1_num][orb_type]
        c2 = coeffs_spin[atom2_num][orb_type]
        if not c1 or not c2:
            continue

        found_any = True
        grs_type = 0.0

        for k in iter_indices:
            if k >= len(c1) or k >= len(c2) or k >= len(energies):
                continue

            # Occupation-aware: skip MOs that are nominally in the occupied
            # range but actually unoccupied (non-aufbau violations)
            if occupation_aware and occupations is not None:
                if k < len(occupations) and occupations[k] < 0.5:
                    continue

            denom = ef - energies[k]
            if abs(denom) > 1e-10:
                grs_type += c1[k] * c2[k] / denom

        total_grs += abs(grs_type) if abs_per_type else grs_type

    return total_grs if found_any else None


def compute_grs_axis_decompose(
    atom1_num: int, atom2_num: int,
    coeffs_spin: Dict[int, Dict[str, List[float]]],
    ef: float, energies: np.ndarray,
    start_idx: int, end_idx: int,
    e_rs: np.ndarray, u1: np.ndarray, u2: np.ndarray,
    occupation_aware: bool = False,
    occupations: Optional[np.ndarray] = None,
    mo_indices: Optional[List[int]] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Axis-projected chemical σ/π/δ decomposition for one atom pair.

    σ = G(s) + G(p∥e_rs) + G(d_σ)    head-on overlap (m=0)
    π = G(p⊥e_rs) + G(d_π)           sideways overlap (|m|=1)
    δ = G(d_δ)                        face-on overlap (|m|=2)
    Invariant: σ + π + δ == G_total(spd)
    """
    if atom1_num not in coeffs_spin or atom2_num not in coeffs_spin:
        return None, None, None

    c1 = coeffs_spin[atom1_num]
    c2 = coeffs_spin[atom2_num]
    n_mo = len(energies)
    zero = np.zeros(n_mo)

    s1 = np.asarray(c1.get('s', zero))
    s2 = np.asarray(c2.get('s', zero))
    p1 = np.stack([np.asarray(c1.get('px', zero)),
                   np.asarray(c1.get('py', zero)),
                   np.asarray(c1.get('pz', zero))])
    p2 = np.stack([np.asarray(c2.get('px', zero)),
                   np.asarray(c2.get('py', zero)),
                   np.asarray(c2.get('pz', zero))])
    d1 = np.stack([np.asarray(c1.get('dxy', zero)),
                   np.asarray(c1.get('dxz', zero)),
                   np.asarray(c1.get('dyz', zero)),
                   np.asarray(c1.get('dx2y2', zero)),
                   np.asarray(c1.get('dz2', zero))])
    d2 = np.stack([np.asarray(c2.get('dxy', zero)),
                   np.asarray(c2.get('dxz', zero)),
                   np.asarray(c2.get('dyz', zero)),
                   np.asarray(c2.get('dx2y2', zero)),
                   np.asarray(c2.get('dz2', zero))])

    has_any1 = np.any(s1) or np.any(p1) or np.any(d1)
    has_any2 = np.any(s2) or np.any(p2) or np.any(d2)
    if not (has_any1 and has_any2):
        return None, None, None

    if mo_indices is not None:
        idx = np.array(mo_indices)
    else:
        idx = np.arange(start_idx, end_idx + 1)
    idx = idx[idx < n_mo]

    if occupation_aware and occupations is not None:
        idx = idx[occupations[idx] >= 0.5]

    denom = ef - energies[idx]
    valid = np.abs(denom) > 1e-10
    idx = idx[valid]
    denom = denom[valid]

    if len(idx) == 0:
        return None, None, None

    inv_denom = 1.0 / denom

    # s → σ
    G_s = float(np.sum(s1[idx] * s2[idx] * inv_denom))

    # p∥e_rs → σ   (head-on: projection onto bond axis)
    proj1_par = e_rs @ p1[:, idx]
    proj2_par = e_rs @ p2[:, idx]
    G_sig_p = float(np.sum(proj1_par * proj2_par * inv_denom))

    # p⊥e_rs → π   (sideways: projection onto perpendicular plane)
    proj1_u1 = u1 @ p1[:, idx]
    proj2_u1 = u1 @ p2[:, idx]
    proj1_u2 = u2 @ p1[:, idx]
    proj2_u2 = u2 @ p2[:, idx]
    G_pi_p = float(np.sum((proj1_u1 * proj2_u1 + proj1_u2 * proj2_u2) * inv_denom))

    # d → σ/π/δ via Wigner D² rotation to bond frame
    G_sig_d = 0.0
    G_pi_d = 0.0
    G_delta = 0.0
    has_d = np.any(d1) and np.any(d2)
    if has_d:
        D2 = build_d_rotation_matrix(e_rs, u1, u2)
        d1_rot = D2 @ d1[:, idx]  # (5, n_idx)
        d2_rot = D2 @ d2[:, idx]
        # σ: dz2' (row 4, m=0)
        G_sig_d = float(np.sum(d1_rot[4] * d2_rot[4] * inv_denom))
        # π: dxz' + dyz' (rows 1,2, |m|=1)
        G_pi_d = float(np.sum((d1_rot[1] * d2_rot[1] + d1_rot[2] * d2_rot[2]) * inv_denom))
        # δ: dxy' + dx2y2' (rows 0,3, |m|=2)
        G_delta = float(np.sum((d1_rot[0] * d2_rot[0] + d1_rot[3] * d2_rot[3]) * inv_denom))

    return G_s + G_sig_p + G_sig_d, G_pi_p + G_pi_d, G_delta


def parse_window(window_str: str, homo_idx: int, lumo_idx: int, n_mo: int) -> Tuple[int, int]:
    """Parse a window specification string.

    Examples:
        'HOMO-10:LUMO+10'  -> (homo_idx-10, lumo_idx+10)
        '0:HOMO'           -> (0, homo_idx)
        '0:LUMO'           -> (0, lumo_idx)
        'HOMO:LUMO'        -> (homo_idx, lumo_idx)
        '3260:3280'        -> (3260, 3280)
        'all'              -> (0, n_mo-1)
    """
    window_str = window_str.strip()

    if window_str.lower() == 'all':
        return 0, n_mo - 1

    def resolve_token(tok: str) -> int:
        tok = tok.strip()
        # HOMO+N or HOMO-N
        if tok.startswith('HOMO'):
            rest = tok[4:]
            if not rest:
                return homo_idx
            return homo_idx + int(rest)
        # LUMO+N or LUMO-N
        if tok.startswith('LUMO'):
            rest = tok[4:]
            if not rest:
                return lumo_idx
            return lumo_idx + int(rest)
        return int(tok)

    parts = window_str.split(':')
    if len(parts) != 2:
        raise ValueError(f"Window must be 'start:end', got '{window_str}'")

    start = max(0, resolve_token(parts[0]))
    end = min(n_mo - 1, resolve_token(parts[1]))
    return start, end


def parse_mo_indices(indices_str: str, homo_idx: int, lumo_idx: int, n_mo: int) -> List[int]:
    """Parse comma-separated MO indices with HOMO/LUMO notation.

    Examples:
        'HOMO-2,HOMO,LUMO+1,LUMO+3' -> [homo-2, homo, lumo+1, lumo+3]
        '459,461,464,466'            -> [459, 461, 464, 466]
    """
    def resolve_token(tok: str) -> int:
        tok = tok.strip()
        if tok.startswith('HOMO'):
            rest = tok[4:]
            return homo_idx + int(rest) if rest else homo_idx
        if tok.startswith('LUMO'):
            rest = tok[4:]
            return lumo_idx + int(rest) if rest else lumo_idx
        return int(tok)

    indices = []
    for tok in indices_str.split(','):
        tok = tok.strip()
        if not tok:
            continue
        idx = resolve_token(tok)
        if 0 <= idx < n_mo:
            indices.append(idx)
    return sorted(set(indices))


def get_orbital_types(plane: str, family: str) -> List[str]:
    # "P_SUM" is the pre-2026-09-17 name for "SHELL_SUM". Accept it here so that
    # direct callers outside the CLI (analysis scripts, notebooks) keep working;
    # the CLI normalises earlier and never reaches this.
    plane = "SHELL_SUM" if plane == "P_SUM" else plane
    orb_types = []
    for letter in ('s', 'p', 'd'):
        if letter in family:
            orb_types.extend(PLANE_ORBITAL_MAP[plane][letter])
    return orb_types if orb_types else PLANE_ORBITAL_MAP[plane]['p']


def build_occupation_array(n_occ: int, n_mo: int) -> np.ndarray:
    """Build idealized occupation array: 1.0 for indices < n_occ, 0.0 above."""
    occ = np.zeros(n_mo)
    occ[:n_occ] = 1.0
    return occ


def write_results(results: List[tuple],
                  plane: str, spin: str, ef: float,
                  orb_range: Tuple[int, int], homo_idx: int, lumo_idx: int,
                  n_mo: int, threshold: float, orbital_types: List[str],
                  orbital_family: str, output_prefix: str, output_dir: Path,
                  is_unrestricted: bool, occupation_aware: bool,
                  rooted: bool = False, mo_indices: Optional[List[int]] = None,
                  decompose: bool = False, active_channels: Optional[List[str]] = None):
    """Write .txt and .out files matching existing HERMES output format."""

    spin_suffix = f"_{spin}" if is_unrestricted and spin in ('alpha', 'beta') else ""
    txt_path = output_dir / f"{output_prefix}_{plane}{spin_suffix}.txt"
    out_path = output_dir / f"{output_prefix}_{plane}{spin_suffix}.out"

    # .txt (simple: atom1 atom2 G_rs distance — unchanged for backward compatibility)
    with open(txt_path, 'w') as f:
        for a1, a2, grs, dist, _channels in results:
            f.write(f"{a1:3d} {a2:3d} {grs:15.6f} {dist:15.6f}\n")

    # .out (summary)
    with open(out_path, 'w') as f:
        f.write("=" * 80 + "\n")
        if plane == 'axis':
            f.write(f"YOSHIZAWA GREEN'S FUNCTION — AXIS-PROJECTED σ/π/δ DECOMPOSITION\n")
        else:
            f.write(f"YOSHIZAWA GREEN'S FUNCTION CALCULATION - {plane} PLANE\n")
        f.write(f"From HERMES NAO Checkpoint (hermes_grs_from_checkpoint.py)\n")
        f.write("=" * 80 + "\n\n")

        f.write("CALCULATION PARAMETERS\n")
        f.write("-" * 80 + "\n")
        if plane == 'axis':
            f.write(f"Analysis mode:         Axis-projected σ/π/δ (rotation-invariant)\n")
            f.write(f"  σ = s + p∥(bond axis) + d(m=0)   [head-on overlap]\n")
            f.write(f"  π = p⊥(bond axis) + d(|m|=1)     [sideways overlap]\n")
            f.write(f"  δ = d(|m|=2)                      [face-on overlap]\n")
        else:
            f.write(f"Analysis plane:        {plane}\n")
        orb_str = ', '.join(orbital_types)
        f.write(f"Orbital types:         {orb_str}\n")
        family_label = '+'.join(orbital_family)
        f.write(f"Orbital family:        {family_label}\n")
        if decompose and active_channels:
            if 'σ' in active_channels:
                f.write(f"Decomposition:         Chemical σ/π (axis-projected)\n")
            else:
                ch_labels = ', '.join(CHANNEL_LABELS.get(ch, ch) for ch in active_channels)
                f.write(f"Channel decomposition: {ch_labels}\n")
        if is_unrestricted:
            f.write(f"Calculation type:      Unrestricted DFT\n")
            f.write(f"Spin channel:          {spin}\n")
        else:
            f.write(f"Calculation type:      Restricted\n")
        f.write(f"TD Approach:           {'Rooted state-specific' if rooted else 'Standard'}\n")
        f.write(f"Occupation-aware:      {'yes' if occupation_aware else 'no'}\n")
        f.write(f"Fermi energy:          {ef:.10f} H ({ef * HA_TO_EV:.4f} eV)\n")
        f.write(f"Threshold:             {threshold}\n\n")

        f.write("ORBITAL INFORMATION\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total MOs available:   {n_mo}\n")
        f.write(f"HOMO index (0-based):  {homo_idx}\n")
        f.write(f"LUMO index (0-based):  {lumo_idx}\n\n")

        if mo_indices is not None:
            f.write("SPECIFIC MO INDICES FOR CALCULATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"MO indices (0-based):    {', '.join(str(i) for i in mo_indices)}\n")
            f.write(f"Total orbitals in sum:   {len(mo_indices)}\n\n")
        else:
            f.write("ORBITAL RANGE FOR CALCULATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Start orbital (0-based): {orb_range[0]}\n")
            f.write(f"End orbital (0-based):   {orb_range[1]}\n")
            f.write(f"Total orbitals in sum:   {orb_range[1] - orb_range[0] + 1}\n\n")

        f.write("RESULTS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Pairs above threshold: {len(results)}\n\n")

        if results:
            if decompose and active_channels:
                ch_hdrs = ''.join(f"{'G('+ch+')':>12s}" for ch in active_channels)
                f.write(f"Top 20 pairs by |G_rs| with channel decomposition:\n")
                f.write(f"  {'A1':>5s} - {'A2':>5s}  {'G_rs':>12s}  {'dist':>8s}  {ch_hdrs}\n")
                for a1, a2, grs, dist, channels in results[:20]:
                    ch_vals = ''
                    for ch in active_channels:
                        ch_vals += f"{channels.get(ch, 0.0):12.6f}"
                    f.write(f"  {a1:5d} - {a2:5d}  {grs:12.6f}  {dist:8.3f}  {ch_vals}\n")
            else:
                f.write("Top 20 pairs by |G_rs|:\n")
                for a1, a2, grs, dist, _channels in results[:20]:
                    f.write(f"  {a1:5d} - {a2:5d}  G_rs = {grs:12.6f}  dist = {dist:8.3f} A\n")

    print(f"  {txt_path.name}: {len(results)} pairs")


def interactive_window(homo_idx: int, lumo_idx: int, n_mo: int) -> Tuple[int, int]:
    """Prompt user for MO window selection."""
    print(f"\nORBITAL WINDOW SELECTION:")
    print(f"  HOMO index: {homo_idx} (0-based)")
    print(f"  LUMO index: {lumo_idx} (0-based)")
    print(f"  Total MOs:  {n_mo}")
    print(f"\nOptions:")
    print(f"  1) 0 to HOMO (occupied only)")
    print(f"  2) 0 to LUMO (occupied + LUMO)")
    print(f"  3) HOMO-5 to LUMO+5")
    print(f"  4) HOMO-10 to LUMO+10")
    print(f"  5) Custom window (e.g., HOMO-15:LUMO+15)")
    print(f"  6) All MOs")

    while True:
        choice = input("\nSelect window (1-6, default 4): ").strip()
        if not choice or choice == '4':
            s = max(0, homo_idx - 10)
            e = min(n_mo - 1, lumo_idx + 10)
            print(f"  -> MOs {s} to {e} (HOMO-10 to LUMO+10, {e - s + 1} MOs)")
            return s, e
        elif choice == '1':
            print(f"  -> MOs 0 to {homo_idx} ({homo_idx + 1} MOs)")
            return 0, homo_idx
        elif choice == '2':
            print(f"  -> MOs 0 to {lumo_idx} ({lumo_idx + 1} MOs)")
            return 0, lumo_idx
        elif choice == '3':
            s = max(0, homo_idx - 5)
            e = min(n_mo - 1, lumo_idx + 5)
            print(f"  -> MOs {s} to {e} ({e - s + 1} MOs)")
            return s, e
        elif choice == '5':
            spec = input("  Enter window (e.g., HOMO-15:LUMO+15): ").strip()
            try:
                s, e = parse_window(spec, homo_idx, lumo_idx, n_mo)
                print(f"  -> MOs {s} to {e} ({e - s + 1} MOs)")
                return s, e
            except ValueError as err:
                print(f"  Error: {err}")
        elif choice == '6':
            print(f"  -> MOs 0 to {n_mo - 1} (all {n_mo} MOs)")
            return 0, n_mo - 1
        else:
            print("  Invalid choice.")


def interactive_plane() -> List[str]:
    """Prompt user for plane selection."""
    print(f"\nPLANE SELECTION:")
    print(f"  1) XY (pz orbitals)")
    print(f"  2) YZ (px orbitals)")
    print(f"  3) XZ (py orbitals)")
    print(f"  4) ALL (XY + YZ + XZ)")
    print("  5) SHELL_SUM = Σ_type |G| over every type in the family — VALIDATION CHECKSUM ONLY")
    print(f"     (phase-robust, but NOT rotation-invariant and NOT physical coupling)")

    while True:
        choice = input("\nSelect plane (1-5, default 4): ").strip()
        if not choice or choice == '4':
            return ['XY', 'YZ', 'XZ']
        elif choice == '1':
            return ['XY']
        elif choice == '2':
            return ['YZ']
        elif choice == '3':
            return ['XZ']
        elif choice == '5':
            print(SHELL_SUM_WARNING)
            return ['SHELL_SUM']
        else:
            print("  Invalid choice.")


def interactive_family() -> str:
    """Prompt user for orbital family."""
    print(f"\nORBITAL FAMILY:")
    print(f"  1) p-orbitals only (default)")
    print(f"  2) d-orbitals only")
    print(f"  3) p+d combined")
    print(f"  4) s+p (σ-channel, saturated bridges)")
    print(f"  5) s+p+d (all valence)")
    print(f"  6) Custom (type any combination of s, p, d)")

    while True:
        choice = input("\nSelect family (1-6, default 1): ").strip()
        if not choice or choice == '1':
            return 'p'
        elif choice == '2':
            return 'd'
        elif choice == '3':
            return 'pd'
        elif choice == '4':
            return 'sp'
        elif choice == '5':
            return 'spd'
        elif choice == '6':
            return _select_custom_orbital_family()
        else:
            print("  Invalid choice.")


def _select_custom_orbital_family() -> str:
    """Prompt user for a custom orbital family string."""
    while True:
        raw = input("  Enter orbital types (e.g. 's', 'sd', 'spd'): ").strip().lower()
        family = ''.join(c for c in 'spd' if c in raw)
        if family:
            label = '+'.join(family)
            print(f"  → Selected: {label}")
            return family
        print("  Invalid input. Use any combination of s, p, d.")


def _parse_excitation_energies(out_file: Path) -> List[float]:
    """Parse TD/BSE excitation energies (Hartree) from ORCA, Gaussian or Turbomole output.

    ORCA:      STATE  N:  E=   X.XXXXXX au  ...
    Gaussian:  Excited State   N:  Singlet-A   4.2246 eV  ...
    Turbomole: "Excitation energy:   0.1786016732935153"  (Hartree, from escf
               TD-DFT or 2c/BSE output; one such line per excitation block).

    Returns list ordered by state index (Hartree).
    """
    orca_pat = re.compile(r'STATE\s+\d+:\s+E=\s+([\d.]+)\s+au')
    gauss_pat = re.compile(r'Excited State\s+\d+:\s+\S+\s+([\d.]+)\s+eV')
    # Turbomole escf/BSE: the Hartree line is "Excitation energy:  <val>".
    # Must NOT match "Excitation energy / eV:" — the ':' immediately after
    # "energy" excludes the eV line (which reads "energy / eV:").
    turbo_pat = re.compile(r'Excitation energy:\s+([-\d.]+(?:[eE][-+]?\d+)?)')
    eV_to_Ha = 1.0 / 27.211386
    energies: List[float] = []
    try:
        with open(out_file) as fh:
            for line in fh:
                m = orca_pat.search(line)
                if m:
                    energies.append(float(m.group(1)))
                    continue
                m = gauss_pat.search(line)
                if m:
                    energies.append(float(m.group(1)) * eV_to_Ha)
                    continue
                m = turbo_pat.search(line)
                if m:
                    energies.append(float(m.group(1)))  # already Hartree
    except Exception:
        pass
    return energies


def _parse_excitation_amplitudes(out_file: Path) -> List[Dict[int, float]]:
    """Per root, the weight each VIRTUAL orbital carries: {virtual_0based: w}.

    A TD root is a superposition of single excitations, |i> = sum_oa X^i_oa |o->a>,
    and the output prints those amplitudes. The three programs differ in both the
    index base and in whether they print X or |X|^2, so each is normalised here to
    a weight w_ia = sum_o |X^i_oa|^2:

        Gaussian   "      20 -> 22         0.49980"   1-based, amplitude   -> squared
        ORCA       "    19a ->  21a  :     0.481723"  0-based, |X|^2       -> as is
        Turbomole  "       21 a  -7.08   22 a  -0.31   25.7"  1-based, %   -> /100

    Overall normalisation is irrelevant: the weights are only ever used as a ratio.
    """
    g_state = re.compile(r'Excited State\s+(\d+):')
    g_amp   = re.compile(r'^\s*(\d+)\s*->\s*(\d+)\s+(-?[\d.]+)\s*$')
    o_state = re.compile(r'^STATE\s+(\d+):')
    o_amp   = re.compile(r'^\s*(\d+)[ab]?\s*->\s*(\d+)[ab]?\s*:\s*([\d.]+)')
    t_head  = re.compile(r'occ\. orbital\s+energy / eV\s+virt\. orbital')
    t_amp   = re.compile(r'^\s*(\d+)\s+\w?\s+-?[\d.]+\s+(\d+)\s+\w?\s+-?[\d.]+\s+([\d.]+)\s*$')
    roots: List[Dict[int, float]] = []
    cur: Optional[Dict[int, float]] = None
    in_turbo = False
    try:
        for line in open(out_file):
            if g_state.search(line) or o_state.match(line):
                if cur is not None:
                    roots.append(cur)
                cur = {}
                in_turbo = False
                continue
            if t_head.search(line):
                cur = {} if cur is None else cur
                in_turbo = True
                continue
            if cur is None:
                continue
            m = g_amp.match(line)
            if m:
                cur[int(m.group(2)) - 1] = cur.get(int(m.group(2)) - 1, 0.0) + float(m.group(3)) ** 2
                continue
            m = o_amp.match(line)
            if m:
                cur[int(m.group(2))] = cur.get(int(m.group(2)), 0.0) + float(m.group(3))
                continue
            if in_turbo:
                m = t_amp.match(line)
                if m:
                    cur[int(m.group(2)) - 1] = cur.get(int(m.group(2)) - 1, 0.0) + float(m.group(3)) / 100.0
                    continue
                if line.strip() == "" and cur:
                    roots.append(cur); cur = None; in_turbo = False
    except Exception:
        return []
    if cur is not None:
        roots.append(cur)
    # Empty roots are KEPT. The callers pair omegas[i] with amps[i], so dropping a root
    # whose amplitudes all fell below the program's print threshold would shift every
    # later root's energy onto the wrong configurations. A root with no parsed
    # configuration stays in place and contributes no weight.
    return roots


def _parse_excitation_amplitudes_oa(out_file: Path,
                                    spin: Optional[str] = None
                                    ) -> List[Dict[Tuple[int, int], float]]:
    """Per root, the weight of each CONFIGURATION: {(occ_0based, virt_0based): |X|^2}.

    Same three output dialects as _parse_excitation_amplitudes(), but the occupied
    index is kept instead of being summed over, because Eq. (norm) places its pole
    at eps_o + omega_i and therefore needs to know which hole each amplitude used.

    `spin` selects the channel of an UNRESTRICTED calculation. Gaussian tags
    open-shell configurations with a spin letter -- "44B -> 48B   0.68550" -- and the
    two channels index into different orbital sets, so mixing them would place an
    alpha weight on a beta orbital. With spin='alpha' only A (and untagged) lines are
    kept, with 'beta' only B, and with None every line is kept, which is what a
    closed-shell log needs. ORCA's "44a -> 48a" is handled by the same rule.
    """
    g_state = re.compile(r'Excited State\s+(\d+):')
    g_amp   = re.compile(r'^\s*(\d+)([ABab]?)\s*->\s*(\d+)([ABab]?)\s+(-?[\d.]+)\s*$')
    # Gaussian solves the full RPA problem and prints the de-excitation (Y) amplitudes
    # on their own lines, "44B <- 48B". The state is normalised as sum(X^2 - Y^2) = 1,
    # so a configuration's weight is X^2 - Y^2; keeping X^2 alone overweights every
    # configuration that carries de-excitation character, and does so unevenly. ORCA
    # and Turbomole print one combined amplitude per configuration, so without this
    # the three readers are not weighting the same quantity.
    g_deamp = re.compile(r'^\s*(\d+)([ABab]?)\s*<-\s*(\d+)([ABab]?)\s+(-?[\d.]+)\s*$')
    want    = {'alpha': 'a', 'beta': 'b'}.get((spin or '').lower())
    o_state = re.compile(r'^STATE\s+(\d+):')
    o_amp   = re.compile(r'^\s*(\d+)[ab]?\s*->\s*(\d+)[ab]?\s*:\s*([\d.]+)')
    t_head  = re.compile(r'occ\. orbital\s+energy / eV\s+virt\. orbital')
    t_amp   = re.compile(r'^\s*(\d+)\s+\w?\s+-?[\d.]+\s+(\d+)\s+\w?\s+-?[\d.]+\s+([\d.]+)\s*$')
    roots: List[Dict[Tuple[int, int], float]] = []
    cur: Optional[Dict[Tuple[int, int], float]] = None
    in_turbo = False
    try:
        for line in open(out_file):
            if g_state.search(line) or o_state.match(line):
                if cur is not None:
                    roots.append(cur)
                cur = {}; in_turbo = False
                continue
            if t_head.search(line):
                cur = {} if cur is None else cur
                in_turbo = True
                continue
            if cur is None:
                continue
            m = g_amp.match(line)
            if m:
                tag = (m.group(2) or m.group(4) or '').lower()
                if want is not None and tag and tag != want:
                    continue
                k = (int(m.group(1)) - 1, int(m.group(3)) - 1)
                cur[k] = cur.get(k, 0.0) + float(m.group(5)) ** 2
                continue
            m = g_deamp.match(line)
            if m:
                tag = (m.group(2) or m.group(4) or '').lower()
                if want is not None and tag and tag != want:
                    continue
                k = (int(m.group(1)) - 1, int(m.group(3)) - 1)
                cur[k] = cur.get(k, 0.0) - float(m.group(5)) ** 2
                continue
            m = o_amp.match(line)
            if m:
                k = (int(m.group(1)), int(m.group(2)))
                cur[k] = cur.get(k, 0.0) + float(m.group(3))
                continue
            if in_turbo:
                m = t_amp.match(line)
                if m:
                    k = (int(m.group(1)) - 1, int(m.group(2)) - 1)
                    cur[k] = cur.get(k, 0.0) + float(m.group(3)) / 100.0
                    continue
                if line.strip() == "" and cur:
                    roots.append(cur); cur = None; in_turbo = False
    except Exception:
        return []
    if cur is not None:
        roots.append(cur)
    # Empty roots are KEPT. The callers pair omegas[i] with amps[i], so dropping a root
    # whose amplitudes all fell below the program's print threshold would shift every
    # later root's energy onto the wrong configurations. A root with no parsed
    # configuration stays in place and contributes no weight.
    return roots


def _parse_turbomole_vectors(vec_file: Path, n_occ: int, n_mo: int, omegas: List[float],
                             wmin: float = 1e-10
                             ) -> Optional[List[Dict[Tuple[int, int], float]]]:
    """Full configuration weights from a Turbomole response-vector file (sing_a).

    escf prints |c_oa|^2 "starting with the largest coefficient, until the sum of the
    coefficients is 0.9 or greater" (Turbomole manual, Sec. 8), and has no keyword to
    print more. The last ~10% of every state's weight is therefore missing from the
    output, and missing unevenly. The vectors themselves are kept in sing_a, a formatted
    file holding, per root, (X+Y) followed by (X-Y), each of length n_occ*n_virt in
    occupied-major order. Their product is w = X^2 - Y^2, the weight the printed
    |coeff|^2 stands for, summing to 1 per state.

    A frozen core ($freeze implicit core=k) removes the k lowest occupied orbitals from
    the vector; the dimension is then (n_occ - k) * n_virt and the hole index is offset
    by k. Frozen virtuals are not supported.

    Returns None (the caller then keeps the printed amplitudes) unless the file is
    consistent with the escf output: same number of roots or more, eigenvalues equal to
    the parsed excitation energies to 1e-6 Ha, and a dimension that n_virt divides.
    Restricted (closed-shell) singlets only; open-shell vector files are not read.
    """
    try:
        txt = open(vec_file).read()
    except OSError:
        return None
    if '$eigenpairs' not in txt:
        return None
    m = re.search(r'\$tensor space dimension\s+(\d+)', txt)
    if not m:
        return None
    dim = int(m.group(1))
    n_vir = n_mo - n_occ
    if n_vir <= 0 or dim % n_vir or dim // n_vir > n_occ:
        print(f"  {vec_file.name}: dimension {dim} does not factor as n_active_occ x "
              f"n_virt ({n_vir}); using the printed amplitudes")
        return None
    n_act = dim // n_vir
    core = n_occ - n_act               # frozen core orbitals, absent from the vector
    if core:
        print(f"  {vec_file.name}: {core} frozen core orbital(s), {n_act} active holes")
    body = txt.split('$eigenpairs', 1)[1].split('$end', 1)[0]
    parts = re.split(r'\n\s*\d+\s+eigenvalue\s*=\s*(\S+)', body)
    # The fields are fixed-width (20 characters, Fortran D20.14) with no separator, so a
    # regex for one number reads the exponent greedily: "D-06" followed by "0.33..." became
    # "D-060", zeroing every field below 0.1 that preceded a positive one (fixed 2026-11-26).
    vals = [float(v.replace('D', 'E').replace('d', 'e')) for v in parts[1::2]]
    roots = []
    for k, (val, blk) in enumerate(zip(vals, parts[2::2])):
        if k < len(omegas) and abs(val - omegas[k]) > 1e-6:
            print(f"  {vec_file.name}: root {k + 1} eigenvalue {val:.8f} differs from the "
                  f"escf output ({omegas[k]:.8f}); using the printed amplitudes")
            return None
        s = "".join(blk.split()).replace('D', 'E').replace('d', 'e').encode()
        v = np.frombuffer(s, dtype="S20").astype(np.float64) if len(s) % 20 == 0 else np.empty(0)
        if v.size != 2 * dim:
            print(f"  {vec_file.name}: root {k + 1} has {v.size} numbers, expected {2 * dim}; "
                  f"using the printed amplitudes")
            return None
        w = v[:dim] * v[dim:]
        idx = np.nonzero(np.abs(w) > wmin)[0]
        roots.append({(int(core + j // n_vir), int(n_occ + j % n_vir)): float(w[j]) for j in idx})
    if len(roots) < len(omegas):
        print(f"  {vec_file.name}: {len(roots)} vectors for {len(omegas)} roots; "
              f"using the printed amplitudes")
        return None
    return roots[:len(omegas)]


def _turbomole_vector_sums(vec_file: Path, n_occ: int, n_mo: int, omegas: List[float],
                           energies: np.ndarray, ef: float, n_use: int, wmin: float = 1e-10
                           ) -> Optional[Dict[str, np.ndarray]]:
    """Eq. (norm) sums straight from sing_a, one root at a time.

    Same quantities as _parse_turbomole_vectors() followed by the loops of
    apply_spectral_poles(): per virtual a, the accumulated weight sum_{i,o} w_ioa and the
    weighted reciprocal sum_{i,o} w_ioa / (E_F - eps_o - omega_i), over the configurations
    with w = (X+Y)(X-Y) > wmin, poles closer than 1e-10 Ha to E_F skipped in the latter.
    The dictionary path holds every weight of every root at once, which for a complete
    manifold of 10^4 states is ~10^8 entries; here each root is parsed with numpy from its
    fixed-width 20-character fields, reduced, and discarded, so memory stays at one root.

    Returns None under the same consistency conditions as _parse_turbomole_vectors().
    """
    n_vir = n_mo - n_occ
    acc = np.zeros(n_vir)
    num = np.zeros(n_vir)
    den = np.zeros(n_vir)
    st = {"dim": None, "core": None, "n_act": None}

    def reduce_root(k, val, lines):
        dim, core, n_act = st["dim"], st["core"], st["n_act"]
        if k < len(omegas) and abs(val - omegas[k]) > 1e-6:
            print(f"  {vec_file.name}: root {k + 1} eigenvalue {val:.8f} differs from the "
                  f"escf output ({omegas[k]:.8f}); using the printed amplitudes")
            return False
        s = "".join(l.rstrip("\n") for l in lines).replace("D", "E").encode()
        if len(s) != 2 * dim * 20:
            print(f"  {vec_file.name}: root {k + 1} has {len(s) / 20:g} fields, expected "
                  f"{2 * dim}; using the printed amplitudes")
            return False
        v = np.frombuffer(s, dtype="S20").astype(np.float64)
        w = (v[:dim] * v[dim:]).reshape(n_act, n_vir)
        w = np.where(w > wmin, w, 0.0)
        d = ef - energies[core:core + n_act] - omegas[k]
        ok = np.abs(d) >= 1e-10
        inv = np.where(ok, 1.0 / np.where(ok, d, 1.0), 0.0)
        acc[:] += w.sum(axis=0)
        num[:] += (w * inv[:, None]).sum(axis=0)
        den[:] += (w * ok[:, None]).sum(axis=0)
        return True

    try:
        fh = open(vec_file)
    except OSError:
        return None
    k = 0
    with fh:
        val, blk, in_pairs = None, [], False
        for line in fh:
            if not in_pairs:
                m = re.match(r'\$tensor space dimension\s+(\d+)', line)
                if m:
                    dim = int(m.group(1))
                    if n_vir <= 0 or dim % n_vir or dim // n_vir > n_occ:
                        print(f"  {vec_file.name}: dimension {dim} does not factor as "
                              f"n_active_occ x n_virt ({n_vir}); using the printed amplitudes")
                        return None
                    st.update(dim=dim, n_act=dim // n_vir, core=n_occ - dim // n_vir)
                if line.startswith('$eigenpairs'):
                    if st["dim"] is None:
                        return None
                    in_pairs = True
                continue
            m = re.match(r'\s*\d+\s+eigenvalue\s*=\s*(\S+)', line)
            if m or line.startswith('$end'):
                if val is not None:
                    if not reduce_root(k, val, blk):
                        return None
                    k += 1
                    if k >= n_use:
                        break
                blk = []
                if not m:
                    break
                val = float(m.group(1).replace('D', 'E').replace('d', 'e'))
                continue
            blk.append(line)
    if k < n_use:
        print(f"  {vec_file.name}: {k} vectors for {n_use} roots; using the printed amplitudes")
        return None
    if st["core"]:
        print(f"  {vec_file.name}: {st['core']} frozen core orbital(s), {st['n_act']} active holes")
    return {"acc": acc, "num": num, "den": den, "n": n_use}


def apply_spectral_poles(
    energies: np.ndarray,
    homo_idx: int,
    lumo_idx: int,
    window_end: int,
    td_file: Path,
    ef: float,
    max_roots: Optional[int] = None,
    weight_floor: float = 0.01,
    amp_min: float = 0.0,
    spin: Optional[str] = None,
) -> Tuple[np.ndarray, bool]:
    """Eq. (norm): the particle channel from the states, not from substituted poles.

    Each configuration (i, o, a) of a linear-response calculation carries a pole at
    eps_o + omega_i, a residue C_ra C_sa and a weight |X^i_oa|^2.  Summing those and
    normalising by the weight the computed states actually carry replaces the single
    reference denominator of virtual a,

        1/(E_F - eps_a)  ->  sum_{i,o} w_ioa / (E_F - eps_o - omega_i)
                             -------------------------------------------
                                      sum_{i,o} w_ioa

    which is returned here as an effective energy, so that the caller's G_rs sum is
    left untouched:

        eps_eff(a) = E_F - 1 / < 1/(E_F - eps_o - omega_i) >_w

    Why normalise by the weight present rather than by completeness: 100 states
    sample ~5% of benzene's single-excitation space and collect barely half the
    weight that completeness requires, so the unnormalised sum under-counts and
    drifts with the number of states.  Dividing by the weight actually present
    leaves both limits intact -- the two normalisations coincide where completeness
    holds -- and converges quickly for a structural reason: a state far from E_F
    enters through its own large denominator and is suppressed rather than averaged
    in at full strength.

    Degeneracy-safe by construction.  Nothing is assigned root-by-orbital, so a
    degenerate pair carrying equal weight in every state receives an equal
    denominator; the index prescription omega_{i+1} -> LUMO+i splits benzene's e2u
    pair by 0.763 eV and breaks a D6h degeneracy that must be exact.

    E_F must be passed in, fixed in advance: the optical midgap e_HOMO + omega_1/2 by
    default (see main()).  The effective energies depend on it, so deriving E_F from
    them in turn would be circular.
    """
    omegas = _parse_excitation_energies(td_file)
    amps = _parse_excitation_amplitudes_oa(td_file, spin=spin)
    # Turbomole prints only the dominant amplitudes (cumulative 0.9 per state); the
    # complete vectors sit beside the escf output in sing_a. Use them when present --
    # unless a common amplitude cut is requested: --td-amp-min exists to give the three
    # programs comparable configuration sets, and that comparison is defined on what
    # each program prints (the cross-program TD validation, Sec. 4.6).
    vec_file = Path(td_file).parent / 'sing_a'
    streamed = None
    if spin is None and vec_file.exists() and omegas and amp_min <= 0.0:
        n_cap = len(omegas) if not (max_roots and max_roots > 0) else min(len(omegas), max_roots)
        streamed = _turbomole_vector_sums(vec_file, homo_idx + 1, len(energies), omegas,
                                          energies, ef, n_cap)
        if streamed is not None:
            print(f"  amplitudes: complete response vectors from {vec_file.name}, streamed "
                  f"(escf prints only the dominant 90% of each state)")
    if amp_min > 0.0 and amps:
        # Each program prints amplitudes above its own threshold -- Gaussian above
        # |X| = 0.1, ORCA near |X|^2 = 0.016, Turbomole a count of "dominant"
        # contributions -- so the configuration sets differ and the weighted mean of
        # Eq. (norm) is taken over different manifolds. Whichever program prints least
        # then limits a cross-framework comparison. Applying one cut to all of them
        # makes the sets identical, so the comparison measures the reader rather than
        # the reporting. Normalisation differs too (Gaussian halves |X|^2 for a closed
        # shell), so the cut is taken relative to each root's own largest amplitude.
        cut = []
        for r in amps:
            mx = max(r.values()) if r else 0.0
            cut.append({k: v for k, v in r.items() if mx > 0 and v >= amp_min * mx})
        # Keep the empty entries: amps[i] must stay paired with omegas[i]. A root that
        # contributes no configuration in this spin channel contributes no weight, but
        # removing it would shift every later root onto the wrong excitation energy.
        amps = cut
    amps = [{k: v for k, v in r.items() if v > 0.0} for r in amps]
    if not omegas or not any(amps):
        print(f"  WARNING: no TD amplitudes parsed from {td_file.name} "
              f"({len(omegas)} energies, {sum(1 for r in amps if r)} amplitude sets)")
        return energies, False
    n = min(len(omegas), len(amps))
    if max_roots is not None and max_roots > 0:
        n = min(n, max_roots)
    if streamed is not None:
        n = streamed["n"]
    composite = energies.copy()
    print(f"\n{'=' * 60}")
    print("SPECTRAL TD POLES  (Eq. norm: sum over states)")
    print(f"{'=' * 60}")
    _carry = n if streamed is not None else sum(1 for r in amps[:n] if r)
    print(f"  source: {td_file.name}   roots used: {n}"
          + (f" ({_carry} carry weight in this channel)" if _carry != n else ""))
    print(f"  E_F (canonical) = {ef:.6f} H   omega_N = {omegas[n - 1] * HA_TO_EV:.3f} eV")
    # First pass: the weight each virtual in the window collects. The absolute scale is
    # convention-dependent -- Gaussian halves it for a closed shell, ORCA and Turbomole
    # do not -- and the programs print amplitudes above different thresholds, so a
    # virtual can collect a trace of weight in one output and none in another. The floor
    # is therefore RELATIVE to the largest weight in the window, which is scale-free.
    # Without it a virtual anchored on a trace weight gets a wild pole: porphyrin's
    # LUMO+2 appears with w = 0.033 in ORCA's output and not at all in Gaussian's, and
    # taking its denominator from the states moves G_rs by 3 Ha^-1.
    span = range(lumo_idx, min(window_end, len(composite) - 1) + 1)
    acc = {}
    for a in span:
        if streamed is not None:
            acc[a] = float(streamed["acc"][a - lumo_idx])
            continue
        acc[a] = sum(w for i in range(n) for (o, v), w in amps[i].items()
                     if v == a and o <= homo_idx and w > 0.0)
    wmax = max(acc.values()) if acc else 0.0
    floor = weight_floor * wmax
    print(f"  weight floor: {weight_floor:g} x max({wmax:.3f}) = {floor:.4f}")
    touched = 0
    for a in span:
        if acc[a] <= floor:
            print(f"  LUMO+{a - lumo_idx}: weight {acc[a]:.3f} below floor, keeping "
                  f"{float(energies[a]):.6f} H")
            continue
        num = den = 0.0
        if streamed is not None:
            num = float(streamed["num"][a - lumo_idx])
            den = float(streamed["den"][a - lumo_idx])
        for i in (range(n) if streamed is None else ()):
            for (o, v), w in amps[i].items():
                if v != a or w <= 0.0 or o > homo_idx:
                    continue
                d = ef - float(energies[o]) - omegas[i]
                if abs(d) < 1e-10:
                    continue
                num += w / d
                den += w
        if den <= 0.0:
            print(f"  LUMO+{a - lumo_idx}: no state populates it, keeping "
                  f"{float(energies[a]):.6f} H")
            continue
        mean_inv = num / den
        if abs(mean_inv) < 1e-10:
            print(f"  LUMO+{a - lumo_idx}: weighted mean reciprocal ~ 0 "
                  f"(poles straddle E_F), keeping {float(energies[a]):.6f} H")
            continue
        composite[a] = ef - 1.0 / mean_inv
        touched += 1
        print(f"  LUMO+{a - lumo_idx}: weight {den:.3f} over {n} states  ->  "
              f"{composite[a]:.6f} H  (canonical {float(energies[a]):.6f})")
    print(f"  {touched} of {window_end - lumo_idx + 1} virtuals in the window took their denominator from the states")
    return composite, touched > 0


def apply_amplitude_weighted_poles(
    energies: np.ndarray,
    homo_idx: int,
    lumo_idx: int,
    window_end: int,
    td_file: Path,
    rule: str = "lowest",
    weight_min: float = 0.05,
    max_roots: Optional[int] = None,
) -> Tuple[np.ndarray, bool]:
    """Set each virtual pole from the states that actually populate that orbital.

        w_ia = sum_o |X^i_oa|^2

        rule='lowest' (default)   eps_eff(a) = eps_HOMO + omega_{i*},
                                  i* = lowest root with w_ia > weight_min
        rule='mean'               eps_eff(a) = eps_HOMO + <omega>_a weighted by w_ia

    'mean' is NOT convergent in the number of roots: every higher root still carries
    amplitude on the low virtuals, so the average climbs without limit toward the
    centroid of the whole excitation spectrum -- benzene's LUMO pole reads 5.52 eV
    from one root, 6.82 from five and 7.18 from eight, and naphthalene's is still
    rising at ten. 'lowest' is fixed as soon as the orbital is first reached and does
    not move when further roots are added, which is also the closer reading of "the
    energy of this orbital when an electron is put in it".

    A TD root is a state, not an orbital, so there is in general no root that
    "belongs" to LUMO+i; asking instead which states populate each virtual is
    well defined whatever the roots mix. It is also symmetry-safe: virtuals
    related by a symmetry operation carry equal weight in every root (or in every
    member of a degenerate pair of roots), so they receive equal poles. Indexing
    roots to orbitals does not, and splits them -- on benzene it separates the
    degenerate e2u pair by 0.76 eV and breaks a D6h degeneracy that must be exact.

    Virtuals that no state populates keep their canonical energy rather than being
    assigned an unrelated omega.
    """
    omegas = _parse_excitation_energies(td_file)
    amps = _parse_excitation_amplitudes(td_file)
    if not omegas or not amps:
        print(f"  WARNING: no TD amplitudes parsed from {td_file.name} "
              f"({len(omegas)} energies, {len(amps)} amplitude sets)")
        return energies, False
    n = min(len(omegas), len(amps))
    if max_roots is not None and max_roots > 0:
        n = min(n, max_roots)
    composite = energies.copy()
    print(f"\n{'=' * 60}")
    print("AMPLITUDE-WEIGHTED TD POLES")
    print(f"{'=' * 60}")
    print(f"  source: {td_file.name}   roots used: {n}")
    print(f"  E_HOMO = {float(energies[homo_idx]):.6f} H")
    print(f"  rule: {rule}" + (f" (w > {weight_min})" if rule == "lowest" else ""))
    touched = 0
    for a in range(lumo_idx, min(window_end, len(composite) - 1) + 1):
        if rule == "lowest":
            lo = [i for i in range(n) if amps[i].get(a, 0.0) > weight_min]
            if not lo:
                print(f"  LUMO+{a - lumo_idx}: no state populates it above "
                      f"w={weight_min}, keeping {float(energies[a]):.6f} H")
                continue
            om, note = omegas[lo[0]], f"Root{lo[0] + 1} (w={amps[lo[0]][a]:.3f})"
        else:
            num = sum(amps[i].get(a, 0.0) * omegas[i] for i in range(n))
            den = sum(amps[i].get(a, 0.0) for i in range(n))
            if den <= 0:
                print(f"  LUMO+{a - lumo_idx}: no state populates it, keeping "
                      f"{float(energies[a]):.6f} H")
                continue
            om, note = num / den, f"<omega> over weight {den:.3f}"
        composite[a] = float(energies[homo_idx]) + om
        touched += 1
        print(f"  LUMO+{a - lumo_idx}: omega = {om:.6f} H from {note}"
              f"  ->  {composite[a]:.6f} H  (canonical {float(energies[a]):.6f})")
    print(f"  {touched} of {window_end - lumo_idx + 1} virtuals in the window re-anchored")
    return composite, touched > 0


def apply_rooted_approach(
    energies: np.ndarray,
    lumo_idx: int,
    window_end: int,
    rooted_dir: Path,
) -> Tuple[np.ndarray, bool]:
    """Replace virtual orbital energies using rooted TD-DFT approach.

    For each virtual orbital i in the window:
        eps_eff(LUMO+i) = eps_HOMO + omega_{i+1}

    where omega is parsed from Root{i}_*.out files in rooted_dir.

    Args:
        energies:   1-D orbital energy array (modified copy returned)
        lumo_idx:   0-based LUMO index
        window_end: last orbital index in the MO window
        rooted_dir: directory containing Root{i}_*.out files

    Returns:
        (modified_energies, was_applied)
    """
    n_roots = window_end - lumo_idx + 1
    if n_roots <= 0:
        return energies, False

    # Find Root output files (.out for ORCA, .log for Gaussian)
    root_files: List[Optional[Path]] = []
    for i in range(1, n_roots + 1):
        matches = sorted(
            f for f in list(rooted_dir.glob("*.out")) + list(rooted_dir.glob("*.log"))
            if f.name.lower().startswith(f'root{i}_')
        )
        root_files.append(matches[0] if matches else None)

    if all(f is None for f in root_files):
        return energies, False

    found = [(i + 1, f) for i, f in enumerate(root_files) if f is not None]
    missing = [i + 1 for i, f in enumerate(root_files) if f is None]

    print(f"\n{'=' * 60}")
    print("ROOTED TD-DFT APPROACH")
    print(f"{'=' * 60}")
    print(f"+ Found {len(found)}/{n_roots} Root output files:")
    for idx, f in found:
        print(f"  Root{idx}: {f.name}")
    if missing:
        print(f"x Missing: {', '.join(f'Root{i}' for i in missing)}")
        print("  (keeping base TD energy for missing orbitals)")

    # Parse excitation energies from the first valid Root file
    exc_energies: List[float] = []
    for rf in root_files:
        if rf is not None:
            parsed = _parse_excitation_energies(rf)
            if parsed and any(e > 0 for e in parsed):
                exc_energies = parsed
                print(f"  Excitation energies from: {rf.name}")
                break

    if not exc_energies:
        print("  WARNING: No excitation energies found — cannot apply rooted approach")
        return energies, False

    homo_energy = float(energies[lumo_idx - 1])
    print(f"  E_HOMO = {homo_energy:.6f} H")
    print(f"  Using eps_eff(LUMO+i) = E_HOMO + omega_i")

    composite = energies.copy()
    for i in range(n_roots):
        virtual_idx = lumo_idx + i
        if virtual_idx >= len(composite):
            break
        if i < len(exc_energies):
            eff_energy = homo_energy + exc_energies[i]
            composite[virtual_idx] = eff_energy
            print(f"  Root{i+1}: orbital {virtual_idx} (LUMO+{i}) "
                  f"energy = {eff_energy:.6f} H  "
                  f"(base: {float(energies[virtual_idx]):.6f} H)")
        else:
            print(f"  Root{i+1}: no excitation energy available, keeping base")

    print("+ Composite orbital energies built")
    return composite, True


def main():
    ap = argparse.ArgumentParser(
        description='HERMES G_rs from Checkpoint — compute G_rs with arbitrary MO windows'
    )
    ap.add_argument('--checkpoint', '-c', type=str, default='hermes_nao_checkpoint.npz',
                    help='Path to .npz checkpoint (default: hermes_nao_checkpoint.npz)')
    ap.add_argument('--window', '-w', type=str, default=None,
                    help='MO window, e.g., "HOMO-10:LUMO+10", "0:HOMO", "all" (interactive if omitted)')
    ap.add_argument('--mo-indices', type=str, default=None,
                    help='Specific MO indices (comma-separated), e.g., "HOMO-2,HOMO,LUMO+1,LUMO+3" '
                         'or "459,461,464,466". Overrides --window.')
    ap.add_argument('--planes', nargs='+', default=None,
                    choices=['XY', 'YZ', 'XZ', 'SHELL_SUM', 'P_SUM'],
                    help='Planes to compute (interactive if omitted)')
    ap.add_argument('--family', type=str, default=None,
                    help='Orbital family: any combination of s, p, d '
                         '(e.g. "p", "sp", "pd", "spd", "sd"). Interactive if omitted.')
    ap.add_argument('--spin', type=str, default=None,
                    choices=['alpha', 'beta', 'both'],
                    help='Spin channel for unrestricted (interactive if omitted)')
    ap.add_argument('--threshold', '-t', type=float, default=None,
                    help='|G_rs| threshold (interactive if omitted)')
    ap.add_argument('--ef', type=float, default=None,
                    help='Custom Fermi energy in Hartree (default: the orbital midgap '
                         '(e_HOMO + e_LUMO)/2, or the optical midgap e_HOMO + omega_1/2 '
                         'with --td-poles and the spectral rule)')
    ap.add_argument('--ef-optical', action='store_true',
                    help='E_F = e_HOMO + omega_1/2, the optical midgap (omega_1: lowest excitation '
                         'in --td-poles). This is the DEFAULT with --td-pole-rule spectral; the '
                         'flag is kept for explicitness. With --qpenergies and a BSE output, '
                         'e_HOMO is the quasiparticle HOMO (the BSE level).')
    ap.add_argument('--ef-ks-midgap', action='store_true',
                    help='With --td-pole-rule spectral: use the orbital midgap '
                         '(e_HOMO + e_LUMO)/2 instead of the optical midgap. The pre-2026-11-23 '
                         'behaviour, kept only to reproduce old numbers.')
    ap.add_argument('--ef-alpha', type=float, default=None,
                    help='Custom alpha Fermi energy in Hartree')
    ap.add_argument('--ef-beta', type=float, default=None,
                    help='Custom beta Fermi energy in Hartree')
    ap.add_argument('--output-prefix', '-o', type=str, default=None,
                    help='Output file prefix (default: derived from directory)')
    ap.add_argument('--output-dir', type=str, default=None,
                    help='Output directory (default: current directory)')
    ap.add_argument('--occupation-aware', action='store_true',
                    help='Skip MOs with zero occupation in occupied range (fixes non-aufbau)')
    ap.add_argument('--td-poles', type=str, default=None,
                    help='TD-DFT output (Gaussian .log, ORCA .out, Turbomole escf.out). '
                         'Every configuration (i,o,a) gives a pole at eps_o + omega_i with '
                         'weight X^2 - Y^2, and each virtual takes the effective energy of '
                         'the weight-normalised sum over states (--td-pole-rule spectral). '
                         'With a BSE output and --qpenergies, eps_o is the quasiparticle '
                         'energy. For Turbomole, the complete vectors are read from sing_a '
                         'beside escf.out unless --td-amp-min is set. E_F defaults to the '
                         'optical midgap. Takes precedence over the legacy Root-file rule.')
    ap.add_argument('--td-pole-rule', choices=['spectral', 'lowest', 'mean'], default='spectral',
                    help="With --td-poles: 'spectral' (default) is Eq. (norm), the "
                         "weight-normalised sum over states -- degeneracy-safe and "
                         "convergent; 'lowest' takes omega of the "
                         "lowest state that populates each virtual above --td-weight-min; "
                         "'mean' takes the |X|^2-weighted average over all states, which "
                         "does not converge in the number of roots.")
    ap.add_argument('--td-amp-min', type=float, default=0.0,
                    help="With --td-pole-rule spectral: keep only configurations whose "
                         "|X|^2 is at least this fraction of the largest in their own "
                         "root. The three programs print to different thresholds, so a "
                         "common relative cut is what makes their configuration sets "
                         "identical and the comparison a test of the reader.")
    ap.add_argument('--td-weight-floor', type=float, default=0.01,
                    help="With --td-pole-rule spectral: rebuild a virtual's denominator only if the "
                         "weight it collects exceeds this FRACTION of the largest weight "
                         "in the window (default 0.01). Relative because the absolute "
                         "weight scale is a per-program normalisation convention and the "
                         "programs print amplitudes above different thresholds.")
    ap.add_argument('--td-max-roots', type=int, default=None,
                    help="Use only the lowest N roots of the TD output. The lowest N "
                         "roots of a longer run are identical to an N-root run "
                         "(Davidson converges from the bottom), so this reproduces a "
                         "shorter calculation exactly and is how the N-convergence of "
                         "--td-pole-rule spectral is studied.")
    ap.add_argument('--td-weight-min', type=float, default=0.05,
                    help="Minimum |X|^2 weight for a state to count as populating a "
                         "virtual under --td-pole-rule lowest (default 0.05).")
    ap.add_argument('--rooted-dir', type=str, default=None,
                    help='Directory with Root{i}_*.out files for rooted TD-DFT '
                         '(auto-detects in cwd if omitted)')
    ap.add_argument('--no-rooted', action='store_true',
                    help='Disable rooted auto-detection')
    ap.add_argument('--excitation-energies', type=str, default=None,
                    help='Explicit excitation energies in eV (comma-separated), '
                         'e.g. "4.013,4.246,5.327". Bypasses Root file parsing.')
    ap.add_argument('--decompose', type=str, default=None,
                    choices=['axis'],
                    help='Decomposition mode: "axis" for true chemical σ/π/δ '
                         '(projects s/p/d orbitals onto the internuclear axis per pair)')
    ap.add_argument('--valence-selection', choices=['auto','tier','occupancy'], default='auto',
                    help="how the G_rs step picks valence NAOs: 'tier' uses the "
                         "core/valence/Rydberg classification the NAO construction "
                         "computed (correct); 'occupancy' thresholds the raw occupancy "
                         "at --val-threshold (legacy); 'auto' (default) uses tiers when "
                         "the checkpoint carries them and falls back with a warning.")
    ap.add_argument('--val-threshold', type=float, default=0.1, metavar='OCC',
                    help="occupancy cut (electrons) admitting an NAO as valence, used "
                         "only by --valence-selection occupancy (or by 'auto' when the "
                         "checkpoint carries no tiers). Default 0.1, which is the "
                         "historical HERMES value; change it only to reproduce an "
                         "older result.")
    ap.add_argument('--qpenergies', type=str, default=None,
                    help='Path to Turbomole qpenergies.dat (from GW calculation). '
                         'Replaces KS eigenvalues with GW quasiparticle energies.')
    args = ap.parse_args()
    # P_SUM is the pre-2026-09-17 name for SHELL_SUM; accept it silently so
    # existing scripts and result directories keep working.
    if getattr(args, 'planes', None) and 'P_SUM' in args.planes:
        print("  !!  P_SUM is the former name of SHELL_SUM; reading it as SHELL_SUM.\n"
              "      Output is written as *_SHELL_SUM.txt, NOT *_P_SUM.txt -- a script\n"
              "      that regenerates and then reads back *_P_SUM.txt will read a stale file.")
    if getattr(args, 'planes', None):
        args.planes = ['SHELL_SUM' if p == 'P_SUM' else p for p in args.planes]


    print("=" * 70)
    print("HERMES G_rs FROM CHECKPOINT — Stage 2: Fast G_rs Computation")
    print("=" * 70)

    # --- Load checkpoint ---
    print(f"\nLoading checkpoint: {args.checkpoint}")
    arrays, meta = load_checkpoint(args.checkpoint)

    is_unrestricted = meta['is_unrestricted']
    n_atoms = meta['n_atoms']
    homo_alpha = meta['homo_idx_alpha']
    homo_beta = meta['homo_idx_beta']
    lumo_alpha = meta['lumo_idx_alpha']
    lumo_beta = meta['lumo_idx_beta']
    n_occ_alpha = meta['n_occ_alpha']
    n_occ_beta = meta['n_occ_beta']

    # MO coefficient arrays
    mo_in_nao_alpha = arrays['mo_in_nao_alpha']
    mo_in_nao_beta = arrays['mo_in_nao_beta']
    nao_occ_alpha = arrays['nao_occ_alpha']
    nao_occ_beta = arrays['nao_occ_beta']

    # Energies: prefer full_energies (covers all MOs) if available
    if 'full_energies_alpha' in arrays:
        energies_alpha = arrays['full_energies_alpha']
        energies_beta = arrays['full_energies_beta']
    else:
        energies_alpha = arrays['mo_energies_alpha']
        energies_beta = arrays['mo_energies_beta']

    # --- GW quasiparticle energy substitution ---
    if args.qpenergies:
        print(f"\n  Loading GW quasiparticle energies: {args.qpenergies}")
        qp = parse_qpenergies(args.qpenergies)
        n_qp = len(qp)
        n_ks = len(energies_alpha)
        n_replace = min(n_qp, n_ks)
        print(f"    QP energies available: {n_qp} orbitals")
        if homo_alpha < n_qp:
            ks_homo = energies_alpha[homo_alpha] * HA_TO_EV
            qp_homo = qp[homo_alpha] * HA_TO_EV
            ks_lumo = energies_alpha[lumo_alpha] * HA_TO_EV if lumo_alpha < n_ks else float('nan')
            qp_lumo = qp[lumo_alpha] * HA_TO_EV if lumo_alpha < n_qp else float('nan')
            print(f"    HOMO: KS = {ks_homo:.3f} eV → QP = {qp_homo:.3f} eV "
                  f"(Δ = {qp_homo - ks_homo:+.3f} eV)")
            print(f"    LUMO: KS = {ks_lumo:.3f} eV → QP = {qp_lumo:.3f} eV "
                  f"(Δ = {qp_lumo - ks_lumo:+.3f} eV)")
            print(f"    KS gap:  {ks_lumo - ks_homo:.3f} eV")
            print(f"    QP gap:  {qp_lumo - qp_homo:.3f} eV")
        energies_alpha[:n_replace] = qp[:n_replace]
        energies_beta[:n_replace] = qp[:n_replace]
        print(f"    Replaced {n_replace} eigenvalues with QP energies")

    n_mo_alpha = len(energies_alpha)
    n_mo_beta = len(energies_beta)

    # Reconstruct AO basis
    ao_basis = rebuild_ao_basis(meta['ao_basis'])

    # Reconstruct atoms
    atoms = [AtomData(**a) for a in meta['atoms']]

    print(f"  Atoms: {n_atoms}")
    print(f"  Unrestricted: {is_unrestricted}")
    if is_unrestricted:
        print(f"  Alpha: HOMO={homo_alpha}, LUMO={lumo_alpha}, {n_mo_alpha} MOs, "
              f"coeffs for {mo_in_nao_alpha.shape[1]} MOs")
        print(f"  Beta:  HOMO={homo_beta}, LUMO={lumo_beta}, {n_mo_beta} MOs, "
              f"coeffs for {mo_in_nao_beta.shape[1]} MOs")
    else:
        print(f"  HOMO={homo_alpha}, LUMO={lumo_alpha}, {n_mo_alpha} MOs")

    # --- Configure parameters (interactive or from CLI) ---
    axis_mode = args.decompose == 'axis'

    # Planes
    if axis_mode:
        planes = ['axis']
        print(f"\nAxis-projected σ/π mode — rotation-invariant (no plane selection)")
    elif args.planes:
        planes = args.planes
        if 'SHELL_SUM' in planes:
            print(SHELL_SUM_WARNING)
    else:
        planes = interactive_plane()
    if not axis_mode:
        print(f"\nPlanes: {', '.join(planes)}")

    # Orbital family
    if axis_mode:
        family = 'spd'
        print(f"Axis σ/π/δ: s+p+d family (s→σ, p∥axis→σ, p⊥axis→π, d→σ/π/δ via Wigner D²)")
    elif args.family:
        family = ''.join(c for c in 'spd' if c in args.family.lower())
        if not family:
            print(f"Invalid --family '{args.family}'. Use any combination of s, p, d.")
            sys.exit(1)
    else:
        family = interactive_family()
    if not axis_mode:
        family_label = '+'.join(family)
        print(f"Family: {family_label}")

    # MO window or specific indices
    mo_indices_alpha = None
    mo_indices_beta = None

    if args.mo_indices:
        # Specific MO indices mode — overrides --window
        mo_indices_alpha = parse_mo_indices(args.mo_indices, homo_alpha, lumo_alpha, n_mo_alpha)
        if is_unrestricted:
            mo_indices_beta = parse_mo_indices(args.mo_indices, homo_beta, lumo_beta, n_mo_beta)
        else:
            mo_indices_beta = mo_indices_alpha
        # Set window to span for rooted/E_F purposes
        window_alpha = (min(mo_indices_alpha), max(mo_indices_alpha))
        window_beta = (min(mo_indices_beta), max(mo_indices_beta))
        print(f"\nSpecific MO indices:")
        print(f"  Alpha: {mo_indices_alpha} ({len(mo_indices_alpha)} MOs)")
        if is_unrestricted:
            print(f"  Beta:  {mo_indices_beta} ({len(mo_indices_beta)} MOs)")
    elif args.window:
        window_alpha = parse_window(args.window, homo_alpha, lumo_alpha, n_mo_alpha)
        window_beta = parse_window(args.window, homo_beta, lumo_beta, n_mo_beta)
    else:
        print(f"\n--- Alpha window ---")
        window_alpha = interactive_window(homo_alpha, lumo_alpha, n_mo_alpha)
        if is_unrestricted:
            print(f"\n--- Beta window ---")
            use_same = input("Use same window offset for beta? (Y/n): ").strip().lower()
            if use_same in ('', 'y', 'yes'):
                # Apply same offset from HOMO
                offset_start = window_alpha[0] - homo_alpha
                offset_end = window_alpha[1] - lumo_alpha
                window_beta = (
                    max(0, homo_beta + offset_start),
                    min(n_mo_beta - 1, lumo_beta + offset_end),
                )
                print(f"  Beta window: MOs {window_beta[0]} to {window_beta[1]}")
            else:
                window_beta = interactive_window(homo_beta, lumo_beta, n_mo_beta)
        else:
            window_beta = window_alpha

    # Check window doesn't exceed stored coefficients
    max_coeff_alpha = mo_in_nao_alpha.shape[1] - 1
    max_coeff_beta = mo_in_nao_beta.shape[1] - 1
    if window_alpha[1] > max_coeff_alpha:
        print(f"\n  WARNING: Alpha window end {window_alpha[1]} exceeds stored coefficients "
              f"({max_coeff_alpha}). Clamping.")
        window_alpha = (window_alpha[0], max_coeff_alpha)
        if mo_indices_alpha:
            mo_indices_alpha = [i for i in mo_indices_alpha if i <= max_coeff_alpha]
    if window_beta[1] > max_coeff_beta:
        print(f"\n  WARNING: Beta window end {window_beta[1]} exceeds stored coefficients "
              f"({max_coeff_beta}). Clamping.")
        window_beta = (window_beta[0], max_coeff_beta)
        if mo_indices_beta:
            mo_indices_beta = [i for i in mo_indices_beta if i <= max_coeff_beta]

    # Spin channel
    if is_unrestricted:
        if args.spin:
            spin_channels = [args.spin] if args.spin != 'both' else ['alpha', 'beta']
        else:
            print(f"\nSPIN CHANNEL:")
            print(f"  1) Alpha only")
            print(f"  2) Beta only")
            print(f"  3) Both (default)")
            choice = input("Select (1-3, default 3): ").strip()
            if choice == '1':
                spin_channels = ['alpha']
            elif choice == '2':
                spin_channels = ['beta']
            else:
                spin_channels = ['alpha', 'beta']
    else:
        spin_channels = ['restricted']

    # --- TD-DFT poles from a linear-response calculation ---
    # The canonical Fermi level is taken BEFORE any substitution: the spectral form
    # (Eq. norm) builds its effective energies from E_F, so deriving E_F from those
    # same energies afterwards would be circular. ef_canonical is therefore also the
    # E_F used in the G_rs sum for --td-pole-rule spectral, unless the user set --ef.
    rooted_applied = False
    spectral_applied = False
    ef_canonical = float(
        (energies_alpha[homo_alpha] + energies_alpha[lumo_alpha]) / 2.0)
    # The E_F that builds the spectral effective energies must be the one the G_rs sum
    # is then evaluated at. Before 2026-11-23 --ef changed only the sum, so a run with
    # --ef built its effective energies at the midgap and summed at another E_F.
    #
    # Spectral rule (TD-DFT or BSE): E_F is the OPTICAL midgap, e_HOMO + omega_1/2 --
    # halfway between the highest hole and the lowest particle pole e_HOMO + omega_1 of
    # the construction itself. It reduces to the orbital midgap when the kernel vanishes
    # (omega_1 -> e_LUMO - e_HOMO) and is not circular, since omega_1 is read from the
    # response output, not from the effective energies. Default since 2026-11-23; the
    # Kohn-Sham midgap used before placed E_F against a LUMO that is not part of the
    # response spectrum (--ef-ks-midgap restores it, for comparison only).
    ef_canonical_beta = None
    _spectral = bool(args.td_poles) and args.td_pole_rule == 'spectral'
    if args.ef_optical and not args.td_poles:
        raise SystemExit("--ef-optical needs --td-poles (the lowest excitation sets E_F)")
    if _spectral and not args.ef_ks_midgap and args.ef is None:
        _om = _parse_excitation_energies(Path(args.td_poles))
        if not _om:
            raise SystemExit(f"no excitation energies in {args.td_poles} to set the optical E_F")
        ef_canonical = float(energies_alpha[homo_alpha] + _om[0] / 2.0)
        if args.ef_alpha is not None:
            ef_canonical = float(args.ef_alpha)
        print(f"\n  Optical-midgap E_F: e_HOMO {energies_alpha[homo_alpha] * HA_TO_EV:.3f} eV "
              f"+ omega_1/2 ({_om[0] * HA_TO_EV:.3f}/2 eV) = {ef_canonical * HA_TO_EV:.4f} eV")
        if is_unrestricted:
            ef_canonical_beta = (float(args.ef_beta) if args.ef_beta is not None else
                                 float(energies_beta[homo_beta] + _om[0] / 2.0))
            print(f"  Optical-midgap E_F (beta): {ef_canonical_beta * HA_TO_EV:.4f} eV")
        else:
            args.ef = ef_canonical
    elif args.ef is not None and not is_unrestricted:
        ef_canonical = float(args.ef)
    if args.td_poles:
        tdf = Path(args.td_poles)
        if not tdf.exists():
            raise SystemExit(f"--td-poles: file not found: {tdf}")
        if args.td_pole_rule == 'spectral':
            energies_alpha, ok_a = apply_spectral_poles(
                energies_alpha, homo_alpha, lumo_alpha, window_alpha[1], tdf,
                ef=ef_canonical, max_roots=args.td_max_roots,
                weight_floor=args.td_weight_floor, amp_min=args.td_amp_min,
                spin='alpha' if is_unrestricted else None)
            if is_unrestricted:
                if ef_canonical_beta is None:
                    ef_canonical_beta = float(
                        (energies_beta[homo_beta] + energies_beta[lumo_beta]) / 2.0)
                energies_beta, _ = apply_spectral_poles(
                    energies_beta, homo_beta, lumo_beta, window_beta[1], tdf,
                    ef=ef_canonical_beta, max_roots=args.td_max_roots,
                    weight_floor=args.td_weight_floor, amp_min=args.td_amp_min,
                    spin='beta')
            else:
                energies_beta = energies_alpha.copy()
            spectral_applied = ok_a
        else:
            energies_alpha, ok_a = apply_amplitude_weighted_poles(
                energies_alpha, homo_alpha, lumo_alpha, window_alpha[1], tdf,
                rule=args.td_pole_rule, weight_min=args.td_weight_min,
                max_roots=args.td_max_roots)
            if is_unrestricted:
                energies_beta, _ = apply_amplitude_weighted_poles(
                    energies_beta, homo_beta, lumo_beta, window_beta[1], tdf,
                    rule=args.td_pole_rule, weight_min=args.td_weight_min,
                    max_roots=args.td_max_roots)
            else:
                energies_beta = energies_alpha.copy()
        rooted_applied = ok_a
    elif args.excitation_energies:
        eV_to_Ha = 1.0 / 27.211386
        exc_eV = [float(x.strip()) for x in args.excitation_energies.split(',')]
        exc_Ha = [e * eV_to_Ha for e in exc_eV]
        print(f"\n{'=' * 60}")
        print("ROOTED TD-DFT — EXPLICIT EXCITATION ENERGIES")
        print(f"{'=' * 60}")
        # Applied PER SPIN. Each channel has its own HOMO energy and LUMO index, so a
        # composite built from alpha and copied to beta gives the beta channel alpha's
        # spectrum -- silently harmless for closed shells, badly wrong for open ones.
        # (Bug fixed 2026-08-27; the Root-file branch below was already per-spin.)
        def _composite(energies, lumo_idx, label):
            homo_energy = float(energies[lumo_idx - 1])
            print(f"  [{label}] E_HOMO = {homo_energy:.6f} H")
            comp = energies.copy()
            for i, omega in enumerate(exc_Ha):
                virtual_idx = lumo_idx + i
                if virtual_idx >= len(comp):
                    break
                eff = homo_energy + omega
                comp[virtual_idx] = eff
                print(f"    [{label}] Root{i+1}: ω = {exc_eV[i]:.4f} eV → "
                      f"ε_eff = {eff:.6f} H (base: {float(energies[virtual_idx]):.6f} H)")
            return comp

        energies_alpha = _composite(energies_alpha, lumo_alpha, "alpha")
        if is_unrestricted:
            energies_beta = _composite(energies_beta, lumo_beta, "beta")
        else:
            energies_beta = energies_alpha.copy()
        rooted_applied = True
        print("+ Composite orbital energies built from explicit excitation energies")
    elif not args.no_rooted:
        rooted_dir = Path(args.rooted_dir) if args.rooted_dir else Path.cwd()
        # Apply to alpha energies using alpha window end
        energies_alpha, rooted_alpha = apply_rooted_approach(
            energies_alpha, lumo_alpha, window_alpha[1], rooted_dir)
        # Apply to beta energies using beta window end
        energies_beta, rooted_beta = apply_rooted_approach(
            energies_beta, lumo_beta, window_beta[1], rooted_dir)
        rooted_applied = rooted_alpha or rooted_beta

    # Fermi energy — uses rooted LUMO if rooted was applied
    homo_e_alpha = energies_alpha[homo_alpha]
    lumo_e_alpha = energies_alpha[lumo_alpha]
    ef_alpha_default = (homo_e_alpha + lumo_e_alpha) / 2.0

    if spectral_applied:
        # Eq. (norm) is defined at the canonical E_F; see apply_spectral_poles().
        ef_alpha_default = ef_canonical
    if is_unrestricted:
        homo_e_beta = energies_beta[homo_beta]
        lumo_e_beta = energies_beta[lumo_beta]
        ef_beta_default = (homo_e_beta + lumo_e_beta) / 2.0
        if spectral_applied:
            ef_beta_default = ef_canonical_beta

        ef_alpha = args.ef_alpha if args.ef_alpha is not None else (args.ef if args.ef is not None else ef_alpha_default)
        ef_beta = args.ef_beta if args.ef_beta is not None else (args.ef if args.ef is not None else ef_beta_default)

        print(f"\nFermi energy{' (optical midgap, spectral poles)' if spectral_applied else (' (using rooted LUMO)' if rooted_applied else '')}:")
        print(f"  Alpha: {ef_alpha:.10f} H ({ef_alpha * HA_TO_EV:.4f} eV)")
        print(f"  Beta:  {ef_beta:.10f} H ({ef_beta * HA_TO_EV:.4f} eV)")
    else:
        ef_alpha = args.ef if args.ef is not None else ef_alpha_default
        ef_beta = ef_alpha
        print(f"\nFermi energy{' (spectral poles)' if spectral_applied else (' (using rooted LUMO)' if rooted_applied else '')}: "
              f"{ef_alpha:.10f} H ({ef_alpha * HA_TO_EV:.4f} eV)")

    # Threshold
    if args.threshold is not None:
        threshold = args.threshold
    else:
        thr_input = input(f"\nG_rs threshold (default 0.001): ").strip()
        threshold = float(thr_input) if thr_input else 0.001
    print(f"Threshold: {threshold}")

    # Output
    if args.output_prefix:
        output_prefix = args.output_prefix
    else:
        # Derive from directory name
        cwd = Path.cwd()
        parent = cwd.parent
        if parent.name == "turbomole":
            output_prefix = parent.parent.name + "_turbo"
        else:
            output_prefix = parent.name + "_turbo"

    output_dir = Path(args.output_dir) if args.output_dir else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)

    occupation_aware = args.occupation_aware
    if occupation_aware:
        print(f"\nOccupation-aware mode: ON (skipping non-aufbau empty MOs)")

    # --- Organize coefficients ---
    print(f"\nOrganizing NAO coefficients by atom...")
    t0 = time.time()
    # A key can be present and still carry nothing: the save scripts default to
    # np.zeros(0, dtype=np.int8) when a reader supplied no tiers, and a zero-length
    # array passed to organize_coefficients indexes out of bounds on the first NAO --
    # a traceback far from the cause. Treat empty as absent and derive instead.
    def _stored(key):
        a = arrays[key] if key in arrays else None
        return a if a is not None and getattr(a, 'size', 0) else None

    tiers_alpha = _stored('nao_tiers_alpha')
    tiers_beta  = _stored('nao_tiers_beta')
    if tiers_alpha is None or tiers_beta is None:
        # Checkpoint predates tier storage; the classification is recoverable from the
        # AO basis and occupancies alone, so derive it rather than fall back silently.
        try:
            from compute_nao_from_turbomole import derive_nao_tiers
            # derive BOTH: a file carrying only one channel's tiers would otherwise
            # filter alpha by tier and beta by the occupancy cut, which is exactly the
            # uncontrolled comparison the shared NAO basis exists to prevent
            tiers_alpha = derive_nao_tiers(ao_basis, nao_occ_alpha)
            tiers_beta  = derive_nao_tiers(ao_basis, nao_occ_beta)
            print("   NAO tiers derived from the checkpoint (not stored, or stored empty).")
        except Exception as _e:
            print(f"   Could not derive NAO tiers ({_e}); valence selection falls back.")
    coeffs_alpha = organize_coefficients(mo_in_nao_alpha, nao_occ_alpha, ao_basis,
                                         nao_tiers=tiers_alpha, selection=args.valence_selection,
                                         val_threshold=args.val_threshold)
    coeffs_beta = organize_coefficients(mo_in_nao_beta, nao_occ_beta, ao_basis,
                                        nao_tiers=tiers_beta, selection=args.valence_selection,
                                        val_threshold=args.val_threshold)
    print(f"  Done in {time.time() - t0:.1f} s")
    print(f"  Alpha: {len(coeffs_alpha)} atoms with valence p/d orbitals")
    print(f"  Beta:  {len(coeffs_beta)} atoms with valence p/d orbitals")

    # Build occupation arrays for occupation-aware mode
    occ_array_alpha = build_occupation_array(n_occ_alpha, len(energies_alpha))
    occ_array_beta = build_occupation_array(n_occ_beta, len(energies_beta))

    # --- Compute G_rs ---
    print(f"\n{'=' * 70}")
    print(f"COMPUTING GREEN'S FUNCTION VALUES")
    print(f"{'=' * 70}")

    if axis_mode:
        decompose = True
        active_channels = ['σ', 'π', 'δ']
    else:
        decompose = len(family) > 1
        active_channels = [ch for ch in 'spd' if ch in family]
    n_pairs = n_atoms * (n_atoms - 1) // 2

    for plane in planes:
        if axis_mode:
            orbital_types = ['s', 'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2']
            print(f"\n{'─' * 70}")
            print(f"AXIS-PROJECTED σ/π/δ DECOMPOSITION")
            print(f"  σ = s + p∥(bond axis) + d(m=0)")
            print(f"  π = p⊥(bond axis) + d(|m|=1)")
            print(f"  δ = d(|m|=2)")
            print(f"{'─' * 70}")
        else:
            orbital_types = get_orbital_types(plane, family)
            if len(planes) > 1:
                print(f"\n{'─' * 70}")
                print(f"PLANE: {plane}  orbitals: {', '.join(orbital_types)}")
                print(f"{'─' * 70}")

        channel_types_for_plane = {}
        if decompose and not axis_mode:
            for ch in active_channels:
                channel_types_for_plane[ch] = PLANE_ORBITAL_MAP[plane][ch]

        for spin in spin_channels:
            if spin == 'alpha' or spin == 'restricted':
                coeffs_spin = coeffs_alpha
                energies_spin = energies_alpha
                ef_spin = ef_alpha
                window = window_alpha
                occ_spin = occ_array_alpha
                mo_idx = mo_indices_alpha
            else:
                coeffs_spin = coeffs_beta
                energies_spin = energies_beta
                ef_spin = ef_beta
                window = window_beta
                occ_spin = occ_array_beta
                mo_idx = mo_indices_beta

            spin_label = spin.upper() if spin != 'restricted' else 'RESTRICTED'
            if mo_idx is not None:
                print(f"\n  {spin_label} spin, specific MOs {mo_idx} "
                      f"({len(mo_idx)} MOs)...")
            else:
                print(f"\n  {spin_label} spin, window MOs {window[0]}-{window[1]} "
                      f"({window[1] - window[0] + 1} MOs)...")

            t0 = time.time()
            results = []

            for i, atom1 in enumerate(atoms):
                for j in range(i + 1, len(atoms)):
                    atom2 = atoms[j]

                    if axis_mode:
                        pos1 = np.array([atom1.x, atom1.y, atom1.z])
                        pos2 = np.array([atom2.x, atom2.y, atom2.z])
                        d = pos2 - pos1
                        norm_d = np.linalg.norm(d)
                        if norm_d < 1e-10:
                            continue
                        e_rs = d / norm_d
                        u1_ax, u2_ax = perp_basis(e_rs)
                        sigma, pi, delta = compute_grs_axis_decompose(
                            atom1_num=atom1.number, atom2_num=atom2.number,
                            coeffs_spin=coeffs_spin, ef=ef_spin,
                            energies=energies_spin,
                            start_idx=window[0], end_idx=window[1],
                            e_rs=e_rs, u1=u1_ax, u2=u2_ax,
                            occupation_aware=occupation_aware,
                            occupations=occ_spin,
                            mo_indices=mo_idx,
                        )
                        if sigma is not None:
                            grs = sigma + pi + delta
                            channels = {'σ': sigma, 'π': pi, 'δ': delta}
                        else:
                            grs = None
                            channels = {}
                    else:
                        grs_kwargs = dict(
                            atom1_num=atom1.number, atom2_num=atom2.number,
                            coeffs_spin=coeffs_spin, ef=ef_spin,
                            energies=energies_spin,
                            start_idx=window[0], end_idx=window[1],
                            abs_per_type=(plane == 'SHELL_SUM'),
                            occupation_aware=occupation_aware,
                            occupations=occ_spin,
                            mo_indices=mo_idx,
                        )

                        if decompose:
                            channels = {}
                            for ch, ch_types in channel_types_for_plane.items():
                                ch_grs = compute_grs_per_spin(
                                    orbital_types=ch_types, **grs_kwargs)
                                if ch_grs is not None:
                                    channels[ch] = ch_grs
                            grs = sum(channels.values()) if channels else None
                        else:
                            grs = compute_grs_per_spin(
                                orbital_types=orbital_types, **grs_kwargs)
                            channels = {}

                    if grs is not None and abs(grs) >= threshold:
                        dist = atom1.distance_to(atom2)
                        results.append((atom1.number, atom2.number, grs, dist, channels))

            results.sort(key=lambda x: abs(x[2]), reverse=True)
            elapsed = time.time() - t0

            print(f"  {len(results)} pairs above threshold ({elapsed:.1f} s)")

            write_results(
                results, plane, spin, ef_spin, window,
                homo_alpha if spin in ('alpha', 'restricted') else homo_beta,
                lumo_alpha if spin in ('alpha', 'restricted') else lumo_beta,
                n_mo_alpha if spin in ('alpha', 'restricted') else n_mo_beta,
                threshold, orbital_types, family, output_prefix, output_dir,
                is_unrestricted, occupation_aware,
                rooted=rooted_applied,
                mo_indices=mo_idx,
                decompose=decompose,
                active_channels=active_channels,
            )

            if results:
                print(f"  Top 5:")
                for a1, a2, grs, dist, channels in results[:5]:
                    line = f"    {a1:5d}-{a2:5d}: G_rs={grs:12.6f}, dist={dist:8.3f} A"
                    if channels:
                        parts = []
                        for ch in active_channels:
                            if ch in channels:
                                pct = channels[ch] / grs * 100 if abs(grs) > 1e-15 else 0.0
                                parts.append(f"{ch}={channels[ch]:+.4f} ({pct:+.0f}%)")
                        line += f"  [{' '.join(parts)}]"
                    print(line)

    print(f"\n{'=' * 70}")
    print(f"CALCULATION COMPLETE")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
