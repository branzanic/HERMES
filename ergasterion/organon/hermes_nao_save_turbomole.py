#!/usr/bin/env python3
"""
HERMES NAO Save — Stage 1 of the two-stage HERMES pipeline.

Computes Natural Atomic Orbitals from Turbomole output and saves a checkpoint
file (.npz + .json) that can be reused by hermes_grs_from_checkpoint.py for
fast G_rs computation with arbitrary MO windows.

The NAO computation is expensive (~10 min for cytochrome C, 1736 atoms) but
window-independent. Save once, reuse many times.

Usage:
    python hermes_nao_save.py                     # interactive, auto-detect files
    python hermes_nao_save.py --output nao.npz    # specify output name
    python hermes_nao_save.py --max-mo 3273       # read only first N MOs (faster)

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

# We need TurbomoleParser for geometry/control parsing, and the NAO module
# Add HERMES directory to path so imports work from any working directory
_hermes_dir = Path(__file__).resolve().parent
if str(_hermes_dir) not in sys.path:
    sys.path.insert(0, str(_hermes_dir))

from compute_greens_function_turbomole import TurbomoleParser, BOHR_TO_ANGSTROM
from compute_nao_from_turbomole import (
    compute_nao_coefficients_turbomole,
    organize_nao_coefficients_by_atom,
    parse_ecp_ncore,
    AOBasisFunction,
)


def find_turbomole_files() -> Tuple[Path, Path, Path, Optional[Path]]:
    """Auto-detect Turbomole files in current directory.

    Returns:
        (coord, control, alpha_file, beta_file)
        beta_file is None for restricted calculations.
    """
    cwd = Path.cwd()

    coord = cwd / 'coord'
    control = cwd / 'control'
    if not coord.exists():
        raise FileNotFoundError(f"coord file not found in {cwd}")
    if not control.exists():
        raise FileNotFoundError(f"control file not found in {cwd}")

    # Check UHF
    with open(control) as f:
        content = f.read()
    is_uhf = '$uhf' in content

    if is_uhf:
        alpha = cwd / 'alpha'
        beta = cwd / 'beta'
        if not alpha.exists():
            raise FileNotFoundError(f"alpha file not found in {cwd}")
        if not beta.exists():
            raise FileNotFoundError(f"beta file not found in {cwd}")
        return coord, control, alpha, beta
    else:
        mos = cwd / 'mos'
        if not mos.exists():
            raise FileNotFoundError(f"mos file not found in {cwd}")
        return coord, control, mos, None


def serialize_ao_basis(ao_basis: List[AOBasisFunction]) -> List[dict]:
    """Convert AOBasisFunction list to JSON-serializable list of dicts."""
    return [
        {
            'atom_idx': int(ao.atom_idx),
            'element': str(ao.element),
            'angular_momentum': int(ao.angular_momentum),
            'magnetic_quantum': int(ao.magnetic_quantum),
            'contraction_idx': int(ao.contraction_idx),
        }
        for ao in ao_basis
    ]


def main():
    parser = argparse.ArgumentParser(
        description='HERMES NAO Save — compute and save NAO checkpoint for fast G_rs reuse'
    )
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output checkpoint path (default: hermes_nao_checkpoint.npz)')
    parser.add_argument('--max-mo', type=int, default=None,
                        help='Read only first N MOs from file (faster for large systems; '
                             'S recovered from identity approximation when set)')
    parser.add_argument('--nao-basis', choices=['shared', 'per_spin'], default='shared',
                        help="open-shell NAO basis: one built from P_total (shared, "
                             "the default, and the only convention under which a "
                             "cross-spin G_rs comparison is basis-controlled), or one "
                             "per spin (per_spin).")
    args = parser.parse_args()

    print("=" * 70)
    print("HERMES NAO SAVE — Stage 1: Compute and Save NAO Checkpoint")
    print("=" * 70)

    # --- Detect files ---
    coord_file, control_file, alpha_file, beta_file = find_turbomole_files()
    is_unrestricted = beta_file is not None
    print(f"\nFiles detected:")
    print(f"  coord:   {coord_file}")
    print(f"  control: {control_file}")
    print(f"  alpha:   {alpha_file}")
    if beta_file:
        print(f"  beta:    {beta_file}")
    print(f"  Type:    {'Unrestricted (UHF)' if is_unrestricted else 'Restricted (RHF)'}")

    # --- Parse geometry and control ---
    tp = TurbomoleParser(
        coord_file=str(coord_file),
        control_file=str(control_file),
        alpha_file=str(alpha_file),
        beta_file=str(beta_file) if beta_file else None,
    )
    tp.parse_geometry()
    tp.parse_control()
    tp.parse_orbital_energies()

    n_atoms = len(tp.atoms)
    print(f"\nSystem: {n_atoms} atoms")

    if is_unrestricted:
        n_occ_alpha = tp.alpha_homo_idx + 1
        n_occ_beta = tp.beta_homo_idx + 1
        n_mo_alpha = len(tp.alpha_orbital_energies)
        n_mo_beta = len(tp.beta_orbital_energies)
        print(f"  Alpha: {n_occ_alpha} occupied / {n_mo_alpha} total MOs")
        print(f"  Beta:  {n_occ_beta} occupied / {n_mo_beta} total MOs")
    else:
        n_occ_alpha = tp.homo_idx + 1
        n_occ_beta = n_occ_alpha
        n_mo_alpha = len(tp.orbital_energies)
        n_mo_beta = n_mo_alpha
        print(f"  {n_occ_alpha} occupied / {n_mo_alpha} total MOs")

    # --- Compute NAOs ---
    atom_list = [(atom.element, atom.number - 1) for atom in tp.atoms]
    max_mo = args.max_mo

    # The ECP core count is not decoration: for a main-group element the minimal basis
    # under def2-ECP differs from the all-electron one, and choosing the wrong table
    # classifies the chemical valence shell as core and drops the atom from G_rs with
    # no error. It used to be parsed only for the metadata block below.
    ecp_ncore = parse_ecp_ncore(str(Path.cwd() / 'control'))
    if ecp_ncore:
        print(f"   ECP cores from control: {ecp_ncore}")

    t0 = time.time()
    nao_result = compute_nao_coefficients_turbomole(
        alpha_file=str(alpha_file),
        beta_file=str(beta_file) if beta_file else None,
        atoms=atom_list,
        n_occ_alpha=n_occ_alpha,
        n_occ_beta=n_occ_beta,
        max_mo=max_mo,
        nao_basis=args.nao_basis,
        ecp_ncore=ecp_ncore,
    )
    elapsed = time.time() - t0
    print(f"\nNAO computation took {elapsed:.1f} s")

    # --- Gather orbital energies ---
    # The NAO result contains energies for the MOs that were actually read.
    # We also store the full parser energies (which may include more MOs if
    # max_mo was not set, or fewer if the parser stopped early).
    mo_energies_alpha = np.array(nao_result['mo_energies_alpha'])
    mo_energies_beta = np.array(nao_result['mo_energies_beta'])

    # Also store the full orbital energy arrays from the parser (fast header-only parse).
    # These cover ALL MOs even when max_mo truncated the coefficient reading.
    if is_unrestricted:
        full_energies_alpha = np.array(tp.alpha_orbital_energies)
        full_energies_beta = np.array(tp.beta_orbital_energies)
    else:
        full_energies_alpha = np.array(tp.orbital_energies)
        full_energies_beta = full_energies_alpha

    # --- Build atom data for JSON ---
    atoms_json = [
        {
            'number': atom.number,
            'element': atom.element,
            'x': atom.x,
            'y': atom.y,
            'z': atom.z,
        }
        for atom in tp.atoms
    ]

    # --- Determine output path ---
    if args.output:
        npz_path = Path(args.output)
        if npz_path.suffix != '.npz':
            npz_path = npz_path.with_suffix('.npz')
    else:
        npz_path = Path.cwd() / 'hermes_nao_checkpoint.npz'

    json_path = npz_path.with_suffix('.json')

    # --- Save .npz (arrays) ---
    print(f"\nSaving checkpoint...")
    np.savez_compressed(
        npz_path,
        mo_in_nao_alpha=nao_result['mo_in_nao_alpha'],
        mo_in_nao_beta=nao_result['mo_in_nao_beta'],
        mo_energies_alpha=mo_energies_alpha,
        mo_energies_beta=mo_energies_beta,
        full_energies_alpha=full_energies_alpha,
        full_energies_beta=full_energies_beta,
        nao_occ_alpha=nao_result['nao_occupancies_alpha'],
        nao_occ_beta=nao_result['nao_occupancies_beta'],
        # Three-tier classification (0 core, 1 valence, 2 Rydberg). Stored so that
        # organize_coefficients can select valence NAOs by TIER rather than by
        # thresholding a raw occupancy. The occupancy cut is not equivalent: it admits
        # core functions whose occupancy is high (Fe 2p/3p sit near 2 e and pass a 0.1 e
        # cut though the tiering calls them core) and it rejects genuine valence
        # functions that fall below the cut. Being absolute while occupancies scale with
        # the density, it also moves an orbital across the threshold between the
        # per-spin and shared NAO conventions, which is not a physical difference.
        # An empty array means "absent"; the reader then derives the tiers instead.
        nao_tiers_alpha=nao_result.get('nao_tiers_alpha', np.zeros(0, dtype=np.int8)),
        nao_tiers_beta=nao_result.get('nao_tiers_beta', np.zeros(0, dtype=np.int8)),
    )
    npz_size = npz_path.stat().st_size / (1024 * 1024)
    print(f"  Arrays:   {npz_path.name} ({npz_size:.1f} MB)")

    # --- Save .json (metadata) ---
    ao_basis_serial = serialize_ao_basis(nao_result['ao_basis'])

    metadata = {
        'version': 1,
        'source': 'hermes_nao_save.py',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source_dir': str(Path.cwd()),
        'is_unrestricted': is_unrestricted,
        'nao_basis': args.nao_basis,
        'n_atoms': n_atoms,
        'n_ao': nao_result['mo_in_nao_alpha'].shape[0],
        'n_mo_alpha': int(nao_result['mo_in_nao_alpha'].shape[1]),
        'n_mo_beta': int(nao_result['mo_in_nao_beta'].shape[1]),
        'n_occ_alpha': n_occ_alpha,
        'n_occ_beta': n_occ_beta,
        'homo_idx_alpha': n_occ_alpha - 1,
        'homo_idx_beta': n_occ_beta - 1,
        'lumo_idx_alpha': n_occ_alpha,
        'lumo_idx_beta': n_occ_beta,
        'n_full_energies_alpha': len(full_energies_alpha),
        'n_full_energies_beta': len(full_energies_beta),
        'max_mo_used': max_mo,
        'atoms': atoms_json,
        'ao_basis': ao_basis_serial,
        'ecp': ecp_ncore,
    }

    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    json_size = json_path.stat().st_size / (1024 * 1024)
    print(f"  Metadata: {json_path.name} ({json_size:.1f} MB)")

    # --- Summary ---
    n_nao = nao_result['mo_in_nao_alpha'].shape[0]
    n_mo = nao_result['mo_in_nao_alpha'].shape[1]
    print(f"\nCheckpoint saved successfully.")
    print(f"  NAO basis size:  {n_nao}")
    print(f"  MOs stored:      {n_mo} (alpha), {nao_result['mo_in_nao_beta'].shape[1]} (beta)")
    print(f"  Full energies:   {len(full_energies_alpha)} (alpha), {len(full_energies_beta)} (beta)")
    print(f"\nUse hermes_grs_from_checkpoint.py to compute G_rs with any MO window.")


if __name__ == '__main__':
    main()
