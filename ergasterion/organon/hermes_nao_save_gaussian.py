#!/usr/bin/env python3
"""
HERMES NAO Save (Gaussian) — Stage 1 of the two-stage HERMES pipeline.

Computes Natural Atomic Orbitals from a Gaussian .fchk file and saves a checkpoint
(.npz + .json) that can be reused by hermes_grs_from_checkpoint.py for fast G_rs
computation with arbitrary MO windows.

Supports both restricted (closed-shell) and unrestricted (UHF/UKS) calculations.

Usage:
    python hermes_nao_save_gaussian.py benzene_NBO7.fchk
    python hermes_nao_save_gaussian.py benzene_NBO7.fchk -o my_checkpoint.npz

A. M. V. Branzanic — 2026
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, List

_hermes_dir = Path(__file__).resolve().parent
if str(_hermes_dir) not in sys.path:
    sys.path.insert(0, str(_hermes_dir))

from compute_nao_from_fchk import (
    compute_nao_from_fchk,
    compute_nao_from_fchk_uhf,
    is_fchk_unrestricted,
    parse_ecp_from_fchk,
    parse_fchk,
    ATOMIC_NUM_TO_SYMBOL,
)
from compute_nao_from_turbomole import AOBasisFunction


def serialize_ao_basis(ao_basis: List[AOBasisFunction]) -> List[dict]:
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
        description='HERMES NAO Save (Gaussian) — compute and save NAO checkpoint from .fchk'
    )
    parser.add_argument('fchk', type=str, help='Path to Gaussian .fchk file')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output checkpoint path (default: hermes_nao_checkpoint.npz)')
    parser.add_argument('--density', choices=['scf', 'ci', 'auto'], default='scf',
                        help="Which density the NAOs are built from. 'scf' (default) "
                             "rebuilds it from the occupied MOs — the ground-state "
                             "behaviour that reproduces all published numbers. 'ci' reads "
                             "the 'Total CI Density' block, present only when the Gaussian "
                             "route line contains density=current; for a TD(root=N) job "
                             "that is the relaxed excited-state density, giving a "
                             "state-specific NAO basis. 'auto' uses 'ci' when available.")
    parser.add_argument('--nao-basis', choices=['shared', 'per_spin'], default='shared',
                        help="open-shell NAO basis: one built from P_total (shared, "
                             "the default, and the only convention under which a "
                             "cross-spin G_rs comparison is basis-controlled), or one "
                             "per spin (per_spin).")
    args = parser.parse_args()

    print("=" * 70)
    print("HERMES NAO SAVE (GAUSSIAN) — Stage 1: Compute and Save Checkpoint")
    print("=" * 70)

    fchk_path = Path(args.fchk)
    if not fchk_path.exists():
        print(f"ERROR: File not found: {fchk_path}")
        sys.exit(1)

    # --- Detect restricted vs unrestricted, parse ECP info ---
    unrestricted = is_fchk_unrestricted(str(fchk_path))
    fchk_data = parse_fchk(str(fchk_path))
    ecp_info = parse_ecp_from_fchk(fchk_data)

    # --- Compute NAOs ---
    t0 = time.time()
    if unrestricted:
        result = compute_nao_from_fchk_uhf(str(fchk_path), density=args.density,
                                          nao_basis=args.nao_basis)
    else:
        result = compute_nao_from_fchk(str(fchk_path), density=args.density)
    elapsed = time.time() - t0
    print(f"\nNAO computation took {elapsed:.1f} s")

    ao_list = result['ao_list']
    atomic_numbers = result['atoms']
    coords_ang = result['coords_ang']
    n_atoms = len(atomic_numbers)

    if unrestricted:
        C_nao_a = result['C_nao_alpha']
        C_nao_b = result['C_nao_beta']
        energies_a = result['energies_alpha']
        energies_b = result['energies_beta']
        n_occ_a = result['n_occ_alpha']
        n_occ_b = result['n_occ_beta']
        nao_occ = result['nao_occupancies']
        n_nao, n_mo = C_nao_a.shape
        homo_a = n_occ_a - 1
        lumo_a = n_occ_a
        homo_b = n_occ_b - 1
        lumo_b = n_occ_b
    else:
        C_nao = result['C_nao']
        energies = result['energies']
        n_occ = result['n_occ']
        nao_occ = result['nao_occupancies']
        n_nao, n_mo = C_nao.shape
        homo_idx = n_occ - 1
        lumo_idx = n_occ

    # --- Build atom data for JSON ---
    atoms_json = []
    for i in range(n_atoms):
        elem = ATOMIC_NUM_TO_SYMBOL.get(int(atomic_numbers[i]), f'Z{atomic_numbers[i]}')
        atoms_json.append({
            'number': i + 1,
            'element': elem,
            'x': float(coords_ang[i, 0]),
            'y': float(coords_ang[i, 1]),
            'z': float(coords_ang[i, 2]),
        })

    n_nao = int(n_nao)
    n_mo = int(n_mo)
    n_atoms = int(n_atoms)

    # --- Determine output path ---
    if args.output:
        npz_path = Path(args.output)
        if npz_path.suffix != '.npz':
            npz_path = npz_path.with_suffix('.npz')
    else:
        npz_path = Path.cwd() / 'hermes_nao_checkpoint.npz'

    json_path = npz_path.with_suffix('.json')

    # --- Save .npz ---
    print(f"\nSaving checkpoint...")
    if unrestricted:
        np.savez_compressed(
            npz_path,
            mo_in_nao_alpha=C_nao_a,
            mo_in_nao_beta=C_nao_b,
            mo_energies_alpha=energies_a,
            mo_energies_beta=energies_b,
            full_energies_alpha=energies_a,
            full_energies_beta=energies_b,
            nao_occ_alpha=result.get('nao_occupancies_alpha', nao_occ),
            nao_occ_beta=result.get('nao_occupancies_beta', nao_occ),
            nao_tiers_alpha=result.get('nao_tiers_alpha', np.zeros(0, dtype=np.int8)),
            nao_tiers_beta=result.get('nao_tiers_beta', np.zeros(0, dtype=np.int8)),
        )
    else:
        np.savez_compressed(
            npz_path,
            mo_in_nao_alpha=C_nao,
            mo_in_nao_beta=C_nao,
            mo_energies_alpha=energies,
            mo_energies_beta=energies,
            full_energies_alpha=energies,
            full_energies_beta=energies,
            nao_occ_alpha=nao_occ,
            nao_occ_beta=nao_occ,
            # Same tiers in both channels: one shared NAO basis in the restricted case.
            nao_tiers_alpha=result.get('nao_tiers_alpha', np.zeros(0, dtype=np.int8)),
            nao_tiers_beta=result.get('nao_tiers_alpha', np.zeros(0, dtype=np.int8)),
        )
    npz_size = npz_path.stat().st_size / (1024 * 1024)
    print(f"  Arrays:   {npz_path.name} ({npz_size:.1f} MB)")

    # --- Save .json ---
    ao_basis_serial = serialize_ao_basis(ao_list)

    if unrestricted:
        metadata = {
            'version': 2,
            # Which density the NAO basis was built from. 'ci' means the basis is
            # state-specific (relaxed excited-state density from a TD(root=N)
            # density=current job); 'scf' is the ground-state basis. Recorded so a
            # checkpoint can never be mistaken for the other kind downstream.
            'nao_density': args.density,
            'has_total_ci_density': 'Total CI Density' in fchk_data,

            'source': 'hermes_nao_save_gaussian.py',
            'nao_basis': args.nao_basis,
            'framework': 'gaussian',
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'source_file': str(fchk_path.resolve()),
            'is_unrestricted': True,
            'n_atoms': n_atoms,
            'n_ao': n_nao,
            'n_mo_alpha': n_mo,
            'n_mo_beta': n_mo,
            'n_occ_alpha': int(n_occ_a),
            'n_occ_beta': int(n_occ_b),
            'homo_idx_alpha': int(homo_a),
            'homo_idx_beta': int(homo_b),
            'lumo_idx_alpha': int(lumo_a),
            'lumo_idx_beta': int(lumo_b),
            'n_full_energies_alpha': n_mo,
            'n_full_energies_beta': n_mo,
            'max_mo_used': None,
            'atoms': atoms_json,
            'ao_basis': ao_basis_serial,
            'ecp': ecp_info,
        }
    else:
        n_occ = int(n_occ)
        homo_idx = int(homo_idx)
        lumo_idx = int(lumo_idx)
        metadata = {
            'version': 2,
            # Which density the NAO basis was built from. 'ci' means the basis is
            # state-specific (relaxed excited-state density from a TD(root=N)
            # density=current job); 'scf' is the ground-state basis. Recorded so a
            # checkpoint can never be mistaken for the other kind downstream.
            'nao_density': args.density,
            'has_total_ci_density': 'Total CI Density' in fchk_data,

            'source': 'hermes_nao_save_gaussian.py',
            'nao_basis': args.nao_basis,
            'framework': 'gaussian',
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'source_file': str(fchk_path.resolve()),
            'is_unrestricted': False,
            'n_atoms': n_atoms,
            'n_ao': n_nao,
            'n_mo_alpha': n_mo,
            'n_mo_beta': n_mo,
            'n_occ_alpha': n_occ,
            'n_occ_beta': n_occ,
            'homo_idx_alpha': homo_idx,
            'homo_idx_beta': homo_idx,
            'lumo_idx_alpha': lumo_idx,
            'lumo_idx_beta': lumo_idx,
            'n_full_energies_alpha': n_mo,
            'n_full_energies_beta': n_mo,
            'max_mo_used': None,
            'atoms': atoms_json,
            'ao_basis': ao_basis_serial,
            'ecp': ecp_info,
        }

    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    json_size = json_path.stat().st_size / (1024 * 1024)
    print(f"  Metadata: {json_path.name} ({json_size:.1f} MB)")

    # --- Summary ---
    print(f"\nCheckpoint saved successfully.")
    print(f"  NAO basis size:  {n_nao}")
    print(f"  MOs stored:      {n_mo}")
    if unrestricted:
        print(f"  Unrestricted:    yes")
        print(f"  Alpha HOMO:      {homo_a} (0-based), {n_occ_a} occupied")
        print(f"  Beta  HOMO:      {homo_b} (0-based), {n_occ_b} occupied")
    else:
        print(f"  HOMO index:      {homo_idx} (0-based)")
    print(f"  Atoms:           {n_atoms}")
    print(f"\nUse hermes_grs_from_checkpoint.py to compute G_rs with any MO window.")


if __name__ == '__main__':
    main()
