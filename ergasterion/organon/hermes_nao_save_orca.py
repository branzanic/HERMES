#!/usr/bin/env python3
"""
HERMES NAO Save (ORCA) — Stage 1 of the two-stage HERMES pipeline.

Computes Natural Atomic Orbitals from an ORCA canonical Molden file and saves
a checkpoint (.npz + .json) that can be reused by hermes_grs_from_checkpoint.py
for fast G_rs computation with arbitrary MO windows.

Input: ORCA canonical Molden file (the non-_loc file from orca_2mkl).
Supports both restricted (RKS/RHF) and unrestricted (UKS/UHF) calculations.

Usage:
    python hermes_nao_save_orca.py benzene_boys.molden.input
    python hermes_nao_save_orca.py benzene_boys.molden.input -o my_checkpoint.npz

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

from compute_nao_from_orca import (
    compute_nao_from_orca,
    compute_nao_from_orca_uhf,
    is_molden_unrestricted,
    parse_ecp_from_orca_out,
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
        description='HERMES NAO Save (ORCA) — compute and save NAO checkpoint from Molden file'
    )
    parser.add_argument('molden', type=str, help='Path to ORCA canonical Molden file')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output checkpoint path (default: hermes_nao_checkpoint.npz)')
    parser.add_argument('--nao-basis', choices=['shared', 'per_spin'], default='shared',
                        help="open-shell NAO basis: one built from P_total (shared, "
                             "the default, and the only convention under which a "
                             "cross-spin G_rs comparison is basis-controlled), or one "
                             "per spin (per_spin).")
    args = parser.parse_args()

    print("=" * 70)
    print("HERMES NAO SAVE (ORCA) — Stage 1: Compute and Save Checkpoint")
    print("=" * 70)

    molden_path = Path(args.molden)
    if not molden_path.exists():
        print(f"ERROR: File not found: {molden_path}")
        sys.exit(1)

    # --- Detect restricted vs unrestricted ---
    unrestricted = is_molden_unrestricted(str(molden_path))
    print(f"  Type: {'Unrestricted (UKS/UHF)' if unrestricted else 'Restricted (RKS/RHF)'}")

    # --- Detect ECP from companion .out file ---
    out_candidates = [
        molden_path.with_suffix('.out'),
        molden_path.with_name(molden_path.name.replace('.molden.input', '.out')),
        molden_path.with_name(molden_path.stem + '.out'),
    ]
    ecp_info = {}
    for out_path in out_candidates:
        if out_path.exists():
            ecp_info = parse_ecp_from_orca_out(str(out_path))
            break

    # --- Compute NAOs ---
    t0 = time.time()
    if unrestricted:
        result = compute_nao_from_orca_uhf(str(molden_path), nao_basis=args.nao_basis)
    else:
        result = compute_nao_from_orca(str(molden_path))
    elapsed = time.time() - t0
    print(f"\nNAO computation took {elapsed:.1f} s")

    ao_list = result['ao_list']
    elements = result['elements']
    coords_ang = result['coords_ang']
    n_atoms = len(elements)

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

    # Ensure native Python types for JSON serialization
    n_atoms = int(n_atoms)
    n_nao = int(n_nao)
    n_mo = int(n_mo)

    # --- Build atom data for JSON ---
    atoms_json = []
    for i in range(n_atoms):
        atoms_json.append({
            'number': i + 1,  # 1-indexed
            'element': elements[i],
            'x': float(coords_ang[i, 0]),
            'y': float(coords_ang[i, 1]),
            'z': float(coords_ang[i, 2]),
        })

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
        n_occ_a = int(n_occ_a)
        n_occ_b = int(n_occ_b)
        homo_a = int(homo_a)
        homo_b = int(homo_b)
        lumo_a = int(lumo_a)
        lumo_b = int(lumo_b)
        metadata = {
            'version': 1,
            'source': 'hermes_nao_save_orca.py',
            'nao_basis': args.nao_basis,
            'framework': 'orca',
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'source_file': str(molden_path.resolve()),
            'is_unrestricted': True,
            'n_atoms': n_atoms,
            'n_ao': n_nao,
            'n_mo_alpha': n_mo,
            'n_mo_beta': int(C_nao_b.shape[1]),
            'n_occ_alpha': n_occ_a,
            'n_occ_beta': n_occ_b,
            'homo_idx_alpha': homo_a,
            'homo_idx_beta': homo_b,
            'lumo_idx_alpha': lumo_a,
            'lumo_idx_beta': lumo_b,
            'n_full_energies_alpha': n_mo,
            'n_full_energies_beta': int(C_nao_b.shape[1]),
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
            'version': 1,
            'source': 'hermes_nao_save_orca.py',
            'nao_basis': args.nao_basis,
            'framework': 'orca',
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'source_file': str(molden_path.resolve()),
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
    print(f"  Atoms:           {n_atoms}")
    if unrestricted:
        print(f"  Unrestricted:    True")
        print(f"  Alpha MOs:       {n_mo}  (HOMO={homo_a}, LUMO={lumo_a})")
        print(f"  Beta MOs:        {C_nao_b.shape[1]}  (HOMO={homo_b}, LUMO={lumo_b})")
    else:
        print(f"  MOs stored:      {n_mo}")
        print(f"  HOMO index:      {homo_idx} (0-based)")
    print(f"\nUse hermes_grs_from_checkpoint.py to compute G_rs with any MO window.")


if __name__ == '__main__':
    main()
