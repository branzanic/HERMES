#!/usr/bin/env python3
"""
HERMES NAO Save (Molcas) — Stage 1 of the two-stage pipeline, CASSCF/CASPT2 path.

Writes the standard HERMES checkpoint (.npz + .json) from a Molcas CASSCF/CASPT2
+ RASSI Dyson calculation, so that hermes_grs_from_checkpoint.py can compute
G_rs from it with no modification. The engine's inner loop is

    grs += c1[k] * c2[k] / (ef - energies[k])

which is agnostic to where the coefficients and energies came from; supplying
Dyson orbitals and exact IPs turns the zeroth-order G_rs into the exact
Kallen-Lehmann one without touching the engine.

SPIN CHANNELS — the spin-free Dyson orbitals are written into BOTH the alpha and
beta channels. This is not a new convention: hermes_nao_save_gaussian.py already
writes the identical C_nao into both channels for a restricted calculation. Note
that 'spin-free' in Molcas means *no spin-orbit coupling* (SF as opposed to the
SO states from DYSOn + SPINorbit), NOT spin-averaged — the spin-free states are
still S^2 eigenstates with definite multiplicity, and the spin physics lives in
which N-1 roots exist and where their poles lie. A consequence to state rather
than discover: alpha and beta G_rs are identical by construction on this path, so
the spin-resolved machinery has no analogue here.

ENERGY SIGN CONVENTION — poles are stored as eps = -IP, so that the engine's
(E_F - eps) denominator keeps the same sign convention as the single-determinant
readers, where eps is an orbital energy and occupied levels lie below E_F.

E_F — computed, not asserted, when you give it an anion.

    mu = -(IP + EA)/2          IP = E(N-1) - E(N)      EA = E(N) - E(N+1)

IP is free: it is the least-bound removal pole, already in the Dyson spectrum. EA
is the only extra input, and needs one more RASSCF+CASPT2 on the N+1 anion. Pass
it as --anion-energy (a total energy, differenced against the neutral of this same
calculation) or --ea-ev (the affinity directly).

    THE ANION MUST BE IN THE SAME BASIS AS THE NEUTRAL. &GATEWAY is shared per
    Molcas run, so an anion from a different run is only valid if that run used
    the same basis. Crossing them silently produces a nonsense EA — pairing an
    aug-cc-pVDZ anion with a def2-SVP neutral gives EA = +4.2 eV instead of
    -1.6 eV. A magnitude guard below catches the gross cases only.

    Anions need DIFFUSE functions. def2-SVP gives O2 EA = -1.587 eV against
    aug-cc-pVDZ's -0.403 eV; that 1.18 eV lands straight in mu.

    An unbound anion (EA < 0) is still usable: the average halves its error into
    mu. For O2, EA off by 0.687 eV moves mu by 0.344 eV and G_rs by ~8%, against
    the ~770% swing from an arbitrary E_F. Report the EA with the result.

Without an anion the script falls back to a PLACEHOLDER sitting exactly on the
least-bound pole, where the denominator is zero and the engine silently drops the
dominant term. It says so loudly. Do not ship results from that path.

NOTE that IP - EA is the fundamental gap WIDTH, not E_F. For O2 the midpoint is
-0.219 Ha while EA - IP is -0.427 Ha, which sits 0.018 Ha from the leading pole
and inflates G_rs by an order of magnitude.

Usage:
    python hermes_nao_save_molcas.py o2_neutral.rasscf.molden \
        --dyson Dyson.SF.molden.1 --output-molcas o2_dyson.output \
        -o o2_dyson_checkpoint.npz

A. M. V. Branzanic — 2026
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

_hermes_dir = Path(__file__).resolve().parent
if str(_hermes_dir) not in sys.path:
    sys.path.insert(0, str(_hermes_dir))

from compute_nao_from_molcas import (
    parse_state_energies,
    HA_TO_EV,
    chemical_potential,
    compute_nao_from_molcas,
    parse_basis_info,
    resolve_fermi_energy,
    degenerate_groups,
)
from compute_nao_from_orca import SYMBOL_TO_ANUM


def serialize_ao_basis(ao_basis: List) -> List[dict]:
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
    ap = argparse.ArgumentParser(
        description='HERMES NAO Save (Molcas) — checkpoint from CASSCF/CASPT2 + Dyson')
    ap.add_argument('reference_molden',
                    help='$Project.rasscf.molden of the N-electron state')
    ap.add_argument('--dyson', required=True,
                    help='Dyson.SF.molden.<J> from RASSI DYSOn + DYSExport')
    ap.add_argument('--output-molcas', required=True, dest='molcas_output',
                    help='Molcas output file — the poles are taken from here')
    ap.add_argument('--poles', default='caspt2',
                    choices=['caspt2', 'mscaspt2', 'rasscf'],
                    help='which energies supply the poles (default: caspt2). '
                         'rasscf is CASSCF-level and known to underestimate the '
                         'O2 IP by 1.23 eV — use only for comparison.')
    ap.add_argument('--nelec', type=int, default=None,
                    help='expected electron count of the neutral, for checking')
    ap.add_argument('--output', '-o', default=None,
                    help='checkpoint path (default: hermes_nao_checkpoint.npz)')
    # ---- E_F: give it ONE of these, in decreasing order of preference --------
    ap.add_argument('--anion-energy', type=float, default=None, metavar='HA',
                    help='CASPT2 total energy of the N+1 anion, Hartree. EA is '
                         'formed against the neutral from --output-molcas, so both '
                         'MUST come from the same basis. Yields a fully computed '
                         'E_F = -(IP+EA)/2 — the preferred route.')
    ap.add_argument('--anion-output', default=None, metavar='FILE',
                    help='Molcas output of the anion run. PREFERRED over '
                         '--anion-energy: the basis is read from it and checked '
                         'against the neutral, which is the only reliable way to '
                         'catch a cross-basis pairing. Takes the LAST CASPT2 '
                         'energy in the file and prints which.')
    ap.add_argument('--ea-ev', type=float, default=None, metavar='EV',
                    help='electron affinity directly, eV. Use when the anion was '
                         'run separately. Positive = bound anion.')
    ap.add_argument('--ef', type=float, default=None, metavar='HA',
                    help='override E_F entirely, Hartree. Last resort — an '
                         'asserted E_F is what this path exists to avoid.')
    args = ap.parse_args()

    print("=" * 70)
    print("HERMES NAO SAVE (MOLCAS) — CASSCF/CASPT2 Dyson checkpoint")
    print("=" * 70)

    for p in (args.reference_molden, args.dyson, args.molcas_output):
        if not Path(p).exists():
            print(f"ERROR: file not found: {p}")
            sys.exit(1)

    t0 = time.time()
    res = compute_nao_from_molcas(args.reference_molden, args.dyson,
                                  args.molcas_output, args.poles, args.nelec)
    print(f"\nDyson/NAO computation took {time.time() - t0:.1f} s")

    D_nao = res['C_nao']                 # (n_nao, n_dyson)
    eps = np.asarray(res['energies'])    # = -IP, Hartree
    strengths = np.asarray(res['pole_strengths'])
    ao_list = res['ao_list']
    elements = res['elements']
    coords_ang = res['coords_ang']
    nao_occ = res['nao_occupancies']

    n_nao, n_dyson = D_nao.shape
    n_atoms = len(elements)

    # ── Order the poles by energy, most bound first ──────────────────────────
    # The engine indexes MOs by position and assumes ascending orbital energy;
    # the Molden file is in RASSI state order, which is not the same thing.
    order = np.argsort(eps)
    D_nao = D_nao[:, order]
    eps = eps[order]
    strengths = strengths[order]
    states = [res.get('dyson_states', list(range(1, n_dyson + 1)))[i]
              if 'dyson_states' in res else int(i) for i in order]

    print(f"\nPoles ordered most-bound first:")
    for i in range(n_dyson):
        print(f"   {i:2d}:  eps = {eps[i]:12.8f} Ha  "
              f"(IP = {-eps[i] * HA_TO_EV:7.3f} eV)   ||d||^2 = {strengths[i]:.5f}")

    # ── E_F = mu = -(IP + EA)/2, computed where possible ─────────────────────
    # IP is the first ionisation potential = the least-bound removal pole, which
    # is already in hand. EA needs the N+1 anion, which is the only extra input.
    ip_ha = float(-eps[-1])
    e_neutral = res['state_energies'][args.poles][0]

    try:
        ef, ea_ha, ef_source = resolve_fermi_energy(
            ip_ha, eps, e_neutral, args.poles, args.molcas_output,
            ef=args.ef, anion_output=args.anion_output,
            anion_energy=args.anion_energy, ea_ev=args.ea_ev)
    except ValueError as exc:
        print(f"\n  ERROR: {exc}")
        sys.exit(1)

    print(f"\nE_F = {ef:.8f} Ha ({ef * HA_TO_EV:.4f} eV)")
    print(f"  source: {ef_source}")
    print(f"  IP  = {ip_ha * HA_TO_EV:8.3f} eV   (first removal pole)")
    if ea_ha is not None:
        print(f"  EA  = {ea_ha * HA_TO_EV:8.3f} eV"
              f"{'   (NEGATIVE — anion unbound)' if ea_ha < 0 else ''}")
        print(f"  gap = {(ip_ha - ea_ha) * HA_TO_EV:8.3f} eV   (fundamental, "
              f"IP - EA; NOT E_F)")
        if ea_ha < 0:
            print("  NOTE: an unbound anion halves its error into mu via the "
                  "average, so mu stays usable — but quote the EA with the result.")
    else:
        print("  WARNING: no anion supplied, so E_F is a PLACEHOLDER sitting")
        print("  exactly on the least-bound pole — that denominator is zero and")
        print("  the engine will silently drop the dominant term. Supply")
        print("  --anion-energy or --ea-ev, or pass --ef to the G_rs stage.")

    # Guard against the two ways an E_F goes wrong on this path.
    near = float(np.min(np.abs(ef - eps)))
    if near < 1e-3:
        print(f"  WARNING: E_F is {near:.2e} Ha from a pole — G_rs will be "
              f"dominated by that near-singular denominator.")
    if ef < eps.max():
        print(f"  WARNING: E_F lies below the least-bound pole ({eps.max():.6f} Ha); "
              f"that pole's denominator changes sign relative to the "
              f"single-determinant convention.")

    ef_default = ef

    groups = degenerate_groups(eps)
    if any(len(g) > 1 for g in groups):
        print(f"\n  {sum(1 for g in groups if len(g) > 1)} degenerate multiplet(s) "
              f"present; only group totals are basis-independent.")

    # ── Output paths ─────────────────────────────────────────────────────────
    npz_path = Path(args.output) if args.output else Path.cwd() / 'hermes_nao_checkpoint.npz'
    if npz_path.suffix != '.npz':
        npz_path = npz_path.with_suffix('.npz')
    json_path = npz_path.with_suffix('.json')

    # ── .npz — spin-free orbitals into BOTH channels ─────────────────────────
    print(f"\nSaving checkpoint...")
    np.savez_compressed(
        npz_path,
        mo_in_nao_alpha=D_nao,
        mo_in_nao_beta=D_nao,
        mo_energies_alpha=eps,
        mo_energies_beta=eps,
        full_energies_alpha=eps,
        full_energies_beta=eps,
        nao_occ_alpha=nao_occ,
        nao_occ_beta=nao_occ,
        # Molcas-specific, ignored by the engine but needed to interpret results
        pole_strengths=strengths,
        ips_ha=-eps,
    )
    print(f"  Arrays:   {npz_path.name} ({npz_path.stat().st_size / 1024:.1f} kB)")

    atoms_json = [
        {
            'number': i + 1,
            'element': elements[i],
            'x': float(coords_ang[i, 0]),
            'y': float(coords_ang[i, 1]),
            'z': float(coords_ang[i, 2]),
        }
        for i in range(n_atoms)
    ]

    # All poles are removal poles, so every state is 'occupied' in the engine's
    # sense. homo_idx is the last one; lumo_idx is set equal to it so that the
    # engine's default E_F = (eps_homo + eps_lumo)/2 degenerates to eps_homo
    # rather than raising IndexError. This is a deliberate, documented stopgap.
    homo_idx = n_dyson - 1
    lumo_idx = n_dyson - 1

    metadata = {
        'version': 1,
        'source': 'hermes_nao_save_molcas.py',
        'framework': 'molcas',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source_file': str(Path(args.reference_molden).resolve()),
        'dyson_file': str(Path(args.dyson).resolve()),
        'molcas_output': str(Path(args.molcas_output).resolve()),
        'is_unrestricted': False,
        'n_atoms': n_atoms,
        'n_ao': int(n_nao),
        'n_mo_alpha': int(n_dyson),
        'n_mo_beta': int(n_dyson),
        'n_occ_alpha': int(n_dyson),
        'n_occ_beta': int(n_dyson),
        'homo_idx_alpha': homo_idx,
        'homo_idx_beta': homo_idx,
        'lumo_idx_alpha': lumo_idx,
        'lumo_idx_beta': lumo_idx,
        'n_full_energies_alpha': int(n_dyson),
        'n_full_energies_beta': int(n_dyson),
        'max_mo_used': None,
        'atoms': atoms_json,
        'ao_basis': serialize_ao_basis(ao_list),
        'ecp': {},
        # ---- Molcas / Dyson specific ----
        'spectral_representation': 'dyson',
        'pole_source': args.poles,
        'n_dyson': int(n_dyson),
        'pole_strengths': [float(x) for x in strengths],
        'ips_ev': [float(-e * HA_TO_EV) for e in eps],
        'sum_pole_strengths': float(strengths.sum()),
        # Molcas RASSI reports PER-SPIN Dyson intensities, whereas PySCF ADC reports
        # spin-summed ones. The sum rule for this path is therefore N/2, not N. Comparing
        # this per-spin sum against a spin-summed N understates the recovered spectral
        # weight by exactly a factor of two -- an error that has been made from these
        # files more than once, so the convention now travels with the data.
        # Matches the fields written by the PySCF Dyson-orbital export used in development.
        'pole_convention': 'per_spin',
        'sum_rule_reference': float(res['reference_occupations'].sum()) / 2.0,
        'n_electrons_reference': float(res['reference_occupations'].sum()),
        'ef_default_ha': ef_default,
        'ef_source': ef_source,
        'ip_ev': float(ip_ha * HA_TO_EV),
        'ea_ev': (float(ea_ha * HA_TO_EV) if ea_ha is not None else None),
        'fundamental_gap_ev': (float((ip_ha - ea_ha) * HA_TO_EV) if ea_ha is not None else None),
        'ef_note': ('mu = -(IP+EA)/2 when an anion is supplied; otherwise a '
                    'placeholder on the least-bound pole. IP - EA is the gap '
                    'WIDTH, not E_F.'),
        'spin_note': ('spin-free Dyson orbitals written to both channels; alpha '
                      'and beta G_rs are identical by construction'),
    }

    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata: {json_path.name}")

    print(f"\nCheckpoint saved.")
    print(f"  NAO basis size:      {n_nao}")
    print(f"  Dyson orbitals:      {n_dyson}")
    print(f"  Pole source:         {args.poles}")
    print(f"  Sum pole strengths:  {strengths.sum():.4f} "
          f"(of {res['reference_occupations'].sum():.1f} electrons)")
    print(f"\nNext: hermes_grs_from_checkpoint.py {npz_path.name} "
          f"--ef <value in Ha>")


if __name__ == '__main__':
    main()
