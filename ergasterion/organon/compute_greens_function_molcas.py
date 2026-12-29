#!/usr/bin/env python3
"""
HERMES Green's function from Molcas — one-shot CASSCF/CASPT2 + Dyson driver.

Fourth framework driver, alongside compute_greens_function_{gaussian,orca,turbomole}.py.

DELIBERATELY THIN. Its three siblings each reimplement the whole pipeline —
parsing, NAO construction, G_rs assembly, output formatting — and run to
2100-2700 lines apiece. This one composes the pieces that already exist instead:

    compute_nao_from_molcas   ->  NAO basis + Dyson orbitals + poles
    hermes_grs_from_checkpoint ->  organize_coefficients, compute_grs_*, write_results

That is not laziness, it is the point of the exercise. The design argument is that the G_rs engine is agnostic to where its (coefficient, energy) pairs
come from, so the multireference path needs a new *reader* and nothing else. A
2700-line clone would obscure exactly the claim this module demonstrates. It also
avoids a fourth copy of the m_l ordering table, which is how the Gaussian and
Turbomole d-ordering bugs survived undetected for months.

WHAT THIS COMPUTES

    G_rs = SUM_n  d_r^n d_s^n / (E_F - eps_n),    eps_n = -IP_n

with Dyson orbitals as weights and CASPT2 ionisation potentials as poles — the
exact Kallen-Lehmann form rather than its Koopmans collapse.

E_F IS NOT OPTIONAL, and is preferably computed rather than asserted. A Dyson
spectrum built from N-1 states alone has removal poles only: no LUMO, hence no
HOMO-LUMO midpoint to default to. Supply the N+1 anion (--anion-output, or
--anion-energy / --ea-ev) and E_F becomes mu = -(IP+EA)/2, of which the usual
midgap prescription is the Koopmans limit. --ef asserts a value instead and loses
to a computed one if both are given. With neither, the run aborts: the only
fallback is the least-bound pole itself, where the denominator vanishes.

The resolution logic lives in compute_nao_from_molcas.resolve_fermi_energy and is
shared with hermes_nao_save_molcas, so the two cannot drift apart.

Usage:
    python compute_greens_function_molcas.py o2_neutral.rasscf.molden \
        --dyson Dyson.SF.molden.1 --output-molcas o2_dyson.output \
        --anion-output o2_anion.output --decompose axis --family spd

A. M. V. Branzanic — 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_hermes_dir = Path(__file__).resolve().parent
if str(_hermes_dir) not in sys.path:
    sys.path.insert(0, str(_hermes_dir))

from compute_nao_from_molcas import (HA_TO_EV, compute_nao_from_molcas,
                                     degenerate_groups, resolve_fermi_energy)
from compute_nao_from_turbomole import derive_nao_tiers
from hermes_grs_from_checkpoint import (
    AtomData,
    compute_grs_axis_decompose,
    compute_grs_per_spin,
    get_orbital_types,
    organize_coefficients,
    perp_basis,
    write_results,
)


def build_atom_data(elements: List[str], coords_ang: np.ndarray) -> Dict[int, AtomData]:
    """1-indexed atom table, matching what the engine's helpers expect."""
    return {
        i + 1: AtomData(number=i + 1, element=elements[i],
                        x=float(coords_ang[i, 0]),
                        y=float(coords_ang[i, 1]),
                        z=float(coords_ang[i, 2]))
        for i in range(len(elements))
    }


def main():
    ap = argparse.ArgumentParser(
        description='HERMES G_rs from Molcas CASSCF/CASPT2 + RASSI Dyson orbitals')
    ap.add_argument('reference_molden',
                    help='$Project.rasscf.molden of the N-electron state')
    ap.add_argument('--dyson', required=True, help='Dyson.SF.molden.<J>')
    ap.add_argument('--output-molcas', required=True, dest='molcas_output',
                    help='Molcas output — poles are read from here, not from Ene=')
    ap.add_argument('--poles', default='caspt2',
                    choices=['caspt2', 'mscaspt2', 'rasscf'])
    # ---- E_F: prefer a computed mu; --ef is the fallback, not the default ----
    ap.add_argument('--anion-output', default=None, metavar='FILE',
                    help='Molcas output of the N+1 anion. PREFERRED: E_F is then the '
                         'computed mu = -(IP+EA)/2, and the basis is cross-checked '
                         'against the reference.')
    ap.add_argument('--anion-energy', type=float, default=None, metavar='HA',
                    help='anion CASPT2 total energy, Hartree. No basis check possible.')
    ap.add_argument('--ea-ev', type=float, default=None, metavar='EV',
                    help='electron affinity directly, eV. Positive = bound anion.')
    ap.add_argument('--ef', type=float, default=None, metavar='HA',
                    help='assert E_F in Hartree. Used only when no anion is supplied; '
                         'a computed mu takes precedence. Without either, the run '
                         'aborts rather than defaulting onto a pole.')
    ap.add_argument('--family', default='spd',
                    help='orbital family, e.g. p, sp, spd (default: spd)')
    ap.add_argument('--planes', nargs='+', default=None,
                    choices=['XY', 'YZ', 'XZ', 'SHELL_SUM', 'P_SUM'],
                    help='plane-projected output; omit when using --decompose axis')
    ap.add_argument('--decompose', choices=['axis'], default=None,
                    help='axis-projected sigma/pi/delta (orientation-free)')
    ap.add_argument('--threshold', type=float, default=1e-6)
    ap.add_argument('--valence-selection', choices=['auto', 'tier', 'occupancy'],
                    default='auto',
                    help="how the G_rs step picks valence NAOs: 'tier' uses the "
                         "core/valence/Rydberg classification (correct); 'occupancy' "
                         "thresholds the raw occupancy at --val-threshold (legacy); "
                         "'auto' (default) derives tiers from the reference density "
                         "and falls back to the occupancy cut with a warning. Matches "
                         "hermes_grs_from_checkpoint.py.")
    ap.add_argument('--val-threshold', type=float, default=0.1, metavar='OCC',
                    help='occupancy cut (electrons) for --valence-selection occupancy '
                         '(default 0.1, the historical HERMES value).')
    ap.add_argument('--nelec', type=int, default=None)
    ap.add_argument('--output-prefix', default='molcas_dyson')
    ap.add_argument('--output-dir', default='.')
    args = ap.parse_args()
    # P_SUM is the pre-2026-09-17 name for SHELL_SUM; accept it silently so
    # existing scripts and result directories keep working.
    if getattr(args, 'planes', None) and 'P_SUM' in args.planes:
        print("  !!  P_SUM is the former name of SHELL_SUM; reading it as SHELL_SUM.\n"
              "      Output is written as *_SHELL_SUM.txt, NOT *_P_SUM.txt -- a script\n"
              "      that regenerates and then reads back *_P_SUM.txt will read a stale file.")
    if getattr(args, 'planes', None):
        args.planes = ['SHELL_SUM' if p == 'P_SUM' else p for p in args.planes]


    if not args.planes and not args.decompose:
        ap.error("give --planes or --decompose axis")

    if args.planes and 'SHELL_SUM' in args.planes:
        # Same caveat as every other HERMES driver: SHELL_SUM is Sum_type |G_rs|,
        # phase-robust and therefore useful as a checksum, but not an invariant.
        print("\n  !!  SHELL_SUM requested: this is \u03a3_type |G_rs|, a phase-robust "
              "VALIDATION CHECKSUM.\n"
              "      It is NOT rotation-invariant and NOT physical coupling data.\n"
              "      Use --decompose axis for an orientation-free measure.\n")

    for p in (args.reference_molden, args.dyson, args.molcas_output):
        if not Path(p).exists():
            print(f"ERROR: file not found: {p}")
            sys.exit(1)

    # ── 1. Reader ────────────────────────────────────────────────────────────
    res = compute_nao_from_molcas(args.reference_molden, args.dyson,
                                  args.molcas_output, args.poles, args.nelec)

    D_nao = res['C_nao']
    eps = np.asarray(res['energies'])           # = -IP
    strengths = np.asarray(res['pole_strengths'])
    elements = res['elements']
    coords_ang = res['coords_ang']

    order = np.argsort(eps)                     # most bound first
    D_nao, eps, strengths = D_nao[:, order], eps[order], strengths[order]
    n_dyson = D_nao.shape[1]

    # ── 2. Resolve and sanity-check E_F ──────────────────────────────────────
    print(f"\n{'=' * 62}")
    print("G_rs FROM DYSON ORBITALS")
    print(f"{'=' * 62}")

    ip_ha = float(-eps[-1])
    e_neutral = res['state_energies'][args.poles][0]
    try:
        ef, ea_ha, ef_source = resolve_fermi_energy(
            ip_ha, eps, e_neutral, args.poles, args.molcas_output,
            ef=args.ef, anion_output=args.anion_output,
            anion_energy=args.anion_energy, ea_ev=args.ea_ev)
    except ValueError as exc:
        print(f"  ERROR: {exc}")
        sys.exit(1)

    if ef_source.startswith('PLACEHOLDER'):
        print("  ERROR: no anion and no --ef. The only fallback is the least-bound")
        print("  pole itself, where the denominator vanishes and the engine silently")
        print("  drops the dominant term. Supply --anion-output, --anion-energy,")
        print("  --ea-ev, or --ef.")
        sys.exit(1)

    args.ef = ef
    print(f"  E_F        = {ef:.8f} Ha ({ef * HA_TO_EV:.4f} eV)")
    print(f"  source     = {ef_source}")
    print(f"  IP         = {ip_ha * HA_TO_EV:.3f} eV (first removal pole)")
    if ea_ha is not None:
        print(f"  EA         = {ea_ha * HA_TO_EV:.3f} eV"
              f"{'  (NEGATIVE - anion unbound)' if ea_ha < 0 else ''}")
    print(f"  poles      = {args.poles}, {n_dyson} of them")
    print(f"  IP range   = {-eps[0] * HA_TO_EV:.3f} – {-eps[-1] * HA_TO_EV:.3f} eV")

    if args.ef < eps.max():
        print(f"  WARNING: E_F lies BELOW the least-bound pole "
              f"({eps.max():.6f} Ha). Every denominator (E_F - eps) is then "
              f"negative for that pole, inverting its sign relative to the "
              f"single-determinant convention where occupied levels sit below E_F.")
    near = np.abs(args.ef - eps)
    if near.min() < 1e-3:
        print(f"  WARNING: E_F is within {near.min():.2e} Ha of a pole — G_rs will "
              f"be dominated by that near-singular denominator.")

    groups = degenerate_groups(eps)
    for g in groups:
        if len(g) > 1:
            print(f"  degenerate multiplet: orbitals {[i + 1 for i in g]} at "
                  f"IP {-eps[g[0]] * HA_TO_EV:.3f} eV, summed strength "
                  f"{float(strengths[g].sum()):.5f}")

    # ── 3. Organise coefficients ─────────────────────────────────────────────
    # Tiers are derivable here from exactly what the reader already returns
    # (AO basis + reference NAO occupancies), so the Molcas path gets the same
    # three-tier valence selection as the checkpoint engine rather than being
    # pinned to the legacy occupancy cut.
    try:
        _tiers = derive_nao_tiers(res['ao_list'], res['nao_occupancies'])
    except Exception as _exc:
        _tiers = None
        print(f"  NOTE: could not derive NAO tiers ({_exc}); "
              f"valence selection falls back to the occupancy cut.")
    coeffs = organize_coefficients(D_nao, res['nao_occupancies'], res['ao_list'],
                                   val_threshold=args.val_threshold,
                                   nao_tiers=_tiers,
                                   selection=args.valence_selection)
    atoms = build_atom_data(elements, coords_ang)
    print(f"\n  {len(coeffs)} atoms carry valence s/p/d NAOs")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [(a, b) for a in sorted(atoms) for b in sorted(atoms) if a < b]

    # ── 4. Axis-projected ────────────────────────────────────────────────────
    if args.decompose == 'axis':
        results = []
        for a1, a2 in pairs:
            p1 = np.array([atoms[a1].x, atoms[a1].y, atoms[a1].z])
            p2 = np.array([atoms[a2].x, atoms[a2].y, atoms[a2].z])
            d = p2 - p1
            dist = float(np.linalg.norm(d))
            if dist < 1e-8:
                continue
            e_rs = d / dist
            u1, u2 = perp_basis(e_rs)
            s, pi, dl = compute_grs_axis_decompose(
                a1, a2, coeffs, args.ef, eps, 0, n_dyson - 1, e_rs, u1, u2)
            if s is None:
                continue
            total = s + pi + dl
            if abs(total) < args.threshold:
                continue
            results.append((a1, a2, total, dist,
                            {'sigma': s, 'pi': pi, 'delta': dl}))

        results.sort(key=lambda r: -abs(r[2]))
        print(f"\n  {len(results)} pairs above threshold")
        for a1, a2, g, dist, ch in results[:10]:
            tot = abs(ch['sigma']) + abs(ch['pi']) + abs(ch['delta'])
            pct = lambda v: 100.0 * abs(v) / tot if tot else 0.0
            print(f"    {a1:4d}-{a2:4d}: G_rs={g:14.6f}  d={dist:7.3f} A  "
                  f"[σ={ch['sigma']:+.4f} ({pct(ch['sigma']):.0f}%) "
                  f"π={ch['pi']:+.4f} ({pct(ch['pi']):.0f}%) "
                  f"δ={ch['delta']:+.4f} ({pct(ch['delta']):.0f}%)]")

        write_results(results, 'axis', 'restricted', args.ef,
                      (0, n_dyson - 1), n_dyson - 1, n_dyson - 1, n_dyson,
                      args.threshold, [], args.family,
                      args.output_prefix, out_dir,
                      is_unrestricted=False, occupation_aware=False,
                      decompose=True)
        print(f"\n  wrote {args.output_prefix}_axis.txt / .out")

    # ── 5. Plane-projected ───────────────────────────────────────────────────
    for plane in (args.planes or []):
        orbital_types = get_orbital_types(plane, args.family)
        results = []
        for a1, a2 in pairs:
            g = compute_grs_per_spin(
                a1, a2, coeffs, args.ef, eps, 0, n_dyson - 1, orbital_types,
                abs_per_type=(plane == 'SHELL_SUM'))
            if g is None or abs(g) < args.threshold:
                continue
            p1 = np.array([atoms[a1].x, atoms[a1].y, atoms[a1].z])
            p2 = np.array([atoms[a2].x, atoms[a2].y, atoms[a2].z])
            results.append((a1, a2, g, float(np.linalg.norm(p2 - p1)), None))

        results.sort(key=lambda r: -abs(r[2]))
        print(f"\n  {plane}: {len(results)} pairs above threshold")
        for a1, a2, g, dist, _ in results[:10]:
            print(f"    {a1:4d}-{a2:4d}: G_rs={g:14.6f}  d={dist:7.3f} A")

        write_results(results, plane, 'restricted', args.ef,
                      (0, n_dyson - 1), n_dyson - 1, n_dyson - 1, n_dyson,
                      args.threshold, orbital_types, args.family,
                      args.output_prefix, out_dir,
                      is_unrestricted=False, occupation_aware=False)
        print(f"  wrote {args.output_prefix}_{plane}.txt / .out")

    print(f"\n{'=' * 62}")
    print("COMPLETE")
    print(f"{'=' * 62}\n")


if __name__ == '__main__':
    main()
