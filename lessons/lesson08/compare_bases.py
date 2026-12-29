#!/usr/bin/env python3
"""The same G_rs computed in three bases: raw AO, Lowdin, and HERMES NAO."""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hf_no import build_basis, build_integrals, nuclear_repulsion, scf_rhf
from hermes_nao_bridge import three_bases, grs

HA = 27.211386

def run(name, atoms, n_elec, pair, one_electron=False):
    basis = build_basis(atoms, "sto-3g")
    S, T, V, ERI = build_integrals(basis, atoms)
    if one_electron:                      # H2+: Fock = Hcore, no SCF
        eps, C = eigh(T+V, S)
        P = np.outer(C[:,0], C[:,0])      # one electron in sigma
    else:
        _, eps, C, D, _, _ = scf_rhf(S, T+V, ERI, n_elec, nuclear_repulsion(atoms),
                                     basis=basis, atoms=atoms, basis_name="sto-3g")
        P = D
    Cs, ao_list, occ = three_bases(basis, S, C, P)
    r, s = pair
    n_occ = max(1, n_elec // 2)
    ef = 0.5*(eps[n_occ-1] + eps[n_occ])  # midgap
    print(f"\n  === {name} ===   {len(basis)} basis functions, E_F = midgap = {ef:+.5f} Ha")
    print(f"      pair: AO index {r} ({ao_list[r].element}{ao_list[r].atom_idx}"
          f" {ao_list[r].get_orbital_type()})  <->  {s} ({ao_list[s].element}"
          f"{ao_list[s].atom_idx} {ao_list[s].get_orbital_type()})")
    print(f"      {'basis':8s} {'orthonormal?':>13s} {'G_rs (Ha^-1)':>14s}")
    for lab, Cb in Cs.items():
        M = Cb.T @ Cb
        dev = np.abs(M - np.eye(M.shape[0])).max()
        print(f"      {lab:8s} {('yes' if dev<1e-8 else f'NO ({dev:.2e})'):>13s} "
              f"{grs(Cb, r, s, ef, eps):14.6f}")
    return Cs, eps, ao_list

print("Three bases, one molecule. Only two of them are entitled to be called")
print("a sum over intermediate states.")
run("H2+  (1 electron)", [("H",[0,0,0]),("H",[0,0,1.06])], 1, (0,1), one_electron=True)
run("H2   (2 electrons)", [("H",[0,0,0]),("H",[0,0,0.74])], 2, (0,1))
run("HeH+ (2 electrons)", [("He",[0,0,0]),("H",[0,0,0.772])], 2, (0,1))
run("H2O  (10 electrons)", [("O",[0,0,0.11726]),("H",[0,0.75740,-0.46905]),
                            ("H",[0,-0.75740,-0.46905])], 10, (5,6))
