#!/usr/bin/env python3
"""Regenerate the STO-3G lesson data files built with the wrong hydrogen exponent.

hf_no.py's H 2nd STO-3G exponent read 0.62353024 against a correct 0.62391373. Only the
H-containing files are affected; N2 and NO carry no hydrogen and are verified unchanged
rather than assumed so. Field layout matches what main() writes: S, energies, labels,
E_total, Enuc.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hf_no import (build_basis, build_integrals, nuclear_repulsion, scf_rhf, scf_uhf,
                   MOLECULES)

L = Path(__file__).resolve().parent.parent
TARGETS = [("H2", "sto-3g", 2, None), ("H2O", "sto-3g", 10, None),
           ("N2", "sto-3g", 14, None), ("NO", "sto-3g", None, (8, 7))]

for name, bname, n_elec, uhf in TARGETS:
    mol = MOLECULES[name]; atoms = mol["atoms"]
    basis = build_basis(atoms, bname)
    S, T, V, ERI = build_integrals(basis, atoms)
    Enuc = nuclear_repulsion(atoms)
    labels = [f"{bf.element}{bf.atom_idx+1}" for bf in basis]
    if uhf:
        E, ea, eb, *_ = scf_uhf(S, T+V, ERI, uhf[0], uhf[1], Enuc,
                                basis=basis, atoms=atoms, basis_name=bname)
        energies = np.concatenate([ea, eb])
    else:
        E, eps, *_ = scf_rhf(S, T+V, ERI, n_elec, Enuc,
                             basis=basis, atoms=atoms, basis_name=bname)
        energies = eps
    f = L / f"hf_data_{name}_{bname.replace('-','')}.npz"
    old = float(np.load(f, allow_pickle=True)["E_total"]) if f.exists() else float("nan")
    np.savez(f, S=S, energies=np.array(energies), labels=np.array(labels),
             E_total=E, Enuc=Enuc)
    tag = "unchanged" if abs(E-old) < 1e-12 else f"CHANGED by {abs(E-old):.2e}"
    print(f"  {f.name:26s} {old:16.9f} -> {E:16.9f}   {tag}")
