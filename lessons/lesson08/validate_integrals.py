#!/usr/bin/env python3
"""Compare integrals against PySCF, with no SCF in the way.

Total-energy comparison confounds two things: whether the basis exponents are right, and
whether the SCF converged to the same solution. The overlap and core-Hamiltonian spectra
depend only on the basis, and their eigenvalues are independent of basis-function
ordering, so this isolates the first question.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hf_no import build_basis, build_integrals
from pyscf import gto

CASES = [
    ("He",  [("He",[0,0,0])]),                 ("Li2", [("Li",[0,0,0]),("Li",[0,0,2.673])]),
    ("Be",  [("Be",[0,0,0])]),                 ("BH",  [("B",[0,0,0]),("H",[0,0,1.2324])]),
    ("C2",  [("C",[0,0,0]),("C",[0,0,1.243])]),("F2",  [("F",[0,0,0]),("F",[0,0,1.412])]),
    ("Ne",  [("Ne",[0,0,0])]),                 ("H2O", [("O",[0,0,0.11726]),
                                                        ("H",[0,0.75740,-0.46905]),
                                                        ("H",[0,-0.75740,-0.46905])]),
    ("N2",  [("N",[0,0,0]),("N",[0,0,1.0977])]),
]
print(f"  {'system':6s} {'n_bf':>4s} {'max |dS| eig':>13s} {'max |dHcore| eig':>17s}  verdict")
print("  " + "-"*62)
bad = 0
for name, atoms in CASES:
    basis = build_basis(atoms, "sto-3g")
    S, T, V, _ = build_integrals(basis, atoms)
    m = gto.M(atom=[(s, tuple(c)) for s, c in atoms], basis="sto-3g", unit="Angstrom", verbose=0)
    Sr = m.intor("int1e_ovlp"); Hr = m.intor("int1e_kin") + m.intor("int1e_nuc")
    dS = np.abs(np.sort(np.linalg.eigvalsh(S)) - np.sort(np.linalg.eigvalsh(Sr))).max()
    dH = np.abs(np.sort(np.linalg.eigvalsh(T+V)) - np.sort(np.linalg.eigvalsh(Hr))).max()
    ok = dS < 1e-9 and dH < 1e-8; bad += not ok
    print(f"  {name:6s} {len(basis):4d} {dS:13.2e} {dH:17.2e}  {'ok' if ok else 'BASIS MISMATCH'}")
print(f"\n  {'every element reproduces PySCF integrals' if not bad else str(bad)+' basis error(s)'}")
