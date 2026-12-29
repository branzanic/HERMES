#!/usr/bin/env python3
"""Check every STO-3G element against PySCF.

The exponents added to hf_no.py were transcribed, so they must be verified rather than
trusted. Total RHF energy is the sharpest single test: it depends on every exponent and
contraction coefficient through both the integrals and the SCF.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hf_no import build_basis, build_integrals, nuclear_repulsion, scf_rhf, ATOMIC_Z
from pyscf import gto, scf

CASES = [
    ("He atom",  [("He", [0,0,0])],                              2),
    ("LiH",      [("Li", [0,0,0]), ("H", [0,0,1.5949])],         4),
    ("Be atom",  [("Be", [0,0,0])],                              4),
    ("BH",       [("B",  [0,0,0]), ("H", [0,0,1.2324])],         6),
    ("CO",       [("C",  [0,0,0]), ("O", [0,0,1.1283])],        14),
    ("HF",       [("H",  [0,0,0]), ("F", [0,0,0.9168])],        10),
    ("Ne atom",  [("Ne", [0,0,0])],                             10),
    ("H2O",      [("O",[0,0,0.11726]),("H",[0,0.75740,-0.46905]),
                  ("H",[0,-0.75740,-0.46905])],                 10),
    ("BH3NH3",   [("B",[0,0,0]),("N",[0,0,1.6576]),
                  ("H",[1.0930,0,-0.3720]),("H",[-0.5465,0.9466,-0.3720]),
                  ("H",[-0.5465,-0.9466,-0.3720]),
                  ("H",[0.5750,0.9959,1.9800]),("H",[0.5750,-0.9959,1.9800]),
                  ("H",[-1.1500,0,1.9800])],                    18),
]
print(f"  {'system':12s} {'hf_no.py':>16s} {'PySCF':>16s} {'diff (Ha)':>12s}  {'n_bf':>4s}")
print("  " + "-"*68)
bad = 0
for name, atoms, n_elec in CASES:
    basis = build_basis(atoms, "sto-3g")
    S, T, V, ERI = build_integrals(basis, atoms)
    E, eps, C, D, S2, _ = scf_rhf(S, T+V, ERI, n_elec, nuclear_repulsion(atoms),
                                  basis=basis, atoms=atoms, basis_name="sto-3g")
    m = gto.M(atom=[(s, tuple(c)) for s, c in atoms], basis="sto-3g",
              unit="Angstrom", verbose=0)
    Eref = scf.RHF(m).run(verbose=0).e_tot
    d = abs(E - Eref); bad += d > 1e-7
    print(f"  {name:12s} {E:16.9f} {Eref:16.9f} {d:12.2e}  {len(basis):4d}"
          + ("   <-- MISMATCH" if d > 1e-7 else ""))
print(f"\n  {'all elements agree with PySCF' if not bad else str(bad)+' MISMATCH(ES)'}")
