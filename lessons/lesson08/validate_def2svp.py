#!/usr/bin/env python3
"""Audit def2-SV(P) using an invariant that survives normalisation conventions.

A first attempt compared overlap eigenvalues and reported large mismatches for N2 and H2O.
That test was wrong: hf_no normalises each Cartesian d component to unity individually,
whereas PySCF normalises the shell, and the two differ by a diagonal rescaling of the
basis functions. Rescaling changes S and its spectrum but not the SPAN of the basis, so it
cannot change a variational energy. Total RHF energy is the right invariant, and it is
also the sharper test: it depends on every exponent and contraction coefficient.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hf_no import build_basis, build_integrals, nuclear_repulsion, scf_rhf, DEF2SVP
from pyscf import gto, scf

print(f"  elements in hf_no's DEF2SVP table: {sorted(DEF2SVP)}\n")
CASES = [("H2",  [("H",[0,0,0]),("H",[0,0,0.74])], 2),
         ("N2",  [("N",[0,0,0]),("N",[0,0,1.0977])], 14),
         ("H2O", [("O",[0,0,0.11726]),("H",[0,0.75740,-0.46905]),
                  ("H",[0,-0.75740,-0.46905])], 10),
         ("NH3", [("N",[0,0,0.1173]),("H",[0,0.9377,-0.2737]),
                  ("H",[0.8121,-0.4689,-0.2737]),("H",[-0.8121,-0.4689,-0.2737])], 10)]
print(f"  {'system':6s} {'n_bf':>5s} {'hf_no.py':>16s} {'PySCF (cart)':>16s} {'diff (Ha)':>12s}  verdict")
print("  " + "-"*74)
bad = 0
for name, atoms, n_elec in CASES:
    basis = build_basis(atoms, "def2-svp")
    S, T, V, ERI = build_integrals(basis, atoms)
    E, *_ = scf_rhf(S, T+V, ERI, n_elec, nuclear_repulsion(atoms),
                    basis=basis, atoms=atoms, basis_name="def2-svp")
    m = gto.M(atom=[(s, tuple(c)) for s, c in atoms], basis="def2-svp",
              unit="Angstrom", verbose=0, cart=True)
    Eref = scf.RHF(m).run(verbose=0).e_tot
    d = abs(E - Eref); bad += d > 1e-7
    print(f"  {name:6s} {len(basis):5d} {E:16.9f} {Eref:16.9f} {d:12.2e}  "
          f"{'ok' if d <= 1e-7 else 'MISMATCH'}")
print(f"\n  {'def2-SV(P) table is correct for H, N, O' if not bad else str(bad)+' MISMATCH(ES)'}")
