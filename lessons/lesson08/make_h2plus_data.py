#!/usr/bin/env python3
"""H2+ from scratch: integrals -> Lowdin -> G_rs, term by term.

H2+ is the smallest system in which Golden Rule No. 1 can be written out in full. One
electron, two basis functions, therefore exactly TWO intermediate states in the sum --
so every term in

    G_rs = sum_k  C_rk C_sk / (E_F - eps_k)

can be printed and checked by hand. No SCF is needed: with one electron the Fock operator
IS the core Hamiltonian, so solving H c = eps S c gives the exact (in-basis) orbitals.

The Lowdin step is what makes the sum an instance of Golden Rule No. 1 rather than a
formal lookalike: eq. (2) sums over ORTHONORMAL intermediate states, and the AO basis is
not orthonormal. With X = S^(-1/2) the orthogonalised atom-centred functions are
    |phi~_r> = sum_s X_sr |phi_s>,   and    C~ = S^(1/2) C
which satisfies C~^T C~ = C^T S C = I.

Emits h2plus.json for the lesson's interactive figure.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, sqrtm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hf_no import build_basis, build_integrals, nuclear_repulsion, BOHR

HA = 27.211386

def solve(R_ang, basis_name="sto-3g"):
    """One-electron H2+ at bond length R (Angstrom). Returns everything the lesson needs."""
    atoms = [("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, R_ang])]
    basis = build_basis(atoms, basis_name)
    S, T, V, ERI = build_integrals(basis, atoms)
    Hcore = T + V                       # one electron: no Coulomb, no exchange
    eps, C = eigh(Hcore, S)             # generalised eigenproblem, C^T S C = I
    X_half = np.real(sqrtm(S))          # S^(1/2)
    Ct = X_half @ C                     # coefficients in the Lowdin (orthonormal) basis
    return dict(R=R_ang, S=S, eps=eps, C=C, Ct=Ct,
                Enuc=nuclear_repulsion(atoms), n_bf=len(basis))

# --- the reference geometry -------------------------------------------------
d = solve(1.06)                          # H2+ equilibrium, ~2.00 bohr
eps, Ct, S = d["eps"], d["Ct"], d["S"]
print(f"  H2+ at R = {d['R']} A, STO-3G, {d['n_bf']} basis functions")
print(f"    overlap  S_12 = {S[0,1]:.6f}")
print(f"    eps_sigma  = {eps[0]:+.6f} Ha = {eps[0]*HA:+.4f} eV")
print(f"    eps_sigma* = {eps[1]:+.6f} Ha = {eps[1]*HA:+.4f} eV")
print(f"    splitting  = {(eps[1]-eps[0])*HA:.4f} eV")
print(f"    E(H2+) = eps_sigma + Enuc = {eps[0]+d['Enuc']:.6f} Ha")
print()
print("  AO-basis coefficients C (not orthonormal):")
for k in range(2): print(f"    MO{k+1}: [{d['C'][0,k]:+.6f}, {d['C'][1,k]:+.6f}]")
print("  Lowdin-basis coefficients C~ = S^(1/2) C  (orthonormal):")
for k in range(2): print(f"    MO{k+1}: [{Ct[0,k]:+.6f}, {Ct[1,k]:+.6f}]   (expect +-1/sqrt2 = {1/np.sqrt(2):.6f})")
print(f"  check C~^T C~ = I : max deviation {np.abs(Ct.T@Ct - np.eye(2)).max():.2e}")

# --- G_12 term by term, and the analytic check ------------------------------
def g12_terms(ef):
    return [Ct[0,k]*Ct[1,k]/(ef-eps[k]) for k in range(2)]

mid = 0.5*(eps[0]+eps[1]); delta = eps[1]-eps[0]
t = g12_terms(mid)
print(f"\n  at E_F = midgap = {mid:+.6f} Ha:")
print(f"    term(sigma)  = {t[0]:+.6f}      term(sigma*) = {t[1]:+.6f}")
print(f"    G_12 = {sum(t):+.6f} Ha^-1     analytic 2/Delta = {2/delta:+.6f}")

# --- a distance scan, for the beta-decay panel ------------------------------
scan_R = [round(x,2) for x in np.arange(0.5, 4.01, 0.1)]
dist = []
for R in scan_R:
    dd = solve(R)
    m = 0.5*(dd["eps"][0]+dd["eps"][1])
    g = sum(dd["Ct"][0,k]*dd["Ct"][1,k]/(m-dd["eps"][k]) for k in range(2))
    dist.append(dict(R=R, S12=float(dd["S"][0,1]), eps=[float(x) for x in dd["eps"]],
                     g_mid=float(g)))

out = dict(
    R=d["R"], n_bf=d["n_bf"], S12=float(S[0,1]),
    eps=[float(x) for x in eps], eps_eV=[float(x*HA) for x in eps],
    C=[[float(x) for x in row] for row in d["C"]],
    Ct=[[float(x) for x in row] for row in Ct],
    midgap=float(mid), delta=float(delta), Enuc=float(d["Enuc"]),
    distance_scan=dist)
Path("lesson08/h2plus.json").write_text(json.dumps(out, indent=1))
print(f"\n  -> lesson08/h2plus.json   (distance scan: {len(dist)} points)")
