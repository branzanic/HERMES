#!/usr/bin/env python3
"""
Exercise 01 -- Poles, cuts, and what the two solvable cases teach.
Companion numerics.  Atomic units: hbar = m_e = e = 1; energies in hartree.

    python3 ex01_numerics.py

Every number quoted in 01_poles_and_cuts.html is printed here.
Runtime ~20 s.  numpy only.
"""
import numpy as np

def rule(t): print("\n" + "="*76 + f"\n{t}\n" + "="*76)

def radial_H(N=1000, R=40.0, l=0, coulomb=True):
    """-1/2 d2/dr2 + l(l+1)/(2r^2) + V(r), Dirichlet at r=0 and r=R."""
    h = R/(N+1); r = np.arange(1, N+1)*h
    main = np.ones(N)/h**2 + l*(l+1)/(2*r**2)
    if coulomb: main -= 1.0/r
    off = -0.5*np.ones(N-1)/h**2
    return np.diag(main) + np.diag(off, 1) + np.diag(off, -1), r, h

def residue(H, E0, R=0.02, npts=64):
    """(1/2pi i) * contour integral of G(E)=(E-H)^-1 around E0.
    Trapezoid on a circle: geometric convergence, 64 points is plenty."""
    I = np.eye(len(H)); acc = np.zeros(H.shape, dtype=complex)
    for t in np.linspace(0, 2*np.pi, npts, endpoint=False):
        z = R*np.exp(1j*t)
        acc += np.linalg.inv((E0+z)*I - H) * z
    return (acc/npts).real

# ==========================================================================
rule("PART A  --  FREE PARTICLE: there is no pole")
Hf, rf, hf = radial_H(N=1200, R=60.0, coulomb=False)
wf = np.linalg.eigvalsh(Hf)
print(f"  lowest eigenvalue  = {wf.min():+.6e}      every E > 0")
print(f"  highest eigenvalue = {wf.max():+.4e}")
print("  -> no normalisable state below threshold, so G(E) has a BRANCH CUT, not a pole.")

rule("PART B  --  BELOW THRESHOLD: the cut turns into exponential decay")
print("  Continue to E < 0:  k = sqrt(2E) -> i*kappa, so exp(ikr)/r -> exp(-kappa r)/r")
print(f"\n  {'E (Ha)':>9} {'kappa = sqrt(2|E|)':>20} {'kappa fitted':>14} {'rel err':>9}   {'beta = 2 kappa':>14}")
i0 = 60
for E in (-0.1, -0.5, -2.0, -5.0):
    G = np.linalg.inv(E*np.eye(len(Hf)) - Hf)
    col = np.abs(G[i0, :]); sl = slice(i0+120, i0+500)
    k_fit  = -np.polyfit(rf[sl], np.log(col[sl]), 1)[0]
    k_pred = np.sqrt(2*abs(E))
    print(f"  {E:9.2f} {k_pred:20.6f} {k_fit:14.6f} {abs(k_fit-k_pred)/k_pred:8.2%}   {2*k_pred:14.6f}")
print("  -> beta is not an empirical fit parameter; it is sqrt(8m|E|)/hbar.")

rule("PART C  --  HYDROGEN 1s: a pole, whose residue is a projector")
H0, r0, h0 = radial_H(N=1000, R=40.0, l=0)
w0, V0 = np.linalg.eigh(H0)
print(f"  E(1s) = {w0[0]:.6f} Ha   (exact -0.500000, grid error {abs(w0[0]+0.5):.1e})")
P = residue(H0, w0[0], R=0.02); u = V0[:, 0]
print(f"  trace(residue)        = {np.trace(P):.8f}")
print(f"  ||residue - u u^T||   = {np.abs(P-np.outer(u,u)).max():.2e}    the residue IS the outer product")
print(f"  ||P@P - P||           = {np.abs(P@P-P).max():.2e}    it is idempotent: a projector")
print(f"  rank(residue)         = {np.linalg.matrix_rank(P, tol=1e-7)}")

rule("PART D  --  DEGENERACY: the trace counts states, and gives n^2")
H1, r1, h1 = radial_H(N=1000, R=40.0, l=1)
w1, V1 = np.linalg.eigh(H1)
print(f"  E(2s), l=0 = {w0[1]:.6f} Ha")
print(f"  E(2p), l=1 = {w1[0]:.6f} Ha     split from 2s by {abs(w0[1]-w1[0]):.1e} (grid artefact)")
t2s = np.trace(residue(H0, w0[1], R=0.01)); t2p = np.trace(residue(H1, w1[0], R=0.01))
print(f"  trace at the 2s pole        = {t2s:.6f}     1 state")
print(f"  trace at the 2p pole        = {t2p:.6f}     1 state per m; m = -1, 0, +1")
print(f"  total spectral weight at E2 = {t2s + 3*t2p:.6f}     = n^2 = 4")
print("  -> 'residue = 1' for 1s says TWO things: normalised, and non-degenerate.")

rule("PART E  --  COMPLETENESS: all residues sum to the identity")
rng = np.random.default_rng(3)
U, _ = np.linalg.qr(rng.normal(size=(8, 8)))
ev = np.array([-5., -2., -2., -2., 0.5, 1., 3., 4.])
Hd = U @ np.diag(ev) @ U.T
print("  engineered 8x8 spectrum: -5 (x1), -2 (x3), 0.5, 1, 3, 4")
tot = np.zeros((8, 8))
for e in sorted(set(ev)):
    Re = residue(Hd, e, R=0.4, npts=128); tot += Re
    print(f"    E = {e:+5.2f}:  trace = {np.trace(Re):.6f}   ||P^2-P|| = {np.abs(Re@Re-Re).max():.1e}")
print(f"  || sum of residues - I || = {np.abs(tot-np.eye(8)).max():.2e}")
bnd = sum(np.trace(residue(H0, w0[k], R=0.004)) for k in range(3))
print(f"\n  hydrogen: first three bound residues carry trace {bnd:.4f} out of dim {len(H0)}")
print("  -> bound states alone are NOT complete; the continuum carries the rest.")

rule("PART F  --  Z: what embedding costs, computed two independent ways")
n = 8; He = np.zeros((n, n))
for i, b in enumerate(np.linspace(-3, 3, n-1), start=1): He[i, i] = b
for i in range(1, n): He[0, i] = He[i, 0] = 0.45
w, V = np.linalg.eigh(He); k = np.argmax(np.abs(V[0, :])); Es = w[k]
Sig  = lambda E: sum(He[0,i]**2/(E-He[i,i]) for i in range(1, n))
dSig = lambda E, d=1e-6: (Sig(E+d)-Sig(E-d))/(2*d)
Zf, Zo = 1.0/(1.0-dSig(Es)), V[0, k]**2
print(f"  level at E=0.000 coupled to {n-1} others, V = 0.45;  pole moves to E* = {Es:+.6f}")
print(f"  Z = [1 - dSigma/dE]^-1  = {Zf:.6f}")
print(f"  Z = |<P|psi*>|^2        = {Zo:.6f}")
print(f"  they agree to            {abs(Zf-Zo):.1e}")
print(f"  weight lost to the rest = {1-Zo:.6f}")
print(f"  P-weight over ALL poles = {sum(V[0,j]**2 for j in range(n)):.10f}")
print("  -> Z = 1 is not special to hydrogen; it is what 'genuinely one-body' MEANS.")

rule("PART G  --  unit trace is an ORTHONORMALITY statement")
rng = np.random.default_rng(11)
A = rng.normal(size=(5, 5)); S = A@A.T/6 + np.eye(5)
d = np.sqrt(np.diag(S)); S = S/np.outer(d, d)
Hq = rng.normal(size=(5, 5)); Hq = (Hq+Hq.T)/2
sv, sU = np.linalg.eigh(S); X = sU @ np.diag(sv**-0.5) @ sU.T   # S^{-1/2}
eg, Cp = np.linalg.eigh(X @ Hq @ X); C = X @ Cp
off = np.abs(S - np.diag(np.diag(S))).max()
naive  = np.sum(C[:, 0]**2)
proper = C[:, 0] @ S @ C[:, 0]
print(f"  non-orthogonal basis, largest off-diagonal overlap |S_rs| = {off:.3f}")
print(f"  sum_r C_rk^2          = {naive:.6f}   <- the trace you get if you ignore S")
print(f"  sum_rs C_rk S_rs C_sk = {proper:.6f}   <- the real one")
print(f"  error in the residue trace = {abs(naive-proper)/proper:.1%}")
print("  -> 'the residue has unit trace' and 'C_rk C_sk are honest spectral weights'")
print("     are the same sentence.  That is the NAO requirement, in one line.")
print("\nDone.")
