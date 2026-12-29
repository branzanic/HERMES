"""Numerics for the tunnelling-currents lesson. Tight-binding D-B...B-A chain.
hbar = 1 throughout, so J has units of energy and T_DA = sum of J across a cut."""
import numpy as np
np.set_printoptions(precision=6, suppress=True)

def chain(N, eps_B=0.0, t=0.08, v=0.08, eps_DA=-1.0):
    n = N + 2
    H = np.zeros((n, n))
    H[0, 0] = H[-1, -1] = eps_DA
    for i in range(1, N+1): H[i, i] = eps_B
    H[0, 1] = H[1, 0] = v
    H[N, N+1] = H[N+1, N] = v
    for i in range(1, N): H[i, i+1] = H[i+1, i] = t
    return H

def diabatic_pair(H):
    """At resonance the two D/A-like eigenstates are symmetric/antisymmetric.
    Their sum and difference are the localised diabatic states, and half their
    splitting is T_DA."""
    w, V = np.linalg.eigh(H)
    n = H.shape[0]
    # the two states with the largest amplitude on the terminal sites
    wt = V[0, :]**2 + V[-1, :]**2
    k = np.argsort(wt)[-2:]
    k = k[np.argsort(w[k])]              # lower, upper
    lo, up = V[:, k[0]], V[:, k[1]]
    E0 = 0.5*(w[k[0]] + w[k[1]])
    T_DA = 0.5*(w[k[1]] - w[k[0]])
    D = (lo + up)/np.sqrt(2.0)
    A = (lo - up)/np.sqrt(2.0)
    if abs(D[-1]) > abs(D[0]): D, A = A, D      # D localised on site 0
    return D, A, E0, T_DA, w[k]

def currents(H, D, A):
    """J_ab = H_ab (D_a A_b - A_a D_b)   in an orthonormal basis, hbar = 1."""
    return H * (np.outer(D, A) - np.outer(A, D))

print("="*70); print("SETUP"); print("="*70)
N = 5
H = chain(N)
n = H.shape[0]
D, A, E0, T_DA, pair = diabatic_pair(H)
print(f"  chain: D - B1..B{N} - A      ({n} sites)")
print(f"  the two D/A-like eigenvalues {pair}")
print(f"  E0 = {E0:.8f}   T_DA = (E+ - E-)/2 = {T_DA:.6e}")
print(f"  |D> amplitudes {D}")
print(f"  |A> amplitudes {A}")

J = currents(H, D, A)
print(); print("="*70); print("P1.  ANTISYMMETRY   J_ab = -J_ba"); print("="*70)
print(f"  max |J + J^T| = {np.abs(J + J.T).max():.3e}")

print(); print("="*70); print("P2.  CONSERVATION: net current at each BRIDGE atom is zero"); print("="*70)
div = J.sum(axis=1)
print(f"  {'site':>6}  {'net outflow':>14}")
for i in range(n):
    lab = 'D' if i == 0 else ('A' if i == n-1 else f'B{i}')
    print(f"  {lab:>6}  {div[i]:14.6e}")
print(f"\n  max |net outflow| over bridge atoms only: {np.abs(div[1:-1]).max():.3e}")
print(f"  net outflow at D: {div[0]:+.6e}   at A: {div[-1]:+.6e}   (sum {div.sum():+.3e})")

print(); print("="*70); print("P3.  THE SURFACE SUM IS INDEPENDENT OF WHERE YOU CUT"); print("="*70)
print(f"  {'cut after':>11}  {'sum of J across cut':>21}  {'/ T_DA':>10}")
for c in range(0, n-1):
    left = list(range(0, c+1)); right = list(range(c+1, n))
    flux = J[np.ix_(left, right)].sum()
    lab = 'D' if c == 0 else f'B{c}'
    print(f"  {lab:>11}  {flux:21.6e}  {flux/T_DA:10.6f}")

print(); print("="*70)
print("P4.  J IS A FLUX, G IS AN AMPLITUDE -- SAME MODEL, SIDE BY SIDE")
print("="*70)
G = np.linalg.inv(E0*np.eye(n) - H)
print(f"  G symmetric?   max|G - G^T| = {np.abs(G-G.T).max():.3e}")
print(f"  J symmetric?   max|J - J^T| = {np.abs(J-J.T).max():.3e}   <- it is ANTIsymmetric")
print(f"  G conserved?   max|row sum of G| over bridge = {np.abs(G.sum(axis=1)[1:-1]).max():.3e}")
print(f"  J conserved?   max|row sum of J| over bridge = {np.abs(J.sum(axis=1)[1:-1]).max():.3e}")

print(); print("="*70)
print("P5.  TWO PARALLEL ROUTES: J SPLITS THE FLUX, AND THE SPLIT ADDS UP")
print("="*70)
# D(0) - a1(1) - a2(2) - A(5)      upper branch, hopping tu
#      \ b1(3) - b2(4) /           lower branch, hopping tl
def two_branch(tu, tl, v=0.08, eps_DA=-1.0):
    n = 6
    H = np.zeros((n, n)); H[0,0]=H[5,5]=eps_DA
    H[0,1]=H[1,0]=v;  H[1,2]=H[2,1]=tu;  H[2,5]=H[5,2]=v
    H[0,3]=H[3,0]=v;  H[3,4]=H[4,3]=tl;  H[4,5]=H[5,4]=v
    return H
print(f"  {'tu':>6} {'tl':>6}  {'T_DA':>12}  {'J upper':>12}  {'J lower':>12}  {'sum/T_DA':>9}")
for tu, tl in [(0.08,0.08), (0.08,0.04), (0.08,0.02), (0.08,-0.08)]:
    Hb = two_branch(tu, tl)
    Db, Ab, E0b, T, _ = diabatic_pair(Hb)
    Jb = currents(Hb, Db, Ab)
    up = Jb[1,2]            # flux along the upper branch
    lo = Jb[3,4]            # flux along the lower branch
    print(f"  {tu:6.2f} {tl:6.2f}  {T:12.4e}  {up:12.4e}  {lo:12.4e}  {(up+lo)/T:9.5f}")
print("\n  last row: the two branches carry OPPOSITE flux -- destructive interference,")
print("  and the total still equals T_DA because the currents add with sign.")
