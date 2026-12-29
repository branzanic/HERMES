"""Numerics for the GMH / CDFT / FODFT lesson. Tight-binding D-B..B-A chains.
Reference T_DA is the off-diagonal of the exact Lowdin-partitioned 2x2."""
import numpy as np
np.set_printoptions(precision=6, suppress=True)

def chain(N, eps_B=0.0, t=0.08, v=0.08, eps_D=-1.0, eps_A=-1.0):
    n = N + 2
    H = np.zeros((n, n))
    H[0,0] = eps_D; H[-1,-1] = eps_A
    for i in range(1, N+1): H[i,i] = eps_B
    H[0,1] = H[1,0] = v; H[N,N+1] = H[N+1,N] = v
    for i in range(1, N): H[i,i+1] = H[i+1,i] = t
    return H

def exact_2x2(H, E):
    """Lowdin partitioning onto the two terminal sites -> exact diabatic 2x2."""
    n = H.shape[0]; P = [0, n-1]; Q = list(range(1, n-1))
    HPP = H[np.ix_(P,P)]; HPQ = H[np.ix_(P,Q)]
    HQP = H[np.ix_(Q,P)]; HQQ = H[np.ix_(Q,Q)]
    GQ = np.linalg.inv(E*np.eye(len(Q)) - HQQ)
    return HPP + HPQ @ GQ @ HQP

def adiabatic_pair(H):
    w, V = np.linalg.eigh(H)
    wt = V[0,:]**2 + V[-1,:]**2
    k = np.sort(np.argsort(wt)[-2:])
    k = k[np.argsort(w[k])]
    return w[k[0]], w[k[1]], V[:,k[0]], V[:,k[1]]

def gmh(H):
    """Generalized Mulliken-Hush from adiabatic quantities only.
    H_ab = mu_12 * dE / sqrt((mu_11 - mu_22)^2 + 4 mu_12^2)"""
    n = H.shape[0]
    x = np.arange(n, dtype=float)          # site positions; mu = diag(x)
    E1, E2, p1, p2 = adiabatic_pair(H)
    m11 = p1 @ (x*p1); m22 = p2 @ (x*p2); m12 = p1 @ (x*p2)
    dE = E2 - E1
    return abs(m12) * dE / np.sqrt((m11 - m22)**2 + 4*m12**2)

print("="*72)
print("E1.  GMH vs HALF-THE-SPLITTING, AS THE DONOR/ACCEPTOR ARE DETUNED")
print("="*72)
print("  GMH exists because dE/2 is only the coupling AT resonance.")
print("  Reference = off-diagonal of the exact Lowdin 2x2 at E = mean diabatic energy.\n")
print(f"  {'detune':>8} {'exact T_DA':>13} {'dE/2 (naive)':>14} {'GMH':>13} "
      f"{'naive err':>10} {'GMH err':>9}")
for d in (0.0, 0.002, 0.005, 0.01, 0.02, 0.05):
    H = chain(3, t=0.08, v=0.08, eps_D=-1.0 - d/2, eps_A=-1.0 + d/2)
    E1, E2, _, _ = adiabatic_pair(H)
    Em = 0.5*(E1 + E2)
    heff = exact_2x2(H, Em)
    T_exact = abs(heff[0,1])
    naive = 0.5*abs(E2 - E1)
    g = gmh(H)
    print(f"  {d:8.3f} {T_exact:13.6e} {naive:14.6e} {g:13.6e} "
          f"{naive/T_exact:9.2f}x {g/T_exact:8.4f}x")

print(); print("="*72)
print("E2.  FRAGMENT-ORBITAL (FODFT-style) COUPLING: <D|H|A> FROM ISOLATED FRAGMENTS")
print("="*72)
print("  Bridge-mediated: donor and acceptor have NO direct matrix element.\n")
print(f"  {'bridge sites':>13} {'exact T_DA':>13} {'fragment <D|H|A>':>18} {'ratio':>8}")
for N in (1, 2, 3, 5):
    H = chain(N, t=0.08, v=0.08)
    E1, E2, _, _ = adiabatic_pair(H)
    T = abs(exact_2x2(H, 0.5*(E1+E2))[0,1])
    frag = abs(H[0, -1])                   # the bare donor-acceptor element
    print(f"  {N:>13} {T:13.6e} {frag:18.6e} {frag/T:8.4f}")
print("\n  Now a DIRECT dimer -- donor and acceptor adjacent, no bridge at all:")
Hd = np.array([[-1.0, 0.08], [0.08, -1.0]])
w = np.linalg.eigvalsh(Hd)
print(f"    exact T_DA        {0.5*abs(w[1]-w[0]):.6e}")
print(f"    fragment <D|H|A>  {abs(Hd[0,1]):.6e}")
print(f"    ratio             {abs(Hd[0,1])/(0.5*abs(w[1]-w[0])):.6f}")

print(); print("="*72)
print("E3.  CONSTRAINED DIABATISATION (CDFT-style): LOCALISE, THEN COUPLE")
print("="*72)
print("  H(lam) = H + lam*(P_A - P_D); push charge onto one side, read the coupling off")
print("  the two constrained states with the overlap-corrected 2x2.\n")
N = 3
H = chain(N, t=0.08, v=0.08)
n = H.shape[0]
E1a, E2a, _, _ = adiabatic_pair(H)
T_ref = abs(exact_2x2(H, 0.5*(E1a+E2a))[0,1])
PD = np.zeros((n,n)); PD[0,0] = 1.0
PA = np.zeros((n,n)); PA[-1,-1] = 1.0
print(f"  {'lambda':>8} {'q on donor':>11} {'S_DA':>11} {'T_DA (CDFT)':>13} {'/ exact':>9}")
for lam in (0.02, 0.05, 0.1, 0.3, 1.0, 3.0):
    wD, VD = np.linalg.eigh(H + lam*(PA - PD))   # favours the donor site
    wA, VA = np.linalg.eigh(H + lam*(PD - PA))   # favours the acceptor site
    D = VD[:, 0]; A = VA[:, 0]
    if D[0] < 0: D = -D
    if A[-1] < 0: A = -A
    S = D @ A
    HDD = D @ H @ D; HAA = A @ H @ A; HDA = D @ H @ A
    T = abs((HDA - 0.5*(HDD + HAA)*S) / (1 - S**2))
    print(f"  {lam:8.3f} {D[0]**2:11.5f} {S:11.3e} {T:13.6e} {T/T_ref:9.4f}")
print(f"\n  exact reference T_DA = {T_ref:.6e}")

print(); print("="*72)
print("E4.  ALL THREE RETURN A SCALAR -- WHICH CANNOT DISTINGUISH THESE TWO SYSTEMS")
print("="*72)
def two_branch(tu, tl, v=0.08, eps=-1.0):
    H = np.zeros((6,6)); H[0,0]=H[5,5]=eps
    H[0,1]=H[1,0]=v; H[1,2]=H[2,1]=tu; H[2,5]=H[5,2]=v
    H[0,3]=H[3,0]=v; H[3,4]=H[4,3]=tl; H[4,5]=H[5,4]=v
    return H
def coupling(H):
    E1, E2, _, _ = adiabatic_pair(H)
    n = H.shape[0]; P=[0,n-1]; Q=[i for i in range(n) if i not in P]
    E = 0.5*(E1+E2)
    GQ = np.linalg.inv(E*np.eye(len(Q)) - H[np.ix_(Q,Q)])
    return abs((H[np.ix_(P,P)] + H[np.ix_(P,Q)] @ GQ @ H[np.ix_(Q,P)])[0,1]), E
# tune the single-branch case to match the balanced two-branch T_DA
Hbal = two_branch(0.08, 0.08); Tbal, Ebal = coupling(Hbal)
lo, hi = 0.08, 0.40
for _ in range(60):
    mid = 0.5*(lo+hi)
    T, _ = coupling(two_branch(mid, 0.0))
    if T < Tbal: lo = mid
    else: hi = mid
tu_eq = 0.5*(lo+hi)
Hone = two_branch(tu_eq, 0.0); Tone, Eone = coupling(Hone)
print(f"  system A: two equal branches, tu = tl = 0.080   T_DA = {Tbal:.6e}")
print(f"  system B: one branch only,    tu = {tu_eq:.5f}, tl = 0   T_DA = {Tone:.6e}")
print(f"  difference in T_DA: {abs(Tbal-Tone)/Tbal*100:.4f} %   <- indistinguishable")
print("\n  but the propagator between the bridge sites is not:")
for lab, Hx, Ex in (('A (two branches)', Hbal, Ebal), ('B (one branch)', Hone, Eone)):
    G = np.linalg.inv(Ex*np.eye(6) - Hx)
    print(f"    {lab:18}  G(upper 1-2) = {G[1,2]:+.4e}   G(lower 3-4) = {G[3,4]:+.4e}")
