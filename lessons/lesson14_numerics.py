"""Numerics for Lesson 14: Lowdin partitioning. Every number in the lesson comes
from here. Tight-binding D-B...B-A chains, atomic units throughout."""
import numpy as np
np.set_printoptions(precision=6, suppress=True)

def chain(N, eps_B=0.0, t=0.05, v=0.05, eps_D=-1.0, eps_A=-1.0):
    """D - B_1 - ... - B_N - A.  Returns (H, P index list, Q index list).
    eps_D/eps_A are the donor/acceptor site energies (degenerate => resonance
    condition satisfied at E = eps_D). v couples D-B1 and BN-A; t is B-B."""
    n = N + 2
    H = np.zeros((n, n))
    H[0, 0] = eps_D
    H[-1, -1] = eps_A
    for i in range(1, N + 1):
        H[i, i] = eps_B
    H[0, 1] = H[1, 0] = v
    H[N, N + 1] = H[N + 1, N] = v
    for i in range(1, N):
        H[i, i + 1] = H[i + 1, i] = t
    P = [0, n - 1]
    Q = list(range(1, n - 1))
    return H, P, Q

def partition(H, P, Q, E):
    HPP = H[np.ix_(P, P)]; HPQ = H[np.ix_(P, Q)]
    HQP = H[np.ix_(Q, P)]; HQQ = H[np.ix_(Q, Q)]
    GQ = np.linalg.inv(E * np.eye(len(Q)) - HQQ)
    Sigma = HPQ @ GQ @ HQP            # the self-energy in P
    Heff = HPP + Sigma
    return Heff, Sigma, GQ

print("=" * 72)
print("E1.  EXACT PARTITIONING  vs  McCONNELL  (t/Delta)^N")
print("=" * 72)
# tunnelling energy at the degenerate donor/acceptor level; bridge at 0
eps_D = -1.0          # Hartree-ish; Delta = E - eps_B = -1.0
v, t = 0.05, 0.05
print(f"  eps_D = eps_A = {eps_D},  eps_B = 0,  v = {v},  t = {t}")
print(f"  E = eps_D = {eps_D}  =>  Delta = E - eps_B = {eps_D}\n")
print(f"  {'N':>2}  {'exact T_DA':>13}  {'McConnell':>13}  {'ratio':>8}  {'decay/step':>11}")
prev = None
for N in range(1, 9):
    H, P, Q = chain(N, eps_B=0.0, t=t, v=v, eps_D=eps_D, eps_A=eps_D)
    Heff, Sig, GQ = partition(H, P, Q, eps_D)
    T_exact = Heff[0, 1]
    Delta = eps_D - 0.0
    # McConnell: T = (v^2/Delta) (t/Delta)^(N-1)
    T_mc = (v ** 2 / Delta) * (t / Delta) ** (N - 1)
    r = T_exact / T_mc
    step = '' if prev is None else f"{T_exact/prev:11.5f}"
    print(f"  {N:>2}  {T_exact:13.6e}  {T_mc:13.6e}  {r:8.5f}  {step}")
    prev = T_exact
print(f"\n  asymptotic per-step decay predicted by t/Delta = {t/Delta:.5f}")

print()
print("=" * 72)
print("E2.  THE NEUMANN SERIES IS A SUM OVER WALKS ON THE BRIDGE GRAPH")
print("=" * 72)
N = 4
H, P, Q = chain(N, eps_B=0.0, t=t, v=v, eps_D=eps_D, eps_A=eps_D)
HQQ = H[np.ix_(Q, Q)]
E = eps_D
D0 = E * np.eye(N) - np.diag(np.diag(HQQ))     # diagonal part  = Delta * I
W  = HQQ - np.diag(np.diag(HQQ))               # the off-diagonal hopping itself
# E*I - HQQ = D0 - W, so G_Q = (D0 - W)^-1 = Dinv * sum_n (W Dinv)^n
GQ_exact = np.linalg.inv(E * np.eye(N) - HQQ)
Dinv = np.linalg.inv(D0)
print(f"  bridge of N = {N} sites, Delta = {E:.1f}, t = {t}")
print(f"  G_Q = (Delta*I - W)^-1 = Dinv * sum_n (W Dinv)^n\n")
print(f"  {'n (hops)':>9}  {'term (1,N)':>14}  {'partial sum':>14}  {'% of exact':>11}")
acc = np.zeros((N, N)); term = Dinv.copy()
for n in range(0, 8):
    if n > 0:
        term = term @ (W @ Dinv)
    acc = acc + term
    print(f"  {n:>9}  {term[0, N-1]:14.6e}  {acc[0, N-1]:14.6e}  "
          f"{100*acc[0,N-1]/GQ_exact[0,N-1]:11.4f}")
print(f"\n  exact G_Q(1,{N}) = {GQ_exact[0, N-1]:.6e}")
print(f"  the first non-zero term is n = {N-1}: you cannot get from site 1 to site")
print(f"  {N} in fewer than {N-1} hops. McConnell keeps this term and nothing else.")

print()
print("=" * 72)
print("E3.  NORM LEAKAGE OUT OF P  ==  THE QUASIPARTICLE WEIGHT Z")
print("=" * 72)
N = 4
H, P, Q = chain(N, eps_B=0.0, t=0.15, v=0.15, eps_D=-1.0, eps_A=-1.0)
w, V = np.linalg.eigh(H)
# the eigenstate most D/A-like: largest weight on P
wt = (V[P, :] ** 2).sum(axis=0)
k = int(np.argmax(wt))
Efull = w[k]
cP_norm2 = wt[k]
print(f"  full diagonalisation: E = {Efull:.8f},  ||c_P||^2 = {cP_norm2:.8f}")
# now the same from the partitioned problem at that E
HPP = H[np.ix_(P, P)]; HPQ = H[np.ix_(P, Q)]; HQP = H[np.ix_(Q, P)]; HQQ = H[np.ix_(Q, Q)]
def Sig(E):
    return HPQ @ np.linalg.inv(E * np.eye(len(Q)) - HQQ) @ HQP
h = 1e-6
dSig = (Sig(Efull + h) - Sig(Efull - h)) / (2 * h)
# eigenvector of Heff at the self-consistent E
Heff = HPP + Sig(Efull)
ww, VV = np.linalg.eigh(Heff)
j = int(np.argmin(np.abs(ww - Efull)))
u = VV[:, j]
Zpred = 1.0 / (1.0 - u @ dSig @ u)
print(f"  partitioned:  Heff eigenvalue = {ww[j]:.8f}   (matches: self-consistent)")
print(f"  Z = [1 - <u|dSigma/dE|u>]^-1 = {Zpred:.8f}")
print(f"  ||c_P||^2 from the full problem = {cP_norm2:.8f}")
print(f"  agreement: {abs(Zpred - cP_norm2):.2e}")
print("\n  So the norm the P block loses is exactly the pole strength of Lesson 13,")
print("  and the sqrt on each side in the manuscript's self-energy formula is this Z.")


print()
print("=" * 72)
print("E4.  THE THREE PARTITIONS  (SI sec:si_tda_partition) -- THE HERMES CASE")
print("=" * 72)
N = 4
H, P, Q = chain(N, eps_B=0.0, t=0.05, v=0.05, eps_D=-1.0, eps_A=-1.0)
n = H.shape[0]
full_spec = np.linalg.eigvalsh(H)
bridge_spec = np.linalg.eigvalsh(H[np.ix_(Q, Q)])
print(f"  full spectrum   {np.array2string(full_spec, precision=4)}")
print(f"  bridge spectrum {np.array2string(bridge_spec, precision=4)}")
print("\n  NOTE: the tunnelling energy that Eq. (2) wants is E = eps_D = eps_A = -1,")
print("  which is exactly where the FULL system has its own pair of D/A states.")
print("  So the whole-system resolvent is near-singular there BY CONSTRUCTION, and")
print("  a ratio taken at that E measures the divergence, not the structure. We")
print("  therefore detune E into the gap and report the distance to the nearest")
print("  pole of each object alongside every number.\n")
iD, iA, iB1, iBN = 0, n - 1, 1, N
print(f"  {'E':>7} {'min|E-full|':>12} {'T_DA Eq.(2)':>13} {'G_full(D,A)':>13}"
      f" {'ratio':>9} | {'G_Q(B1,BN)':>12} {'G_full(B1,BN)':>14} {'ratio':>8}")
for E in (-0.80, -0.70, -0.60, -0.50, -0.40):
    Heff, Sigma, GQ = partition(H, P, Q, E)
    Gfull = np.linalg.inv(E * np.eye(n) - H)
    d_full = np.min(np.abs(E - full_spec))
    T = Heff[0, 1]
    gda = Gfull[iD, iA]
    print(f"  {E:7.2f} {d_full:12.5f} {T:13.5e} {gda:13.5e} {gda/T:9.2f} |"
          f" {GQ[0, N-1]:12.5e} {Gfull[iB1, iBN]:14.5e} {Gfull[iB1,iBN]/GQ[0,N-1]:8.4f}")
print("\n  Case (b), bridge-terminal pair: the two differ by a factor of order 1 that")
print("  drifts with E -- the self-energy dressing. Same functional form, a bias.")
print("  Case (c), the redox centres themselves: the two differ by ~1-2 orders and")
print("  the ratio is nowhere near constant, so no prefactor can absorb it.")
print("  That is what 'a change of structure, not a correction' means.")

print()
print("=" * 72)
print("E5.  WHAT HAPPENS WHEN E APPROACHES A BRIDGE LEVEL")
print("=" * 72)
H, P, Q = chain(4, eps_B=0.0, t=0.05, v=0.05, eps_D=-1.0, eps_A=-1.0)
bl = np.linalg.eigvalsh(H[np.ix_(Q, Q)])
print(f"  bridge levels: {np.array2string(bl, precision=5)}\n")
print(f"  {'E':>8}  {'min|E-eps_m|':>13}  {'T_DA':>14}  {'x vs E=-1':>11}")
ref = None
for E in (-1.0, -0.8, -0.5, -0.3, -0.2, -0.15, -0.12, -0.10):
    Heff, _, _ = partition(H, P, Q, E)
    T = Heff[0, 1]
    if ref is None: ref = abs(T)
    print(f"  {E:8.3f}  {np.min(np.abs(E-bl)):13.5f}  {T:14.6e}  {abs(T)/ref:11.1f}")
print("\n  Same molecule, same geometry, same Hamiltonian. Only the argument moved.")
print("  The last row is 1/4 of the way to the nearest bridge level and T has grown")
print("  by four orders of magnitude. This is the SI's")
print("  'E_tun within the bridge gap' condition, and the diagnostic the paper asks")
print("  for -- min|E_F - eps_k| over the summed window -- is precisely this column.")

print()
print("=" * 72)
print("E6.  NON-ORTHOGONAL BASIS: WHAT THE OVERLAP CORRECTION IS WORTH")
print("=" * 72)
def chain_S(N, s=0.20):
    """nearest-neighbour overlap s on the same D-B..B-A topology"""
    n = N + 2
    S = np.eye(n)
    for i in range(n - 1):
        S[i, i + 1] = S[i + 1, i] = s
    return S

N = 4
H, P, Q = chain(N, eps_B=0.0, t=0.05, v=0.05, eps_D=-1.0, eps_A=-1.0)
n = H.shape[0]
E = -0.50
print(f"  N = {N}, E = {E}, nearest-neighbour overlap s varied\n")
print(f"  {'s':>6}  {'T_DA exact (H-ES)':>19}  {'T_DA naive (S ignored)':>23}"
      f"  {'error':>9}  {'T_DA in NAO-like':>18}")
for s in (0.0, 0.05, 0.10, 0.20, 0.30):
    S = chain_S(N, s)
    HPQ = H[np.ix_(P, Q)]; HQP = H[np.ix_(Q, P)]; HQQ = H[np.ix_(Q, Q)]
    SPQ = S[np.ix_(P, Q)]; SQP = S[np.ix_(Q, P)]; SQQ = S[np.ix_(Q, Q)]
    # exact, Eq. (S-eq:tda_nonorth)
    A = HPQ - E * SPQ
    B = np.linalg.inv(E * SQQ - HQQ)
    C = HQP - E * SQP
    T_exact = (A @ B @ C)[0, 1]
    # naive: pretend S = I everywhere
    T_naive = (HPQ @ np.linalg.inv(E * np.eye(len(Q)) - HQQ) @ HQP)[0, 1]
    # symmetrically orthogonalise the whole basis first, then use the plain formula
    Sm = np.linalg.inv(np.linalg.cholesky(S)).T if False else None
    w, U = np.linalg.eigh(S)
    X = U @ np.diag(w ** -0.5) @ U.T          # S^{-1/2}
    Ho = X @ H @ X
    HoPQ = Ho[np.ix_(P, Q)]; HoQP = Ho[np.ix_(Q, P)]; HoQQ = Ho[np.ix_(Q, Q)]
    T_orth = (HoPQ @ np.linalg.inv(E * np.eye(len(Q)) - HoQQ) @ HoQP)[0, 1]
    err = (T_naive - T_exact) / T_exact * 100 if T_exact else float('nan')
    print(f"  {s:6.2f}  {T_exact:19.6e}  {T_naive:23.6e}  {err:8.1f}%  {T_orth:18.6e}")
print("\n  Column 2 is the correct answer for THESE basis functions.")
print("  Column 3 drops the -E*S terms. At s = 0.10 it is low by a factor of 35;")
print("  at s = 0.20 by a factor of 319. The coupling enters the rate SQUARED, so")
print("  those are factors of 1e3 and 1e5 in k_et. This is the Priyadarshy effect.")
print("  Column 4 orthogonalises the whole basis first (S^-1/2) and then uses the")
print("  plain formula. It does NOT reproduce column 2 -- and it should not: the")
print("  orthogonalised D and A are different functions, mixed with their")
print("  neighbours, so T_DA between them is a different quantity. Both columns are")
print("  right for their own definitions.")
print("  That is the whole reason NAOs rather than plain Lowdin: orthonormal, so the")
print("  plain formula is valid, AND atom-centred with core/valence separation, so")
print("  the atom label still means the atom. See Lesson 2 and the LiH case in the SI.")

print()
print("  derived ratios quoted in the lesson (exact / naive):")
_naive = 5.154108e-06
for _s, _v in [(0.05, 4.069507e-05), (0.10, 1.814882e-04),
               (0.20, 1.646118e-03), (0.30, 9.384164e-03)]:
    print(f"    s={_s:.2f}  {_v/_naive:10.2f}")


print()
print("=" * 72)
print("E7.  WHAT 'WITHOUT APPROXIMATION' MEANS")
print("=" * 72)
print("  Throw away 4 of 6 basis functions, then check whether the surviving 2x2")
print("  object still knows about all 6 eigenvalues of the original.\n")
N = 4
H, P, Q = chain(N, eps_B=0.0, t=0.15, v=0.15, eps_D=-1.0, eps_A=-1.0)
nn = H.shape[0]
full = np.linalg.eigvalsh(H)
bridge = np.linalg.eigvalsh(H[np.ix_(Q, Q)])
HPP = H[np.ix_(P, P)]; HPQ = H[np.ix_(P, Q)]
HQP = H[np.ix_(Q, P)]; HQQ = H[np.ix_(Q, Q)]

def Heff_of(E):
    return HPP + HPQ @ np.linalg.inv(E * np.eye(len(Q)) - HQQ) @ HQP

def selfconsistent_roots():
    """solve  eig_k[Heff(E)] = E  by scanning and bisecting"""
    Es = np.linspace(-1.6, 0.6, 400001)
    out, prev = [], None
    for E in Es:
        if np.min(np.abs(E - bridge)) < 2e-4:      # step over the poles of G_Q
            prev = None; continue
        f = np.sort(np.linalg.eigvalsh(Heff_of(E))) - E
        if prev is not None:
            for k in range(len(P)):
                if prev[1][k] * f[k] < 0:
                    a, b = prev[0], E
                    for _ in range(80):
                        m = 0.5 * (a + b)
                        fa = np.sort(np.linalg.eigvalsh(Heff_of(a)))[k] - a
                        fm = np.sort(np.linalg.eigvalsh(Heff_of(m)))[k] - m
                        b, a = (m, a) if fa * fm < 0 else (b, m)
                    out.append(0.5 * (a + b))
        prev = (E, f)
    return np.array(sorted(set(np.round(out, 10))))

r = selfconsistent_roots()
print(f"  full {nn}x{nn} eigenvalues   {np.array2string(full, precision=6)}")
print(f"  2x2 self-consistent roots  {np.array2string(r, precision=6)}")
print(f"  roots found {len(r)} of {len(full)};  max |difference| ="
      f" {max(np.min(np.abs(full - x)) for x in r):.2e}")
print(f"\n  poles of G_Q (the eliminated block's own levels):")
print(f"    {np.array2string(bridge, precision=6)}")
print("  Those four poles are what let a 2x2 matrix cross E six times.")
w, V = np.linalg.eigh(H)
print("\n  P-block amplitude of each full eigenstate (why all six were visible):")
for i in range(nn):
    amp = (V[P, i] ** 2).sum()
    print(f"    E = {w[i]:+.6f}   ||c_P||^2 = {amp:.4e}  = {amp:.5f}")
