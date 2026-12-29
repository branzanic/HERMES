"""Numerics for the Born-series lesson.

Everything here is a 2x2 or a small tight-binding bridge, so each number can be
checked by hand or by eye against the exact inverse. Sections match the lesson.

  1  Rayleigh-Schroedinger on a two-level system: where ordinary PT comes from
  2  The resolvent, and the operator identity G = G0 + G0 V G
  3  The Born series order by order on a bridge
  4  The radius of convergence, measured
  5  Resummation: the closed form equals the infinite sum
  6  One site, resummed exactly: the t-matrix
  7  Resonance, where the series has nothing to converge to
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True)
R = lambda x: float(np.real_if_close(x))


# ----------------------------------------------------------------- 1
def rayleigh_schroedinger(delta=1.0, vs=(0.05, 0.1, 0.2, 0.3, 0.5, 0.8)):
    """H = [[0, v], [v, delta]].  Lowest eigenvalue, exact vs 2nd-order RS."""
    rows = []
    for v in vs:
        H = np.array([[0.0, v], [v, delta]])
        exact = np.linalg.eigvalsh(H)[0]
        e2 = -v**2 / delta                      # E^(0)=0, E^(1)=0, E^(2)=-v^2/delta
        e4 = -v**2/delta + v**4/delta**3        # next order
        rows.append((v, v/delta, exact, e2, e4,
                     abs(e2-exact)/abs(exact)*100, abs(e4-exact)/abs(exact)*100))
    return rows


# ----------------------------------------------------------------- bridge model
def bridge(n, delta=1.0, beta=0.3):
    """n-site linear bridge, all sites at energy `delta`, hopping `beta`.
    H0 = delta*I  (diagonal, the unperturbed part)
    V  = beta*A   (adjacency, the perturbation)"""
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i+1] = A[i+1, i] = 1.0
    return delta*np.eye(n), beta*A


def G0_of(H0, E):
    return np.linalg.inv(E*np.eye(len(H0)) - H0)


def G_exact(H0, V, E):
    return np.linalg.inv(E*np.eye(len(H0)) - H0 - V)


def born_partial_sums(H0, V, E, max_order):
    """G ~ G0 + G0 V G0 + G0 V G0 V G0 + ...   returns list of partial sums."""
    G0 = G0_of(H0, E)
    term = G0.copy()
    out = [term.copy()]
    total = term.copy()
    for _ in range(max_order):
        term = G0 @ V @ term
        total = total + term
        out.append(total.copy())
    return out


# ----------------------------------------------------------------- 3
def born_order_by_order(n=5, delta=1.0, beta=0.3, E=0.0, max_order=12):
    H0, V = bridge(n, delta, beta)
    ex = G_exact(H0, V, E)[0, n-1]
    rows = []
    for k, S in enumerate(born_partial_sums(H0, V, E, max_order)):
        g = S[0, n-1]
        rows.append((k, g, ex, abs(g-ex)/abs(ex)*100 if ex else np.nan))
    return rows, ex


# ----------------------------------------------------------------- 4
def convergence_radius(n=5, delta=1.0, ratios=(0.1,0.2,0.3,0.4,0.49,0.5,0.6,0.8)):
    """Spectral radius of G0 V controls convergence. At E=0, G0 = -I/delta,
    so rho(G0 V) = (beta/delta) * rho(A) = (beta/delta)*2cos(pi/(n+1))."""
    rows = []
    for r in ratios:
        beta = r*delta
        H0, V = bridge(n, delta, beta)
        G0 = G0_of(H0, 0.0)
        rho = max(abs(np.linalg.eigvals(G0 @ V)))
        ex = G_exact(H0, V, 0.0)[0, n-1]
        S = born_partial_sums(H0, V, 0.0, 40)
        err30 = abs(S[30][0, n-1] - ex)/abs(ex)*100
        rows.append((r, rho, ex, S[30][0, n-1], err30, rho < 1.0))
    return rows


# ----------------------------------------------------------------- 5
def resummation_check(n=5, delta=1.0, beta=0.3, E=0.0, order=200):
    H0, V = bridge(n, delta, beta)
    G0 = G0_of(H0, E)
    closed = np.linalg.inv(np.linalg.inv(G0) - V)      # (G0^-1 - V)^-1
    summed = born_partial_sums(H0, V, E, order)[-1]
    exact = G_exact(H0, V, E)
    return (np.max(np.abs(closed - exact)), np.max(np.abs(summed - exact)))


# ----------------------------------------------------------------- 6
def t_matrix_single_site(delta=1.0, U=0.6, E=0.0):
    """One site, one local potential U. The Born series in U is geometric and
    resums exactly to t = U/(1 - g U), with g the free propagator at that site."""
    g = 1.0/(E - delta)
    exact = 1.0/(E - delta - U)
    t = U/(1.0 - g*U)
    resummed = g + g*t*g
    series = [g]
    acc, term = g, g
    for k in range(1, 9):
        term = term*U*g
        acc = acc + term
        series.append(acc)
    return g, exact, t, resummed, series


# ----------------------------------------------------------------- 7
def resonance(n=5, beta=0.3, deltas=(1.0, 0.5, 0.2, 0.1, 0.05)):
    rows = []
    for d in deltas:
        H0, V = bridge(n, d, beta)
        G0 = G0_of(H0, 0.0)
        rho = max(abs(np.linalg.eigvals(G0 @ V)))
        ex = G_exact(H0, V, 0.0)[0, n-1]
        lowest = -(1.0/d)*(-beta/d)**(n-1)      # lowest-order path term
        rows.append((d, beta/d, rho, ex, lowest, abs(lowest/ex)))
    return rows


if __name__ == "__main__":
    print("="*74); print("1  Rayleigh-Schroedinger, two levels, H = [[0,v],[v,1]]")
    print("="*74)
    print(f"{'v':>6} {'v/D':>6} {'exact E0':>12} {'2nd order':>12} {'4th order':>12}"
          f" {'err2 %':>9} {'err4 %':>9}")
    for v, r, ex, e2, e4, p2, p4 in rayleigh_schroedinger():
        print(f"{v:6.2f} {r:6.2f} {ex:12.6f} {e2:12.6f} {e4:12.6f} {p2:9.3f} {p4:9.3f}")

    print(); print("="*74)
    print("3  Born series order by order, 5-site bridge, beta/delta = 0.3, E = 0")
    print("="*74)
    rows, ex = born_order_by_order()
    print(f"   exact G_1n = {ex:.8f}")
    print(f"{'order':>6} {'partial sum':>14} {'error %':>12}")
    for k, g, e, p in rows:
        print(f"{k:6d} {g:14.8f} {p:12.4f}")

    print(); print("="*74)
    print("4  Radius of convergence: rho(G0 V) < 1, 5-site bridge")
    print("="*74)
    print(f"{'b/D':>6} {'rho(G0V)':>10} {'exact':>13} {'sum to 30':>14} {'err %':>12}  conv?")
    for r, rho, ex, s30, err, ok in convergence_radius():
        e = f"{err:12.4f}" if np.isfinite(err) and err < 1e6 else "     diverged"
        print(f"{r:6.2f} {rho:10.4f} {ex:13.8f} {s30:14.6g} {e}  {'yes' if ok else 'NO'}")

    print(); print("="*74)
    print("5  Resummation: closed form and the summed series both equal the exact")
    print("="*74)
    dc, ds = resummation_check()
    print(f"   max |(G0^-1 - V)^-1  -  exact|           = {dc:.3e}")
    print(f"   max |sum of 200 Born terms  -  exact|    = {ds:.3e}")

    print(); print("="*74)
    print("6  One site resummed exactly: the t-matrix, delta=1, U=0.6, E=0")
    print("="*74)
    g, exact, t, resummed, series = t_matrix_single_site()
    print(f"   free propagator g           = {g:.8f}")
    print(f"   exact G                     = {exact:.8f}")
    print(f"   t = U/(1-gU)                = {t:.8f}")
    print(f"   g + g t g                   = {resummed:.8f}   (= exact)")
    print(f"   {'order':>6} {'partial sum':>14}")
    for k, s in enumerate(series):
        print(f"   {k:6d} {s:14.8f}")

    print(); print("="*74)
    print("7  Approaching resonance: the bridge level falls onto E")
    print("="*74)
    print(f"{'delta':>7} {'b/D':>7} {'rho(G0V)':>10} {'exact G_1n':>14}"
          f" {'lowest path':>14} {'ratio':>9}")
    for d, r, rho, ex, lo, rat in resonance():
        print(f"{d:7.2f} {r:7.2f} {rho:10.4f} {ex:14.6f} {lo:14.6f} {rat:9.4f}")
