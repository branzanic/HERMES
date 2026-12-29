#!/usr/bin/env python3
"""
Standalone Hartree-Fock program for diatomic molecules.
Supports RHF and UHF with STO-3G and def2-SV(P) basis sets.

McMurchie-Davidson integral engine, DIIS convergence acceleration.
Designed as a teaching tool for the HERMES lesson series.

Usage:
    python hf_no.py                     # NO, UHF, STO-3G
    python hf_no.py --basis def2-svp    # NO, UHF, def2-SV(P)
    python hf_no.py --rhf               # force RHF
    python hf_no.py --validate          # compare with PySCF
    python hf_no.py --molecule H2O      # water (RHF auto-detected)
"""

import argparse
import numpy as np
from scipy.special import hyp1f1
from itertools import product as iproduct

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BOHR = 0.52917721067  # Angstrom per bohr


# ---------------------------------------------------------------------------
# Boys function
# ---------------------------------------------------------------------------
def boys(n, x):
    """Boys function F_n(x) via confluent hypergeometric function."""
    if x < 1e-12:
        return 1.0 / (2.0 * n + 1.0)
    return hyp1f1(n + 0.5, n + 1.5, -x) / (2.0 * n + 1.0)


# ---------------------------------------------------------------------------
# McMurchie-Davidson Hermite expansion coefficients
# ---------------------------------------------------------------------------
def E(i, j, t, Qx, a, b):
    """
    Hermite expansion coefficient E_t^{ij}.
    Qx = distance between centres along one Cartesian axis (Ax - Bx).
    a, b = exponents of the two primitives.
    """
    p = a + b
    mu = a * b / p
    if t < 0 or t > i + j:
        return 0.0
    if i == 0 and j == 0 and t == 0:
        return np.exp(-mu * Qx * Qx)
    if j == 0:
        # decrement i
        val = (1.0 / (2.0 * p)) * E(i - 1, j, t - 1, Qx, a, b)
        val -= (mu * Qx / a) * E(i - 1, j, t, Qx, a, b)
        val += (t + 1) * E(i - 1, j, t + 1, Qx, a, b)
        return val
    # decrement j
    val = (1.0 / (2.0 * p)) * E(i, j - 1, t - 1, Qx, a, b)
    val += (mu * Qx / b) * E(i, j - 1, t, Qx, a, b)
    val += (t + 1) * E(i, j - 1, t + 1, Qx, a, b)
    return val


# ---------------------------------------------------------------------------
# Hermite Coulomb integrals R_{tuv}^n
# ---------------------------------------------------------------------------
def R(t, u, v, n, p, RPC):
    """
    Auxiliary Hermite Coulomb integral R_{tuv}^n(p, RPC).
    RPC = vector from composite centre P to charge centre C.
    """
    if t < 0 or u < 0 or v < 0:
        return 0.0
    T = p * np.dot(RPC, RPC)
    if t == 0 and u == 0 and v == 0:
        return (-2.0 * p) ** n * boys(n, T)
    if t > 0:
        val = (t - 1) * R(t - 2, u, v, n + 1, p, RPC)
        val += RPC[0] * R(t - 1, u, v, n + 1, p, RPC)
        return val
    if u > 0:
        val = (u - 1) * R(t, u - 2, v, n + 1, p, RPC)
        val += RPC[1] * R(t, u - 1, v, n + 1, p, RPC)
        return val
    # v > 0
    val = (v - 1) * R(t, u, v - 2, n + 1, p, RPC)
    val += RPC[2] * R(t, u, v - 1, n + 1, p, RPC)
    return val


# ---------------------------------------------------------------------------
# Primitive integrals
# ---------------------------------------------------------------------------
def overlap_prim(a, lmn_a, A, b, lmn_b, B):
    """Overlap integral between two primitive Cartesian GTOs."""
    la, ma, na = lmn_a
    lb, mb, nb = lmn_b
    p = a + b
    S1 = E(la, lb, 0, A[0] - B[0], a, b)
    S2 = E(ma, mb, 0, A[1] - B[1], a, b)
    S3 = E(na, nb, 0, A[2] - B[2], a, b)
    return S1 * S2 * S3 * (np.pi / p) ** 1.5


def kinetic_prim(a, lmn_a, A, b, lmn_b, B):
    """Kinetic energy integral between two primitive Cartesian GTOs."""
    la, ma, na = lmn_a
    lb, mb, nb = lmn_b
    # T = -0.5 * <a|nabla^2|b>
    # Use relation: T = T_x + T_y + T_z where
    # T_x = b*(2*lb+1)*S(la,lb) - 2*b^2*S(la,lb+2) - 0.5*lb*(lb-1)*S(la,lb-2)
    # (similarly for y,z)
    term0 = b * (2 * (lb + mb + nb) + 3) * overlap_prim(a, lmn_a, A, b, lmn_b, B)
    term1 = -2.0 * b * b * (
        overlap_prim(a, lmn_a, A, b, (lb + 2, mb, nb), B)
        + overlap_prim(a, lmn_a, A, b, (lb, mb + 2, nb), B)
        + overlap_prim(a, lmn_a, A, b, (lb, mb, nb + 2), B)
    )
    term2 = -0.5 * (
        lb * (lb - 1) * overlap_prim(a, lmn_a, A, b, (lb - 2, mb, nb), B)
        + mb * (mb - 1) * overlap_prim(a, lmn_a, A, b, (lb, mb - 2, nb), B)
        + nb * (nb - 1) * overlap_prim(a, lmn_a, A, b, (lb, mb, nb - 2), B)
    )
    return term0 + term1 + term2


def nuclear_prim(a, lmn_a, A, b, lmn_b, B, C, Z):
    """Nuclear attraction integral for nucleus at C with charge Z."""
    la, ma, na = lmn_a
    lb, mb, nb = lmn_b
    p = a + b
    P = (a * np.array(A) + b * np.array(B)) / p
    RPC = P - np.array(C)

    val = 0.0
    for t in range(la + lb + 1):
        for u in range(ma + mb + 1):
            for v in range(na + nb + 1):
                val += (
                    E(la, lb, t, A[0] - B[0], a, b)
                    * E(ma, mb, u, A[1] - B[1], a, b)
                    * E(na, nb, v, A[2] - B[2], a, b)
                    * R(t, u, v, 0, p, RPC)
                )
    return -Z * val * 2.0 * np.pi / p


def eri_prim(a, lmn_a, A, b, lmn_b, B, c, lmn_c, C, d, lmn_d, D):
    """Electron repulsion integral (ab|cd) between four primitive GTOs."""
    la, ma, na = lmn_a
    lb, mb, nb = lmn_b
    lc, mc, nc = lmn_c
    ld, md, nd = lmn_d

    p = a + b
    q = c + d
    alpha = p * q / (p + q)

    P = (a * np.array(A) + b * np.array(B)) / p
    Q = (c * np.array(C) + d * np.array(D)) / q
    RPQ = P - Q

    val = 0.0
    for t in range(la + lb + 1):
        for u in range(ma + mb + 1):
            for v in range(na + nb + 1):
                Eab = (
                    E(la, lb, t, A[0] - B[0], a, b)
                    * E(ma, mb, u, A[1] - B[1], a, b)
                    * E(na, nb, v, A[2] - B[2], a, b)
                )
                for tau in range(lc + ld + 1):
                    for mu in range(mc + md + 1):
                        for nu in range(nc + nd + 1):
                            Ecd = (
                                E(lc, ld, tau, C[0] - D[0], c, d)
                                * E(mc, md, mu, C[1] - D[1], c, d)
                                * E(nc, nd, nu, C[2] - D[2], c, d)
                            )
                            val += (
                                Eab
                                * Ecd
                                * (-1) ** (tau + mu + nu)
                                * R(t + tau, u + mu, v + nu, 0, alpha, RPQ)
                            )
    return val * 2.0 * np.pi**2.5 / (p * q * np.sqrt(p + q))


# ---------------------------------------------------------------------------
# Contracted GTO class
# ---------------------------------------------------------------------------
class BasisFunction:
    """A contracted Cartesian Gaussian-type orbital."""

    def __init__(self, centre, lmn, exponents, coefficients):
        self.A = np.array(centre, dtype=float)
        self.lmn = tuple(lmn)
        self.exps = np.array(exponents, dtype=float)
        self.coefs = np.array(coefficients, dtype=float)
        self.norm = np.zeros(len(exponents))
        self._normalise()

    def _normalise(self):
        """Normalise each primitive and the contraction."""
        l, m, n = self.lmn
        L = l + m + n
        for i, a in enumerate(self.exps):
            self.norm[i] = (2.0 * a / np.pi) ** 0.75
            # Angular part
            if L > 0:
                num = (4.0 * a) ** L
                from math import factorial
                denom = factorial(2 * l - 1 if l > 0 else 0) if l > 0 else 1
                denom *= factorial(2 * m - 1 if m > 0 else 0) if m > 0 else 1
                denom *= factorial(2 * n - 1 if n > 0 else 0) if n > 0 else 1
                # Use double factorial: (2l-1)!! etc.
                def dfact(k):
                    if k <= 0:
                        return 1
                    return k * dfact(k - 2)

                denom = dfact(2 * l - 1) * dfact(2 * m - 1) * dfact(2 * n - 1)
                self.norm[i] *= np.sqrt(num / denom)

        # Normalise contraction: <phi|phi> = 1
        N = 0.0
        for i in range(len(self.exps)):
            for j in range(len(self.exps)):
                N += (
                    self.norm[i]
                    * self.norm[j]
                    * self.coefs[i]
                    * self.coefs[j]
                    * overlap_prim(
                        self.exps[i], self.lmn, self.A,
                        self.exps[j], self.lmn, self.A,
                    )
                )
        self.contract_norm = 1.0 / np.sqrt(N) if N > 1e-15 else 1.0


# ---------------------------------------------------------------------------
# Contracted integrals
# ---------------------------------------------------------------------------
def S_int(bfi, bfj):
    """Overlap integral between two contracted basis functions."""
    s = 0.0
    for i, (ai, ci) in enumerate(zip(bfi.exps, bfi.coefs)):
        for j, (aj, cj) in enumerate(zip(bfj.exps, bfj.coefs)):
            s += (
                bfi.norm[i] * bfj.norm[j] * ci * cj
                * overlap_prim(ai, bfi.lmn, bfi.A, aj, bfj.lmn, bfj.A)
            )
    return s * bfi.contract_norm * bfj.contract_norm


def T_int(bfi, bfj):
    """Kinetic energy integral between two contracted basis functions."""
    t = 0.0
    for i, (ai, ci) in enumerate(zip(bfi.exps, bfi.coefs)):
        for j, (aj, cj) in enumerate(zip(bfj.exps, bfj.coefs)):
            t += (
                bfi.norm[i] * bfj.norm[j] * ci * cj
                * kinetic_prim(ai, bfi.lmn, bfi.A, aj, bfj.lmn, bfj.A)
            )
    return t * bfi.contract_norm * bfj.contract_norm


def V_int(bfi, bfj, C, Z):
    """Nuclear attraction integral for nucleus at C with charge Z."""
    v = 0.0
    for i, (ai, ci) in enumerate(zip(bfi.exps, bfi.coefs)):
        for j, (aj, cj) in enumerate(zip(bfj.exps, bfj.coefs)):
            v += (
                bfi.norm[i] * bfj.norm[j] * ci * cj
                * nuclear_prim(ai, bfi.lmn, bfi.A, aj, bfj.lmn, bfj.A, C, Z)
            )
    return v * bfi.contract_norm * bfj.contract_norm


def ERI_int(bfi, bfj, bfk, bfl):
    """Electron repulsion integral (ij|kl) over contracted functions."""
    val = 0.0
    for i, (ai, ci) in enumerate(zip(bfi.exps, bfi.coefs)):
        for j, (aj, cj) in enumerate(zip(bfj.exps, bfj.coefs)):
            for k, (ak, ck) in enumerate(zip(bfk.exps, bfk.coefs)):
                for l, (al, cl) in enumerate(zip(bfl.exps, bfl.coefs)):
                    val += (
                        bfi.norm[i] * bfj.norm[j] * bfk.norm[k] * bfl.norm[l]
                        * ci * cj * ck * cl
                        * eri_prim(
                            ai, bfi.lmn, bfi.A,
                            aj, bfj.lmn, bfj.A,
                            ak, bfk.lmn, bfk.A,
                            al, bfl.lmn, bfl.A,
                        )
                    )
    return val * bfi.contract_norm * bfj.contract_norm * bfk.contract_norm * bfl.contract_norm


# ---------------------------------------------------------------------------
# Basis set data
# ---------------------------------------------------------------------------

# Cartesian angular momentum vectors for each shell type
ANGULAR = {
    's': [(0, 0, 0)],
    'p': [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    'd': [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)],
}

# STO-3G basis data (from Gaussian sto3g.gbs)
STO3G = {
    'H': [
        {'type': 's', 'exps': [3.42525091, 0.62391373, 0.1688554],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
    ],
    'He': [
        {'type': 's', 'exps': [6.36242139, 1.158923, 0.31364979],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
    ],
    'Li': [
        {'type': 's', 'exps': [16.119575, 2.9362007, 0.7946505],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
        {'type': 'sp', 'exps': [0.6362897, 0.1478601, 0.0480887],
         'coefs': {'s': [-0.09996723, 0.39951283, 0.70011547],
                   'p': [0.15591627, 0.60768372, 0.39195739]}},
    ],
    'Be': [
        {'type': 's', 'exps': [30.167871, 5.4951153, 1.4871927],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
        {'type': 'sp', 'exps': [1.3148331, 0.3055389, 0.0993707],
         'coefs': {'s': [-0.09996723, 0.39951283, 0.70011547],
                   'p': [0.15591627, 0.60768372, 0.39195739]}},
    ],
    'B': [
        {'type': 's', 'exps': [48.791113, 8.8873622, 2.405267],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
        {'type': 'sp', 'exps': [2.2369561, 0.5198205, 0.1690618],
         'coefs': {'s': [-0.09996723, 0.39951283, 0.70011547],
                   'p': [0.15591627, 0.60768372, 0.39195739]}},
    ],
    'C': [
        {'type': 's', 'exps': [71.616837, 13.045096, 3.5305122],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
        {'type': 'sp', 'exps': [2.9412494, 0.6834831, 0.2222899],
         'coefs': {'s': [-0.09996723, 0.39951283, 0.70011547],
                   'p': [0.15591627, 0.60768372, 0.39195739]}},
    ],
    'N': [
        {'type': 's', 'exps': [99.106169, 18.052312, 4.8856602],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
        {'type': 'sp', 'exps': [3.7804559, 0.8784966, 0.2857144],
         'coefs': {'s': [-0.09996723, 0.39951283, 0.70011547],
                   'p': [0.15591627, 0.60768372, 0.39195739]}},
    ],
    'O': [
        {'type': 's', 'exps': [130.70932, 23.808861, 6.4436083],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
        {'type': 'sp', 'exps': [5.0331513, 1.1695961, 0.380389],
         'coefs': {'s': [-0.09996723, 0.39951283, 0.70011547],
                   'p': [0.15591627, 0.60768372, 0.39195739]}},
    ],
    'F': [
        {'type': 's', 'exps': [166.67913, 30.360812, 8.2168207],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
        {'type': 'sp', 'exps': [6.4648032, 1.5022812, 0.4885885],
         'coefs': {'s': [-0.09996723, 0.39951283, 0.70011547],
                   'p': [0.15591627, 0.60768372, 0.39195739]}},
    ],
    'Ne': [
        {'type': 's', 'exps': [207.01561, 37.708151, 10.205297],
         'coefs': {'s': [0.15432897, 0.53532814, 0.44463454]}},
        {'type': 'sp', 'exps': [8.2463151, 1.9162662, 0.6232293],
         'coefs': {'s': [-0.09996723, 0.39951283, 0.70011547],
                   'p': [0.15591627, 0.60768372, 0.39195739]}},
    ],
}

# def2-SV(P) basis data (from Gaussian def2svp.gbs)
DEF2SVP = {
    'H': [
        {'type': 's', 'exps': [13.01070100, 1.96225720, 0.44453796],
         'coefs': {'s': [0.01968216, 0.13796524, 0.47831935]}},
        {'type': 's', 'exps': [0.12194962],
         'coefs': {'s': [1.0]}},
        {'type': 'p', 'exps': [0.80000000],
         'coefs': {'p': [1.0]}},
    ],
    'N': [
        {'type': 's', 'exps': [1712.84158500, 257.64812680, 58.45824585, 16.19836791, 5.00526008],
         'coefs': {'s': [-0.00539341, -0.04022158, -0.17931145, -0.46376318, -0.44171423]}},
        {'type': 's', 'exps': [0.58731857],
         'coefs': {'s': [1.0]}},
        {'type': 's', 'exps': [0.18764592],
         'coefs': {'s': [1.0]}},
        {'type': 'p', 'exps': [13.57147023, 2.92573729, 0.79927751],
         'coefs': {'p': [-0.04007240, -0.21807045, -0.51294466]}},
        {'type': 'p', 'exps': [0.21954348],
         'coefs': {'p': [1.0]}},
        {'type': 'd', 'exps': [1.00000000],
         'coefs': {'d': [1.0]}},
    ],
    'O': [
        {'type': 's', 'exps': [2266.17677900, 340.87010190, 77.36313517, 21.47964494, 6.65894331],
         'coefs': {'s': [-0.00534318, -0.03989004, -0.17853912, -0.46427685, -0.44309745]}},
        {'type': 's', 'exps': [0.80975976],
         'coefs': {'s': [1.0]}},
        {'type': 's', 'exps': [0.25530772],
         'coefs': {'s': [1.0]}},
        {'type': 'p', 'exps': [17.72150432, 3.86355054, 1.04809209],
         'coefs': {'p': [0.04339457, 0.23094121, 0.51375311]}},
        {'type': 'p', 'exps': [0.27641544],
         'coefs': {'p': [1.0]}},
        {'type': 'd', 'exps': [1.20000000],
         'coefs': {'d': [1.0]}},
    ],
}

# Molecular geometries (Angstrom)
MOLECULES = {
    'NO': {
        'atoms': [('N', [0.0, 0.0, 0.0]), ('O', [0.0, 0.0, 1.15077])],
        'charge': 0,
        'mult': 2,  # doublet
    },
    'H2': {
        'atoms': [('H', [0.0, 0.0, 0.0]), ('H', [0.0, 0.0, 0.74])],
        'charge': 0,
        'mult': 1,
    },
    'H2O': {
        'atoms': [
            ('O', [0.0, 0.0, 0.11726]),
            ('H', [0.0, 0.75740, -0.46905]),
            ('H', [0.0, -0.75740, -0.46905]),
        ],
        'charge': 0,
        'mult': 1,
    },
    'N2': {
        'atoms': [('N', [0.0, 0.0, 0.0]), ('N', [0.0, 0.0, 1.0977])],
        'charge': 0,
        'mult': 1,
    },
}

ATOMIC_Z = {'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10}

BASIS_SETS = {'sto-3g': STO3G, 'def2-svp': DEF2SVP}


# ---------------------------------------------------------------------------
# Build basis
# ---------------------------------------------------------------------------
def build_basis(atoms, basis_name):
    """Build list of BasisFunction objects for given atoms and basis set.

    Each function is tagged with the atom it sits on (`atom_idx`, `element`), its angular
    momentum `l` and an index `shell_idx` counting shells of that l on that atom. Nothing
    in the integral code reads these; they exist so an atom-resolved analysis -- Lowdin or
    NAO -- can be built on top without re-deriving the basis layout.
    """
    basis_data = BASIS_SETS[basis_name]
    basis = []
    for atom_idx, (symbol, coords) in enumerate(atoms):
        centre = [c / BOHR for c in coords]  # convert to bohr
        shells = basis_data[symbol]
        n_of_l = {}
        def _tag(bf, l):
            bf.atom_idx = atom_idx
            bf.element = symbol
            bf.l = l
            bf.shell_idx = n_of_l.get(l, 0)
            return bf
        for shell in shells:
            stype = shell['type']
            exps = shell['exps']
            if stype == 's':
                coefs = shell['coefs']['s']
                basis.append(_tag(BasisFunction(centre, (0, 0, 0), exps, coefs), 0))
                n_of_l[0] = n_of_l.get(0, 0) + 1
            elif stype == 'p':
                coefs = shell['coefs']['p']
                for lmn in ANGULAR['p']:
                    basis.append(_tag(BasisFunction(centre, lmn, exps, coefs), 1))
                n_of_l[1] = n_of_l.get(1, 0) + 1
            elif stype == 'd':
                coefs = shell['coefs']['d']
                for lmn in ANGULAR['d']:
                    basis.append(_tag(BasisFunction(centre, lmn, exps, coefs), 2))
                n_of_l[2] = n_of_l.get(2, 0) + 1
            elif stype == 'sp':
                s_coefs = shell['coefs']['s']
                p_coefs = shell['coefs']['p']
                basis.append(_tag(BasisFunction(centre, (0, 0, 0), exps, s_coefs), 0))
                n_of_l[0] = n_of_l.get(0, 0) + 1
                for lmn in ANGULAR['p']:
                    basis.append(_tag(BasisFunction(centre, lmn, exps, p_coefs), 1))
                n_of_l[1] = n_of_l.get(1, 0) + 1
    return basis


# ---------------------------------------------------------------------------
# Build integral matrices
# ---------------------------------------------------------------------------
def build_integrals(basis, atoms):
    """Build S, T, V, and ERI arrays."""
    n = len(basis)
    S = np.zeros((n, n))
    T = np.zeros((n, n))
    V = np.zeros((n, n))

    # Nuclear centres in bohr
    nuclei = [(ATOMIC_Z[sym], np.array([c / BOHR for c in coords]))
              for sym, coords in atoms]

    print(f"  Building {n}x{n} overlap, kinetic, nuclear attraction integrals...")
    for i in range(n):
        for j in range(i, n):
            S[i, j] = S[j, i] = S_int(basis[i], basis[j])
            T[i, j] = T[j, i] = T_int(basis[i], basis[j])
            v = 0.0
            for Z, C in nuclei:
                v += V_int(basis[i], basis[j], C, Z)
            V[i, j] = V[j, i] = v

    print(f"  Building {n}^4 = {n**4} electron repulsion integrals...")
    ERI = np.zeros((n, n, n, n))
    for i in range(n):
        for j in range(i, n):
            for k in range(n):
                for l in range(k, n):
                    if (i * (i + 1)) // 2 + j >= (k * (k + 1)) // 2 + l:
                        val = ERI_int(basis[i], basis[j], basis[k], basis[l])
                        # 8-fold symmetry
                        ERI[i, j, k, l] = val
                        ERI[j, i, k, l] = val
                        ERI[i, j, l, k] = val
                        ERI[j, i, l, k] = val
                        ERI[k, l, i, j] = val
                        ERI[l, k, i, j] = val
                        ERI[k, l, j, i] = val
                        ERI[l, k, j, i] = val

    return S, T, V, ERI


# ---------------------------------------------------------------------------
# Nuclear repulsion energy
# ---------------------------------------------------------------------------
def nuclear_repulsion(atoms):
    """Compute nuclear repulsion energy in Hartree."""
    Enuc = 0.0
    for i, (sym_i, coords_i) in enumerate(atoms):
        for j, (sym_j, coords_j) in enumerate(atoms):
            if j > i:
                Zi = ATOMIC_Z[sym_i]
                Zj = ATOMIC_Z[sym_j]
                R = np.linalg.norm(
                    np.array(coords_i) / BOHR - np.array(coords_j) / BOHR
                )
                Enuc += Zi * Zj / R
    return Enuc


# ---------------------------------------------------------------------------
# DIIS extrapolation
# ---------------------------------------------------------------------------
class DIIS:
    """Direct Inversion in the Iterative Subspace."""

    def __init__(self, max_size=6):
        self.max_size = max_size
        self.fock_list = []
        self.error_list = []

    def push(self, F, D, S, X=None):
        """Store Fock matrix and compute error vector.
        If X is given, transform error to orthogonal basis for better conditioning.
        """
        err = F @ D @ S - S @ D @ F
        if X is not None:
            err = X.T @ err @ X
        if len(self.fock_list) >= self.max_size:
            self.fock_list.pop(0)
            self.error_list.pop(0)
        self.fock_list.append(F.copy())
        self.error_list.append(err)

    def extrapolate(self):
        """Return DIIS-extrapolated Fock matrix."""
        n = len(self.fock_list)
        if n < 2:
            return self.fock_list[-1]
        B = np.zeros((n + 1, n + 1))
        B[-1, :] = -1.0
        B[:, -1] = -1.0
        B[-1, -1] = 0.0
        for i in range(n):
            for j in range(i, n):
                Bij = np.sum(self.error_list[i] * self.error_list[j])
                B[i, j] = Bij
                B[j, i] = Bij
        rhs = np.zeros(n + 1)
        rhs[-1] = -1.0
        try:
            c = np.linalg.solve(B, rhs)
        except np.linalg.LinAlgError:
            return self.fock_list[-1]
        F = np.zeros_like(self.fock_list[0])
        for i in range(n):
            F += c[i] * self.fock_list[i]
        return F

    @property
    def max_error(self):
        """Maximum absolute error in the last error vector."""
        if not self.error_list:
            return float('inf')
        return np.max(np.abs(self.error_list[-1]))


# ---------------------------------------------------------------------------
# SCF: RHF
# ---------------------------------------------------------------------------
def sad_guess(basis, atoms, basis_name):
    """Superposition of Atomic Densities (SAD) initial guess.
    Returns a density matrix from converged atomic HF calculations."""
    n = len(basis)
    D = np.zeros((n, n))

    # Electron counts per atom (neutral atoms)
    atom_electrons = {sym: ATOMIC_Z[sym] for sym, _ in atoms}

    # Map basis functions to atoms
    centres = [np.array([c / BOHR for c in coords]) for _, coords in atoms]
    bf_atom = []
    for bf in basis:
        dists = [np.linalg.norm(bf.A - c) for c in centres]
        bf_atom.append(np.argmin(dists))

    # For each atom, build atomic sub-problem and get density
    for ia, (sym, coords) in enumerate(atoms):
        # Get indices of basis functions on this atom
        idx = [i for i in range(n) if bf_atom[i] == ia]
        na = len(idx)
        if na == 0:
            continue

        n_at = ATOMIC_Z[sym]

        # Build atomic overlap and Hcore
        Sa = np.zeros((na, na))
        Ha = np.zeros((na, na))
        for ii, i in enumerate(idx):
            for jj, j in enumerate(idx):
                Sa[ii, jj] = S_int(basis[i], basis[j])
                Ha[ii, jj] = T_int(basis[i], basis[j])
                for Z, C in [(ATOMIC_Z[s], np.array([c / BOHR for c in co]))
                              for s, co in atoms]:
                    Ha[ii, jj] += V_int(basis[i], basis[j], C, Z)

        # Diagonalise atomic Hcore in orthogonal basis
        eig_s, vec_s = np.linalg.eigh(Sa)
        Xa = vec_s @ np.diag(1.0 / np.sqrt(np.maximum(eig_s, 1e-10))) @ vec_s.T
        Hap = Xa.T @ Ha @ Xa
        eps_a, Cp_a = np.linalg.eigh(Hap)
        Ca = Xa @ Cp_a

        # Fill electrons using aufbau (fractional for open shells)
        # Assign electrons to orbitals, respecting degeneracies approximately
        occ = np.zeros(na)
        elec_left = n_at
        for k in range(na):
            if elec_left <= 0:
                break
            occ[k] = min(2.0, elec_left)
            elec_left -= occ[k]

        # Build atomic density and map back
        Da = Ca @ np.diag(occ) @ Ca.T
        for ii, i in enumerate(idx):
            for jj, j in enumerate(idx):
                D[i, j] += Da[ii, jj]

    return D


def scf_rhf(S, Hcore, ERI, n_elec, Enuc, basis=None, atoms=None, basis_name=None,
            max_iter=200, conv_E=1e-10, conv_D=1e-8):
    """Restricted Hartree-Fock SCF."""
    n = S.shape[0]
    nocc = n_elec // 2
    assert n_elec % 2 == 0, "RHF requires even number of electrons"

    # Orthogonalisation matrix: X = S^{-1/2}
    eigvals, eigvecs = np.linalg.eigh(S)
    X = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    # Initial guess: SAD if possible, else Hcore
    if basis is not None and atoms is not None:
        D = sad_guess(basis, atoms, basis_name)
        print("  Initial guess: SAD (Superposition of Atomic Densities)")
    else:
        Fp = X.T @ Hcore @ X
        eps, Cp = np.linalg.eigh(Fp)
        C = X @ Cp
        D = 2.0 * C[:, :nocc] @ C[:, :nocc].T
        print("  Initial guess: core Hamiltonian")

    E_old = 0.0
    diis = DIIS()
    energies = []

    print(f"\n  RHF SCF ({n} basis functions, {n_elec} electrons, {nocc} occupied)")
    print(f"  {'Iter':>4s}  {'Energy (Eh)':>18s}  {'dE':>12s}  {'max|dD|':>12s}")
    print("  " + "-" * 52)

    for it in range(max_iter):
        # Build Fock matrix: F = Hcore + J - 0.5*K
        J = np.einsum('kl,ijkl->ij', D, ERI)
        K = np.einsum('kl,ikjl->ij', D, ERI)
        F = Hcore + J - 0.5 * K

        # Electronic energy
        E_elec = 0.5 * np.sum(D * (Hcore + F))
        E_total = E_elec + Enuc
        energies.append(E_total)

        # DIIS
        diis.push(F, D, S, X)
        F = diis.extrapolate()

        # Diagonalise
        Fp = X.T @ F @ X
        eps, Cp = np.linalg.eigh(Fp)
        C = X @ Cp
        D_new = 2.0 * C[:, :nocc] @ C[:, :nocc].T

        dE = E_total - E_old
        dD = np.max(np.abs(D_new - D))

        print(f"  {it + 1:4d}  {E_total:18.10f}  {dE:12.2e}  {dD:12.2e}")

        if it > 0 and abs(dE) < conv_E and dD < conv_D:
            print(f"\n  Converged in {it + 1} iterations!")
            D = D_new
            break

        E_old = E_total
        D = D_new
    else:
        print("\n  WARNING: SCF did not converge!")

    return E_total, eps, C, D, S, energies


# ---------------------------------------------------------------------------
# SCF: UHF
# ---------------------------------------------------------------------------
def scf_uhf(S, Hcore, ERI, n_alpha, n_beta, Enuc, basis=None, atoms=None, basis_name=None,
            max_iter=300, conv_E=1e-10, conv_D=1e-8):
    """Unrestricted Hartree-Fock SCF with DIIS."""
    n = S.shape[0]

    # Orthogonalisation matrix
    eigvals, eigvecs = np.linalg.eigh(S)
    X = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    # Initial guess: SAD → build Fock → diagonalise
    if basis is not None and atoms is not None:
        D_sad = sad_guess(basis, atoms, basis_name)
        J_init = np.einsum('kl,ijkl->ij', D_sad, ERI)
        K_init = np.einsum('kl,ikjl->ij', D_sad, ERI)
        F_init = Hcore + J_init - 0.5 * K_init
        Fp = X.T @ F_init @ X
        eps, Cp = np.linalg.eigh(Fp)
        C = X @ Cp
        print("  Initial guess: SAD (Superposition of Atomic Densities)")
    else:
        Fp = X.T @ Hcore @ X
        eps, Cp = np.linalg.eigh(Fp)
        C = X @ Cp
        print("  Initial guess: core Hamiltonian")

    Ca = C.copy()
    Cb = C.copy()
    Da = Ca[:, :n_alpha] @ Ca[:, :n_alpha].T
    Db = Cb[:, :n_beta] @ Cb[:, :n_beta].T

    E_old = 0.0
    diis_a = DIIS(max_size=8)
    diis_b = DIIS(max_size=8)
    energies = []

    print(f"\n  UHF SCF ({n} basis functions, {n_alpha}a + {n_beta}b electrons)")
    print(f"  {'Iter':>4s}  {'Energy (Eh)':>18s}  {'dE':>12s}  {'max|dD|':>12s}  {'<S^2>':>8s}")
    print("  " + "-" * 62)

    for it in range(max_iter):
        # Build Fock matrices
        Ja = np.einsum('kl,ijkl->ij', Da, ERI)
        Jb = np.einsum('kl,ijkl->ij', Db, ERI)
        Ka = np.einsum('kl,ikjl->ij', Da, ERI)
        Kb = np.einsum('kl,ikjl->ij', Db, ERI)

        Fa = Hcore + Ja + Jb - Ka
        Fb = Hcore + Ja + Jb - Kb

        # Electronic energy
        E_elec = 0.5 * (np.sum(Da * (Hcore + Fa)) + np.sum(Db * (Hcore + Fb)))
        E_total = E_elec + Enuc
        energies.append(E_total)

        # <S^2>
        SAB = Ca[:, :n_alpha].T @ S @ Cb[:, :n_beta]
        S2 = (n_alpha + n_beta) / 2.0 + ((n_alpha - n_beta) / 2.0) ** 2 - np.sum(SAB ** 2)

        # DIIS
        diis_a.push(Fa, Da, S, X)
        diis_b.push(Fb, Db, S, X)
        if it >= 1:
            Fa = diis_a.extrapolate()
            Fb = diis_b.extrapolate()

        # Diagonalise
        Fpa = X.T @ Fa @ X
        eps_a, Cpa = np.linalg.eigh(Fpa)
        Ca = X @ Cpa

        Fpb = X.T @ Fb @ X
        eps_b, Cpb = np.linalg.eigh(Fpb)
        Cb = X @ Cpb

        Da_new = Ca[:, :n_alpha] @ Ca[:, :n_alpha].T
        Db_new = Cb[:, :n_beta] @ Cb[:, :n_beta].T

        dE = E_total - E_old
        dD = max(np.max(np.abs(Da_new - Da)), np.max(np.abs(Db_new - Db)))

        print(f"  {it + 1:4d}  {E_total:18.10f}  {dE:12.2e}  {dD:12.2e}  {S2:8.4f}")

        if it > 0 and abs(dE) < conv_E and dD < conv_D:
            print(f"\n  Converged in {it + 1} iterations!")
            Da = Da_new
            Db = Db_new
            break

        E_old = E_total
        Da = Da_new
        Db = Db_new
    else:
        print("\n  WARNING: SCF did not converge!")

    return E_total, eps_a, eps_b, Ca, Cb, Da, Db, S2, S, energies


# ---------------------------------------------------------------------------
# Mulliken population analysis
# ---------------------------------------------------------------------------
def mulliken(D, S, atoms, basis):
    """Mulliken population analysis."""
    PS = D @ S
    n = len(basis)
    # Map basis functions to atoms
    atom_idx = []
    for ia, (sym, coords) in enumerate(atoms):
        centre_bohr = np.array([c / BOHR for c in coords])
        for bf in basis:
            if np.allclose(bf.A, centre_bohr, atol=1e-6):
                if len(atom_idx) < n:
                    atom_idx.append(ia)
    # In case mapping didn't work perfectly, rebuild
    if len(atom_idx) != n:
        atom_idx = []
        centres = [np.array([c / BOHR for c in coords]) for _, coords in atoms]
        for bf in basis:
            dists = [np.linalg.norm(bf.A - c) for c in centres]
            atom_idx.append(np.argmin(dists))

    charges = np.zeros(len(atoms))
    for i in range(n):
        charges[atom_idx[i]] += PS[i, i]

    print("\n  Mulliken Population Analysis:")
    print(f"  {'Atom':>6s}  {'Z':>3s}  {'Gross Pop':>10s}  {'Charge':>8s}")
    for ia, (sym, _) in enumerate(atoms):
        Z = ATOMIC_Z[sym]
        print(f"  {sym:>6s}  {Z:3d}  {charges[ia]:10.4f}  {Z - charges[ia]:8.4f}")


# ---------------------------------------------------------------------------
# PySCF validation
# ---------------------------------------------------------------------------
def validate_with_pyscf(atoms, basis_name, n_alpha, n_beta, our_energy, our_S):
    """Compare our results with PySCF."""
    try:
        from pyscf import gto, scf
    except ImportError:
        print("\n  PySCF not installed - skipping validation")
        return

    basis_map = {'sto-3g': 'sto-3g', 'def2-svp': 'def2-svp'}
    pyscf_basis = basis_map.get(basis_name, basis_name)

    # Build PySCF molecule
    atom_str = '; '.join(f'{sym} {x} {y} {z}' for sym, (x, y, z) in atoms)
    charge = sum(0 for _ in atoms)  # neutral
    spin = n_alpha - n_beta

    mol = gto.M(atom=atom_str, basis=pyscf_basis, charge=0, spin=spin, unit='Angstrom',
                cart=True)  # Use Cartesian d functions to match our code
    mol.verbose = 0

    if n_alpha == n_beta:
        mf = scf.RHF(mol)
    else:
        mf = scf.UHF(mol)
    mf.kernel()

    pyscf_energy = mf.e_tot
    pyscf_S = mol.intor('int1e_ovlp')

    print(f"\n  === PySCF Validation ===")
    print(f"  Our energy:   {our_energy:18.10f} Eh")
    print(f"  PySCF energy: {pyscf_energy:18.10f} Eh")
    print(f"  Difference:   {abs(our_energy - pyscf_energy):18.2e} Eh")

    # Compare overlap matrices
    # Note: basis function ordering may differ, so compare sorted eigenvalues
    our_eigs = np.sort(np.linalg.eigvalsh(our_S))
    pyscf_eigs = np.sort(np.linalg.eigvalsh(pyscf_S))
    if len(our_eigs) == len(pyscf_eigs):
        S_diff = np.max(np.abs(our_eigs - pyscf_eigs))
        print(f"  Overlap eigenvalue max diff: {S_diff:.2e}")
    else:
        print(f"  Basis size mismatch: ours={len(our_eigs)}, PySCF={len(pyscf_eigs)}")

    return pyscf_energy


# ---------------------------------------------------------------------------
# Matrix printing
# ---------------------------------------------------------------------------
def print_matrix(M, name, labels=None, fmt="{:8.4f}"):
    """Print a matrix with optional row/column labels."""
    n = M.shape[0]
    m = M.shape[1] if M.ndim > 1 else 1
    print(f"\n  {name} ({n}x{m if M.ndim > 1 else n}):")
    if labels is None:
        labels = [str(i + 1) for i in range(n)]
    # Print in blocks of 6 columns
    block = 6
    for start in range(0, m if M.ndim > 1 else n, block):
        end = min(start + block, m if M.ndim > 1 else n)
        header = "        " + "".join(f"{labels[j]:>9s}" for j in range(start, end))
        print(header)
        for i in range(n):
            row = f"  {labels[i]:>6s}"
            for j in range(start, end):
                val = M[i, j] if M.ndim > 1 else M[i]
                row += fmt.format(val)
            print(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Standalone Hartree-Fock program')
    parser.add_argument('--molecule', default='NO', choices=list(MOLECULES.keys()),
                        help='Molecule to calculate (default: NO)')
    parser.add_argument('--basis', default='sto-3g', choices=['sto-3g', 'def2-svp'],
                        help='Basis set (default: sto-3g)')
    parser.add_argument('--rhf', action='store_true', help='Force RHF (default: auto)')
    parser.add_argument('--validate', action='store_true', help='Compare with PySCF')
    parser.add_argument('--print-matrices', action='store_true', help='Print S, T, V matrices')
    args = parser.parse_args()

    mol = MOLECULES[args.molecule]
    atoms = mol['atoms']
    charge = mol['charge']
    mult = mol['mult']
    n_elec = sum(ATOMIC_Z[sym] for sym, _ in atoms) - charge
    n_alpha = (n_elec + mult - 1) // 2
    n_beta = (n_elec - mult + 1) // 2

    use_uhf = (mult != 1) and not args.rhf
    if args.rhf and mult != 1:
        print(f"  WARNING: RHF requested but multiplicity={mult}. Forcing RHF anyway.")
        use_uhf = False

    print("=" * 65)
    print(f"  HERMES Standalone Hartree-Fock Program")
    print("=" * 65)
    print(f"  Molecule:    {args.molecule}")
    print(f"  Basis:       {args.basis}")
    print(f"  Method:      {'UHF' if use_uhf else 'RHF'}")
    print(f"  Electrons:   {n_elec} ({n_alpha}a, {n_beta}b)")
    print(f"  Multiplicity:{mult}")
    print()

    # Geometry
    print("  Geometry (Angstrom):")
    for sym, coords in atoms:
        print(f"    {sym:2s}  {coords[0]:12.6f}  {coords[1]:12.6f}  {coords[2]:12.6f}")

    # Build basis
    basis = build_basis(atoms, args.basis)
    print(f"\n  Basis functions: {len(basis)}")

    # Basis function labels: use shell-aware naming (N 1s, N 2s, N 2px, ...)
    lmn_ang = {(0,0,0): 's', (1,0,0): 'px', (0,1,0): 'py', (0,0,1): 'pz',
               (2,0,0): 'dxx', (1,1,0): 'dxy', (1,0,1): 'dxz',
               (0,2,0): 'dyy', (0,1,1): 'dyz', (0,0,2): 'dzz'}
    l_min_n = {'s': 1, 'p': 2, 'd': 3}
    centres = [np.array([c / BOHR for c in coords]) for _, coords in atoms]

    # Determine which atoms need numbering (duplicate element symbols)
    from collections import Counter
    sym_counts = Counter(sym for sym, _ in atoms)
    atom_labels = []
    sym_seen = Counter()
    for sym, _ in atoms:
        sym_seen[sym] += 1
        if sym_counts[sym] > 1:
            atom_labels.append(f"{sym}{sym_seen[sym]}")
        else:
            atom_labels.append(sym)

    labels = []
    shell_count = {}
    for bf in basis:
        dists = [np.linalg.norm(bf.A - c) for c in centres]
        iatom = np.argmin(dists)
        alabel = atom_labels[iatom]
        ang = lmn_ang.get(bf.lmn, '?')
        ang_letter = ang[0] if ang != '?' else '?'
        is_first = (ang in ('s', 'px', 'dxx'))
        key = (iatom, ang_letter)
        if key not in shell_count:
            shell_count[key] = 0
        if is_first:
            shell_count[key] += 1
        n = l_min_n.get(ang_letter, 1) + shell_count[key] - 1
        labels.append(f"{alabel} {n}{ang}")
    for i, (bf, lab) in enumerate(zip(basis, labels)):
        print(f"    {i+1:3d}: {lab:10s}  lmn={bf.lmn}  nprims={len(bf.exps)}")

    # Nuclear repulsion
    Enuc = nuclear_repulsion(atoms)
    print(f"\n  Nuclear repulsion energy: {Enuc:.10f} Eh")

    # Build integrals
    print("\n  Computing integrals...")
    S, T, V, ERI = build_integrals(basis, atoms)
    Hcore = T + V

    if args.print_matrices:
        print_matrix(S, "Overlap Matrix (S)", labels)
        print_matrix(T, "Kinetic Energy Matrix (T)", labels)
        print_matrix(V, "Nuclear Attraction Matrix (V)", labels)

    # SCF
    if use_uhf:
        E, eps_a, eps_b, Ca, Cb, Da, Db, S2, S_mat, energies = scf_uhf(
            S, Hcore, ERI, n_alpha, n_beta, Enuc, basis, atoms, args.basis
        )
        print(f"\n  Final UHF Energy: {E:18.10f} Eh")
        print(f"  <S^2> = {S2:.4f}  (exact = {(mult-1)/2*((mult-1)/2+1):.4f})")
        print(f"\n  Alpha orbital energies (Eh):")
        for i, e in enumerate(eps_a):
            occ = "occ" if i < n_alpha else "   "
            print(f"    {i+1:3d} [{occ}]: {e:12.6f}")
        print(f"\n  Beta orbital energies (Eh):")
        for i, e in enumerate(eps_b):
            occ = "occ" if i < n_beta else "   "
            print(f"    {i+1:3d} [{occ}]: {e:12.6f}")
        mulliken(Da + Db, S, atoms, basis)
        n_a, n_b = n_alpha, n_beta
    else:
        E, eps, C, D, S_mat, energies = scf_rhf(S, Hcore, ERI, n_elec, Enuc, basis, atoms, args.basis)
        print(f"\n  Final RHF Energy: {E:18.10f} Eh")
        print(f"\n  Orbital energies (Eh):")
        for i, e in enumerate(eps):
            occ = "occ" if i < n_elec // 2 else "   "
            print(f"    {i+1:3d} [{occ}]: {e:12.6f}")
        mulliken(D, S, atoms, basis)
        n_a, n_b = n_elec // 2, n_elec // 2

    # Print overlap matrix (always — this is key for the lesson)
    print_matrix(S, "Overlap Matrix (S)", labels)

    # Highlight non-orthogonality
    print("\n  Off-diagonal overlap elements > 0.1:")
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            if abs(S[i, j]) > 0.1:
                print(f"    S({labels[i]}, {labels[j]}) = {S[i,j]:.6f}")

    # PySCF validation
    if args.validate:
        validate_with_pyscf(atoms, args.basis, n_alpha, n_beta, E, S)

    # Save data for figure generation
    np.savez(
        f'lessons/hf_data_{args.molecule}_{args.basis.replace("-","")}.npz',
        S=S, energies=np.array(energies), labels=np.array(labels),
        E_total=E, Enuc=Enuc,
    )
    print(f"\n  Data saved to lessons/hf_data_{args.molecule}_{args.basis.replace('-','')}.npz")

    print("\n" + "=" * 65)
    print("  Calculation complete.")
    print("=" * 65)


if __name__ == '__main__':
    main()
