#!/usr/bin/env python3
"""Feed hf_no.py's wavefunction into the HERMES NAO builder.

hf_no.py produces S, C and the density matrix in its own Cartesian AO basis. HERMES's
`compute_nao_from_density` needs the same three objects plus a description of what each
basis function IS -- which atom it sits on and its angular momentum -- so it can do the
per-atom, per-shell block diagonalisation the NAO algorithm requires.

The only subtlety is labelling. hf_no orders p functions x, y, z (its ANGULAR table),
while HERMES indexes them by magnetic quantum number with m = -1, 0, +1 meaning py, pz,
px. The map below is that convention, not an arbitrary choice.

With the bridge in place the same molecule can be analysed three ways -- raw AO, Lowdin,
and NAO -- which is what makes the orthogonality argument in Lesson 8 checkable rather
than merely asserted.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import sqrtm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))          # lessons/
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "ergasterion" / "organon"))   # HERMES
from compute_nao_from_turbomole import (AOBasisFunction, compute_nao_from_density,
                                        transform_mos_to_nao_basis)

# hf_no Cartesian lmn -> HERMES magnetic quantum number
_M_FROM_LMN = {(0,0,0): 0,                                   # s
               (1,0,0): +1, (0,1,0): -1, (0,0,1): 0}         # px, py, pz

def ao_list_from_hf_no(basis):
    """Translate hf_no BasisFunction objects into HERMES AOBasisFunction objects.

    Order is preserved exactly, so the returned list indexes the same rows and columns as
    the S, C and P matrices hf_no produced.
    """
    out = []
    for bf in basis:
        if not hasattr(bf, "atom_idx"):
            raise ValueError("basis functions carry no atom provenance -- rebuild with "
                             "the current build_basis()")
        l = sum(bf.lmn)
        if bf.lmn not in _M_FROM_LMN:
            raise NotImplementedError(f"no m_l mapping for Cartesian lmn {bf.lmn}; "
                                      "d functions need the 6->5 spherical transform first")
        out.append(AOBasisFunction(atom_idx=bf.atom_idx, element=bf.element,
                                   angular_momentum=l,
                                   magnetic_quantum=_M_FROM_LMN[bf.lmn],
                                   contraction_idx=bf.shell_idx))
    return out

def three_bases(basis, S, C, P):
    """Return MO coefficients in the AO, Lowdin and NAO bases, plus the NAO occupancies.

    AO      the raw coefficients -- NOT orthonormal, included precisely to show what
            goes wrong when the golden-rule sum is evaluated in them
    Lowdin  C~ = S^(1/2) C, symmetric orthogonalisation, atom-centred
    NAO     the HERMES/NBO7 construction: intra-atomic Lowdin, per-shell diagonalisation
            of the density, then the three-tier core/valence/Rydberg orthogonalisation
    """
    ao_list = ao_list_from_hf_no(basis)
    nao_ao, occ = compute_nao_from_density(P, S, ao_list)
    return {
        "AO":     C,
        "Lowdin": np.real(sqrtm(S)) @ C,
        "NAO":    transform_mos_to_nao_basis(C, nao_ao, S),
    }, ao_list, occ

def grs(Cb, r, s, ef, eps, lo=0, hi=None):
    """G_rs in whichever basis Cb is expressed in, summing MOs lo..hi inclusive."""
    hi = len(eps)-1 if hi is None else hi
    return sum(Cb[r,k]*Cb[s,k]/(ef-eps[k]) for k in range(lo, hi+1)
               if abs(ef-eps[k]) > 1e-12)
