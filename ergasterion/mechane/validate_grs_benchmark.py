import os
import sys, numpy as np, os
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'organon'))

import importlib
import compute_nao_from_turbomole
importlib.reload(compute_nao_from_turbomole)
import compute_nao_from_fchk as fm
importlib.reload(fm)
from compute_nao_from_fchk import compute_nao_from_fchk

def compute_grs_from_fchk(fchk_path):
    result = compute_nao_from_fchk(fchk_path)
    C_nao = result['C_nao']
    ao_list = result['ao_list']
    nao_occ = result['nao_occupancies']
    energies = result['energies']
    n_occ = result['n_occ']
    homo = n_occ - 1
    E_F = (energies[homo] + energies[homo+1]) / 2
    VAL_THRESHOLD = 0.1

    pz_by_atom = defaultdict(lambda: np.zeros(len(energies)))
    for i, ao in enumerate(ao_list):
        if ao.angular_momentum == 1 and ao.magnetic_quantum == 0 and nao_occ[i] >= VAL_THRESHOLD:
            pz_by_atom[ao.atom_idx + 1] += C_nao[i, :]

    pairs = {}
    atoms = sorted(pz_by_atom.keys())
    for i, a1 in enumerate(atoms):
        for a2 in atoms[i:]:
            c1 = pz_by_atom[a1]
            c2 = pz_by_atom[a2]
            g = sum(c1[k]*c2[k]/(E_F-energies[k]) for k in range(n_occ) if abs(E_F-energies[k])>1e-10)
            if abs(g) >= 0.001:
                pairs[(a1,a2)] = g
    return pairs

# Find all fchk files
bench_root = Path(os.environ.get('HERMES_BENCH', Path(__file__).resolve().parents[2] / 'hermai'))
fchk_files = [f for f in bench_root.rglob('*.fchk') if 'HermesNAO' in str(f) and '/TD/' not in str(f)]

print(f"{'Molecule':<25} {'MaxAbsErr':>10} {'MaxRelErr%':>11} {'SignFlips':>10} {'Status':>8}")
print("-" * 70)

for fchk in sorted(fchk_files):
    mol_name = fchk.stem.replace('_HermesNAO', '')
    # Find NBO7 reference XY.txt
    nbo7_dir = fchk.parent.parent  # gaussNBO7/
    ref_file = nbo7_dir / f'{mol_name}_NBO7_XY.txt'
    if not ref_file.exists():
        # try alternate naming
        candidates = list(nbo7_dir.glob('*_NBO7_XY.txt'))
        ref_file = candidates[0] if candidates else None

    if ref_file is None or not ref_file.exists():
        print(f"{mol_name:<25} {'NO REF':>10}")
        continue

    try:
        our_pairs = compute_grs_from_fchk(str(fchk))

        # Load NBO7 reference
        ref_pairs = {}
        with open(ref_file) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    try: ref_pairs[(int(parts[0]),int(parts[1]))] = float(parts[2])
                    except: pass

        if not ref_pairs:
            print(f"{mol_name:<25} {'EMPTY REF':>10}")
            continue

        max_abs = 0
        max_rel = 0
        sign_flips = 0
        for pair, ref in ref_pairs.items():
            if abs(ref) < 0.1:
                continue
            ours = our_pairs.get(pair, 0.0)
            abs_err = abs(ref - ours)
            rel_err = abs_err / (abs(ref) + 1e-10) * 100
            max_abs = max(max_abs, abs_err)
            max_rel = max(max_rel, rel_err)
            if ref * ours < 0:  # sign flip
                sign_flips += 1

        status = 'PASS' if sign_flips == 0 and max_rel < 10 else ('SIGN_FIX' if sign_flips > 0 else 'WARN')
        print(f"{mol_name:<25} {max_abs:10.4f} {max_rel:10.1f}% {sign_flips:10d}  {status}")

    except Exception as e:
        print(f"{mol_name:<25} ERROR: {str(e)[:40]}")

print("-" * 70)
