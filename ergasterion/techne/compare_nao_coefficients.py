#!/usr/bin/env python3
"""
Compare NAO Coefficients: Gaussian LOG vs ORCA OUT

Validates that NBO output from Gaussian and ORCA is consistent for
Green's function (G_rs) comparison. Checks:
  1. NBO version used (3.1 vs 7.0) — warns on mismatch, always compares
  2. NAO occupancies and energies
  3. MO coefficients in the NAO basis

Usage:
    python compare_nao_coefficients.py --file1 gaussian.log --file2 orca.out
    python compare_nao_coefficients.py --file1 gaussian_NBO.log --file2 gaussian_NBO7.log
    python compare_nao_coefficients.py --file1 file1 --file2 file2 --tolerance 1e-3

Supports any pair of Gaussian LOG / ORCA OUT files containing NBO output.
Both alpha and beta spin channels are reported separately for unrestricted calculations.
"""

import re
import argparse
import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class NAOEntry:
    """One row from the NATURAL POPULATIONS table."""
    nao_idx: int          # NAO index (1-based)
    element: str          # e.g. 'C', 'H'
    atom_num: int         # atom number (1-based)
    orbital_type: str     # normalized: 'px', 'py', 'pz', 'dxy', 'dxz', ...
    nao_class: str        # 'Val', 'Ryd', 'Cor'
    occupancy: float
    energy: float


@dataclass
class NBOData:
    """All NBO-relevant data extracted from one output file."""
    filename: str
    program: str              # 'gaussian' or 'orca'
    nbo_version: str          # 'NBO 3.1' or 'NBO 7.0' or 'unknown'
    nbo_keyword: str          # from input: 'pop=nboread', 'pop=nbo7read', 'NBO', etc.
    nao_entries: List[NAOEntry] = field(default_factory=list)
    # {atom_num -> {orbital_type -> [coeff per MO]}}  — valence p + d only
    coefficients: Dict[int, Dict[str, List[float]]] = field(default_factory=dict)
    num_orbitals: int = 0
    is_unrestricted: bool = False
    # For unrestricted: separate alpha/beta coefficient dicts
    alpha_coefficients: Dict[int, Dict[str, List[float]]] = field(default_factory=dict)
    beta_coefficients: Dict[int, Dict[str, List[float]]] = field(default_factory=dict)


# =============================================================================
# NBO 3.1 d-orbital label mapping
# In NBO 3.1 (Gaussian built-in), d-orbitals use descriptive labels:
#   dxy, dxz, dyz, dx2y2, dz2
# In NBO 7.0, d-orbitals use numbered labels in MO coefficients:
#   3d1 -> dxy, 3d2 -> dxz, 3d3 -> dyz, 3d4 -> dx2y2, 3d5 -> dz2
# =============================================================================

NBO7_D_ORBITAL_MAP = {
    'd1': 'dxy', 'd2': 'dxz', 'd3': 'dyz', 'd4': 'dx2y2', 'd5': 'dz2',
    '3d1': 'dxy', '3d2': 'dxz', '3d3': 'dyz', '3d4': 'dx2y2', '3d5': 'dz2',
}

VALENCE_ORBITALS = {'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2'}


# =============================================================================
# Detect program and NBO version
# =============================================================================

def detect_program(content: str) -> str:
    """Detect whether a file is Gaussian or ORCA output."""
    if 'Gaussian, Inc.' in content or 'Entering Gaussian System' in content:
        return 'gaussian'
    if 'O   R   C   A' in content or 'An Ab Initio, DFT and Semiempirical electronic structure package' in content:
        return 'orca'
    # Fallback heuristics
    if 'Gaussian NBO Version' in content:
        return 'gaussian'
    if 'Now starting NBO' in content:
        return 'orca'
    return 'unknown'


def detect_nbo_version(content: str) -> str:
    """Detect NBO version from output file content."""
    # NBO 7.x
    m = re.search(r'NBO (\d+\.\d+)', content)
    if m:
        ver = m.group(1)
        if ver.startswith('7'):
            return f'NBO {ver}'

    # Gaussian built-in NBO 3.1
    if 'Gaussian NBO Version 3.1' in content:
        return 'NBO 3.1'

    # Generic fallback
    if m:
        return f'NBO {ver}'

    return 'unknown'


def detect_nbo_keyword(filepath: str, program: str) -> str:
    """Try to detect the NBO keyword from the corresponding input file."""
    p = Path(filepath)

    if program == 'gaussian':
        # Look for .com or .gjf with same stem
        for ext in ['.com', '.gjf', '.COM', '.GJF']:
            inp = p.with_suffix(ext)
            if inp.exists():
                text = inp.read_text()
                if 'pop=nbo7read' in text.lower():
                    return 'pop=nbo7read'
                if 'pop=nboread' in text.lower():
                    return 'pop=nboread'
        # Also try to read from the log file route section
        try:
            text = Path(filepath).read_text()
            route_match = re.search(r'#\s*(.*?)(?:\n\s*\n|\n -)', text, re.DOTALL)
            if route_match:
                route = route_match.group(1).lower()
                if 'pop=nbo7read' in route:
                    return 'pop=nbo7read'
                if 'pop=nboread' in route:
                    return 'pop=nboread'
        except Exception:
            pass

    elif program == 'orca':
        for ext in ['.inp', '.INP']:
            inp = p.with_suffix(ext)
            if inp.exists():
                text = inp.read_text()
                if re.search(r'!\s*.*\bNBO\b', text, re.IGNORECASE):
                    return '! NBO'
        # Check inside the ORCA output for the input echo
        try:
            text = Path(filepath).read_text()
            if re.search(r'!\s*.*\bNBO\b', text, re.IGNORECASE):
                return '! NBO (from output)'
        except Exception:
            pass

    return 'not found'


# =============================================================================
# Parse NAO listing (NATURAL POPULATIONS section)
# =============================================================================

def normalize_orbital_type(raw: str) -> Optional[str]:
    """Normalize orbital type string to canonical form.

    Handles both NBO 3.1 labels (px, dxy) and NBO 7.0 labels (2px, 3d1).
    Returns None for non-valence orbitals (s, core, f, etc.).
    """
    raw_lower = raw.lower().strip()

    # Direct match for p-orbitals (both versions)
    for p in ['px', 'py', 'pz']:
        if raw_lower.endswith(p) or raw_lower == p:
            return p

    # NBO 3.1 d-orbitals: dxy, dxz, dyz, dx2y2, dz2
    for d in ['dxy', 'dxz', 'dyz', 'dx2y2', 'dz2']:
        if raw_lower == d:
            return d

    # NBO 7.0 d-orbital labels: d1, d2, d3, d4, d5 (or 3d1, 3d2, ...)
    for key, val in NBO7_D_ORBITAL_MAP.items():
        if raw_lower.endswith(key) or raw_lower == key:
            return val

    return None  # s-orbital, f-orbital, etc.


def parse_nao_listing(content: str) -> List[NAOEntry]:
    """Parse the NATURAL POPULATIONS section from either Gaussian or ORCA NBO output.

    Handles both NBO 3.1 and NBO 7.0 header/entry formats.
    """
    entries = []

    # Find section start
    nao_start = content.find('NATURAL POPULATIONS:  Natural atomic orbital')
    if nao_start == -1:
        return entries

    # Find the header line
    # NBO 3.1: "  NAO  Atom  No  lang   Type(AO)    Occupancy      Energy"
    # NBO 7.0: " NAO Atom No lang   Type(AO)    Occupancy      Energy"
    header_pos = content.find('NAO', nao_start)
    if header_pos == -1:
        return entries

    # Skip to the data lines (after the --- separator)
    lines = content[header_pos:].split('\n')

    for line in lines[2:]:  # Skip header + separator
        stripped = line.strip()
        if not stripped:
            continue
        if 'Summary of Natural' in stripped or 'Natural Population' in stripped:
            break

        parts = stripped.split()
        if len(parts) < 7:
            continue

        try:
            nao_idx = int(parts[0])
            element = parts[1].capitalize()
            atom_num = int(parts[2])
            orbital_raw = parts[3]
            nao_type_raw = parts[4]  # 'Val(', 'Ryd(', 'Cor('

            # Determine class
            nao_class = 'Val'
            if 'ryd' in nao_type_raw.lower():
                nao_class = 'Ryd'
            elif 'cor' in nao_type_raw.lower():
                nao_class = 'Cor'

            # Find occupancy and energy — they are the last two floats
            # The Type(AO) field spans multiple parts, e.g. "Val( 2p)" = "Val(" + "2p)"
            # Find the closing ')' and take the two values after it
            float_values = []
            for p in reversed(parts):
                try:
                    float_values.insert(0, float(p))
                except ValueError:
                    break
            if len(float_values) < 2:
                continue

            occupancy = float_values[-2]
            energy = float_values[-1]

            # Normalize orbital type
            orbital_type = normalize_orbital_type(orbital_raw)

            entries.append(NAOEntry(
                nao_idx=nao_idx,
                element=element,
                atom_num=atom_num,
                orbital_type=orbital_type if orbital_type else orbital_raw.lower(),
                nao_class=nao_class,
                occupancy=occupancy,
                energy=energy,
            ))

        except (ValueError, IndexError):
            continue

    return entries


# =============================================================================
# Parse MO coefficients in NAO basis
# =============================================================================

def _is_mo_block_header(line):
    """True for a 'NAO  1  2  3 ...' column header of the MOs-in-NAO-basis matrix.

    NBO prints these indices in I4; beyond MO 999 they overflow to '***', so the
    header is recognised by shape rather than by containing digits.
    """
    parts = line.split()
    if len(parts) < 2 or parts[0] != 'NAO':
        return False
    return all(q.isdigit() or set(q) == {'*'} for q in parts[1:])


def parse_mo_coefficients(content: str, nbo_version: str) -> Tuple[Dict[int, Dict[str, List[float]]], int]:
    """Parse 'MOs in the NAO basis' section.

    Returns:
        coefficients: {atom_num -> {orbital_type -> [coeff per MO]}}
        num_orbitals: total number of MOs
    """
    # Build the NAO index -> (atom_num, orbital_type) map from the NAO listing
    nao_entries = parse_nao_listing(content)
    nao_map: Dict[int, List[Tuple[int, str]]] = {}  # nao_idx -> [(atom_num, orbital_type)]
    for entry in nao_entries:
        norm = normalize_orbital_type(entry.orbital_type)
        if norm and norm in VALENCE_ORBITALS and entry.nao_class == 'Val':
            if entry.nao_idx not in nao_map:
                nao_map[entry.nao_idx] = []
            nao_map[entry.nao_idx].append((entry.atom_num, norm))

    # Find MO coefficient section
    mo_start = content.find('MOs in the NAO basis:')
    if mo_start == -1:
        return {}, 0

    # Determine total number of MOs by finding the highest MO index
    max_mo = 0
    coefficients: Dict[int, Dict[str, List[float]]] = {}

    # Initialize coefficient storage from nao_map
    for nao_idx, mappings in nao_map.items():
        for atom_num, orb_type in mappings:
            if atom_num not in coefficients:
                coefficients[atom_num] = {}
            if orb_type not in coefficients[atom_num]:
                coefficients[atom_num][orb_type] = []

    # Parse the coefficient blocks
    mo_lines = content[mo_start:].split('\n')
    current_mo_indices = []
    col_offset = 0
    i = 0

    while i < len(mo_lines):
        line = mo_lines[i]

        # Look for NAO header lines with MO indices
        if _is_mo_block_header(line):
            # Columns run consecutively across blocks; count them, because the
            # printed index overflows to '***' past MO 999.
            n_cols = len(line.split()) - 1
            mo_indices = list(range(col_offset, col_offset + n_cols))
            printed_col = line.split()[1]
            if printed_col.isdigit() and int(printed_col) - 1 != col_offset:
                raise RuntimeError(
                    "MO column index mismatch in 'MOs in the NAO basis' block: "
                    f"printed {printed_col}, counted {col_offset + 1}")
            col_offset += n_cols
            max_mo = max(max_mo, col_offset)

            row_counter = 0
            if mo_indices:
                current_mo_indices = mo_indices
                i += 2  # Skip separator line

                # Read coefficient rows
                while i < len(mo_lines):
                    row = mo_lines[i]
                    row_stripped = row.strip()

                    if not row_stripped:
                        i += 1
                        break
                    if _is_mo_block_header(row_stripped):
                        break

                    parts = row.split()
                    if len(parts) < 4:
                        i += 1
                        continue

                    # Find coefficients after the closing ')'
                    coeff_start = 0
                    for idx, part in enumerate(parts):
                        if ')' in part:
                            coeff_start = idx + 1
                            break

                    if coeff_start == 0 or coeff_start >= len(parts):
                        i += 1
                        continue

                    # Rows run consecutively within the block; count them, because the
                    # printed index is '***.' once it passes 999.
                    row_counter += 1
                    nao_idx = row_counter
                    printed_row = parts[0].rstrip('.')
                    if printed_row.isdigit() and int(printed_row) != nao_idx:
                        raise RuntimeError(
                            "NAO row index mismatch in 'MOs in the NAO basis' block: "
                            f"printed {printed_row}, counted {nao_idx}")

                    try:
                        # Check if this NAO is one we care about
                        if nao_idx in nao_map:
                            for col_idx, coeff_str in enumerate(parts[coeff_start:]):
                                if col_idx >= len(current_mo_indices):
                                    break
                                try:
                                    coeff = float(coeff_str)
                                    mo_idx = current_mo_indices[col_idx]

                                    for atom_num, orb_type in nao_map[nao_idx]:
                                        coeff_list = coefficients[atom_num][orb_type]
                                        # Extend if needed
                                        while len(coeff_list) <= mo_idx:
                                            coeff_list.append(0.0)
                                        coeff_list[mo_idx] += coeff
                                except (ValueError, IndexError):
                                    pass
                    except (ValueError, IndexError):
                        pass
                    i += 1
                continue
        i += 1

    # Pad all coefficient lists to max_mo length
    for atom_num in coefficients:
        for orb_type in coefficients[atom_num]:
            while len(coefficients[atom_num][orb_type]) < max_mo:
                coefficients[atom_num][orb_type].append(0.0)

    return coefficients, max_mo


def parse_mo_coefficients_unrestricted(content: str, nbo_version: str):
    """Parse unrestricted MO coefficients (alpha and beta blocks).

    Returns:
        alpha_coeffs, beta_coeffs, num_alpha, num_beta
    """
    # Find all "MOs in the NAO basis:" occurrences
    mo_positions = []
    start = 0
    while True:
        pos = content.find('MOs in the NAO basis:', start)
        if pos == -1:
            break
        mo_positions.append(pos)
        start = pos + 1

    if len(mo_positions) < 2:
        # Only one block — treat as restricted
        coeffs, n = parse_mo_coefficients(content, nbo_version)
        return coeffs, coeffs, n, n

    # Alpha block: from first occurrence to second
    alpha_content = content[:mo_positions[1]]
    alpha_coeffs, n_alpha = parse_mo_coefficients(alpha_content, nbo_version)

    # Beta block: from second occurrence onwards
    beta_content = content[:content.find('NATURAL POPULATIONS')] + content[mo_positions[1]:]
    # Simpler approach: just pass the content from second MO section with the NAO listing prepended
    nao_section_start = content.find('NATURAL POPULATIONS')
    mo_second = content[mo_positions[1]:]
    beta_full = content[nao_section_start:mo_positions[0]] + mo_second
    beta_coeffs, n_beta = parse_mo_coefficients(beta_full, nbo_version)

    return alpha_coeffs, beta_coeffs, n_alpha, n_beta


# =============================================================================
# Full extraction from one file
# =============================================================================

def extract_nbo_data(filepath: str) -> NBOData:
    """Extract all NBO data from a Gaussian LOG or ORCA OUT file."""
    content = Path(filepath).read_text()

    program = detect_program(content)
    nbo_version = detect_nbo_version(content)
    nbo_keyword = detect_nbo_keyword(filepath, program)
    nao_entries = parse_nao_listing(content)

    # Check for unrestricted
    is_unrestricted = False
    mo_sections = content.count('MOs in the NAO basis:')
    if mo_sections >= 2:
        is_unrestricted = True

    if is_unrestricted:
        alpha_coeffs, beta_coeffs, n_alpha, n_beta = parse_mo_coefficients_unrestricted(content, nbo_version)
        data = NBOData(
            filename=Path(filepath).name,
            program=program,
            nbo_version=nbo_version,
            nbo_keyword=nbo_keyword,
            nao_entries=nao_entries,
            coefficients=alpha_coeffs,
            num_orbitals=n_alpha,
            is_unrestricted=True,
            alpha_coefficients=alpha_coeffs,
            beta_coefficients=beta_coeffs,
        )
    else:
        coefficients, num_orbitals = parse_mo_coefficients(content, nbo_version)
        data = NBOData(
            filename=Path(filepath).name,
            program=program,
            nbo_version=nbo_version,
            nbo_keyword=nbo_keyword,
            nao_entries=nao_entries,
            coefficients=coefficients,
            num_orbitals=num_orbitals,
            is_unrestricted=is_unrestricted,
        )

    return data


# =============================================================================
# Comparison functions
# =============================================================================

def compare_nao_listings(entries1: List[NAOEntry], entries2: List[NAOEntry],
                         label1: str, label2: str,
                         tolerance: float) -> Tuple[bool, List[str]]:
    """Compare two NAO listings.

    Returns: (all_pass, list of report lines)
    """
    report = []
    all_pass = True

    # Filter to valence p + d orbitals only (the ones used in G_rs)
    val1 = [e for e in entries1 if normalize_orbital_type(e.orbital_type) in VALENCE_ORBITALS and e.nao_class == 'Val']
    val2 = [e for e in entries2 if normalize_orbital_type(e.orbital_type) in VALENCE_ORBITALS and e.nao_class == 'Val']

    report.append(f"  Total NAOs:      {label1}={len(entries1)}, {label2}={len(entries2)}")
    report.append(f"  Valence p/d NAOs: {label1}={len(val1)}, {label2}={len(val2)}")

    if len(val1) != len(val2):
        report.append(f"  ⚠️  MISMATCH: Different number of valence p/d NAOs!")
        all_pass = False

    # Compare occupancies and energies for matched NAOs
    n_compare = min(len(val1), len(val2))
    occ_diffs = []
    energy_diffs = []
    mismatched_atoms = []

    for i in range(n_compare):
        e1, e2 = val1[i], val2[i]

        # Check atom/orbital match
        norm1 = normalize_orbital_type(e1.orbital_type)
        norm2 = normalize_orbital_type(e2.orbital_type)

        if e1.atom_num != e2.atom_num or norm1 != norm2:
            mismatched_atoms.append(
                f"    NAO {i+1}: {label1}={e1.element}{e1.atom_num}({norm1}) vs "
                f"{label2}={e2.element}{e2.atom_num}({norm2})"
            )

        occ_diffs.append(abs(e1.occupancy - e2.occupancy))
        energy_diffs.append(abs(e1.energy - e2.energy))

    if mismatched_atoms:
        report.append(f"  ⚠️  Atom/orbital ordering mismatches ({len(mismatched_atoms)}):")
        for line in mismatched_atoms[:10]:
            report.append(line)
        if len(mismatched_atoms) > 10:
            report.append(f"    ... and {len(mismatched_atoms) - 10} more")
        all_pass = False

    if occ_diffs:
        occ_arr = np.array(occ_diffs)
        en_arr = np.array(energy_diffs)
        n_occ_fail = np.sum(occ_arr > tolerance)
        n_en_fail = np.sum(en_arr > tolerance)

        report.append(f"  Occupancy  diffs: max={occ_arr.max():.6f}, mean={occ_arr.mean():.6f}, "
                      f">{tolerance}: {n_occ_fail}/{len(occ_arr)}")
        report.append(f"  Energy     diffs: max={en_arr.max():.6f}, mean={en_arr.mean():.6f}, "
                      f">{tolerance}: {n_en_fail}/{len(en_arr)}")

        if n_occ_fail > 0 or n_en_fail > 0:
            all_pass = False

    return all_pass, report


def compare_coefficients(coeffs1: Dict[int, Dict[str, List[float]]],
                         coeffs2: Dict[int, Dict[str, List[float]]],
                         label1: str, label2: str,
                         tolerance: float) -> Tuple[bool, List[str]]:
    """Compare MO coefficients in NAO basis between two files.

    Handles sign ambiguity: for each MO, checks if flipping the sign
    of all coefficients in one file produces a better match.

    Returns: (all_pass, list of report lines)
    """
    report = []
    all_pass = True

    # Find common atoms and orbital types
    common_atoms = sorted(set(coeffs1.keys()) & set(coeffs2.keys()))
    if not common_atoms:
        report.append("  ⚠️  No common atoms found between the two files!")
        return False, report

    report.append(f"  Common atoms: {len(common_atoms)}")

    # Build full coefficient matrix for each file: rows = NAO (atom,orb), cols = MO
    rows1, rows2 = [], []
    row_labels = []

    for atom in common_atoms:
        common_orbs = sorted(set(coeffs1.get(atom, {}).keys()) & set(coeffs2.get(atom, {}).keys()))
        for orb in common_orbs:
            c1 = coeffs1[atom][orb]
            c2 = coeffs2[atom][orb]
            n = min(len(c1), len(c2))
            if n == 0:
                continue
            rows1.append(c1[:n])
            rows2.append(c2[:n])
            row_labels.append(f"Atom{atom}({orb})")

    if not rows1:
        report.append("  ⚠️  No coefficient data to compare!")
        return False, report

    num_mos = len(rows1[0])
    report.append(f"  Coefficient rows (atom-orbital pairs): {len(rows1)}")
    report.append(f"  MOs compared: {num_mos}")

    # Convert to numpy arrays: shape (n_rows, n_mos)
    mat1 = np.array(rows1)
    mat2 = np.array(rows2)

    # Detect per-MO sign flips
    # For each MO column, check if flipping the sign reduces the difference
    sign_flips = 0
    raw_diffs = []
    corrected_diffs = []

    for k in range(num_mos):
        col1 = mat1[:, k]
        col2 = mat2[:, k]

        diff_same = np.sum((col1 - col2) ** 2)
        diff_flip = np.sum((col1 + col2) ** 2)

        raw_diff = np.sqrt(np.mean((col1 - col2) ** 2))
        raw_diffs.append(raw_diff)

        if diff_flip < diff_same:
            sign_flips += 1
            corrected_diff = np.sqrt(np.mean((col1 + col2) ** 2))
        else:
            corrected_diff = raw_diff
        corrected_diffs.append(corrected_diff)

    raw_arr = np.array(raw_diffs)
    corr_arr = np.array(corrected_diffs)

    report.append(f"  Sign flips detected: {sign_flips}/{num_mos} MOs")

    report.append(f"  Raw coefficient RMS per MO:")
    report.append(f"    max={raw_arr.max():.6f}, mean={raw_arr.mean():.6f}, median={np.median(raw_arr):.6f}")
    report.append(f"  After sign correction:")
    report.append(f"    max={corr_arr.max():.6f}, mean={corr_arr.mean():.6f}, median={np.median(corr_arr):.6f}")

    n_fail = np.sum(corr_arr > tolerance)
    report.append(f"  MOs with corrected RMS > {tolerance}: {n_fail}/{num_mos}")

    if n_fail > 0:
        all_pass = False

    # Per-orbital-type breakdown
    report.append(f"  Per orbital type breakdown (sign-corrected):")
    orb_types_seen = set()
    for label in row_labels:
        orb = label.split('(')[1].rstrip(')')
        orb_types_seen.add(orb)

    for orb in sorted(orb_types_seen):
        # Get row indices for this orbital type
        orb_rows = [i for i, l in enumerate(row_labels) if l.endswith(f'({orb})')]
        if not orb_rows:
            continue

        sub1 = mat1[orb_rows, :]
        sub2 = mat2[orb_rows, :]

        # Per-MO sign-corrected comparison for this orbital subset
        orb_diffs = []
        for k in range(num_mos):
            col1 = sub1[:, k]
            col2 = sub2[:, k]
            # Use the same sign correction as determined globally
            diff_same = np.sum((col1 - col2) ** 2)
            diff_flip = np.sum((col1 + col2) ** 2)
            if diff_flip < diff_same:
                orb_diffs.append(np.sqrt(np.mean((col1 + col2) ** 2)))
            else:
                orb_diffs.append(np.sqrt(np.mean((col1 - col2) ** 2)))

        orb_arr = np.array(orb_diffs)
        n_orb_fail = np.sum(orb_arr > tolerance)
        status = "PASS" if n_orb_fail == 0 else "WARN"
        report.append(f"    {orb:8s}: max={orb_arr.max():.6f}, mean={orb_arr.mean():.6f}, "
                      f">{tolerance}: {n_orb_fail}/{num_mos} [{status}]")

    # Overall max absolute difference (element-wise, sign-corrected)
    # Apply sign correction to full matrix
    mat2_corrected = mat2.copy()
    for k in range(num_mos):
        col1 = mat1[:, k]
        col2 = mat2[:, k]
        if np.sum((col1 + col2) ** 2) < np.sum((col1 - col2) ** 2):
            mat2_corrected[:, k] = -mat2[:, k]

    element_diffs = np.abs(mat1 - mat2_corrected)
    report.append(f"  Max element-wise |diff| (sign-corrected): {element_diffs.max():.6f}")
    report.append(f"  Overall RMS (sign-corrected): {np.sqrt(np.mean(element_diffs**2)):.6f}")

    # Show the largest individual differences
    if element_diffs.max() > tolerance:
        flat_idx = np.argsort(element_diffs.ravel())[::-1][:5]
        report.append(f"  Top 5 largest coefficient differences:")
        for fi in flat_idx:
            r, c = np.unravel_index(fi, element_diffs.shape)
            report.append(f"    {row_labels[r]}, MO {c+1}: "
                          f"{label1}={mat1[r,c]:.6f}, {label2}={mat2_corrected[r,c]:.6f}, "
                          f"|diff|={element_diffs[r,c]:.6f}")

    return all_pass, report


# =============================================================================
# Main comparison driver
# =============================================================================

def compare_files(file1: str, file2: str, tolerance: float = 1e-3,
                  output_file: Optional[str] = None) -> bool:
    """Run full comparison between two NBO output files.

    Returns True if all checks pass.
    Output goes to both stdout and the output file (if specified).
    """
    # Collect all output lines for file writing
    output_lines: List[str] = []

    def report(line: str = ""):
        """Print and collect output line."""
        print(line)
        output_lines.append(line)

    report("=" * 78)
    report("NAO COEFFICIENT COMPARISON TOOL")
    report("Gaussian / ORCA NBO Output Validator for Green's Function Analysis")
    report("=" * 78)

    # Extract data
    report(f"\nParsing file 1: {file1}")
    data1 = extract_nbo_data(file1)
    report(f"Parsing file 2: {file2}")
    data2 = extract_nbo_data(file2)

    label1 = data1.filename
    label2 = data2.filename

    overall_pass = True

    # --- Section 1: File identification ---
    report(f"\n{'─' * 78}")
    report("1. FILE IDENTIFICATION")
    report(f"{'─' * 78}")
    report(f"  File 1: {data1.filename}")
    report(f"    Program:     {data1.program}")
    report(f"    NBO version: {data1.nbo_version}")
    report(f"    NBO keyword: {data1.nbo_keyword}")
    report(f"    Unrestricted: {data1.is_unrestricted}")
    report(f"    MOs found:   {data1.num_orbitals}")
    report(f"    NAO entries: {len(data1.nao_entries)}")

    report(f"  File 2: {data2.filename}")
    report(f"    Program:     {data2.program}")
    report(f"    NBO version: {data2.nbo_version}")
    report(f"    NBO keyword: {data2.nbo_keyword}")
    report(f"    Unrestricted: {data2.is_unrestricted}")
    report(f"    MOs found:   {data2.num_orbitals}")
    report(f"    NAO entries: {len(data2.nao_entries)}")

    # --- Section 2: NBO version check ---
    report(f"\n{'─' * 78}")
    report("2. NBO VERSION CHECK")
    report(f"{'─' * 78}")

    if data1.nbo_version == data2.nbo_version:
        report(f"  ✓ MATCH: Both files use {data1.nbo_version}")
        report(f"  G_rs values from these files are directly comparable.")
    else:
        report(f"  ⚠️  VERSION MISMATCH: {data1.nbo_version} vs {data2.nbo_version}")
        report(f"  Different NBO versions produce different NAO transforms.")
        report(f"  G_rs values computed from these files are NOT directly comparable!")
        report(f"  Proceeding with comparison to show the magnitude of differences...")
        overall_pass = False

    # --- Section 3: NAO listing comparison ---
    report(f"\n{'─' * 78}")
    report("3. NAO LISTING COMPARISON (NATURAL POPULATIONS)")
    report(f"{'─' * 78}")
    nao_pass, nao_report = compare_nao_listings(
        data1.nao_entries, data2.nao_entries, label1, label2, tolerance
    )
    for line in nao_report:
        report(line)

    status = "PASS" if nao_pass else "WARN"
    report(f"  NAO listing check: [{status}]")
    if not nao_pass:
        overall_pass = False

    # --- Section 4: MO coefficient comparison ---
    report(f"\n{'─' * 78}")
    report("4. MO COEFFICIENTS IN NAO BASIS")
    report(f"{'─' * 78}")

    if data1.is_unrestricted and data2.is_unrestricted:
        # Compare alpha
        report(f"\n  --- ALPHA SPIN ---")
        alpha_pass, alpha_report = compare_coefficients(
            data1.alpha_coefficients, data2.alpha_coefficients,
            label1, label2, tolerance
        )
        for line in alpha_report:
            report(line)
        report(f"  Alpha coefficient check: [{'PASS' if alpha_pass else 'WARN'}]")

        # Compare beta
        report(f"\n  --- BETA SPIN ---")
        beta_pass, beta_report = compare_coefficients(
            data1.beta_coefficients, data2.beta_coefficients,
            label1, label2, tolerance
        )
        for line in beta_report:
            report(line)
        report(f"  Beta coefficient check: [{'PASS' if beta_pass else 'WARN'}]")

        if not alpha_pass or not beta_pass:
            overall_pass = False
    else:
        coeff_pass, coeff_report = compare_coefficients(
            data1.coefficients, data2.coefficients,
            label1, label2, tolerance
        )
        for line in coeff_report:
            report(line)

        status = "PASS" if coeff_pass else "WARN"
        report(f"  Coefficient check: [{status}]")
        if not coeff_pass:
            overall_pass = False

    # --- Section 5: Overall verdict ---
    report(f"\n{'=' * 78}")
    report("OVERALL VERDICT")
    report(f"{'=' * 78}")

    if overall_pass:
        report("  ✓ PASS: NAO coefficients are consistent within tolerance.")
        report(f"  These files are suitable for comparing G_rs values.")
    elif data1.nbo_version != data2.nbo_version:
        report(f"  ✗ FAIL: NBO version mismatch ({data1.nbo_version} vs {data2.nbo_version})")
        report(f"  The NAO coefficients differ because of the different NBO algorithms.")
        report(f"  To get comparable G_rs values:")
        if data1.program == 'gaussian' and data2.program == 'orca':
            report(f"    → Use 'pop=nbo7read' in Gaussian (not 'pop=nboread')")
            report(f"    → ORCA already uses NBO 7.0 via '! NBO'")
        elif data1.program == 'gaussian' and data2.program == 'gaussian':
            report(f"    → Ensure both use the same: either 'pop=nboread' or 'pop=nbo7read'")
        report(f"  See coefficient diff statistics above for the magnitude of discrepancy.")
    else:
        report(f"  ⚠️  WARN: Same NBO version but coefficients exceed tolerance {tolerance}")
        report(f"  This may be due to SCF convergence differences between programs.")
        report(f"  Review the per-orbital breakdown above for details.")

    report(f"{'=' * 78}\n")

    # Write output file
    if output_file:
        try:
            with open(output_file, 'w') as f:
                f.write('\n'.join(output_lines) + '\n')
            print(f"✓ Diagnostic report written to: {output_file}")
        except IOError as e:
            print(f"⚠️  Could not write output file: {e}")

    return overall_pass


# =============================================================================
# CLI
# =============================================================================

def select_files_interactive() -> Tuple[str, str, float, str]:
    """Interactive file selection when no CLI arguments are provided.

    Returns: (file1, file2, tolerance, output_file)
    """
    base_dir = Path.cwd()

    print("\n" + "=" * 70)
    print("NAO COEFFICIENT COMPARISON TOOL")
    print("Interactive File Selection")
    print("=" * 70)
    print(f"\nCurrent directory: {base_dir}")
    print(f"\nThis tool compares NAO coefficients from NBO analysis between")
    print(f"Gaussian (.log) and/or ORCA (.out) output files to verify that")
    print(f"G_rs Green's function values are computed on a consistent basis.")
    print(f"Supported file types:")
    print(f"  • Gaussian LOG files (.log) — with pop=nboread or pop=nbo7read")
    print(f"  • ORCA output files (.out)  — with ! NBO keyword")

    # Find all candidate files (.log and .out that contain NBO output)
    log_files = sorted(base_dir.glob("*.log")) + sorted(base_dir.glob("*.LOG"))
    out_files = sorted(base_dir.glob("*.out")) + sorted(base_dir.glob("*.OUT"))
    all_files = list(dict.fromkeys(log_files + out_files))  # Remove duplicates, preserve order

    if len(all_files) < 2:
        print("\n✗ Need at least 2 .log/.out files in the current directory.")
        sys.exit(1)

    # Display available files
    print("\nAvailable Gaussian (.log) and ORCA (.out) files:")
    for i, f in enumerate(all_files, 1):
        size_kb = f.stat().st_size / 1024
        suffix_hint = "Gaussian" if f.suffix.lower() == '.log' else "ORCA"
        print(f"  {i}) {f.name}  ({size_kb:.0f} KB, {suffix_hint})")

    # Select file 1
    while True:
        choice = input("\nSelect FILE 1 — Gaussian .log or ORCA .out (enter number or filename): ").strip()
        file1 = _resolve_file_choice(choice, all_files)
        if file1:
            print(f"✓ File 1: {file1.name}")
            break
        print("✗ Invalid selection. Try again.")

    # Select file 2
    while True:
        choice = input("Select FILE 2 — Gaussian .log or ORCA .out (enter number or filename): ").strip()
        file2 = _resolve_file_choice(choice, all_files)
        if file2:
            if file2 == file1:
                print("✗ Cannot compare a file with itself. Choose a different file.")
                continue
            print(f"✓ File 2: {file2.name}")
            break
        print("✗ Invalid selection. Try again.")

    # Tolerance selection
    print("\nTOLERANCE SELECTION (NAO tables have 4 decimal places):")
    print("  1) 1e-2  (relaxed  — for cross-version NBO comparisons)")
    print("  2) 1e-3  (standard — default, good for cross-program checks)")
    print("  3) 1e-4  (strict   — tightest meaningful with 4-decimal data)")
    print("  4) Custom value")

    while True:
        choice = input("\nSelect tolerance (1-4, default 2): ").strip()
        if not choice or choice == '2':
            tolerance = 1e-3
            break
        elif choice == '1':
            tolerance = 1e-2
            break
        elif choice == '3':
            tolerance = 1e-4
            break
        elif choice == '4':
            try:
                tolerance = float(input("Enter custom tolerance value: ").strip())
                break
            except ValueError:
                print("✗ Invalid number. Try again.")
        else:
            print("✗ Please enter 1, 2, 3, or 4.")
    print(f"✓ Tolerance: {tolerance}")

    # Build output filename
    stem1 = Path(file1).stem
    stem2 = Path(file2).stem
    default_output = f"NAO_compare_{stem1}_vs_{stem2}.diag"
    print(f"\nDiagnostic output file (default: {default_output})")
    out_input = input("Press Enter to accept, or type a filename: ").strip()
    output_file = out_input if out_input else default_output
    print(f"✓ Output file: {output_file}")

    return str(file1), str(file2), tolerance, output_file


def _resolve_file_choice(choice: str, files: List[Path]) -> Optional[Path]:
    """Resolve a user choice (number or filename) to a file path."""
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(files):
            return files[idx]
    except ValueError:
        pass
    # Try matching by filename (partial, case-insensitive)
    for f in files:
        if choice.lower() in f.name.lower():
            return f
    return None


def main():
    # If CLI arguments are provided, use argparse; otherwise go interactive
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(
            description="Compare NAO coefficients between Gaussian and ORCA NBO output files.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""Examples:
  # Compare Gaussian NBO 3.1 vs ORCA NBO 7.0 (shows version mismatch impact)
  python compare_nao_coefficients.py --file1 anthracene_NBO.log --file2 anthracene_NBO.out

  # Compare Gaussian NBO 7.0 vs ORCA NBO 7.0 (should match closely)
  python compare_nao_coefficients.py --file1 anthracene_NBO7.log --file2 anthracene_NBO.out

  # Compare two Gaussian files with different NBO versions
  python compare_nao_coefficients.py --file1 anthracene_NBO.log --file2 anthracene_NBO7.log

  # Custom tolerance
  python compare_nao_coefficients.py --file1 file1.log --file2 file2.out --tolerance 1e-2
""",
        )
        parser.add_argument('--file1', required=True, help='First NBO output file (Gaussian .log or ORCA .out)')
        parser.add_argument('--file2', required=True, help='Second NBO output file (Gaussian .log or ORCA .out)')
        parser.add_argument('--tolerance', type=float, default=1e-3,
                            help='Tolerance for numerical comparisons (default: 1e-3)')

        parser.add_argument('--output', '-o', type=str, default=None,
                            help='Output diagnostic file (default: auto-generated .diag file)')

        args = parser.parse_args()
        file1, file2, tolerance = args.file1, args.file2, args.tolerance
        if args.output:
            output_file = args.output
        else:
            stem1 = Path(file1).stem
            stem2 = Path(file2).stem
            output_file = f"NAO_compare_{stem1}_vs_{stem2}.diag"
    else:
        # Interactive mode
        try:
            file1, file2, tolerance, output_file = select_files_interactive()
        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
            sys.exit(0)

    # Validate files exist
    for f in [file1, file2]:
        if not Path(f).exists():
            print(f"ERROR: File not found: {f}")
            sys.exit(1)

    success = compare_files(file1, file2, tolerance, output_file)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
