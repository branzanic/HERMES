#!/usr/bin/env python3
"""
Interactive Yoshizawa Route Analysis: Compute G_rs Green's Function Values
Parses ORCA output files and calculates electron transmission routes
between atom pairs using the Green's function formula.

G_rs = Σ_k (C_rk × C*_sk) / (E_F - ε_k)

Usage:
    python compute_greens_function_orca.py

SCALABILITY NOTES FOR LARGE SYSTEMS:
- Tested and working: up to ~1000 atoms
- Expected to work: proteins/DNA up to ~5000 atoms
- Computational complexity: O(N²) for atom pair iteration
- Memory usage: Entire ORCA output file loaded into memory
- For systems >10,000 atoms: consider streaming parser or distance filtering
- Computation time: 100 atoms = seconds, 1000 atoms = minutes, 10000+ atoms = hours+
- NBO parsing: Uses 500KB buffer (sufficient for large systems)
"""

import re
import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


# Plane-to-Orbital Mapping
# Maps analysis plane to orbitals with electron density perpendicular to that plane
PLANE_ORBITAL_MAP = {
    'XY': {
        's': ['s'],
        'p': ['pz'],
        'd': ['dxz', 'dyz', 'dz2']
    },
    'YZ': {
        's': ['s'],
        'p': ['px'],
        'd': ['dxy', 'dxz', 'dx2y2']
    },
    'XZ': {
        's': ['s'],
        'p': ['py'],
        'd': ['dxy', 'dyz', 'dx2y2']
    },
    'SHELL_SUM': {
        's': ['s'],
        'p': ['px', 'py', 'pz'],
        'd': ['dxy', 'dxz', 'dyz', 'dx2y2', 'dz2']
    }
}
# SHELL_SUM is Sum_type |G_rs| -- the absolute value is taken per angular component
# BEFORE summing. That makes it robust to NAO sign/phase conventions, which is
# why it serves as a cross-framework checksum, and it simultaneously destroys
# rotation invariance: |x|+|y|+|z| is an L1 norm, not a trace. Validation
# quantity only. See seeds/seed_05_known_issues.md.
SHELL_SUM_WARNING = (
    "\n  !!  SHELL_SUM selected: this is \u03a3_type |G_rs|, a phase-robust VALIDATION CHECKSUM.\n"
    "      It is NOT rotation-invariant (|x|+|y|+|z| is an L1 norm, not a trace)\n"
    "      and must NOT be used as physical coupling data. For an orientation-free\n"
    "      measure use the axis-projected \u03c3/\u03c0/\u03b4 mode:\n"
    "          hermes_grs_from_checkpoint.py --decompose axis\n"
)


def _orbital_types_for_plane(plane: str, family: str) -> List[str]:
    """Build orbital type list from plane and family string (e.g. 'sp', 'pd', 'spd')."""
    # "P_SUM" is the pre-2026-09-17 name for "SHELL_SUM". Accept it here so that
    # direct callers outside the CLI (analysis scripts, notebooks) keep working;
    # the CLI normalises earlier and never reaches this.
    plane = "SHELL_SUM" if plane == "P_SUM" else plane
    pmap = PLANE_ORBITAL_MAP[plane]
    result = []
    for key in ('s', 'p', 'd'):
        if key in family:
            result.extend(pmap[key])
    return result


CHANNEL_LABELS = {'s': 'σ(s)', 'p': 'π(p)', 'd': 'δ(d)'}


@dataclass
class AtomData:
    """Store atomic information from ORCA output."""
    number: int
    element: str
    x: float
    y: float
    z: float
    
    def distance_to(self, other: 'AtomData', plane: str = 'XY') -> float:
        """Calculate 3D Euclidean distance to another atom.
        
        The distance between atoms is unique regardless of plane selection.
        The 'plane' parameter only determines which p-orbitals are used,
        not the distance metric.
        """
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2 + (self.z - other.z)**2)


class ORCAParser:
    """Parse ORCA output files to extract orbital and structure data."""
    
    def __init__(self, out_file: str, inp_file: str):
        self.out_file = out_file
        self.inp_file = inp_file
        self.atoms: List[AtomData] = []
        self.orbital_energies: List[float] = []  # For restricted calculations
        self.homo_idx: Optional[int] = None
        self.lumo_idx: Optional[int] = None
        # Unrestricted-specific attributes
        self.is_unrestricted: bool = False
        self.alpha_orbital_energies: List[float] = []
        self.beta_orbital_energies: List[float] = []
        self.alpha_homo_idx: Optional[int] = None
        self.alpha_lumo_idx: Optional[int] = None
        self.beta_homo_idx: Optional[int] = None
        self.beta_lumo_idx: Optional[int] = None
        # TD-DFT specific attributes
        self.is_td_calculation: bool = False
        self.td_method: Optional[str] = None
        self.td_nstates: Optional[int] = None
        self.td_max_virtual_orbital: Optional[int] = None
        self.td_root: Optional[int] = None
        self.td_excitation_energies: List[float] = []  # ω_i in Hartree for each state
        # Localization method
        self.localization_method: Optional[str] = None  # 'FB', 'PM', 'IBO', or None
        # Localized orbital data
        self.lmo_orbital_energies: List[float] = []  # For localized orbitals
        self.lmo_coefficients: Dict[int, Dict[str, List[float]]] = {}  # atom -> orbital_type -> coefficients
        self.lmo_mo_numbers: List[int] = []  # MO numbers for localized orbitals
        self.has_lmo_data: bool = False  # Whether LMO data was successfully parsed
        # Element mapping (atomic number -> symbol)
        # Covers all biologically relevant elements (enzymes, DNA, cofactors)
        self.element_map = {
            1: 'H', 2: 'He',
            3: 'Li', 4: 'Be', 5: 'B', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 10: 'Ne',
            11: 'Na', 12: 'Mg', 13: 'Al', 14: 'Si', 15: 'P', 16: 'S', 17: 'Cl', 18: 'Ar',
            19: 'K', 20: 'Ca',
            21: 'Sc', 22: 'Ti', 23: 'V', 24: 'Cr', 25: 'Mn', 26: 'Fe',
            27: 'Co', 28: 'Ni', 29: 'Cu', 30: 'Zn',
            31: 'Ga', 32: 'Ge', 33: 'As', 34: 'Se', 35: 'Br', 36: 'Kr',
            37: 'Rb', 38: 'Sr',
            39: 'Y', 40: 'Zr', 41: 'Nb', 42: 'Mo', 43: 'Tc', 44: 'Ru',
            45: 'Rh', 46: 'Pd', 47: 'Ag', 48: 'Cd',
            49: 'In', 50: 'Sn', 51: 'Sb', 52: 'Te', 53: 'I', 54: 'Xe',
            55: 'Cs', 56: 'Ba',
            72: 'Hf', 73: 'Ta', 74: 'W', 75: 'Re', 76: 'Os',
            77: 'Ir', 78: 'Pt', 79: 'Au', 80: 'Hg',
            81: 'Tl', 82: 'Pb', 83: 'Bi',
        }
        # Cache for the full file content (avoid re-reading large files)
        self._content_cache: Optional[str] = None
        
    def _get_content(self) -> str:
        """Read and cache the output file content.

        Large ORCA outputs (enzymes, DNA) can be 100s of MB.
        Reading once and caching avoids repeated I/O.
        """
        if self._content_cache is None:
            with open(self.out_file, 'r') as f:
                self._content_cache = f.read()
        return self._content_cache

    def parse_geometry(self):
        """Extract atomic coordinates from ORCA output file."""
        content = self._get_content()
        
        # Find CARTESIAN COORDINATES (ANGSTROEM) section
        pattern = r'CARTESIAN COORDINATES \(ANGSTROEM\)(.*?)(?=\n\s*\n|CARTESIAN COORDINATES \(A\.U\.\)|INTERNAL COORDINATES)'
        match = re.search(pattern, content, re.DOTALL)
        
        if not match:
            raise ValueError("Could not find atomic coordinates in ORCA output file")
        
        section = match.group(1)
        lines = section.strip().split('\n')
        
        self.atoms = []
        atom_number = 1
        
        for line in lines:
            # Parse lines like: "  Fe    -0.000005    0.000563   -0.000517"
            parts = line.split()
            if len(parts) >= 4:
                try:
                    element = parts[0].capitalize()
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    self.atoms.append(AtomData(atom_number, element, x, y, z))
                    atom_number += 1
                except (ValueError, IndexError):
                    continue
        
        if not self.atoms:
            raise ValueError("Could not parse atomic coordinates from ORCA output")
    
    def parse_input_settings(self):
        """Parse ORCA input file to detect calculation type."""
        with open(self.inp_file, 'r') as f:
            content = f.read()
        
        # Check for unrestricted calculation (UKS, UHF)
        self.is_unrestricted = bool(re.search(r'!\s*U(KS|HF)', content, re.IGNORECASE))
        
        # Check for TD-DFT
        tddft_match = re.search(r'%tddft\s+nroots\s+(\d+)', content, re.IGNORECASE)
        if tddft_match:
            self.is_td_calculation = True
            self.td_nstates = int(tddft_match.group(1))
        
        # Check for localization method
        loc_match = re.search(r'%loc\s+LocMet\s+(FB|PM|IAOIBO|IBO)', content, re.IGNORECASE)
        if loc_match:
            raw = loc_match.group(1).upper()
            self.localization_method = 'IBO' if raw == 'IAOIBO' else raw
    
    def parse_orbital_energies(self):
        """Extract all orbital energies (occupied and virtual).

        ORCA's ORBITAL ENERGIES section only prints the first ~10 virtual
        orbitals. To get ALL orbital energies, we parse the MOLECULAR ORBITALS
        section which always contains the full set.
        """
        content = self._get_content()

        # Check if unrestricted by looking for SPIN UP/SPIN DOWN
        if 'SPIN UP' in content or 'SPIN DOWN' in content:
            self.is_unrestricted = True
            self._parse_unrestricted_energies(content)
            return

        # Try MOLECULAR ORBITALS section first (has ALL orbitals)
        if self._parse_energies_from_mo_section(content):
            return

        # Fallback: ORBITAL ENERGIES section (may be truncated)
        orbital_section_pattern = r'ORBITAL ENERGIES\s*\n-+\s*\n(.*?)(?=\n\s*\n|------|Mul liken|\*Only)'
        match = re.search(orbital_section_pattern, content, re.DOTALL)

        if not match:
            raise ValueError("Could not find ORBITAL ENERGIES section in ORCA output")

        self._parse_restricted_energies(match.group(1))
        print(f"  ⚠️  Only {len(self.orbital_energies)} orbitals from ORBITAL ENERGIES (may be truncated)")

    def _parse_energies_from_mo_section(self, content: str) -> bool:
        """Parse ALL orbital energies from the MOLECULAR ORBITALS section.

        Format (blocks of up to 6 columns):
                              0         1         2        ...
                         -10.18965 -10.18963 -10.18947    ...
                           2.00000   2.00000   2.00000    ...
                          --------  --------  --------    ...
          0H   1s        -0.000510 -0.000575 ...          ...

        Returns True if successful.
        """
        mo_start = content.find('MOLECULAR ORBITALS')
        if mo_start == -1:
            return False

        # Find the end of the MO section (next major section)
        mo_end_patterns = ['LOEWDIN POPULATION', 'MULLIKEN POPULATION',
                           'LOEWDIN REDUCED', 'MULLIKEN REDUCED',
                           'TIMINGS', '****ORCA TERMINATED']
        mo_end = len(content)
        for pat in mo_end_patterns:
            idx = content.find(pat, mo_start + 100)
            if idx != -1 and idx < mo_end:
                mo_end = idx

        mo_section = content[mo_start:mo_end]
        lines = mo_section.split('\n')

        all_energies = {}  # {mo_index: energy}
        all_occupancies = {}  # {mo_index: occupancy}

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # Look for index line: all integers, e.g. "0  1  2  3  4  5"
            parts = line.split()
            if not parts:
                i += 1
                continue

            # Check if this is a MO index line (all parts are integers)
            try:
                mo_indices = [int(p) for p in parts]
            except ValueError:
                i += 1
                continue

            # Verify: next line should be energies (all floats)
            if i + 1 >= len(lines):
                i += 1
                continue
            energy_parts = lines[i + 1].split()
            if len(energy_parts) != len(mo_indices):
                i += 1
                continue
            try:
                energies = [float(p) for p in energy_parts]
            except ValueError:
                i += 1
                continue

            # Next line should be occupancies
            if i + 2 >= len(lines):
                i += 1
                continue
            occ_parts = lines[i + 2].split()
            try:
                occupancies = [float(p) for p in occ_parts]
            except ValueError:
                occupancies = [0.0] * len(mo_indices)

            # Store energies and occupancies
            for idx, mo_i in enumerate(mo_indices):
                all_energies[mo_i] = energies[idx]
                if idx < len(occupancies):
                    all_occupancies[mo_i] = occupancies[idx]

            i += 3  # Skip past index, energy, occupancy lines
            continue

        if not all_energies:
            return False

        # Build sorted energy list
        max_idx = max(all_energies.keys())
        self.orbital_energies = [0.0] * (max_idx + 1)
        occ_count = 0
        for mo_i in sorted(all_energies.keys()):
            self.orbital_energies[mo_i] = all_energies[mo_i]
            if all_occupancies.get(mo_i, 0.0) > 0.5:
                occ_count += 1

        self.homo_idx = occ_count - 1
        self.lumo_idx = occ_count

        print(f"  ✓ Parsed {len(all_energies)} orbital energies from MOLECULAR ORBITALS section")
        return True
    
    def _parse_restricted_energies(self, orbital_section: str):
        """Parse orbital energies for restricted (closed-shell) calculations."""
        self.orbital_energies = []
        occ_count = 0
        
        # Parse format: "  NO   OCC          E(Eh)            E(eV)"
        # Example: "   0   2.0000    -256.028750     -6966.8965"
        lines = orbital_section.strip().split('\n')
        
        for line in lines[1:]:  # Skip header
            parts = line.split()
            if len(parts) >= 4:
                try:
                    orb_idx = int(parts[0])
                    occupancy = float(parts[1])
                    energy_hartree = float(parts[2])
                    
                    self.orbital_energies.append(energy_hartree)
                    
                    # Count occupied orbitals (occ > 0.5)
                    if occupancy > 0.5:
                        occ_count += 1
                except (ValueError, IndexError):
                    continue
        
        if not self.orbital_energies:
            raise ValueError("Could not parse orbital energies from ORCA output")
        
        # HOMO is last occupied, LUMO is first virtual
        self.homo_idx = occ_count - 1
        self.lumo_idx = occ_count
    
    def _parse_unrestricted_energies(self, content: str):
        """Parse orbital energies for unrestricted (open-shell) calculations.

        Tries MOLECULAR ORBITALS section first (all MOs), falls back to
        ORBITAL ENERGIES (may be truncated to ~10 virtual orbitals).
        """
        # Try full MO section first (same approach as restricted)
        if self._parse_energies_from_mo_section(content):
            # For unrestricted, copy to alpha/beta (ORCA UKS lists combined)
            self.alpha_orbital_energies = self.orbital_energies.copy()
            self.beta_orbital_energies = self.orbital_energies.copy()
            self.alpha_homo_idx = self.homo_idx
            self.alpha_lumo_idx = self.lumo_idx
            self.beta_homo_idx = self.homo_idx
            self.beta_lumo_idx = self.lumo_idx
            return

        # Fallback: ORBITAL ENERGIES section (may be truncated).
        # For unrestricted ORCA output, separate SPIN UP / SPIN DOWN blocks are present.
        orbital_section_pattern = r'ORBITAL ENERGIES\s*\n-+\s*\n(.*?)(?=\n\s*\n|------|Mulliken|\*Only)'

        def _parse_orb_section(text: str):
            """Return (energies, occ_count) from one ORBITAL ENERGIES table body."""
            energies = []
            occ_count = 0
            for line in text.strip().split('\n')[1:]:  # skip header row
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        occupancy = float(parts[1])
                        energy_hartree = float(parts[2])
                        energies.append(energy_hartree)
                        if occupancy > 0.5:
                            occ_count += 1
                    except (ValueError, IndexError):
                        continue
            return energies, occ_count

        spin_up_pos   = content.find('SPIN UP ORBITALS')
        spin_down_pos = content.find('SPIN DOWN ORBITALS')

        if spin_up_pos != -1 and spin_down_pos != -1:
            # Parse alpha from the ORBITAL ENERGIES block after "SPIN UP ORBITALS"
            alpha_orb_start = content.find('ORBITAL ENERGIES', spin_up_pos)
            alpha_match = re.search(orbital_section_pattern,
                                    content[alpha_orb_start:spin_down_pos], re.DOTALL)

            # Parse beta from the ORBITAL ENERGIES block after "SPIN DOWN ORBITALS"
            beta_orb_start = content.find('ORBITAL ENERGIES', spin_down_pos)
            beta_match = re.search(orbital_section_pattern,
                                   content[beta_orb_start:], re.DOTALL)

            if not alpha_match or not beta_match:
                raise ValueError("Could not parse SPIN UP/DOWN ORBITAL ENERGIES sections")

            self.alpha_orbital_energies, alpha_occ_count = _parse_orb_section(alpha_match.group(1))
            self.beta_orbital_energies,  beta_occ_count  = _parse_orb_section(beta_match.group(1))
        else:
            # Older ORCA format without explicit SPIN UP/DOWN labels — single block only.
            match = re.search(orbital_section_pattern, content, re.DOTALL)
            if not match:
                raise ValueError("Could not find ORBITAL ENERGIES section")
            self.alpha_orbital_energies, alpha_occ_count = _parse_orb_section(match.group(1))
            self.beta_orbital_energies = self.alpha_orbital_energies.copy()
            beta_occ_count = alpha_occ_count
            print(f"  ⚠️  No SPIN UP/DOWN labels found; beta orbital energies set equal to alpha")

        print(f"  ⚠️  Fallback orbital energies: "
              f"{len(self.alpha_orbital_energies)} alpha, "
              f"{len(self.beta_orbital_energies)} beta (may be truncated)")

        self.alpha_homo_idx = alpha_occ_count - 1
        self.alpha_lumo_idx = alpha_occ_count
        self.beta_homo_idx  = beta_occ_count - 1
        self.beta_lumo_idx  = beta_occ_count

        # For backward compatibility
        self.orbital_energies = self.alpha_orbital_energies
        self.homo_idx = self.alpha_homo_idx
        self.lumo_idx = self.alpha_lumo_idx
    
    def get_homo_lumo_energies(self) -> Tuple[float, float]:
        """Return HOMO and LUMO energies in Hartree."""
        if len(self.orbital_energies) < 2:
            raise ValueError("Not enough orbital energies found")
        
        homo_energy = self.orbital_energies[self.homo_idx]
        lumo_energy = self.orbital_energies[self.lumo_idx]
        
        return homo_energy, lumo_energy
    
    def get_num_orbitals(self) -> int:
        """Return total number of molecular orbitals."""
        return len(self.orbital_energies)
    
    def get_atoms_of_type(self, element: str) -> List[AtomData]:
        """Get all atoms of a given element."""
        return [atom for atom in self.atoms if atom.element == element]
    
    def parse_td_info(self):
        """Detect and parse TD-DFT calculation information.
        
        ORCA TD-DFT section looks different from Gaussian.
        """
        content = self._get_content()
        
        # Check if TD-DFT calculation
        if not self.is_td_calculation:
            # Try to detect from output
            if 'TD-DFT/TDA' in content or 'TD-DFT EXCITED STATES' in content:
                self.is_td_calculation = True

        if not self.is_td_calculation:
            return

        self.td_method = 'TD-DFT'
        
        # Parse excited states to find maximum virtual orbital
        # ORCA format: state listing with transitions
        max_virtual = self.lumo_idx if self.lumo_idx is not None else 0
        
        # Pattern for ORCA excited states (approximate - may need refinement)
        # Look for transition lines in TD-DFT output
        state_pattern = r'STATE\s+\d+.*?(?=STATE\s+\d+|\Z)'
        
        for state_match in re.finditer(state_pattern, content, re.DOTALL):
            state_text = state_match.group(0)
            # Look for orbital transitions like "48a -> 49a  :  0.123456"
            # Apply amplitude threshold (|coeff| >= 0.05) to match Gaussian's print cutoff
            transition_matches = re.findall(
                r'(\d+)[ab]?\s*->\s*(\d+)[ab]?\s*:\s*([\d.]+)', state_text)
            for occ_orb, virt_orb, amplitude in transition_matches:
                # No amplitude threshold: include all transitions to determine the TD window.
                # Gaussian parser captures ALL printed transitions (no cutoff), so we must do
                # the same here to get the correct td_max_virtual for orbital range selection.
                virt_idx = int(virt_orb)  # ORCA is already 0-indexed
                max_virtual = max(max_virtual, virt_idx)
        
        if max_virtual > self.lumo_idx:
            self.td_max_virtual_orbital = max_virtual

        # Parse per-state excitation energies in Hartree from absorption spectrum table.
        # ORCA prints the same states in multiple spectrum sections (electric dipole,
        # velocity dipole, CD, etc.) — take only first td_nstates unique values.
        # ORCA format: "  0-1A  ->  1-1A    4.224837   34075.6   293.5  ..."
        EV_TO_HA = 1.0 / 27.211396132
        exc_energies = []
        for m in re.finditer(
                r'^\s+\S+-\d+[A-Za-z]+\s+->\s+\S+-\d+[A-Za-z]+\s+([\d.]+)\s+[\d.]+\s+[\d.]+',
                content, re.MULTILINE):
            exc_energies.append(float(m.group(1)) * EV_TO_HA)
        n = self.td_nstates if self.td_nstates else len(exc_energies)
        self.td_excitation_energies = exc_energies[:n]

    def parse_localized_orbital_coefficients(self):
        """Parse localized orbital (LMO) coefficients from ORCA output.

        ORCA only prints LMO coefficient blocks when special print flags are
        active (e.g. print[P_Loc_MOs] 1 in %output).  By default it only
        writes the localization summary ("LOCALIZED MOLECULAR ORBITAL
        COMPOSITIONS") and stores the binary data in the .loc file.

        To avoid false positives from the canonical MOLECULAR ORBITALS section
        earlier in the file, this function:
          1. Requires the "ORCA ORBITAL LOCALIZATION" section to be present.
          2. Searches ONLY the text that follows that section header.

        Expected coefficient-block format (when printed):
            MO_NUMBER1  MO_NUMBER2  ...
            ENERGY1     ENERGY2     ...
            OCC1        OCC2        ...   (occupancy line)
            -------- -------- -------    (separator)
            ATOM_LABEL  ORBITAL_TYPE  COEFF1  COEFF2  ...
        """
        try:
            content = self._get_content()
        except Exception as e:
            print(f"⚠️  Could not read file for LMO coefficients: {e}")
            return False

        # --- Gate: require the localization section to be present ---
        loc_marker = 'ORCA ORBITAL LOCALIZATION'
        if loc_marker not in content:
            return False

        # Restrict search to content AFTER the localization section header.
        # This excludes the canonical MOLECULAR ORBITALS section (printed earlier)
        # which would otherwise cause false positives.
        loc_section = content[content.find(loc_marker):]
        lines = loc_section.split('\n')

        mo_coefficients = {}
        current_mo_numbers = []
        i = 0

        while i < len(lines):
            line = lines[i].strip()

            # Candidate MO-index header: a non-empty line composed only of
            # digits and spaces, with at least 2 numbers.
            if line and all(c.isdigit() or c.isspace() for c in line):
                parts = line.split()
                try:
                    mo_nums = [int(p) for p in parts]
                    if len(mo_nums) < 2:
                        i += 1
                        continue

                    # The very next line must be parseable as floats (energies)
                    # with the same column count.
                    if i + 1 >= len(lines):
                        i += 1
                        continue
                    energy_parts = lines[i + 1].strip().split()
                    energies = [float(e) for e in energy_parts]
                    if len(energies) != len(mo_nums):
                        i += 1
                        continue

                    current_mo_numbers = mo_nums
                    self.lmo_mo_numbers.extend(mo_nums)
                    self.lmo_orbital_energies.extend(energies)
                    i += 2

                    # Skip optional occupancy line (all floats, starts with 0 or 2)
                    if i < len(lines):
                        occ_parts = lines[i].strip().split()
                        try:
                            occs = [float(o) for o in occ_parts]
                            if len(occs) == len(mo_nums):
                                i += 1
                        except ValueError:
                            pass

                    # Skip separator line (--- dashes)
                    if i < len(lines) and '---' in lines[i]:
                        i += 1

                    # Parse coefficient lines until blank line or next separator
                    while i < len(lines):
                        coeff_line = lines[i].strip()
                        if not coeff_line or coeff_line.startswith('---'):
                            i += 1
                            break
                        cparts = coeff_line.split()
                        if len(cparts) >= 3:
                            try:
                                # Label format: "3C", "10H", "23N" etc.
                                # Extract leading digits for atom number.
                                label = cparts[0]
                                atom_num = int(''.join(c for c in label if c.isdigit()))
                                orbital_type = cparts[1]
                                coeffs = [float(p) for p in cparts[2:]]
                                if len(coeffs) == len(current_mo_numbers):
                                    if atom_num not in mo_coefficients:
                                        mo_coefficients[atom_num] = {}
                                    mo_coefficients[atom_num][orbital_type] = coeffs
                            except (ValueError, IndexError):
                                pass
                        i += 1
                    continue

                except (ValueError, IndexError):
                    pass

            i += 1

        if mo_coefficients and self.lmo_orbital_energies:
            self.lmo_coefficients = mo_coefficients
            self.has_lmo_data = True
            print(f"✓ Extracted {len(self.lmo_orbital_energies)} localized orbital energies")
            print(f"✓ Extracted LMO coefficients for {len(mo_coefficients)} atoms")
            return True
        else:
            print(f"  No printed LMO coefficient blocks found (binary .loc file only).")
            print(f"  Use PM Molden option for Pipek-Mezey coefficients.")
            return False


def print_welcome():
    """Display welcome message."""
    print("\n" + "="*70)
    print("YOSHIZAWA ROUTE ANALYSIS: Green's Function Electron Transmission")
    print("ORCA VERSION")
    print("="*70)
    print("\nThis program computes G_rs values for electron transmission pathways")
    print("between atom pairs using Yoshizawa's route analysis method.")
    print("\nFormula: G_rs = Σ_k (C_rk × C*_sk) / (E_F - ε_k)")
    print("\nTIP: For best organization, run this script in a molecule-specific")
    print("     directory containing only the calculation files for one system.")
    print("="*70 + "\n")


def select_root_files_orca(td_max_virtual: int, lumo_idx: int, base_dir: Path) -> Optional[List[Path]]:
    """Interactive selection of Root files for state-specific TD-DFT approach.

    Searches for Root{i}_*.out files in base_dir.

    Args:
        td_max_virtual: Maximum virtual orbital index (0-based) in TD window
        lumo_idx: LUMO orbital index (0-based)
        base_dir: Directory to search for Root files

    Returns:
        List of Root file paths (None entries use base TD energy), or None if not selected
    """
    n_roots_needed = td_max_virtual - lumo_idx + 1

    print(f"\n" + "="*70)
    print("ROOTED TD-DFT APPROACH")
    print("="*70)
    print(f"Virtual orbitals in TD window: LUMO to LUMO+{td_max_virtual - lumo_idx}")
    print(f"")
    print(f"State-specific optimization uses Root1...Root{n_roots_needed} calculations")
    print(f"Each Root file provides optimized energy for one virtual orbital")
    print()
    print("REQUIRED FILE NAMING CONVENTION:")
    print(f"  Root1_<molecule>.out  -> provides LUMO (orbital {lumo_idx})")
    print(f"  Root2_<molecule>.out  -> provides LUMO+1 (orbital {lumo_idx + 1})")
    if n_roots_needed > 2:
        print(f"  Root3_<molecule>.out  -> provides LUMO+2 (orbital {lumo_idx + 2})")
    if n_roots_needed > 3:
        print(f"  ...")
        print(f"  Root{n_roots_needed}_<molecule>.out  -> provides LUMO+{n_roots_needed - 1}")
    print()
    print("WARNING: Run this script in a molecule-specific directory!")
    print("="*70)

    # Find available Root files (case-insensitive)
    root_files_found = sorted(f for f in base_dir.glob("*.out") if f.name.lower().startswith('root'))

    if not root_files_found:
        print(f"\nx No Root*.out files found in directory")
        print("  Cannot use rooted approach without Root files.")
        print("  Falling back to standard TD-DFT approach")
        return None

    print(f"\nChecking for required Root files...")
    found_roots = []
    missing_roots = []

    for i in range(1, n_roots_needed + 1):
        matches = sorted(f for f in base_dir.glob("*.out") if f.name.lower().startswith(f'root{i}_'))
        if matches:
            found_roots.append((i, matches[0]))
        else:
            missing_roots.append(i)

    if found_roots:
        print(f"+ Found {len(found_roots)}/{n_roots_needed} required Root files:")
        for i, f in found_roots:
            print(f"  Root{i}: {f.name}")

    if missing_roots:
        print(f"x Missing {len(missing_roots)}/{n_roots_needed} Root files:")
        for i in missing_roots:
            print(f"  Root{i}_<molecule>.out")
        print(f"  (Will fall back to standard TD-DFT energy for missing orbitals)")

    while True:
        choice = input(f"\nUse rooted TD-DFT approach? (y/n, default n): ").strip().lower()
        if not choice or choice == 'n':
            return None
        elif choice == 'y':
            break
        print("Please enter 'y' or 'n'.")

    root_files = []
    for i in range(1, n_roots_needed + 1):
        matches = sorted(f for f in base_dir.glob("*.out") if f.name.lower().startswith(f'root{i}_'))
        root_files.append(matches[0] if matches else None)

    if all(f is None for f in root_files):
        print("\n  No Root files could be loaded. Falling back to standard TD-DFT approach")
        return None

    return root_files


def build_rooted_orbital_energies_orca(base_parser: 'ORCAParser', root_files: List[Optional[Path]]) -> List[float]:
    """Build composite orbital energy list using ε_HOMO + ω_i for virtual orbitals.

    ORCA's iroot N reruns TD-DFT for root N but the underlying KS orbital energies
    are ground-state values — identical to the base TD.  Extracting the Root LUMO
    energy is therefore a no-op.

    Instead we use the excitation energies ω_i parsed from the base TD output to
    set ε_eff_i = ε_HOMO + ω_i, matching the Gaussian NBO7 and Turbomole rooted fix.

    Args:
        base_parser: ORCAParser for the base TD calculation (must have td_excitation_energies set)
        root_files: List of Root file paths indexed from 0 (root_files[0] = Root1).
                    None entries keep the base TD energy for that orbital.

    Returns:
        Composite orbital energy list with rooted virtual orbital energies
    """
    composite_energies = base_parser.orbital_energies.copy()
    lumo_idx = base_parser.lumo_idx
    homo_energy = base_parser.orbital_energies[base_parser.homo_idx]
    exc_energies = base_parser.td_excitation_energies  # ω_i in Hartree

    for i, root_file in enumerate(root_files):
        virtual_orb_idx = lumo_idx + i
        if i < len(exc_energies):
            eff_energy = homo_energy + exc_energies[i]
            composite_energies[virtual_orb_idx] = eff_energy
            print(f"  Root{i+1}: orbital {virtual_orb_idx} (LUMO+{i}) "
                  f"ε_eff = ε_HOMO + ω_{i+1} = {homo_energy:.6f} + {exc_energies[i]:.6f} "
                  f"= {eff_energy:.6f} H  (base KS: {base_parser.orbital_energies[virtual_orb_idx]:.6f} H)")
        elif root_file is not None:
            # Fallback: try extracting from Root file (should not be needed)
            try:
                root_parser = ORCAParser(str(root_file), base_parser.inp_file)
                root_parser.parse_orbital_energies()
                root_lumo_energy = root_parser.orbital_energies[root_parser.lumo_idx]
                composite_energies[virtual_orb_idx] = root_lumo_energy
                print(f"  Root{i+1}: orbital {virtual_orb_idx} fallback energy = {root_lumo_energy:.6f} H")
            except Exception as e:
                print(f"  Warning: Could not extract fallback energy from {root_file.name}: {e}")

    return composite_energies


def select_input_files() -> Tuple[Path, Path]:
    """Interactive selection of ORCA input files."""
    base_dir = Path.cwd()
    
    print("\nINPUT FILE SELECTION:")
    print(f"Current directory: {base_dir}")
    
    # Find all .out files
    out_files = sorted(base_dir.glob("*.out"))
    
    # Find all ORCA input files (.inp)
    inp_files = sorted(base_dir.glob("*.inp"))
    
    # Select output file
    if out_files:
        print("\nAvailable ORCA output files:")
        for i, f in enumerate(out_files, 1):
            print(f"  {i}) {f.name}")
        
        while True:
            choice = input("\nSelect output file (enter number or filename, or press Enter for first): ").strip()
            if not choice:
                out_file = out_files[0]
                break
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(out_files):
                    out_file = out_files[idx]
                    break
            except ValueError:
                # Try matching by filename
                for f in out_files:
                    if choice.lower() in f.name.lower():
                        out_file = f
                        break
                else:
                    print(f"✗ File not found: {choice}")
                    continue
                break
        print(f"✓ Selected output file: {out_file.name}")
    else:
        print("✗ No .out files found in directory")
        return None, None
    
    # Select ORCA input file
    if inp_files:
        print("\nAvailable ORCA input files (.inp):") 
        for i, f in enumerate(inp_files, 1):
            print(f"  {i}) {f.name}")
        
        while True:
            choice = input("\nSelect input file (enter number or filename, or press Enter for first): ").strip()
            if not choice:
                inp_file = inp_files[0]
                break
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(inp_files):
                    inp_file = inp_files[idx]
                    break
            except ValueError:
                # Try matching by filename
                for f in inp_files:
                    if choice.lower() in f.name.lower():
                        inp_file = f
                        break
                else:
                    print(f"✗ File not found: {choice}")
                    continue
                break
        print(f"✓ Selected input file: {inp_file.name}")
    else:
        print(f"✗ No ORCA input files (.inp) found in directory")
        return None, None
    
    return out_file, inp_file


def select_plane() -> str:
    """Interactive plane selection."""
    print("\nSELECT ANALYSIS PLANE:")
    print("  1) XY plane (p_z orbitals) - π system in-plane")
    print("  2) YZ plane (p_x orbitals) - out-of-plane")
    print("  3) XZ plane (p_y orbitals) - out-of-plane")
    print("  4) ALL planes (run XY, YZ, and XZ sequentially)")
    print("  5) SHELL_SUM = Σ_type |G| over every type in the family — VALIDATION CHECKSUM ONLY")
    print("     (phase-robust, but NOT rotation-invariant and NOT physical coupling)")

    while True:
        choice = input("\nEnter choice (1-5, default 1): ").strip()
        if not choice or choice == '1':
            return 'XY'
        elif choice == '2':
            return 'YZ'
        elif choice == '3':
            return 'XZ'
        elif choice == '4':
            return 'ALL'
        elif choice == '5':
            print(SHELL_SUM_WARNING)
            return 'SHELL_SUM'
        print("Invalid choice. Please enter 1, 2, 3, 4, or 5.")


def _select_custom_orbital_family() -> str:
    """Let user type any combination of s, p, d."""
    while True:
        raw = input("  Enter orbital families (space-separated, e.g. 's p' or 's d'): ").strip().lower()
        tokens = raw.replace(',', ' ').split()
        valid = [t for t in tokens if t in ('s', 'p', 'd')]
        if valid:
            return ''.join(sorted(set(valid), key='spd'.index))
        print("  No valid families found. Use any combination of: s p d")


def select_orbital_family() -> str:
    """Interactive orbital family selection."""
    print("\nSELECT ORBITAL FAMILY FOR ANALYSIS:")
    print("  1) p only          (π-conjugated organic systems)")
    print("  2) d only          (metal centers)")
    print("  3) p+d             (metal-organic systems)")
    print("  4) s+p             (σ-channel / saturated bridges)")
    print("  5) s+p+d           (full σ+π+δ)")
    print("  6) custom          (type any combination, e.g. 's d' or 's p')")

    while True:
        choice = input("\nEnter choice (1-6, default 1): ").strip()
        if not choice or choice == '1':
            return 'p'
        elif choice == '2':
            return 'd'
        elif choice == '3':
            return 'pd'
        elif choice == '4':
            return 'sp'
        elif choice == '5':
            return 'spd'
        elif choice == '6':
            return _select_custom_orbital_family()
        print("Invalid choice. Please enter 1-6.")


def configure_fermi_energy(homo: float, lumo: float) -> float:
    """Interactive Fermi energy configuration."""
    hartree_to_ev = 27.211386
    
    print("\nFERMI ENERGY (E_F) CONFIGURATION:")
    print(f"  HOMO energy: {homo:.5f} H ({homo*hartree_to_ev:.3f} eV)")
    print(f"  LUMO energy: {lumo:.5f} H ({lumo*hartree_to_ev:.3f} eV)")
    
    default_ef = (homo + lumo) / 2
    print(f"  Midpoint:    {default_ef:.5f} H ({default_ef*hartree_to_ev:.3f} eV)")
    
    while True:
        # Empty input defaults to the midpoint, matching the HermesNAO and
        # Turbomole E_F prompts. Keeps batch stdin recipes in step.
        choice = input("\nUse midpoint as E_F? (y/n, default y): ").strip().lower()
        if not choice or choice == 'y':
            print(f"✓ Using E_F = {default_ef:.5f} H")
            return default_ef
        elif choice == 'n':
            try:
                ef_input = float(input("Enter E_F value (in Hartree): ").strip())
                print(f"✓ Using E_F = {ef_input:.5f} H")
                return ef_input
            except ValueError:
                print("Invalid input. Please enter a float value.")
        else:
            print("Please enter 'y' or 'n'.")


def parse_mo_indices(indices_str: str, homo_idx: int, lumo_idx: int, n_mo: int) -> List[int]:
    """Parse comma-separated MO indices with HOMO/LUMO notation.

    Examples:
        'HOMO-2,HOMO,LUMO+1,LUMO+3' -> [homo-2, homo, lumo+1, lumo+3]
        '459,461,464,466'            -> [459, 461, 464, 466]
    """
    def resolve_token(tok: str) -> int:
        tok = tok.strip()
        if tok.startswith('HOMO'):
            rest = tok[4:]
            return homo_idx + int(rest) if rest else homo_idx
        if tok.startswith('LUMO'):
            rest = tok[4:]
            return lumo_idx + int(rest) if rest else lumo_idx
        return int(tok)

    indices = []
    for tok in indices_str.split(','):
        tok = tok.strip()
        if not tok:
            continue
        idx = resolve_token(tok)
        if 0 <= idx < n_mo:
            indices.append(idx)
    return sorted(set(indices))


def select_orbital_range(num_orbitals: int, homo_idx: int, lumo_idx: int,
                         is_td: bool = False, td_nstates: Optional[int] = None,
                         td_max_virtual: Optional[int] = None) -> Tuple[Tuple[int, int], Optional[List[int]]]:
    """Interactive selection of orbitals to include in sum.

    Returns:
        Tuple of ((start, end), mo_indices) where mo_indices is None for
        contiguous ranges or a list of specific 0-based indices.
    """
    print(f"\nORBITAL SELECTION:")
    print(f"  Total number of molecular orbitals: {num_orbitals}")
    print(f"  Orbital indices: 0 to {num_orbitals - 1}")
    print(f"  HOMO index: {homo_idx}")
    print(f"  LUMO index: {lumo_idx}")

    # TD-DFT warning
    if is_td and td_max_virtual is not None:
        print(f"\n  ⚠️  TD-DFT CALCULATION DETECTED (nstates={td_nstates})")
        print(f"  Highest virtual orbital involved in excited state transitions: {td_max_virtual}")
        print(f"  Maximum recommended end orbital: {td_max_virtual}")

    print(f"\n  Common ranges:")
    print(f"    HOMO-LUMO only: {homo_idx} to {lumo_idx}")
    if is_td and td_max_virtual is not None:
        print(f"    Within TD window: 0 to {td_max_virtual}")
    else:
        print(f"    LUMO+3: 0 to {min(lumo_idx + 3, num_orbitals - 1)}")
    print(f"    All orbitals: 0 to {num_orbitals - 1}")
    print(f"    Specific MOs: enter comma-separated (e.g. HOMO-2,HOMO,LUMO+1)")

    while True:
        try:
            start_str = input(f"Start orbital (0-{num_orbitals-1}), or comma-separated MO indices: ").strip()

            # Check if user entered comma-separated specific indices
            if ',' in start_str or 'HOMO' in start_str or 'LUMO' in start_str:
                mo_indices = parse_mo_indices(start_str, homo_idx, lumo_idx, num_orbitals)
                if mo_indices:
                    print(f"✓ Using specific MO indices: {mo_indices} ({len(mo_indices)} MOs)")
                    return (min(mo_indices), max(mo_indices)), mo_indices
                else:
                    print("No valid indices parsed. Please try again.")
                    continue

            start = int(start_str)
            end_str = input(f"End orbital (0-{num_orbitals-1}, or ALL): ").strip()
            end = num_orbitals - 1 if end_str.upper() == "ALL" else int(end_str)

            if 0 <= start <= end < num_orbitals:
                # Check TD window constraint (informational only — no confirmation needed)
                if is_td and td_max_virtual is not None and end > td_max_virtual:
                    print(f"\n⚠️  NOTE: Selected range ({end}) extends beyond ORCA TD window ({td_max_virtual}).")
                    print(f"    Proceeding with extended range (e.g. matching Gaussian-derived td_max_virtual).")

                print(f"✓ Using orbitals {start} to {end} (inclusive), total: {end - start + 1}")
                return (start, end), None
            else:
                print(f"Invalid range. Please ensure 0 <= start <= end < {num_orbitals}")
        except ValueError:
            print("Invalid input. Please enter integers or comma-separated MO indices.")


def select_coefficient_source(has_nbo: bool, has_lmo: bool, has_pm: bool) -> str:
    """Interactive selection of coefficient source: NBO, LMO, or PM Molden.

    Explains required files for each method so the user knows what they need
    before making a choice.

    Returns:
        'nbo', 'lmo', 'pm', or None
    """
    options = []
    if has_nbo:
        options.append('nbo')
    if has_lmo:
        options.append('lmo')
    if has_pm:
        options.append('pm')

    if len(options) == 0:
        return None

    if len(options) == 1:
        src = options[0]
        labels = {'nbo': 'NBO/NAO', 'lmo': 'LMO (from ORCA text)', 'pm': 'PM Molden'}
        print(f"\n✓ Using {labels[src]} coefficients (only source available)")
        return src

    # More than one source available — ask the user
    print("\n" + "="*70)
    print("COEFFICIENT SOURCE SELECTION")
    print("="*70)
    print("Choose how orbital coefficients C_rk are obtained for the G formula.\n")

    menu = []
    if has_nbo:
        menu.append(('nbo', 'NAO/NBO  — Natural Atomic/Bond Orbitals'))
    if has_lmo:
        menu.append(('lmo', 'LMO      — Localized MOs parsed from ORCA text output'))
    if has_pm:
        menu.append(('pm',  'PM Molden — Pipek-Mezey MOs from converted .loc file'))

    for idx, (key, label) in enumerate(menu, 1):
        print(f"  {idx}) {label}")

    print()
    print("Required files per method:")
    if has_nbo:
        print("  NAO/NBO  : ORCA .out + .inp  (NBO keyword needed in input: %nbo end)")
    if has_lmo:
        print("  LMO      : ORCA .out with %loc block and  print[P_MOs] 1  in %output")
    if has_pm:
        print("  PM Molden: .molden.input file produced by:")
        print("               cp <name>.loc <name>_pm_loc.gbw")
        print("               orca_2mkl <name>_pm_loc -molden    (use ORCA 6.x)")
        print("             Place the resulting .molden.input in the same directory")
        print("             as the .out file before running this script.")

    print()
    print("Note on orbital energies with PM Molden:")
    print("  ε_k values are the canonical SCF eigenvalues (orca_2mkl copies them")
    print("  verbatim). Localized orbitals do not have well-defined eigenvalues,")
    print("  so C_rk (localized) with ε_k (canonical) is a standard approximation.")

    while True:
        choice = input(f"\nSelect coefficient source (1-{len(menu)}): ").strip()
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(menu):
                src = menu[idx][0]
                labels = {'nbo': 'NAO/NBO', 'lmo': 'LMO', 'pm': 'PM Molden'}
                print(f"✓ Using {labels[src]} coefficients")
                return src
        except ValueError:
            pass
        print(f"Invalid choice. Please enter a number between 1 and {len(menu)}.")


def select_output_mode() -> str:
    """Interactive output mode selection."""
    print("\nOUTPUT MODE:")
    print("  1) All atom pairs above a G_rs threshold")
    print("  2) Between two specific atoms")
    
    while True:
        choice = input("\nEnter choice (1-2, default 1): ").strip()
        if not choice:
            choice = '1'
        if choice in ['1', '2']:
            return ['threshold', 'specific'][int(choice) - 1]
        print("Invalid choice. Please enter 1 or 2.")


def get_threshold() -> float:
    """Interactive threshold selection."""
    print("\nGREEN'S FUNCTION THRESHOLD:")
    print("Only display G_rs values with |G_rs| >= threshold")
    
    while True:
        raw = input("Enter threshold (default 0.001): ").strip()
        if not raw:
            print("✓ Using threshold: 0.001")
            return 0.001
        try:
            threshold = float(raw)
            if threshold > 0:
                print(f"✓ Using threshold: {threshold}")
                return threshold
            else:
                print("Threshold must be positive.")
        except ValueError:
            print("Invalid input. Please enter a positive number.")


def get_atom_pair(atoms: List[AtomData]) -> Tuple[int, int]:
    """Interactive selection of two atoms."""
    print("\nATOM SELECTION:")
    print("\nAvailable atoms:")
    for i, atom in enumerate(atoms):
        print(f"  {i+1}) Atom {atom.number}: {atom.element}")
    
    while True:
        try:
            atom1_idx = int(input("Select first atom (1-{}): ".format(len(atoms))).strip()) - 1
            atom2_idx = int(input("Select second atom (1-{}): ".format(len(atoms))).strip()) - 1
            
            if 0 <= atom1_idx < len(atoms) and 0 <= atom2_idx < len(atoms):
                atom1 = atoms[atom1_idx]
                atom2 = atoms[atom2_idx]
                print(f"✓ Selected atoms {atom1.number} ({atom1.element}) and {atom2.number} ({atom2.element})")
                return atom1.number, atom2.number
            else:
                print(f"Invalid selection. Please enter numbers between 1 and {len(atoms)}.")
        except ValueError:
            print("Invalid input. Please enter integers.")


def compute_greens_function_multi_orbital(
    atom1: int, atom2: int, coefficients: Dict[int, Dict[str, List[float]]],
    ef: float, orbital_energies: List[float], orbital_indices: Tuple[int, int],
    orbital_types: List[str], abs_per_type: bool = False,
    mo_indices: Optional[List[int]] = None
) -> Optional[float]:
    """
    Compute Green's function value summed over multiple orbital types.

    When abs_per_type=True (used for SHELL_SUM), each orbital type's G_rs absolute
    value is summed (sign-invariant across NAO sign conventions).

    Uses: G_rs = Σ_(orbital_types) |Σ_k (C_rk × C_sk) / (E_F - ε_k)|  (abs_per_type)
       or G_rs = Σ_(orbital_types)  Σ_k (C_rk × C_sk) / (E_F - ε_k)   (default)

    Args:
        mo_indices: If provided, iterate over these specific MO indices instead
                   of the contiguous range(start_idx, end_idx+1).
    """
    if atom1 not in coefficients or atom2 not in coefficients:
        return None

    total_g_rs = 0.0
    found_any_orbital = False

    iter_indices = mo_indices if mo_indices is not None else range(orbital_indices[0], orbital_indices[1] + 1)

    for orbital_type in orbital_types:
        if orbital_type not in coefficients[atom1] or orbital_type not in coefficients[atom2]:
            continue

        c1_list = coefficients[atom1][orbital_type]
        c2_list = coefficients[atom2][orbital_type]

        if not c1_list or not c2_list:
            continue

        found_any_orbital = True

        g_rs_this_type = 0.0
        for k in iter_indices:
            if k >= len(c1_list) or k >= len(c2_list) or k >= len(orbital_energies):
                continue
            c_r = c1_list[k]
            c_s = c2_list[k]
            numerator = c_r * c_s
            denominator = ef - orbital_energies[k]

            if abs(denominator) > 1e-10:
                g_rs_this_type += numerator / denominator

        total_g_rs += abs(g_rs_this_type) if abs_per_type else g_rs_this_type

    return total_g_rs if found_any_orbital else None


def extract_nao_coefficients_orca(out_file: str, num_orbitals: int, is_unrestricted: bool = False):
    """
    Extract NBO NAOMO coefficients from ORCA output.
    
    ORCA interfaces with NBO7, producing similar output to Gaussian.
    
    For restricted:
        Returns: {atom_number -> {orbital_type -> [coefficients for all MOs]}}
    
    For unrestricted:
        Returns: {"alpha": {atom_number -> {...}}, "beta": {atom_number -> {...}}}
    """
    print(f"\n⚠️  Note: ORCA NBO analysis requires external NBO7 program")
    print(f"   Looking for NBO output in ORCA file...")
    
    # Read file (or use cached content if available from parser)
    with open(out_file, 'r') as f:
        content = f.read()
    
    # Check if NBO analysis was performed
    if 'NATURAL BOND ORBITAL ANALYSIS' not in content and 'N A T U R A L   A T O M I C   O R B I T A L' not in content:
        print(f"\n✗ No NBO output found in ORCA file")
        print(f"   NBO analysis requires running ORCA with NBO keyword and external NBO7")
        print(f"   Using fallback: returning empty coefficient dictionary")
        return {} if not is_unrestricted else {"alpha": {}, "beta": {}}
    
    print(f"✓ Found NBO output in ORCA file")
    
    # ORCA NBO output format is similar to Gaussian
    # Parse similar to Gaussian version but with ORCA-specific markers
    
    if is_unrestricted:
        return _extract_nao_coefficients_orca_unrestricted(out_file, num_orbitals)
    else:
        return _extract_nao_coefficients_orca_restricted(out_file, num_orbitals)


def _is_mo_block_header(line: str) -> bool:
    """True for a 'NAO  1  2  3 ...' column header of the MOs-in-NAO-basis matrix.

    NBO prints these indices in I4, so beyond MO 999 they overflow to '***'.  A
    header is therefore recognised by shape (the token 'NAO' followed only by
    integers or asterisk runs) rather than by containing digits -- the latter test
    silently fails to see every block past MO 999.
    """
    parts = line.split()
    if len(parts) < 2 or parts[0] != 'NAO':
        return False
    return all(p.isdigit() or set(p) == {'*'} for p in parts[1:])


def _parse_orca_mo_block(mo_content: str, nao_list: List[Tuple[int, int, str]],
                          coefficients: Dict[int, Dict[str, List[float]]]):
    """Parse one 'MOs in the NAO basis:' block and accumulate coefficients in-place.

    Both the NAO row index and the MO column index are printed in I4 and overflow
    to '***' past 999, so both are COUNTED here rather than read.  Where the printed
    value is still legible it is used as a consistency check.
    """
    nao_idx_set = {entry[0] for entry in nao_list}
    mo_lines = mo_content.split('\n')

    col_offset = 0
    i = 0
    while i < len(mo_lines):
        line = mo_lines[i]

        if _is_mo_block_header(line):
            n_cols = len(line.split()) - 1
            # Columns run consecutively across blocks; count them.
            mo_indices = list(range(col_offset, col_offset + n_cols))
            printed_col = line.split()[1]
            if printed_col.isdigit() and int(printed_col) - 1 != col_offset:
                raise RuntimeError(
                    "MO column index mismatch in 'MOs in the NAO basis' block: "
                    f"printed {printed_col}, counted {col_offset + 1}")
            col_offset += n_cols

            row_counter = 0
            if mo_indices:
                i += 2  # Skip separator line

                while i < len(mo_lines):
                    row_line = mo_lines[i]
                    row_stripped = row_line.strip()

                    if not row_stripped:
                        i += 1
                        break
                    if _is_mo_block_header(row_stripped):
                        break

                    parts = row_line.split()
                    if len(parts) < 4:
                        i += 1
                        continue

                    coeff_start_idx = 0
                    for idx, part in enumerate(parts):
                        if ')' in part:
                            coeff_start_idx = idx + 1
                            break

                    if coeff_start_idx == 0 or len(parts) <= coeff_start_idx:
                        i += 1
                        continue

                    # Rows run consecutively within the block; count them, because the
                    # printed index is '***.' once it passes 999.  This must happen
                    # before the nao_idx_set filter below -- a skipped row still
                    # occupies a slot, and not counting it would shift every row after it.
                    row_counter += 1
                    nao_idx = row_counter
                    printed_row = parts[0].rstrip('.')
                    if printed_row.isdigit() and int(printed_row) != nao_idx:
                        raise RuntimeError(
                            "NAO row index mismatch in 'MOs in the NAO basis' block: "
                            f"printed {printed_row}, counted {nao_idx}")

                    try:
                        if nao_idx not in nao_idx_set:
                            i += 1
                            continue

                        matching_naos = [e for e in nao_list if e[0] == nao_idx]
                        for col_idx, coeff_str in enumerate(parts[coeff_start_idx:]):
                            if col_idx >= len(mo_indices):
                                break
                            try:
                                coeff = float(coeff_str)
                                mo_idx = mo_indices[col_idx]
                                for _, atom_num, orbital_type in matching_naos:
                                    if mo_idx < len(coefficients[atom_num][orbital_type]):
                                        coefficients[atom_num][orbital_type][mo_idx] += coeff
                            except (ValueError, IndexError):
                                pass

                    except (ValueError, IndexError, KeyError):
                        pass

                    i += 1
        else:
            i += 1


def _extract_nao_coefficients_orca_restricted(out_file: str, num_orbitals: int) -> Dict[int, Dict[str, List[float]]]:
    """Extract NAO coefficients for restricted calculations from ORCA output.

    Two-pass approach (same as Gaussian version):
      1. Parse NATURAL POPULATIONS section to identify Val p/d NAOs
      2. Parse 'MOs in the NAO basis:' table, matching by NAO index
    This ensures only valence NAOs are used (Rydberg/core are skipped).
    """
    with open(out_file, 'r') as f:
        content = f.read()

    # --- Pass 1: Parse NATURAL POPULATIONS section ---
    nao_section_start = content.find('NATURAL POPULATIONS:  Natural atomic orbital')
    if nao_section_start == -1:
        print(f"⚠️  Could not find NATURAL POPULATIONS section")
        return {}

    # Find the NAO listing header (try both NBO and NBO7 formats)
    nao_listing_start = content.find('NAO  Atom  No  lang   Type(AO)', nao_section_start)
    if nao_listing_start == -1:
        nao_listing_start = content.find('NAO Atom No lang   Type(AO)', nao_section_start)
    if nao_listing_start == -1:
        print(f"⚠️  Could not find NAO listing header")
        return {}

    nao_list: List[Tuple[int, int, str]] = []  # (nao_idx, atom_num, orbital_type)
    coefficients: Dict[int, Dict[str, List[float]]] = {}

    nao_lines = content[nao_listing_start:].split('\n')

    for line in nao_lines[2:]:  # Skip header + separator
        if not line.strip():
            continue
        if 'Summary of Natural' in line or 'Natural Population' in line:
            break

        parts = line.split()
        if len(parts) < 6:
            continue

        try:
            nao_idx = int(parts[0])
            atom_num = int(parts[2])
            orbital_letter = parts[3].lower()
            nao_type = parts[4]  # e.g. 'Val(', 'Ryd(', 'Cor('

            # Only keep valence s, p, and d orbitals
            if orbital_letter in ['s', 'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2'] \
                    and 'VAL' in nao_type.upper():
                orbital_type = orbital_letter
                if atom_num not in coefficients:
                    coefficients[atom_num] = {}
                if orbital_type not in coefficients[atom_num]:
                    coefficients[atom_num][orbital_type] = []
                nao_list.append((nao_idx, atom_num, orbital_type))
        except (ValueError, IndexError):
            continue

    if not nao_list:
        print(f"⚠️  No valence p/d NAOs found in NATURAL POPULATIONS")
        return {}

    # Initialize coefficient lists with zeros
    for atom_num in coefficients:
        for orbital_type in coefficients[atom_num]:
            coefficients[atom_num][orbital_type] = [0.0] * num_orbitals

    # --- Pass 2: Parse 'MOs in the NAO basis:' table ---
    mo_section_start = content.find('MOs in the NAO basis:')
    if mo_section_start == -1:
        print(f"⚠️  Could not find 'MOs in the NAO basis:' section")
        return {}

    # Find section end
    section_end = len(content)
    for end_marker in ['NATURAL BOND ORBITALS', 'NBO SUMMARY', 'NHO DIRECTIONALITY',
                        'SECOND ORDER PERTURBATION', 'Writing the NBO output',
                        '****ORCA TERMINATED']:
        idx = content.find(end_marker, mo_section_start + 100)
        if idx != -1 and idx < section_end:
            section_end = idx

    mo_content = content[mo_section_start:section_end]
    _parse_orca_mo_block(mo_content, nao_list, coefficients)

    if not coefficients:
        print(f"⚠️  No NAO coefficients extracted")
        return {}

    print(f"✓ Extracted NAO coefficients for {len(coefficients)} atoms")
    return coefficients


def _extract_nao_coefficients_orca_unrestricted(out_file: str, num_orbitals: int):
    """Extract NAO coefficients for unrestricted calculations from ORCA output.

    Parses separate alpha and beta 'MOs in the NAO basis:' blocks (first = alpha,
    second = beta), mirroring how Gaussian unrestricted NBO output is structured.
    Falls back to symmetric coefficients with a warning if only one block is found.
    """
    with open(out_file, 'r') as f:
        content = f.read()

    # --- Parse NATURAL POPULATIONS (shared for alpha and beta) ---
    nao_section_start = content.find('NATURAL POPULATIONS:  Natural atomic orbital')
    if nao_section_start == -1:
        print(f"⚠️  Could not find NATURAL POPULATIONS section")
        return {"alpha": {}, "beta": {}}

    nao_listing_start = content.find('NAO  Atom  No  lang   Type(AO)', nao_section_start)
    if nao_listing_start == -1:
        nao_listing_start = content.find('NAO Atom No lang   Type(AO)', nao_section_start)
    if nao_listing_start == -1:
        print(f"⚠️  Could not find NAO listing header")
        return {"alpha": {}, "beta": {}}

    nao_list: List[Tuple[int, int, str]] = []
    coefficients_template: Dict[int, Dict[str, None]] = {}

    nao_lines = content[nao_listing_start:].split('\n')
    for line in nao_lines[2:]:
        if not line.strip():
            continue
        if 'Summary of Natural' in line or 'Natural Population' in line:
            break
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            nao_idx = int(parts[0])
            atom_num = int(parts[2])
            orbital_letter = parts[3].lower()
            nao_type = parts[4]
            if orbital_letter in ['s', 'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2'] \
                    and 'VAL' in nao_type.upper():
                if atom_num not in coefficients_template:
                    coefficients_template[atom_num] = {}
                coefficients_template[atom_num][orbital_letter] = None
                nao_list.append((nao_idx, atom_num, orbital_letter))
        except (ValueError, IndexError):
            continue

    if not nao_list:
        print(f"⚠️  No valence p/d NAOs found in NATURAL POPULATIONS")
        return {"alpha": {}, "beta": {}}

    # --- Find all 'MOs in the NAO basis:' sections ---
    mo_positions = []
    start = 0
    while True:
        pos = content.find('MOs in the NAO basis:', start)
        if pos == -1:
            break
        mo_positions.append(pos)
        start = pos + 1

    if len(mo_positions) < 2:
        print(f"⚠️  Only one 'MOs in the NAO basis:' block found for unrestricted calculation.")
        print(f"   Using same coefficients for alpha and beta spins.")
        restricted = _extract_nao_coefficients_orca_restricted(out_file, num_orbitals)
        return {"alpha": restricted, "beta": restricted}

    # Find end of NBO section for the beta block
    section_end = len(content)
    for end_marker in ['NATURAL BOND ORBITALS', 'NBO SUMMARY', 'NHO DIRECTIONALITY',
                        'SECOND ORDER PERTURBATION', 'Writing the NBO output',
                        '****ORCA TERMINATED']:
        idx = content.find(end_marker, mo_positions[1] + 100)
        if idx != -1 and idx < section_end:
            section_end = idx

    alpha_content = content[mo_positions[0]:mo_positions[1]]
    beta_content  = content[mo_positions[1]:section_end]

    # Build two independent coefficient dicts from the shared template
    def _make_coeffs() -> Dict[int, Dict[str, List[float]]]:
        return {
            atom_num: {orb: [0.0] * num_orbitals for orb in orbs}
            for atom_num, orbs in coefficients_template.items()
        }

    coefficients_alpha = _make_coeffs()
    coefficients_beta  = _make_coeffs()

    _parse_orca_mo_block(alpha_content, nao_list, coefficients_alpha)
    _parse_orca_mo_block(beta_content,  nao_list, coefficients_beta)

    print(f"✓ Extracted alpha NAO coefficients for {len(coefficients_alpha)} atoms")
    print(f"✓ Extracted beta  NAO coefficients for {len(coefficients_beta)} atoms")
    return {"alpha": coefficients_alpha, "beta": coefficients_beta}


def extract_pm_coefficients_molden(molden_file: str) -> Tuple[Dict[int, Dict[str, List[float]]], List[float]]:
    """
    Extract Pipek-Mezey localized MO coefficients from an ORCA Molden file.

    The Molden file must be produced by converting the ORCA .loc binary file with
    orca_2mkl (use the same ORCA version that ran the calculation):

        cp <basename>.loc <basename>_pm_loc.gbw
        orca_2mkl <basename>_pm_loc -molden

    AO coefficients of the same angular-momentum type on the same atom are summed
    to yield one projected coefficient per (atom, orbital_type, MO).

    Molden p ordering (px, py, pz) and spherical d ordering ([5D] marker:
    dz2, dxz, dyz, dx2y2, dxy) were verified against ORCA text output.

    Returns:
        coefficients : {atom_number -> {orbital_type -> [coeff for each MO]}}
        orbital_energies : list of MO energies in Hartree
                           NOTE: these are canonical SCF eigenvalues copied
                           verbatim by orca_2mkl — not diagonal Fock elements
                           in the localized basis.
    """
    with open(molden_file, 'r') as f:
        lines = f.readlines()

    use_5d = any('[5D]' in line or '[5d]' in line for line in lines)
    use_7f = any('[7F]' in line or '[7f]' in line for line in lines)
    p_components = ['px', 'py', 'pz']
    d_components = (['dz2', 'dxz', 'dyz', 'dx2y2', 'dxy'] if use_5d
                    else ['dxx', 'dyy', 'dzz', 'dxy', 'dxz', 'dyz'])
    n_f_components = 7 if use_7f else 10   # spherical f=7, Cartesian f=10
    # f-component labels — used only to pad bf_map; not included in orbital family
    f_components = [f'f{i}' for i in range(n_f_components)]
    # g-functions (rarely used, pad with 9 spherical if present)
    g_components = ['g0', 'g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'g7', 'g8']

    sections: Dict[str, int] = {}
    for i, line in enumerate(lines):
        stripped = line.strip().lower()
        if stripped.startswith('[atoms]'):
            sections['atoms'] = i
        elif stripped == '[gto]':
            sections['gto'] = i
        elif stripped == '[mo]':
            sections['mo'] = i
            break

    if 'gto' not in sections or 'mo' not in sections:
        raise ValueError(f"Molden file missing [GTO] or [MO] section: {molden_file}")

    # --- Build basis-function map from [GTO] ---
    bf_map: List[Tuple[int, str]] = []   # bf_map[idx] = (atom_number, orbital_type)
    mo_start = sections['mo']
    i = sections['gto'] + 1
    current_atom: Optional[int] = None

    while i < mo_start:
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            current_atom = int(parts[0])
            continue
        if (len(parts) >= 2 and len(parts[0]) == 1
                and parts[0].lower() in ('s', 'p', 'd', 'f', 'g')
                and current_atom is not None):
            ang_mom = parts[0].lower()
            n_prim = int(parts[1])
            i += n_prim
            if ang_mom == 's':
                bf_map.append((current_atom, 's'))
            elif ang_mom == 'p':
                for comp in p_components:
                    bf_map.append((current_atom, comp))
            elif ang_mom == 'd':
                for comp in d_components:
                    bf_map.append((current_atom, comp))
            elif ang_mom == 'f':
                for comp in f_components:
                    bf_map.append((current_atom, comp))
            elif ang_mom == 'g':
                for comp in g_components:
                    bf_map.append((current_atom, comp))

    num_bfs = len(bf_map)

    # --- Parse [MO] section ---
    orbital_energies: List[float] = []
    mo_coeffs_list: List[List[float]] = []
    current_coeffs: Optional[List[float]] = None

    i = mo_start + 1
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        lower = line.lower()
        if lower.startswith('sym='):
            if current_coeffs is not None:
                mo_coeffs_list.append(current_coeffs)
            current_coeffs = [0.0] * num_bfs
        elif lower.startswith('ene='):
            orbital_energies.append(float(line.split('=')[1]))
        elif lower.startswith('spin=') or lower.startswith('occup='):
            pass
        else:
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and current_coeffs is not None:
                bf_idx = int(parts[0]) - 1   # Molden is 1-indexed
                if 0 <= bf_idx < num_bfs:
                    current_coeffs[bf_idx] = float(parts[1])

    if current_coeffs is not None:
        mo_coeffs_list.append(current_coeffs)

    num_mos = len(orbital_energies)

    # --- Project onto per-atom orbital types ---
    coefficients: Dict[int, Dict[str, List[float]]] = {}
    for mo_idx, mo_coeff in enumerate(mo_coeffs_list):
        for bf_idx, (atom_num, orb_type) in enumerate(bf_map):
            if atom_num not in coefficients:
                coefficients[atom_num] = {}
            if orb_type not in coefficients[atom_num]:
                coefficients[atom_num][orb_type] = [0.0] * num_mos
            coefficients[atom_num][orb_type][mo_idx] += mo_coeff[bf_idx]

    print(f"✓ Extracted PM localized MO coefficients for {len(coefficients)} atoms")
    print(f"  Basis functions: {num_bfs}, MOs: {num_mos}, "
          f"d-type: {'spherical [5D]' if use_5d else 'Cartesian'}")
    return coefficients, orbital_energies


def _parse_molden_raw_matrix(molden_file: str) -> Tuple[List[List[float]], List[float]]:
    """
    Parse a Molden file and return the raw AO coefficient matrix.

    Returns:
        C_list   : list of N_MO lists, each of length N_AO
                   C_list[mo_idx][bf_idx] = AO expansion coefficient
        energies : list of N_MO energies (Hartree) from Ene= fields
    """
    with open(molden_file, 'r') as f:
        lines = f.readlines()

    use_5d = any('[5D]' in line or '[5d]' in line for line in lines)
    use_7f = any('[7F]' in line or '[7f]' in line for line in lines)

    sections: Dict[str, int] = {}
    for i, line in enumerate(lines):
        stripped = line.strip().lower()
        if stripped == '[gto]':
            sections['gto'] = i
        elif stripped == '[mo]':
            sections['mo'] = i
            break

    if 'gto' not in sections or 'mo' not in sections:
        raise ValueError(f"Molden file missing [GTO] or [MO] section: {molden_file}")

    # Count basis functions from [GTO] section
    mo_start = sections['mo']
    num_bfs = 0
    i = sections['gto'] + 1
    current_atom = None
    while i < mo_start:
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            current_atom = int(parts[0])
            continue
        if (len(parts) >= 2 and len(parts[0]) == 1
                and parts[0].lower() in ('s', 'p', 'd', 'f', 'g')
                and current_atom is not None):
            ang_mom = parts[0].lower()
            n_prim = int(parts[1])
            i += n_prim
            if ang_mom == 's':
                num_bfs += 1
            elif ang_mom == 'p':
                num_bfs += 3
            elif ang_mom == 'd':
                num_bfs += 5 if use_5d else 6
            elif ang_mom == 'f':
                num_bfs += 7 if use_7f else 10
            elif ang_mom == 'g':
                num_bfs += 9  # spherical g (ORCA default)

    # Parse [MO] section — keep raw coefficients per basis function
    orbital_energies: List[float] = []
    C_list: List[List[float]] = []
    current_coeffs: Optional[List[float]] = None

    i = mo_start + 1
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        lower = line.lower()
        if lower.startswith('sym='):
            if current_coeffs is not None:
                C_list.append(current_coeffs)
            current_coeffs = [0.0] * num_bfs
        elif lower.startswith('ene='):
            orbital_energies.append(float(line.split('=')[1]))
        elif lower.startswith('spin=') or lower.startswith('occup='):
            pass
        else:
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and current_coeffs is not None:
                bf_idx = int(parts[0]) - 1   # Molden is 1-indexed
                if 0 <= bf_idx < num_bfs:
                    current_coeffs[bf_idx] = float(parts[1])

    if current_coeffs is not None:
        C_list.append(current_coeffs)

    return C_list, orbital_energies


def compute_lmo_fock_diagonal(can_molden_file: str, lmo_molden_file: str,
                               n_occ: Optional[int] = None) -> List[float]:
    """
    Compute diagonal Fock elements F_kk in the LMO basis.

    Exact formula (proper AO overlap metric, no S=I approximation):

        From  M^T · S · M = I  (M = canonical AO coefficient matrix, N_AO × N_MO)
        →  M^T · S = M^{-1}   (when M is square, i.e. N_MO = N_AO)

        Proper S-metric overlap of canonical MO i with LMO k:
            U_ik = Σ_μν (C^can_i)_μ · S_μν · (C^LMO_k)_ν = [M^{-1} · c^LMO_k]_i

        Diagonal Fock element:
            F_kk = Σ_i ε_i^(can) · U_ik²

    Requires that the canonical Molden has N_MO = N_AO (full basis, all MOs
    present) so that the coefficient matrix is square and invertible.

    This mirrors the Turbomole approach, where 'eigenvalue=' in the lmos file
    stores ⟨ψ_k^LMO|F|ψ_k^LMO⟩ computed internally during localization.

    Args:
        can_molden_file : path to canonical Molden (from orca_2mkl on .gbw)
        lmo_molden_file : path to LMO Molden (from orca_2mkl on .loc)
        n_occ           : number of occupied MOs (default: length of LMO file)

    Returns:
        List of n_occ F_kk values (Hartree), one per occupied LMO.
    """
    C_can_list, eps_can = _parse_molden_raw_matrix(can_molden_file)
    C_lmo_list, _       = _parse_molden_raw_matrix(lmo_molden_file)

    if not C_can_list or not C_lmo_list:
        raise ValueError("Empty coefficient matrix in one of the Molden files")

    n_ao = len(C_can_list[0])
    if len(C_lmo_list[0]) != n_ao:
        raise ValueError(
            f"Basis function count mismatch: canonical ({n_ao}) vs "
            f"LMO ({len(C_lmo_list[0])})")

    n_can = len(C_can_list)
    if n_can != n_ao:
        raise ValueError(
            f"Canonical Molden is not square ({n_can} MOs vs {n_ao} AOs). "
            f"All {n_ao} MOs (occupied + virtual) must be present.")

    if n_occ is None:
        n_occ = len(C_lmo_list)

    print(f"  Computing LMO Fock diagonal: {n_ao} AOs, {n_occ} occupied MOs "
          f"(exact S-metric via M^{{-1}})")

    # M_can: (N_AO, N_AO) — each column is a canonical MO
    M_can     = np.array(C_can_list).T          # shape (n_ao, n_ao)
    # M_lmo_occ: (N_AO, n_occ) — each column is an occupied LMO
    M_lmo_occ = np.array(C_lmo_list[:n_occ]).T  # shape (n_ao, n_occ)
    eps_occ   = np.array(eps_can[:n_occ])        # shape (n_occ,)

    # U[i,k] = proper <ψ_i^can|ψ_k^LMO> overlap = [M_can^{-1} · c_lmo_k]_i
    M_inv = np.linalg.inv(M_can)                 # shape (n_ao, n_ao)
    U     = M_inv[:n_occ, :] @ M_lmo_occ         # shape (n_occ, n_occ)

    # F_kk = Σ_i ε_i · U_ik²
    fock_diag_arr = (eps_occ[:, np.newaxis] * U ** 2).sum(axis=0)

    # Sanity: Σ_i U_ik² ≈ 1 for each LMO k (unitary rotation within occupied space)
    sum_u2  = (U ** 2).sum(axis=0)
    max_dev = float(np.max(np.abs(sum_u2 - 1.0)))
    if max_dev > 0.05:
        print(f"  ⚠️  Large deviation from unity in Σ_i U_ik² (max |Δ|={max_dev:.3f}); "
              f"results may be inaccurate")
    else:
        print(f"  ✓ Normalization check passed (max |Σ_i U_ik²−1| = {max_dev:.4f})")

    return fock_diag_arr.tolist()


def write_output_files(plane: str, ef: float, num_orbitals: int, orb_range: Tuple[int, int],
                        homo_idx: int, lumo_idx: int, results: List[Tuple[int, int, float, float]],
                        threshold: float, out_file: Path, inp_file: Path,
                        calc_mode: str = 'threshold', atom1: Optional[int] = None, atom2: Optional[int] = None,
                        is_unrestricted: bool = False, spin_channel: str = 'alpha+beta',
                        is_td: bool = False, td_nstates: Optional[int] = None,
                        td_max_virtual: Optional[int] = None,
                        mo_indices: Optional[List[int]] = None,
                        decompose: bool = False, active_channels: Optional[List[str]] = None):
    """Write results to output files."""

    mol_name = out_file.stem
    spin_suffix = ""
    if is_unrestricted and spin_channel in ['alpha', 'beta']:
        spin_suffix = f"_{spin_channel}"

    # .txt — backward-compatible 4-column format
    plane_output = out_file.parent / f"orca_{mol_name}_{plane}{spin_suffix}.txt"
    try:
        with open(plane_output, 'w') as f:
            for a1, a2, g_rs, distance, *_ in results:
                f.write(f"{a1:3d} {a2:3d} {g_rs:15.6f} {distance:15.6f}\n")
        print(f"\n✓ Results written to {plane_output.name}")
    except IOError as e:
        print(f"\nWARNING: Could not write to {plane_output.name}: {e}")
    
    # Write summary .out file
    summary_file = out_file.parent / f"orca_{mol_name}_{plane}{spin_suffix}_summary.txt"
    try:
        with open(summary_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write(f"YOSHIZAWA GREEN'S FUNCTION CALCULATION - {plane} PLANE\n")
            f.write("ORCA VERSION\n")
            f.write("="*80 + "\n\n")
            
            f.write("CALCULATION PARAMETERS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Molecular system:       {mol_name}\n")
            f.write(f"ORCA output file:       {out_file.name}\n")
            f.write(f"ORCA input file:        {inp_file.name}\n")
            f.write(f"Analysis plane:         {plane}\n")
            
            if is_unrestricted:
                f.write(f"Calculation type:       Unrestricted\n")
                f.write(f"Spin channel:           {spin_channel}\n")
            else:
                f.write(f"Calculation type:       Restricted\n")
            
            if is_td and td_nstates:
                f.write(f"TD-DFT:                 {td_nstates} states\n")
                if td_max_virtual is not None:
                    f.write(f"Max virtual orbital:    {td_max_virtual}\n")
            
            f.write("\nORBITAL INFORMATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total MOs:              {num_orbitals}\n")
            f.write(f"HOMO index:             {homo_idx}\n")
            f.write(f"LUMO index:             {lumo_idx}\n")
            if mo_indices is not None:
                f.write(f"Specific MO indices:    {', '.join(str(i) for i in mo_indices)}\n")
                f.write(f"Total orbitals in sum:  {len(mo_indices)}\n\n")
            else:
                f.write(f"Orbital range:          {orb_range[0]} to {orb_range[1]}\n")
                f.write(f"Total orbitals in sum:  {orb_range[1] - orb_range[0] + 1}\n\n")
            
            f.write("FERMI ENERGY\n")
            f.write("-" * 80 + "\n")
            f.write(f"E_F (Hartree):          {ef:.8f}\n")
            f.write(f"E_F (eV):               {ef * 27.211386:.6f}\n\n")
            
            f.write("RESULTS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Threshold:              {threshold:.6f}\n")
            f.write(f"Total pairs found:      {len(results)}\n")
            f.write(f"Output file:            {plane_output.name}\n")
            f.write("\n")
        print(f"✓ Summary written to {summary_file.name}")
    except IOError as e:
        print(f"WARNING: Could not write to {summary_file.name}: {e}")


def display_summary(plane: str, ef: float, num_orbitals: int, orb_range: Tuple[int, int],
                   orbital_family: str = 'p_only', orbital_types: List[str] = None,
                   mo_indices: Optional[List[int]] = None):
    """Display calculation summary."""
    if orbital_types is None:
        orbital_types = ['pz']

    print("\n" + "="*70)
    print("CALCULATION SUMMARY")
    print("="*70)
    print(f"Plane:                {plane}")
    family_label = '+'.join(c for c in 'spd' if c in orbital_family)
    print(f"Orbital family:       {family_label}")

    # Format orbital names
    formatted_orbitals = []
    for orb in orbital_types:
        if orb == 'dx2y2':
            formatted_orbitals.append('dx²-y²')
        elif orb == 'dz2':
            formatted_orbitals.append('dz²')
        else:
            formatted_orbitals.append(orb)

    print(f"Orbital types:        {', '.join(formatted_orbitals)}")
    print(f"Fermi energy (E_F):   {ef:.6f} H")
    print(f"Total MOs:            {num_orbitals}")
    if mo_indices is not None:
        print(f"Specific MO indices:  {mo_indices} ({len(mo_indices)} MOs)")
    else:
        print(f"Orbitals in sum:      {orb_range[0]} to {orb_range[1]} ({orb_range[1] - orb_range[0] + 1} total)")
    print("="*70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# HERMES NAO branch — density-matrix pre-NAO using ORCA canonical Molden file
# ─────────────────────────────────────────────────────────────────────────────

def _parse_orca_excitation_energies(out_file: Path) -> List[float]:
    """Parse TD excitation energies (in Hartree) from an ORCA .out file.

    Looks for lines of the form:
      STATE  N:  E=   X.XXXXXX au  ...
    Returns list of energies in Hartree, ordered by state index.
    """
    import re as _re
    pattern = _re.compile(r'STATE\s+\d+:\s+E=\s+([\d.]+)\s+au')
    energies: List[float] = []
    try:
        with open(out_file) as fh:
            for line in fh:
                m = pattern.search(line)
                if m:
                    energies.append(float(m.group(1)))
    except Exception:
        pass
    return energies


def _orca_hnao_apply_rooted_approach(energies, lumo_idx: int, td_max_virtual: int,
                                      base_dir: Path):
    """Replace virtual orbital energies using state-specific excitation energies.

    Uses ε_eff_i = ε_HOMO + ω_i (same formula as ORCA NBO/loc rooted approach),
    where ω_i is parsed from Root{i}_*.out ORCA output files in base_dir.
    ORCA's iroot N reruns TD-DFT but does not produce state-specific KS orbital
    energies — all Root*.out files contain identical ground-state eigenvalues.

    Args:
        energies:       1-D array of orbital energies from canonical Molden
        lumo_idx:       0-based LUMO index
        td_max_virtual: highest virtual orbital in the TD window (= orb_range end)
        base_dir:       directory to search for Root out files

    Returns:
        Modified (or unchanged) energy array.
    """
    n_roots = td_max_virtual - lumo_idx + 1
    if n_roots <= 0:
        return energies

    root_files = []
    for i in range(1, n_roots + 1):
        matches = sorted(f for f in base_dir.glob("*.out")
                         if f.name.lower().startswith(f'root{i}_'))
        root_files.append(matches[0] if matches else None)

    if all(f is None for f in root_files):
        return energies   # no Root files present — silent skip

    print("\n" + "="*60)
    print("ROOTED TD-DFT APPROACH")
    print("="*60)
    found   = [(i + 1, f) for i, f in enumerate(root_files) if f is not None]
    missing = [i + 1      for i, f in enumerate(root_files) if f is None]
    print(f"+ Found {len(found)}/{n_roots} Root output files:")
    for idx, f in found:
        print(f"  Root{idx}: {f.name}")
    if missing:
        print(f"x Missing Root outputs: {', '.join(f'Root{i}' for i in missing)}")
        print("  (will keep base TD energy for missing orbitals)")

    choice = input("\nUse rooted TD-DFT approach? (y/n, default n): ").strip().lower()
    if choice != 'y':
        return energies

    # Parse excitation energies from Root1 out (all roots list the full spectrum).
    # Skip root files whose absorption spectrum collapsed to all zeros (failed iroot calc).
    exc_energies: List[float] = []
    for root_file in root_files:
        if root_file is not None:
            parsed = _parse_orca_excitation_energies(root_file)
            if parsed and any(e > 0 for e in parsed):
                exc_energies = parsed
                print(f"  Excitation energies from: {root_file.name}")
                break
            elif parsed:
                print(f"  WARNING: {root_file.name} has all-zero excitation energies (collapsed calc) — skipping")

    homo_energy = float(energies[lumo_idx - 1])
    if exc_energies:
        print(f"  Using E_HOMO + omega_i formula (consistent with ORCA NBO/loc rooted)")
    else:
        print(f"  WARNING: No excitation energies found in Root out files — "
              f"falling back to Root LUMO energies (ground-state eigenvalues)")

    composite = energies.copy()
    for i, root_file in enumerate(root_files):
        virtual_idx = lumo_idx + i
        if exc_energies and i < len(exc_energies):
            eff_energy = homo_energy + exc_energies[i]
            composite[virtual_idx] = eff_energy
            print(f"  Root{i+1}: orbital {virtual_idx} (LUMO+{i}) "
                  f"energy = {eff_energy:.6f} H  "
                  f"(base: {float(energies[virtual_idx]):.6f} H)")
        elif root_file is not None:
            # Fallback: Root LUMO from ORCAParser (ground-state eigenvalue)
            try:
                root_parser = ORCAParser(str(root_file), str(root_file))
                root_parser.parse_orbital_energies()
                root_lumo_energy = root_parser.orbital_energies[root_parser.lumo_idx]
                composite[virtual_idx] = root_lumo_energy
                print(f"  Root{i+1}: orbital {virtual_idx} (LUMO+{i}) "
                      f"energy = {root_lumo_energy:.6f} H  "
                      f"(base: {float(energies[virtual_idx]):.6f} H)")
            except Exception as e:
                print(f"  Warning: Could not parse {root_file.name}: {e}")
                print(f"   Keeping base TD energy for orbital {virtual_idx}")
        else:
            print(f"  Root{i+1}: orbital {virtual_idx} — no Root file, keeping base energy")

    print("+ Composite orbital energies built")
    return composite


def _orca_select_spin_channel() -> List[Optional[str]]:
    """Ask which spin channel(s) to analyse for an unrestricted calculation."""
    print("\nSPIN CHANNEL SELECTION:")
    print("Electrons conserve spin during transport.")
    print("  1) Alpha spin electrons")
    print("  2) Beta spin electrons")
    print("  3) Analyze both spins separately (default)")
    choice = input("\nEnter choice (1-3, default 3): ").strip() or "3"
    if choice == "1":
        print("✓ Analysing alpha spin only")
        return ['alpha']
    if choice == "2":
        print("✓ Analysing beta spin only")
        return ['beta']
    print("✓ Analysing alpha and beta separately")
    return ['alpha', 'beta']


def _orca_configure_fermi_unrestricted(homo_a: float, lumo_a: float,
                                       homo_b: float, lumo_b: float):
    """Configure E_F for an unrestricted calculation, returning (ef_alpha, ef_beta).

    Mirrors the Turbomole driver so cross-framework comparisons can be run at
    matched Fermi energies. Energies are in Hartree and are already rooted if a
    state-specific approach was applied.
    """
    ha_ev = 27.211386245988
    mid_a = (homo_a + lumo_a) / 2.0
    mid_b = (homo_b + lumo_b) / 2.0
    avg   = (mid_a + mid_b) / 2.0

    print("\nFERMI ENERGY (E_F) CONFIGURATION - UNRESTRICTED:")
    print(f"  Alpha HOMO energy: {homo_a:.5f} H ({homo_a * ha_ev:.3f} eV)")
    print(f"  Alpha LUMO energy: {lumo_a:.5f} H ({lumo_a * ha_ev:.3f} eV)")
    print(f"  Beta HOMO energy:  {homo_b:.5f} H ({homo_b * ha_ev:.3f} eV)")
    print(f"  Beta LUMO energy:  {lumo_b:.5f} H ({lumo_b * ha_ev:.3f} eV)")
    print(f"  Alpha midpoint:    {mid_a:.5f} H ({mid_a * ha_ev:.3f} eV)")
    print(f"  Beta midpoint:     {mid_b:.5f} H ({mid_b * ha_ev:.3f} eV)")
    print(f"  Average midpoint:  {avg:.5f} H ({avg * ha_ev:.3f} eV)")
    print("\nOptions:")
    print("  1) Use average midpoint for both (default)")
    print("  2) Use separate midpoints (alpha and beta)")
    print("  3) Enter custom values")

    choice = input("\nEnter choice (1-3, default 1): ").strip() or "1"
    if choice == "2":
        print(f"✓ Using E_F(alpha) = {mid_a:.5f} H, E_F(beta) = {mid_b:.5f} H")
        return mid_a, mid_b
    if choice == "3":
        while True:
            try:
                va = float(input("  E_F alpha (Hartree): ").strip())
                vb = float(input("  E_F beta  (Hartree): ").strip())
                break
            except ValueError:
                print("  Invalid input. Please enter numeric values.")
        print(f"✓ Using E_F(alpha) = {va:.5f} H, E_F(beta) = {vb:.5f} H")
        return va, vb
    print(f"✓ Using E_F = {avg:.5f} H (average midpoint)")
    return avg, avg


def _run_orca_hermes_nao_branch() -> None:
    """
    HERMES NAO branch for compute_greens_function_orca.py.

    Reads the canonical ORCA Molden file (non-_loc *.molden.input) in the
    current working directory, computes NAO coefficients via the
    density-matrix pre-NAO algorithm, and writes G_rs results to
    {mol}_orca_HermesNAO_{plane}.txt.

    Stdin sequence for batch use:
        \\n          plane  (default XY)
        \\n          orbital family  (default p)
        0\\n         start orbital
        {homo}\\n   end orbital
        y\\n         E_F midpoint (use midpoint? y/n)
        0.001\\n    threshold
    """
    import sys as _sys

    cwd = Path.cwd()
    hermes_dir = Path(__file__).resolve().parent
    _sys.path.insert(0, str(hermes_dir))

    # ── Find canonical .molden.input (not _loc) ────────────────────────────────
    all_moldens = sorted(cwd.glob("*.molden.input"))
    canonical_moldens = [f for f in all_moldens if '_loc' not in f.stem]
    if not canonical_moldens:
        print(f"ERROR: No canonical .molden.input found in {cwd}")
        print("  (need the non-_loc file from:  orca_2mkl <name> -molden)")
        return

    molden_path = canonical_moldens[0]
    if len(canonical_moldens) > 1:
        print(f"Multiple canonical Molden files found; using {molden_path.name}")
    else:
        print(f"Using Molden: {molden_path.name}")

    # ── Compute NAOs ───────────────────────────────────────────────────────────
    try:
        from compute_nao_from_orca import (compute_nao_from_orca,
                                           compute_nao_from_orca_uhf)
    except ImportError as e:
        print(f"ERROR: cannot import compute_nao_from_orca: {e}")
        return

    # Detect spin treatment straight from the Molden [MO] section. A UKS/UHF
    # Molden carries an explicit "Spin= Beta" block; a restricted one does not.
    try:
        _molden_text = molden_path.read_text(errors='ignore')
    except IOError as e:
        print(f"ERROR reading Molden file: {e}")
        return
    is_unrestricted = re.search(r'Spin\s*=\s*Beta', _molden_text, re.IGNORECASE) is not None

    try:
        if is_unrestricted:
            print("✓ Unrestricted Molden detected — using the UHF NAO route")
            nao_result = compute_nao_from_orca_uhf(str(molden_path))
        else:
            nao_result = compute_nao_from_orca(str(molden_path))
    except Exception as e:
        print(f"ERROR computing NAOs: {e}")
        return

    ao_list    = nao_result["ao_list"]
    elements   = nao_result["elements"]         # list of str element symbols
    coords_ang = nao_result["coords_ang"]       # (n_atoms, 3) Angstrom
    nao_occ    = nao_result["nao_occupancies"]  # (n_ao,)

    if is_unrestricted:
        # NAOs come from the total density; both spins are expressed in that
        # common NAO basis, so alpha and beta stay directly comparable.
        C_alpha, C_beta = nao_result["C_nao_alpha"], nao_result["C_nao_beta"]
        e_alpha, e_beta = nao_result["energies_alpha"], nao_result["energies_beta"]
        nocc_alpha, nocc_beta = nao_result["n_occ_alpha"], nao_result["n_occ_beta"]
    else:
        C_alpha = C_beta = nao_result["C_nao"]           # (n_nao, n_mo)
        e_alpha = e_beta = nao_result["energies"]        # (n_mo,)
        nocc_alpha = nocc_beta = nao_result["n_occ"]

    n_mo     = len(e_alpha)
    homo_idx = nocc_alpha - 1
    lumo_idx = nocc_alpha

    if is_unrestricted:
        print(f"✓ NAO computation done: {n_mo} MOs, "
              f"HOMO(alpha)={homo_idx}, HOMO(beta)={nocc_beta - 1}")
    else:
        print(f"✓ NAO computation done: {n_mo} MOs, HOMO={homo_idx}, LUMO={lumo_idx}")

    # ── Organise NAO coefficients by atom & orbital type ──────────────────────
    try:
        from compute_nao_from_turbomole import organize_nao_coefficients_by_atom
    except ImportError as e:
        print(f"ERROR: cannot import organize_nao_coefficients_by_atom: {e}")
        return

    nao_for_org = {
        'ao_basis':              ao_list,
        'nao_occupancies_alpha': nao_occ,
        'nao_occupancies_beta':  nao_occ,
        'mo_in_nao_alpha':       C_alpha,
        'mo_in_nao_beta':        C_beta,
        'mo_energies_alpha':     e_alpha,
        'mo_energies_beta':      e_beta,
    }
    nao_by_spin  = organize_nao_coefficients_by_atom(nao_for_org)

    print(f"✓ Coefficients organised for {len(nao_by_spin['alpha'])} atoms")

    # ── Build atom list for distance computation ───────────────────────────────
    atoms = []
    for atom_idx_0, (elem, xyz) in enumerate(zip(elements, coords_ang)):
        atoms.append(AtomData(
            number  = atom_idx_0 + 1,
            element = elem,
            x       = float(xyz[0]),
            y       = float(xyz[1]),
            z       = float(xyz[2]),
        ))

    # ── Interactive configuration ──────────────────────────────────────────────
    plane          = select_plane()
    planes_to_run  = ['XY', 'YZ', 'XZ'] if plane == 'ALL' else [plane]
    # SHELL_SUM runs as a single pass but uses all three p-orbitals via PLANE_ORBITAL_MAP['SHELL_SUM']
    orbital_family = select_orbital_family()
    decompose = len(orbital_family) > 1
    active_channels = [ch for ch in 'spd' if ch in orbital_family]

    orb_range, mo_indices = select_orbital_range(n_mo, homo_idx, lumo_idx)
    if mo_indices is not None:
        print(f"\nSpecific MO indices: {mo_indices} ({len(mo_indices)} MOs)")

    if is_unrestricted:
        spins_to_run = _orca_select_spin_channel()
        # Rooted energies are applied per spin, each against its own LUMO.
        e_alpha = _orca_hnao_apply_rooted_approach(e_alpha, nocc_alpha, orb_range[1], cwd)
        e_beta  = _orca_hnao_apply_rooted_approach(e_beta,  nocc_beta,  orb_range[1], cwd)
        ef_alpha, ef_beta = _orca_configure_fermi_unrestricted(
            e_alpha[nocc_alpha - 1], e_alpha[nocc_alpha],
            e_beta[nocc_beta - 1],   e_beta[nocc_beta])
        spin_config = {
            'alpha': (nao_by_spin['alpha'], e_alpha, ef_alpha),
            'beta':  (nao_by_spin['beta'],  e_beta,  ef_beta),
        }
    else:
        spins_to_run = [None]
        e_alpha = _orca_hnao_apply_rooted_approach(e_alpha, lumo_idx, orb_range[1], cwd)
        # E_F uses rooted LUMO (ε_HOMO + ω_1) after rooted energies are applied
        ef = configure_fermi_energy(e_alpha[homo_idx], e_alpha[lumo_idx])
        spin_config = {None: (nao_by_spin['alpha'], e_alpha, ef)}

    threshold = get_threshold()

    # ── Compute G_rs and write output for each spin channel and plane ─────────
    for current_spin in spins_to_run:
        coefficients, energies, ef = spin_config[current_spin]

        for current_plane in planes_to_run:
            orbital_types = _orbital_types_for_plane(current_plane, orbital_family)
            _apt = (current_plane == 'SHELL_SUM')

            _spin_note = f", {current_spin} spin" if current_spin else ""
            print(f"\nComputing G_rs ({current_plane}{_spin_note}) for all atom pairs "
                  f"(threshold {threshold})...")
            results = []
            for i, atom1 in enumerate(atoms):
                for j, atom2 in enumerate(atoms):
                    if i >= j:
                        continue

                    if decompose:
                        channels = {}
                        for ch in active_channels:
                            ch_types = PLANE_ORBITAL_MAP[current_plane][ch]
                            ch_grs = compute_greens_function_multi_orbital(
                                atom1.number, atom2.number, coefficients, ef,
                                list(energies), orb_range, ch_types,
                                abs_per_type=_apt, mo_indices=mo_indices)
                            if ch_grs is not None:
                                channels[ch] = ch_grs
                        g_rs = sum(channels.values()) if channels else None
                    else:
                        g_rs = compute_greens_function_multi_orbital(
                            atom1.number, atom2.number, coefficients, ef,
                            list(energies), orb_range, orbital_types,
                            abs_per_type=_apt, mo_indices=mo_indices)
                        channels = {}

                    if g_rs is not None and abs(g_rs) >= threshold:
                        distance = atom1.distance_to(atom2, current_plane)
                        results.append((atom1.number, atom2.number, g_rs, distance, channels))

            results.sort(key=lambda x: abs(x[2]), reverse=True)
            print(f"✓ Found {len(results)} pairs with |G_rs| >= {threshold}")

            if decompose and results:
                print(f"  Channel decomposition (top 10):")
                for a1, a2, g, dist, chs in results[:10]:
                    parts = [f"{ch}={chs[ch]:+.4f}" for ch in active_channels if ch in chs]
                    print(f"    {a1:3d}-{a2:3d}: G_rs={g:+.6f}  [{' '.join(parts)}]")

            stem = molden_path.name
            if stem.endswith('.molden.input'):
                stem = stem[:-len('.molden.input')]
            for loc_suffix in ('_boys', '_ibo', '_pm', '_nbo7'):
                if stem.endswith(loc_suffix):
                    stem = stem[:-len(loc_suffix)]
                    break
            mol = stem

            _suffix = f"_{current_spin}" if current_spin else ""
            out_file = cwd / f"{mol}_orca_HermesNAO_{current_plane}{_suffix}.txt"
            try:
                with open(out_file, 'w') as f:
                    for a1, a2, g, dist, *_ in results:
                        f.write(f"{a1:3d} {a2:3d} {g:15.6f} {dist:15.6f}\n")
                print(f"✓ Results written to {out_file.name}")
            except IOError as e:
                print(f"ERROR writing output: {e}")


def main():
    """Main program flow."""
    print_welcome()

    # ── Method selection ───────────────────────────────────────────────────────
    print("Select coefficient source:")
    print("  1. NBO / LMO / PM Molden  (from ORCA .out file)")
    print("  2. HERMES NAO             (from canonical .molden.input file)")
    method_choice = input("Method [1]: ").strip() or "1"

    if method_choice == "2":
        _run_orca_hermes_nao_branch()
        return

    # ── NBO / LMO / PM path (method 1) ────────────────────────────────────────
    # Select input files
    try:
        out_file, inp_file = select_input_files()
        if out_file is None or inp_file is None:
            print("\nCannot proceed without required files. Exiting.")
            return
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user.")
        return
    except Exception as e:
        print(f"ERROR selecting input files: {e}")
        return
    
    # Parse ORCA output
    print("\nParsing ORCA output files...")
    parser = ORCAParser(str(out_file), str(inp_file))
    
    try:
        parser.parse_geometry()
        parser.parse_input_settings()
        parser.parse_orbital_energies()
        parser.parse_td_info()
        
        # Try to parse localized orbital (LMO) coefficients if localization was performed
        if parser.localization_method:
            print(f"\nAttempting to parse {parser.localization_method} localized orbital data...")
            lmo_success = parser.parse_localized_orbital_coefficients()
            if lmo_success:
                print(f"✓ LMO data successfully extracted")
            else:
                print(f"⚠️  Could not extract LMO data (file may need to be regenerated with PrintMOs)")
    except Exception as e:
        print(f"ERROR parsing files: {e}")
        return
    
    print(f"✓ Found {len(parser.atoms)} atoms")
    print(f"✓ Found {parser.get_num_orbitals()} molecular orbitals")
    
    if parser.is_unrestricted:
        print(f"✓ Unrestricted calculation detected")
    if parser.is_td_calculation:
        print(f"✓ TD-DFT calculation detected (nstates={parser.td_nstates})")
    if parser.localization_method:
        print(f"✓ Orbital localization method: {parser.localization_method}")

    # Supplement GS+NBO output with TD excitation energies from a companion *_TD.out.
    # ORCA does not write NBO text output when %tddft is also requested, so the NBO
    # coefficients must come from a separate GS+NBO run.  If the current file is a GS
    # output (no TD detected) but a *_TD.out file exists in the same directory,
    # load excitation energies + td_max_virtual from it so the rooted approach works.
    if not parser.is_td_calculation:
        td_candidates = [f for f in sorted(out_file.parent.glob("*_TD.out"))
                         if "GF" not in f.name]
        if td_candidates:
            td_companion = td_candidates[0]
            print(f"\n📎 Found companion TD file: {td_companion.name}")
            try:
                td_inp_list = sorted(out_file.parent.glob("*_TD.inp"))
                td_inp_file = td_inp_list[0] if td_inp_list else td_companion
                td_parser = ORCAParser(str(td_companion), str(td_inp_file))
                td_parser.parse_geometry()
                td_parser.parse_input_settings()
                td_parser.parse_orbital_energies()
                td_parser.parse_td_info()
                if td_parser.is_td_calculation and td_parser.td_excitation_energies:
                    parser.is_td_calculation      = True
                    parser.td_nstates             = td_parser.td_nstates
                    parser.td_excitation_energies = td_parser.td_excitation_energies
                    parser.td_max_virtual_orbital = td_parser.td_max_virtual_orbital
                    print(f"   ✓ Loaded {len(td_parser.td_excitation_energies)} excitation energies "
                          f"from {td_companion.name}")
                    if td_parser.td_max_virtual_orbital is not None:
                        print(f"   ✓ td_max_virtual = {td_parser.td_max_virtual_orbital}")
            except Exception as e:
                print(f"   ⚠️  Could not load TD info from {td_companion.name}: {e}")
    
    # Try to extract coefficients (NBO, LMO, and/or PM Molden)
    has_nbo = False
    has_lmo = parser.has_lmo_data
    has_pm  = False
    nbo_coefficients = None
    pm_coefficients  = None
    pm_orbital_energies: List[float] = []
    pm_molden_file: Optional[Path] = None
    can_molden_file: Optional[Path] = None
    lmo_fock_diagonal: Optional[List[float]] = None
    coefficients = None
    orbital_energies_to_use = parser.orbital_energies

    # Try to extract NBO coefficients
    print("\nExtracting NBO/NAO coefficients...")
    try:
        nbo_coefficients = extract_nao_coefficients_orca(str(out_file), parser.get_num_orbitals(),
                                                         is_unrestricted=parser.is_unrestricted)
        if nbo_coefficients and (not isinstance(nbo_coefficients, dict) or any(nbo_coefficients.values())):
            has_nbo = True
            if parser.is_unrestricted:
                print(f"✓ Extracted alpha coefficients for {len(nbo_coefficients.get('alpha', {}))} atoms")
                print(f"✓ Extracted beta coefficients for {len(nbo_coefficients.get('beta', {}))} atoms")
            else:
                print(f"✓ Extracted NAO/NBO coefficients for {len(nbo_coefficients)} atoms")
        else:
            print(f"⚠️  No NBO coefficients found in ORCA output")
    except Exception as e:
        print(f"  NBO extraction failed: {e}")

    # Try to find a PM Molden file (.molden.input) in the same directory
    molden_candidates = sorted(out_file.parent.glob("*.molden.input"))
    if molden_candidates:
        if len(molden_candidates) == 1:
            pm_molden_file = molden_candidates[0]
            print(f"✓ Found Molden file for PM coefficients: {pm_molden_file.name}")
        else:
            print(f"\n  Multiple .molden.input files found:")
            for idx, f in enumerate(molden_candidates, 1):
                print(f"    {idx}) {f.name}")
            try:
                pick = input("  Pre-select Molden file (number, or Enter to decide later): ").strip()
                if pick:
                    pm_molden_file = molden_candidates[int(pick) - 1]
            except (ValueError, IndexError):
                pass

        # Read PM coefficients now so the option can be offered to the user
        if pm_molden_file is not None:
            try:
                pm_coefficients, pm_orbital_energies = extract_pm_coefficients_molden(
                    str(pm_molden_file))
                has_pm = True
            except Exception as e:
                print(f"⚠️  Could not read Molden file: {e}")
                pm_molden_file = None

        # If PM Molden loaded successfully, look for a canonical Molden to compute
        # LMO diagonal Fock elements (mirrors the Turbomole approach)
        if has_pm and pm_molden_file is not None:
            other_moldens = [f for f in molden_candidates if f != pm_molden_file]
            if len(other_moldens) == 1:
                can_molden_file = other_moldens[0]
                print(f"✓ Found canonical Molden: {can_molden_file.name}")
            elif len(other_moldens) > 1:
                print(f"\n  Multiple canonical Molden candidates found:")
                for idx, f in enumerate(other_moldens, 1):
                    print(f"    {idx}) {f.name}")
                try:
                    pick = input("  Select canonical Molden for LMO Fock diagonal "
                                 "(number, or Enter to skip): ").strip()
                    if pick:
                        can_molden_file = other_moldens[int(pick) - 1]
                except (ValueError, IndexError):
                    pass

            if can_molden_file is not None:
                ans = input(
                    f"\nCompute LMO diagonal Fock energies from {can_molden_file.name}?\n"
                    f"  (mirrors Turbomole approach; uses S≈I approximation)\n"
                    f"  [y/n, default n]: "
                ).strip().lower()
                if ans == 'y':
                    try:
                        lmo_fock_diagonal = compute_lmo_fock_diagonal(
                            str(can_molden_file), str(pm_molden_file),
                            n_occ=parser.homo_idx + 1)
                        print(f"  ✓ Computed {len(lmo_fock_diagonal)} LMO Fock diagonal values")
                        print(f"    Range: {min(lmo_fock_diagonal):.4f} to "
                              f"{max(lmo_fock_diagonal):.4f} H")
                    except Exception as e:
                        print(f"  ⚠️  LMO Fock diagonal computation failed: {e}")
                        lmo_fock_diagonal = None
    else:
        if parser.localization_method in ('PM', 'FB', 'IBO'):
            suffix = {'PM': 'pm', 'FB': 'boys', 'IBO': 'ibo'}.get(parser.localization_method, 'loc')
            print(f"  No .molden.input found for {parser.localization_method} Molden option.")
            print(f"  To enable it, convert the .loc file:")
            print(f"    cp <name>.loc <name>_{suffix}_loc.gbw")
            print(f"    orca_2mkl <name>_{suffix}_loc -molden   (use ORCA 6.x)")

    # Let user choose coefficient source
    if has_nbo or has_lmo or has_pm:
        coeff_source = select_coefficient_source(has_nbo, has_lmo, has_pm)

        if coeff_source == 'pm':
            print("\nUsing Pipek-Mezey Molden coefficients for Green's function calculation")
            coefficients = pm_coefficients
            if lmo_fock_diagonal is not None:
                # Extend with canonical eigenvalues for virtual orbitals.
                # PM localization does not rotate virtuals, so their Fock diagonal
                # element equals the canonical eigenvalue. Appending here ensures
                # virtual MOs (e.g. LUMO+1 ... LUMO+N in TD runs) are not silently
                # skipped by the k < len(orbital_energies) guard in compute_grs.
                n_occ = len(lmo_fock_diagonal)
                orbital_energies_to_use = lmo_fock_diagonal + list(pm_orbital_energies[n_occ:])
                print("  Using LMO diagonal Fock energies (S≈I approximation, "
                      "mirrors Turbomole) + canonical eigenvalues for virtual MOs")
            else:
                orbital_energies_to_use = pm_orbital_energies
                print("  Using canonical SCF eigenvalues (copied by orca_2mkl)")
        elif coeff_source == 'lmo':
            print("\nUsing LMO coefficients for Green's function calculation")
            coefficients = parser.lmo_coefficients
            orbital_energies_to_use = parser.lmo_orbital_energies
        elif coeff_source == 'nbo':
            print("\nUsing NAO/NBO coefficients for Green's function calculation")
            coefficients = nbo_coefficients
            orbital_energies_to_use = parser.orbital_energies
    else:
        print(f"\n⚠️  WARNING: No coefficients available from any source")
        print(f"   Cannot compute Green's function values without coefficients")
        return
    
    if not coefficients or (isinstance(coefficients, dict) and not any(coefficients.values())):
        print(f"\n⚠️  WARNING: No coefficients selected or available")
        return
    
    # Interactive configuration
    plane = select_plane()
    
    # Handle "ALL" planes option
    if plane == 'ALL':
        planes_to_run = ['XY', 'YZ', 'XZ']
    else:
        planes_to_run = [plane]
    
    orbital_family = select_orbital_family()
    decompose_hnao = len(orbital_family) > 1
    active_channels_hnao = [ch for ch in 'spd' if ch in orbital_family]

    # Rooted TD-DFT approach: offer state-specific orbital energies when TD calculation
    root_files = None
    use_rooted_approach = False
    if parser.is_td_calculation and parser.td_max_virtual_orbital is not None:
        root_files = select_root_files_orca(
            parser.td_max_virtual_orbital, parser.lumo_idx, out_file.parent
        )
        if root_files is not None:
            use_rooted_approach = True
            n_found = sum(1 for f in root_files if f is not None)
            print(f"+ Using rooted TD-DFT approach with {n_found} Root files")

            print("\nBuilding composite orbital energies from Root files...")
            orbital_energies_rooted = build_rooted_orbital_energies_orca(parser, root_files)
            parser.orbital_energies = orbital_energies_rooted
            # Update the active energy list with rooted virtual energies.
            if coeff_source == 'nbo':
                orbital_energies_to_use = orbital_energies_rooted
            elif lmo_fock_diagonal is not None:
                # LOC: keep LMO Fock diagonal for occupied; replace virtuals with rooted
                # energies (ε_HOMO + ω_i). Mirrors how Turbomole LOC handles rooted virtuals.
                n_occ = len(lmo_fock_diagonal)
                orbital_energies_to_use = lmo_fock_diagonal + list(orbital_energies_rooted[n_occ:])
                print(f"+ LOC orbital energies: {n_occ} LMO Fock + rooted virtuals")
            else:
                orbital_energies_to_use = orbital_energies_rooted
            print(f"+ Composite orbital energies built")

    if lmo_fock_diagonal is not None:
        if parser.is_td_calculation:
            # For TD LOC: use canonical HOMO and rooted LUMO (ε_HOMO + ω_1) for E_F.
            # When rooted, parser.orbital_energies[lumo_idx] = ε_HOMO + ω_1 (already updated).
            # When non-rooted, parser.orbital_energies[lumo_idx] = KS LUMO.
            # This mirrors Turbomole LOC which computes E_F after applying rooted energies.
            homo_energy, lumo_energy = parser.get_homo_lumo_energies()
            print("  E_F: using canonical HOMO + rooted LUMO (LOC TD mode, mirrors Turbomole)")
        else:
            # For GS: use canonical HOMO + canonical LUMO for E_F.
            # Mirrors Turbomole LOC GS (compute_greens_function_turbomole.py uses
            # canonical_homo_energy for E_F even when LMO coefficients are active).
            # LMO Fock diagonal HOMO is program-dependent and can differ significantly
            # between ORCA and Turbomole for low-symmetry molecules (e.g. C1), leading
            # to systematic E_F mismatches. Canonical eigenvalues are unambiguous.
            homo_energy, lumo_energy = parser.get_homo_lumo_energies()
            print("  E_F: using canonical HOMO (LOC GS mode, mirrors Turbomole)")
    else:
        homo_energy, lumo_energy = parser.get_homo_lumo_energies()
    ef = configure_fermi_energy(homo_energy, lumo_energy)
    
    orb_range, mo_indices = select_orbital_range(parser.get_num_orbitals(), parser.homo_idx, parser.lumo_idx,
                                    is_td=parser.is_td_calculation, td_nstates=parser.td_nstates,
                                    td_max_virtual=parser.td_max_virtual_orbital)
    if mo_indices is not None:
        print(f"\nSpecific MO indices: {mo_indices} ({len(mo_indices)} MOs)")

    output_mode = select_output_mode()
    
    # Process each plane
    for current_plane in planes_to_run:
        # Determine which orbitals to use
        orbital_types = _orbital_types_for_plane(current_plane, orbital_family)
        
        print(f"\n{'='*70}")
        print(f"PROCESSING PLANE: {current_plane}")
        print(f"{'='*70}")
        print(f"Using orbitals: {', '.join(orbital_types)}")
        
        display_summary(current_plane, ef, parser.get_num_orbitals(), orb_range,
                       orbital_family=orbital_family, orbital_types=orbital_types,
                       mo_indices=mo_indices)

        if output_mode == 'threshold':
            threshold = get_threshold()
            _apt = (current_plane == 'SHELL_SUM')

            print(f"\nComputing G_rs values for all atom pairs...")
            results = []

            for i, atom1 in enumerate(parser.atoms):
                for j, atom2 in enumerate(parser.atoms):
                    if i >= j:
                        continue

                    if decompose_hnao:
                        channels = {}
                        for ch in active_channels_hnao:
                            ch_types = PLANE_ORBITAL_MAP[current_plane][ch]
                            ch_grs = compute_greens_function_multi_orbital(
                                atom1.number, atom2.number, coefficients, ef,
                                orbital_energies_to_use, orb_range, ch_types,
                                abs_per_type=_apt, mo_indices=mo_indices)
                            if ch_grs is not None:
                                channels[ch] = ch_grs
                        g_rs = sum(channels.values()) if channels else None
                    else:
                        g_rs = compute_greens_function_multi_orbital(
                            atom1.number, atom2.number, coefficients, ef,
                            orbital_energies_to_use, orb_range, orbital_types,
                            abs_per_type=_apt, mo_indices=mo_indices)
                        channels = {}

                    if g_rs is not None and abs(g_rs) >= threshold:
                        distance = atom1.distance_to(atom2, current_plane)
                        results.append((atom1.number, atom2.number, g_rs, distance, channels))

            results.sort(key=lambda x: abs(x[2]), reverse=True)

            write_output_files(current_plane, ef, parser.get_num_orbitals(), orb_range,
                              parser.homo_idx, parser.lumo_idx, results,
                              threshold, out_file, inp_file,
                              calc_mode='threshold', is_unrestricted=parser.is_unrestricted,
                              is_td=parser.is_td_calculation, td_nstates=parser.td_nstates,
                              td_max_virtual=parser.td_max_virtual_orbital,
                              mo_indices=mo_indices,
                              decompose=decompose_hnao, active_channels=active_channels_hnao)

            if results:
                print(f"\n{'='*70}")
                print(f"Atom pairs with |G_rs| >= {threshold:.4f} in {current_plane} plane:")
                print(f"{'='*70}")
                print(f"{'Atom1':<8} {'Atom2':<8} {'G_rs':<15} {'Distance (Å)':<15}")
                print("-" * 70)

                for atom1, atom2, g_rs, distance, chs in results[:20]:
                    line = f"{atom1:<8} {atom2:<8} {g_rs:>14.6f} {distance:>14.6f}"
                    if chs:
                        parts = [f"{ch}={chs[ch]:+.4f}" for ch in active_channels_hnao if ch in chs]
                        line += f"  [{' '.join(parts)}]"
                    print(line)

                if len(results) > 20:
                    print(f"... ({len(results) - 20} more pairs)")

                print(f"\nTotal: {len(results)} atom pairs found")
            else:
                print(f"\nNo atom pairs found with |G_rs| >= {threshold:.4f}")
        
        elif output_mode == 'specific':
            atom1_num, atom2_num = get_atom_pair(parser.atoms)
            atom1 = parser.atoms[atom1_num - 1]
            atom2 = parser.atoms[atom2_num - 1]
            
            distance = atom1.distance_to(atom2, current_plane)
            
            print(f"\nAtom pair analysis:")
            print(f"  Atom {atom1.number} ({atom1.element}): ({atom1.x:.4f}, {atom1.y:.4f}, {atom1.z:.4f})")
            print(f"  Atom {atom2.number} ({atom2.element}): ({atom2.x:.4f}, {atom2.y:.4f}, {atom2.z:.4f})")
            print(f"  Distance: {distance:.6f} Å")
            
            g_rs = compute_greens_function_multi_orbital(
                atom1.number, atom2.number, coefficients, ef,
                orbital_energies_to_use, orb_range, orbital_types,
                abs_per_type=(current_plane == 'SHELL_SUM'),
                mo_indices=mo_indices
            )

            if g_rs is not None:
                print(f"\n{'='*70}")
                print(f"GREEN'S FUNCTION VALUE")
                print(f"{'='*70}")
                print(f"  G_rs = {g_rs:.8f}")
                print(f"  |G_rs| = {abs(g_rs):.8f}")
            else:
                print(f"\n✗ Could not compute G_rs for this atom pair")
                print(f"  (coefficients may not be available)")
    
    print(f"\n{'='*70}")
    print("CALCULATION COMPLETE")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user. Exiting.")
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
