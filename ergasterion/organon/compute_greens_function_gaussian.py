#!/usr/bin/env python3
"""
Interactive Yoshizawa Route Analysis: Compute G_rs Green's Function Values
Parses Gaussian output (NAPHTALENE.LOG) and calculates electron transmission routes
between atom pairs using the Green's function formula.

G_rs = Σ_k (C_rk × C*_sk) / (E_F - ε_k)

Usage:
    python compute_greens_function.py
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
    'ALL': {
        's': ['s'],
        'p': ['pz'],
        'd': ['dxz', 'dyz', 'dz2']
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
    """Store atomic information from Gaussian output."""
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


class GaussianParser:
    """Parse Gaussian output files to extract orbital and structure data."""
    
    def __init__(self, log_file: str, gjf_file: str):
        self.log_file = log_file
        self.gjf_file = gjf_file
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
        # TD-DFT/CIS specific attributes
        self.is_td_calculation: bool = False
        self.td_method: Optional[str] = None  # 'TD-DFT' or 'CIS'
        self.td_nstates: Optional[int] = None
        self.td_max_virtual_orbital: Optional[int] = None
        self.td_root: Optional[int] = None  # Root number for state-specific calculations
        self.td_excitation_energies: List[float] = []  # ω_i in Hartree for each excited state
        self.element_map = {
            # Period 1
            '1': 'H',  '2': 'He',
            # Period 2
            '3': 'Li', '4': 'Be', '5': 'B',  '6': 'C',  '7': 'N',
            '8': 'O',  '9': 'F',  '10': 'Ne',
            # Period 3
            '11': 'Na', '12': 'Mg', '13': 'Al', '14': 'Si', '15': 'P',
            '16': 'S',  '17': 'Cl', '18': 'Ar',
            # Period 4
            '19': 'K',  '20': 'Ca',
            '21': 'Sc', '22': 'Ti', '23': 'V',  '24': 'Cr', '25': 'Mn',
            '26': 'Fe', '27': 'Co', '28': 'Ni', '29': 'Cu', '30': 'Zn',
            '31': 'Ga', '32': 'Ge', '33': 'As', '34': 'Se', '35': 'Br', '36': 'Kr',
            # Period 5
            '37': 'Rb', '38': 'Sr',
            '39': 'Y',  '40': 'Zr', '41': 'Nb', '42': 'Mo', '43': 'Tc',
            '44': 'Ru', '45': 'Rh', '46': 'Pd', '47': 'Ag', '48': 'Cd',
            '49': 'In', '50': 'Sn', '51': 'Sb', '52': 'Te', '53': 'I',  '54': 'Xe',
            # Period 6
            '55': 'Cs', '56': 'Ba',
            '57': 'La', '58': 'Ce', '59': 'Pr', '60': 'Nd', '61': 'Pm',
            '62': 'Sm', '63': 'Eu', '64': 'Gd', '65': 'Tb', '66': 'Dy',
            '67': 'Ho', '68': 'Er', '69': 'Tm', '70': 'Yb', '71': 'Lu',
            '72': 'Hf', '73': 'Ta', '74': 'W',  '75': 'Re', '76': 'Os',
            '77': 'Ir', '78': 'Pt', '79': 'Au', '80': 'Hg',
            '81': 'Tl', '82': 'Pb', '83': 'Bi',
        }
        
    def parse_geometry(self):
        """Extract atomic coordinates from LOG file."""
        with open(self.log_file, 'r') as f:
            content = f.read()
        
        # Find the last "Input orientation:" or "Standard orientation:" section.
        # Parse line-by-line: the coordinate table is bracketed by three dashes lines.
        lines = content.split('\n')
        orient_line = -1
        for i, line in enumerate(lines):
            if 'Input orientation:' in line or 'Standard orientation:' in line:
                orient_line = i

        if orient_line < 0:
            raise ValueError("Could not find atomic coordinates in LOG file")

        # The table structure is: dashes / header / dashes / data... / dashes
        # Count dashes lines: parse data between the 2nd and 3rd dashes after orient_line.
        self.atoms = []
        dashes_seen = 0
        for line in lines[orient_line + 1:]:
            stripped = line.strip()
            if stripped.startswith('---'):
                dashes_seen += 1
                if dashes_seen == 3:
                    break  # End of coordinate table
                continue
            if dashes_seen < 2:
                continue  # Skip header rows (before 2nd dashes)
            # Parse lines like: "      1          6           0       -5.403258    0.066091    0.000263"
            parts = line.split()
            if len(parts) >= 6:
                try:
                    atom_num = int(parts[0])
                    atomic_num = int(parts[1])
                    x, y, z = float(parts[3]), float(parts[4]), float(parts[5])
                    element = self.element_map.get(str(atomic_num), f'#{atomic_num}')
                    self.atoms.append(AtomData(atom_num, element, x, y, z))
                except (ValueError, IndexError):
                    continue
    
    def parse_orbital_energies(self):
        """Extract all orbital energies (occupied and virtual). Handles both restricted and unrestricted."""
        with open(self.log_file, 'r') as f:
            lines = f.readlines()
        
        # Check if unrestricted: look for Beta eigenvalue lines
        has_beta = any('Beta  occ. eigenvalues' in line for line in lines)
        self.is_unrestricted = has_beta
        
        if self.is_unrestricted:
            self._parse_unrestricted_energies(lines)
        else:
            self._parse_restricted_energies(lines)
    
    def _parse_restricted_energies(self, lines: List[str]):
        """Parse orbital energies for restricted (closed-shell) calculations."""
        self.orbital_energies = []
        occ_count = 0
        
        # Parse occupied orbitals
        for i, line in enumerate(lines):
            if 'Alpha  occ. eigenvalues' in line:
                j = i
                while j < len(lines) and 'Alpha  occ. eigenvalues' in lines[j]:
                    energies_str = lines[j].split('--')[1].strip()
                    energies = [float(e) for e in re.findall(r'-?\d+\.\d{5}', energies_str)]  # fixed-width F10.5: values <= -100 touch
                    self.orbital_energies.extend(energies)
                    occ_count += len(energies)
                    j += 1
                break
        
        # Parse virtual orbitals
        for i, line in enumerate(lines):
            if 'Alpha virt. eigenvalues' in line:
                j = i
                while j < len(lines) and 'Alpha virt. eigenvalues' in lines[j]:
                    energies_str = lines[j].split('--')[1].strip()
                    energies = [float(e) for e in re.findall(r'-?\d+\.\d{5}', energies_str)]  # fixed-width F10.5: values <= -100 touch
                    self.orbital_energies.extend(energies)
                    j += 1
                break
        
        if not self.orbital_energies:
            raise ValueError("Could not find orbital energies in LOG file")
        
        # Identify HOMO and LUMO indices
        self.homo_idx = occ_count - 1
        self.lumo_idx = occ_count
    
    def _parse_unrestricted_energies(self, lines: List[str]):
        """Parse orbital energies for unrestricted (open-shell) calculations."""
        self.alpha_orbital_energies = []
        self.beta_orbital_energies = []
        alpha_occ_count = 0
        beta_occ_count = 0
        
        # Parse alpha occupied orbitals
        for i, line in enumerate(lines):
            if 'Alpha  occ. eigenvalues' in line:
                j = i
                while j < len(lines) and 'Alpha  occ. eigenvalues' in lines[j]:
                    energies_str = lines[j].split('--')[1].strip()
                    energies = [float(e) for e in re.findall(r'-?\d+\.\d{5}', energies_str)]  # fixed-width F10.5: values <= -100 touch
                    self.alpha_orbital_energies.extend(energies)
                    alpha_occ_count += len(energies)
                    j += 1
                break
        
        # Parse alpha virtual orbitals
        for i, line in enumerate(lines):
            if 'Alpha virt. eigenvalues' in line:
                j = i
                while j < len(lines) and 'Alpha virt. eigenvalues' in lines[j]:
                    energies_str = lines[j].split('--')[1].strip()
                    energies = [float(e) for e in re.findall(r'-?\d+\.\d{5}', energies_str)]  # fixed-width F10.5: values <= -100 touch
                    self.alpha_orbital_energies.extend(energies)
                    j += 1
                break
        
        # Parse beta occupied orbitals
        for i, line in enumerate(lines):
            if 'Beta  occ. eigenvalues' in line:
                j = i
                while j < len(lines) and 'Beta  occ. eigenvalues' in lines[j]:
                    energies_str = lines[j].split('--')[1].strip()
                    energies = [float(e) for e in re.findall(r'-?\d+\.\d{5}', energies_str)]  # fixed-width F10.5: values <= -100 touch
                    self.beta_orbital_energies.extend(energies)
                    beta_occ_count += len(energies)
                    j += 1
                break
        
        # Parse beta virtual orbitals
        for i, line in enumerate(lines):
            if 'Beta virt. eigenvalues' in line:
                j = i
                while j < len(lines) and 'Beta virt. eigenvalues' in lines[j]:
                    energies_str = lines[j].split('--')[1].strip()
                    energies = [float(e) for e in re.findall(r'-?\d+\.\d{5}', energies_str)]  # fixed-width F10.5: values <= -100 touch
                    self.beta_orbital_energies.extend(energies)
                    j += 1
                break
        
        if not self.alpha_orbital_energies or not self.beta_orbital_energies:
            raise ValueError("Could not find both alpha and beta orbital energies in LOG file")
        
        # Identify HOMO and LUMO indices for both spins
        self.alpha_homo_idx = alpha_occ_count - 1
        self.alpha_lumo_idx = alpha_occ_count
        self.beta_homo_idx = beta_occ_count - 1
        self.beta_lumo_idx = beta_occ_count
        
        # For backward compatibility with restricted interface, set orbital_energies to alpha
        self.orbital_energies = self.alpha_orbital_energies
        self.homo_idx = self.alpha_homo_idx
        self.lumo_idx = self.alpha_lumo_idx
    
    def get_homo_lumo_energies(self) -> Tuple[float, float]:
        """Return HOMO and LUMO energies in Hartree."""
        if len(self.orbital_energies) < 2:
            raise ValueError("Not enough orbital energies found")
        
        # For a closed-shell system: HOMO is at index occ-1, LUMO at index occ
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
        """Detect and parse TD-DFT/CIS calculation information.
        
        Determines if this is a TD-DFT or CIS calculation, extracts nstates,
        and finds the maximum virtual orbital used in excited state transitions.
        """
        with open(self.log_file, 'r') as f:
            content = f.read()
        
        # Check route section for TD or CIS keywords
        # Pattern: # TD(nstates=10) or # CIS(NStates=20) or TD(root=1,nstates=10)
        route_match = re.search(r'#.*?(?:TD|CIS)\s*\(.*?[Nn][Ss]tates\s*=\s*(\d+)', content, re.IGNORECASE)
        
        if route_match:
            nstates = int(route_match.group(1))
            # Determine if TD-DFT or CIS based on which keyword was found
            if re.search(r'#.*?TD\s*\(', content, re.IGNORECASE):
                self.td_method = 'TD-DFT'
            elif re.search(r'#.*?CIS\s*\(', content, re.IGNORECASE):
                self.td_method = 'CIS'
            
            self.is_td_calculation = True
            self.td_nstates = nstates
            
            # Check for root=N in TD(root=N,...) for state-specific calculations
            root_match = re.search(r'#.*?TD\s*\(.*?root\s*=\s*(\d+)', content, re.IGNORECASE)
            if root_match:
                self.td_root = int(root_match.group(1))
            
            # Parse excited states to find maximum virtual orbital
            # Pattern: "33 -> 36" or "33A -> 36A" (unrestricted has A/B spin labels)
            excited_state_pattern = r'Excited State.*?:\s+.*?\n((\s+\d+\w?\s*->\s*\d+\w?.*?\n)+)'
            max_virtual = self.lumo_idx if self.lumo_idx is not None else 0
            
            for match in re.finditer(excited_state_pattern, content):
                transitions = match.group(1)
                # Extract orbital indices from transitions like "33 -> 36" or "33A -> 36A"
                # \w? matches optional spin label (A or B for unrestricted)
                orbital_matches = re.findall(r'(\d+)\w?\s*->\s*(\d+)\w?', transitions)
                for occ_orb, virt_orb in orbital_matches:
                    virt_idx = int(virt_orb) - 1  # Convert to 0-indexed
                    max_virtual = max(max_virtual, virt_idx)
            
            self.td_max_virtual_orbital = max_virtual

            # Parse per-state excitation energies in eV → Hartree
            # Pattern: "Excited State   1:      Singlet-A      4.2246 eV  ..."
            EV_TO_HA = 1.0 / 27.211396132
            exc_energies = []
            for em in re.finditer(
                    r'Excited State\s+\d+:.*?([\d.]+)\s+eV', content):
                exc_energies.append(float(em.group(1)) * EV_TO_HA)
            self.td_excitation_energies = exc_energies

        else:
            self.is_td_calculation = False
            self.td_method = None
            self.td_nstates = None
            self.td_max_virtual_orbital = None


def print_welcome():
    """Display welcome message."""
    print("\n" + "="*70)
    print("YOSHIZAWA ROUTE ANALYSIS: Green's Function Electron Transmission")
    print("="*70)
    print("\nThis program computes G_rs values for electron transmission pathways")
    print("between atom pairs using Yoshizawa's route analysis method.")
    print("\nFormula: G_rs = Σ_k (C_rk × C*_sk) / (E_F - ε_k)")
    print("\nTIP: For best organization, run this script in a molecule-specific")
    print("     directory containing only the calculation files for one system.")
    print("="*70 + "\n")


def select_input_files() -> Tuple[Path, Path]:
    """Interactive selection of Gaussian input files."""
    base_dir = Path(__file__).parent
    
    print("\nINPUT FILE SELECTION:")
    print(f"Current directory: {base_dir}")
    
    # Find all .LOG files
    log_files = sorted(base_dir.glob("*.LOG")) + sorted(base_dir.glob("*.log"))
    log_files = list(dict.fromkeys(log_files))  # Remove duplicates while preserving order
    
    # Find all Gaussian input files (.gjf for Mac/Windows, .com for Linux)
    input_files = (sorted(base_dir.glob("*.gjf")) + sorted(base_dir.glob("*.GJF")) +
                   sorted(base_dir.glob("*.com")) + sorted(base_dir.glob("*.COM")))
    input_files = list(dict.fromkeys(input_files))  # Remove duplicates while preserving order
    
    # Select LOG file
    if log_files:
        print("\nAvailable LOG files:")
        for i, f in enumerate(log_files, 1):
            print(f"  {i}) {f.name}")
        
        while True:
            choice = input("\nSelect LOG file (enter number or filename, or press Enter for first): ").strip()
            if not choice:
                log_file = log_files[0]
                break
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(log_files):
                    log_file = log_files[idx]
                    break
            except ValueError:
                # Try matching by filename
                for f in log_files:
                    if choice.lower() in f.name.lower():
                        log_file = f
                        break
                else:
                    print(f"✗ File not found: {choice}")
                    continue
                break
        print(f"✓ Selected LOG file: {log_file.name}")
    else:
        print("✗ No LOG files found in directory")
        return None, None
    
    # Select Gaussian input file (.gjf or .com)
    if input_files:
        print("\nAvailable Gaussian input files (.gjf, .com):")
        for i, f in enumerate(input_files, 1):
            print(f"  {i}) {f.name}")
        
        while True:
            choice = input("\nSelect input file (enter number or filename, or press Enter for first): ").strip()
            if not choice:
                input_file = input_files[0]
                break
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(input_files):
                    input_file = input_files[idx]
                    break
            except ValueError:
                # Try matching by filename
                for f in input_files:
                    if choice.lower() in f.name.lower():
                        input_file = f
                        break
                else:
                    print(f"✗ File not found: {choice}")
                    continue
                break
        print(f"✓ Selected input file: {input_file.name}")
    else:
        print(f"✗ No Gaussian input files (.gjf or .com) found in directory")
        return None, None
    
    return log_file, input_file


def select_root_files(td_max_virtual: int, lumo_idx: int, base_dir: Path) -> Optional[List[Path]]:
    """Interactive selection of Root files for state-specific TD-DFT approach.
    
    Args:
        td_max_virtual: Maximum virtual orbital index in TD window
        lumo_idx: LUMO orbital index
        base_dir: Directory to search for Root files
    
    Returns:
        List of Root file paths, or None if rooted approach not selected
    """
    n_roots_needed = td_max_virtual - lumo_idx + 1
    
    print(f"\n" + "="*70)
    print("ROOTED TD-DFT APPROACH")
    print("="*70)
    print(f"Virtual orbitals in TD window: LUMO to LUMO+{td_max_virtual - lumo_idx}")
    print(f"")
    print(f"⚠️  PLEASE PROVIDE Root files: Root1 through Root{n_roots_needed}")
    print(f"")
    print(f"State-specific optimization uses Root1...Root{n_roots_needed} calculations")
    print(f"Each Root file provides optimized energy/coefficients for one virtual orbital")
    print(f"For unrestricted: each Root file provides BOTH alpha and beta orbitals")
    print()
    print("REQUIRED FILE NAMING CONVENTION:")
    print(f"  Root1_<molecule>.log  → provides LUMO (orbital {lumo_idx})")
    print(f"  Root2_<molecule>.log  → provides LUMO+1 (orbital {lumo_idx + 1})")
    if n_roots_needed > 2:
        print(f"  Root3_<molecule>.log  → provides LUMO+2 (orbital {lumo_idx + 2})")
    if n_roots_needed > 3:
        print(f"  ...")
        print(f"  Root{n_roots_needed}_<molecule>.log  → provides LUMO+{n_roots_needed - 1}")
    print()
    print("⚠️  IMPORTANT: Run this script in a molecule-specific directory!")
    print("   Mixing Root files from different molecules/systems will give incorrect results.")
    print("   For unrestricted: Root files must also be unrestricted with same spin.")
    print("="*70)
    
    # Find available Root files BEFORE asking user (case-insensitive)
    root_files_found = [f for f in base_dir.glob("*.log") if f.name.lower().startswith('root')]
    root_files_found = sorted(root_files_found)
    
    if not root_files_found:
        print(f"\n✗ No Root*.log files found in directory")
        print("  Cannot use rooted approach without Root files.")
        print("  Falling back to standard TD-DFT approach")
        return None
    
    # Check which required Root files are available
    print(f"\nChecking for required Root files...")
    found_roots = []
    missing_roots = []
    
    for i in range(1, n_roots_needed + 1):
        # Case-insensitive search for Root{i}_*.log
        matches = [f for f in base_dir.glob("*.log") if f.name.lower().startswith(f'root{i}_')]
        if matches:
            found_roots.append((i, matches[0]))
        else:
            missing_roots.append(i)
    
    if found_roots:
        print(f"✓ Found {len(found_roots)}/{n_roots_needed} required Root files:")
        for i, f in found_roots:
            print(f"  Root{i}: {f.name}")
    
    if missing_roots:
        print(f"✗ Missing {len(missing_roots)}/{n_roots_needed} Root files:")
        for i in missing_roots:
            print(f"  Root{i}_<molecule>.log")
        print(f"  (Will fall back to standard TD-DFT for missing orbitals)")
    
    while True:
        choice = input(f"\nUse rooted TD-DFT approach? (y/n, default n): ").strip().lower()
        if not choice or choice == 'n':
            return None
        elif choice == 'y':
            break
        print("Please enter 'y' or 'n'.")
    
    # Build root file list (case-insensitive)
    root_files = []
    for i in range(1, n_roots_needed + 1):
        # Case-insensitive search for Root{i}_*.log
        matches = [f for f in base_dir.glob("*.log") if f.name.lower().startswith(f'root{i}_')]
        
        if matches:
            root_file = matches[0]
            root_files.append(root_file)
        else:
            # Will use base TD file for this orbital
            root_files.append(None)
    
    # Check if at least some Root files were found
    if all(f is None for f in root_files):
        print("\n⚠️  No Root files could be loaded")
        print("Falling back to standard TD-DFT approach")
        return None
    
    return root_files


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
        # Empty input defaults to XY, matching every other plane menu in HERMES
        # (orca/turbomole select_plane, _hnao_select_plane). Without this the
        # documented batch stdin recipes silently desynchronise and a blank
        # answer could be swallowed until a later token was read as the plane.
        choice = input("\nEnter choice (1-5, default 1): ").strip()
        if not choice:
            choice = '1'
        if choice in ['1', '2', '3', '4', '5']:
            selected = ['XY', 'YZ', 'XZ', 'ALL', 'SHELL_SUM'][int(choice) - 1]
            if selected == 'SHELL_SUM':
                print(SHELL_SUM_WARNING)
            return selected
        print("Invalid choice. Please enter 1, 2, 3, 4, or 5.")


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


def _select_custom_orbital_family() -> str:
    """Let user type any combination of s, p, d."""
    while True:
        raw = input("  Enter orbital families (space-separated, e.g. 's p' or 's d'): ").strip().lower()
        tokens = raw.replace(',', ' ').split()
        valid = [t for t in tokens if t in ('s', 'p', 'd')]
        if valid:
            return ''.join(sorted(set(valid), key='spd'.index))
        print("  No valid families found. Use any combination of: s p d")


def select_d_orbital() -> str:
    """Interactive d-orbital type selection."""
    print("\nSELECT d-ORBITAL TYPE:")
    print("  1) dxy")
    print("  2) dxz")
    print("  3) dyz")
    print("  4) dx²-y² (dx2y2)")
    print("  5) dz²")
    
    while True:
        choice = input("\nEnter choice (1-5): ").strip()
        if choice in ['1', '2', '3', '4', '5']:
            return ['dxy', 'dxz', 'dyz', 'dx2y2', 'dz2'][int(choice) - 1]
        print("Invalid choice. Please enter 1, 2, 3, 4, or 5.")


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
                         is_td: bool = False, td_method: Optional[str] = None,
                         td_nstates: Optional[int] = None,
                         td_max_virtual: Optional[int] = None) -> Tuple[Tuple[int, int], Optional[List[int]]]:
    """Interactive selection of orbitals to include in sum.

    For TD-DFT/CIS calculations, warns user about TD window limitations.

    Returns:
        Tuple of ((start, end), mo_indices) where mo_indices is None for
        contiguous ranges, or a list of specific 0-based MO indices.
    """
    print(f"\nORBITAL SELECTION:")
    print(f"  Total number of molecular orbitals: {num_orbitals}")
    print(f"  Orbital indices: 0 to {num_orbitals - 1}")
    print(f"  HOMO index: {homo_idx}")
    print(f"  LUMO index: {lumo_idx}")

    # TD-DFT/CIS warning
    if is_td and td_max_virtual is not None:
        print(f"\n  ⚠️  {td_method} CALCULATION DETECTED (nstates={td_nstates})")
        print(f"  Highest virtual orbital involved in excited state transitions: {td_max_virtual} (LUMO+{td_max_virtual - lumo_idx})")
        print(f"  Virtual orbitals beyond index {td_max_virtual} were NOT included in the")
        print(f"  excited state calculation and should NOT be used for G_rs evaluation.")
        print(f"  Maximum recommended end orbital: {td_max_virtual}")

    print(f"\n  Common ranges:")
    print(f"    HOMO-LUMO only: {homo_idx} to {lumo_idx}")
    if is_td and td_max_virtual is not None:
        print(f"    Within TD window: 0 to {td_max_virtual}")
    else:
        print(f"    LUMO+3: 0 to {min(lumo_idx + 3, num_orbitals - 1)}")
    print(f"    All orbitals: 0 to {num_orbitals - 1}")
    print(f"\n  Or enter specific MO indices (comma-separated, e.g. HOMO-2,HOMO,LUMO+1): ")

    while True:
        try:
            first_input = input(f"Start orbital (0-{num_orbitals-1}) or specific MO indices: ").strip()

            # Check if user entered comma-separated specific indices
            if ',' in first_input or first_input.startswith('HOMO') or first_input.startswith('LUMO'):
                indices = parse_mo_indices(first_input, homo_idx, lumo_idx, num_orbitals)
                if indices:
                    print(f"✓ Using specific MO indices: {indices} ({len(indices)} MOs)")
                    return (min(indices), max(indices)), indices
                else:
                    print("No valid indices parsed. Try again.")
                    continue

            start = int(first_input)
            end_str = input(f"End orbital (0-{num_orbitals-1}, or ALL): ").strip()
            end = num_orbitals - 1 if end_str.upper() == "ALL" else int(end_str)

            if 0 <= start <= end < num_orbitals:
                # Check TD window constraint
                if is_td and td_max_virtual is not None and end > td_max_virtual:
                    print(f"\n⚠️  WARNING: Selected range extends beyond TD window (max: {td_max_virtual})!")
                    print(f"Virtual orbitals beyond index {td_max_virtual} were not included in")
                    print(f"the {td_method} calculation and may give unreliable results.")
                    confirm = input("Continue anyway? (y/n): ").strip().lower()
                    if confirm != 'y':
                        continue

                print(f"✓ Using orbitals {start} to {end} (inclusive), total: {end - start + 1}")
                return (start, end), None
            else:
                print(f"Invalid range. Please ensure 0 <= start <= end < {num_orbitals}")
        except ValueError:
            print("Invalid input. Please enter integers or comma-separated MO indices.")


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
                return atom1.number - 1, atom2.number - 1  # Return 0-indexed
            else:
                print(f"Invalid selection. Please enter numbers between 1 and {len(atoms)}.")
        except ValueError:
            print("Invalid input. Please enter integers.")


def compute_greens_function_per_spin(
    atom1: int, atom2: int, coefficients_spin: Dict[int, Dict[str, List[float]]],
    ef: float, orbital_energies_spin: List[float], orbital_indices: Tuple[int, int],
    orbital_type: str, mo_indices: Optional[List[int]] = None
) -> Optional[float]:
    """
    Compute Green's function value for a pair of atoms for one spin channel.

    Uses the formula: G_rs = Σ_k (C_rk × C*_sk) / (E_F - ε_k)

    Args:
        atom1, atom2: Atom numbers (1-indexed)
        coefficients_spin: Dict of NAO coefficients for one spin
        ef: Fermi energy for this spin
        orbital_energies_spin: List of orbital energies for this spin
        orbital_indices: Tuple of (start, end) orbital indices to include
        orbital_type: 'px', 'py', or 'pz'
        mo_indices: Optional list of specific MO indices (overrides orbital_indices range)

    Returns:
        G_rs value (float) or None if coefficients not available
    """
    if atom1 not in coefficients_spin or atom2 not in coefficients_spin:
        return None
    if orbital_type not in coefficients_spin[atom1] or orbital_type not in coefficients_spin[atom2]:
        return None

    c1_list = coefficients_spin[atom1][orbital_type]
    c2_list = coefficients_spin[atom2][orbital_type]

    if not c1_list or not c2_list:
        return None

    iter_indices = mo_indices if mo_indices is not None else range(orbital_indices[0], orbital_indices[1] + 1)
    g_rs = 0.0

    for k in iter_indices:
        if k >= len(c1_list) or k >= len(c2_list) or k >= len(orbital_energies_spin):
            continue
        c_r = c1_list[k]
        c_s = c2_list[k]
        numerator = c_r * c_s  # For real coefficients, conjugate equals itself
        denominator = ef - orbital_energies_spin[k]

        if abs(denominator) > 1e-10:  # Avoid division by zero
            g_rs += numerator / denominator

    return g_rs


def compute_greens_function(
    atom1: int, atom2: int, coefficients: Dict[int, Dict[str, List[complex]]],
    ef: float, orbital_energies: List[float], orbital_indices: Tuple[int, int],
    orbital_type: str, spin_channel: str = 'alpha+beta',
    mo_indices: Optional[List[int]] = None
) -> Optional[complex]:
    """
    Compute Green's function value for a pair of atoms.

    Uses the formula: G_rs = Σ_k (C_rk × C*_sk) / (E_F - ε_k)
    where C* denotes complex conjugate of the second coefficient.

    For unrestricted: handles 'alpha', 'beta', or 'alpha+beta' contributions.

    Args:
        atom1, atom2: Atom numbers (1-indexed)
        coefficients: Dict of NAO coefficients extracted from LOG
        ef: Fermi energy (tuple for unrestricted if per-spin, otherwise single value)
        orbital_energies: List of all orbital energies (or tuple for unrestricted)
        orbital_indices: Tuple of (start, end) orbital indices to include
        orbital_type: 'px', 'py', or 'pz'
        spin_channel: 'alpha', 'beta', or 'alpha+beta' for unrestricted
        mo_indices: Optional list of specific MO indices (overrides orbital_indices range)

    Returns:
        G_rs value (complex) or None if coefficients not available
    """
    if atom1 not in coefficients or atom2 not in coefficients:
        return None
    if orbital_type not in coefficients[atom1] or orbital_type not in coefficients[atom2]:
        return None

    c1_list = coefficients[atom1][orbital_type]
    c2_list = coefficients[atom2][orbital_type]

    if not c1_list or not c2_list:
        return None

    iter_indices = mo_indices if mo_indices is not None else range(orbital_indices[0], orbital_indices[1] + 1)
    g_rs = complex(0.0, 0.0)

    for k in iter_indices:
        if k >= len(c1_list) or k >= len(c2_list):
            continue
        c_r = c1_list[k]
        c_s = c2_list[k]
        # Apply complex conjugate to SECOND coefficient (C_sk)
        numerator = complex(c_r) * complex(c_s).conjugate()
        denominator = ef - orbital_energies[k]

        if abs(denominator) > 1e-10:  # Avoid division by zero
            g_rs += numerator / denominator

    # Return real part if imaginary part is negligible (should be for real coefficients)
    return g_rs.real if abs(g_rs.imag) < 1e-10 else g_rs


def compute_greens_function_multi_orbital(
    atom1: int, atom2: int, coefficients: Dict[int, Dict[str, List[float]]],
    ef: float, orbital_energies: List[float], orbital_indices: Tuple[int, int],
    orbital_types: List[str], abs_per_type: bool = False,
    mo_indices: Optional[List[int]] = None
) -> Optional[float]:
    """
    Compute Green's function value summed over multiple orbital types.

    When abs_per_type=True (used for SHELL_SUM), each orbital type's G_rs is
    computed independently and its absolute value is added to the total.
    This ensures the result is invariant to NAO sign conventions.

    When abs_per_type=False (default, used for individual planes), all
    contributions are summed with sign preserved.

    Args:
        atom1, atom2: Atom numbers (1-indexed)
        coefficients: Dict of NAO coefficients
        ef: Fermi energy
        orbital_energies: List of all orbital energies
        orbital_indices: Tuple of (start, end) orbital indices
        orbital_types: List of orbital types to sum
        abs_per_type: If True, take |G_rs| per orbital type before summing
        mo_indices: Optional list of specific MO indices (overrides orbital_indices range)

    Returns:
        Total G_rs value (float) or None if no valid orbitals found
    """
    if atom1 not in coefficients or atom2 not in coefficients:
        return None

    total_g_rs = 0.0
    found_any_orbital = False

    for orbital_type in orbital_types:
        if orbital_type not in coefficients[atom1] or orbital_type not in coefficients[atom2]:
            continue

        c1_list = coefficients[atom1][orbital_type]
        c2_list = coefficients[atom2][orbital_type]

        if not c1_list or not c2_list:
            continue

        found_any_orbital = True
        iter_indices = mo_indices if mo_indices is not None else range(orbital_indices[0], orbital_indices[1] + 1)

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


def compute_greens_function_multi_orbital_per_spin(
    atom1: int, atom2: int, coefficients_spin: Dict[int, Dict[str, List[float]]],
    ef: float, orbital_energies_spin: List[float], orbital_indices: Tuple[int, int],
    orbital_types: List[str], abs_per_type: bool = False,
    mo_indices: Optional[List[int]] = None
) -> Optional[float]:
    """
    Compute Green's function for one spin channel, summed over multiple orbital types.

    When abs_per_type=True, each orbital type's G_rs absolute value is summed
    (sign-invariant, used for SHELL_SUM).

    Args:
        mo_indices: Optional list of specific MO indices (overrides orbital_indices range)
    """
    if atom1 not in coefficients_spin or atom2 not in coefficients_spin:
        return None

    total_g_rs = 0.0
    found_any_orbital = False

    for orbital_type in orbital_types:
        if orbital_type not in coefficients_spin[atom1] or orbital_type not in coefficients_spin[atom2]:
            continue

        c1_list = coefficients_spin[atom1][orbital_type]
        c2_list = coefficients_spin[atom2][orbital_type]

        if not c1_list or not c2_list:
            continue

        found_any_orbital = True
        iter_indices = mo_indices if mo_indices is not None else range(orbital_indices[0], orbital_indices[1] + 1)

        g_rs_this_type = 0.0
        for k in iter_indices:
            if k >= len(c1_list) or k >= len(c2_list) or k >= len(orbital_energies_spin):
                continue
            c_r = c1_list[k]
            c_s = c2_list[k]
            numerator = c_r * c_s
            denominator = ef - orbital_energies_spin[k]

            if abs(denominator) > 1e-10:
                g_rs_this_type += numerator / denominator

        total_g_rs += abs(g_rs_this_type) if abs_per_type else g_rs_this_type

    return total_g_rs if found_any_orbital else None


def extract_nao_coefficients(log_file: str, num_orbitals: int, is_unrestricted: bool = False):
    """
    Extract NBO NAOMO coefficients from Gaussian output.
    
    For restricted:
        Returns: {atom_number -> {orbital_type -> [coefficients for all MOs]}}
    
    For unrestricted:
        Returns: {"alpha": {atom_number -> {...}}, "beta": {atom_number -> {...}}}
    
    Where orbital_type is 'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2' (valence orbitals)
    """
    if is_unrestricted:
        return _extract_nao_coefficients_unrestricted(log_file, num_orbitals)
    else:
        return _extract_nao_coefficients_restricted(log_file, num_orbitals)


def _extract_nao_coefficients_restricted(log_file: str, num_orbitals: int) -> Dict[int, Dict[str, List[float]]]:
    """Extract NAO coefficients for restricted (closed-shell) calculations."""
    nao_list = []  # List of (nao_idx, atom_num, orbital_type) tuples
    coefficients: Dict[int, Dict[str, List[float]]] = {}
    
    with open(log_file, 'r') as f:
        content = f.read()
    
    # Find NAO population section
    nao_section_start = content.find('NATURAL POPULATIONS:  Natural atomic orbital')
    if nao_section_start == -1:
        raise ValueError(
            "Could not find NAO population section.\n"
            "\n"
            "NBO analysis output is missing from the Gaussian log file.\n"
            "\n"
            "To generate NBO NAOMO coefficients, add to your Gaussian input:\n"
            "  1. 'pop=nboread' in the route section\n"
            "  2. '$NBO NAOMO $END' after the geometry\n"
            "\n"
            "Example input file:\n"
            "  # b3pw91/def2svp TD(nstates=10) pop=nboread\n"
            "  \n"
            "  Title\n"
            "  \n"
            "  0 1\n"
            "  [geometry]\n"
            "  \n"
            "  $NBO NAOMO $END\n"
            "\n"
            "Then rerun the Gaussian calculation."
        )
    
    nao_listing_start = content.find('NAO  Atom  No  lang   Type(AO)', nao_section_start)
    if nao_listing_start == -1:
        # NBO7 uses single spaces: 'NAO Atom No lang   Type(AO)'
        nao_listing_start = content.find('NAO Atom No lang   Type(AO)', nao_section_start)
    if nao_listing_start == -1:
        raise ValueError("Could not find NAO listing")

    # Parse NAO list - build list of NAO entries
    nao_lines = content[nao_listing_start:].split('\n')

    for line_idx, line in enumerate(nao_lines[2:]):  # Skip header, process enough lines
        if not line.strip():
            continue
        if 'Summary of Natural' in line or 'Natural Population' in line:
            break  # End of NAO listing
        
        parts = line.split()
        if len(parts) < 6:  # Need: NAO Atom orbital_letter Type occupancy energy
            continue
        
        try:
            # Format:  NAO  AtomSymbol AtomNum  OrbitalLetter  Type(AO)  occupancy  energy
            # Example:    4    C    1  px     Val( 2p)  1.18304  -0.06204
            #             9    C    1  pz     Ryd( 3p)  0.00056   0.79545
            #            15   Fe    1  dxy    Val( 3d)  0.84919  -0.13623
            nao_idx = int(parts[0])  # Explicit NAO index from Gaussian
            # parts[1] is atom symbol (C, H, etc.) - skip it
            atom_num = int(parts[2])
            orbital_letter = parts[3]  # 'S', 'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2'
            nao_type = parts[4]  # e.g., 'Val(', 'Ryd(', 'Cor('
            
            # Process valence s, p, and d orbitals (not Rydberg)
            if orbital_letter in ['s', 'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2'] and 'Val' in nao_type:
                orbital_type = orbital_letter
                if atom_num not in coefficients:
                    coefficients[atom_num] = {}
                if orbital_type not in coefficients[atom_num]:
                    coefficients[atom_num][orbital_type] = []
                # Add to list (not map) to preserve all NAO entries
                nao_list.append((nao_idx, atom_num, orbital_type))
        except (ValueError, IndexError):
            continue
    
    # Initialize coefficient lists with zeros
    for atom_num in coefficients:
        for orbital_type in coefficients[atom_num]:
            coefficients[atom_num][orbital_type] = [0.0] * num_orbitals
    
    # Find and parse MO coefficients section
    mo_section_start = content.find('MOs in the NAO basis:')
    if mo_section_start == -1:
        raise ValueError("Could not find MO coefficient section")
    
    _parse_mo_coefficients_block(content[mo_section_start:], nao_list, coefficients, num_orbitals)
    
    return coefficients


def _extract_nao_coefficients_unrestricted(log_file: str, num_orbitals_alpha: int, num_orbitals_beta: Optional[int] = None):
    """Extract NAO coefficients for unrestricted (open-shell) calculations.
    
    Returns: {"alpha": {...}, "beta": {...}}
    """
    if num_orbitals_beta is None:
        num_orbitals_beta = num_orbitals_alpha
    
    with open(log_file, 'r') as f:
        content = f.read()
    
    # Find NAO population section (shared for alpha and beta)
    nao_section_start = content.find('NATURAL POPULATIONS:  Natural atomic orbital')
    if nao_section_start == -1:
        raise ValueError(
            "Could not find NAO population section.\n"
            "\n"
            "NBO analysis output is missing from the Gaussian log file.\n"
            "\n"
            "To generate NBO NAOMO coefficients, add to your Gaussian input:\n"
            "  1. 'pop=nboread' in the route section\n"
            "  2. '$NBO NAOMO $END' after the geometry\n"
            "\n"
            "Example input file (unrestricted):\n"
            "  # ub3lyp/def2svp TD(nstates=10) pop=nboread\n"
            "  \n"
            "  Title\n"
            "  \n"
            "  0 2\n"
            "  [geometry]\n"
            "  \n"
            "  $NBO NAOMO $END\n"
            "\n"
            "Then rerun the Gaussian calculation."
        )
    
    nao_listing_start = content.find('NAO  Atom  No  lang   Type(AO)', nao_section_start)
    if nao_listing_start == -1:
        # NBO7 uses single spaces: 'NAO Atom No lang   Type(AO)'
        nao_listing_start = content.find('NAO Atom No lang   Type(AO)', nao_section_start)
    if nao_listing_start == -1:
        raise ValueError("Could not find NAO listing")

    # Parse NAO list - build list of NAO entries (same for both spins)
    nao_lines = content[nao_listing_start:].split('\n')
    nao_list = []
    
    for line_idx, line in enumerate(nao_lines[2:]):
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
            orbital_letter = parts[3]
            nao_type = parts[4]
            
            # Process valence s, p, and d orbitals
            if orbital_letter in ['s', 'px', 'py', 'pz', 'dxy', 'dxz', 'dyz', 'dx2y2', 'dz2'] and 'Val' in nao_type:
                orbital_type = orbital_letter
                nao_list.append((nao_idx, atom_num, orbital_type))
        except (ValueError, IndexError):
            continue
    
    # Find all "MOs in the NAO basis:" sections (alpha first, then beta)
    mo_sections = []
    mo_start = 0
    while True:
        mo_pos = content.find('MOs in the NAO basis:', mo_start)
        if mo_pos == -1:
            break
        mo_sections.append(mo_pos)
        mo_start = mo_pos + 1
    
    if len(mo_sections) < 2:
        raise ValueError(f"Expected at least 2 'MOs in the NAO basis:' sections for unrestricted, found {len(mo_sections)}")
    
    # Parse alpha coefficients (first block)
    coefficients_alpha: Dict[int, Dict[str, List[float]]] = {}
    for nao_idx, atom_num, orbital_type in nao_list:
        if atom_num not in coefficients_alpha:
            coefficients_alpha[atom_num] = {}
        if orbital_type not in coefficients_alpha[atom_num]:
            coefficients_alpha[atom_num][orbital_type] = []
    
    for atom_num in coefficients_alpha:
        for orbital_type in coefficients_alpha[atom_num]:
            coefficients_alpha[atom_num][orbital_type] = [0.0] * num_orbitals_alpha
    
    alpha_content = content[mo_sections[0]:mo_sections[1]]
    _parse_mo_coefficients_block(alpha_content, nao_list, coefficients_alpha, num_orbitals_alpha)
    
    # Parse beta coefficients (second block)
    coefficients_beta: Dict[int, Dict[str, List[float]]] = {}
    for nao_idx, atom_num, orbital_type in nao_list:
        if atom_num not in coefficients_beta:
            coefficients_beta[atom_num] = {}
        if orbital_type not in coefficients_beta[atom_num]:
            coefficients_beta[atom_num][orbital_type] = []
    
    for atom_num in coefficients_beta:
        for orbital_type in coefficients_beta[atom_num]:
            coefficients_beta[atom_num][orbital_type] = [0.0] * num_orbitals_beta
    
    beta_content = content[mo_sections[1]:]
    _parse_mo_coefficients_block(beta_content, nao_list, coefficients_beta, num_orbitals_beta)
    
    return {"alpha": coefficients_alpha, "beta": coefficients_beta}


def _is_mo_block_header(line: str) -> bool:
    """True for a 'NAO  1  2  3 ...' column header of the MOs-in-NAO-basis matrix.

    Gaussian prints these indices in I4, so beyond MO 999 they overflow to '***'.
    A header is therefore recognised by shape (the token 'NAO' followed only by
    integers or asterisk runs) rather than by containing digits -- the latter test
    silently fails to see every block past MO 999.
    """
    parts = line.split()
    if len(parts) < 2 or parts[0] != 'NAO':
        return False
    return all(p.isdigit() or set(p) == {'*'} for p in parts[1:])


def _parse_mo_coefficients_block(mo_content: str, nao_list: List[Tuple[int, int, str]], 
                                  coefficients: Dict[int, Dict[str, List[float]]], num_orbitals: int):
    """Parse a single MO coefficient block (alpha or restricted).

    Both the NAO row index and the MO column index are printed in I4 and overflow
    to '***' past 999, so both are COUNTED here rather than read.  Where the printed
    value is still legible it is used as a consistency check.
    """
    mo_lines = mo_content.split('\n')
    
    col_offset = 0
    i = 0
    while i < len(mo_lines):
        line = mo_lines[i]
        
        # Look for header lines with MO indices
        if _is_mo_block_header(line):
            n_cols = len(line.split()) - 1
            # Columns are consecutive across blocks; count them.
            mo_indices = list(range(col_offset, col_offset + n_cols))
            printed = line.split()[1]
            if printed.isdigit() and int(printed) - 1 != col_offset:
                raise RuntimeError(
                    f"MO column index mismatch in 'MOs in the NAO basis' block: "
                    f"printed {printed}, counted {col_offset + 1}")
            col_offset += n_cols
            if mo_indices[0] >= num_orbitals:
                break
            
            row_counter = 0
            if mo_indices:
                i += 2  # Skip separator line
                
                # Read coefficient rows until next header or empty line
                while i < len(mo_lines):
                    row_line = mo_lines[i]
                    row_stripped = row_line.strip()
                    
                    # Stop conditions
                    if not row_stripped:  # Empty line
                        i += 1
                        break
                    if _is_mo_block_header(row_stripped):
                        break  # Next NAO header
                    
                    # Parse data row: "   8.  C 1 (pz)   0.0000  0.0000 ..."
                    # Format: NAO#. AtomSym AtomNum (OrbType) coeff1 coeff2 ...
                    parts = row_line.split()
                    if len(parts) < 4:  # Must have at least NAO#, sym, num, orb
                        i += 1
                        continue
                    
                    # Format varies: '8.  C 1 (pz) 0.0 ...' or '77. C11 (pz) 0.0 ...'
                    # Find the orbital descriptor '(pz)', '(px)', or '(py)'; coefficients start after it
                    coeff_start_idx = 0
                    for idx, part in enumerate(parts):
                        if ')' in part:  # End of orbital descriptor
                            coeff_start_idx = idx + 1
                            break
                    
                    if coeff_start_idx == 0 or len(parts) <= coeff_start_idx:
                        i += 1
                        continue
                    
                    # Rows are consecutive within the block; count them, because the
                    # printed index is '***.' once it passes 999.
                    row_counter += 1
                    nao_idx = row_counter
                    printed_row = parts[0].rstrip('.')
                    if printed_row.isdigit() and int(printed_row) != nao_idx:
                        raise RuntimeError(
                            f"NAO row index mismatch in 'MOs in the NAO basis' block: "
                            f"printed {printed_row}, counted {nao_idx}")
                    
                    try:
                        # Find all NAO entries with this index
                        matching_naos = [entry for entry in nao_list if entry[0] == nao_idx]
                        if not matching_naos:
                            i += 1
                            continue
                        
                        # Parse coefficient values for each matching NAO (e.g., Val and Ryd)
                        for col_idx, coeff_str in enumerate(parts[coeff_start_idx:]):
                            if col_idx >= len(mo_indices):
                                break
                            try:
                                coeff = float(coeff_str)
                                mo_idx = mo_indices[col_idx]
                                # Accumulate the contribution from all NAOs that map to the same (atom, orbital_type)
                                for _, atom_num, orbital_type in matching_naos:
                                    if mo_idx < len(coefficients[atom_num][orbital_type]):
                                        # Sum contributions: Val + Ryd into the same orbital_type series
                                        coefficients[atom_num][orbital_type][mo_idx] += coeff
                            except (ValueError, IndexError):
                                pass
                    
                    except (ValueError, IndexError, KeyError):
                        pass
                    
                    i += 1
        else:
            i += 1


def write_output_files(plane: str, ef, num_orbitals: int, orb_range: Tuple[int, int],
                        homo_idx: int, lumo_idx: int, results: List[Tuple[int, int, float, float]],
                        threshold: float, log_file: Path, gjf_file: Path,
                        calc_mode: str = 'threshold', atom1: Optional[int] = None, atom2: Optional[int] = None,
                        is_unrestricted: bool = False, spin_channel: str = 'alpha+beta',
                        is_td: bool = False, td_method: Optional[str] = None,
                        td_nstates: Optional[int] = None, td_max_virtual: Optional[int] = None,
                        use_rooted: bool = False, mo_indices: Optional[List[int]] = None,
                        decompose: bool = False, active_channels: Optional[List[str]] = None):
    """Write results to plane.txt and .out summary file."""

    mol_name = log_file.stem
    spin_suffix = ""
    if is_unrestricted and spin_channel in ['alpha', 'beta']:
        spin_suffix = f"_{spin_channel}"

    # .txt — backward-compatible 4-column format
    plane_output = log_file.parent / f"{mol_name}_{plane}{spin_suffix}.txt"
    try:
        with open(plane_output, 'w') as f:
            for a1, a2, g_rs, distance, *_ in results:
                f.write(f"{a1:3d} {a2:3d} {g_rs:15.6f} {distance:15.6f}\n")
        print(f"\n✓ Results written to {plane_output.name}")
    except IOError as e:
        print(f"\nWARNING: Could not write to {plane_output.name}: {e}")
    
    # Write summary .out file
    out_file = log_file.parent / f"{mol_name}_{plane}{spin_suffix}.out"
    try:
        with open(out_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write(f"YOSHIZAWA GREEN'S FUNCTION CALCULATION - {plane} PLANE\n")
            f.write("="*80 + "\n\n")
            
            f.write("CALCULATION PARAMETERS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Molecular system:       {mol_name}\n")
            f.write(f"LOG file:              {log_file.name}\n")
            f.write(f"GJF file:              {gjf_file.name}\n")
            f.write(f"Analysis plane:        {plane}\n")
            orbital_map = {'XY': 'pz', 'YZ': 'px', 'XZ': 'py'}
            f.write(f"Orbital type:          p_{orbital_map[plane]}\n")
            
            # Add spin channel information for unrestricted
            if is_unrestricted:
                f.write(f"Calculation type:      Unrestricted DFT\n")
                f.write(f"Spin channel:          {spin_channel}\n")
            else:
                f.write(f"Calculation type:      Restricted\n")
            
            # Add TD-DFT/CIS information
            if is_td and td_method and td_nstates:
                f.write(f"Excited state method:  {td_method} (nstates={td_nstates})\n")
                if use_rooted:
                    f.write(f"TD approach:           Rooted state-specific\n")
                    f.write(f"                       Virtual orbitals from Root1...RootN files\n")
                if td_max_virtual is not None:
                    f.write(f"Max virtual orbital:   {td_max_virtual} (highest used in transitions)\n")
                    f.write(f"                       Orbitals beyond this were not included in TD\n")
            f.write("\n")
            
            # Add calculation mode information
            if calc_mode == 'threshold':
                f.write(f"Calculation mode:      All atom pairs above threshold\n\n")
            elif calc_mode == 'specific':
                f.write(f"Calculation mode:      Specific atom pair\n")
                f.write(f"Selected atoms:        {atom1} - {atom2}\n\n")
            else:
                f.write(f"Calculation mode:      {calc_mode}\n\n")
            
            f.write("ORBITAL INFORMATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total molecular orbitals (MOs):  {num_orbitals}\n")
            f.write(f"HOMO index (0-indexed):          {homo_idx}\n")
            f.write(f"HOMO index (1-indexed):          {homo_idx + 1}\n")
            f.write(f"LUMO index (0-indexed):          {lumo_idx}\n")
            f.write(f"LUMO index (1-indexed):          {lumo_idx + 1}\n\n")
            
            if mo_indices is not None:
                f.write("SPECIFIC MO INDICES FOR CALCULATION\n")
                f.write("-" * 80 + "\n")
                f.write(f"MO indices (0-based):           {', '.join(str(i) for i in mo_indices)}\n")
                f.write(f"Total orbitals in sum:           {len(mo_indices)}\n\n")
            else:
                f.write("ORBITAL RANGE FOR CALCULATION\n")
                f.write("-" * 80 + "\n")
                f.write(f"Start orbital (0-indexed):       {orb_range[0]}\n")
                f.write(f"Start orbital (1-indexed):       {orb_range[0] + 1}\n")
                f.write(f"End orbital (0-indexed):         {orb_range[1]}\n")
                f.write(f"End orbital (1-indexed):         {orb_range[1] + 1}\n")
                f.write(f"Total orbitals in sum:           {orb_range[1] - orb_range[0] + 1}\n\n")
            
            f.write("FERMI ENERGY\n")
            f.write("-" * 80 + "\n")
            if is_unrestricted:
                f.write(f"E_F alpha (Hartree):             {ef[0]:.8f}\n")
                f.write(f"E_F alpha (eV):                  {ef[0] * 27.211386:.6f}\n")
                f.write(f"E_F beta (Hartree):              {ef[1]:.8f}\n")
                f.write(f"E_F beta (eV):                   {ef[1] * 27.211386:.6f}\n\n")
            else:
                f.write(f"E_F (Hartree):                   {ef:.8f}\n")
                f.write(f"E_F (eV):                        {ef * 27.211386:.6f}\n\n")
            
            f.write("RESULTS\n")
            f.write("-" * 80 + "\n")
            f.write(f"G_rs threshold:                  {threshold:.6f}\n")
            f.write(f"Total atom pairs above threshold: {len(results)}\n")
            f.write(f"Output file:                     {plane_output.name}\n")
            f.write("\n")
        print(f"✓ Summary written to {out_file.name}")
    except IOError as e:
        print(f"WARNING: Could not write to {out_file.name}: {e}")


def select_spin_channel(is_unrestricted: bool) -> str:
    """Interactive spin channel selection for unrestricted calculations.
    
    Electrons conserve spin during transport. Alpha and beta channels represent
    independent transmission pathways and should be analyzed separately.
    """
    if not is_unrestricted:
        return 'restricted'  # For restricted, no choice needed
    
    print("\nSPIN CHANNEL SELECTION:")
    print("Electrons conserve spin during transport.")
    print("  1) Alpha spin electrons")
    print("  2) Beta spin electrons")
    print("  3) Analyze both spins separately (default)")
    
    while True:
        choice = input("\nEnter choice (1-3, default 3): ").strip()
        if not choice or choice == '3':
            return 'both'
        elif choice == '1':
            return 'alpha'
        elif choice == '2':
            return 'beta'
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


def configure_fermi_energy_unrestricted(alpha_homo: float, alpha_lumo: float, 
                                        beta_homo: float, beta_lumo: float) -> Tuple[float, float]:
    """Configure Fermi energy for unrestricted calculations.
    
    Returns: (ef_alpha, ef_beta)
    """
    hartree_to_ev = 27.211386
    
    print("\nFERMI ENERGY (E_F) CONFIGURATION - UNRESTRICTED:")
    print(f"  Alpha HOMO energy: {alpha_homo:.5f} H ({alpha_homo*hartree_to_ev:.3f} eV)")
    print(f"  Alpha LUMO energy: {alpha_lumo:.5f} H ({alpha_lumo*hartree_to_ev:.3f} eV)")
    print(f"  Beta HOMO energy:  {beta_homo:.5f} H ({beta_homo*hartree_to_ev:.3f} eV)")
    print(f"  Beta LUMO energy:  {beta_lumo:.5f} H ({beta_lumo*hartree_to_ev:.3f} eV)")
    
    alpha_midpoint = (alpha_homo + alpha_lumo) / 2
    beta_midpoint = (beta_homo + beta_lumo) / 2
    avg_midpoint = (alpha_midpoint + beta_midpoint) / 2
    
    print(f"  Alpha midpoint:    {alpha_midpoint:.5f} H ({alpha_midpoint*hartree_to_ev:.3f} eV)")
    print(f"  Beta midpoint:     {beta_midpoint:.5f} H ({beta_midpoint*hartree_to_ev:.3f} eV)")
    print(f"  Average midpoint:  {avg_midpoint:.5f} H ({avg_midpoint*hartree_to_ev:.3f} eV)")
    
    print("\nOptions:")
    print("  1) Use average midpoint for both (default)")
    print("  2) Use separate midpoints (alpha and beta)")
    print("  3) Enter custom values")
    
    while True:
        choice = input("\nEnter choice (1-3, default 1): ").strip()
        if not choice or choice == '1':
            print(f"✓ Using E_F = {avg_midpoint:.5f} H (average midpoint)")
            return avg_midpoint, avg_midpoint
        elif choice == '2':
            print(f"✓ Using E_F(alpha) = {alpha_midpoint:.5f} H, E_F(beta) = {beta_midpoint:.5f} H")
            return alpha_midpoint, beta_midpoint
        elif choice == '3':
            try:
                ef_alpha = float(input("Enter alpha E_F (in Hartree): ").strip())
                ef_beta = float(input("Enter beta E_F (in Hartree): ").strip())
                print(f"✓ Using E_F(alpha) = {ef_alpha:.5f} H, E_F(beta) = {ef_beta:.5f} H")
                return ef_alpha, ef_beta
            except ValueError:
                print("Invalid input. Please enter float values.")
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


def build_rooted_orbital_energies(base_parser: 'GaussianParser', root_files: List[Optional[Path]]):
    """Build composite orbital energy list using Root files for virtual orbitals.
    
    Args:
        base_parser: Parser for base TD calculation
        root_files: List of Root file paths (None entries use base TD)
    
    Returns:
        For restricted: List[float] - composite orbital energy list
        For unrestricted: Tuple[List[float], List[float]] - (alpha_composite, beta_composite)
    """
    if base_parser.is_unrestricted:
        return _build_rooted_orbital_energies_unrestricted(base_parser, root_files)
    else:
        return _build_rooted_orbital_energies_restricted(base_parser, root_files)


def _build_rooted_orbital_energies_restricted(base_parser: 'GaussianParser', root_files: List[Optional[Path]]) -> List[float]:
    """Build composite orbital energies for restricted (closed-shell) calculations.

    Uses TD excitation energies ω_i from the base log to set the effective virtual
    orbital energy for each TD state: ε_eff_i = ε_HOMO + ω_i.

    This is correct for Gaussian TD-DFT where Root{i} log files contain the same
    ground-state KS orbital energies as the base TD calculation — Gaussian's
    TD(root=N) keyword does not produce state-specific orbital energies.
    """
    composite_energies = base_parser.orbital_energies.copy()
    lumo_idx = base_parser.lumo_idx
    homo_idx = base_parser.homo_idx
    homo_energy = base_parser.orbital_energies[homo_idx]
    exc_energies = base_parser.td_excitation_energies  # list of ω_i in Hartree

    for i, root_file in enumerate(root_files):
        virtual_orb_idx = lumo_idx + i
        if i < len(exc_energies):
            # ε_eff = ε_HOMO + ω_i  (state-specific excitation energy as denominator)
            composite_energies[virtual_orb_idx] = homo_energy + exc_energies[i]
        elif root_file is not None:
            # Fallback: try to extract from Root file (legacy behaviour)
            try:
                root_parser = GaussianParser(str(root_file), base_parser.gjf_file)
                root_parser.parse_orbital_energies()
                root_lumo_energy = root_parser.orbital_energies[root_parser.lumo_idx]
                composite_energies[virtual_orb_idx] = root_lumo_energy
            except Exception as e:
                print(f"⚠️  Warning: Could not extract energy from {root_file.name}: {e}")
                print(f"   Using base TD energy for orbital {virtual_orb_idx}")

    return composite_energies


def _build_rooted_orbital_energies_unrestricted(base_parser: 'GaussianParser',
                                                 root_files: List[Optional[Path]]) -> Tuple[List[float], List[float]]:
    """Build composite orbital energies for unrestricted (open-shell) calculations.

    Uses TD excitation energies ω_i from the base log:
      ε_eff_i(α) = ε_HOMO(α) + ω_i
      ε_eff_i(β) = ε_HOMO(β) + ω_i

    Returns:
        Tuple of (alpha_composite, beta_composite) energy lists
    """
    alpha_composite = base_parser.alpha_orbital_energies.copy()
    beta_composite = base_parser.beta_orbital_energies.copy()
    alpha_lumo_idx = base_parser.alpha_lumo_idx
    beta_lumo_idx = base_parser.beta_lumo_idx
    alpha_homo_energy = base_parser.alpha_orbital_energies[base_parser.alpha_homo_idx]
    beta_homo_energy = base_parser.beta_orbital_energies[base_parser.beta_homo_idx]
    exc_energies = base_parser.td_excitation_energies

    for i, root_file in enumerate(root_files):
        alpha_virtual_idx = alpha_lumo_idx + i
        beta_virtual_idx = beta_lumo_idx + i

        if i < len(exc_energies):
            alpha_composite[alpha_virtual_idx] = alpha_homo_energy + exc_energies[i]
            beta_composite[beta_virtual_idx] = beta_homo_energy + exc_energies[i]
        elif root_file is not None:
            try:
                root_parser = GaussianParser(str(root_file), base_parser.gjf_file)
                root_parser.parse_orbital_energies()
                if not root_parser.is_unrestricted:
                    print(f"⚠️  Warning: {root_file.name} is restricted, but base calculation is unrestricted")
                    continue
                alpha_composite[alpha_virtual_idx] = root_parser.alpha_orbital_energies[root_parser.alpha_lumo_idx]
                beta_composite[beta_virtual_idx] = root_parser.beta_orbital_energies[root_parser.beta_lumo_idx]
            except Exception as e:
                print(f"⚠️  Warning: Could not extract energies from {root_file.name}: {e}")

    return alpha_composite, beta_composite


def build_rooted_nao_coefficients(base_coefficients, root_files: List[Optional[Path]], 
                                  lumo_idx, num_orbitals, is_unrestricted: bool = False,
                                  alpha_lumo_idx: Optional[int] = None,
                                  beta_lumo_idx: Optional[int] = None,
                                  num_alpha_orbitals: Optional[int] = None,
                                  num_beta_orbitals: Optional[int] = None):
    """Build composite NAO coefficient dict using Root files for virtual orbitals.
    
    Args:
        base_coefficients: Base TD coefficient dictionary (Dict for restricted, 
                          {"alpha": {...}, "beta": {...}} for unrestricted)
        root_files: List of Root file paths
        lumo_idx: LUMO orbital index (for restricted)
        num_orbitals: Total number of orbitals (for restricted)
        is_unrestricted: Whether calculation is unrestricted
        alpha_lumo_idx: Alpha LUMO index (for unrestricted)
        beta_lumo_idx: Beta LUMO index (for unrestricted)
        num_alpha_orbitals: Number of alpha orbitals (for unrestricted)
        num_beta_orbitals: Number of beta orbitals (for unrestricted)
    
    Returns:
        For restricted: Dict - composite coefficient dictionary
        For unrestricted: Dict - {"alpha": {...}, "beta": {...}}
    """
    if is_unrestricted:
        return _build_rooted_nao_coefficients_unrestricted(
            base_coefficients, root_files, alpha_lumo_idx, beta_lumo_idx,
            num_alpha_orbitals, num_beta_orbitals
        )
    else:
        return _build_rooted_nao_coefficients_restricted(
            base_coefficients, root_files, lumo_idx, num_orbitals
        )


def _build_rooted_nao_coefficients_restricted(base_coefficients: Dict, root_files: List[Optional[Path]],
                                              lumo_idx: int, num_orbitals: int) -> Dict:
    """Return base NAO coefficients unchanged for restricted (closed-shell) calculations.

    Gaussian's TD(root=N) produces state-specific KS MO coefficients ONLY when the
    route line also carries `density=current`; without it every Root{i} log repeats
    the ground-state NBO NAOMO coefficients of the base TD calculation and the
    per-root blocks are byte-identical apart from the job title.

    When the Root files ARE state-specific, splicing Root{i}'s coefficients into
    virtual LUMO+i was measured on the 11-molecule PAH benchmark (2026-08-21,
    Benchmark/PAH/analysis/) and changes |G_rs| by at most 0.5% (styrene; most
    molecules below 0.2%) — smaller than the NBO7-vs-HERMES NAO difference itself.
    The rooted effect is carried by the state-specific energies (ε_HOMO + ω_i,
    built in _build_rooted_orbital_energies_restricted), not by the choice of NAO
    basis, so returning the base coefficients remains the right default.
    """
    # Deep-copy so callers can mutate without aliasing
    composite_coeffs = {}
    for atom_num in base_coefficients:
        composite_coeffs[atom_num] = {}
        for orb_type in base_coefficients[atom_num]:
            composite_coeffs[atom_num][orb_type] = base_coefficients[atom_num][orb_type].copy()
    return composite_coeffs


def _build_rooted_nao_coefficients_unrestricted(base_coefficients: Dict, root_files: List[Optional[Path]],
                                                alpha_lumo_idx: int, beta_lumo_idx: int,
                                                num_alpha_orbitals: int, num_beta_orbitals: int) -> Dict:
    """Return base NAO coefficients unchanged for unrestricted (open-shell) calculations.

    Same reasoning as the restricted version. Note the supporting measurement there
    is closed-shell and π-only; the relaxed density may matter considerably more for
    open-shell and metal systems, so revisit this if a case turns up where it does.

    Returns:
        Dict with {"alpha": {...}, "beta": {...}} structure
    """
    alpha_composite = {}
    beta_composite = {}
    for atom_num in base_coefficients["alpha"]:
        alpha_composite[atom_num] = {}
        for orb_type in base_coefficients["alpha"][atom_num]:
            alpha_composite[atom_num][orb_type] = base_coefficients["alpha"][atom_num][orb_type].copy()
    for atom_num in base_coefficients["beta"]:
        beta_composite[atom_num] = {}
        for orb_type in base_coefficients["beta"][atom_num]:
            beta_composite[atom_num][orb_type] = base_coefficients["beta"][atom_num][orb_type].copy()
    return {"alpha": alpha_composite, "beta": beta_composite}

def display_summary(plane: str, ef: float, num_orbitals: int, orb_range: Tuple[int, int],
                   is_td: bool = False, td_method: Optional[str] = None,
                   td_nstates: Optional[int] = None, td_max_virtual: Optional[int] = None,
                   use_rooted: bool = False,
                   orbital_family: str = 'p_only', orbital_types: List[str] = None,
                   mo_indices: Optional[List[int]] = None):
    """
    Display calculation summary.

    Handles both restricted (single float E_F) and unrestricted (tuple of
    (alpha, beta) E_F values) cases to avoid formatting errors.
    Displays TD-DFT/CIS information if applicable.
    Supports p-orbitals, d-orbitals, and combined modes.
    """
    if orbital_types is None:
        orbital_types = ['pz']  # Default
    
    print("\n" + "="*70)
    print("CALCULATION SUMMARY")
    print("="*70)
    print(f"Plane:                {plane}")
    
    # Display orbital family and types
    family_label = '+'.join(c for c in 'spd' if c in orbital_family)
    print(f"Orbital family:       {family_label}")
    
    # Format orbital names nicely
    formatted_orbitals = []
    for orb in orbital_types:
        if orb == 'dx2y2':
            formatted_orbitals.append('dx²-y²')
        elif orb == 'dz2':
            formatted_orbitals.append('dz²')
        else:
            formatted_orbitals.append(orb)
    
    print(f"Orbital types:        {', '.join(formatted_orbitals)}")

    # E_F may be a float (restricted) or a tuple (unrestricted: alpha, beta)
    try:
        # If ef behaves like a float, this will work
        print(f"Fermi energy (E_F):   {ef:.6f} H")
    except (TypeError, ValueError):
        # Assume tuple-like structure
        try:
            ef_alpha, ef_beta = ef  # type: ignore
            if abs(ef_alpha - ef_beta) < 1e-12:
                print(f"Fermi energy (E_F):   {ef_alpha:.6f} H (alpha = beta)")
            else:
                print(f"Fermi energy (E_F):   alpha {ef_alpha:.6f} H, beta {ef_beta:.6f} H")
        except Exception:
            # Fallback to string representation if unexpected type
            print(f"Fermi energy (E_F):   {ef}")

    print(f"Total MOs:            {num_orbitals}")
    if mo_indices is not None:
        print(f"Specific MO indices:  {mo_indices} ({len(mo_indices)} MOs)")
    else:
        print(f"Orbitals in sum:      {orb_range[0]} to {orb_range[1]} ({orb_range[1] - orb_range[0] + 1} total)")

    # Display TD-DFT/CIS information
    if is_td and td_method and td_nstates:
        print(f"TD Method:            {td_method} (nstates={td_nstates})")
        if use_rooted:
            print(f"TD Approach:          Rooted state-specific")
        if td_max_virtual is not None:
            # Calculate LUMO index (approximate as num_orbitals//2 for restricted)
            lumo_approx = num_orbitals // 2
            print(f"Max virtual in TD:    orbital {td_max_virtual} (highest used in transitions)")
    
    print("="*70 + "\n")


def main():
    """Main program flow."""
    print_welcome()

    # ── Method selection ───────────────────────────────────────────────────────
    print("Select coefficient source:")
    print("  1. NBO7 NAOMO  (from Gaussian .log file)")
    print("  2. HERMES NAO  (from .fchk file, density-matrix pre-NAO)")
    method_choice = input("Method [1]: ").strip() or "1"

    if method_choice == "2":
        _run_hermes_nao_branch()
        return

    # ── NBO7 path (method 1) ───────────────────────────────────────────────────
    # Interactively select input files
    try:
        log_file, gjf_file = select_input_files()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user.")
        return
    except Exception as e:
        print(f"ERROR selecting input files: {e}")
        return
    
    # Parse Gaussian output
    print("Parsing Gaussian output files...")
    parser = GaussianParser(str(log_file), str(gjf_file))
    
    try:
        parser.parse_geometry()
        parser.parse_orbital_energies()
        parser.parse_td_info()  # Detect TD-DFT/CIS
    except Exception as e:
        print(f"ERROR parsing files: {e}")
        return
    
    print(f"✓ Found {len(parser.atoms)} atoms")
    print(f"✓ Found {parser.get_num_orbitals()} molecular orbitals")
    
    # Display TD-DFT/CIS info if detected
    root_files = None
    use_rooted_approach = False
    if parser.is_td_calculation:
        print(f"✓ Detected {parser.td_method} calculation (nstates={parser.td_nstates})")
        if parser.td_max_virtual_orbital is not None:
            # For unrestricted, use alpha LUMO idx; for restricted use lumo_idx
            lumo_idx_for_td = parser.alpha_lumo_idx if parser.is_unrestricted else parser.lumo_idx
            print(f"  Highest virtual orbital in transitions: {parser.td_max_virtual_orbital} (LUMO+{parser.td_max_virtual_orbital - lumo_idx_for_td})")
            
            # Offer rooted TD-DFT approach
            root_files = select_root_files(parser.td_max_virtual_orbital, lumo_idx_for_td, log_file.parent)
            if root_files is not None:
                use_rooted_approach = True
                print(f"✓ Using rooted TD-DFT approach with {sum(1 for f in root_files if f is not None)} Root files")
    
    # Extract NBO coefficients
    print("\nExtracting NBO NAOMO coefficients...")
    try:
        if parser.is_unrestricted:
            coefficients = extract_nao_coefficients(str(log_file), parser.get_num_orbitals(), is_unrestricted=True)
            print(f"✓ Extracted alpha coefficients for {len(coefficients['alpha'])} atoms")
            print(f"✓ Extracted beta coefficients for {len(coefficients['beta'])} atoms")
            
            # Apply rooted approach if selected for unrestricted
            if use_rooted_approach and root_files:
                print("\nApplying rooted TD-DFT approach (unrestricted)...")
                coefficients = build_rooted_nao_coefficients(
                    coefficients, root_files, None, None, 
                    is_unrestricted=True,
                    alpha_lumo_idx=parser.alpha_lumo_idx,
                    beta_lumo_idx=parser.beta_lumo_idx,
                    num_alpha_orbitals=len(parser.alpha_orbital_energies),
                    num_beta_orbitals=len(parser.beta_orbital_energies)
                )
                print(f"✓ Merged alpha/beta coefficients from Root files")
        else:
            coefficients = extract_nao_coefficients(str(log_file), parser.get_num_orbitals(), is_unrestricted=False)
            print(f"✓ Extracted coefficients for {len(coefficients)} atoms")
            
            # Apply rooted approach if selected for restricted
            if use_rooted_approach and root_files:
                print("\nApplying rooted TD-DFT approach...")
                coefficients = build_rooted_nao_coefficients(coefficients, root_files, 
                                                             parser.lumo_idx, parser.get_num_orbitals())
                print(f"✓ Merged coefficients from Root files")
    except Exception as e:
        error_msg = str(e)
        if "NAO population section" in error_msg or "NBO" in error_msg:
            print(f"\n{'='*70}")
            print(f"ERROR: NBO analysis output is missing")
            print(f"{'='*70}")
            print(f"\nThe log file does not contain NBO coefficients.")
            print(f"\nTo fix this, modify your Gaussian input file:")
            print(f"  1. Add 'pop=nboread' to the route section")
            print(f"  2. Add '$NBO NAOMO $END' after the geometry section")
            print(f"  3. Rerun the calculation")
            print(f"\nExample input file:")
            print(f"  # b3pw91/def2svp TD(nstates=10) guess=read pop=nboread")
            print(f"  ")
            print(f"  Title")
            print(f"  ")
            print(f"  0 1")
            print(f"  [geometry]")
            print(f"  ")
            print(f"  $NBO NAOMO $END")
            print(f"\n{'='*70}\n")
        else:
            print(f"ERROR extracting NBO coefficients: {e}")
        coefficients = {}
    
    # Interactive configuration - plane selection FIRST
    plane = select_plane()
    planes_to_run = ['XY', 'YZ', 'XZ'] if plane == 'ALL' else [plane]

    # Then orbital family selection
    orbital_family = select_orbital_family()
    decompose = len(orbital_family) > 1
    active_channels = [ch for ch in 'spd' if ch in orbital_family]

    # Handle spin channel and apply rooted approach BEFORE E_F computation.
    # E_F for rooted uses the rooted LUMO (ε_HOMO + ω_1), not canonical KS LUMO.
    # See seed_06: E_F(rooted) = (ε_HOMO + (ε_HOMO + ω_1)) / 2 = ε_HOMO + ω_1/2
    if parser.is_unrestricted:
        spin_channel = select_spin_channel(is_unrestricted=True)

        # Apply rooted approach FIRST so E_F sees rooted LUMO
        if use_rooted_approach and root_files:
            print("\nBuilding composite orbital energies from Root files (unrestricted)...")
            orbital_energies_alpha, orbital_energies_beta = build_rooted_orbital_energies(parser, root_files)
            print(f"✓ Merged alpha/beta orbital energies from Root files")
        else:
            orbital_energies_alpha = parser.alpha_orbital_energies
            orbital_energies_beta = parser.beta_orbital_energies

        # E_F uses rooted LUMO when rooted is active (orbital_energies already updated)
        alpha_homo = orbital_energies_alpha[parser.alpha_homo_idx]
        alpha_lumo = orbital_energies_alpha[parser.alpha_lumo_idx]
        beta_homo = orbital_energies_beta[parser.beta_homo_idx]
        beta_lumo = orbital_energies_beta[parser.beta_lumo_idx]
        ef_alpha, ef_beta = configure_fermi_energy_unrestricted(alpha_homo, alpha_lumo, beta_homo, beta_lumo)
        ef = (ef_alpha, ef_beta)  # Store as tuple for unrestricted
    else:
        spin_channel = 'alpha+beta'  # Dummy value for restricted

        # Apply rooted approach FIRST so E_F sees rooted LUMO
        if use_rooted_approach and root_files:
            print("\nBuilding composite orbital energies from Root files...")
            orbital_energies_alpha = build_rooted_orbital_energies(parser, root_files)
            print(f"✓ Merged orbital energies from Root files")
        else:
            orbital_energies_alpha = parser.orbital_energies

        # E_F uses rooted LUMO when rooted is active
        homo_energy, _ = parser.get_homo_lumo_energies()
        lumo_energy = float(orbital_energies_alpha[parser.lumo_idx])
        ef = configure_fermi_energy(homo_energy, lumo_energy)

        orbital_energies_beta = None
    
    orb_range, mo_indices = select_orbital_range(parser.get_num_orbitals(), parser.homo_idx, parser.lumo_idx,
                                    is_td=parser.is_td_calculation, td_method=parser.td_method,
                                    td_nstates=parser.td_nstates, td_max_virtual=parser.td_max_virtual_orbital)
    if mo_indices is not None:
        print(f"\nSpecific MO indices: {mo_indices} ({len(mo_indices)} MOs)")

    output_mode = select_output_mode()

    for current_plane in planes_to_run:
        orbital_types = _orbital_types_for_plane(current_plane, orbital_family)

        if len(planes_to_run) > 1:
            print(f"\n{'─'*70}")
            print(f"PLANE: {current_plane}  orbitals: {', '.join(orbital_types)}")
            print(f"{'─'*70}")

        display_summary(current_plane, ef, parser.get_num_orbitals(), orb_range,
                       is_td=parser.is_td_calculation, td_method=parser.td_method,
                       td_nstates=parser.td_nstates, td_max_virtual=parser.td_max_virtual_orbital,
                       use_rooted=use_rooted_approach,
                       orbital_family=orbital_family, orbital_types=orbital_types,
                       mo_indices=mo_indices)

        if output_mode == 'threshold':
            threshold = get_threshold()
    
            if not coefficients:
                print(f"\nERROR: Could not extract NBO coefficients. Cannot compute G_rs values.")
                return
    
            # For "both" mode in unrestricted: compute and save both spins separately
            if parser.is_unrestricted and spin_channel == 'both':
                print(f"\nComputing G_rs values for BOTH SPINS separately...")
                for current_spin in ['alpha', 'beta']:
                    results = []
                    _coeffs = coefficients['alpha'] if current_spin == 'alpha' else coefficients['beta']
                    _ef = ef[0] if current_spin == 'alpha' else ef[1]
                    _energies = orbital_energies_alpha if current_spin == 'alpha' else orbital_energies_beta

                    for i, atom1 in enumerate(parser.atoms):
                        for j, atom2 in enumerate(parser.atoms):
                            if i >= j:
                                continue

                            if decompose:
                                channels = {}
                                for ch in active_channels:
                                    ch_types = PLANE_ORBITAL_MAP[current_plane][ch]
                                    ch_grs = compute_greens_function_multi_orbital_per_spin(
                                        atom1.number, atom2.number, _coeffs, _ef,
                                        _energies, orb_range, ch_types,
                                        mo_indices=mo_indices)
                                    if ch_grs is not None:
                                        channels[ch] = ch_grs
                                g_rs = sum(channels.values()) if channels else None
                            else:
                                g_rs = compute_greens_function_multi_orbital_per_spin(
                                    atom1.number, atom2.number, _coeffs, _ef,
                                    _energies, orb_range, orbital_types,
                                    mo_indices=mo_indices)
                                channels = {}

                            if g_rs is not None and abs(g_rs) >= threshold:
                                distance = atom1.distance_to(atom2, current_plane)
                                results.append((atom1.number, atom2.number, g_rs, distance, channels))

                    results.sort(key=lambda x: abs(x[2]), reverse=True)

                    # Write output files with spin suffix
                    write_output_files(current_plane, ef, parser.get_num_orbitals(), orb_range,
                                      parser.homo_idx, parser.lumo_idx, results,
                                      threshold, log_file, gjf_file,
                                      calc_mode='threshold', is_unrestricted=True,
                                      spin_channel=current_spin,
                                      is_td=parser.is_td_calculation, td_method=parser.td_method,
                                      td_nstates=parser.td_nstates, td_max_virtual=parser.td_max_virtual_orbital,
                                      use_rooted=use_rooted_approach, mo_indices=mo_indices,
                                      decompose=decompose, active_channels=active_channels)

                    # Display results
                    if results:
                        print(f"\n" + "="*70)
                        print(f"{current_spin.upper()} SPIN: Atom pairs with |G_rs| >= {threshold:.4f} in {current_plane} plane:")
                        print(f"="*70)
                        print(f"{'Atom1':<8} {'Atom2':<8} {'G_rs':<15} {'Distance (Å)':<15}")
                        print("-" * 70)

                        for atom1, atom2, g_rs, distance, channels in results:
                            line = f"{atom1:<8} {atom2:<8} {g_rs:>14.6f} {distance:>14.6f}"
                            if channels:
                                parts = [f"{ch}={channels[ch]:+.4f}" for ch in active_channels if ch in channels]
                                line += f"  [{' '.join(parts)}]"
                            print(line)

                        print(f"\nTotal: {len(results)} atom pairs found")
                    else:
                        print(f"\nNo atom pairs found above threshold for {current_spin.upper()} spin")
            else:
                # Single spin or restricted mode
                print(f"\nComputing G_rs values for all atom pairs...")
                results = []
                _apt = (current_plane == 'SHELL_SUM')

                for i, atom1 in enumerate(parser.atoms):
                    for j, atom2 in enumerate(parser.atoms):
                        if i >= j:
                            continue

                        if parser.is_unrestricted:
                            _coeffs = coefficients['alpha'] if spin_channel == 'alpha' else coefficients['beta']
                            _ef = ef[0] if spin_channel == 'alpha' else ef[1]
                            _energies = orbital_energies_alpha if spin_channel == 'alpha' else orbital_energies_beta
                        else:
                            _coeffs = coefficients
                            _ef = ef
                            _energies = orbital_energies_alpha

                        if decompose:
                            channels = {}
                            for ch in active_channels:
                                ch_types = PLANE_ORBITAL_MAP[current_plane][ch]
                                if parser.is_unrestricted:
                                    ch_grs = compute_greens_function_multi_orbital_per_spin(
                                        atom1.number, atom2.number, _coeffs, _ef,
                                        _energies, orb_range, ch_types,
                                        abs_per_type=_apt, mo_indices=mo_indices)
                                else:
                                    ch_grs = compute_greens_function_multi_orbital(
                                        atom1.number, atom2.number, _coeffs, _ef,
                                        _energies, orb_range, ch_types,
                                        abs_per_type=_apt, mo_indices=mo_indices)
                                if ch_grs is not None:
                                    channels[ch] = ch_grs
                            g_rs = sum(channels.values()) if channels else None
                        else:
                            if parser.is_unrestricted:
                                g_rs = compute_greens_function_multi_orbital_per_spin(
                                    atom1.number, atom2.number, _coeffs, _ef,
                                    _energies, orb_range, orbital_types,
                                    abs_per_type=_apt, mo_indices=mo_indices)
                            else:
                                g_rs = compute_greens_function_multi_orbital(
                                    atom1.number, atom2.number, _coeffs, _ef,
                                    _energies, orb_range, orbital_types,
                                    abs_per_type=_apt, mo_indices=mo_indices)
                            channels = {}

                        if g_rs is not None and abs(g_rs) >= threshold:
                            distance = atom1.distance_to(atom2, current_plane)
                            results.append((atom1.number, atom2.number, g_rs, distance, channels))

                results.sort(key=lambda x: abs(x[2]), reverse=True)

                write_output_files(current_plane, ef, parser.get_num_orbitals(), orb_range,
                                  parser.homo_idx, parser.lumo_idx, results,
                                  threshold, log_file, gjf_file,
                                  calc_mode='threshold', is_unrestricted=parser.is_unrestricted,
                                  spin_channel=spin_channel,
                                  is_td=parser.is_td_calculation, td_method=parser.td_method,
                                  td_nstates=parser.td_nstates, td_max_virtual=parser.td_max_virtual_orbital,
                                  use_rooted=use_rooted_approach, mo_indices=mo_indices,
                                  decompose=decompose, active_channels=active_channels)

                if results:
                    print(f"\n" + "="*70)
                    print(f"Atom pairs with |G_rs| >= {threshold:.4f} in {current_plane} plane:")
                    print(f"="*70)
                    print(f"{'Atom1':<8} {'Atom2':<8} {'G_rs':<15} {'Distance (Å)':<15}")
                    print("-" * 70)

                    for atom1, atom2, g_rs, distance, channels in results:
                        line = f"{atom1:<8} {atom2:<8} {g_rs:>14.6f} {distance:>14.6f}"
                        if channels:
                            parts = [f"{ch}={channels[ch]:+.4f}" for ch in active_channels if ch in channels]
                            line += f"  [{' '.join(parts)}]"
                        print(line)

                    print(f"\nTotal: {len(results)} atom pairs found")
                else:
                    print(f"\nNo atom pairs found with |G_rs| >= {threshold:.4f}")

        elif output_mode == 'specific':
            atom1_idx, atom2_idx = get_atom_pair(parser.atoms)
            atom1 = parser.atoms[atom1_idx]
            atom2 = parser.atoms[atom2_idx]
    
            distance = atom1.distance_to(atom2, current_plane)
    
            print(f"\nAtom pair analysis:")
            print(f"  Atom {atom1.number} ({atom1.element}): ({atom1.x:.4f}, {atom1.y:.4f}, {atom1.z:.4f})")
            print(f"  Atom {atom2.number} ({atom2.element}): ({atom2.x:.4f}, {atom2.y:.4f}, {atom2.z:.4f})")
            print(f"  Distance in {current_plane} plane: {distance:.6f} Å")
    
            if not coefficients:
                print(f"\nERROR: Could not extract NBO coefficients. Cannot compute G_rs.")
                return
    
            # For "both" mode: compute and report both spins
            if parser.is_unrestricted and spin_channel == 'both':
                print(f"\n" + "="*70)
                print(f"BOTH SPINS ANALYSIS")
                print(f"="*70)
        
                g_rs_alpha = compute_greens_function_multi_orbital_per_spin(
                    atom1.number, atom2.number, coefficients['alpha'], ef[0],
                    orbital_energies_alpha, orb_range, orbital_types,
                    mo_indices=mo_indices
                )
                g_rs_beta = compute_greens_function_multi_orbital_per_spin(
                    atom1.number, atom2.number, coefficients['beta'], ef[1],
                    orbital_energies_beta, orb_range, orbital_types,
                    mo_indices=mo_indices
                )

                if g_rs_alpha is not None:
                    print(f"Alpha spin G_rs = {g_rs_alpha:.6f}")
                if g_rs_beta is not None:
                    print(f"Beta spin  G_rs = {g_rs_beta:.6f}")
                print(f"="*70)

                # Write output files for both spins
                for current_spin, g_rs_val in [('alpha', g_rs_alpha), ('beta', g_rs_beta)]:
                    if g_rs_val is not None:
                        results = [(atom1.number, atom2.number, g_rs_val, distance)]
                        write_output_files(current_plane, ef, parser.get_num_orbitals(), orb_range,
                                          parser.homo_idx, parser.lumo_idx, results,
                                          abs(g_rs_val), log_file, gjf_file,
                                          calc_mode='specific', atom1=atom1.number, atom2=atom2.number,
                                          is_unrestricted=True, spin_channel=current_spin,
                                          is_td=parser.is_td_calculation, td_method=parser.td_method,
                                          td_nstates=parser.td_nstates, td_max_virtual=parser.td_max_virtual_orbital,
                                          use_rooted=use_rooted_approach, mo_indices=mo_indices)
            else:
                # Single spin or restricted
                _apt = (current_plane == 'SHELL_SUM')
                if parser.is_unrestricted:
                    if spin_channel == 'alpha':
                        g_rs = compute_greens_function_multi_orbital_per_spin(
                            atom1.number, atom2.number, coefficients['alpha'], ef[0],
                            orbital_energies_alpha, orb_range, orbital_types,
                            abs_per_type=_apt, mo_indices=mo_indices
                        )
                    else:  # beta
                        g_rs = compute_greens_function_multi_orbital_per_spin(
                            atom1.number, atom2.number, coefficients['beta'], ef[1],
                            orbital_energies_beta, orb_range, orbital_types,
                            abs_per_type=_apt, mo_indices=mo_indices
                        )
                else:
                    g_rs = compute_greens_function_multi_orbital(
                        atom1.number, atom2.number, coefficients, ef,
                        parser.orbital_energies, orb_range, orbital_types,
                        abs_per_type=_apt, mo_indices=mo_indices
                    )

                if g_rs is not None:
                    print(f"\n" + "="*70)
                    print(f"G_rs = {g_rs:.6f}")
                    print("="*70)

                    results = [(atom1.number, atom2.number, g_rs, distance)]
                    write_output_files(current_plane, ef, parser.get_num_orbitals(), orb_range,
                                      parser.homo_idx, parser.lumo_idx, results,
                                      abs(g_rs), log_file, gjf_file,
                                      calc_mode='specific', atom1=atom1.number, atom2=atom2.number,
                                      is_unrestricted=parser.is_unrestricted,
                                      spin_channel=spin_channel,
                                      is_td=parser.is_td_calculation, td_method=parser.td_method,
                                      td_nstates=parser.td_nstates, td_max_virtual=parser.td_max_virtual_orbital,
                                      use_rooted=use_rooted_approach, mo_indices=mo_indices)
                else:
                    print(f"\nERROR: Could not compute G_rs (missing coefficients for atoms {atom1.number}-{atom2.number})")


# ─────────────────────────────────────────────────────────────────────────────
# HERMES NAO branch — density-matrix pre-NAO using Gaussian .fchk
# ─────────────────────────────────────────────────────────────────────────────

def _hnao_select_plane() -> str:
    """Plane selection with empty-string default → XY."""
    print("\nSELECT ANALYSIS PLANE:")
    print("  1) XY plane (pz orbitals) — π system in-plane  (default)")
    print("  2) YZ plane (px orbitals) — out-of-plane")
    print("  3) XZ plane (py orbitals) — out-of-plane")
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
        print("Invalid choice.")


def _hnao_select_orbital_family() -> str:
    """Orbital family with empty-string default → p."""
    print("\nSELECT ORBITAL FAMILY:")
    print("  1) p only          (default)")
    print("  2) d only")
    print("  3) p+d")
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
        print("Invalid choice.")


def _find_excitation_energies_for_hnao(base_dir: Path, n_roots: int) -> Optional[List[float]]:
    """Search for TD excitation energies in Gaussian log files near base_dir.

    Searches in order:
      1. *.log files directly in base_dir
      2. *.log files in Root1_*/ subdirectories of base_dir.parent

    Returns list of excitation energies in Hartree (length >= n_roots), or None.
    """
    eV_to_Ha = 1.0 / 27.211386
    pattern = re.compile(r'Excited State\s+\d+:\s+\S+\s+([\d.]+)\s+eV')

    log_candidates: List[Path] = sorted(base_dir.glob("*.log"))
    if base_dir.parent.exists():
        for root1_dir in sorted(base_dir.parent.glob("Root1_*")):
            if root1_dir.is_dir():
                log_candidates.extend(sorted(root1_dir.glob("*.log")))

    for log_file in log_candidates:
        exc = []
        try:
            with open(log_file) as fh:
                for line in fh:
                    m = pattern.match(line.strip())
                    if m:
                        exc.append(float(m.group(1)) * eV_to_Ha)
        except Exception:
            continue
        # Accept partial coverage: TD may have fewer nstates than n_roots.
        # The caller handles missing energies by falling back per-orbital.
        if len(exc) > 0:
            return exc

    return None


def _hnao_apply_rooted_approach(energies, lumo_idx: int, td_max_virtual: int,
                                base_dir: Path):
    """Replace virtual orbital energies using state-specific excitation energies.

    Uses ε_eff_i = ε_HOMO + ω_i (same formula as NBO7 rooted approach), where ω_i
    is read from a Gaussian log file found in base_dir or a Root1_*/ sibling
    directory.  Falls back to Root fchk LUMO energies only if no log is found
    (those equal ground-state KS eigenvalues for Gaussian TD — a known limitation).

    Looks for Root{i}_*.fchk files in base_dir to confirm Root calculations exist,
    then prompts the user before modifying energies.

    Args:
        energies:       1-D array of orbital energies from base fchk
        lumo_idx:       0-based LUMO index
        td_max_virtual: highest virtual orbital in the TD window (= orb_range end)
        base_dir:       directory to search for Root fchk / log files

    Returns:
        Modified (or unchanged) energy array.
    """
    n_roots = td_max_virtual - lumo_idx + 1
    if n_roots <= 0:
        return energies

    root_files = []
    for i in range(1, n_roots + 1):
        matches = sorted(f for f in base_dir.glob("*.fchk")
                         if f.name.lower().startswith(f'root{i}_'))
        root_files.append(matches[0] if matches else None)

    if all(f is None for f in root_files):
        return energies   # no Root files present — silent skip

    print("\n" + "="*60)
    print("ROOTED TD-DFT APPROACH")
    print("="*60)
    found   = [(i + 1, f) for i, f in enumerate(root_files) if f is not None]
    missing = [i + 1      for i, f in enumerate(root_files) if f is None]
    print(f"+ Found {len(found)}/{n_roots} Root fchk files:")
    for idx, f in found:
        print(f"  Root{idx}: {f.name}")
    if missing:
        print(f"x Missing Root fchk: {', '.join(f'Root{i}' for i in missing)}")
        print("  (will keep base TD energy for missing orbitals)")

    choice = input("\nUse rooted TD-DFT approach? (y/n, default n): ").strip().lower()
    if choice != 'y':
        return energies

    # Prefer E_HOMO + omega_i formula (consistent with NBO7 rooted)
    exc_energies = _find_excitation_energies_for_hnao(base_dir, n_roots)
    homo_energy  = float(energies[lumo_idx - 1])
    if exc_energies is not None:
        print(f"  Using E_HOMO + omega_i formula (excitation energies from log)")
    else:
        print(f"  WARNING: No log with excitation energies found — "
              f"falling back to Root fchk LUMO (ground-state eigenvalues)")

    from compute_nao_from_fchk import parse_fchk

    composite = energies.copy()
    for i, root_file in enumerate(root_files):
        virtual_idx = lumo_idx + i
        if exc_energies is not None and i < len(exc_energies):
            # Primary: E_HOMO + omega_i
            eff_energy = homo_energy + exc_energies[i]
            composite[virtual_idx] = eff_energy
            print(f"  Root{i+1}: orbital {virtual_idx} (LUMO+{i}) "
                  f"energy = {eff_energy:.6f} H  "
                  f"(base: {float(energies[virtual_idx]):.6f} H)")
        elif root_file is not None:
            # Fallback: Root fchk LUMO (returns ground-state eigenvalue for Gaussian TD)
            try:
                root_data = parse_fchk(str(root_file))
                root_orb_energies = root_data["Alpha Orbital Energies"]
                root_n_occ = int(root_data["Number of alpha electrons"])
                root_lumo_energy = float(root_orb_energies[root_n_occ])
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


def _hnao_select_orbital_range(n_mo: int, homo_idx: int, lumo_idx: int) -> Tuple[Tuple[int, int], Optional[List[int]]]:
    """Orbital range selection with option 5 = custom, 6 = specific MO indices.

    Returns:
        Tuple of ((start, end), mo_indices) where mo_indices is None for
        contiguous ranges, or a list of specific 0-based MO indices.
    """
    print(f"\nORBITAL RANGE SELECTION:")
    print(f"  HOMO: {homo_idx},  LUMO: {lumo_idx},  total MOs: {n_mo}")
    print("  1) HOMO only")
    print("  2) HOMO to LUMO")
    print("  3) HOMO-5 to LUMO+5  (default)")
    print("  4) All orbitals (0..n_mo-1)")
    print("  5) Custom range")
    print("  6) Specific MO indices (comma-separated, e.g. HOMO-2,HOMO,LUMO+1)")
    while True:
        choice = input("\nSelect orbital range (1-6, default 3): ").strip()
        if not choice or choice == '3':
            start = max(0, homo_idx - 5)
            end   = min(n_mo - 1, lumo_idx + 5)
            print(f"✓ Using orbitals {start} to {end}")
            return (start, end), None
        elif choice == '1':
            return (homo_idx, homo_idx), None
        elif choice == '2':
            return (homo_idx, lumo_idx), None
        elif choice == '4':
            return (0, n_mo - 1), None
        elif choice == '5':
            try:
                start = int(input(f"  Start orbital (0-{n_mo-1}): ").strip())
                end   = int(input(f"  End   orbital (0-{n_mo-1}): ").strip())
                if 0 <= start <= end < n_mo:
                    print(f"✓ Using orbitals {start} to {end}")
                    return (start, end), None
                print("Invalid range.")
            except ValueError:
                print("Invalid input.")
        elif choice == '6':
            indices_str = input("  Enter MO indices (e.g. HOMO-2,HOMO,LUMO+1): ").strip()
            indices = parse_mo_indices(indices_str, homo_idx, lumo_idx, n_mo)
            if indices:
                print(f"✓ Using specific MO indices: {indices} ({len(indices)} MOs)")
                return (min(indices), max(indices)), indices
            else:
                print("No valid indices parsed. Try again.")
        else:
            print("Invalid choice.")


def _hnao_configure_fermi_energy(homo: float, lumo: float) -> float:
    """Fermi energy with empty-string default → midpoint."""
    midpoint = (homo + lumo) / 2.0
    hartree_to_ev = 27.211386
    print(f"\nFERMI ENERGY CONFIGURATION:")
    print(f"  HOMO: {homo:.5f} H ({homo*hartree_to_ev:.3f} eV)")
    print(f"  LUMO: {lumo:.5f} H ({lumo*hartree_to_ev:.3f} eV)")
    print(f"  Midpoint: {midpoint:.5f} H ({midpoint*hartree_to_ev:.3f} eV)")
    print("  1) Use midpoint  (default)")
    print("  2) Enter custom value")
    while True:
        choice = input("\nEnter choice (1-2, default 1): ").strip()
        if not choice or choice == '1':
            print(f"✓ E_F = {midpoint:.5f} H")
            return midpoint
        elif choice == '2':
            try:
                ef = float(input("  Enter E_F (Hartree): ").strip())
                print(f"✓ E_F = {ef:.5f} H")
                return ef
            except ValueError:
                print("Invalid input.")
        else:
            print("Invalid choice.")


def _hnao_get_threshold() -> float:
    """Threshold with empty-string default → 0.001."""
    print("\nG_RS THRESHOLD:  only pairs with |G_rs| >= threshold are written.")
    while True:
        choice = input("Enter threshold (default 0.001): ").strip()
        if not choice:
            print("✓ threshold = 0.001")
            return 0.001
        try:
            t = float(choice)
            if t >= 0:
                print(f"✓ threshold = {t}")
                return t
            print("Threshold must be non-negative.")
        except ValueError:
            print("Invalid input.")


def _run_hermes_nao_branch() -> None:
    """
    HERMES NAO branch for compute_greens_function_gaussian.py.

    Reads a .fchk file in the current working directory, computes NAO
    coefficients via the density-matrix pre-NAO algorithm (same as Turbomole
    path), and writes G_rs results to {mol}_gauss_HermesNAO_{plane}.txt.

    Stdin sequence for batch use:
        \\n          plane  (default XY)
        \\n          orbital family  (default p)
        5\\n         range option custom
        0\\n         start orbital
        {homo}\\n    end orbital
        \\n          E_F  (default midpoint)
        \\n          threshold  (default 0.001)
    """
    import sys

    cwd = Path.cwd()

    # ── Find .fchk file ────────────────────────────────────────────────────────
    fchk_files = sorted(cwd.glob("*.fchk"))
    if not fchk_files:
        print(f"ERROR: No .fchk file found in {cwd}")
        print("Run formchk on the existing .chk to generate .fchk first.")
        return

    # Prefer non-Root fchk (base ground-state) when multiple are present.
    # Root*.fchk files are for rooted energy extraction, not for the base MO coefficients.
    non_root = [f for f in fchk_files if not f.name.lower().startswith("root")]
    fchk_path = non_root[0] if non_root else fchk_files[0]
    if len(fchk_files) > 1:
        print(f"Multiple .fchk files found; using {fchk_path.name}")
    else:
        print(f"Using fchk: {fchk_path.name}")

    # ── Compute NAOs ───────────────────────────────────────────────────────────
    # compute_nao_from_fchk.py must be in the same directory as this script
    hermes_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(hermes_dir))

    try:
        from compute_nao_from_fchk import compute_nao_from_fchk, is_fchk_unrestricted
    except ImportError as e:
        print(f"ERROR: cannot import compute_nao_from_fchk: {e}")
        return

    # This route is restricted-only: it assigns one coefficient set, one occupancy set
    # and one energy array to BOTH spin channels (see nao_for_org below). On an
    # unrestricted fchk that silently returns closed-shell-like numbers rather than
    # failing, so refuse explicitly. The checkpoint route handles open shells properly:
    # hermes_nao_save_gaussian.py detects the case and calls compute_nao_from_fchk_uhf.
    try:
        if is_fchk_unrestricted(str(fchk_path)):
            print("\nERROR: this fchk is UNRESTRICTED (open-shell).")
            print("  The HERMES NAO route in this script is restricted-only -- it would")
            print("  give both spin channels the same coefficients and energies.")
            print("  Use the checkpoint route instead, which is spin-resolved:")
            print("      python hermes_nao_save_gaussian.py <file>.fchk -o checkpoint.npz")
            print("      python hermes_grs_from_checkpoint.py -c checkpoint.npz --spin both ...")
            return
    except Exception as e:
        print(f"WARNING: could not determine restricted/unrestricted ({e}); continuing.")

    try:
        # 'auto' uses the relaxed excited-state density ('Total CI Density') when the
        # fchk carries one, i.e. when the job was run with density=current, and falls
        # back to the ground-state density otherwise. Every fchk produced before that
        # keyword was introduced lacks the block, so existing results are unaffected.
        # Override with HERMES_NAO_DENSITY=scf|ci|auto. An env var rather than a new
        # prompt, because the batch stdin contract documented above must not change.
        _nao_density = os.environ.get("HERMES_NAO_DENSITY", "auto").strip().lower()
        nao_result = compute_nao_from_fchk(str(fchk_path), density=_nao_density)
    except Exception as e:
        print(f"ERROR computing NAOs: {e}")
        return

    C_nao         = nao_result["C_nao"]          # (n_nao, n_mo)
    energies      = nao_result["energies"]        # (n_mo,)
    n_occ         = nao_result["n_occ"]
    ao_list       = nao_result["ao_list"]
    atomic_nums   = nao_result["atoms"]
    coords_ang    = nao_result["coords_ang"]      # (n_atoms, 3) Angstrom
    nao_occ       = nao_result["nao_occupancies"] # (n_ao,)

    n_mo    = len(energies)
    homo_idx = n_occ - 1
    lumo_idx = n_occ

    print(f"✓ NAO computation done: {n_mo} MOs, HOMO={homo_idx}, LUMO={lumo_idx}")

    # ── Organise NAO coefficients by atom & orbital type ─────────────────────
    try:
        from compute_nao_from_turbomole import organize_nao_coefficients_by_atom
    except ImportError as e:
        print(f"ERROR: cannot import organize_nao_coefficients_by_atom: {e}")
        return

    # Build nao_result dict in the format expected by organize_nao_coefficients_by_atom
    nao_for_org = {
        'ao_basis':             ao_list,
        'nao_occupancies_alpha': nao_occ,
        'nao_occupancies_beta':  nao_occ,
        'mo_in_nao_alpha':       C_nao,
        'mo_in_nao_beta':        C_nao,
        'mo_energies_alpha':     energies,
        'mo_energies_beta':      energies,
    }
    nao_by_spin  = organize_nao_coefficients_by_atom(nao_for_org)
    coefficients = nao_by_spin["alpha"]   # restricted: flat {atom_num: {orb_type: [...]}}

    print(f"✓ Coefficients organised for {len(coefficients)} atoms")

    # ── Build atom list for distance computation ───────────────────────────────
    atoms = []
    for atom_idx_0, (an, xyz) in enumerate(zip(atomic_nums, coords_ang)):
        element = ATOMIC_NUM_TO_SYMBOL_LOCAL.get(int(an), f'#{an}')
        atoms.append(AtomData(
            number  = atom_idx_0 + 1,   # 1-indexed
            element = element,
            x       = float(xyz[0]),
            y       = float(xyz[1]),
            z       = float(xyz[2]),
        ))

    # ── Interactive configuration ──────────────────────────────────────────────
    plane          = _hnao_select_plane()
    planes_to_run  = ['XY', 'YZ', 'XZ'] if plane == 'ALL' else [plane]
    orbital_family = _hnao_select_orbital_family()
    decompose_hnao = len(orbital_family) > 1
    active_channels_hnao = [ch for ch in 'spd' if ch in orbital_family]

    orb_range, mo_indices = _hnao_select_orbital_range(n_mo, homo_idx, lumo_idx)
    if mo_indices is not None:
        print(f"\nSpecific MO indices: {mo_indices} ({len(mo_indices)} MOs)")
    base_lumo_energy = float(energies[lumo_idx])   # ground-state LUMO, kept for reporting
    energies  = _hnao_apply_rooted_approach(energies, lumo_idx, orb_range[1], cwd)
    # E_F is the midgap between the HOMO and the IMPROVED LUMO, i.e. eps_HOMO + omega_1/2.
    # When rooted is active energies[lumo_idx] has already been replaced by
    # eps_HOMO + omega_1, so taking it here gives that midgap; when rooted is off it is
    # still the ground-state LUMO and the behaviour is unchanged.
    #
    # This previously used base_lumo_energy (the ground-state LUMO) with a comment
    # claiming consistency with the NBO7 branch. That was wrong in both respects: the
    # NBO7 branch at ~line 1947 passes the ROOTED lumo, so the two branches of this file
    # disagreed, and the ground-state midgap is not the frontier of the excited state
    # whose propagator is being computed.
    rooted_lumo_energy = float(energies[lumo_idx])
    if abs(rooted_lumo_energy - base_lumo_energy) > 1e-12:
        print(f"  E_F reference: improved LUMO {rooted_lumo_energy:.6f} H "
              f"(ground-state LUMO was {base_lumo_energy:.6f} H)")
    ef        = _hnao_configure_fermi_energy(energies[homo_idx], rooted_lumo_energy)
    threshold = _hnao_get_threshold()

    results = []  # will be overwritten per plane; kept for output after loop
    for current_plane in planes_to_run:
        orbital_types = _orbital_types_for_plane(current_plane, orbital_family)

        if len(planes_to_run) > 1:
            print(f"\n{'─'*70}")
            print(f"PLANE: {current_plane}  orbitals: {', '.join(orbital_types)}")
            print(f"{'─'*70}")

        print(f"✓ Orbitals: {orbital_types}  (perpendicular to {current_plane} plane)")

        # ── Compute G_rs ─────────────────────────────────────────────────────
        print(f"\nComputing G_rs for all atom pairs (threshold {threshold})...")
        results = []
        _apt = (current_plane == 'SHELL_SUM')

        for i, atom1 in enumerate(atoms):
            for j, atom2 in enumerate(atoms):
                if i >= j:
                    continue

                if decompose_hnao:
                    channels = {}
                    for ch in active_channels_hnao:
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

        if decompose_hnao and results:
            print(f"  Channel decomposition (top 10):")
            for a1, a2, g, dist, chs in results[:10]:
                parts = [f"{ch}={chs[ch]:+.4f}" for ch in active_channels_hnao if ch in chs]
                print(f"    {a1:3d}-{a2:3d}: G_rs={g:+.6f}  [{' '.join(parts)}]")

        # ── Write output ─────────────────────────────────────────────────────
        fchk_stem = fchk_path.stem
        if fchk_stem.endswith("_HermesNAO"):
            mol = fchk_stem[: -len("_HermesNAO")]
        else:
            mol = fchk_stem

        out_file = cwd / f"{mol}_gauss_HermesNAO_{current_plane}.txt"
        try:
            with open(out_file, 'w') as f:
                for a1, a2, g, dist, *_ in results:
                    f.write(f"{a1:3d} {a2:3d} {g:15.6f} {dist:15.6f}\n")
            print(f"✓ Results written to {out_file.name}")
        except IOError as e:
            print(f"ERROR writing output: {e}")


# Minimal element map for _run_hermes_nao_branch (avoid circular import with GaussianParser)
ATOMIC_NUM_TO_SYMBOL_LOCAL = {
    1: 'H',  2: 'He',
    3: 'Li', 4: 'Be', 5: 'B',  6: 'C',  7: 'N',  8: 'O',  9: 'F', 10: 'Ne',
    11: 'Na', 12: 'Mg', 13: 'Al', 14: 'Si', 15: 'P',  16: 'S', 17: 'Cl', 18: 'Ar',
    19: 'K',  20: 'Ca',
    21: 'Sc', 22: 'Ti', 23: 'V',  24: 'Cr', 25: 'Mn',
    26: 'Fe', 27: 'Co', 28: 'Ni', 29: 'Cu', 30: 'Zn',
    31: 'Ga', 32: 'Ge', 33: 'As', 34: 'Se', 35: 'Br', 36: 'Kr',
    53: 'I',
}


if __name__ == "__main__":
    main()
