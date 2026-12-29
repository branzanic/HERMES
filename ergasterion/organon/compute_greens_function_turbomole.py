#!/usr/bin/env python3
"""
Interactive Yoshizawa Route Analysis: Compute G_rs Green's Function Values
Parses Turbomole output files and calculates electron transmission routes
between atom pairs using the Green's function formula.

G_rs = Σ_k (C_rk × C*_sk) / (E_F - ε_k)

Usage:
    python compute_greens_function_turbomole.py
"""

from __future__ import annotations

import re
import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass


# Physical constants
BOHR_TO_ANGSTROM = 0.529177210903  # Conversion factor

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


CHANNEL_LABELS = {'s': 'σ(s)', 'p': 'π(p)', 'd': 'δ(d)'}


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


@dataclass
class AtomData:
    """Store atomic information."""
    number: int
    element: str
    x: float  # in Angstrom
    y: float
    z: float
    
    def distance_to(self, other: 'AtomData', plane: str = 'XY') -> float:
        """Calculate 3D Euclidean distance to another atom in Angstrom."""
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2 + (self.z - other.z)**2)


class TurbomoleParser:
    """Parse Turbomole output files to extract orbital and structure data."""
    
    def __init__(self, coord_file: str, control_file: str, 
                 alpha_file: Optional[str] = None, beta_file: Optional[str] = None,
                 nbo_file: Optional[str] = None, escf_file: Optional[str] = None):
        """Initialize parser with Turbomole file paths.
        
        Args:
            coord_file: Path to coord file (geometry)
            control_file: Path to control file (job settings)
            alpha_file: Path to alpha MO file (for UHF/unrestricted) or mos file (for RHF/restricted)
            beta_file: Path to beta MO file (for UHF/unrestricted), None for RHF/restricted
            nbo_file: Optional path to NBO output (from ridft -proper)
            escf_file: Optional path to TD-DFT output (from escf)
        """
        self.coord_file = coord_file
        self.control_file = control_file
        self.alpha_file = alpha_file
        self.beta_file = beta_file
        self.nbo_file = nbo_file
        self.escf_file = escf_file
        
        # Atomic data
        self.atoms: List[AtomData] = []
        
        # MO energies and properties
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
        
        # Localization method (from control file)
        self.localization_method: Optional[str] = None
        
        # TD-DFT/CIS specific attributes
        self.is_td_calculation: bool = False
        self.td_method: str = 'TD-DFT'  # Turbomole uses TD-DFT
        self.td_nstates: Optional[int] = None
        self.td_max_virtual_orbital: Optional[int] = None
        self.td_root: Optional[int] = None
        self.td_excitation_energies: List[float] = []  # ω_i in Hartree for each excited state

        # Element mapping (atomic number -> symbol)
        self.element_map = {
            1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F',
            15: 'P', 16: 'S', 17: 'Cl', 26: 'Fe', 35: 'Br'
        }
        # Reverse mapping (symbol -> atomic number)
        self.symbol_to_atomic_num = {v.lower(): k for k, v in self.element_map.items()}
    
    def _parse_coord_lines(self, lines):
        """Parse $coord section lines, return list of AtomData."""
        atoms = []
        in_coord_section = False
        atom_number = 1

        for line in lines:
            line = line.strip()
            if line.startswith('$coord'):
                in_coord_section = True
                continue
            if line.startswith('$'):
                if in_coord_section:
                    break
                continue
            if in_coord_section and line:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        x = float(parts[0]) * BOHR_TO_ANGSTROM
                        y = float(parts[1]) * BOHR_TO_ANGSTROM
                        z = float(parts[2]) * BOHR_TO_ANGSTROM
                        element_symbol = parts[3].capitalize()
                        atoms.append(AtomData(atom_number, element_symbol, x, y, z))
                        atom_number += 1
                    except (ValueError, IndexError):
                        continue
        return atoms

    def parse_geometry(self):
        """Extract atomic coordinates from coord file or inline $coord in control."""
        if os.path.isfile(self.coord_file):
            with open(self.coord_file, 'r') as f:
                self.atoms = self._parse_coord_lines(f.readlines())

        if not self.atoms and os.path.isfile(self.control_file):
            with open(self.control_file, 'r') as f:
                self.atoms = self._parse_coord_lines(f.readlines())

        if not self.atoms:
            raise ValueError(
                f"No atomic coordinates found in '{self.coord_file}' or "
                f"inline $coord in '{self.control_file}'")
    
    def parse_control(self):
        """Extract calculation settings from control file."""
        with open(self.control_file, 'r') as f:
            content = f.read()
        
        # Check if unrestricted calculation
        self.is_unrestricted = '$uhf' in content
        
        # Extract occupied orbital counts
        if self.is_unrestricted:
            # Find alpha shells: "$alpha shells\n a       1-47"
            alpha_match = re.search(r'\$alpha shells\s+a\s+(\d+)-\s*(\d+)', content)
            if alpha_match:
                alpha_occ = int(alpha_match.group(2))
                self.alpha_homo_idx = alpha_occ - 1  # Convert to 0-indexed
                self.homo_idx = self.alpha_homo_idx  # For compatibility
            
            # Find beta shells
            beta_match = re.search(r'\$beta shells\s+a\s+(\d+)-\s*(\d+)', content)
            if beta_match:
                beta_occ = int(beta_match.group(2))
                self.beta_homo_idx = beta_occ - 1
        else:
            # Restricted calculation - find closed shells
            # Format: "$closed shells\n a       1-34                                   ( 2 )"
            closed_match = re.search(r'\$closed shells\s+a\s+(\d+)-\s*(\d+)', content)
            if closed_match:
                n_occ = int(closed_match.group(2))
                self.homo_idx = n_occ - 1  # Convert to 0-indexed
        
        # Check for localization method in control file
        self.localization_method = self._extract_localization_method(content)
        
        # Check for TD-DFT calculation
        # Format 1: $escf section with tmstates parameter
        escf_match = re.search(r'\$escf.*?tmstates\s*=\s*(\d+)', content, re.DOTALL)
        if escf_match:
            self.is_td_calculation = True
            self.td_nstates = int(escf_match.group(1))
        # Format 2: $scfinstab rpas + $soes a N  (standard escf TD-DFT setup)
        elif re.search(r'\$scfinstab\s+rpas', content, re.IGNORECASE):
            soes_match = re.search(r'\$soes\s+\w+\s+(\d+)', content)
            if soes_match:
                self.is_td_calculation = True
                self.td_nstates = int(soes_match.group(1))
    
    def _extract_localization_method(self, content: str) -> Optional[str]:
        """Extract localization method from control file.
        
        Looks for $localize section and returns the method (boys, pipek-mezey, ibo, etc.)
        Handles both formats:
        - Same line: "$localize pipek-mezey"
        - Next line: "$localize\n   pipek-mezey"
        
        Returns:
            Localization method name (lowercase) or None if not found
        """
        # Look for $localize section - handle both same-line and next-line formats
        # \s+ matches one or more whitespace chars (space, tab, or newline)
        localize_match = re.search(r'\$localize\s+(\w+[-\w]*)', content)
        if localize_match:
            return localize_match.group(1).lower()
        return None
    
    def parse_mo_file(self, mo_file: str) -> Tuple[List[float], int]:
        """Parse a Turbomole MO file (alpha or beta) for orbital energies.
        
        Returns:
            Tuple of (orbital_energies, num_orbitals)
        """
        orbital_energies = []
        
        with open(mo_file, 'r') as f:
            lines = f.readlines()
        
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # Look for orbital header: "     1  a      eigenvalue=-.25701771619651D+03   nsaos=221"
            if 'eigenvalue=' in line:
                # Extract eigenvalue (handles formats like -.25D+03, 0.76D+00, .81D-01)
                eigenvalue_match = re.search(r'eigenvalue=([-+]?\d*\.\d+D[+-]\d+)', line)
                if eigenvalue_match:
                    # Convert Fortran D notation to Python float
                    eigenvalue_str = eigenvalue_match.group(1).replace('D', 'e')
                    eigenvalue = float(eigenvalue_str)
                    orbital_energies.append(eigenvalue)
            
            i += 1
        
        return orbital_energies, len(orbital_energies)
    
    def parse_orbital_energies(self):
        """Extract all orbital energies from alpha/beta MO files."""
        if self.is_unrestricted:
            # Parse both alpha and beta files
            if self.alpha_file:
                self.alpha_orbital_energies, num_alpha = self.parse_mo_file(self.alpha_file)
                if self.alpha_homo_idx is None and num_alpha > 0:
                    # If not set from control file, assume last half occupied
                    self.alpha_homo_idx = num_alpha // 2 - 1
                self.alpha_lumo_idx = self.alpha_homo_idx + 1
            
            if self.beta_file:
                self.beta_orbital_energies, num_beta = self.parse_mo_file(self.beta_file)
                if self.beta_homo_idx is None and num_beta > 0:
                    self.beta_homo_idx = num_beta // 2 - 1
                self.beta_lumo_idx = self.beta_homo_idx + 1
            
            # For backward compatibility, set orbital_energies to alpha
            self.orbital_energies = self.alpha_orbital_energies
            self.homo_idx = self.alpha_homo_idx
            self.lumo_idx = self.alpha_lumo_idx
        else:
            # Restricted calculation - parse single MO file
            if self.alpha_file:  # Can be named 'mos' or 'alpha' for restricted
                self.orbital_energies, num_orbs = self.parse_mo_file(self.alpha_file)
                if self.homo_idx is None and num_orbs > 0:
                    self.homo_idx = num_orbs // 2 - 1
                self.lumo_idx = self.homo_idx + 1
    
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
    
    def _parse_max_virtual_from_escf(self, escf_content: str) -> Optional[int]:
        """Parse maximum virtual orbital index used in TD transitions.
        
        Args:
            escf_content: Content of escf output file
            
        Returns:
            Maximum virtual orbital index (0-based) or None if not found
        """
        max_virtual = None
        
        # Look for transition lines in two formats:
        # Unrestricted: "46 a   beta   -22.59   47 a   beta   -20.79   63.7"
        # Restricted:   "34 a           -5.98   35 a           -1.44   95.1"

        # Unrestricted pattern (alpha/beta spin label)
        pattern_unr = r'(\d+)\s+a\s+(?:alpha|beta)\s+[-\d.]+\s+(\d+)\s+a\s+(?:alpha|beta)'
        # Restricted pattern (no spin label, energy in eV format)
        pattern_res = r'^\s+(\d+)\s+a\s+[-\d.]+\s+(\d+)\s+a\s+[-\d.]'

        for pattern in (pattern_unr, pattern_res):
            for match in re.finditer(pattern, escf_content, re.MULTILINE):
                occ_orb = int(match.group(1))
                virt_orb = int(match.group(2))
                # Virtual orbital is the larger number
                if virt_orb > occ_orb:
                    if max_virtual is None or virt_orb > max_virtual:
                        max_virtual = virt_orb
        
        # Convert 1-based to 0-based indexing
        if max_virtual is not None:
            return max_virtual - 1
        
        return None
    
    def parse_td_info(self):
        """Parse TD-DFT information from escf output file (optional)."""
        if not self.escf_file or not os.path.exists(self.escf_file):
            return
        
        with open(self.escf_file, 'r') as f:
            content = f.read()
        
        # Check if calculation completed successfully
        if 'escf ended normally' not in content:
            print(f"⚠️  Warning: TD-DFT calculation did not complete normally - will try to parse available data")
        
        # td_nstates should already be set from control file
        # We can verify it matches the number of excited states found
        excitation_count = content.count('Excitation energy:')
        if excitation_count > 0 and self.td_nstates:
            if excitation_count != self.td_nstates:
                print(f"⚠️  Warning: Found {excitation_count} excited states, expected {self.td_nstates}")

        # Parse per-state excitation energies in Hartree.
        # escf.out may use plain decimal (0.1552...) or Fortran scientific notation
        # (0.5999E-01) depending on the magnitude.  The pattern must capture the
        # full token including any exponent.
        self.td_excitation_energies = [
            float(m.group(1).replace('E', 'e').replace('D', 'e'))
            for m in re.finditer(r'Excitation energy:\s+([\d.]+(?:[EDed][+-]\d+)?)', content)
        ]

        # Parse actual maximum virtual orbital from TD transitions
        if self.td_nstates and self.lumo_idx is not None:
            max_virt = self._parse_max_virtual_from_escf(content)
            if max_virt is not None:
                self.td_max_virtual_orbital = max_virt
            else:
                # Fallback: conservative estimate
                self.td_max_virtual_orbital = self.lumo_idx + self.td_nstates


def print_welcome():
    """Display welcome message."""
    print("\n" + "="*70)
    print("YOSHIZAWA ROUTE ANALYSIS: Green's Function Electron Transmission")
    print("Turbomole Version")
    print("="*70)
    print("\nThis program computes G_rs values for electron transmission pathways")
    print("between atom pairs using Yoshizawa's route analysis method.")
    print("\nFormula: G_rs = Σ_k (C_rk × C*_sk) / (E_F - ε_k)")
    print("\n" + "="*70)
    print("IMPORTANT: Directory Requirements")
    print("="*70)
    print("\n⚠️  Run this program in a directory containing Turbomole calculation files.")
    print("\nRequired files:")
    print("  • coord         - Molecular geometry")
    print("  • control       - Calculation settings")
    print("\nFor unrestricted (open shell) calculations:")
    print("  • alpha         - Alpha MO coefficients and energies")
    print("  • beta          - Beta MO coefficients and energies")
    print("\nFor restricted (closed shell) calculations:")
    print("  • mos           - MO coefficients and energies")
    print("\nOptional files:")
    print("  • escf*.out     - TD-DFT output (for excited state calculations)")
    print("\n" + "-"*70)
    print("For ROOTED TD-DFT approach:")
    print("-"*70)
    print("\nIf using state-specific TD-DFT optimization, provide subdirectories:")
    print("  • Root1_<molecule>/  - State-specific calculation for LUMO")
    print("  • Root2_<molecule>/  - State-specific calculation for LUMO+1")
    print("  • Root3_<molecule>/  - State-specific calculation for LUMO+2")
    print("  • etc.")
    print("\nEach Root directory must contain:")
    print("  coord, control (with rpacor N), alpha, beta")
    print("\n⚠️  Each Root calculation MUST be in a separate directory!")
    print("   Turbomole requires this to avoid file conflicts.")
    print("\n" + "="*70 + "\n")


# ============================================================================
# Coefficient Extraction - Two Methods Available
# ============================================================================
# Method 1: NAO-based (Natural Atomic Orbitals) - physically meaningful
# Method 2: AO-based (Atomic Orbitals) - direct basis function mapping


def parse_mo_coefficients_from_file(mo_file: str, num_orbitals: int, ao_labels: List[Tuple[int, str]]) -> Dict[int, Dict[str, List[float]]]:
    """
    Parse MO coefficients from Turbomole alpha/beta file and organize by atom and orbital type.
    
    This is the AO-based method - directly maps AO basis functions to atoms.
    
    Args:
        mo_file: Path to alpha or beta MO file
        num_orbitals: Expected number of orbitals
        ao_labels: List of (atom_number, orbital_type) for each AO basis function
    
    Returns:
        {atom_number -> {orbital_type -> [coefficients for all MOs]}}
    """
    with open(mo_file, 'r') as f:
        lines = f.readlines()
    
    # Initialize structure
    coefficients: Dict[int, Dict[str, List[float]]] = {}
    for atom_num, orb_type in ao_labels:
        if atom_num not in coefficients:
            coefficients[atom_num] = {}
        if orb_type not in coefficients[atom_num]:
            coefficients[atom_num][orb_type] = [0.0] * num_orbitals
    
    # Parse MO coefficients
    mo_idx = 0
    i = 0
    while i < len(lines) and mo_idx < num_orbitals:
        line = lines[i]
        
        # Look for orbital header
        if 'eigenvalue=' in line:
            # Extract nsaos
            nsaos_match = re.search(r'nsaos=\s*(\d+)', line)
            if nsaos_match:
                nsaos = int(nsaos_match.group(1))
                
                # Read coefficients (4 per line)
                coeffs = []
                i += 1
                while len(coeffs) < nsaos and i < len(lines):
                    coeff_line = lines[i].strip()
                    if not coeff_line or coeff_line.startswith('#') or 'eigenvalue=' in coeff_line:
                        break
                    
                    # Parse coefficients in Fortran format
                    # Format: 0.99544665748782D+00 (20 chars each, 4 per line)
                    for j in range(0, min(80, len(coeff_line)), 20):
                        coeff_str = coeff_line[j:j+20].strip()
                        if coeff_str:
                            try:
                                coeff_val = float(coeff_str.replace('D', 'e').replace('d', 'e'))
                                coeffs.append(coeff_val)
                            except ValueError:
                                pass
                    i += 1
                
                # Assign coefficients to atoms based on ao_labels
                if len(coeffs) == nsaos:
                    for ao_idx, coeff in enumerate(coeffs):
                        if ao_idx < len(ao_labels):
                            atom_num, orb_type = ao_labels[ao_idx]
                            if orb_type in coefficients[atom_num]:
                                coefficients[atom_num][orb_type][mo_idx] += coeff
                
                mo_idx += 1
                continue
        
        i += 1
    
    return coefficients


def build_ao_labels_from_atoms(atoms: List[AtomData], num_basis_funcs: int) -> List[Tuple[int, str]]:
    """
    Build AO labels based on atoms and their def2-SVP basis functions.

    AO order per atom (Turbomole convention): s shells, then p shells (px,py,pz),
    then d shells (dxy,dxz,dyz,dx2y2,dz2), then f shells (7 components).

    Counts verified against /TURBOMOLE/basen/ files. Format: (n_s, n_p_sets, n_d_sets, n_f_sets).
    Each p-set → 3 AOs, d-set → 5 AOs, f-set → 7 AOs.

    Warns and skips any element not in the table — the resulting AO count will then
    differ from num_basis_funcs, which triggers a second warning at the end.

    Args:
        atoms: List of AtomData
        num_basis_funcs: Total number of basis functions expected (for validation)

    Returns:
        List of (atom_number, orbital_type) tuples
    """
    # (n_s, n_p_sets, n_d_sets, n_f_sets)  — verified from Turbomole basen/ files
    DEF2SVP = {
        # Period 1
        'H':  (2, 1, 0, 0),  # 5 AOs  [2s1p]
        'He': (2, 1, 0, 0),  # 5
        # Period 2  — Li/Be have no d polarization in def2-SVP
        'Li': (3, 2, 0, 0),  # 9  [3s2p]
        'Be': (3, 2, 0, 0),  # 9
        'B':  (3, 2, 1, 0),  # 14 [3s2p1d]
        'C':  (3, 2, 1, 0),  # 14
        'N':  (3, 2, 1, 0),  # 14
        'O':  (3, 2, 1, 0),  # 14
        'F':  (3, 2, 1, 0),  # 14
        'Ne': (3, 2, 1, 0),  # 14
        # Period 3  — Na has only 2 p-sets (15 AOs), rest have 3 (18 AOs)
        'Na': (4, 2, 1, 0),  # 15 [4s2p1d]
        'Mg': (4, 3, 1, 0),  # 18 [4s3p1d]
        'Al': (4, 3, 1, 0),  # 18
        'Si': (4, 3, 1, 0),  # 18
        'P':  (4, 3, 1, 0),  # 18
        'S':  (4, 3, 1, 0),  # 18
        'Cl': (4, 3, 1, 0),  # 18
        'Ar': (4, 3, 1, 0),  # 18
        # Period 4 — K/Ca main group
        'K':  (5, 3, 2, 0),  # 24 [5s3p2d]
        'Ca': (5, 3, 2, 0),  # 24
        # Period 4 — 3d transition metals (Sc–Zn)
        'Sc': (5, 3, 2, 1),  # 31 [5s3p2d1f]
        'Ti': (5, 3, 2, 1),  # 31
        'V':  (5, 3, 2, 1),  # 31
        'Cr': (5, 3, 2, 1),  # 31
        'Mn': (5, 3, 2, 1),  # 31
        'Fe': (5, 3, 2, 1),  # 31
        'Co': (5, 3, 2, 1),  # 31
        'Ni': (5, 3, 2, 1),  # 31
        'Cu': (5, 3, 2, 1),  # 31
        'Zn': (5, 3, 2, 1),  # 31
        # Period 4 — 4p block (Ga–Kr)
        'Ga': (5, 4, 3, 0),  # 32 [5s4p3d]
        'Ge': (5, 4, 3, 0),  # 32
        'As': (5, 4, 3, 0),  # 32
        'Se': (5, 4, 3, 0),  # 32
        'Br': (5, 4, 3, 0),  # 32
        'Kr': (5, 4, 3, 0),  # 32
        # Period 5 — Rb/Sr (ECP-28 in def2-SVP)
        'Rb': (5, 3, 2, 0),  # 24 [5s3p2d]
        'Sr': (4, 3, 2, 0),  # 23 [4s3p2d]
        # Period 5 — 4d transition metals (Y–Cd, ECP-28)
        'Y':  (5, 3, 2, 1),  # 31
        'Zr': (5, 3, 2, 1),  # 31
        'Nb': (5, 3, 2, 1),  # 31
        'Mo': (5, 3, 2, 1),  # 31
        'Ru': (5, 3, 2, 1),  # 31
        'Rh': (5, 3, 2, 1),  # 31
        'Pd': (5, 3, 2, 1),  # 31
        'Ag': (5, 3, 2, 1),  # 31
        'Cd': (5, 3, 2, 1),  # 31
        # Period 5 — 5p block (In–I, ECP-28)
        'In': (4, 4, 2, 0),  # 26 [4s4p2d]
        'Sn': (4, 4, 2, 0),  # 26
        'Sb': (4, 4, 2, 0),  # 26
        'Te': (4, 4, 2, 0),  # 26
        'I':  (4, 4, 2, 0),  # 26
        # Period 6 — 5d transition metals (Hf–Hg, ECP-60)
        'Hf': (6, 3, 2, 1),  # 32 [6s3p2d1f]
        'W':  (6, 3, 2, 1),  # 32
        'Re': (6, 3, 2, 1),  # 32
        'Os': (6, 3, 2, 1),  # 32
        'Ir': (6, 3, 2, 1),  # 32
        'Pt': (6, 3, 2, 1),  # 32
        'Au': (6, 3, 2, 1),  # 32
        'Hg': (6, 3, 2, 1),  # 32
    }

    P_ORBS = ['px', 'py', 'pz']
    D_ORBS = ['dxy', 'dxz', 'dyz', 'dx2y2', 'dz2']
    F_ORBS = ['f+0', 'f+1', 'f-1', 'f+2', 'f-2', 'f+3', 'f-3']

    unknown_elements = set()
    ao_labels = []

    for atom in atoms:
        el = atom.element
        if el not in DEF2SVP:
            unknown_elements.add(el)
            continue
        n_s, n_p, n_d, n_f = DEF2SVP[el]
        for _ in range(n_s):
            ao_labels.append((atom.number, 's'))
        for _ in range(n_p):
            for orb in P_ORBS:
                ao_labels.append((atom.number, orb))
        for _ in range(n_d):
            for orb in D_ORBS:
                ao_labels.append((atom.number, orb))
        for _ in range(n_f):
            for orb in F_ORBS:
                ao_labels.append((atom.number, orb))

    if unknown_elements:
        print(f"\n  WARNING: build_ao_labels_from_atoms — unknown element(s) in def2-SVP table: "
              f"{sorted(unknown_elements)}.\n"
              f"  These atoms were SKIPPED. AO labels will be misaligned and G_rs results INVALID.\n"
              f"  Add the missing element(s) to DEF2SVP in build_ao_labels_from_atoms().\n",
              flush=True)

    if len(ao_labels) != num_basis_funcs:
        print(f"\n  WARNING: build_ao_labels_from_atoms — AO count mismatch: "
              f"built {len(ao_labels)}, expected {num_basis_funcs}.\n"
              f"  Check element table or basis set. G_rs results may be INVALID.\n",
              flush=True)

    return ao_labels


def extract_ao_coefficients_turbomole(alpha_file: str, beta_file: Optional[str],
                                      atoms: List[AtomData], num_orbitals: int, 
                                      is_unrestricted: bool = False):
    """
    Extract AO coefficients from Turbomole MO files (AO-based method).
    
    This method directly maps AO basis functions to atoms based on basis set structure.
    It's faster but less physically meaningful than NAO-based analysis.
    
    For restricted:
        Returns: {atom_number -> {orbital_type -> [coefficients for all MOs]}}
    
    For unrestricted:
        Returns: {"alpha": {atom_number -> {...}}, "beta": {atom_number -> {...}}}
    """
    # Build AO labels
    ao_labels = build_ao_labels_from_atoms(atoms, 221)  # def2-SVP for our system
    
    print(f"\n  Building AO to atom mapping...")
    print(f"  Generated {len(ao_labels)} AO labels for {len(atoms)} atoms")
    
    if is_unrestricted:
        # Parse both alpha and beta
        print(f"  Parsing alpha MO coefficients (AO basis)...")
        coeffs_alpha = parse_mo_coefficients_from_file(alpha_file, num_orbitals, ao_labels)
        
        print(f"  Parsing beta MO coefficients (AO basis)...")
        coeffs_beta = parse_mo_coefficients_from_file(beta_file, num_orbitals, ao_labels)
        
        return {"alpha": coeffs_alpha, "beta": coeffs_beta}
    else:
        # Restricted calculation
        print(f"  Parsing MO coefficients (AO basis)...")
        return parse_mo_coefficients_from_file(alpha_file, num_orbitals, ao_labels)


def extract_nao_coefficients_turbomole(alpha_file: str, beta_file: Optional[str],
                                       atoms: List[AtomData], n_occ_alpha: int, n_occ_beta: int,
                                       is_unrestricted: bool = False,
                                       max_mo: Optional[int] = None):
    """
    Compute NAO coefficients and transform MO coefficients to NAO basis (NAO-based method).
    
    This method computes Natural Atomic Orbitals by diagonalizing the density matrix.
    It's more physically meaningful and provides better atom-centered localization.
    
    Uses the compute_nao_from_turbomole module to:
    1. Compute density matrices from occupied orbitals
    2. Diagonalize atomic density blocks to get NAOs
    3. Transform MO coefficients to NAO basis
    4. Organize by atom and orbital type
    
    For restricted:
        Returns: {atom_number -> {orbital_type -> [coefficients for all MOs]}}
    
    For unrestricted:
        Returns: {"alpha": {atom_number -> {...}}, "beta": {atom_number -> {...}}}
    """
    from compute_nao_from_turbomole import (
        compute_nao_coefficients_turbomole,
        organize_nao_coefficients_by_atom
    )
    
    print(f"\n  Computing Natural Atomic Orbitals (NAOs)...")
    
    # Prepare atom list for NAO computation (element, 0-indexed atom number)
    atom_list = [(atom.element, atom.number - 1) for atom in atoms]
    
    if is_unrestricted:
        # Compute NAOs for unrestricted calculation
        nao_result = compute_nao_coefficients_turbomole(
            alpha_file=alpha_file,
            beta_file=beta_file,
            atoms=atom_list,
            n_occ_alpha=n_occ_alpha,
            n_occ_beta=n_occ_beta,
            max_mo=max_mo
        )

        # Organize coefficients by atom and orbital type
        coefficients = organize_nao_coefficients_by_atom(nao_result)

        print(f"  ✓ NAO-based MO coefficients organized for Green's function")
        return coefficients  # unrestricted: {"alpha": {...}, "beta": {...}}
    else:
        # Restricted calculation - treat as special case of unrestricted with equal alpha/beta
        nao_result = compute_nao_coefficients_turbomole(
            alpha_file=alpha_file,
            beta_file=None,
            atoms=atom_list,
            n_occ_alpha=n_occ_alpha,
            n_occ_beta=n_occ_alpha,  # Same as alpha for restricted
            max_mo=max_mo
        )
        
        # Organize coefficients by atom and orbital type.
        # organize_nao_coefficients_by_atom returns {"alpha": {...}, "beta": {...}}.
        # For restricted the main loop expects the flat {atom_num: {orb_type: [...]}} format,
        # so we unwrap the "alpha" channel here.
        nao_by_spin = organize_nao_coefficients_by_atom(nao_result)
        coefficients = nao_by_spin["alpha"]

        print(f"  ✓ NAO-based MO coefficients organized for Green's function")
        return coefficients  # restricted: {atom_num: {orb_type: [...]}}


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
        mo_indices: If provided, iterate over these specific (non-contiguous) MO
            indices instead of the contiguous range from orbital_indices.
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
                continue  # use continue instead of break since indices may be non-contiguous
            c_r = c1_list[k]
            c_s = c2_list[k]
            numerator = c_r * c_s
            denominator = ef - orbital_energies_spin[k]

            if abs(denominator) > 1e-10:
                g_rs_this_type += numerator / denominator

        total_g_rs += abs(g_rs_this_type) if abs_per_type else g_rs_this_type

    return total_g_rs if found_any_orbital else None


# ============================================================================
# File Selection for Turbomole
# ============================================================================

def select_turbomole_files() -> Optional[Tuple[Path, ...]]:
    """Select required Turbomole files from current directory.
    
    Supports both:
    - Unrestricted calculations: alpha + beta files
    - Restricted (closed shell) calculations: mos file
    """
    base_dir = Path.cwd()
    
    print("\nTURBOMOLE FILE DETECTION:")
    print(f"Current directory: {base_dir}")
    
    # Check for required base files
    coord_file = base_dir / 'coord'
    control_file = base_dir / 'control'
    
    if not coord_file.exists():
        print("  ✗ coord: not found")
        return None
    print(f"  ✓ coord: {coord_file.name}")
    
    if not control_file.exists():
        print("  ✗ control: not found")
        return None
    print(f"  ✓ control: {control_file.name}")
    
    # Check for MO files - support both unrestricted (alpha/beta) and restricted (mos)
    alpha_file = base_dir / 'alpha'
    beta_file = base_dir / 'beta'
    mos_file = base_dir / 'mos'
    
    is_unrestricted = alpha_file.exists() and beta_file.exists()
    is_restricted = mos_file.exists()
    
    if is_unrestricted:
        print(f"  ✓ alpha: {alpha_file.name}")
        print(f"  ✓ beta: {beta_file.name}")
        print("  → Detected unrestricted (open shell) calculation")
        mo_alpha = alpha_file
        mo_beta = beta_file
    elif is_restricted:
        print(f"  ✓ mos: {mos_file.name}")
        print("  → Detected restricted (closed shell) calculation")
        mo_alpha = mos_file
        mo_beta = None
    else:
        print("  ✗ No MO files found (need either 'alpha'+'beta' or 'mos')")
        return None

    # Check for localized MO file (produced by $localize in control)
    lmos_file = base_dir / 'lmos'
    if lmos_file.exists():
        print(f"  ✓ lmos (localized MOs): {lmos_file.name}")
    else:
        lmos_file = None

    # Try to find escf file with any naming pattern
    escf_candidates = list(base_dir.glob('escf*.out'))
    escf_file = escf_candidates[0] if escf_candidates else base_dir / 'escf_pbe0_tda.out'
    
    optional_files = {
        'nbo': base_dir / 'nbo_pbe0.out',
        'escf': escf_file
    }
    
    # Check optional files
    for name, path in optional_files.items():
        if path.exists():
            print(f"  ✓ {name} (optional): {path.name}")
        else:
            print(f"  ○ {name} (optional): not found")
            optional_files[name] = None
    
    print("\n✓ All required Turbomole files found")
    
    return (
        coord_file,
        control_file,
        mo_alpha,
        mo_beta,
        optional_files['nbo'],
        optional_files['escf'],
        lmos_file
    )


# ============================================================================
# Main Function
# ============================================================================

def main():
    """Main execution function."""
    print_welcome()
    
    # Select Turbomole files
    file_tuple = select_turbomole_files()
    if file_tuple is None:
        print("\nCannot proceed without required files. Exiting.")
        return
    
    coord_file, control_file, alpha_file, beta_file, nbo_file, escf_file, lmos_file = file_tuple
    
    # Initialize parser
    print("\nInitializing Turbomole parser...")
    parser = TurbomoleParser(
        coord_file=str(coord_file),
        control_file=str(control_file),
        alpha_file=str(alpha_file),
        beta_file=str(beta_file),
        nbo_file=str(nbo_file) if nbo_file else None,
        escf_file=str(escf_file) if escf_file else None
    )
    
    # Parse all data
    print("\nParsing Turbomole files...")
    parser.parse_geometry()
    parser.parse_control()
    parser.parse_orbital_energies()
    if escf_file:
        parser.parse_td_info()

    # Save canonical energies before any lmos switch — needed for rooted approach
    if parser.is_unrestricted:
        canonical_orbital_energies_alpha = list(parser.alpha_orbital_energies)
        canonical_orbital_energies_beta  = list(parser.beta_orbital_energies)
    else:
        canonical_orbital_energies = list(parser.orbital_energies)
    
    print(f"✓ Found {len(parser.atoms)} atoms")
    print(f"✓ Parsed {parser.get_num_orbitals()} molecular orbitals")
    if parser.is_unrestricted:
        print(f"✓ Unrestricted (open shell) calculation")
        print(f"  Alpha: {len(parser.alpha_orbital_energies)} orbitals (HOMO: {parser.alpha_homo_idx})")
        print(f"  Beta:  {len(parser.beta_orbital_energies)} orbitals (HOMO: {parser.beta_homo_idx})")
    else:
        print(f"✓ Restricted (closed shell) calculation")
        print(f"  HOMO index: {parser.homo_idx} (orbital {parser.homo_idx + 1})")
    if parser.is_td_calculation:
        print(f"✓ TD-DFT with {parser.td_nstates} excited states")
    
    # Offer rooted TD-DFT approach if applicable
    root_directories = None
    use_rooted_approach = False
    if parser.is_td_calculation and parser.td_max_virtual_orbital is not None:
        # For unrestricted, use the LOWER of alpha/beta LUMO as reference
        # (the higher LUMO is actually a virtual for the other spin)
        if parser.is_unrestricted:
            lumo_idx_for_selection = min(parser.alpha_lumo_idx, parser.beta_lumo_idx)
        else:
            lumo_idx_for_selection = parser.lumo_idx

        # Allow external override of the TD window via HERMES_TD_MAX_VIRTUAL env var.
        # Used by run_rooted_hermes.py to enforce the Gaussian-derived TD_MAX_VIRTUAL
        # so all programs root the same number of virtual MOs.
        import os as _os
        _td_max_env = _os.environ.get('HERMES_TD_MAX_VIRTUAL')
        td_max_for_roots = int(_td_max_env) if _td_max_env else parser.td_max_virtual_orbital
        if _td_max_env:
            print(f"  → HERMES_TD_MAX_VIRTUAL override: td_max = {td_max_for_roots} "
                  f"(parser detected {parser.td_max_virtual_orbital})")

        root_directories = select_root_directories(
            td_max_for_roots,
            lumo_idx_for_selection,
            Path.cwd(),
            len(parser.atoms)
        )
        if root_directories is not None:
            use_rooted_approach = True
            print(f"\n✓ Using rooted TD-DFT approach with {sum(1 for d in root_directories if d is not None)} Root directories")
    
    # Select coefficient extraction method
    print("\n" + "="*70)
    print("COEFFICIENT EXTRACTION METHOD")
    print("="*70)
    
    # Detect available methods based on localization in control file
    available_methods = {'nao', 'ao'}  # Always available
    method_descriptions = {
        'nao': "1) NAO-based (Natural Atomic Orbitals) - Recommended\n   • Physically meaningful atom-centered orbitals\n   • Better localization on atoms\n   • Separates core/valence/Rydberg contributions\n   • Slower (~30s extra computation)",
        'ao': "2) AO-based (Atomic Orbitals)\n   • Direct basis function mapping\n   • Faster computation\n   • Less physically meaningful\n   • Approximate atom assignment"
    }
    
    if parser.localization_method:
        print(f"\n⚠️  LOCALIZATION DETECTED: ${parser.localization_method} found in control file")
        print(f"   Using {parser.localization_method.replace('-', ' ').title()}-localized MO files")
        
        # Map detected localization to method
        localization_to_method = {
            'boys': 'boys',
            'pipek-mezey': 'pipek_mezey',
            'ibo': 'ibo'
        }
        
        detected_method = localization_to_method.get(parser.localization_method)
        if detected_method:
            available_methods.add(detected_method)
            
            # Add description for detected localization method
            if detected_method == 'boys':
                method_descriptions[detected_method] = f"3) Boys-localized (AUTOMATICALLY SELECTED)\n   ✓ {parser.localization_method} detected in control file\n   • Boys localization applied to canonical MOs\n   • Spatially localized orbitals"
            elif detected_method == 'pipek_mezey':
                method_descriptions[detected_method] = f"3) Pipek-Mezey-localized (AUTOMATICALLY SELECTED)\n   ✓ {parser.localization_method} detected in control file\n   • Pipek-Mezey localization applied to canonical MOs\n   • Maximizes orbital localization on individual atoms"
            elif detected_method == 'ibo':
                method_descriptions[detected_method] = f"3) IBO-localized (AUTOMATICALLY SELECTED)\n   ✓ {parser.localization_method} detected in control file\n   • IBO localization applied to canonical MOs\n   • Emphasizes chemical bonding character"
    else:
        print("\n⚠️  NO LOCALIZATION DETECTED: No $localize keyword found in control file")
        print("   Only NAO and AO-based methods are available.")
        print("   To use Boys, Pipek-Mezey, or IBO localization:")
        print("   1. Add '$localize <method>' to your Turbomole control file")
        print("   2. Re-run the calculation (ridft/ridft)")
        print("   3. Run this script again")
        
        # Add non-available methods to descriptions for reference
        method_descriptions['boys'] = "3) Boys-localized (NOT AVAILABLE)\n   • Requires $localize boys in control file"
        method_descriptions['pipek_mezey'] = "4) Pipek-Mezey-localized (NOT AVAILABLE)\n   • Requires $localize pipek-mezey in control file"
        method_descriptions['ibo'] = "5) IBO-localized (NOT AVAILABLE)\n   • Requires $localize ibo in control file"
    
    # Print available methods
    print("\nAvailable methods:")
    for method_key in ['nao', 'ao', 'boys', 'pipek_mezey', 'ibo']:
        if method_key in method_descriptions:
            print("\n" + method_descriptions[method_key])
    
    while True:
        if parser.localization_method:
            # Auto-select the detected localization method
            localization_to_method = {
                'boys': 'boys',
                'pipek-mezey': 'pipek_mezey',
                'ibo': 'ibo'
            }
            method = localization_to_method.get(parser.localization_method, 'nao')
            print(f"\n✓ Automatically selected: {parser.localization_method.replace('-', ' ').title()}-localized method")
            break
        else:
            choice = input("\nSelect method (1 or 2, default 1): ").strip()
            if not choice or choice == '1':
                method = 'nao'
                print("✓ Using NAO-based method")
                break
            elif choice == '2':
                method = 'ao'
                print("✓ Using AO-based method")
                break
            else:
                print("Invalid choice. Please enter 1 or 2.")

    # For localized methods, switch MO file to lmos (Turbomole localized orbital file)
    canonical_homo_energy = None  # canonical KS eigenvalue — used for E_F when lmos active
    if method in ['boys', 'pipek_mezey', 'ibo'] and lmos_file:
        print(f"\n→ Switching to lmos for localized MO coefficients and energies")
        # Save canonical data BEFORE switching — lmos only stores occupied MOs
        canonical_all_energies = list(parser.orbital_energies)   # full n_total list
        canonical_homo_energy = canonical_all_energies[parser.homo_idx]  # canonical HOMO ε
        canonical_mos_path = alpha_file                           # path to canonical mos
        n_occ = parser.lumo_idx                                   # first virtual index
        alpha_file = lmos_file
        parser.alpha_file = str(lmos_file)
        parser.orbital_energies, _ = parser.parse_mo_file(str(lmos_file))  # n_occ energies
        # Extend with ALL canonical virtual energies (not just LUMO)
        parser.orbital_energies.extend(canonical_all_energies[n_occ:])
        print(f"  ✓ {n_occ} LMO energies + "
              f"{len(canonical_all_energies) - n_occ} canonical virtual energies")
    
    # Extract coefficients using selected method
    method_name = {'nao': 'NAO', 'ao': 'AO', 'boys': 'Boys-localized', 'pipek_mezey': 'Pipek-Mezey-localized', 'ibo': 'IBO-localized'}[method]
    print(f"\nExtracting MO coefficients ({method_name}-based)...")
    try:
        if method == 'nao':
            # NAO-based method
            if parser.is_unrestricted:
                n_occ_alpha = parser.alpha_homo_idx + 1
                n_occ_beta = parser.beta_homo_idx + 1
            else:
                n_occ_alpha = parser.homo_idx + 1
                n_occ_beta = parser.homo_idx + 1

            # Allow limiting MO reading for large systems via HERMES_MAX_MO env var.
            # E.g. export HERMES_MAX_MO=3273 before running to read only HOMO+LUMO.
            import os as _os
            _max_mo_env = _os.environ.get('HERMES_MAX_MO')
            nao_max_mo = int(_max_mo_env) if _max_mo_env else None
            if nao_max_mo:
                print(f"  → HERMES_MAX_MO={nao_max_mo}: reading only first {nao_max_mo} MOs for NAO")

            coefficients = extract_nao_coefficients_turbomole(
                str(alpha_file),
                str(beta_file) if parser.is_unrestricted else None,
                parser.atoms,
                n_occ_alpha,
                n_occ_beta,
                parser.is_unrestricted,
                max_mo=nao_max_mo
            )
            print(f"✓ NAO coefficients computed for {len(parser.atoms)} atoms")
        elif method in ['boys', 'pipek_mezey', 'ibo']:
            # Boys, Pipek-Mezey, or IBO localized methods - use same parser as AO but from localized orbitals
            coefficients = extract_ao_coefficients_turbomole(
                str(alpha_file),
                str(beta_file) if parser.is_unrestricted else None,
                parser.atoms,
                parser.get_num_orbitals(),
                parser.is_unrestricted
            )
            print(f"✓ {method_name} coefficients extracted for {len(parser.atoms)} atoms")
            # Extend virtual MO slots with canonical coefficients.
            # extract_ao_coefficients_turbomole pre-allocates n_total slots but reads from
            # lmos (n_occ MOs only) → positions n_occ..n_total-1 are 0.0. Replace them.
            if lmos_file and not parser.is_unrestricted:
                n_total = len(canonical_all_energies)
                mos_coefficients = extract_ao_coefficients_turbomole(
                    str(canonical_mos_path), None, parser.atoms, n_total, False
                )
                for atom in coefficients:
                    for orb_type in coefficients[atom]:
                        if atom in mos_coefficients and orb_type in mos_coefficients[atom]:
                            coefficients[atom][orb_type][n_occ:] = \
                                mos_coefficients[atom][orb_type][n_occ:]
                print(f"  ✓ Extended coefficients with {n_total - n_occ} virtual MOs from canonical mos")
        else:  # method == 'ao'
            # AO-based method
            coefficients = extract_ao_coefficients_turbomole(
                str(alpha_file),
                str(beta_file) if parser.is_unrestricted else None,
                parser.atoms,
                parser.get_num_orbitals(),
                parser.is_unrestricted
            )
            print(f"✓ AO coefficients extracted for {len(parser.atoms)} atoms")
    except Exception as e:
        print(f"\n⚠️  Error extracting coefficients: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Apply rooted TD-DFT approach if selected
    if use_rooted_approach and root_directories:
        print("\nApplying rooted TD-DFT approach...")
        try:
            # Build composite orbital energies
            if parser.is_unrestricted:
                alpha_energies_rooted, beta_energies_rooted = build_rooted_orbital_energies_turbomole(
                    parser, root_directories, True,
                    canonical_orbital_energies_alpha[parser.alpha_homo_idx],
                    canonical_orbital_energies_beta[parser.beta_homo_idx]
                )
                # Update parser energies
                parser.alpha_orbital_energies = alpha_energies_rooted
                parser.beta_orbital_energies = beta_energies_rooted
            else:
                energies_rooted = build_rooted_orbital_energies_turbomole(
                    parser, root_directories, False,
                    canonical_orbital_energies[parser.homo_idx]
                )
                parser.orbital_energies = energies_rooted
            
            print("✓ Merged orbital energies from Root directories")
            
            # Build composite coefficients
            lumo_idx_for_coeffs = parser.alpha_lumo_idx if parser.is_unrestricted else parser.lumo_idx
            coefficients = build_rooted_coefficients_turbomole(
                coefficients, root_directories, lumo_idx_for_coeffs, parser.is_unrestricted
            )
            print("✓ Merged orbital coefficients from Root directories")
        except Exception as e:
            print(f"⚠️  Error applying rooted approach: {e}")
            print("  Falling back to standard TD-DFT")
            use_rooted_approach = False
    
    # Interactive configuration
    plane = select_plane()
    planes_to_run = ['XY', 'YZ', 'XZ'] if plane == 'ALL' else [plane]
    orbital_family, _ = select_orbital_family()
    decompose = len(orbital_family) > 1
    active_channels = [ch for ch in 'spd' if ch in orbital_family]

    # Calculate max rooted orbital if using rooted approach
    max_rooted_orbital = None
    if use_rooted_approach and root_directories:
        lumo_ref = min(parser.alpha_lumo_idx, parser.beta_lumo_idx) if parser.is_unrestricted else parser.lumo_idx
        max_rooted_orbital = lumo_ref + len(root_directories) - 1
    
    orb_range, mo_indices = get_orbital_range(
        parser.homo_idx, parser.lumo_idx, parser.get_num_orbitals(),
        use_rooted_approach, max_rooted_orbital
    )

    if mo_indices is not None:
        print(f"\nSpecific MO indices: {mo_indices} ({len(mo_indices)} MOs)")
    
    # Configure Fermi energy and spin channel
    if parser.is_unrestricted:
        spin_channel = select_spin_channel(True)
        ef_alpha, ef_beta = configure_fermi_energy_unrestricted(
            parser.alpha_orbital_energies[parser.alpha_homo_idx],
            parser.alpha_orbital_energies[parser.alpha_lumo_idx],
            parser.beta_orbital_energies[parser.beta_homo_idx],
            parser.beta_orbital_energies[parser.beta_lumo_idx]
        )
        ef = (ef_alpha, ef_beta)
    else:
        spin_channel = 'restricted'
        homo_e_for_ef = (canonical_homo_energy if canonical_homo_energy is not None
                         else parser.orbital_energies[parser.homo_idx])
        ef = configure_fermi_energy(
            homo_e_for_ef,
            parser.orbital_energies[parser.lumo_idx]
        )
    
    threshold = get_g_rs_threshold()
    
    # Calculate G_rs for all atom pairs
    print("\n" + "="*70)
    print("COMPUTING GREEN'S FUNCTION VALUES")
    print("="*70)
    
    # Derive molecule name from directory hierarchy.
    # When running from turbomole/ directly:  cwd.parent.name == molecule name
    # When running from turbomole/boys/ etc.: cwd.parent is turbomole/, so go up one more
    _cwd = Path.cwd()
    _parent = _cwd.parent
    if _parent.name == "turbomole":
        # Subdirectory inside turbomole/ (e.g. boys/, ibo/)
        mol_name = _parent.parent.name + "_turbo"
    else:
        # Standard case: running directly from turbomole/
        mol_name = _parent.name + "_turbo"
    output_dir = Path.cwd()

    for current_plane in planes_to_run:
        orbital_types = get_orbital_types_for_plane(current_plane, orbital_family)
        if len(planes_to_run) > 1:
            print(f"\n{'─'*70}")
            print(f"PLANE: {current_plane}  orbitals: {', '.join(orbital_types)}")
            print(f"{'─'*70}")

        if parser.is_unrestricted and spin_channel == 'both':
            for current_spin in ['alpha', 'beta']:
                print(f"\nCalculating {current_spin.upper()} spin channel...")
                results = []
                coeffs_spin = coefficients['alpha'] if current_spin == 'alpha' else coefficients['beta']
                energies_spin = parser.alpha_orbital_energies if current_spin == 'alpha' else parser.beta_orbital_energies
                ef_spin = ef[0] if current_spin == 'alpha' else ef[1]
                _apt = (current_plane == 'SHELL_SUM')

                for i, atom1 in enumerate(parser.atoms):
                    for j, atom2 in enumerate(parser.atoms):
                        if i >= j:
                            continue

                        if decompose:
                            channels = {}
                            for ch in active_channels:
                                ch_types = PLANE_ORBITAL_MAP[current_plane][ch]
                                ch_grs = compute_greens_function_multi_orbital_per_spin(
                                    atom1.number, atom2.number, coeffs_spin, ef_spin,
                                    energies_spin, orb_range, ch_types,
                                    abs_per_type=_apt, mo_indices=mo_indices)
                                if ch_grs is not None:
                                    channels[ch] = ch_grs
                            g_rs = sum(channels.values()) if channels else None
                        else:
                            g_rs = compute_greens_function_multi_orbital_per_spin(
                                atom1.number, atom2.number, coeffs_spin, ef_spin,
                                energies_spin, orb_range, orbital_types,
                                abs_per_type=_apt, mo_indices=mo_indices)
                            channels = {}

                        if g_rs is not None and abs(g_rs) >= threshold:
                            distance = atom1.distance_to(atom2, current_plane)
                            results.append((atom1.number, atom2.number, g_rs, distance, channels))

                results.sort(key=lambda x: abs(x[2]), reverse=True)
                print(f"  Found {len(results)} atom pairs above threshold")

                write_output_files(
                    current_plane, ef, parser.get_num_orbitals(), orb_range,
                    parser.homo_idx, parser.lumo_idx, results, threshold,
                    mol_name, output_dir, parser.is_unrestricted, current_spin,
                    parser.is_td_calculation, parser.td_nstates, orbital_family,
                    orbital_types, use_rooted_approach, root_directories,
                    mo_indices=mo_indices,
                    decompose=decompose, active_channels=active_channels,
                )

                if results:
                    print(f"\n  Top 10 {current_spin} pairs:")
                    for atom1, atom2, g_rs, dist, chs in results[:10]:
                        line = f"    Atoms {atom1}-{atom2}: G_rs = {g_rs:>10.6f}, distance = {dist:>8.3f} Å"
                        if chs:
                            parts = [f"{ch}={chs[ch]:+.4f}" for ch in active_channels if ch in chs]
                            line += f"  [{' '.join(parts)}]"
                        print(line)
        else:
            print(f"\nCalculating Green's function values...")
            results = []

            if parser.is_unrestricted:
                coeffs_spin = coefficients['alpha'] if spin_channel == 'alpha' else coefficients['beta']
                energies_spin = parser.alpha_orbital_energies if spin_channel == 'alpha' else parser.beta_orbital_energies
                ef_spin = ef[0] if spin_channel == 'alpha' else ef[1]
            else:
                coeffs_spin = coefficients
                energies_spin = parser.orbital_energies
                ef_spin = ef

            for i, atom1 in enumerate(parser.atoms):
                for j, atom2 in enumerate(parser.atoms):
                    if i >= j:
                        continue

                    if decompose:
                        channels = {}
                        for ch in active_channels:
                            ch_types = PLANE_ORBITAL_MAP[current_plane][ch]
                            ch_grs = compute_greens_function_multi_orbital_per_spin(
                                atom1.number, atom2.number, coeffs_spin, ef_spin,
                                energies_spin, orb_range, ch_types,
                                mo_indices=mo_indices)
                            if ch_grs is not None:
                                channels[ch] = ch_grs
                        g_rs = sum(channels.values()) if channels else None
                    else:
                        g_rs = compute_greens_function_multi_orbital_per_spin(
                            atom1.number, atom2.number, coeffs_spin, ef_spin,
                            energies_spin, orb_range, orbital_types,
                            mo_indices=mo_indices)
                        channels = {}

                    if g_rs is not None and abs(g_rs) >= threshold:
                        distance = atom1.distance_to(atom2, current_plane)
                        results.append((atom1.number, atom2.number, g_rs, distance, channels))

            results.sort(key=lambda x: abs(x[2]), reverse=True)
            print(f"  Found {len(results)} atom pairs above threshold")

            write_output_files(
                current_plane, ef_spin, parser.get_num_orbitals(), orb_range,
                parser.homo_idx, parser.lumo_idx, results, threshold,
                mol_name, output_dir, parser.is_unrestricted, spin_channel,
                parser.is_td_calculation, parser.td_nstates, orbital_family,
                orbital_types, use_rooted_approach, root_directories,
                mo_indices=mo_indices,
                decompose=decompose, active_channels=active_channels,
            )

            if results:
                print(f"\n  Top 10 pairs:")
                for atom1, atom2, g_rs, dist, chs in results[:10]:
                    line = f"    Atoms {atom1}-{atom2}: G_rs = {g_rs:>10.6f}, distance = {dist:>8.3f} Å"
                    if chs:
                        parts = [f"{ch}={chs[ch]:+.4f}" for ch in active_channels if ch in chs]
                        line += f"  [{' '.join(parts)}]"
                    print(line)
    
    print("\n" + "="*70)
    print("CALCULATION COMPLETE")
    print("="*70)
    print("\n✓ Green's function analysis finished successfully!")


# ============================================================================
# Helper Functions (Interactive Interface)
# ============================================================================

def select_plane() -> str:
    """Interactive plane selection."""
    print("\nPLANE SELECTION:")
    print("  1) XY plane (pz orbitals)")
    print("  2) YZ plane (px orbitals)")
    print("  3) XZ plane (py orbitals)")
    print("  4) ALL planes (run XY, YZ, and XZ sequentially)")
    print("  5) SHELL_SUM = Σ_type |G| over every type in the family — VALIDATION CHECKSUM ONLY")
    print("     (phase-robust, but NOT rotation-invariant and NOT physical coupling)")

    while True:
        choice = input("\nSelect plane (1-5, default 1): ").strip()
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
        else:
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


def select_orbital_family() -> Tuple[str, List[str]]:
    """Select orbital family — returns (family_string, [])."""
    print("\nORBITAL FAMILY SELECTION:")
    print("  1) p only          (default)")
    print("  2) d only")
    print("  3) p+d")
    print("  4) s+p             (σ-channel / saturated bridges)")
    print("  5) s+p+d           (full σ+π+δ)")
    print("  6) custom          (type any combination, e.g. 's d' or 's p')")

    while True:
        choice = input("\nSelect orbital family (1-6, default 1): ").strip()
        if not choice or choice == '1':
            return 'p', []
        elif choice == '2':
            return 'd', []
        elif choice == '3':
            return 'pd', []
        elif choice == '4':
            return 'sp', []
        elif choice == '5':
            return 'spd', []
        elif choice == '6':
            return _select_custom_orbital_family(), []
        else:
            print("Invalid choice. Please enter 1-6.")


def get_orbital_types_for_plane(plane: str, orbital_family: str) -> List[str]:
    """Get orbital types based on plane and family string (e.g. 'sp', 'pd', 'spd')."""
    # "P_SUM" is the pre-2026-09-17 name for "SHELL_SUM". Accept it here so that
    # direct callers outside the CLI (analysis scripts, notebooks) keep working;
    # the CLI normalises earlier and never reaches this.
    plane = "SHELL_SUM" if plane == "P_SUM" else plane
    pmap = PLANE_ORBITAL_MAP[plane]
    result = []
    for key in ('s', 'p', 'd'):
        if key in orbital_family:
            result.extend(pmap[key])
    return result or pmap['p']


def get_orbital_range(homo_idx: int, lumo_idx: int, num_orbitals: int,
                      use_rooted: bool = False, max_rooted_orbital: Optional[int] = None
                      ) -> Tuple[Tuple[int, int], Optional[List[int]]]:
    """Interactive orbital range selection.

    Args:
        homo_idx: HOMO orbital index
        lumo_idx: LUMO orbital index
        num_orbitals: Total number of orbitals
        use_rooted: Whether rooted approach is being used
        max_rooted_orbital: Highest virtual orbital index from Root calculations

    Returns:
        Tuple of ((start, end), mo_indices) where mo_indices is None for
        contiguous ranges (options 1-5) or a list of specific indices (option 6).
    """
    print("\nORBITAL RANGE SELECTION:")
    print(f"  HOMO index: {homo_idx} (orbital {homo_idx + 1})")
    print(f"  LUMO index: {lumo_idx} (orbital {lumo_idx + 1})")
    print(f"  Total orbitals: {num_orbitals}")
    
    # Add rooted approach warning
    if use_rooted and max_rooted_orbital is not None:
        print("\n" + "="*70)
        print("⚠️  ROOTED TD-DFT APPROACH: Using state-specific virtual orbitals")
        print("="*70)
        print(f"\nMaximum rooted orbital:")
        print(f"  Index {max_rooted_orbital} (internal 0-based counting)")
        print(f"  = Orbital {max_rooted_orbital + 1} (chemist 1-based numbering)")
        print(f"\n⚠️  IMPORTANT: Only use orbital range up to index {max_rooted_orbital}!")
        print(f"   Orbitals beyond index {max_rooted_orbital} were NOT calculated with Root files.")
        print(f"   They use standard TD-DFT (less accurate for excited states).")
        print("="*70)
    print("\nOptions:")
    print("  1) HOMO only")
    print("  2) HOMO to LUMO")
    print("  3) HOMO-5 to LUMO+5 (default)")
    print("  4) All orbitals")
    print("  5) Custom range")
    print("  6) Specific MO indices (non-contiguous, HOMO/LUMO notation supported)")

    while True:
        choice = input("\nSelect orbital range (1-6, default 3): ").strip()

        if not choice or choice == '3':
            start = max(0, homo_idx - 5)
            end = min(num_orbitals - 1, lumo_idx + 5)
            print(f"✓ Using orbitals {start} to {end} (HOMO-5 to LUMO+5)")
            return (start, end), None
        elif choice == '1':
            print(f"✓ Using orbital {homo_idx} (HOMO only)")
            return (homo_idx, homo_idx), None
        elif choice == '2':
            print(f"✓ Using orbitals {homo_idx} to {lumo_idx} (HOMO to LUMO)")
            return (homo_idx, lumo_idx), None
        elif choice == '4':
            print(f"✓ Using all orbitals 0 to {num_orbitals - 1}")
            return (0, num_orbitals - 1), None
        elif choice == '5':
            try:
                start_str = input(f"Enter start orbital (0-{num_orbitals-1}): ").strip()
                end_str = input(f"Enter end orbital (0-{num_orbitals-1}): ").strip()
                start = int(start_str)
                end = int(end_str)
                if 0 <= start <= end < num_orbitals:
                    print(f"✓ Using orbitals {start} to {end}")
                    return (start, end), None
                else:
                    print("Invalid range. Please try again.")
            except ValueError:
                print("Invalid input. Please enter integer values.")
        elif choice == '6':
            print("\nEnter comma-separated MO indices.")
            print("Supports HOMO/LUMO notation: e.g. HOMO-3,HOMO-2,HOMO,LUMO+1,LUMO+2")
            print("Or raw 0-based indices: e.g. 31,32,34,36,37")
            indices_str = input("MO indices: ").strip()
            if indices_str:
                indices = parse_mo_indices(indices_str, homo_idx, lumo_idx, num_orbitals)
                if indices:
                    print(f"✓ Using specific MO indices: {indices} ({len(indices)} MOs)")
                    return (min(indices), max(indices)), indices
                else:
                    print("No valid indices parsed. Please try again.")
            else:
                print("No input provided. Please try again.")
        else:
            print("Invalid choice. Please enter 1-6.")


def configure_fermi_energy(homo: float, lumo: float) -> float:
    """Configure Fermi energy for restricted calculations."""
    hartree_to_ev = 27.211386
    midpoint = (homo + lumo) / 2
    
    print("\nFERMI ENERGY (E_F) CONFIGURATION:")
    print(f"  HOMO energy: {homo:.5f} H ({homo*hartree_to_ev:.3f} eV)")
    print(f"  LUMO energy: {lumo:.5f} H ({lumo*hartree_to_ev:.3f} eV)")
    print(f"  Midpoint:    {midpoint:.5f} H ({midpoint*hartree_to_ev:.3f} eV)")
    print("\nOptions:")
    print("  1) Use midpoint (default)")
    print("  2) Enter custom value")
    
    while True:
        choice = input("\nEnter choice (1-2, default 1): ").strip()
        if not choice or choice == '1':
            print(f"✓ Using E_F = {midpoint:.5f} H (midpoint)")
            return midpoint
        elif choice == '2':
            try:
                ef = float(input("Enter E_F (in Hartree): ").strip())
                print(f"✓ Using E_F = {ef:.5f} H")
                return ef
            except ValueError:
                print("Invalid input. Please enter a float value.")
        else:
            print("Invalid choice. Please enter 1 or 2.")


def select_spin_channel(is_unrestricted: bool) -> str:
    """Interactive spin channel selection for unrestricted calculations."""
    if not is_unrestricted:
        return 'restricted'
    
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
    """Configure Fermi energy for unrestricted calculations."""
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


def get_g_rs_threshold() -> float:
    """Get threshold for G_rs filtering."""
    print("\nG_RS THRESHOLD SELECTION:")
    print("  Filter atom pairs by |G_rs| value")
    print("  Typical values: 0.001 to 0.01")
    
    while True:
        choice = input("\nEnter threshold (default 0.001): ").strip()
        if not choice:
            print("✓ Using threshold 0.001")
            return 0.001
        try:
            threshold = float(choice)
            if threshold >= 0:
                print(f"✓ Using threshold {threshold}")
                return threshold
            else:
                print("Threshold must be non-negative.")
        except ValueError:
            print(f"Invalid input '{choice}'. Please enter a float value.")


# ============================================================================
# Rooted TD-DFT Approach Functions
# ============================================================================

def detect_root_directories(base_dir: Path) -> List[Tuple[int, Path]]:
    """Detect Root directories in the current path.
    
    Returns:
        List of (root_number, directory_path) tuples, sorted by root number
    """
    root_dirs = []
    pattern = "Root*_*"
    
    for path in base_dir.glob(pattern):
        if path.is_dir():
            # Extract root number from directory name (e.g., Root1_ferrocene -> 1)
            match = re.match(r"Root(\d+)_", path.name)
            if match:
                root_num = int(match.group(1))
                root_dirs.append((root_num, path))
    
    # Sort by root number
    root_dirs.sort(key=lambda x: x[0])
    return root_dirs


def parse_rpacor_from_control(control_file: Path) -> Optional[int]:
    """Extract rpacor value from Turbomole control file.
    
    Returns:
        rpacor value (int) or None if not found
    """
    try:
        with open(control_file, 'r') as f:
            lines = f.readlines()
        for idx, line in enumerate(lines):
            if 'rpacor' in line:
                parts = line.split()
                # Inline format: "$rpacor 1" or "rpacor 1"
                for i, part in enumerate(parts):
                    if 'rpacor' in part and i + 1 < len(parts):
                        try:
                            return int(parts[i + 1])
                        except ValueError:
                            pass
                # Next-line format: "$rpacor\n 1"
                if idx + 1 < len(lines):
                    try:
                        return int(lines[idx + 1].strip())
                    except ValueError:
                        pass
    except (IOError, ValueError):
        return None
    return None


def validate_root_calculation(root_dir: Path, expected_root: int, num_atoms: int) -> bool:
    """Validate that a Root directory contains complete calculation.
    
    Args:
        root_dir: Path to Root directory
        expected_root: Expected rpacor value
        num_atoms: Number of atoms from base calculation
        
    Returns:
        True if valid, False otherwise
    """
    # Check required files exist — support both restricted (mos) and unrestricted (alpha/beta)
    required_files = ['control', 'coord']
    for fname in required_files:
        if not (root_dir / fname).exists():
            print(f"⚠️  {root_dir.name}: Missing {fname} file")
            return False
    is_restricted = (root_dir / 'mos').exists()
    is_unrestricted = (root_dir / 'alpha').exists() and (root_dir / 'beta').exists()
    if not is_restricted and not is_unrestricted:
        print(f"⚠️  {root_dir.name}: Missing MO file (mos or alpha/beta)")
        return False

    # Validate rpacor setting in control file
    rpacor_val = parse_rpacor_from_control(root_dir / 'control')
    if rpacor_val != expected_root:
        print(f"⚠️  {root_dir.name}: rpacor={rpacor_val}, expected {expected_root}")
        return False

    # Check geometry matches (atom count)
    try:
        if is_restricted:
            temp_parser = TurbomoleParser(
                coord_file=str(root_dir / 'coord'),
                control_file=str(root_dir / 'control'),
                alpha_file=str(root_dir / 'mos'),
                beta_file=str(root_dir / 'mos')
            )
        else:
            temp_parser = TurbomoleParser(
                coord_file=str(root_dir / 'coord'),
                control_file=str(root_dir / 'control'),
                alpha_file=str(root_dir / 'alpha'),
                beta_file=str(root_dir / 'beta')
            )
        temp_parser.parse_geometry()
        if len(temp_parser.atoms) != num_atoms:
            print(f"⚠️  {root_dir.name}: {len(temp_parser.atoms)} atoms, expected {num_atoms}")
            return False
    except Exception as e:
        print(f"⚠️  {root_dir.name}: Could not parse geometry: {e}")
        return False
    
    return True


def select_root_directories(td_max_virtual: int, lumo_idx: int, base_dir: Path,
                           num_atoms: int) -> Optional[List[Optional[Path]]]:
    """Interactive selection of Root directories for rooted TD-DFT approach.
    
    Args:
        td_max_virtual: Maximum virtual orbital index in TD window
        lumo_idx: LUMO orbital index
        base_dir: Directory to search for Root directories
        num_atoms: Number of atoms for validation
    
    Returns:
        List of Root directory paths (None entries use base TD), or None if not using rooted
    """
    n_roots_needed = td_max_virtual - lumo_idx + 1
    
    print(f"\n" + "="*70)
    print("ROOTED TD-DFT APPROACH")
    print("="*70)
    print(f"Virtual orbitals in TD window: LUMO to LUMO+{td_max_virtual - lumo_idx}")
    print(f"")
    print(f"⚠️  State-specific optimization uses Root1...Root{n_roots_needed} calculations")
    print(f"Each Root directory provides optimized energy/coefficients for one virtual orbital")
    print(f"For unrestricted: each Root provides BOTH alpha and beta orbitals")
    print()
    print("REQUIRED DIRECTORY NAMING CONVENTION:")
    print(f"  Root1_<molecule>/  → provides LUMO (orbital {lumo_idx})")
    print(f"  Root2_<molecule>/  → provides LUMO+1 (orbital {lumo_idx + 1})")
    if n_roots_needed > 2:
        print(f"  Root3_<molecule>/  → provides LUMO+2 (orbital {lumo_idx + 2})")
    if n_roots_needed > 3:
        print(f"  ...")
        print(f"  Root{n_roots_needed}_<molecule>/  → provides LUMO+{n_roots_needed - 1}")
    print()
    print("⚠️  IMPORTANT: Run calculations in separate directories!")
    print("   Turbomole requires each Root calculation in its own directory.")
    print("="*70)
    
    # Detect available Root directories
    available_roots = detect_root_directories(base_dir)
    
    if not available_roots:
        print(f"\n✗ No Root*_*/ directories found")
        print("  Cannot use rooted approach without Root directories.")
        print("  Falling back to standard TD-DFT approach")
        return None
    
    # Check which required Root directories are available and valid
    print(f"\nChecking for required Root directories...")
    found_roots = []
    missing_roots = []
    
    for i in range(1, n_roots_needed + 1):
        root_dir = None
        for root_num, path in available_roots:
            if root_num == i:
                root_dir = path
                break
        
        if root_dir and validate_root_calculation(root_dir, i, num_atoms):
            found_roots.append((i, root_dir))
        else:
            missing_roots.append(i)
    
    if found_roots:
        print(f"✓ Found {len(found_roots)}/{n_roots_needed} required Root directories:")
        for i, path in found_roots:
            print(f"  Root{i}: {path.name}")
    
    if missing_roots:
        print(f"✗ Missing or invalid {len(missing_roots)}/{n_roots_needed} Root directories:")
        for i in missing_roots:
            print(f"  Root{i}_<molecule>/")
        print(f"  (Will fall back to standard TD-DFT for missing orbitals)")
    
    if not found_roots:
        print("\n✗ No valid Root directories found")
        print("  Falling back to standard TD-DFT approach")
        return None
    
    while True:
        choice = input(f"\nUse rooted TD-DFT approach? (y/n, default n): ").strip().lower()
        if not choice or choice == 'n':
            return None
        elif choice == 'y':
            break
        print("Please enter 'y' or 'n'.")
    
    # Build root directory list
    root_dirs = []
    for i in range(1, n_roots_needed + 1):
        root_dir = None
        for root_num, path in found_roots:
            if root_num == i:
                root_dir = path
                break
        root_dirs.append(root_dir)  # None if not found
    
    return root_dirs


def extract_root_lumo_energy(root_dir: Path, is_unrestricted: bool) -> Union[float, Tuple[float, float]]:
    """Extract LUMO energy from Root directory escf output.
    
    In a Root calculation, the optimized excited state becomes the LUMO.
    
    Returns:
        For restricted: float (LUMO energy)
        For unrestricted: Tuple[float, float] (alpha_LUMO, beta_LUMO)
    """
    # Find escf output file
    escf_files = list(root_dir.glob("escf*.out"))
    if not escf_files:
        raise ValueError(f"No escf output file found in {root_dir.name}")
    
    escf_file = escf_files[0]
    
    # Parse using TurbomoleParser
    temp_parser = TurbomoleParser(
        coord_file=str(root_dir / 'coord'),
        control_file=str(root_dir / 'control'),
        alpha_file=str(root_dir / 'alpha'),
        beta_file=str(root_dir / 'beta') if is_unrestricted else None
    )
    temp_parser.parse_control()
    temp_parser.parse_orbital_energies()
    
    if is_unrestricted:
        # Return alpha and beta LUMO energies
        alpha_lumo = temp_parser.alpha_orbital_energies[temp_parser.alpha_lumo_idx]
        beta_lumo = temp_parser.beta_orbital_energies[temp_parser.beta_lumo_idx]
        return alpha_lumo, beta_lumo
    else:
        # Return LUMO energy
        return temp_parser.orbital_energies[temp_parser.lumo_idx]


def build_rooted_orbital_energies_turbomole(base_parser: TurbomoleParser,
                                           root_dirs: List[Optional[Path]],
                                           is_unrestricted: bool,
                                           canonical_homo_energy=None,
                                           canonical_homo_energy_beta=None
                                           ) -> Union[List[float], Tuple[List[float], List[float]]]:
    """Build composite orbital energies using ε_HOMO_canonical + ω_i for each TD state.

    Turbomole's rpacor N reruns the TD-DFT for root N but the underlying KS
    orbital energies (in mos/alpha/beta) are ground-state values — identical to
    the base TD.  Using the KS LUMO energy from Root{i} is therefore a no-op.

    Instead we use the excitation energies ω_i parsed from the base TD escf.out
    to set ε_eff_i = ε_HOMO + ω_i, matching the Gaussian NBO7 rooted fix.

    The composite base is always base_parser.orbital_energies (which may contain
    lmos diagonal Fock elements for occupied MOs when using PM/Boys/IBO localization).
    The canonical HOMO eigenvalue must be provided via canonical_homo_energy when
    the lmos switch has replaced parser.orbital_energies, because the ε_eff formula
    requires the canonical KS HOMO eigenvalue, not the lmos diagonal element.

    Args:
        canonical_homo_energy: Canonical HOMO eigenvalue (float). Required when
            base_parser.orbital_energies has been replaced by lmos-mixed values.
        canonical_homo_energy_beta: Canonical beta HOMO eigenvalue (unrestricted only).

    Returns:
        For restricted: List[float] - composite orbital energy list
        For unrestricted: Tuple[List[float], List[float]] - (alpha_composite, beta_composite)
    """
    exc_energies = base_parser.td_excitation_energies  # ω_i in Hartree

    if is_unrestricted:
        alpha_composite = list(base_parser.alpha_orbital_energies)
        beta_composite  = list(base_parser.beta_orbital_energies)
        lumo_idx        = base_parser.alpha_lumo_idx
        # Use canonical HOMO eigenvalue if provided, else fall back to parser value
        alpha_homo_e = (canonical_homo_energy if canonical_homo_energy is not None
                        else base_parser.alpha_orbital_energies[base_parser.alpha_homo_idx])
        beta_homo_e  = (canonical_homo_energy_beta if canonical_homo_energy_beta is not None
                        else base_parser.beta_orbital_energies[base_parser.beta_homo_idx])

        for i, root_dir in enumerate(root_dirs):
            virtual_orb_idx = lumo_idx + i
            if i < len(exc_energies):
                alpha_composite[virtual_orb_idx] = alpha_homo_e + exc_energies[i]
                beta_composite[virtual_orb_idx]  = beta_homo_e  + exc_energies[i]
            elif root_dir is not None:
                try:
                    alpha_e, beta_e = extract_root_lumo_energy(root_dir, True)
                    alpha_composite[virtual_orb_idx] = alpha_e
                    beta_composite[virtual_orb_idx]  = beta_e
                except Exception as e:
                    print(f"⚠️  Warning: Could not extract energy from {root_dir.name}: {e}")

        return alpha_composite, beta_composite
    else:
        composite_energies = list(base_parser.orbital_energies)
        lumo_idx    = base_parser.lumo_idx
        # Use canonical HOMO eigenvalue if provided, else fall back to parser value
        homo_energy = (canonical_homo_energy if canonical_homo_energy is not None
                       else base_parser.orbital_energies[base_parser.homo_idx])

        for i, root_dir in enumerate(root_dirs):
            virtual_orb_idx = lumo_idx + i
            if i < len(exc_energies):
                composite_energies[virtual_orb_idx] = homo_energy + exc_energies[i]
            elif root_dir is not None:
                try:
                    composite_energies[virtual_orb_idx] = extract_root_lumo_energy(root_dir, False)
                except Exception as e:
                    print(f"⚠️  Warning: Could not extract energy from {root_dir.name}: {e}")

        return composite_energies


def build_rooted_coefficients_turbomole(base_coefficients: Dict,
                                       root_dirs: List[Optional[Path]],
                                       lumo_idx: int,
                                       is_unrestricted: bool) -> Dict:
    """Return base MO coefficients unchanged.

    Turbomole's rpacor N reruns the TD-DFT for root N but the ground-state KS
    MO coefficients (in mos/alpha/beta) are identical to the base TD run.
    Replacing LUMO+i with LUMO₀ coefficients is therefore physically incorrect.

    The rooted effect is captured entirely through state-specific energies
    (ε_HOMO + ω_i) in build_rooted_orbital_energies_turbomole.

    Returns:
        Deep copy of base_coefficients unchanged
    """
    import copy
    if is_unrestricted:
        return {'alpha': copy.deepcopy(base_coefficients['alpha']),
                'beta':  copy.deepcopy(base_coefficients['beta'])}
    else:
        return copy.deepcopy(base_coefficients)


# ============================================================================
# Output File Writing
# ============================================================================

def write_output_files(plane: str, ef, num_orbitals: int, orb_range: Tuple[int, int],
                        homo_idx: int, lumo_idx: int, results: List[Tuple[int, int, float, float]],
                        threshold: float, mol_name: str, output_dir: Path,
                        is_unrestricted: bool = False, spin_channel: str = 'alpha+beta',
                        is_td: bool = False, td_nstates: Optional[int] = None,
                        orbital_family: str = 'p_only', orbital_types: Optional[List[str]] = None,
                        use_rooted: bool = False, root_dirs: Optional[List[Optional[Path]]] = None,
                        mo_indices: Optional[List[int]] = None,
                        decompose: bool = False, active_channels: Optional[List[str]] = None):
    """Write results to .txt and .out files."""

    spin_suffix = ""
    if is_unrestricted and spin_channel in ['alpha', 'beta']:
        spin_suffix = f"_{spin_channel}"

    # .txt — backward-compatible 4-column format
    plane_output = output_dir / f"{mol_name}_{plane}{spin_suffix}.txt"
    try:
        with open(plane_output, 'w') as f:
            for a1, a2, g_rs, distance, *_ in results:
                f.write(f"{a1:3d} {a2:3d} {g_rs:15.6f} {distance:15.6f}\n")
        print(f"\n✓ Results written to {plane_output.name}")
    except IOError as e:
        print(f"\n⚠️  Could not write to {plane_output.name}: {e}")
    
    # Write summary .out file
    out_file = output_dir / f"{mol_name}_{plane}{spin_suffix}.out"
    try:
        with open(out_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write(f"YOSHIZAWA GREEN'S FUNCTION CALCULATION - {plane} PLANE\n")
            f.write(f"Turbomole Version\n")
            f.write("="*80 + "\n\n")
            
            f.write("CALCULATION PARAMETERS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Molecular system:       {mol_name}\n")
            f.write(f"Analysis plane:        {plane}\n")
            # Format orbital types properly
            if orbital_types:
                orb_str = ', '.join(orbital_types)
                if len(orbital_types) == 1:
                    f.write(f"Orbital type:          p_{orbital_types[0]}\n")
                else:
                    f.write(f"Orbital types:         {orb_str}\n")
            else:
                f.write(f"Orbital family:        {orbital_family.replace('_', '-')}\n")
            
            # Add spin channel information for unrestricted
            if is_unrestricted:
                f.write(f"Calculation type:      Unrestricted DFT\n")
                f.write(f"Spin channel:          {spin_channel}\n")
            else:
                f.write(f"Calculation type:      Restricted\n")
            
            # Add TD-DFT information if applicable
            if is_td and td_nstates:
                f.write(f"Excited state method:  TD-DFT (nstates={td_nstates})\n")
                if use_rooted:
                    f.write(f"TD approach:           Rooted state-specific\n")
                    f.write(f"                       Virtual orbitals from Root1...RootN directories\n")
            
            # Add calculation mode
            f.write(f"Calculation mode:      All atom pairs above threshold\n\n")
            
            f.write("ORBITAL INFORMATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total molecular orbitals (MOs):  {num_orbitals}\n")
            f.write(f"HOMO index (0-indexed):     {homo_idx}\n")
            f.write(f"HOMO index (1-indexed):     {homo_idx + 1}\n")
            f.write(f"LUMO index (0-indexed):     {lumo_idx}\n")
            f.write(f"LUMO index (1-indexed):     {lumo_idx + 1}\n\n")
            
            if mo_indices is not None:
                f.write("SPECIFIC MO INDICES FOR CALCULATION\n")
                f.write("-" * 80 + "\n")
                f.write(f"MO indices (0-based):       {', '.join(str(i) for i in mo_indices)}\n")
                f.write(f"Total orbitals in sum:      {len(mo_indices)}\n\n")
            else:
                f.write("ORBITAL RANGE FOR CALCULATION\n")
                f.write("-" * 80 + "\n")
                f.write(f"Start orbital (0-indexed):  {orb_range[0]}\n")
                f.write(f"Start orbital (1-indexed):  {orb_range[0] + 1}\n")
                f.write(f"End orbital (0-indexed):    {orb_range[1]}\n")
                f.write(f"End orbital (1-indexed):    {orb_range[1] + 1}\n")
                f.write(f"Total orbitals in sum:      {orb_range[1] - orb_range[0] + 1}\n\n")
            
            # Add Root directory information if using rooted approach
            if use_rooted and root_dirs:
                f.write("ROOTED TD-DFT APPROACH\n")
                f.write("-" * 80 + "\n")
                n_roots_used = sum(1 for d in root_dirs if d is not None)
                f.write(f"Root directories used:      {n_roots_used}/{len(root_dirs)}\n")
                for i, root_dir in enumerate(root_dirs):
                    virt_orb = lumo_idx + i
                    if root_dir:
                        f.write(f"  Orbital {virt_orb} (LUMO+{i}):  {root_dir.name}\n")
                    else:
                        f.write(f"  Orbital {virt_orb} (LUMO+{i}):  Base TD-DFT\n")
                f.write("\n")
            
            f.write("FERMI ENERGY\n")
            f.write("-" * 80 + "\n")
            if is_unrestricted and isinstance(ef, tuple):
                f.write(f"E_F alpha (Hartree):        {ef[0]:.8f}\n")
                f.write(f"E_F alpha (eV):             {ef[0] * 27.211386:.6f}\n")
                f.write(f"E_F beta (Hartree):         {ef[1]:.8f}\n")
                f.write(f"E_F beta (eV):              {ef[1] * 27.211386:.6f}\n\n")
            else:
                f.write(f"E_F (Hartree):              {ef:.8f}\n")
                f.write(f"E_F (eV):                   {ef * 27.211386:.6f}\n\n")
            
            f.write("RESULTS\n")
            f.write("-" * 80 + "\n")
            f.write(f"G_rs threshold:                  {threshold:.6f}\n")
            f.write(f"Total atom pairs above threshold: {len(results)}\n")
            f.write(f"Output file:                {plane_output.name}\n")
            f.write("\n")
        print(f"✓ Summary written to {out_file.name}")
    except IOError as e:
        print(f"⚠️  Could not write to {out_file.name}: {e}")


if __name__ == "__main__":
    main()
