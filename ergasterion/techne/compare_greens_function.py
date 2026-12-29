#!/usr/bin/env python3
"""
Compare Green's Function (G_rs) Values: Multiwfn vs Gaussian vs ORCA

Compares G_rs results from up to three sources:
  1. Multiwfn (reference)
  2. Gaussian (compute_greens_function_latest.py)
  3. ORCA (compute_greens_function_orca.py)

Input files are plain text with format:
  atom1  atom2  G_rs  distance

Usage:
    python compare_greens_function.py  (interactive)
    python compare_greens_function.py --multiwfn XY.txt --gaussian gaussian_*.txt --orca orca_*.txt

Both alpha and beta spin channels should be compared separately for unrestricted calculations.
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
import math


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class GrsEntry:
    """One G_rs value for an atom pair."""
    atom1: int
    atom2: int
    g_rs: float
    distance: float

    @property
    def pair_key(self) -> Tuple[int, int]:
        """Canonical pair key (smaller index first)."""
        return (min(self.atom1, self.atom2), max(self.atom1, self.atom2))


@dataclass
class GrsDataset:
    """All G_rs values from one source."""
    label: str
    filename: str
    entries: Dict[Tuple[int, int], GrsEntry] = field(default_factory=dict)

    @property
    def num_pairs(self) -> int:
        return len(self.entries)

    def get(self, pair: Tuple[int, int]) -> Optional[GrsEntry]:
        return self.entries.get(pair)


# =============================================================================
# Parsing
# =============================================================================

def parse_grs_file(filepath: str, label: str) -> GrsDataset:
    """Parse a G_rs results text file.

    Format: atom1  atom2  G_rs  distance
    """
    dataset = GrsDataset(label=label, filename=Path(filepath).name)
    path = Path(filepath)

    if not path.exists():
        print(f"  ⚠️  File not found: {filepath}")
        return dataset

    if path.stat().st_size == 0:
        print(f"  ⚠️  File is empty: {filepath}")
        return dataset

    with open(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                atom1 = int(parts[0])
                atom2 = int(parts[1])
                g_rs = float(parts[2])
                distance = float(parts[3])
                entry = GrsEntry(atom1, atom2, g_rs, distance)
                key = entry.pair_key
                if key in dataset.entries:
                    print(f"  ⚠️  Duplicate pair ({atom1}, {atom2}) at line {line_num}, overwriting")
                dataset.entries[key] = entry
            except (ValueError, IndexError):
                continue

    print(f"  ✓ {label}: {dataset.num_pairs} atom pairs from {dataset.filename}")
    return dataset


# =============================================================================
# Ranking Analysis
# =============================================================================

def compute_spearman_rank_correlation(reference: GrsDataset, dataset: GrsDataset,
                                      common_pairs: List[Tuple[int, int]]) -> float:
    """Compute Spearman's rank correlation coefficient for G_rs ordering.
    
    Returns correlation coefficient in range [-1, 1]:
      1.0  = perfect agreement in ranking
      0.0  = no correlation
     -1.0  = perfect inverse ranking
    """
    if len(common_pairs) < 2:
        return 0.0
    
    # Get |G_rs| values for ranking (use absolute value)
    ref_values = [abs(reference.get(p).g_rs) for p in common_pairs]
    ds_values = [abs(dataset.get(p).g_rs) for p in common_pairs]
    
    # Compute ranks (higher |G_rs| = lower rank number, i.e., rank 1 is strongest)
    ref_ranks = _compute_ranks(ref_values)
    ds_ranks = _compute_ranks(ds_values)
    
    # Spearman correlation formula
    n = len(common_pairs)
    d_squared_sum = sum((ref_ranks[i] - ds_ranks[i])**2 for i in range(n))
    
    if n == 1:
        return 1.0
    
    rho = 1 - (6 * d_squared_sum) / (n * (n**2 - 1))
    return rho


def _compute_ranks(values: List[float]) -> List[float]:
    """Compute ranks for a list of values (higher value = lower rank number).
    
    Handles ties by assigning average rank.
    """
    n = len(values)
    # Create list of (value, original_index)
    indexed = [(val, i) for i, val in enumerate(values)]
    # Sort by value descending (highest first)
    indexed.sort(key=lambda x: x[0], reverse=True)
    
    # Assign ranks with tie handling
    ranks = [0.0] * n
    i = 0
    while i < n:
        # Find all tied values
        j = i
        while j < n and indexed[j][0] == indexed[i][0]:
            j += 1
        # Assign average rank to all tied values
        avg_rank = (i + j + 1) / 2.0  # +1 because ranks are 1-indexed
        for k in range(i, j):
            original_idx = indexed[k][1]
            ranks[original_idx] = avg_rank
        i = j
    
    return ranks


def analyze_top_pairs_agreement(reference: GrsDataset, dataset: GrsDataset,
                                common_pairs: List[Tuple[int, int]],
                                top_n_values: List[int] = [5, 10, 20]) -> Dict[int, Dict[str, any]]:
    """Analyze agreement in top-N pairs by |G_rs| magnitude.
    
    Returns dict mapping top_n -> {agreement metrics}.
    """
    results = {}
    
    # Sort pairs by |G_rs| in each dataset
    ref_sorted = sorted(common_pairs, key=lambda p: abs(reference.get(p).g_rs), reverse=True)
    ds_sorted = sorted(common_pairs, key=lambda p: abs(dataset.get(p).g_rs), reverse=True)
    
    for top_n in top_n_values:
        if top_n > len(common_pairs):
            continue
        
        ref_top_n = set(ref_sorted[:top_n])
        ds_top_n = set(ds_sorted[:top_n])
        
        overlap = len(ref_top_n & ds_top_n)
        only_ref = ref_top_n - ds_top_n
        only_ds = ds_top_n - ref_top_n
        
        results[top_n] = {
            'overlap': overlap,
            'agreement_pct': (overlap / top_n) * 100.0,
            'only_ref': sorted(only_ref),
            'only_ds': sorted(only_ds),
        }
    
    return results


# =============================================================================
# Comparison
# =============================================================================

def compare_datasets(reference: GrsDataset,
                     datasets: List[GrsDataset],
                     tolerance: float = 0.01,
                     output_file: Optional[str] = None,
                     top_n_pairs: Optional[int] = None) -> bool:
    """Compare G_rs values across datasets against a reference.

    Args:
        top_n_pairs: If set, only compare the top N pairs by |G_rs| from
                     the reference dataset.  Useful for focusing validation
                     on the physically most significant pathways.

    Returns True if all comparisons are within tolerance.
    """
    lines: List[str] = []

    def report(line: str = ""):
        print(line)
        lines.append(line)

    report("=" * 90)
    report("GREEN'S FUNCTION (G_rs) COMPARISON REPORT")
    report("=" * 90)

    # --- Section 1: File summary ---
    report(f"\n{'─' * 90}")
    report("1. INPUT FILES")
    report(f"{'─' * 90}")
    report(f"  Reference:  {reference.filename:<45s} ({reference.num_pairs} pairs)")
    for ds in datasets:
        report(f"  {ds.label + ':':12s} {ds.filename:<45s} ({ds.num_pairs} pairs)")

    # Collect all unique pairs across all sources
    all_pairs = set(reference.entries.keys())
    for ds in datasets:
        all_pairs.update(ds.entries.keys())
    all_pairs = sorted(all_pairs)

    report(f"\n  Total unique atom pairs across all files: {len(all_pairs)}")

    # --- Section 2: Coverage analysis ---
    report(f"\n{'─' * 90}")
    report("2. COVERAGE ANALYSIS")
    report(f"{'─' * 90}")

    all_sources = [reference] + datasets
    for ds in all_sources:
        in_ref = sum(1 for p in ds.entries if p in reference.entries)
        extra = ds.num_pairs - in_ref
        missing = sum(1 for p in reference.entries if p not in ds.entries)
        report(f"  {ds.label}:")
        report(f"    Pairs in common with reference: {in_ref}/{reference.num_pairs}")
        if extra > 0:
            report(f"    Extra pairs (not in reference): {extra}")
        if missing > 0:
            report(f"    Missing pairs (in reference):   {missing}")

    # --- Section 3: Per-dataset comparison vs reference ---
    overall_pass = True

    for ds in datasets:
        report(f"\n{'─' * 90}")
        report(f"3. {ds.label.upper()} vs {reference.label.upper()}")
        report(f"{'─' * 90}")

        common_pairs = sorted(set(reference.entries.keys()) & set(ds.entries.keys()))

        # Limit to top N pairs by |G_rs| from reference
        if top_n_pairs is not None and len(common_pairs) > top_n_pairs:
            common_pairs = sorted(
                common_pairs,
                key=lambda p: abs(reference.get(p).g_rs),
                reverse=True,
            )[:top_n_pairs]
            report(f"  (Limited to top {top_n_pairs} pairs by |G_rs| from reference)")

        if not common_pairs:
            report(f"  ✗ No common atom pairs — cannot compare!")
            report(f"    {ds.label} has {ds.num_pairs} pairs, reference has {reference.num_pairs}")
            if ds.num_pairs == 0:
                report(f"    {ds.label} file is empty — the G_rs computation produced no results.")
            overall_pass = False
            continue

        # Compute differences
        diffs = []
        for pair in common_pairs:
            ref_entry = reference.get(pair)
            ds_entry = ds.get(pair)
            abs_diff = abs(ref_entry.g_rs - ds_entry.g_rs)
            if abs(ref_entry.g_rs) > 1e-10:
                rel_diff = abs_diff / abs(ref_entry.g_rs) * 100.0
            else:
                rel_diff = 0.0
            dist_diff = abs(ref_entry.distance - ds_entry.distance)
            diffs.append((pair, ref_entry, ds_entry, abs_diff, rel_diff, dist_diff))

        g_abs_diffs = [d[3] for d in diffs]
        g_rel_diffs = [d[4] for d in diffs]
        dist_diffs = [d[5] for d in diffs]
        exceed_tol = sum(1 for d in g_abs_diffs if d > tolerance)

        report(f"  Common pairs: {len(common_pairs)}")
        report(f"  G_rs absolute differences:")
        report(f"    max:  {max(g_abs_diffs):.6f}")
        report(f"    mean: {sum(g_abs_diffs)/len(g_abs_diffs):.6f}")
        report(f"    pairs exceeding tolerance ({tolerance}): {exceed_tol}/{len(common_pairs)}")
        report(f"  G_rs relative differences:")
        report(f"    max:  {max(g_rel_diffs):.4f}%")
        report(f"    mean: {sum(g_rel_diffs)/len(g_rel_diffs):.4f}%")
        report(f"  Distance differences:")
        report(f"    max:  {max(dist_diffs):.6f} Å")

        # Missing / extra
        missing_from_ds = sorted(set(reference.entries.keys()) - set(ds.entries.keys()))
        extra_in_ds = sorted(set(ds.entries.keys()) - set(reference.entries.keys()))

        if missing_from_ds:
            report(f"\n  Pairs in reference but MISSING from {ds.label}: {len(missing_from_ds)}")
            for pair in missing_from_ds:
                ref_e = reference.get(pair)
                report(f"    ({pair[0]:2d}, {pair[1]:2d})  G_rs={ref_e.g_rs:12.6f}  dist={ref_e.distance:.6f}")

        if extra_in_ds:
            report(f"\n  Extra pairs in {ds.label} (not in reference): {len(extra_in_ds)}")
            for pair in extra_in_ds:
                ds_e = ds.get(pair)
                report(f"    ({pair[0]:2d}, {pair[1]:2d})  G_rs={ds_e.g_rs:12.6f}  dist={ds_e.distance:.6f}")

        # Top differences
        diffs_sorted = sorted(diffs, key=lambda d: d[3], reverse=True)
        top_n = min(10, len(diffs_sorted))
        if top_n > 0 and max(g_abs_diffs) > 0:
            report(f"\n  Top {top_n} largest G_rs differences:")
            report(f"  {'Pair':<10s} {'Reference':>12s} {ds.label:>12s} {'|Δ|':>10s} {'Δ%':>8s}")
            report(f"  {'-'*52}")
            for pair, ref_e, ds_e, abs_d, rel_d, _ in diffs_sorted[:top_n]:
                report(f"  ({pair[0]:2d},{pair[1]:2d})   {ref_e.g_rs:12.6f} {ds_e.g_rs:12.6f} {abs_d:10.6f} {rel_d:7.3f}%")

        # --- Ordering/Ranking Analysis ---
        report(f"\n  {'─' * 86}")
        report(f"  ORDERING ANALYSIS: Do both methods rank pathways similarly?")
        report(f"  {'─' * 86}")
        
        # Spearman rank correlation
        spearman_rho = compute_spearman_rank_correlation(reference, ds, common_pairs)
        report(f"  Spearman rank correlation: {spearman_rho:.4f}")
        if spearman_rho >= 0.9:
            report(f"    ✓ Excellent agreement in pathway ranking")
        elif spearman_rho >= 0.7:
            report(f"    ✓ Good agreement in pathway ranking")
        elif spearman_rho >= 0.5:
            report(f"    ⚠️  Moderate agreement in pathway ranking")
        else:
            report(f"    ✗ Poor agreement in pathway ranking")
        
        # Top-N agreement analysis
        top_n_vals = [5, 10, 20, 50]
        top_n_analysis = analyze_top_pairs_agreement(reference, ds, common_pairs, top_n_vals)
        
        if top_n_analysis:
            report(f"\n  Agreement in top-N strongest pathways (by |G_rs|):")
            for top_n in sorted(top_n_analysis.keys()):
                result = top_n_analysis[top_n]
                overlap = result['overlap']
                pct = result['agreement_pct']
                report(f"    Top-{top_n:2d}: {overlap:2d}/{top_n} pairs match ({pct:5.1f}%)")
            
            # Show detailed disagreements for top-10
            if 10 in top_n_analysis:
                result = top_n_analysis[10]
                if result['only_ref'] or result['only_ds']:
                    report(f"\n  Top-10 disagreements:")
                    if result['only_ref']:
                        report(f"    In reference top-10 but NOT in {ds.label} top-10:")
                        for pair in result['only_ref']:
                            ref_e = reference.get(pair)
                            ds_e = ds.get(pair)
                            # Find rank in ds
                            ds_sorted = sorted(common_pairs, key=lambda p: abs(ds.get(p).g_rs), reverse=True)
                            ds_rank = ds_sorted.index(pair) + 1
                            report(f"      ({pair[0]:2d},{pair[1]:2d}): ref G_rs={ref_e.g_rs:10.6f} (rank 1-10), {ds.label} rank={ds_rank}")
                    
                    if result['only_ds']:
                        report(f"    In {ds.label} top-10 but NOT in reference top-10:")
                        for pair in result['only_ds']:
                            ref_e = reference.get(pair)
                            ds_e = ds.get(pair)
                            # Find rank in ref
                            ref_sorted = sorted(common_pairs, key=lambda p: abs(reference.get(p).g_rs), reverse=True)
                            ref_rank = ref_sorted.index(pair) + 1
                            report(f"      ({pair[0]:2d},{pair[1]:2d}): {ds.label} G_rs={ds_e.g_rs:10.6f} (rank 1-10), ref rank={ref_rank}")
        
        # Verdict
        if exceed_tol == 0:
            report(f"\n  Verdict: [PASS] All G_rs values match within tolerance {tolerance}")
        else:
            report(f"\n  Verdict: [WARN] {exceed_tol} pairs exceed tolerance {tolerance}")
            overall_pass = False

    # --- Section 4: Side-by-side table (reference pairs only) ---
    report(f"\n{'─' * 90}")
    report(f"4. SIDE-BY-SIDE COMPARISON (reference pairs)")
    report(f"{'─' * 90}")

    # Build header
    header_parts = [f"{'Pair':<10s}", f"{'Dist':>8s}", f"{reference.label:>12s}"]
    for ds in datasets:
        header_parts.append(f"{ds.label:>12s}")
        header_parts.append(f"{'Δ':>10s}")
    report("  " + " ".join(header_parts))
    report("  " + "-" * (10 + 8 + 12 + sum(22 for _ in datasets) + len(datasets) + 2))

    ref_pairs = sorted(reference.entries.keys(),
                       key=lambda p: abs(reference.entries[p].g_rs), reverse=True)
    for pair in ref_pairs:
        ref_e = reference.get(pair)
        row = f"  ({pair[0]:2d},{pair[1]:2d})   {ref_e.distance:8.4f} {ref_e.g_rs:12.6f}"
        for ds in datasets:
            ds_e = ds.get(pair)
            if ds_e is not None:
                diff = ds_e.g_rs - ref_e.g_rs
                row += f" {ds_e.g_rs:12.6f} {diff:+10.6f}"
            else:
                row += f" {'---':>12s} {'---':>10s}"
        report(row)

    # --- Section 5: Overall verdict ---
    report(f"\n{'=' * 90}")
    report("OVERALL VERDICT")
    report(f"{'=' * 90}")

    empty_datasets = [ds for ds in datasets if ds.num_pairs == 0]
    if empty_datasets:
        labels = ", ".join(ds.label for ds in empty_datasets)
        report(f"  ✗ FAIL: {labels} produced no G_rs results.")
        report(f"  The G_rs computation needs debugging for these programs.")
        overall_pass = False
    elif overall_pass:
        report(f"  ✓ PASS: All G_rs values are consistent within tolerance.")
    else:
        report(f"  ⚠️  WARN: Some G_rs values differ beyond tolerance.")
        report(f"  Review the per-source breakdowns above.")

    report(f"{'=' * 90}\n")

    # Write output file
    if output_file:
        try:
            with open(output_file, 'w') as f:
                f.write('\n'.join(lines) + '\n')
            print(f"✓ Report written to: {output_file}")
        except IOError as e:
            print(f"⚠️  Could not write output file: {e}")

    return overall_pass


# =============================================================================
# Interactive mode
# =============================================================================

def select_files_interactive() -> Tuple[str, List[Tuple[str, str]], float, str]:
    """Interactive file selection.

    Returns: (reference_file, [(label, filepath), ...], tolerance, output_file)
    """
    base_dir = Path.cwd()

    print("\n" + "=" * 70)
    print("GREEN'S FUNCTION (G_rs) COMPARISON TOOL")
    print("Interactive File Selection")
    print("=" * 70)
    print(f"\nCurrent directory: {base_dir}")
    print(f"\nThis tool compares G_rs values from different programs:")
    print(f"  • Multiwfn reference files (e.g. XY.txt, YZ.txt)")
    print(f"  • Gaussian output (gaussian_*.txt from compute_greens_function_latest.py)")
    print(f"  • ORCA output (orca_*.txt from compute_greens_function_orca.py)")
    print(f"\nExpected file format: atom1  atom2  G_rs  distance")

    # Find candidate files
    txt_files = sorted(base_dir.glob("*.txt"))
    # Filter out summary files and non-G_rs files
    candidates = [f for f in txt_files
                  if not f.name.endswith('_summary.txt')
                  and f.name not in ('XY.txt', 'YZ.txt', 'XZ.txt')  # Show separately
                  and f.stat().st_size < 100000  # Skip very large files
                  and not f.name.startswith('NAO_compare')]

    # Separate reference files
    ref_files = [f for f in txt_files if f.name in ('XY.txt', 'YZ.txt', 'XZ.txt')]
    gaussian_files = [f for f in candidates if f.name.startswith('gaussian_')]
    orca_files = [f for f in candidates if f.name.startswith('orca_')]
    other_files = [f for f in candidates
                   if not f.name.startswith('gaussian_')
                   and not f.name.startswith('orca_')]

    all_files = ref_files + gaussian_files + orca_files + other_files
    if not all_files:
        print("\n✗ No suitable .txt files found in current directory.")
        sys.exit(1)

    print(f"\nAvailable G_rs result files:")
    for i, f in enumerate(all_files, 1):
        size_kb = f.stat().st_size / 1024
        tag = ""
        if f.name in ('XY.txt', 'YZ.txt', 'XZ.txt'):
            tag = " [Multiwfn]"
        elif f.name.startswith('gaussian_'):
            tag = " [Gaussian]"
        elif f.name.startswith('orca_'):
            tag = " [ORCA]"
        print(f"  {i}) {f.name}  ({size_kb:.1f} KB){tag}")

    # Select reference file
    while True:
        choice = input("\nSelect REFERENCE file (Multiwfn), enter number or filename: ").strip()
        ref_file = _resolve_file_choice(choice, all_files)
        if ref_file:
            print(f"✓ Reference: {ref_file.name}")
            break
        print("✗ Invalid selection. Try again.")

    # Select comparison files
    comp_files = []
    print(f"\nNow select files to compare against the reference.")
    print(f"Enter file numbers/names one at a time. Type 'done' when finished.\n")

    source_labels = {'gaussian': 'Gaussian', 'orca': 'ORCA'}
    while True:
        choice = input(f"Add comparison file (or 'done'): ").strip()
        if choice.lower() == 'done':
            if not comp_files:
                print("✗ Need at least one comparison file.")
                continue
            break
        f = _resolve_file_choice(choice, all_files)
        if f:
            if f == ref_file:
                print("✗ Cannot compare reference with itself.")
                continue
            # Auto-detect label
            if f.name.startswith('gaussian_'):
                label = 'Gaussian'
            elif f.name.startswith('orca_'):
                label = 'ORCA'
            else:
                label = input(f"  Label for {f.name} (e.g. Gaussian, ORCA): ").strip() or f.stem
            comp_files.append((label, str(f)))
            print(f"  ✓ Added: {f.name} as {label}")
        else:
            print("  ✗ Invalid selection. Try again.")

    # Tolerance
    print(f"\nTOLERANCE for G_rs differences:")
    print(f"  1) 0.1   (relaxed)")
    print(f"  2) 0.01  (standard — default)")
    print(f"  3) 0.001 (strict)")
    print(f"  4) Custom value")

    while True:
        choice = input("\nSelect tolerance (1-4, default 2): ").strip()
        if not choice or choice == '2':
            tolerance = 0.01
            break
        elif choice == '1':
            tolerance = 0.1
            break
        elif choice == '3':
            tolerance = 0.001
            break
        elif choice == '4':
            try:
                tolerance = float(input("Enter custom tolerance: ").strip())
                break
            except ValueError:
                print("✗ Invalid number.")
        else:
            print("✗ Enter 1, 2, 3, or 4.")
    print(f"✓ Tolerance: {tolerance}")

    # Output file
    ref_stem = Path(ref_file).stem
    default_output = f"Grs_comparison_{ref_stem}.diag"
    print(f"\nDiagnostic output file (default: {default_output})")
    out_input = input("Press Enter to accept, or type a filename: ").strip()
    output_file = out_input if out_input else default_output
    print(f"✓ Output file: {output_file}")

    return str(ref_file), comp_files, tolerance, output_file


def _resolve_file_choice(choice: str, files: List[Path]) -> Optional[Path]:
    """Resolve a user choice (number or filename) to a file path."""
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(files):
            return files[idx]
    except ValueError:
        pass
    for f in files:
        if choice.lower() in f.name.lower():
            return f
    return None


# =============================================================================
# Main
# =============================================================================

def main():
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(
            description="Compare G_rs values from Multiwfn, Gaussian, and ORCA.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""Examples:
  # Compare all three
  python compare_greens_function.py --multiwfn XY.txt --gaussian gaussian_mol_XY.txt --orca orca_mol_XY.txt

  # Compare just Gaussian vs Multiwfn
  python compare_greens_function.py --multiwfn XY.txt --gaussian gaussian_mol_XY.txt

  # Custom tolerance
  python compare_greens_function.py --multiwfn XY.txt --gaussian g.txt --orca o.txt --tolerance 0.001
""",
        )
        parser.add_argument('--multiwfn', required=True, help='Reference Multiwfn G_rs file')
        parser.add_argument('--gaussian', help='Gaussian G_rs file')
        parser.add_argument('--orca', help='ORCA G_rs file')
        parser.add_argument('--tolerance', type=float, default=0.01, help='Tolerance (default: 0.01)')
        parser.add_argument('--top-n-pairs', type=int, default=None,
                            help='Limit comparison to top N pairs by |G_rs| from reference')
        parser.add_argument('--output', '-o', type=str, default=None, help='Output diagnostic file')

        args = parser.parse_args()
        ref_file = args.multiwfn
        comp_files = []
        if args.gaussian:
            comp_files.append(('Gaussian', args.gaussian))
        if args.orca:
            comp_files.append(('ORCA', args.orca))
        if not comp_files:
            parser.error("Provide at least one of --gaussian or --orca")
        tolerance = args.tolerance
        top_n_pairs = args.top_n_pairs
        if args.output:
            output_file = args.output
        else:
            output_file = f"Grs_comparison_{Path(ref_file).stem}.diag"
    else:
        try:
            ref_file, comp_files, tolerance, output_file = select_files_interactive()
            top_n_pairs = None
        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
            sys.exit(0)

    # Validate files
    if not Path(ref_file).exists():
        print(f"ERROR: Reference file not found: {ref_file}")
        sys.exit(1)

    # Parse files
    print(f"\nParsing input files...")
    reference = parse_grs_file(ref_file, "Multiwfn")
    datasets = []
    for label, filepath in comp_files:
        ds = parse_grs_file(filepath, label)
        datasets.append(ds)

    if reference.num_pairs == 0:
        print(f"\nERROR: Reference file has no data. Cannot compare.")
        sys.exit(1)

    # Compare
    print()
    success = compare_datasets(reference, datasets, tolerance, output_file,
                               top_n_pairs=top_n_pairs)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
