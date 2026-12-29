#!/usr/bin/env python3
"""Regression test: NBO prints NAO row and MO column indices in I4.

Past index 999 both overflow to '***', so neither can be read as an integer.
Before this was fixed, the Gaussian and ORCA readers parsed them with int() and
swallowed the failures in a bare except, silently discarding every NAO and every
MO beyond 999 -- with no warning, no error, and plausible-looking output.

This test builds synthetic NBO blocks of 1010 NAOs x 1010 MOs in both the
Gaussian and ORCA row-label flavours, and checks that:
  1. every row and every column is recovered, exactly;
  2. a desynchronised block raises RuntimeError instead of drifting silently.

Run:  python3 test_nao_index_overflow.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 1010                      # > 999 in both dimensions, so both indices overflow


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cell(r, c):
    """Value encoding (row, col) so any mis-indexing shows up as a mismatch."""
    return ((r * 7919 + c * 104729) % 19997) / 100000.0


def _synthetic(flavour):
    """Build an NBO output with N NAOs and N MOs.  5 NAOs per pseudo-atom."""
    rows = []                                    # (idx, atom, orbital, tier)
    while len(rows) < N:
        a = len(rows) // 5 + 1
        for t, tier in (("s", "Val"), ("s", "Ryd"), ("px", "Val"), ("py", "Val"), ("pz", "Val")):
            rows.append((len(rows) + 1, a, t, tier))
    rows = rows[:N]

    L = ["Job title: synthetic I4-overflow test", "",
         " NATURAL POPULATIONS:  Natural atomic orbital occupancies", "",
         "  NAO  Atom  No  lang   Type(AO)    Occupancy      Energy",
         " -------------------------------------------------------"]
    for i, a, t, tier in rows:                   # this listing is not I4-limited
        L.append(f" {i:4d}    C {a:3d}  {t:<4s}   {tier}( 2p)     1.00000       0.00000")
    L += ["", " Summary of Natural Population Analysis:", "",
          " MOs in the NAO basis:", ""]

    def idx(k):                                  # the I4 field NBO actually writes
        return f"{k:4d}" if k <= 999 else " ***"

    for c0 in range(0, N, 8):
        cols = list(range(c0 + 1, min(c0 + 8, N) + 1))
        L.append("            NAO   " + "".join(f"{idx(c):>8s}" for c in cols))
        L.append("        ---------- " + " ".join("-------" for _ in cols))
        for i, a, t, tier in rows:
            label = f"{idx(i)}."
            if flavour == "gaussian":
                head = f"{label}  C{a:<3d}({t})"
            else:
                head = f"{label}  C{a:3d}( 2{t:<3s})"
            L.append(head + "".join(f"{_cell(i, c):8.4f}" for c in cols))
        L.append("")
    L += [" NBO analysis completed", ""]
    return "\n".join(L)


def _truth(text):
    """Ground truth: re-read the block's own printed numbers, counting indices."""
    k = text.index("MOs in the NAO basis:")
    m = np.zeros((N + 1, N + 1))
    col, row, cols = 0, 0, []
    for ln in text[k:].split("\n"):
        s = ln.split()
        if s and s[0] == "NAO" and all(q.isdigit() or set(q) == {"*"} for q in s[1:]):
            n = len(s) - 1
            cols = list(range(col + 1, col + n + 1)); col += n; row = 0
            continue
        if not s or "---" in ln or ")" not in ln:
            continue
        j = next(i for i, p in enumerate(s) if ")" in p)
        row += 1
        for off, v in enumerate(s[j + 1:]):
            if off < len(cols):
                m[row, cols[off]] = float(v)
    return m


def _check(tag, extract, text, tmp):
    tmp.write_text(text)
    coeff = extract(str(tmp), N)
    truth = _truth(text)
    checked = bad = 0
    for r in range(1, N + 1):
        if (r - 1) % 5 == 1:                     # the Ryd row: dropped by design
            continue
        a = (r - 1) // 5 + 1
        t = ["s", "s", "px", "py", "pz"][(r - 1) % 5]
        assert a in coeff and t in coeff[a], f"{tag}: NAO row {r} (atom {a} {t}) missing"
        checked += 1
        if not np.allclose(coeff[a][t], truth[r, 1:N + 1], atol=0, rtol=0):
            bad += 1
    assert bad == 0, f"{tag}: {bad}/{checked} rows mis-indexed"
    print(f"  {tag}: {checked} NAO rows x {N} MO columns recovered exactly")


def main():
    tmp = HERE / "_tmp_overflow_test.out"
    try:
        print(f"synthetic NBO block: {N} NAOs x {N} MOs (both overflow I4)")
        g = _load("compute_greens_function_gaussian")
        o = _load("compute_greens_function_orca")

        _check("gaussian", g._extract_nao_coefficients_restricted, _synthetic("gaussian"), tmp)
        _check("orca", o._extract_nao_coefficients_orca_restricted, _synthetic("orca"), tmp)

        # a desynchronised block must fail loudly, not drift
        text = _synthetic("orca").split("\n")
        dropped = [l for l in text if not l.startswith("   7.  C")]
        tmp.write_text("\n".join(dropped))
        try:
            o._extract_nao_coefficients_orca_restricted(str(tmp), N)
        except RuntimeError as e:
            print(f"  guard: desynchronised block raises RuntimeError -- {e}")
        else:
            print("  guard: FAILED -- no error raised on a desynchronised block")
            return 1
        print("\nOK")
        return 0
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
