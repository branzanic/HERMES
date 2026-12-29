#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║  PSYCHOPOMPOS — The Electron Pathway Router for HERMES             ║
║  Ψυχοπομπός: Guide of electrons through the molecular bridge       ║
║                                                                     ║
║  Reads HERMES G_rs output files and traces optimal electron         ║
║  transfer pathways from source to target atoms using spectral       ║
║  conductance weights.                                               ║
║                                                                     ║
║  A. M. V. Branzanic & C. (Claude) · 2025–26                        ║
╚══════════════════════════════════════════════════════════════════════╝

Hermes was the psychopomp who guided souls through the underworld.
Here, Psychopompos guides electrons through the molecular bridge.
HERMES computes the spectral weights; Psychopompos traces the routes.

Usage:
    python psychopompos.py <grs_directory> --source 1-5 --target 20-25
    python psychopompos.py <grs_directory> --source 42 --target 108 --pdb protein.pdb
    python psychopompos.py <grs_directory> --source 1 --target 30 --top 10 --output report

Replaces the original 11-script eRoutes pipeline (March 2025) with a
single unified program.
"""

import argparse
import heapq
import math
import logging
import os
import random
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

# ── Logging ─────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("psychopompos")

# ── Constants ───────────────────────────────────────────────────────

PLANES = ("XY", "YZ", "XZ")
# Every plane label Psychopompos knows how to discover and report on.
ALL_PLANES = ("XY", "YZ", "XZ", "SHELL_SUM", "axis")

# SHELL_SUM was called P_SUM until 2026-09-17, from a time when the orbital
# family was p-only. Result files written before the rename are named
# *_P_SUM.txt and carry "P_SUM" in their headers; several hundred exist across
# Benchmark/. The old spelling is accepted wherever a plane is named, and
# discovery falls back to it, so those files remain readable. Nothing writes
# it any more.
LEGACY_PLANE_ALIASES = {"P_SUM": "SHELL_SUM"}


def canonical_plane(name: str) -> str:
    """Map a legacy plane spelling onto its current one."""
    return LEGACY_PLANE_ALIASES.get(name, name)

# Planes that are recognised but NOT routed unless the user names them.
# SHELL_SUM is Sum_type |G_rs| -- the absolute value is taken per angular component
# before summing, which makes it phase-robust (hence useful as a cross-framework
# checksum) and destroys rotation invariance (|x|+|y|+|z| is an L1 norm, not a
# trace). Routing on it is the same category of error as routing on a SUMMED
# graph, which is deliberately not built here (see the note in main()): the
# walker would be following a validation artefact, not a coupling.
DEFAULT_EXCLUDED_PLANES = ("SHELL_SUM",)

SHELL_SUM_WARNING = (
    "SHELL_SUM routing requested. SHELL_SUM is Sum_type |G_rs|, a phase-robust VALIDATION "
    "CHECKSUM: it is NOT rotation-invariant and NOT physical coupling data. "
    "Pathways traced on it are not physically meaningful. Use XY/YZ/XZ, or "
    "'--planes axis' with axis G_rs files, for transport conclusions."
)
INF = float("inf")

# Conductance thresholds for display colouring
COND_HIGH = 1e-2
COND_MED  = 1e-4

# ── Data classes ────────────────────────────────────────────────────

@dataclass
class AtomInfo:
    """PDB atom annotation."""
    atom_id:    int
    atom_name:  str   = ""
    res_name:   str   = ""
    chain_id:   str   = ""
    res_number: int   = 0
    element:    str   = ""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    @property
    def label(self) -> str:
        if self.res_name:
            return f"{self.atom_id}({self.atom_name}:{self.res_name}{self.res_number})"
        return str(self.atom_id)

    @property
    def short_label(self) -> str:
        if self.res_name:
            return f"{self.atom_name}:{self.res_name}{self.res_number}"
        return str(self.atom_id)


@dataclass
class Edge:
    """A conductance edge between two atoms."""
    atom_i:      int
    atom_j:      int
    grs:         float
    distance:    float

    @property
    def pair(self) -> Tuple[int, int]:
        return (min(self.atom_i, self.atom_j), max(self.atom_i, self.atom_j))


@dataclass
class PathStep:
    """One step along an electron transfer pathway."""
    atom:        int
    grs:         float     # G_rs for this hop (1.0 for start)
    distance:    float     # distance for this hop (0.0 for start)
    cum_score:   float     # cumulative pathway score up to here
    cum_dist:    float     # cumulative distance
    sigma:       Optional[float] = None  # axis-projected σ (head-on, m=0)
    pi:          Optional[float] = None  # axis-projected π (sideways, |m|=1)
    delta:       Optional[float] = None  # axis-projected δ (face-on, |m|=2)


@dataclass
class Pathway:
    """A complete electron transfer pathway."""
    source:      int
    target:      int
    steps:       List[PathStep]
    plane:       str
    rank:        int = 0
    waypoints:   List[int] = field(default_factory=list)  # intermediate atoms (if via routing)

    @property
    def n_hops(self) -> int:
        return len(self.steps) - 1

    @property
    def total_score(self) -> float:
        return self.steps[-1].cum_score if self.steps else 0.0

    @property
    def total_distance(self) -> float:
        return self.steps[-1].cum_dist if self.steps else 0.0

    @property
    def atoms(self) -> List[int]:
        return [s.atom for s in self.steps]

    def arrow_str(self, atom_info: Optional[Dict[int, AtomInfo]] = None) -> str:
        if atom_info:
            return " → ".join(atom_info.get(a, AtomInfo(a)).label for a in self.atoms)
        return " → ".join(str(a) for a in self.atoms)


# ── Parsers ─────────────────────────────────────────────────────────

def parse_atom_range(spec: str) -> List[int]:
    """Parse atom specification: '1-5 7 9-11' → [1,2,3,4,5,7,9,10,11]."""
    atoms = []
    for token in spec.replace(",", " ").split():
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            try:
                a, b = int(parts[0]), int(parts[1])
                atoms.extend(range(a, b + 1))
            except ValueError:
                log.warning("Cannot parse atom range '%s' — skipping", token)
        else:
            try:
                atoms.append(int(token))
            except ValueError:
                log.warning("Cannot parse atom '%s' — skipping", token)
    return sorted(set(atoms))


def parse_grs_file(filepath: str) -> List[Edge]:
    """
    Parse a HERMES G_rs output file.

    Format (headerless, whitespace-separated):
        atom_i  atom_j  G_rs_value  distance
    """
    edges = []
    with open(filepath, "r") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                i    = int(parts[0])
                j    = int(parts[1])
                grs  = float(parts[2])
                dist = float(parts[3]) if len(parts) >= 4 else 0.0
                edges.append(Edge(i, j, grs, dist))
            except (ValueError, IndexError):
                log.debug("Skipping malformed line %d in %s: %s",
                          line_no, filepath, line)
    return edges


def discover_grs_files(directory: str, spin: str = None) -> Dict[str, str]:
    """
    Auto-discover HERMES G_rs files in a directory.

    Looks for files ending in _XY.txt, _YZ.txt, _XZ.txt.
    Also handles spin-labeled files: _XY_alpha.txt, _XY_beta.txt.
    If spin is specified ('alpha' or 'beta'), prefer spin-labeled files.
    Returns dict: plane → filepath.
    """
    found = {}
    dirpath = Path(directory)
    for plane in ALL_PLANES:
        candidates = []
        # Try the current spelling first and the pre-2026-09-17 spelling second, so
        # a freshly written file always beats a legacy one. Within each spelling:
        # the requested spin, then the plain name, then either spin channel. The
        # spin sweep has to be repeated per spelling -- doing it once on `plane`
        # alone silently loses legacy *_P_SUM_{alpha,beta}.txt when no --spin is
        # given, while still finding *_XY_alpha.txt, so the plane set comes back
        # quietly incomplete instead of failing.
        legacy_names = tuple(lg for lg, cur in LEGACY_PLANE_ALIASES.items() if cur == plane)
        for label in (plane,) + legacy_names:
            patterns = ([f"*_{label}_{spin}.txt"] if spin else []) \
                       + [f"*_{label}.txt"] \
                       + [f"*_{label}_{sp}.txt" for sp in ("alpha", "beta")]
            for pat in patterns:
                candidates = sorted(dirpath.glob(pat))
                if not candidates:
                    continue
                if label != plane:
                    log.info("Discovered %s from legacy %s file %s",
                             plane, label, candidates[0].name)
                if not spin:
                    for sp in ("alpha", "beta"):
                        if pat.endswith(f"_{sp}.txt"):
                            log.info("Using %s spin channel for %s", sp, plane)
                break
            if candidates:
                break
        if candidates:
            found[plane] = str(candidates[0])
            if len(candidates) > 1:
                log.info("Multiple %s files found — using %s", plane, candidates[0].name)
    return found


def parse_pdb(filepath: str) -> Dict[int, AtomInfo]:
    """Parse a PDB file and return atom info indexed by atom serial number."""
    atoms = {}
    with open(filepath, "r") as f:
        for line in f:
            rec = line[:6].strip()
            if rec not in ("ATOM", "HETATM"):
                continue
            try:
                serial   = int(line[6:11])
                name     = line[12:16].strip()
                res_name = line[17:20].strip()
                chain    = line[21:22].strip()
                res_num  = int(line[22:26])
                x        = float(line[30:38])
                y        = float(line[38:46])
                z        = float(line[46:54])
                element  = line[76:78].strip() if len(line) >= 78 else ""
                atoms[serial] = AtomInfo(
                    atom_id=serial, atom_name=name, res_name=res_name,
                    chain_id=chain, res_number=res_num, element=element,
                    x=x, y=y, z=z,
                )
            except (ValueError, IndexError):
                continue
    return atoms


# ── Molecular Graph ─────────────────────────────────────────────────

class MolecularGraph:
    """
    Weighted graph of atom-pair G_rs values for one analysis plane.

    Edges are bidirectional. Weights are |G_rs| (absolute conductance).
    The raw signed G_rs is preserved for interference analysis.
    """

    def __init__(self, plane: str):
        self.plane = plane
        self.adj: Dict[int, Dict[int, Edge]] = defaultdict(dict)
        self.atoms: Set[int] = set()
        self.edges: Dict[Tuple[int, int], Edge] = {}

    def add_edge(self, edge: Edge):
        pair = edge.pair
        # Keep the edge with the largest |G_rs| if duplicates exist
        if pair in self.edges and abs(self.edges[pair].grs) >= abs(edge.grs):
            return
        self.edges[pair] = edge
        self.adj[edge.atom_i][edge.atom_j] = edge
        self.adj[edge.atom_j][edge.atom_i] = edge
        self.atoms.add(edge.atom_i)
        self.atoms.add(edge.atom_j)

    def neighbours(self, atom: int) -> Dict[int, Edge]:
        return self.adj.get(atom, {})

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def subgraph_above(self, threshold: float) -> "MolecularGraph":
        """Return a new graph containing only edges with |G_rs| >= threshold."""
        sub = MolecularGraph(self.plane)
        for edge in self.edges.values():
            if abs(edge.grs) >= threshold:
                sub.add_edge(edge)
        return sub

    def distance_to_targets(self, targets: Set[int]) -> Dict[int, float]:
        """Shortest through-graph GEOMETRIC distance from each atom to the target
        set, using the inter-atomic distances recorded alongside each G_rs value.

        Deliberately not hop count. These graphs are near-complete -- an edge
        exists wherever |G_rs| clears the threshold, which at the default
        threshold of 0 is essentially every pair -- so every donor atom sits one
        BFS hop from some acceptor and a hop-count monotonicity constraint admits
        only single-hop routes. Measured on the sigma/pi benchmark: all 24
        (system, plane) pairs collapsed to 1 hop. Geometric distance restricts
        what is chemically meant -- each hop must make physical progress toward
        the acceptor -- and leaves multi-hop routes available.
        """
        dist: Dict[int, float] = {t: 0.0 for t in targets if t in self.atoms}
        pq: List[Tuple[float, int]] = [(0.0, t) for t in dist]
        heapq.heapify(pq)
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, float("inf")):
                continue
            for v, edge in self.adj.get(u, {}).items():
                nd = d + edge.distance
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    def subgraph_excluding(self, pairs: Set[Tuple[int, int]]) -> "MolecularGraph":
        """Return a new graph with the given (i, j) edge pairs removed.

        Used by k-best routing, which re-routes on progressively pruned graphs
        rather than enumerating paths -- at these densities the number of simple
        paths is not enumerable.
        """
        sub = MolecularGraph(self.plane)
        for edge in self.edges.values():
            if edge.pair in pairs:
                continue
            sub.add_edge(edge)
        return sub

    @staticmethod
    def from_edges(edges: List[Edge], plane: str) -> "MolecularGraph":
        g = MolecularGraph(plane)
        for e in edges:
            g.add_edge(e)
        return g



# ── Pathfinder ──────────────────────────────────────────────────────

# Scoring modes
SCORE_PRODUCT = "product"       # ∏|G_rs| — simple product of all steps
SCORE_BOTTLENECK = "bottleneck" # penalty: multiply only when |G_step| < running_score
SCORE_WIDEST = "widest"         # min|G_rs| along the route — the TRUE bottleneck
SCORE_LEX = "lex"               # widest, then fewest hops among the routes that tie
SCORE_SERIES = "series"         # series conductance 1/Σ(1/|G_rs|)
SCORE_PPROD = "pprod"           # length-penalised product ∏|G_rs| · e^(-mu·hops)
# SCORE_WIDEST, SCORE_LEX and SCORE_SERIES are scale-invariant: they compare
# inverse energy with inverse energy, so the ranking does not depend on whether
# |G_rs| is expressed in Ha^-1 or eV^-1. They are also the only ones the router
# can optimise exactly. SCORE_PRODUCT and SCORE_BOTTLENECK are evaluated on a
# finished greedy route and are not optimised by it.
#
# EVERY score here is MAXIMISED and decreases monotonically along a route. That
# is a deliberate invariant, not a coincidence: ranking, truncation and "best
# score" labelling are hardcoded to higher-is-better in ~18 places, two of them
# in scripts outside this module. SCORE_SERIES therefore stores the series
# CONDUCTANCE 1/Σ(1/g) -- the resistors-in-series result -- and not Σ(1/g),
# which would be minimised and would rank backwards everywhere silently.


def _acc_product(running: float, g: float) -> float:
    return running * g


def _acc_bottleneck(running: float, g: float) -> float:
    return running * g if g < running else running


def _acc_widest(running: float, g: float) -> float:
    return min(running, g)


def _acc_series(running: float, g: float) -> float:
    """Series conductance: 1/G = 1/running + 1/g, in product form.

    Written as running*g/(running+g) rather than 1/(1/running + 1/g) because
    build_manual_pathways() deliberately injects grs = 0.0 for an absent edge;
    the product form yields 0.0 there, the reciprocal form raises.
    """
    total = running + g
    return 0.0 if total == 0.0 else running * g / total


# SCORE_LEX carries the same per-step value as SCORE_WIDEST -- the running
# minimum. Its tie-break on hop count is resolved by the router, so that by the
# time a Pathway exists there is nothing left for a comparator to do.
# SCORE_PPROD needs its parameter, so its accumulator is built per-Pathfinder in
# __init__ and this entry is a placeholder that is never called.
SCORE_ACCUMULATORS = {
    SCORE_PRODUCT:    _acc_product,
    SCORE_PPROD:      _acc_product,
    SCORE_BOTTLENECK: _acc_bottleneck,
    SCORE_WIDEST:     _acc_widest,
    SCORE_LEX:        _acc_widest,
    SCORE_SERIES:     _acc_series,
}
VALID_SCORES = tuple(SCORE_ACCUMULATORS)


def rank_key(pw: "Pathway", scoring: str):
    """Sort key for ranking pathways, highest first.

    Every score is maximised, so total_score leads. SCORE_LEX additionally breaks
    ties on hop count -- which is the whole point of the mode. For every other
    score the second element is constant, so the sort stays exactly as stable as
    the single-key sort it replaced and existing rankings do not move.
    """
    return (pw.total_score, -pw.n_hops if scoring == SCORE_LEX else 0)

# Walk modes
WALK_FREE = "free"              # only block previous atom; revisiting allowed
WALK_NORETURN = "noreturn"      # block all visited atoms + source group (original eRoutes)

# Routers. This is a SEPARATE axis from scoring, and conflating the two is what
# this split exists to undo: SCORE_WIDEST used to switch the algorithm as a side
# effect of naming a score, at exactly one call site, so every other route
# producer kept walking greedily while reporting an exact-sounding number.
ROUTER_GREEDY = "greedy"        # walk downhill, score the finished route
ROUTER_EXACT = "exact"          # optimise the score itself
VALID_ROUTERS = (ROUTER_GREEDY, ROUTER_EXACT)

# Scores an exact router can optimise. The others are not merely unimplemented:
#   product    -- maximising ∏g is minimising Σ-log g, whose weights are negative
#                 wherever |G|>1 (common: intra-ring couplings reach 57-79), and
#                 any cycle with product > 1 is a negative cycle, so the optimum
#                 is unbounded. Restricted to simple paths it is longest-path, NP-hard.
#   bottleneck -- whether a hop contributes depends on the whole prefix, so the
#                 best route to a node depends on how the node was reached and
#                 optimal substructure fails outright.
EXACTLY_OPTIMISABLE = frozenset({SCORE_WIDEST, SCORE_LEX, SCORE_SERIES})

# Graph filters. A filter changes the GRAPH, not the score -- a third axis,
# independent of both scoring and routing.
GRAPH_FILTER_NONE = "none"
GRAPH_FILTER_MONOTONE = "monotone"
VALID_GRAPH_FILTERS = (GRAPH_FILTER_NONE, GRAPH_FILTER_MONOTONE)

# Under the monotone filter every hop must strictly decrease the graph distance
# to the acceptor set. That makes the reachable graph ACYCLIC, and on a DAG the
# maximum-product path is solvable in O(V+E) by dynamic programming in
# topological order -- regardless of |G| > 1, because no cycle exists to be a
# negative cycle. The product score's intractability is therefore a property of
# the graph, not of the score, and this buys tractability with a physically
# statable restriction rather than an arbitrary hop cap.
#
# The price is real and must be stated wherever the result is: the restriction
# FORBIDS backward detours, and superexchange through a side group is exactly
# such a detour. A monotone route is a lower bound on the unrestricted optimum.
# On a DAG the DP handles ANY edge weights, so the mu >= log(g_max) condition
# that pprod needs on an unrestricted graph does not apply under the filter.
EXACTLY_OPTIMISABLE_MONOTONE = frozenset({SCORE_PRODUCT, SCORE_PPROD})


class Pathfinder:
    """
    Greedy electron transfer pathfinder.

    At each step, moves to the neighbour with the highest |G_rs|.
    Operates on a single analysis plane (XY, YZ, or XZ).

    Walk modes:
      free:     only the previous atom is blocked; revisiting allowed
                (shows where the electron delocalises)
      noreturn: all visited atoms blocked + source group always blocked
                (forces exploration, guarantees termination — original eRoutes)

    Scoring modes:
      product:    running_score = ∏|G_rs| over all steps
      bottleneck: running_score starts at |G₁|; subsequent steps
                  multiply only when |G_step| < running_score
      widest:     running_score = min|G_rs| along the route. Exact: with this
                  rule the route is found by find_widest_path(), not by the
                  greedy walk, so the reported path IS the optimum.
    """

    def __init__(self, graph: MolecularGraph, threshold: float = 0.0,
                 scoring: str = SCORE_PRODUCT, walk: str = WALK_NORETURN,
                 router: Optional[str] = None,
                 graph_filter: str = GRAPH_FILTER_NONE,
                 mu: float = 0.0):
        if scoring not in SCORE_ACCUMULATORS:
            raise ValueError(
                f"unknown scoring mode {scoring!r}; valid: {', '.join(VALID_SCORES)}")
        if walk not in (WALK_FREE, WALK_NORETURN):
            raise ValueError(
                f"unknown walk mode {walk!r}; valid: {WALK_FREE}, {WALK_NORETURN}")
        if router is not None and router not in VALID_ROUTERS:
            raise ValueError(
                f"unknown router {router!r}; valid: {', '.join(VALID_ROUTERS)}")
        self.graph = graph
        self.threshold = threshold
        self.scoring = scoring
        self.walk = walk
        self.mu = float(mu)
        # pprod maximises prod(g)*exp(-mu*hops): the product with a fixed cost per
        # hop. Equivalently it minimises sum(mu - log g), an ordinary shortest
        # path -- but only with NON-NEGATIVE weights, i.e. only for
        # mu >= log(max |G_rs|). Below that the weights go negative and any cycle
        # of net-positive log-product is a negative cycle, exactly as for the
        # plain product. The monotone filter removes the condition by removing
        # the cycles.
        self._acc = SCORE_ACCUMULATORS[scoring]
        if scoring == SCORE_PPROD:
            _decay = math.exp(-self.mu)
            self._acc = lambda r, g: r * g * _decay
        # router=None reproduces the historical coupling exactly: 'widest' meant
        # exact, everything else meant greedy. `router` is appended last and is
        # keyword-only in practice, so existing callers -- including
        # Benchmark/BioTESTS/siroheme/make_pathway_table.py -- are unaffected.
        if graph_filter not in VALID_GRAPH_FILTERS:
            raise ValueError(
                f"unknown graph filter {graph_filter!r}; "
                f"valid: {', '.join(VALID_GRAPH_FILTERS)}")
        self.graph_filter = graph_filter
        # The monotone filter ENLARGES what can be optimised exactly: on a DAG
        # the product has no cycles to be unbounded and no longest-path hardness.
        exact_ok = set(EXACTLY_OPTIMISABLE)
        if graph_filter == GRAPH_FILTER_MONOTONE:
            exact_ok |= EXACTLY_OPTIMISABLE_MONOTONE
        elif scoring == SCORE_PPROD:
            # Admissible only if the penalty makes every -log weight non-negative.
            gmax = max((abs(e.grs) for e in graph.edges.values()), default=1.0)
            self._mu_min = math.log(gmax) if gmax > 0 else 0.0
            if self.mu >= self._mu_min:
                exact_ok.add(SCORE_PPROD)
        self._exact_ok = frozenset(exact_ok)
        self.router = router if router is not None else (
            ROUTER_EXACT if scoring in self._exact_ok else ROUTER_GREEDY)
        if self.router == ROUTER_EXACT and scoring not in self._exact_ok:
            hint = ""
            if scoring == SCORE_PPROD and graph_filter == GRAPH_FILTER_NONE:
                hint = (f" With mu={self.mu:g} the -log weights are negative "
                        f"(needs mu >= {getattr(self, '_mu_min', 0.0):.4f} = "
                        f"log max|G_rs| on this graph). Raise --hop-penalty, or use "
                        f"--graph-filter {GRAPH_FILTER_MONOTONE}, which removes "
                        f"the condition by removing the cycles.")
            elif scoring in EXACTLY_OPTIMISABLE_MONOTONE:
                hint = (f" It IS exactly optimisable under "
                        f"--graph-filter {GRAPH_FILTER_MONOTONE}, at the cost of "
                        f"forbidding routes that double back.")
            raise ValueError(
                f"scoring {scoring!r} cannot be optimised exactly on an "
                f"unrestricted graph.{hint} Use --router {ROUTER_GREEDY} to "
                f"evaluate it on a greedy route instead")

    def _update_score(self, running_score: float, abs_grs: float) -> float:
        """Apply the selected scoring rule.

        Dispatched through SCORE_ACCUMULATORS rather than an if/elif chain whose
        else-branch silently treated any unrecognised mode as 'product'. The mode
        is validated in __init__, so a KeyError here means a mode was added to
        the registry without an accumulator.
        """
        return self._acc(running_score, abs_grs)

    def find_path(self, source: int, target: int,
                  max_hops: int = 500,
                  source_group: Optional[Set[int]] = None,
                  target_group: Optional[Set[int]] = None) -> Optional[Pathway]:
        """
        Greedy walk from source to target following highest |G_rs| neighbours.

        Walk behaviour depends on self.walk mode:
          free:     block only the immediately previous atom
          noreturn: block all visited atoms + all source_group atoms always

        source_group: atoms that belong to the same group as source
          free mode:     blocked on first step only
          noreturn mode: blocked throughout the entire walk

        target_group: if provided, the walk stops as soon as it reaches ANY
          atom in the target group (not just the specific target). The actual
          target reached is recorded in the Pathway. This avoids walking
          through target-group atoms to reach a distant specific target.
        """
        if source not in self.graph.atoms:
            log.debug("Source atom %d not in graph (%s)", source, self.graph.plane)
            return None
        # When target_group is given, we don't require a specific target in graph
        if target_group is None and target not in self.graph.atoms:
            log.debug("Target atom %d not in graph (%s)", target, self.graph.plane)
            return None
        if source == target:
            return None
        if target_group and source in target_group:
            return None

        # Effective termination set
        termination = target_group if target_group else {target}

        noreturn = (self.walk == WALK_NORETURN)

        history = []       # list of (atom, grs, distance)
        current = source
        previous = -1      # no previous atom yet
        visited: Set[int] = {source}
        is_first_step = True

        history.append((source, 0.0, 0.0))

        for _ in range(max_hops):
            if current in termination:
                break

            # Find best neighbour: highest |G_rs|
            best_nb = None
            best_grs = -1.0
            best_edge = None
            for neighbour, edge in self.graph.neighbours(current).items():
                # Walk-mode blocking
                if noreturn:
                    if neighbour in visited:
                        continue
                    if source_group and neighbour in source_group:
                        continue
                else:
                    if neighbour == previous:
                        continue
                    if is_first_step and source_group and neighbour in source_group:
                        continue

                abs_grs = abs(edge.grs)
                if abs_grs < self.threshold or abs_grs == 0:
                    continue
                if abs_grs > best_grs:
                    best_grs = abs_grs
                    best_nb = neighbour
                    best_edge = edge

            if best_nb is None:
                log.debug("Dead end at atom %d (plane %s)", current, self.graph.plane)
                return None

            # Move
            previous = current
            current = best_nb
            visited.add(best_nb)
            is_first_step = False
            history.append((best_nb, best_edge.grs, best_edge.distance))
        else:
            # max_hops exceeded without reaching target
            log.debug("Max hops (%d) reached without finding target %d from %d (%s)",
                      max_hops, target, source, self.graph.plane)
            return None

        # Build Pathway with selected scoring
        steps = []
        running_score = 0.0
        cum_dist = 0.0
        for i, (atom, grs, dist) in enumerate(history):
            if i == 0:
                steps.append(PathStep(atom, 0.0, 0.0, 0.0, 0.0))
            elif i == 1:
                # First hop sets the baseline
                running_score = abs(grs)
                cum_dist += dist
                steps.append(PathStep(atom, grs, dist, running_score, cum_dist))
            else:
                running_score = self._update_score(running_score, abs(grs))
                cum_dist += dist
                steps.append(PathStep(atom, grs, dist, running_score, cum_dist))

        # Record the actual target reached (may differ from `target` when
        # target_group is used and the walk reached a different group member).
        actual_target = steps[-1].atom if steps else target
        return Pathway(source, actual_target, steps, self.graph.plane)

    def find_path_via(self, source: int, target: int,
                      via_atoms: List[int],
                      max_hops: int = 500) -> Optional[Pathway]:
        """
        Greedy walk from source to target passing through at least one via atom.

        Tries each via atom v: source→v (blocking target), then v→target
        (blocking source). Returns the best scoring path across all via atoms.
        """
        self._require_greedy("--via routing")
        best: Optional[Pathway] = None

        for v in via_atoms:
            if v == source or v == target:
                continue
            if v not in self.graph.atoms:
                continue

            # Segment 1: source → v, with target blocked
            seg1 = self._find_path_greedy_blocking(
                source, v, blocked_nodes={target}, max_hops=max_hops)
            if seg1 is None:
                continue

            # Segment 2: v → target, with source blocked
            seg1_interior = {s.atom for s in seg1.steps[1:-1]}
            seg2 = self._find_path_greedy_blocking(
                v, target, blocked_nodes={source} | seg1_interior, max_hops=max_hops)
            if seg2 is None:
                continue

            # Concatenate with continuous bottleneck scoring
            combined_steps: List[PathStep] = list(seg1.steps)
            running_score = seg1.total_score
            cum_dist = seg1.total_distance

            for step in seg2.steps[1:]:  # skip duplicate v
                running_score = self._update_score(running_score, abs(step.grs))
                cum_dist += step.distance
                combined_steps.append(PathStep(
                    step.atom, step.grs, step.distance, running_score, cum_dist
                ))

            pw = Pathway(source, target, combined_steps, self.graph.plane,
                         waypoints=[v])

            if best is None or pw.total_score > best.total_score:
                best = pw

        return best

    def find_path_via_all(self, source: int, target: int,
                          waypoints: List[int],
                          max_hops: int = 500) -> Optional[Pathway]:
        """
        Greedy walk from source to target passing through ALL waypoints in order.
        """
        self._require_greedy("--via-all routing")
        checkpoints = [source] + list(waypoints) + [target]

        combined_steps: List[PathStep] = []
        running_score = 0.0
        # An explicit flag, not `running_score == 0.0`. A score of exactly zero is
        # reachable -- a missing edge is scored grs = 0.0 -- and the old sentinel
        # then silently RESTARTED the accumulation mid-route, reporting the score
        # of the tail as the score of the whole path.
        first_hop = True
        cum_dist = 0.0
        visited_interior: Set[int] = set()

        for i in range(len(checkpoints) - 1):
            seg_src = checkpoints[i]
            seg_tgt = checkpoints[i + 1]
            if seg_src == seg_tgt:
                continue

            future = set(checkpoints[i + 2:])
            blocked = future | visited_interior

            segment = self._find_path_greedy_blocking(
                seg_src, seg_tgt, blocked_nodes=blocked, max_hops=max_hops)
            if segment is None:
                return None

            for step in segment.steps[1:-1]:
                visited_interior.add(step.atom)

            for j, step in enumerate(segment.steps):
                if i > 0 and j == 0:
                    continue  # skip duplicate waypoint
                if step.atom == seg_src and i == 0 and j == 0:
                    combined_steps.append(PathStep(step.atom, 0.0, 0.0, 0.0, 0.0))
                elif first_hop:
                    first_hop = False
                    running_score = abs(step.grs)
                    cum_dist += step.distance
                    combined_steps.append(PathStep(
                        step.atom, step.grs, step.distance, running_score, cum_dist))
                else:
                    running_score = self._update_score(running_score, abs(step.grs))
                    cum_dist += step.distance
                    combined_steps.append(PathStep(
                        step.atom, step.grs, step.distance, running_score, cum_dist))

        if not combined_steps:
            return None
        return Pathway(source, target, combined_steps, self.graph.plane,
                       waypoints=list(waypoints))

    def find_all_pairs_via(self, sources: List[int], targets: List[int],
                           via_atoms: List[int], via_all: bool = False,
                           top_k: int = 1, max_hops: int = 500) -> List[Pathway]:
        """Find via-routed paths for all source→target combinations.

        Greedy only. Waypoint routing is implemented as greedy segments between
        checkpoints, so there is no exact router for it; requesting one raises
        rather than quietly returning a greedy route under an exact-sounding
        score, which is what this code did until 2026-09-19.
        """
        self._require_greedy("--via / --via-all routing")
        all_paths = []
        find_fn = self.find_path_via_all if via_all else self.find_path_via
        for src in sources:
            for tgt in targets:
                if src == tgt:
                    continue
                pw = find_fn(src, tgt, via_atoms, max_hops)
                if pw:
                    all_paths.append(pw)

        all_paths.sort(key=lambda p: rank_key(p, self.scoring), reverse=True)
        for rank, pw in enumerate(all_paths, 1):
            pw.rank = rank
        return all_paths

    def _find_path_greedy_blocking(self, source: int, target: int,
                                   blocked_nodes: Set[int],
                                   max_hops: int = 500) -> Optional[Pathway]:
        """Greedy walk with permanently blocked nodes (for via routing)."""
        if source not in self.graph.atoms or target not in self.graph.atoms:
            return None

        noreturn = (self.walk == WALK_NORETURN)
        history = [(source, 0.0, 0.0)]
        current = source
        previous = -1
        visited: Set[int] = {source}

        for _ in range(max_hops):
            if current == target:
                break

            best_nb = None
            best_grs = -1.0
            best_edge = None
            for neighbour, edge in self.graph.neighbours(current).items():
                if neighbour in blocked_nodes and neighbour != target:
                    continue
                if noreturn:
                    if neighbour in visited:
                        continue
                else:
                    if neighbour == previous:
                        continue
                abs_grs = abs(edge.grs)
                if abs_grs < self.threshold or abs_grs == 0:
                    continue
                if abs_grs > best_grs:
                    best_grs = abs_grs
                    best_nb = neighbour
                    best_edge = edge

            if best_nb is None:
                return None

            previous = current
            current = best_nb
            visited.add(best_nb)
            history.append((best_nb, best_edge.grs, best_edge.distance))
        else:
            return None

        steps = []
        running_score = 0.0
        cum_dist = 0.0
        for i, (atom, grs, dist) in enumerate(history):
            if i == 0:
                steps.append(PathStep(atom, 0.0, 0.0, 0.0, 0.0))
            elif i == 1:
                running_score = abs(grs)
                cum_dist += dist
                steps.append(PathStep(atom, grs, dist, running_score, cum_dist))
            else:
                running_score = self._update_score(running_score, abs(grs))
                cum_dist += dist
                steps.append(PathStep(atom, grs, dist, running_score, cum_dist))

        return Pathway(source, target, steps, self.graph.plane)

    def find_widest_path(self, source: int,
                         source_group: Optional[Set[int]] = None,
                         target_group: Optional[Set[int]] = None,
                         target: int = -1) -> Optional[Pathway]:
        """Exact maximum-capacity (widest) path: maximise min|G_rs| on the route.

        A modified Dijkstra. Instead of accumulating a sum and taking the
        minimum, it accumulates a minimum and takes the maximum: the capacity of
        a route is its weakest link, and the best route to a node is the one
        whose weakest link is strongest. Popping the largest capacity first makes
        the first target reached optimal, exactly as Dijkstra's first pop is.

        Why this one is exact when the greedy walk is not. The greedy walk
        maximises the NEXT hop; product and bottleneck scores are then evaluated
        on the finished route, so the walk never optimises the quantity it is
        scored by. Maximising a minimum, by contrast, has optimal substructure --
        the best route to a node does not depend on how the node was reached --
        so a shortest-path argument applies unchanged. No products are formed, so
        |G_rs| > 1 causes none of the trouble it causes a -log transform, and the
        result is invariant under rescaling of |G_rs|.

        Source-group members are never traversed, matching the noreturn walk.
        """
        if source not in self.graph.atoms:
            return None
        src_blocked = source_group or {source}
        termination = target_group if target_group else {target}

        cap: Dict[int, float] = {source: float("inf")}
        prev: Dict[int, Tuple[int, float, float]] = {}
        pq: List[Tuple[float, int]] = [(-float("inf"), source)]
        reached = None
        while pq:
            negc, u = heapq.heappop(pq)
            c = -negc
            if c < cap.get(u, -1.0):
                continue
            if u in termination and u != source:
                reached = u
                break
            for v, edge in self.graph.neighbours(u).items():
                if v in src_blocked:
                    continue
                w = abs(edge.grs)
                if w < self.threshold or w == 0:
                    continue
                nc = min(c, w)
                if nc > cap.get(v, -1.0):
                    cap[v] = nc
                    prev[v] = (u, edge.grs, edge.distance)
                    heapq.heappush(pq, (-nc, v))
        if reached is None:
            return None

        chain = [reached]
        while chain[-1] in prev:
            chain.append(prev[chain[-1]][0])
        chain.reverse()

        steps = [PathStep(chain[0], 0.0, 0.0, 0.0, 0.0)]
        running = 0.0
        cum_dist = 0.0
        for i, atom in enumerate(chain[1:], 1):
            _, grs, dist = prev[atom]
            running = abs(grs) if i == 1 else min(running, abs(grs))
            cum_dist += dist
            steps.append(PathStep(atom, grs, dist, running, cum_dist))
        return Pathway(chain[0], reached, steps, self.graph.plane)

    def find_monotone_path(self, source: int,
                           source_group: Optional[Set[int]] = None,
                           target_group: Optional[Set[int]] = None,
                           target: int = -1) -> Optional[Pathway]:
        """Exact optimum under the monotone restriction, for a multiplicative score.

        Every hop must strictly decrease the graph distance to the acceptor set.
        The reachable graph is then acyclic (a cycle would have to return to the
        same distance), so the maximum-product route is computed exactly by DP in
        topological order -- here just increasing distance layer -- in O(V + E).

        This is the only way the product score becomes exactly optimisable.
        Unrestricted it is either unbounded (any cycle of product > 1 is a
        negative cycle under -log) or, restricted to simple paths, NP-hard.

        The answer is the best MONOTONE route, which is a LOWER BOUND on the
        unrestricted optimum: routes that double back -- superexchange through a
        side group, say -- are excluded by construction. That is a modelling
        choice and belongs in the caption wherever the number is reported.
        """
        if source not in self.graph.atoms:
            return None
        if not target_group and target < 0:
            raise ValueError("find_monotone_path needs target_group or a valid target")
        src_blocked = source_group or {source}
        targets = set(target_group) if target_group else {target}

        dist = self.graph.distance_to_targets(targets)
        if source not in dist:
            return None

        # Every admissible hop goes strictly downhill in dist, so processing
        # atoms in increasing dist IS a topological order for the induced DAG.
        best: Dict[int, float] = {t: 1.0 for t in targets if t in dist}
        nxt: Dict[int, Tuple[int, float, float]] = {}
        for u in sorted(dist, key=dist.get):
            if u in targets:
                continue
            du = dist[u]
            for v, edge in self.graph.neighbours(u).items():
                dv = dist.get(v)
                # strictly closer to the acceptor, and never through a donor-group
                # atom, matching the no-return policy
                if dv is None or not dv < du or v in src_blocked or v not in best:
                    continue
                w = abs(edge.grs)
                if w < self.threshold or w == 0:
                    continue
                cand = w * best[v]
                if cand > best.get(u, -1.0):
                    best[u] = cand
                    nxt[u] = (v, edge.grs, edge.distance)
        if source not in nxt:
            return None

        chain = [source]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]][0])

        steps = [PathStep(chain[0], 0.0, 0.0, 0.0, 0.0)]
        running = 0.0
        cum_dist = 0.0
        for i, atom in enumerate(chain[1:], 1):
            _, grs, dist_ = nxt[chain[i - 1]]
            running = abs(grs) if i == 1 else self._update_score(running, abs(grs))
            cum_dist += dist_
            steps.append(PathStep(atom, grs, dist_, running, cum_dist))
        return Pathway(chain[0], chain[-1], steps, self.graph.plane)

    def find_lex_bottleneck_path(self, source: int,
                                 source_group: Optional[Set[int]] = None,
                                 target_group: Optional[Set[int]] = None,
                                 target: int = -1) -> Optional[Pathway]:
        """Exact lexicographic bottleneck: maximise min|G_rs|, then fewest hops.

        The capacity optimum is massively degenerate. Any detour through a region
        where every edge exceeds the bottleneck has IDENTICAL capacity, so the
        number of routes attaining C* is typically exponential and which one gets
        reported is decided by heap order -- i.e. by dict iteration order. On the
        sigma/pi benchmark a strictly shorter route attains the same C* in 7 of 24
        (system, plane) pairs. Since the sigma/pi percentages are per-hop averages
        ALONG THE ROUTE, that arbitrary choice propagates into reported numbers.

        Two passes, both exact: find C* with the widest-path Dijkstra, then BFS
        for the fewest hops on the subgraph of edges at or above C*. O(E log V).

        The per-step value stored is the running minimum, identical to
        SCORE_WIDEST, so every display, threshold and label path keeps working;
        the hop minimisation is resolved here, not by a comparator downstream.
        """
        widest = self.find_widest_path(source, source_group=source_group,
                                       target_group=target_group, target=target)
        if widest is None:
            return None
        cstar = widest.total_score
        if cstar <= 0:
            return widest

        src_blocked = source_group or {source}
        termination = target_group if target_group else {target}
        # Relative tolerance rather than ==: C* is an edge weight copied verbatim,
        # so equality would work, but a hair of slack costs nothing and removes a
        # whole class of surprise.
        floor = cstar * (1.0 - 1e-12)

        prev: Dict[int, Tuple[int, float, float]] = {}
        seen = {source}
        queue = deque([source])
        reached = None
        while queue:
            u = queue.popleft()
            if u in termination and u != source:
                reached = u
                break
            for v, edge in self.graph.neighbours(u).items():
                if v in src_blocked or v in seen:
                    continue
                w = abs(edge.grs)
                if w < self.threshold or w == 0 or w < floor:
                    continue
                seen.add(v)
                prev[v] = (u, edge.grs, edge.distance)
                queue.append(v)
        if reached is None:
            # C* is attainable by construction, so this should not happen; fall
            # back to the widest route rather than returning nothing.
            log.warning("lex: BFS found no route at C*=%.6g; using the widest route",
                        cstar)
            return widest

        chain = [reached]
        while chain[-1] in prev:
            chain.append(prev[chain[-1]][0])
        chain.reverse()

        steps = [PathStep(chain[0], 0.0, 0.0, 0.0, 0.0)]
        running = 0.0
        cum_dist = 0.0
        for i, atom in enumerate(chain[1:], 1):
            _, grs, dist_ = prev[atom]
            running = abs(grs) if i == 1 else min(running, abs(grs))
            cum_dist += dist_
            steps.append(PathStep(atom, grs, dist_, running, cum_dist))
        return Pathway(chain[0], reached, steps, self.graph.plane)

    def find_pprod_path(self, source: int,
                        source_group: Optional[Set[int]] = None,
                        target_group: Optional[Set[int]] = None,
                        target: int = -1) -> Optional[Pathway]:
        """Exact length-penalised product: maximise ∏ g_i · e^(-mu·hops).

        Equivalently minimise Σ_i (mu - log g_i), an ordinary shortest path.
        Admissible here only because __init__ has checked mu >= log(max|G_rs|),
        which makes every weight non-negative; below that the weights go negative
        and any cycle of net-positive log-product is a negative cycle.

        Note what that condition costs. On these graphs max|G_rs| reaches 79, so
        mu >= 4.37, while a typical hop contributes -log(0.5) = 0.69. The penalty
        then dominates the couplings and the optimum tends toward the fewest-hop
        route -- the tractable regime on an unrestricted graph is close to the
        uninteresting one. --graph-filter monotone is the way to use a small mu.
        """
        if source not in self.graph.atoms:
            return None
        if not target_group and target < 0:
            raise ValueError("find_pprod_path needs target_group or a valid target")
        src_blocked = source_group or {source}
        termination = target_group if target_group else {target}

        cost: Dict[int, float] = {source: 0.0}
        prev: Dict[int, Tuple[int, float, float]] = {}
        pq: List[Tuple[float, int]] = [(0.0, source)]
        reached = None
        while pq:
            c, u = heapq.heappop(pq)
            if c > cost.get(u, float("inf")):
                continue
            if u in termination and u != source:
                reached = u
                break
            for v, edge in self.graph.neighbours(u).items():
                if v in src_blocked:
                    continue
                w = abs(edge.grs)
                if w < self.threshold or w == 0:
                    continue
                nc = c + (self.mu - math.log(w))
                if nc < cost.get(v, float("inf")):
                    cost[v] = nc
                    prev[v] = (u, edge.grs, edge.distance)
                    heapq.heappush(pq, (nc, v))
        if reached is None:
            return None

        chain = [reached]
        while chain[-1] in prev:
            chain.append(prev[chain[-1]][0])
        chain.reverse()

        steps = [PathStep(chain[0], 0.0, 0.0, 0.0, 0.0)]
        running = 0.0
        cum_dist = 0.0
        for i, atom in enumerate(chain[1:], 1):
            _, grs, dist_ = prev[atom]
            running = abs(grs) * math.exp(-self.mu) if i == 1 else \
                self._acc(running, abs(grs))
            cum_dist += dist_
            steps.append(PathStep(atom, grs, dist_, running, cum_dist))
        return Pathway(chain[0], reached, steps, self.graph.plane)

    def find_series_path(self, source: int,
                         source_group: Optional[Set[int]] = None,
                         target_group: Optional[Set[int]] = None,
                         target: int = -1) -> Optional[Pathway]:
        """Exact maximum series-conductance path.

        Minimises R = Σ_i 1/|G_rs| by plain Dijkstra, and reports the series
        conductance G = 1/R. The two are equivalent as an optimisation --
        argmax(1/R) = argmin(R) -- but only the conductance is safe to STORE,
        because every ranking, truncation and "best score" label in this module
        and in its external consumers assumes higher-is-better.

        Unlike the product score there is no obstruction here: the weights 1/|G|
        are strictly positive, so Dijkstra applies directly and |G| > 1 needs no
        special handling.

        Unlike the capacity score, this one is NOT blind to route length: every
        extra hop adds to R. That is the whole reason it exists -- the capacity
        rates a 35-hop and a 3-hop route with the same weakest link as equal.

        NOTE: this is a graph functional, not a transport model. Like every mode
        here it routes on |G_rs| and discards the sign, so it cannot represent
        destructive interference despite the circuit analogy in its name.
        """
        if source not in self.graph.atoms:
            return None
        if not target_group and target < 0:
            raise ValueError("find_series_path needs target_group or a valid target")
        src_blocked = source_group or {source}
        termination = target_group if target_group else {target}

        dist: Dict[int, float] = {source: 0.0}
        prev: Dict[int, Tuple[int, float, float]] = {}
        pq: List[Tuple[float, int]] = [(0.0, source)]
        reached = None
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, float("inf")):
                continue
            if u in termination and u != source:
                reached = u
                break
            for v, edge in self.graph.neighbours(u).items():
                if v in src_blocked:
                    continue
                w = abs(edge.grs)
                # Same inner threshold filter the walkers apply, so the two
                # routers see an identical graph.
                if w < self.threshold or w == 0:
                    continue
                nd = d + 1.0 / w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = (u, edge.grs, edge.distance)
                    heapq.heappush(pq, (nd, v))
        if reached is None:
            return None

        chain = [reached]
        while chain[-1] in prev:
            chain.append(prev[chain[-1]][0])
        chain.reverse()

        steps = [PathStep(chain[0], 0.0, 0.0, 0.0, 0.0)]
        running = 0.0
        cum_dist = 0.0
        for i, atom in enumerate(chain[1:], 1):
            _, grs, dist_ = prev[atom]
            running = abs(grs) if i == 1 else _acc_series(running, abs(grs))
            cum_dist += dist_
            steps.append(PathStep(atom, grs, dist_, running, cum_dist))
        return Pathway(chain[0], reached, steps, self.graph.plane)

    def _require_greedy(self, what: str) -> None:
        """Refuse an exact router where only a greedy implementation exists.

        A silent fallback is what hid this for as long as it did: the score name
        said 'exact', the route was walked, and nothing in the output said so.
        """
        if self.router == ROUTER_EXACT:
            raise ValueError(
                f"{what} is greedy-only, but router={self.router!r} was requested "
                f"(implied by scoring={self.scoring!r}). Pass --router {ROUTER_GREEDY} "
                f"to evaluate {self.scoring!r} on the greedy via-route, or drop --via "
                f"to get the exact unconstrained optimum.")

    def _exact_router(self):
        """The exact routing method for the configured score, or None."""
        if self.graph_filter == GRAPH_FILTER_MONOTONE:
            # The monotone restriction is implemented in the DP router only. The
            # capacity-style routers would silently ignore it, and a filter that
            # is quietly not applied is the same class of defect as a score that
            # quietly switches the router.
            if self.scoring in EXACTLY_OPTIMISABLE_MONOTONE:
                return self.find_monotone_path
            raise ValueError(
                f"--graph-filter {GRAPH_FILTER_MONOTONE} is implemented for "
                f"scoring {'/'.join(sorted(EXACTLY_OPTIMISABLE_MONOTONE))} only; "
                f"{self.scoring!r} would ignore it")
        return {
            SCORE_WIDEST: self.find_widest_path,
            SCORE_LEX:    self.find_lex_bottleneck_path,
            SCORE_SERIES: self.find_series_path,
            SCORE_PPROD:  self.find_pprod_path,
        }.get(self.scoring)

    def route(self, source: int,
              source_group: Optional[Set[int]] = None,
              target_group: Optional[Set[int]] = None,
              max_hops: int = 500) -> Optional[Pathway]:
        """Produce one route from `source` into the target group.

        The ONLY place the router is chosen. Previously this decision lived
        inline in find_all_pairs() and nowhere else, which is why every other
        route producer silently stayed greedy under --scoring widest.

        find_path() deliberately remains unconditionally greedy: it is named for
        what it does and an external consumer calls it directly.
        """
        if self.router == ROUTER_EXACT:
            fn = self._exact_router()
            if fn is None:
                raise NotImplementedError(
                    f"no exact router implemented for scoring {self.scoring!r} yet")
            return fn(source, source_group=source_group, target_group=target_group)
        return self.find_path(source, target=-1, max_hops=max_hops,
                              source_group=source_group, target_group=target_group)

    def sample_paths(self, sources: List[int], targets: List[int],
                     n_samples: int = 1000, max_hops: int = 50,
                     seed: int = 0) -> List[Pathway]:
        """Discover routes by weighted random walk, for the interference diagnostic.

        From the current atom, step to neighbour v with probability proportional
        to |G_rs|; block visited atoms and the whole donor group, as the
        noreturn walk does; stop on reaching the acceptor set.

        Sampling rather than enumeration because at these densities the number of
        simple paths is not enumerable -- the earlier attempt at a capped
        enumeration reported a route's rank as 400004 out of 400003, which is the
        only reason it was caught. A sample is an honest lower bound on the route
        ensemble; a truncated enumeration looks like a measurement and is not.

        Returns the DISTINCT routes found. Multiplicity is not meaningful here:
        each distinct route contributes once to a path sum, and the walk's own
        bias is not the physical weight.
        """
        rng = random.Random(seed)
        source_group, target_group = set(sources), set(targets)
        found: Dict[Tuple[int, ...], Pathway] = {}
        for _ in range(n_samples):
            src = rng.choice(sources)
            if src in target_group:
                continue
            chain = [src]
            visited = {src}
            hops: List[Tuple[float, float]] = []
            for _ in range(max_hops):
                u = chain[-1]
                cand = []
                for v, edge in self.graph.neighbours(u).items():
                    if v in visited or v in source_group:
                        continue
                    w = abs(edge.grs)
                    if w < self.threshold or w == 0:
                        continue
                    cand.append((v, edge, w))
                if not cand:
                    break
                total = sum(c[2] for c in cand)
                pick = rng.random() * total
                acc = 0.0
                chosen = cand[-1]
                for c in cand:
                    acc += c[2]
                    if acc >= pick:
                        chosen = c
                        break
                v, edge, _w = chosen
                chain.append(v)
                visited.add(v)
                hops.append((edge.grs, edge.distance))
                if v in target_group:
                    break
            if len(chain) < 2 or chain[-1] not in target_group:
                continue
            key = tuple(chain)
            if key in found:
                continue
            steps = [PathStep(chain[0], 0.0, 0.0, 0.0, 0.0)]
            running = 0.0
            cum = 0.0
            for i, (grs, dist_) in enumerate(hops, 1):
                running = abs(grs) if i == 1 else self._update_score(running, abs(grs))
                cum += dist_
                steps.append(PathStep(chain[i], grs, dist_, running, cum))
            found[key] = Pathway(chain[0], chain[-1], steps, self.graph.plane)
        return list(found.values())

    def find_k_best(self, source: int,
                    source_group: Optional[Set[int]] = None,
                    target_group: Optional[Set[int]] = None,
                    k: int = 1, max_hops: int = 500) -> List[Pathway]:
        """Up to k alternative routes from `source`, best first.

        Obtained by re-routing on progressively pruned graphs, not by
        enumerating paths: at these densities the number of simple paths is not
        enumerable, and a capped enumeration returns rank statistics that are
        lower bounds dressed as measurements.

        The pruning rule, and therefore what "alternative" MEANS, depends on the
        score, and the two are not interchangeable:

        widest / lex -- remove EVERY edge whose |G_rs| equals the capacity just
            reported. A route of capacity C* must contain an edge of weight
            exactly C*, so this removes every route in that tier and the next
            answer is strictly weaker. The k results are k distinct capacity
            tiers: "if every link of this strength failed, what is left?"
            Naive k-best would instead return k routes of IDENTICAL capacity
            differing only by irrelevant wandering, since any detour through a
            region above the bottleneck has the same capacity -- exponentially
            many such routes exist and which k you get depends on heap order.

        series -- remove the single weakest hop of the route just reported:
            "if this one link failed, what is left?" Additive costs are rarely
            tied, so no tier collapse occurs here.

        Greedy routing has no k-best: the walk is deterministic and yields one
        route per source. Asking for k > 1 there warns and returns the one route
        rather than raising, because the interactive `hermes route` ritual passes
        --top with the default (greedy) scoring.
        """
        first = self.route(source, source_group=source_group,
                           target_group=target_group, max_hops=max_hops)
        if first is None:
            return []
        if k <= 1:
            return [first]
        if self.router != ROUTER_EXACT:
            # Once per Pathfinder, not once per source: find_all_pairs calls this
            # in a loop and an identical warning per source is just noise.
            if not getattr(self, "_warned_topk", False):
                self._warned_topk = True
                log.warning("--top %d ignored: k-best requires an exact router "
                            "(scoring=%s routes greedily)", k, self.scoring)
            return [first]

        results = [first]
        excluded: Set[Tuple[int, int]] = set()
        graph = self.graph
        while len(results) < k:
            prev_pw = results[-1]
            if self.scoring in (SCORE_WIDEST, SCORE_LEX):
                c = prev_pw.total_score
                lo, hi = c * (1.0 - 1e-12), c * (1.0 + 1e-12)
                newly = {e.pair for e in graph.edges.values() if lo <= abs(e.grs) <= hi}
            else:
                atoms = prev_pw.atoms
                hops = [(abs(prev_pw.steps[i].grs),
                         (min(atoms[i - 1], atoms[i]), max(atoms[i - 1], atoms[i])))
                        for i in range(1, len(atoms))]
                newly = {min(hops)[1]} if hops else set()
            if not newly or newly <= excluded:
                break
            excluded |= newly
            graph = self.graph.subgraph_excluding(excluded)
            probe = Pathfinder(graph, threshold=self.threshold, scoring=self.scoring,
                               walk=self.walk, router=self.router)
            pw = probe.route(source, source_group=source_group,
                             target_group=target_group, max_hops=max_hops)
            if pw is None:
                break
            results.append(pw)
        return results

    def find_all_pairs(self, sources: List[int], targets: List[int],
                       top_k: int = 1, max_hops: int = 500) -> List[Pathway]:
        """Find paths from each source to the target group.

        Both source and target atoms are treated as groups:
          - Source group: on the first step, the walker cannot move to
            another source atom (must exit the group first).
          - Target group: the walk stops as soon as it reaches ANY atom
            in the target set. Each source produces one pathway (to the
            nearest/best target group member), not N separate paths.
        """
        source_group = set(sources)
        target_group = set(targets)
        all_paths = []
        total = len(sources)
        for done, src in enumerate(sources, 1):
            if src in target_group:
                continue
            # top_k was declared here and never read: --top has done nothing
            # since the module was written.
            if top_k > 1:
                for pw in self.find_k_best(src, source_group=source_group,
                                           target_group=target_group,
                                           k=top_k, max_hops=max_hops):
                    all_paths.append(pw)
                if done % 50 == 0:
                    log.info("  %d / %d sources processed", done, total)
                continue
            pw = self.route(src, source_group=source_group,
                            target_group=target_group, max_hops=max_hops)
            if pw:
                all_paths.append(pw)
            if done % 50 == 0:
                log.info("  %d / %d sources processed", done, total)

        # Global ranking by total_score
        all_paths.sort(key=lambda p: rank_key(p, self.scoring), reverse=True)
        for rank, pw in enumerate(all_paths, 1):
            pw.rank = rank
        return all_paths


# ── Analysis ────────────────────────────────────────────────────────

def build_manual_pathways(graph: MolecularGraph, specs: List[str],
                          scoring: str = SCORE_PRODUCT) -> List[Pathway]:
    """Build pathways from explicit atom sequences instead of routing.

    Each spec is an ordered atom sequence, e.g. "79,75,84": the first atom is
    the source, the last is the target, everything between is traversed in the
    given order. G_rs and distance for each hop are looked up from the graph,
    so the values are the real computed couplings — only the *choice* of route
    is manual.

    Intended for figures and for reporting specific atom pairs, where the
    greedy router would wander off along a stronger edge. A hop with no edge in
    this plane is reported as G_rs = 0 rather than dropping the path, so the
    absence is visible instead of silent.
    """
    pathways: List[Pathway] = []
    finder = Pathfinder(graph, scoring=scoring)
    for rank, spec in enumerate(specs, 1):
        # Order matters here, so parse_atom_range() cannot be used: it sorts
        # and de-duplicates. A manual path is a sequence, not a set.
        atoms: List[int] = []
        for tok in spec.replace(",", " ").split():
            try:
                atoms.append(int(tok))
            except ValueError:
                log.warning("Manual path %r: cannot parse %r — skipped", spec, tok)
                atoms = []
                break
        if len(atoms) < 2:
            log.warning("Manual path %r needs at least two atoms — skipped", spec)
            continue
        missing = [a for a in atoms if a not in graph.atoms]
        if missing:
            log.warning("Manual path %s: atoms %s absent from the %s graph — skipped",
                        spec, missing, graph.plane)
            continue
        steps = [PathStep(atoms[0], 0.0, 0.0, 0.0, 0.0)]
        running, cum_d = 0.0, 0.0
        for i in range(1, len(atoms)):
            prev, cur = atoms[i - 1], atoms[i]
            edge = graph.neighbours(prev).get(cur)
            if edge is None:
                log.warning("Manual path %s: no %s edge %d-%d (reported as 0)",
                            spec, graph.plane, prev, cur)
                grs, dist = 0.0, 0.0
            else:
                grs, dist = edge.grs, edge.distance
            running = abs(grs) if i == 1 else finder._update_score(running, abs(grs))
            cum_d += dist
            steps.append(PathStep(cur, grs, dist, running, cum_d))
        pathways.append(Pathway(source=atoms[0], target=atoms[-1], steps=steps,
                                plane=graph.plane, rank=rank,
                                waypoints=atoms[1:-1]))
        log.info("  %s manual path: %s  (%d hops)", graph.plane,
                 " -> ".join(map(str, atoms)), len(atoms) - 1)
    return pathways


def signed_product(pw: Pathway) -> float:
    """∏ G_rs along the route, keeping the SIGN of every hop.

    Every router in this module scores on |G_rs| and throws the sign away, so a
    single best route can never show cancellation. The sign is preserved in
    Edge.grs and this is the only place it is used.
    """
    prod = 1.0
    for step in pw.steps[1:]:
        prod *= step.grs
    return prod


def interference_metrics(pathways: List[Pathway], null_trials: int = 200,
                         seed: int = 7) -> Dict:
    """Do a set of routes reinforce or cancel?  ALWAYS reported against a null.

    MEASURED RESULT, 2026-09-19, and the reason the null is not optional: on all
    eight sigma/pi benchmark systems the observed ratio lies INSIDE the
    random-sign distribution -- every one within about 1.4 sd, several within
    0.5. There is no detectable sign structure in these graphs. Ratios of 0.001
    to 0.11 look like dramatic cancellation and are nothing of the kind; they are
    what a few thousand random-sign terms give. The sign split is ~50/50 in every
    system.

    That is consistent with what the routing model is: a product of G_rs elements
    along a route is not a term in a path expansion of G_DA (the G_rs are already
    propagator elements, not bare couplings), so there is no reason for its sign
    to carry physical structure. Quoting the raw ratio would be reporting the
    statistics of an arbitrary sampled ensemble as if it were chemistry.

    The null is therefore computed and returned with every call, in the same
    idiom as the s+p control row of the rotation test. If a system ever does show
    structure, it will show as a z-score outside the null -- and that would be
    worth chasing.

    Compares the coherent sum |sum_p prod(G)| against the incoherent sum
    sum_p |prod(G)| over DISTINCT routes. The ratio lies in [0, 1]: 1 means every
    route carries the same sign and they add; 0 means complete cancellation.

    WHAT THIS IS NOT. A product of G_rs elements along a route is not a term in a
    rigorous path expansion of G_DA -- the G_rs are already propagator elements,
    not bare couplings, so they do not compose that way. This is a diagnostic on
    the graph, not an interference amplitude, and must not be quoted as one.
    """
    seen = {}
    for pw in pathways:
        seen.setdefault(tuple(pw.atoms), pw)
    prods = [signed_product(pw) for pw in seen.values()]
    if not prods:
        return {}
    coherent = abs(sum(prods))
    incoherent = sum(abs(x) for x in prods)
    ratio = (coherent / incoherent) if incoherent else float("nan")

    # Null: the same magnitudes with the signs thrown away and re-randomised.
    mags = [abs(x) for x in prods]
    rng = random.Random(seed)
    sims = []
    for _ in range(max(0, null_trials)):
        tot = sum(m if rng.random() < 0.5 else -m for m in mags)
        sims.append(abs(tot) / incoherent if incoherent else 0.0)
    if sims:
        null_mean = sum(sims) / len(sims)
        null_sd = (sum((x - null_mean) ** 2 for x in sims) / len(sims)) ** 0.5
        z = (ratio - null_mean) / null_sd if null_sd > 0 else float("nan")
    else:
        null_mean = null_sd = z = float("nan")

    return {
        "n_distinct": len(prods),
        "n_positive": sum(1 for x in prods if x > 0),
        "n_negative": sum(1 for x in prods if x < 0),
        "coherent": coherent,
        "incoherent": incoherent,
        "ratio": ratio,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "z": z,
        "structured": bool(null_sd > 0 and abs(z) > 3.0),
        "largest": max(prods, key=abs),
    }


class PathwayAnalysis:
    """Post-processing analysis of discovered pathways."""

    def __init__(self, pathways: List[Pathway],
                 atom_info: Optional[Dict[int, AtomInfo]] = None):
        self.pathways = pathways
        self.atom_info = atom_info or {}

    def crossing_frequency(self) -> List[Tuple[int, int]]:
        """Count how often each atom appears in any pathway (excluding endpoints)."""
        counter: Counter = Counter()
        for pw in self.pathways:
            for atom in pw.atoms[1:-1]:  # exclude source and target
                counter[atom] += 1
        return counter.most_common()

    def residue_frequency(self) -> List[Tuple[str, int]]:
        """Count how often each residue appears in pathways."""
        counter: Counter = Counter()
        for pw in self.pathways:
            for atom in pw.atoms[1:-1]:
                info = self.atom_info.get(atom)
                if info and info.res_name:
                    key = f"{info.res_name}{info.res_number}"
                    counter[key] += 1
        return counter.most_common()

    def statistics(self) -> Dict:
        """Compute summary statistics across all pathways."""
        if not self.pathways:
            return {}
        scores = [pw.total_score for pw in self.pathways]
        dists  = [pw.total_distance for pw in self.pathways]
        hops   = [pw.n_hops for pw in self.pathways]
        return {
            "n_paths":         len(self.pathways),
            "score_max":       max(scores),
            "score_min":       min(scores),
            "score_mean":      float(np.mean(scores)),
            "score_median":    float(np.median(scores)),
            "score_std":       float(np.std(scores)),
            "distance_mean":   float(np.mean(dists)),
            "distance_median": float(np.median(dists)),
            "hops_mean":       float(np.mean(hops)),
            "hops_min":        int(min(hops)),
            "hops_max":        int(max(hops)),
        }

    def by_plane(self) -> Dict[str, List[Pathway]]:
        """Group pathways by analysis plane."""
        grouped: Dict[str, List[Pathway]] = defaultdict(list)
        for pw in self.pathways:
            grouped[pw.plane].append(pw)
        return dict(grouped)


# ── Axis-projected σ/π annotation ──────────────────────────────────

def annotate_pathways_sigma_pi(
    pathways: List[Pathway],
    checkpoint_path: str,
    window_str: str = "HOMO-10:LUMO+10",
    spin: str = "alpha",
):
    """Add per-hop axis-projected σ/π/δ to discovered pathways.

    Loads the NAO checkpoint and computes the chemical σ/π/δ decomposition
    for each hop in every pathway. The decomposition is rotation-invariant
    (uses all s+p+d orbitals projected onto the bond axis via Wigner D²).
    """
    # hermes_grs_from_checkpoint.py sits in ergasterion/organon/ in the packaged
    # layout and at the top level in a flat checkout. Hardcoding one of them made
    # --decompose axis raise ModuleNotFoundError in the other tree, silently
    # limiting sigma/pi annotation to whichever copy happened to be in use.
    _here = Path(__file__).resolve().parent
    for _cand in (_here.parent / "organon", _here.parent, _here):
        if (_cand / "hermes_grs_from_checkpoint.py").exists():
            if str(_cand) not in sys.path:
                sys.path.insert(0, str(_cand))
            break
    else:
        raise ImportError(
            "hermes_grs_from_checkpoint.py not found beside psychopompos.py "
            f"(looked in {_here.parent / 'organon'}, {_here.parent}, {_here}); "
            "it is required for --decompose axis")
    from hermes_grs_from_checkpoint import (
        load_checkpoint, rebuild_ao_basis, organize_coefficients,
        parse_window, compute_grs_axis_decompose, perp_basis,
        AtomData,
    )

    log.info("Loading checkpoint for σ/π/δ decomposition: %s", checkpoint_path)
    arrays, meta = load_checkpoint(checkpoint_path)
    ao = rebuild_ao_basis(meta["ao_basis"])
    atoms_data = [AtomData(**a) for a in meta["atoms"]]

    sfx = spin
    # Valence selection must match the G_rs driver, which built the edge weights the
    # route was found on: admit NAOs by tier (stored, or derived when the checkpoint
    # stores none). Calling organize_coefficients without tiers fell back to the legacy
    # 0.1 e occupancy cut, which also admits core NAOs (C/N 1s, Fe 2p/3p near 2 e), so
    # the per-hop sigma/pi was evaluated on a different NAO set than the weights.
    tiers = arrays.get(f"nao_tiers_{sfx}")
    if tiers is None or getattr(tiers, "size", 0) == 0:
        from compute_nao_from_turbomole import derive_nao_tiers
        tiers = derive_nao_tiers(ao, arrays[f"nao_occ_{sfx}"])
    coeffs = organize_coefficients(
        arrays[f"mo_in_nao_{sfx}"], arrays[f"nao_occ_{sfx}"], ao, nao_tiers=tiers
    )
    energies = arrays.get(f"full_energies_{sfx}", arrays[f"mo_energies_{sfx}"])
    homo = meta[f"homo_idx_{sfx}"]
    lumo = meta[f"lumo_idx_{sfx}"]
    n_mo = len(energies)
    start, end = parse_window(window_str, homo, lumo, n_mo)
    ef = 0.5 * (energies[homo] + energies[lumo])

    log.info("  σ/π/δ: spin=%s  window=%d:%d  E_F=%.4f eV",
             sfx, start, end, ef * 27.211386)

    n_annotated = 0
    for pw in pathways:
        for i, step in enumerate(pw.steps):
            if i == 0:
                continue
            prev_atom = pw.steps[i - 1].atom
            curr_atom = step.atom

            a1 = atoms_data[prev_atom - 1]
            a2 = atoms_data[curr_atom - 1]
            pos1 = np.array([a1.x, a1.y, a1.z])
            pos2 = np.array([a2.x, a2.y, a2.z])
            d = pos2 - pos1
            norm_d = np.linalg.norm(d)
            if norm_d < 1e-10:
                continue
            e_rs = d / norm_d
            u1, u2 = perp_basis(e_rs)

            sigma, pi, delta = compute_grs_axis_decompose(
                atom1_num=prev_atom, atom2_num=curr_atom,
                coeffs_spin=coeffs, ef=ef, energies=energies,
                start_idx=start, end_idx=end,
                e_rs=e_rs, u1=u1, u2=u2,
            )
            step.sigma = sigma
            step.pi = pi
            step.delta = delta
            if sigma is not None:
                n_annotated += 1

    log.info("  σ/π/δ annotated %d hops across %d pathways", n_annotated, len(pathways))


# ── Output: Text Report ────────────────────────────────────────────

def write_text_report(analysis: PathwayAnalysis, filepath: str,
                      graph_stats: Dict[str, Dict] = None,
                      grs_files: Optional[Dict[str, str]] = None,
                      args=None):
    """Write a comprehensive text report."""
    ai = analysis.atom_info

    with open(filepath, "w") as f:
        f.write("=" * 72 + "\n")
        f.write("  PSYCHOPOMPOS — Electron Transfer Pathway Report\n")
        f.write("  Generated: {}\n".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        f.write("=" * 72 + "\n\n")

        if grs_files:
            # Same block as the .pml carries, with the comment prefix stripped.
            for line in build_provenance(grs_files, args):
                f.write(line[2:].rstrip() + "\n" if line.startswith("# ") else line + "\n")
            f.write("\n")

        # Graph statistics
        if graph_stats:
            f.write("MOLECULAR GRAPH SUMMARY\n")
            f.write("-" * 40 + "\n")
            for plane, stats in sorted(graph_stats.items()):
                f.write(f"  {plane:6s}:  {stats['n_atoms']:5d} atoms,  "
                        f"{stats['n_edges']:6d} edges\n")
            f.write("\n")

        # Overall statistics
        stats = analysis.statistics()
        if stats:
            f.write("PATHWAY STATISTICS\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Total pathways found:   {stats['n_paths']}\n")
            # Was "Best score (|G| prod)", printed for every mode including the
            # four it does not describe. The scoring mode is named in the
            # provenance block above, so the label does not repeat it -- and a
            # variable-length label would break this column's alignment.
            f.write(f"  Best score:             {stats['score_max']:.6e}\n")
            f.write(f"  Worst score:            {stats['score_min']:.6e}\n")
            f.write(f"  Mean score:             {stats['score_mean']:.6e}\n")
            f.write(f"  Mean hops:              {stats['hops_mean']:.1f}\n")
            f.write(f"  Hop range:              {stats['hops_min']}–{stats['hops_max']}\n")
            f.write(f"  Mean distance:          {stats['distance_mean']:.2f} Å\n")
            f.write("\n")

        # Per-plane breakdown
        by_plane = analysis.by_plane()
        for plane in ALL_PLANES:
            pws = by_plane.get(plane, [])
            if not pws:
                continue
            f.write(f"\n{'=' * 72}\n")
            if plane == "axis":
                f.write(f"  AXIS (rotation-invariant) — {len(pws)} pathways\n")
            elif plane == "SHELL_SUM":
                f.write(f"  SHELL_SUM (VALIDATION CHECKSUM — not rotation-invariant, "
                        f"not physical coupling) — {len(pws)} pathways\n")
            else:
                f.write(f"  {plane} PLANE — {len(pws)} pathways\n")
            f.write(f"{'=' * 72}\n\n")

            for pw in pws[:50]:  # top 50 per plane
                f.write(f"  Path #{pw.rank}  [{pw.source} → {pw.target}]  "
                        f"Score: {pw.total_score:.6e}  "
                        f"Distance: {pw.total_distance:.2f} Å  "
                        f"Hops: {pw.n_hops}\n")
                f.write(f"    {pw.arrow_str(ai)}\n")
                # Step details
                for i, step in enumerate(pw.steps):
                    if i == 0:
                        lbl = ai.get(step.atom, AtomInfo(step.atom)).label
                        f.write(f"      START  {lbl}\n")
                    else:
                        lbl = ai.get(step.atom, AtomInfo(step.atom)).label
                        sign = "+" if step.grs >= 0 else "−"
                        line = (f"      → {lbl}  "
                                f"G_rs={sign}{abs(step.grs):.6e}  "
                                f"d={step.distance:.3f} Å  "
                                f"cum={step.cum_score:.6e}")
                        if step.sigma is not None:
                            den = abs(step.sigma) + abs(step.pi) + abs(step.delta or 0.0) or 1.0
                            line += (f"  [σ={step.sigma:+.3e} "
                                     f"({100*abs(step.sigma)/den:.0f}%) "
                                     f"π={step.pi:+.3e} "
                                     f"({100*abs(step.pi)/den:.0f}%)")
                            if step.delta and abs(step.delta) > 1e-15:
                                line += (f" δ={step.delta:+.3e} "
                                         f"({100*abs(step.delta)/den:.0f}%)")
                            line += "]"
                        f.write(line + "\n")
                f.write("\n")

        # Crossing analysis
        crossings = analysis.crossing_frequency()
        if crossings:
            f.write(f"\n{'=' * 72}\n")
            f.write("  ATOM CROSSING FREQUENCY\n")
            f.write(f"{'=' * 72}\n\n")
            f.write(f"  {'Rank':>4s}  {'Atom':>6s}  {'Info':<25s}  {'Crossings':>9s}\n")
            f.write(f"  {'─'*4}  {'─'*6}  {'─'*25}  {'─'*9}\n")
            for rank, (atom, count) in enumerate(crossings[:30], 1):
                lbl = ai.get(atom, AtomInfo(atom)).short_label
                f.write(f"  {rank:4d}  {atom:6d}  {lbl:<25s}  {count:9d}\n")
            f.write("\n")

        # Residue frequency
        res_freq = analysis.residue_frequency()
        if res_freq:
            f.write(f"\n{'=' * 72}\n")
            f.write("  RESIDUE CROSSING FREQUENCY\n")
            f.write(f"{'=' * 72}\n\n")
            f.write(f"  {'Rank':>4s}  {'Residue':<12s}  {'Crossings':>9s}\n")
            f.write(f"  {'─'*4}  {'─'*12}  {'─'*9}\n")
            for rank, (res, count) in enumerate(res_freq[:20], 1):
                f.write(f"  {rank:4d}  {res:<12s}  {count:9d}\n")

        f.write(f"\n{'─' * 72}\n")
        f.write("  End of Psychopompos report\n")
        f.write(f"{'─' * 72}\n")

    log.info("Text report: %s", filepath)


# ── Output: HTML Report ─────────────────────────────────────────────

def write_html_report(analysis: PathwayAnalysis, filepath: str,
                      graph_stats: Dict[str, Dict] = None,
                      grs_files: Optional[Dict[str, str]] = None, args=None):
    """Write an HTML report with styled tables."""
    ai = analysis.atom_info
    stats = analysis.statistics()
    by_plane = analysis.by_plane()

    def cond_class(score):
        if score >= COND_HIGH:
            return "high"
        elif score >= COND_MED:
            return "med"
        return "low"

    plane_colours = {"XY": "#cce5ff", "YZ": "#fff3cd", "XZ": "#d4edda"}

    with open(filepath, "w") as f:
        f.write("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Psychopompos — Pathway Report</title>
<style>
:root { --bg:#0e1018; --surface:#141720; --border:#22283a; --text:#dde3ef;
        --accent:#8a5bbf; --muted:#7a859e; }
* { margin:0; padding:0; box-sizing:border-box; }
body { background:var(--bg); color:var(--text);
       font-family:'Segoe UI',system-ui,sans-serif; font-size:14px;
       max-width:1200px; margin:0 auto; padding:30px 24px 80px; }
h1 { font-size:1.6rem; color:#eef2fa; margin:0 0 6px; }
h2 { font-size:1.15rem; color:var(--accent); margin:36px 0 14px;
     padding-bottom:8px; border-bottom:1px solid var(--border); }
h3 { font-size:0.95rem; color:#e09050; margin:20px 0 10px; }
.subtitle { color:var(--muted); font-size:0.85rem; margin-bottom:24px; }
table { width:100%; border-collapse:collapse; margin:12px 0; font-size:0.82rem; }
th { background:var(--surface); color:var(--accent); padding:7px 10px;
     text-align:left; border-bottom:1px solid var(--border);
     font-size:0.7rem; letter-spacing:1.5px; text-transform:uppercase; }
td { padding:6px 10px; border-bottom:1px solid rgba(34,40,58,0.7);
     vertical-align:top; }
tr:hover td { background:rgba(255,255,255,0.02); }
.high { color:#4caf50; font-weight:600; }
.med  { color:#ff9800; }
.low  { color:#f44336; }
.path-arrow { font-family:monospace; font-size:0.78rem; color:var(--muted);
              word-break:break-all; }
.stat-box { background:var(--surface); border:1px solid var(--border);
            border-radius:4px; padding:14px 18px; margin:12px 0;
            display:inline-block; min-width:200px; vertical-align:top;
            margin-right:12px; }
.stat-label { font-size:0.7rem; color:var(--muted); text-transform:uppercase;
              letter-spacing:1px; }
.stat-value { font-size:1.3rem; color:#eef2fa; font-weight:600; margin-top:4px; }
footer { text-align:center; color:var(--muted); font-size:0.75rem;
         margin-top:40px; padding-top:20px; border-top:1px solid var(--border); }
</style>
</head>
<body>

<h1>Psychopompos</h1>
<div class="subtitle">Electron Transfer Pathway Report &mdash; """)
        f.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        f.write("</div>\n")

        # Summary stats
        if stats:
            f.write("<h2>Summary</h2>\n")
            f.write('<div>\n')
            for label, key, fmt in [
                ("Pathways", "n_paths", "{}"),
                ("Best Score", "score_max", "{:.4e}"),
                ("Mean Hops", "hops_mean", "{:.1f}"),
                ("Mean Distance", "distance_mean", "{:.1f} &Aring;"),
            ]:
                val = stats.get(key, "—")
                f.write(f'<div class="stat-box"><div class="stat-label">{label}</div>'
                        f'<div class="stat-value">{fmt.format(val)}</div></div>\n')
            f.write('</div>\n')

        # Graph stats
        if graph_stats:
            f.write("<h2>Molecular Graph</h2>\n<table><tr>"
                    "<th>Plane</th><th>Atoms</th><th>Edges</th></tr>\n")
            for plane in ALL_PLANES:
                s = graph_stats.get(plane)
                if s:
                    f.write(f"<tr><td>{plane}</td><td>{s['n_atoms']}</td>"
                            f"<td>{s['n_edges']}</td></tr>\n")
            f.write("</table>\n")

        # Pathways per plane
        has_sigma_pi = any(
            step.sigma is not None
            for pw in analysis.pathways
            for step in pw.steps
        )
        for plane in ALL_PLANES:
            pws = by_plane.get(plane, [])
            if not pws:
                continue
            bg = plane_colours.get(plane, "#ddd")
            plane_label = f"{plane} Plane" if plane in PLANES else plane
            f.write(f'<h2>{plane_label} &mdash; {len(pws)} pathways</h2>\n')
            hdr_extra = ("<th>&sigma;</th><th>&pi;</th><th>&delta;</th><th>%&sigma;</th>"
                        if has_sigma_pi else "")
            f.write(f'<table><tr><th>#</th><th>Source</th><th>Target</th>'
                    f'<th>Score</th><th>Hops</th><th>Distance</th>'
                    f'<th>Pathway</th>{hdr_extra}</tr>\n')
            for pw in pws[:100]:
                cls = cond_class(pw.total_score)
                sp_cells = ""
                if has_sigma_pi:
                    path_sigs = [s for s in pw.steps if s.sigma is not None]
                    if path_sigs:
                        tot_s = sum(abs(s.sigma) for s in path_sigs)
                        tot_p = sum(abs(s.pi) for s in path_sigs)
                        tot_d = sum(abs(s.delta or 0.0) for s in path_sigs)
                        den = tot_s + tot_p + tot_d or 1.0
                        sp_cells = (f"<td>{tot_s:.3e}</td>"
                                    f"<td>{tot_p:.3e}</td>"
                                    f"<td>{tot_d:.3e}</td>"
                                    f"<td>{100*tot_s/den:.0f}%</td>")
                    else:
                        sp_cells = "<td>—</td><td>—</td><td>—</td><td>—</td>"
                f.write(f'<tr><td>{pw.rank}</td>'
                        f'<td>{pw.source}</td><td>{pw.target}</td>'
                        f'<td class="{cls}">{pw.total_score:.4e}</td>'
                        f'<td>{pw.n_hops}</td>'
                        f'<td>{pw.total_distance:.1f}</td>'
                        f'<td class="path-arrow">{pw.arrow_str(ai)}</td>'
                        f'{sp_cells}</tr>\n')
            f.write('</table>\n')

        # Crossing frequency
        crossings = analysis.crossing_frequency()
        if crossings:
            f.write("<h2>Atom Crossing Frequency</h2>\n")
            f.write("<table><tr><th>Rank</th><th>Atom</th><th>Info</th>"
                    "<th>Crossings</th></tr>\n")
            for rank, (atom, count) in enumerate(crossings[:30], 1):
                lbl = ai.get(atom, AtomInfo(atom)).short_label
                f.write(f"<tr><td>{rank}</td><td>{atom}</td><td>{lbl}</td>"
                        f"<td>{count}</td></tr>\n")
            f.write("</table>\n")

        f.write("""
<footer>
Psychopompos &mdash; HERMES Electron Transfer Pathway Router<br>
A. M. V. Branzanic &amp; C. (Claude) &middot; 2025&ndash;26
</footer>
</body></html>""")

    if grs_files is not None:
        import html as _html
        prov = "\n".join(l.lstrip("# ").rstrip()
                          for l in build_provenance(grs_files, args))
        with open(filepath, "r", encoding="utf-8") as fh:
            body = fh.read()
        block = ('<h2>Provenance</h2><pre style="background:#f6f8fa;border:1px solid '
                 '#d0d7de;border-radius:6px;padding:10px;font-size:0.85em;'
                 'white-space:pre-wrap">' + _html.escape(prov) + '</pre>')
        body = body.replace("</body></html>", block + "</body></html>")
        with open(filepath, "w", encoding="utf-8") as fh:
            fh.write(body)

    log.info("HTML report: %s", filepath)


# ── Output: PyMOL Script ───────────────────────────────────────────

def _self_sha256() -> str:
    """First 12 hex of this module's own sha256, for the provenance stamp."""
    try:
        import hashlib
        with open(os.path.abspath(__file__), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:12]
    except Exception:
        return "unavailable"


def build_provenance(grs_files: Dict[str, str], args=None) -> List[str]:
    """Describe exactly which G_rs data an output was built from.

    Figures outlive the data they were made from: re-running the Stage-2 G_rs with
    a different MO window silently invalidates every downstream .pml, and nothing
    in the file records which set it came from. This block does — including a short
    content hash per file, so staleness is detectable even when the filenames are
    unchanged.

    The MO window, family and threshold are not present in the G_rs .txt files, so
    they are recovered from the companion .out written by the same run.
    """
    import hashlib
    lines = ["# ---- provenance " + "-" * 58]
    dirs = {str(Path(fp).resolve().parent) for fp in grs_files.values()}
    for d in sorted(dirs):
        lines.append(f"#   G_rs directory : {d}")

    settings = {}
    for plane, fp in sorted(grs_files.items()):
        p = Path(fp)
        try:
            h = hashlib.sha256(p.read_bytes()).hexdigest()[:10]
        except OSError:
            h = "unreadable"
        try:
            mt = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        except OSError:
            mt = "?"
        lines.append(f"#   {plane:<5} <- {p.name}   sha256:{h}   {mt}")
        out = p.with_suffix(".out")
        if out.exists() and not settings:
            for line in out.read_text(errors="replace").splitlines():
                for key in ("Orbital family", "Threshold", "Start orbital",
                            "End orbital", "HOMO index", "LUMO index"):
                    if line.strip().startswith(key):
                        settings[key] = line.split(":", 1)[1].strip()

    if settings:
        win = ""
        if "Start orbital" in settings and "End orbital" in settings:
            win = f"MOs {settings['Start orbital']}-{settings['End orbital']} (0-based)"
        lines.append(f"#   G_rs settings  : {win}"
                     f"{'  family=' + settings['Orbital family'] if 'Orbital family' in settings else ''}"
                     f"{'  threshold=' + settings['Threshold'] if 'Threshold' in settings else ''}")
    else:
        lines.append("#   G_rs settings  : companion .out not found — window unknown")

    if args is not None:
        manual = getattr(args, "manual_path", None)
        scoring = getattr(args, "scoring", "?")
        if manual:
            lines.append(f"#   routing        : manual path(s) {manual} (pathfinder disabled)")
            lines.append(f"#   score          : {scoring}  (evaluated on the given route)")
        else:
            # The word 'greedy' used to be hardcoded here, so every report and
            # .pml produced with --scoring widest since 2026-09-18 records a
            # router it did not use.
            router = getattr(args, "router", None) or (
                ROUTER_EXACT if scoring in EXACTLY_OPTIMISABLE else ROUTER_GREEDY)
            optimised = "optimised" if router == ROUTER_EXACT else "evaluated on the walk"
            lines.append(f"#   routing        : router={router}  scoring={scoring}"
                         f"  ({optimised})")
            # walk is meaningless for an exact router: find_widest_path and its
            # siblings never consult it, so printing walk=free would be a more
            # authoritative-looking lie than the one this block used to tell.
            walk = getattr(args, "walk", "?")
            lines.append(f"#   walk           : "
                         f"{walk if router == ROUTER_GREEDY else 'n/a (exact router)'}")
            lines.append(f"#   endpoints      : source={getattr(args,'source','?')}"
                         f"  target={getattr(args,'target','?')}")
            via = getattr(args, "via", None)
            if via:
                lines.append(f"#   via            : {via}"
                             f"  ({'all, in order' if getattr(args,'via_all',False) else 'any one'})")
            top = getattr(args, "top", 1)
            if top and top > 1:
                lines.append(f"#   top            : {top} routes per source "
                             f"(alternatives, not one per source)")
        gfilt = getattr(args, "graph_filter", "none")
        if gfilt and gfilt != "none":
            lines.append(f"#   graph filter   : {gfilt}  (route is a LOWER BOUND on the "
                         f"unrestricted optimum: back-tracking hops are excluded)")
        lines.append(f"#   ranking        : higher score is better"
                     f"  (units: {'scale-invariant' if scoring in EXACTLY_OPTIMISABLE else 'Ha^-1, unit-dependent'})")
        lines.append(f"#   threshold      : {getattr(args,'threshold',0.0)}"
                     f"   max-hops: {getattr(args,'max_hops','?')}")
        lines.append(f"#   spin           : {getattr(args,'spin',None) or 'restricted/auto'}")
        planes = getattr(args, "planes", None)
        lines.append(f"#   planes         : {' '.join(planes) if planes else 'all available'}")
    # A figure outlives the data behind it, and the MEANING of --scoring widest
    # and --top changed on 2026-09-19. Without this stamp a pre- and a
    # post-refactor report are indistinguishable.
    lines.append(f"#   router code    : psychopompos.py sha256:{_self_sha256()}")
    lines.append("# " + "-" * 74)
    return lines


def write_pymol_script(analysis: PathwayAnalysis, pdb_path: str,
                       filepath: str, top_n: int = 10,
                       label_all: bool = False,
                       grs_files: Optional[Dict[str, str]] = None,
                       args=None):
    """Generate a PyMOL .pml script to visualise the top pathways."""
    pws = analysis.pathways[:top_n]
    if not pws:
        log.warning("No pathways to visualise")
        return

    # 18-colour palette
    colours = [
        (0.90, 0.20, 0.20), (0.20, 0.60, 0.90), (0.20, 0.80, 0.40),
        (0.95, 0.60, 0.10), (0.70, 0.30, 0.85), (0.95, 0.85, 0.20),
        (0.00, 0.75, 0.75), (1.00, 0.40, 0.70), (0.55, 0.35, 0.20),
        (0.40, 0.85, 0.65), (0.85, 0.50, 0.50), (0.50, 0.50, 0.85),
        (0.75, 0.75, 0.30), (0.30, 0.50, 0.70), (0.90, 0.30, 0.60),
        (0.45, 0.70, 0.45), (0.80, 0.65, 0.80), (0.65, 0.80, 0.90),
    ]

    # Detect if this is a small molecule (< 200 atoms) or protein
    all_path_atoms = set()
    for pw in pws:
        all_path_atoms.update(pw.atoms)
    max_atom_id = max(all_path_atoms) if all_path_atoms else 100

    # Heuristic: if PDB has HETATM or max atom id < 200, treat as small molecule
    is_small_molecule = max_atom_id < 200
    try:
        with open(pdb_path) as pf:
            pdb_content = pf.read(4000)
            if "HETATM" in pdb_content and "ATOM  " not in pdb_content:
                is_small_molecule = True
    except IOError:
        pass

    # Use path relative to the PML file's directory, so the script is portable.
    # If PDB and PML are in the same directory, just use the filename.
    pml_dir = Path(filepath).resolve().parent
    pdb_resolved = Path(pdb_path).resolve()
    try:
        rel_pdb = pdb_resolved.relative_to(pml_dir)
    except ValueError:
        rel_pdb = pdb_resolved  # fallback to absolute if not relative

    with open(filepath, "w") as f:
        f.write(f"# Psychopompos — PyMOL Pathway Visualisation\n")
        f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Top {len(pws)} pathways\n")
        f.write(f"# NOTE: Open this script from its own directory:\n")
        f.write(f"#   cd {pml_dir} && pymol {Path(filepath).name}\n")
        if grs_files:
            f.write("#\n")
            for line in build_provenance(grs_files, args):
                f.write(line + "\n")
        f.write("\n")

        f.write(f"load {rel_pdb}, mol\n")
        f.write("set connect_mode, 1\n")  # use CONECT records for bonding
        f.write("bg_color white\n\n")

        if is_small_molecule:
            # Small molecule: show full structure as ball-and-stick
            f.write("# --- Full molecule (context) ---\n")
            f.write("hide everything, mol\n")
            f.write("show sticks, mol\n")
            f.write("show spheres, mol\n")
            f.write("set stick_radius, 0.10, mol\n")
            f.write("set sphere_scale, 0.20, mol\n")
            f.write("# Element colours for context\n")
            f.write("color gray80, mol and elem C\n")
            f.write("color gray60, mol and elem H\n")
            f.write("color red, mol and elem O\n")
            f.write("color blue, mol and elem N\n")
            f.write("color yellow, mol and elem S\n")
            f.write("color orange, mol and elem Fe\n")
            f.write("\n")
        else:
            # Protein: cartoon backbone, hide details
            f.write("hide everything\n")
            f.write("show cartoon, mol\n")
            f.write("set cartoon_transparency, 0.7\n")
            f.write("color gray60, mol\n\n")

        for idx, pw in enumerate(pws):
            r, g, b = colours[idx % len(colours)]
            cname = f"path_{idx + 1}"
            grp   = f"pathway_{idx + 1}"

            f.write(f"# --- Pathway {idx + 1}: {pw.source} → {pw.target}  "
                    f"Score={pw.total_score:.4e}  Hops={pw.n_hops} ---\n")
            f.write(f"set_color {cname}_color, [{r:.2f}, {g:.2f}, {b:.2f}]\n")

            # Select all atoms in pathway
            atom_sel = " or ".join(f"id {a}" for a in pw.atoms)
            f.write(f"select {cname}_atoms, ({atom_sel})\n")

            if is_small_molecule:
                # Highlight pathway atoms: thicker sticks + transparent spheres
                f.write(f"set stick_radius, 0.25, {cname}_atoms\n")
                f.write(f"set sphere_scale, 0.40, {cname}_atoms\n")
                f.write(f"set sphere_transparency, 0.5, {cname}_atoms\n")
                f.write(f"color {cname}_color, {cname}_atoms\n")
            else:
                f.write(f"show sticks, {cname}_atoms\n")
                f.write(f"set stick_radius, 0.3, {cname}_atoms\n")
                f.write(f"color {cname}_color, {cname}_atoms\n")
                f.write(f"show spheres, {cname}_atoms\n")
                f.write(f"set sphere_scale, 0.4, {cname}_atoms\n")
                f.write(f"set sphere_transparency, 0.5, {cname}_atoms\n")

            # Source atom: green, larger sphere
            f.write(f"set_color {cname}_src, [0.20, 0.75, 0.30]\n")
            f.write(f"select {cname}_source, id {pw.source}\n")
            f.write(f"set sphere_scale, 0.55, {cname}_source\n")
            f.write(f"set sphere_transparency, 0.35, {cname}_source\n")
            f.write(f"color {cname}_src, {cname}_source\n")

            # Target atom: blue, larger sphere
            f.write(f"set_color {cname}_tgt, [0.20, 0.40, 0.90]\n")
            f.write(f"select {cname}_target, id {pw.target}\n")
            f.write(f"set sphere_scale, 0.55, {cname}_target\n")
            f.write(f"set sphere_transparency, 0.35, {cname}_target\n")
            f.write(f"color {cname}_tgt, {cname}_target\n")

            # Draw pathway hops as dashed lines
            for i in range(len(pw.atoms) - 1):
                a1, a2 = pw.atoms[i], pw.atoms[i + 1]
                dname = f"{cname}_hop{i + 1}"
                f.write(f"distance {dname}, (id {a1}), (id {a2})\n")
                f.write(f"color {cname}_color, {dname}\n")
                f.write(f"hide labels, {dname}\n")
                f.write(f"set dash_width, 3.0, {dname}\n")
                f.write(f"set dash_gap, 0.15, {dname}\n")

            # Group all objects
            objs = f"{cname}_atoms"
            for i in range(len(pw.atoms) - 1):
                objs += f" {cname}_hop{i + 1}"
            f.write(f"group {grp}, {objs}\n\n")

        # --- Labels: all at the end so settings are consistent ---
        f.write("# --- Atom labels ---\n")
        f.write("set label_color, black\n")
        f.write("set label_size, 14\n")
        f.write("set label_position, [0, 0, 2.0]\n")
        f.write("set label_font_id, 7\n")  # bold sans-serif

        all_pathway_atoms = set()
        for pw in pws:
            all_pathway_atoms.update(pw.atoms)

        if label_all:
            # Every non-H atom gets its ID. Readable only for small molecules;
            # on a 100+ heavy-atom system this buries the pathway in numbers.
            non_path_sel = " or ".join(f"id {a}" for a in sorted(all_pathway_atoms))
            f.write(f'label mol and not elem H and not ({non_path_sel}), "%s" % ID\n')
        else:
            # Default: only pathway atoms carry labels (set just below).
            f.write("label mol, \"\"\n")

        # Label pathway atoms: source (S:N), target (T:N), intermediates (N)
        labeled = set()
        for pw in pws:
            if pw.source not in labeled:
                f.write(f'label id {pw.source}, "S:{pw.source}"\n')
                labeled.add(pw.source)
            if pw.target not in labeled:
                f.write(f'label id {pw.target}, "T:{pw.target}"\n')
                labeled.add(pw.target)
            for a in pw.atoms:
                if a not in labeled:
                    f.write(f'label id {a}, "{a}"\n')
                    labeled.add(a)

        f.write("\ndeselect\n")
        f.write("zoom mol, 3\n")
        f.write("set ray_shadow, 0\n")
        f.write("set antialias, 2\n")

    log.info("PyMOL script: %s", filepath)


# ── Output: Excel (optional) ───────────────────────────────────────

def write_excel(analysis: PathwayAnalysis, filepath: str,
                grs_files: Optional[Dict[str, str]] = None, args=None):
    """Write pathway data to Excel if openpyxl is available."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment
    except ImportError:
        log.warning("openpyxl not installed — skipping Excel output")
        return

    ai = analysis.atom_info
    wb = Workbook()

    # ── Summary sheet
    ws = wb.active
    ws.title = "Summary"
    stats = analysis.statistics()
    if stats:
        ws.append(["Metric", "Value"])
        for key, val in stats.items():
            ws.append([key, val])

    # ── All pathways sheet
    ws2 = wb.create_sheet("Pathways")
    ws2.append(["Rank", "Plane", "Source", "Target", "Score",
                "Distance (Å)", "Hops", "Pathway"])
    for pw in analysis.pathways[:500]:
        ws2.append([pw.rank, pw.plane, pw.source, pw.target,
                    pw.total_score, pw.total_distance, pw.n_hops,
                    pw.arrow_str(ai)])

    # ── Crossing sheet
    ws3 = wb.create_sheet("Crossings")
    ws3.append(["Rank", "Atom", "Info", "Crossings"])
    for rank, (atom, count) in enumerate(analysis.crossing_frequency()[:100], 1):
        lbl = ai.get(atom, AtomInfo(atom)).short_label
        ws3.append([rank, atom, lbl, count])

    # Per-plane sheets
    for plane, pws in analysis.by_plane().items():
        ws_p = wb.create_sheet(plane)
        ws_p.append(["Rank", "Source", "Target", "Score",
                     "Distance", "Hops", "Pathway"])
        for pw in pws[:200]:
            ws_p.append([pw.rank, pw.source, pw.target,
                         pw.total_score, pw.total_distance, pw.n_hops,
                         pw.arrow_str(ai)])

    # Provenance sheet. The xlsx and docx are the formats most likely to be
    # circulated, and until now neither recorded which data or which score
    # produced them.
    if grs_files is not None:
        ws_p = wb.create_sheet("Provenance")
        for line in build_provenance(grs_files, args):
            ws_p.append([line.lstrip("# ").rstrip()])

    wb.save(filepath)
    log.info("Excel report: %s", filepath)


# ── Output: Word Document (optional) ───────────────────────────────

def write_docx(analysis: PathwayAnalysis, filepath: str,
               graph_stats: Dict[str, Dict] = None,
               grs_files: Optional[Dict[str, str]] = None, args=None):
    """Write a Word document report if python-docx is available."""
    try:
        from docx import Document
        from docx.shared import Pt, Inches, Cm, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        log.warning("python-docx not installed — skipping Word output")
        return

    ai = analysis.atom_info
    stats = analysis.statistics()

    doc = Document()

    # Title
    p = doc.add_heading("Psychopompos", level=0)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph("Electron Transfer Pathway Report")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # Summary
    doc.add_heading("Summary Statistics", level=1)
    if stats:
        tbl = doc.add_table(rows=1, cols=2)
        tbl.style = "Light Grid Accent 1"
        tbl.rows[0].cells[0].text = "Metric"
        tbl.rows[0].cells[1].text = "Value"
        for key, val in stats.items():
            row = tbl.add_row()
            row.cells[0].text = key
            row.cells[1].text = f"{val:.6e}" if isinstance(val, float) else str(val)

    # Top pathways
    doc.add_heading("Top Pathways", level=1)
    tbl = doc.add_table(rows=1, cols=6)
    tbl.style = "Light Grid Accent 1"
    for i, h in enumerate(["#", "Plane", "S→T", "Score", "Hops", "Path"]):
        tbl.rows[0].cells[i].text = h
    for pw in analysis.pathways[:30]:
        row = tbl.add_row()
        row.cells[0].text = str(pw.rank)
        row.cells[1].text = pw.plane
        row.cells[2].text = f"{pw.source}→{pw.target}"
        row.cells[3].text = f"{pw.total_score:.4e}"
        row.cells[4].text = str(pw.n_hops)
        row.cells[5].text = pw.arrow_str(ai)

    # Crossing frequency
    crossings = analysis.crossing_frequency()
    if crossings:
        doc.add_heading("Atom Crossing Frequency", level=1)
        tbl = doc.add_table(rows=1, cols=4)
        tbl.style = "Light Grid Accent 1"
        for i, h in enumerate(["Rank", "Atom", "Info", "Crossings"]):
            tbl.rows[0].cells[i].text = h
        for rank, (atom, count) in enumerate(crossings[:20], 1):
            row = tbl.add_row()
            row.cells[0].text = str(rank)
            row.cells[1].text = str(atom)
            row.cells[2].text = ai.get(atom, AtomInfo(atom)).short_label
            row.cells[3].text = str(count)

    if grs_files is not None:
        doc.add_heading("Provenance", level=1)
        for line in build_provenance(grs_files, args):
            txt = line.lstrip("# ").rstrip()
            if txt and not set(txt) <= {"-"}:
                para = doc.add_paragraph(txt)
                para.paragraph_format.space_after = Pt(0)
                for run in para.runs:
                    run.font.name = "Consolas"
                    run.font.size = Pt(8)

    doc.save(filepath)
    log.info("Word report: %s", filepath)


# ── Main ────────────────────────────────────────────────────────────

def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="psychopompos",
        description=(
            "PSYCHOPOMPOS — The Electron Pathway Router for HERMES\n"
            "Ψυχοπομπός: Guide of electrons through the molecular bridge"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s ./benzene/gaussNBO7/ -s 1-6 -t 7-12\n"
            "  %(prog)s ./cytochrome_c/ -s 42 -t 108 --pdb cyt_c.pdb --top 10\n"
            "  %(prog)s . -s 1 -t 30 --threshold 0.001 --output results\n"
            "  %(prog)s . -s 8 -t 30 --via '4 9 11'          # best path via any cubane S\n"
            "  %(prog)s . -s 8 -t 30 --via '4 35' --via-all  # force path through 4 then 35\n"
        ),
    )
    parser.add_argument("directory",
                        help="Directory containing HERMES G_rs output files (*_XY.txt etc.)")
    parser.add_argument("-s", "--source", default=None,
                        help="Source atom(s): single, range, or list (e.g. '1-5 7 9-11'). "
                             "Required unless --manual-path is used.")
    parser.add_argument("-t", "--target", default=None,
                        help="Target atom(s): single, range, or list. "
                             "Required unless --manual-path is used.")
    parser.add_argument("--manual-path", action="append", default=None,
                        metavar="ATOMS",
                        help="Draw an explicit atom sequence instead of routing, "
                             "e.g. --manual-path '79,75,84'. First atom is the source, "
                             "last is the target. G_rs values are looked up from the "
                             "data; only the route is manual. Repeatable. Bypasses the "
                             "pathfinder entirely — use for figures and for reporting "
                             "specific atom pairs.")
    parser.add_argument("--via", default=None,
                        help="Intermediate atoms: path must pass through at least ONE "
                             "of these atoms (e.g. '--via 4 9 11' = via any cubane S). "
                             "Accepts same format as --source/--target.")
    parser.add_argument("--via-all", action="store_true",
                        help="With --via: require path to pass through ALL via atoms "
                             "in the given order, not just one.")
    parser.add_argument("--pdb", default=None,
                        help="PDB file for structural annotation (optional)")
    parser.add_argument("--top", type=int, default=1,
                        help="Number of alternative routes PER SOURCE (default: 1). "
                             "Requires --router exact; the greedy walk yields one "
                             "route per source and warns if more are requested. "
                             "For widest/lex the alternatives are successive "
                             "capacity tiers; for series, successive removals of "
                             "the weakest hop. See Pathfinder.find_k_best.")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Minimum |G_rs| to include an edge (default: 0.0)")
    parser.add_argument("--max-hops", type=int, default=500,
                        help="Maximum hops per path (default: 500)")
    parser.add_argument("--scoring",
                        choices=["product", "bottleneck", "widest", "lex",
                                 "series", "pprod"],
                        default="product",
                        help="Score (the number): 'product' = ∏|G_rs| (default); "
                             "'bottleneck' = multiply only when |G| < running score; "
                             "'widest' = min|G_rs| along the route; "
                             "'lex' = widest, then fewest hops among the ties; "
                             "'series' = series conductance 1/sum(1/|G_rs|), which "
                             "unlike 'widest' penalises route length. product and "
                             "bottleneck are unit-dependent and defined in Ha^-1.")
    # xi in the papers. NOT the chemical potential mu = -(IP+EA)/2 that sets E_F;
    # the two were both written mu until 2026-09-29. --mu stays as an alias so
    # existing scripts keep working, and dest is unchanged so args.mu still reads it.
    parser.add_argument("--hop-penalty", "--mu", type=float, default=0.0, dest="mu",
                        help="Per-hop penalty xi for --scoring pprod: maximise "
                             "prod|G_rs| * exp(-xi * hops). On an unrestricted "
                             "graph this is exactly solvable only for "
                             "xi >= log(max|G_rs|), and the router says what that "
                             "is for your graph if you go below it. Under "
                             "--graph-filter monotone any xi is exact. "
                             "--mu is accepted as a deprecated alias.")
    parser.add_argument("--graph-filter", choices=["none", "monotone"],
                        default="none",
                        help="Restrict the graph before routing. 'monotone' keeps "
                             "only hops that strictly decrease the graph distance "
                             "to the acceptor set, which makes the graph acyclic "
                             "and the PRODUCT score exactly optimisable in O(V+E). "
                             "It forbids routes that double back, so the answer is "
                             "a lower bound on the unrestricted optimum -- say so "
                             "wherever the number is reported.")
    parser.add_argument("--router", choices=["greedy", "exact"], default=None,
                        help="How the route is found, independently of --scoring. "
                             "'greedy' walks downhill and scores the finished route; "
                             "'exact' optimises the score itself (only possible for "
                             "widest). Default: exact for widest, greedy otherwise, "
                             "which reproduces the historical behaviour.")
    parser.add_argument("--walk", choices=["free", "noreturn"],
                        default="noreturn",
                        help="Walk mode: 'noreturn' = block visited atoms + source group "
                             "(default, original eRoutes), 'free' = block only previous atom")
    parser.add_argument("--spin", choices=["alpha", "beta"], default=None,
                        help="Spin channel for UHF systems (alpha or beta)")
    parser.add_argument("--planes", nargs="+", default=None,
                        choices=["XY", "YZ", "XZ", "SHELL_SUM", "P_SUM", "axis", "ALL"],
                        help="Which planes to analyse (default: all available)")
    parser.add_argument("-o", "--output", default="psychopompos",
                        help="Output filename stem (default: 'psychopompos')")
    parser.add_argument("--checkpoint", default=None,
                        help="NAO checkpoint (.npz) for per-hop σ/π decomposition")
    parser.add_argument("--decompose", choices=["axis"], default=None,
                        help='Per-hop decomposition: "axis" for true chemical σ/π '
                             '(requires --checkpoint)')
    parser.add_argument("--window", default="HOMO-10:LUMO+10",
                        help="MO window for σ/π decomposition (default: HOMO-10:LUMO+10)")
    parser.add_argument("--no-html", action="store_true",
                        help="Skip HTML report")
    parser.add_argument("--no-excel", action="store_true",
                        help="Skip Excel report")
    parser.add_argument("--no-docx", action="store_true",
                        help="Skip Word document report")
    parser.add_argument("--pymol", action="store_true",
                        help="Generate PyMOL visualisation script (requires --pdb)")
    parser.add_argument("--pymol-top", type=int, default=10,
                        help="Number of pathways to show in PyMOL (default: 10)")
    parser.add_argument("--label-all", action="store_true",
                        help="Label every non-hydrogen atom with its ID in the PyMOL "
                             "script. Default is to label only the pathway atoms, which "
                             "is what you want for anything larger than a small molecule.")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose logging")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress non-error output")
    return parser


def main():
    parser = build_cli()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    elif args.quiet:
        logging.getLogger().setLevel(logging.WARNING)

    # ── Banner
    log.info("╔══════════════════════════════════════════════════╗")
    log.info("║  PSYCHOPOMPOS — Electron Pathway Router         ║")
    log.info("║  Ψυχοπομπός: Guide of electrons                 ║")
    log.info("╚══════════════════════════════════════════════════╝")

    # ── Parse inputs
    manual = args.manual_path or []
    if manual:
        sources, targets = [], []
        log.info("Manual path mode: %d path(s), pathfinder disabled", len(manual))
    else:
        if not args.source or not args.target:
            parser.error("-s/--source and -t/--target are required "
                         "unless --manual-path is used")
        sources = parse_atom_range(args.source)
        targets = parse_atom_range(args.target)
        if not sources:
            parser.error("No valid source atoms parsed from: " + args.source)
        if not targets:
            parser.error("No valid target atoms parsed from: " + args.target)
    waypoints = parse_atom_range(args.via) if args.via else []
    # Fail here rather than deep inside the routing loop, after the G_rs files
    # have been read: waypoint routing is greedy segments between checkpoints,
    # so an exact router cannot honour it.
    if waypoints:
        _effective_router = args.router or (
            ROUTER_EXACT if args.scoring in EXACTLY_OPTIMISABLE else ROUTER_GREEDY)
        if _effective_router == ROUTER_EXACT:
            parser.error(
                f"--via/--via-all is greedy-only, but --scoring {args.scoring} implies "
                f"--router exact. Add '--router greedy' to score the greedy via-route "
                f"with {args.scoring}, or drop --via for the exact optimum.")
    if not manual:
        log.info("Source atoms: %s", sources)
        log.info("Target atoms: %s", targets)
    if waypoints:
        log.info("Via waypoints: %s", waypoints)

    # ── Discover G_rs files
    grs_files = discover_grs_files(args.directory, spin=args.spin)
    if not grs_files:
        parser.error(f"No HERMES G_rs files found in {args.directory}")
    if args.decompose == "axis" and not args.checkpoint:
        parser.error("--decompose axis requires --checkpoint")

    for plane, fp in grs_files.items():
        log.info("Found %s: %s", plane, Path(fp).name)

    # ── Load PDB
    atom_info: Dict[int, AtomInfo] = {}
    if args.pdb:
        if not os.path.isfile(args.pdb):
            parser.error(f"PDB file not found: {args.pdb}")
        atom_info = parse_pdb(args.pdb)
        log.info("PDB loaded: %d atoms from %s", len(atom_info), args.pdb)

    # ── Build graphs
    graphs: Dict[str, MolecularGraph] = {}
    for plane, fp in grs_files.items():
        edges = parse_grs_file(fp)
        g = MolecularGraph.from_edges(edges, plane)
        graphs[plane] = g
        log.info("  %s graph: %d atoms, %d edges", plane, g.n_atoms, g.n_edges)

    # No SUMMED graph: pathway tracing on summed G_rs violates orbital
    # symmetry conservation — the walker would mix XY, YZ, and XZ couplings
    # at different hops, constructing chimeric paths where the electron
    # changes orbital angular momentum at every step.

    # Determine which planes to analyse.
    # SHELL_SUM is discovered and reported, but never routed unless named outright:
    # it is a checksum, not a coupling (see DEFAULT_EXCLUDED_PLANES).
    if args.planes:
        # Accept the pre-2026-09-17 spelling on the command line.
        renamed = [canonical_plane(p) for p in args.planes]
        if renamed != args.planes:
            log.info("P_SUM is the former name of SHELL_SUM; reading it as SHELL_SUM.")
        args.planes = renamed
    if args.planes and "ALL" not in args.planes:
        active_planes = [p for p in args.planes if p in graphs]
        requested_missing = [p for p in args.planes if p not in graphs]
        for p in requested_missing:
            log.warning("Requested plane %s has no G_rs file in %s", p, args.directory)
    else:
        active_planes = [p for p in graphs if p not in DEFAULT_EXCLUDED_PLANES]
        skipped = [p for p in graphs if p in DEFAULT_EXCLUDED_PLANES]
        if skipped:
            scope = "--planes ALL" if args.planes else "the default plane set"
            log.info("Excluded from %s: %s (checksum planes; name one explicitly, "
                     "e.g. --planes %s, to route it anyway)",
                     scope, ", ".join(skipped), skipped[0])

    if "SHELL_SUM" in active_planes:
        log.warning(SHELL_SUM_WARNING)

    if not active_planes:
        parser.error(
            "No routable planes selected. Found: "
            + (", ".join(graphs) or "none")
            + ". SHELL_SUM is excluded by default; pass --planes SHELL_SUM to override.")

    graph_stats = {p: {"n_atoms": graphs[p].n_atoms, "n_edges": graphs[p].n_edges}
                   for p in graphs}

    # ── Find pathways
    all_pathways: List[Pathway] = []
    for plane in active_planes:
        graph = graphs[plane]
        if args.threshold > 0:
            graph = graph.subgraph_above(args.threshold)
            log.info("  %s after threshold %.1e: %d atoms, %d edges",
                     plane, args.threshold, graph.n_atoms, graph.n_edges)

        finder = Pathfinder(graph, threshold=args.threshold,
                            scoring=args.scoring, walk=args.walk,
                            router=getattr(args, "router", None),
                            graph_filter=getattr(args, "graph_filter", "none"),
                            mu=getattr(args, "mu", 0.0))

        if manual:
            plane_paths = build_manual_pathways(graph, manual, scoring=args.scoring)
            all_pathways.extend(plane_paths)
            continue

        if waypoints:
            mode = "all in order" if args.via_all else "any one"
            log.info("Routing %s (via %s, %s): %d sources × %d targets ...",
                     plane, waypoints, mode, len(sources), len(targets))
            plane_paths = finder.find_all_pairs_via(sources, targets,
                                                    via_atoms=waypoints,
                                                    via_all=args.via_all,
                                                    top_k=args.top,
                                                    max_hops=args.max_hops)
        else:
            log.info("Routing %s: %d sources × %d targets, top-%d ...",
                     plane, len(sources), len(targets), args.top)
            plane_paths = finder.find_all_pairs(sources, targets,
                                                top_k=args.top,
                                                max_hops=args.max_hops)
        all_pathways.extend(plane_paths)
        log.info("  %s: %d pathways found", plane, len(plane_paths))

    if not all_pathways:
        log.warning("No pathways found for any source-target pair!")
        sys.exit(0)

    # Global re-ranking
    all_pathways.sort(key=lambda p: rank_key(p, args.scoring), reverse=True)

    # --top changes what every downstream truncation is a truncation OF. The
    # reports cut the ranked list at fixed depths (text 50, html 100, pymol
    # --pymol-top, xlsx 500/200, docx 30, console 5); with alternatives in the
    # list those slices can be several routes from one source rather than one
    # route from each of several. Nothing errors, so say it out loud.
    if getattr(args, "top", 1) > 1:
        n_src = len({pw.source for pw in all_pathways})
        log.warning("--top %d: %d pathways from %d distinct sources. Report "
                    "truncations rank alternatives alongside distinct sources; "
                    "a top-N list is no longer one route per source.",
                    args.top, len(all_pathways), n_src)
    for rank, pw in enumerate(all_pathways, 1):
        pw.rank = rank

    log.info("Total pathways: %d", len(all_pathways))

    # ── Per-hop σ/π annotation
    if args.decompose == "axis" and args.checkpoint:
        decompose_spin = args.spin or "alpha"
        annotate_pathways_sigma_pi(
            all_pathways, args.checkpoint, args.window, decompose_spin)

    # ── Analysis
    analysis = PathwayAnalysis(all_pathways, atom_info)

    # ── Generate outputs
    out_stem = args.output
    if os.sep in out_stem or "/" in out_stem:
        out_base = Path(out_stem)
    else:
        out_base = Path(args.directory) / out_stem
    out_base.parent.mkdir(parents=True, exist_ok=True)

    # Always: text report
    write_text_report(analysis, str(out_base) + ".txt", graph_stats,
                      grs_files=grs_files, args=args)

    # HTML
    if not args.no_html:
        write_html_report(analysis, str(out_base) + ".html", graph_stats,
                          grs_files=grs_files, args=args)

    # Excel
    if not args.no_excel:
        write_excel(analysis, str(out_base) + ".xlsx",
                    grs_files=grs_files, args=args)

    # Word
    if not args.no_docx:
        write_docx(analysis, str(out_base) + ".docx", graph_stats,
                   grs_files=grs_files, args=args)

    # PyMOL
    if args.pymol:
        if not args.pdb:
            log.warning("PyMOL output requires --pdb; skipping")
        else:
            write_pymol_script(analysis, args.pdb,
                               str(out_base) + ".pml",
                               top_n=args.pymol_top,
                               label_all=args.label_all,
                               grs_files=grs_files, args=args)

    # ── Print top 5 to console
    has_sp = any(s.sigma is not None for pw in all_pathways for s in pw.steps)
    print()
    print("  Top pathways:")
    print(f"  {'─' * 68}")
    for pw in all_pathways[:5]:
        line = (f"  #{pw.rank:<3d}  [{pw.plane:>6s}]  "
                f"{pw.source:>4d} → {pw.target:<4d}  "
                f"Score: {pw.total_score:.4e}  "
                f"Hops: {pw.n_hops}  "
                f"Dist: {pw.total_distance:.1f} Å")
        if has_sp:
            sigs = [s for s in pw.steps if s.sigma is not None]
            if sigs:
                ts = sum(abs(s.sigma) for s in sigs)
                tp = sum(abs(s.pi) for s in sigs)
                td = sum(abs(s.delta or 0.0) for s in sigs)
                den = ts + tp + td or 1.0
                line += f"  σ:{100*ts/den:.0f}% π:{100*tp/den:.0f}%"
                if td > 1e-15:
                    line += f" δ:{100*td/den:.0f}%"
        print(line)
        print(f"         {pw.arrow_str(atom_info)}")
    print(f"  {'─' * 68}")
    print()

    log.info("Done. Outputs written to %s.*", out_base)


if __name__ == "__main__":
    main()
