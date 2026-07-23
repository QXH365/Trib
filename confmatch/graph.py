#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-SMILES molecular topology: bonds, rigid fragments, torsions, allowed Fourier modes.

All 6 conformers of a SMILES share the SAME atom ordering (verified), so topology is
computed ONCE per SMILES from one conformer's geometry and reused for the whole group.

Bond perception: RDKit `rdDetermineBonds.DetermineBonds` from the 3D structure (atom order
matches the coordinates). Falls back to a covalent-radius distance graph (~3% of molecules
where DetermineBonds raises), in which case bond orders are unknown and every non-ring bond
between two non-terminal atoms is treated as a rotatable candidate -- the IB gate then decides
whether it is really free (this is exactly the doc's "let the gate discover it" stance).

Rigid fragments = connected components after cutting rotatable bonds, with fused/spiro rings
merged (union-find over rings that share atoms) so a ring system stays one rigid body.

Torsion d for a rotatable bond (j,k): quadruple (a, j, k, b) with a a heavy-ish neighbor of j
(not k) and b of k (not j), chosen by RDKit canonical rank so the SAME reference atoms are used
across all conformers. `sym_order` (C_n) gives the allowed Fourier modes {k : n | k}.
"""

import os
import pickle

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# covalent radii (Angstrom), enough for the elements in QM9 (H C N O F)
_COVALENT = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
}
ROT_SMARTS = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")


def _xyz_block(symbols, coords):
    lines = [str(len(symbols)), ""]
    for s, (x, y, z) in zip(symbols, coords):
        lines.append(f"{s} {float(x):.6f} {float(y):.6f} {float(z):.6f}")
    return "\n".join(lines)


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _distance_bonds(symbols, coords, tol=0.45):
    """Fallback connectivity from covalent radii. Returns list of (i,j) with i<j."""
    n = len(symbols)
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    bonds = []
    for i in range(n):
        ri = _COVALENT.get(symbols[i], 0.77)
        for j in range(i + 1, n):
            rj = _COVALENT.get(symbols[j], 0.77)
            if d[i, j] < ri + rj + tol:
                bonds.append((i, j))
    return bonds


def _rings_from_bonds(n, bonds):
    """Cheap ring detection via cycle basis (only needed on the fallback path)."""
    import networkx as nx  # optional; guarded below

    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(bonds)
    return [set(c) for c in nx.cycle_basis(g)]


def _build_from_mol(mol):
    """mol: sanitized RDKit mol with bond orders and 3D-consistent atom order."""
    n = mol.GetNumAtoms()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    rot = [tuple(sorted(m)) for m in mol.GetSubstructMatches(ROT_SMARTS)]
    rings = [set(r) for r in Chem.GetSymmSSSR(mol)]
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    neighbors = {i: [nb.GetIdx() for nb in mol.GetAtomWithIdx(i).GetNeighbors()] for i in range(n)}
    return n, bonds, rot, rings, ranks, neighbors


def _fragments(n, bonds, rot, rings):
    """Connected components after removing rotatable bonds; then merge rings sharing atoms."""
    rotset = set(rot)
    uf = _UnionFind(n)
    for (a, b) in bonds:
        if tuple(sorted((a, b))) in rotset:
            continue
        uf.union(a, b)
    # merge fused / spiro rings (share >=1 atom) into one rigid body
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if rings[i] & rings[j]:
                a = next(iter(rings[i]))
                b = next(iter(rings[j]))
                uf.union(a, b)
    # also glue every ring's atoms together (a ring is one rigid body even if a
    # ring bond happened to be flagged rotatable, which shouldn't happen but be safe)
    for r in rings:
        r = list(r)
        for a in r[1:]:
            uf.union(r[0], a)
    roots = {}
    frag_id = np.empty(n, dtype=np.int64)
    for i in range(n):
        r = uf.find(i)
        if r not in roots:
            roots[r] = len(roots)
        frag_id[i] = roots[r]
    return frag_id, len(roots)


def _pick_ref(atom, exclude, neighbors, ranks):
    """Pick reference neighbor of `atom` (not `exclude`) with lowest canonical rank."""
    cands = [x for x in neighbors[atom] if x != exclude]
    if not cands:
        return None
    return min(cands, key=lambda x: ranks[x])


def _sym_order_side(mol, center, other, eq_ranks):
    """Rotational symmetry C_n of the substituents on `center` about the (center--other) axis.

    Per-SIDE, unlike _sym_order which takes the max over both. Masking needs the sides separately:
    if the side being HIDDEN is symmetric, rotating it maps it onto itself, so its torsion angle
    names the same physical structure for every value in the period and asking a model to predict
    it is asking it to distinguish identical things. If the side left VISIBLE is symmetric, the
    reference atom is an arbitrary choice among equivalents, so the angle is only defined modulo
    the period -- meaningful, but it has to be folded."""
    atom = mol.GetAtomWithIdx(center)
    subs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetIdx() != other]
    if not subs:
        return 1
    from collections import Counter
    c = Counter(eq_ranks[s] for s in subs)
    top = max(c.values())
    n_h = sum(1 for s in subs if mol.GetAtomWithIdx(s).GetAtomicNum() == 1)
    if top >= 3 or (n_h == 3 and len(subs) == 3):     # methyl-like: 3 equivalent substituents
        return 3
    if top == 2 and atom.GetIsAromatic():
        return 2
    return 1


def _sym_order(mol, j, k, eq_ranks=None):
    """Symmetry order of the torsion as a whole = max over the two sides (what RHE's mode mask
    uses). `eq_ranks` is passed in so the ranking is computed once per molecule, not per torsion."""
    if mol is None:
        return 1
    if eq_ranks is None:
        eq_ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    return max(_sym_order_side(mol, k, j, eq_ranks), _sym_order_side(mol, j, k, eq_ranks))


def _canon_smiles(mol):
    """Canonical SMILES with hydrogens IMPLICIT and stereochemistry DROPPED.

    Both choices exist to make this usable as a leakage key against an external corpus, and both
    were wrong in an earlier version in ways that failed silently.

    Implicit hydrogens: the mol coming out of DetermineBonds carries explicit Hs, and MolToSmiles
    then emits `[H]OC([H])([H])C([H])([H])[H]` where a downstream index stores `CCO`. Nothing
    matches, and a filter keyed on it passes everything through.

    No stereochemistry: perception from 3D coordinates ALWAYS assigns stereo, while a corpus index
    may store none, so `C[C@H](N)C(=O)O` and `CC(N)C(=O)O` fail to match -- measured at 19/20 on
    QM9-like molecules. That failure is worse than the first because it is PARTIAL: some molecules
    still match, so a "zero dropped" alarm never fires.

    Dropping stereo is also correct on the merits rather than merely convenient: ENANTIOMERS HAVE
    IDENTICAL IR AND RAMAN SPECTRA. Keying on isomeric SMILES would let the (R) form be pretrained
    on while the (S) form is held out, and the two spectra are numerically the same. The key has to
    be stereo-blind for the filter to mean anything.

    Returns None on failure. It must NOT fall back to MolToSmiles(mol): that returns the explicit-H
    form this docstring exists to rule out, silently converting a failure into a leak.
    """
    if mol is None:
        return None
    try:
        m = Chem.RemoveHs(Chem.Mol(mol))
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return None


def _assemble(mol, n, bonds, rot, rings, ranks, neighbors, symbols):  # noqa: C901
    """Shared tail of the two entry points: fragments, torsions, symmetry orders, arrays."""
    frag_id, n_frag = _fragments(n, bonds, rot, rings)
    # CanonicalRankAtoms is the expensive call inside _sym_order and it does not depend on the
    # bond, so compute it once per molecule rather than once per torsion.
    eq_ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False)) if mol is not None else None

    # Fragment tree: nodes are rigid fragments, edges are the rotatable bonds that were cut.
    # Rotatable bonds are acyclic by definition, so this really is a tree, and its LEAVES are the
    # fragments attached by a single hinge -- the only ones worth masking (see mask_hinges below).
    frag_deg = np.zeros(n_frag, dtype=np.int64)
    for (a_, b_) in rot:
        if frag_id[a_] != frag_id[b_]:
            frag_deg[frag_id[a_]] += 1
            frag_deg[frag_id[b_]] += 1

    torsions, tor_sym, hinges = [], [], []
    for (j, k) in rot:
        a = _pick_ref(j, k, neighbors, ranks)
        b = _pick_ref(k, j, neighbors, ranks)
        if a is None or b is None:
            continue
        ti = len(torsions)
        torsions.append((a, j, k, b))
        sj = _sym_order_side(mol, j, k, eq_ranks) if mol is not None else 1
        sk = _sym_order_side(mol, k, j, eq_ranks) if mol is not None else 1
        tor_sym.append(max(sj, sk))
        fj, fk = int(frag_id[j]), int(frag_id[k])
        # A hinge is maskable if the fragment we would hide is a LEAF (masking an internal
        # fragment leaves its flanking pieces visible at their true relative pose, which pins the
        # hidden atoms down by bond lengths and angles -- that trains the rigid subspace, which is
        # identical across conformers and therefore exactly the non-discriminative part), and if
        # that hidden side is NOT symmetric (otherwise its angle is vacuous). The fold is the
        # VISIBLE side's symmetry, which makes the reference atom arbitrary within its period.
        if fj != fk:
            if frag_deg[fk] == 1 and sk == 1:
                hinges.append((ti, fk, sj))
            if frag_deg[fj] == 1 and sj == 1:
                hinges.append((ti, fj, sk))

    z = np.array([_atomic_num(s) for s in symbols], dtype=np.int64)
    edge_index = np.array(bonds, dtype=np.int64).T if bonds else np.zeros((2, 0), np.int64)
    return {
        "n_atom": n,
        "z": z,
        "edge_index": edge_index,            # (2, E) undirected pairs (i<j)
        "frag_id": frag_id,                  # (n,) atom -> fragment
        "n_frag": n_frag,
        "torsions": np.array(torsions, dtype=np.int64).reshape(-1, 4),  # (T,4)
        "tor_sym": np.array(tor_sym, dtype=np.int64).reshape(-1),        # (T,)
        # (H,3) [torsion_idx, fragment_to_hide, fold_n] -- pretraining targets
        "mask_hinges": np.array(hinges, dtype=np.int64).reshape(-1, 3),
        "used_rdkit": mol is not None,
        # Canonical SMILES of the perceived molecule. QM9S ships no SMILES at all, so this is the
        # only key on which an external corpus can be matched against the downstream split -- i.e.
        # the only way to filter leakage. Canonicalised by the SAME RDKit call on both sides, or
        # the match silently fails and the filter becomes a no-op.
        "smiles": _canon_smiles(mol),
    }


def build_graph_from_mol(mol):
    """Topology from an RDKit mol that ALREADY carries bond orders -- the GEOM case.

    GEOM ships each conformer as an rdkit mol, so the bond perception in build_graph() (XYZ ->
    DetermineBonds, which falls back to a covalent-radius graph on ~3% of molecules and then has
    to guess which bonds rotate) is not needed and should not be used: it can only lose
    information that is already correct in the file.
    """
    m = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    symbols = [a.GetSymbol() for a in m.GetAtoms()]
    n, bonds, rot, rings, ranks, neighbors = _build_from_mol(m)
    return _assemble(m, n, bonds, rot, rings, ranks, neighbors, symbols)


def build_graph(symbols, coords, charge=0):
    """Return a dict describing topology for one molecule (shared across its conformers)."""
    coords = np.asarray(coords, dtype=np.float64)
    n = len(symbols)
    mol = None
    try:
        raw = Chem.MolFromXYZBlock(_xyz_block(symbols, coords))
        m = Chem.Mol(raw)
        rdDetermineBonds.DetermineBonds(m, charge=int(charge))
        Chem.SanitizeMol(m)
        mol = m
    except Exception:
        mol = None

    if mol is not None:
        n, bonds, rot, rings, ranks, neighbors = _build_from_mol(mol)
    else:
        bonds = _distance_bonds(symbols, coords)
        try:
            rings = _rings_from_bonds(n, bonds)
        except Exception:
            rings = []
        deg = {i: 0 for i in range(n)}
        for (a, b) in bonds:
            deg[a] += 1
            deg[b] += 1
        ringset = set().union(*rings) if rings else set()
        ring_bond = set()
        for r in rings:
            r = list(r)
            for a in r:
                for b in r:
                    if a < b and (a, b) in set(map(tuple, map(sorted, bonds))):
                        ring_bond.add((a, b))
        rot = [tuple(sorted((a, b))) for (a, b) in bonds
               if deg[a] > 1 and deg[b] > 1 and tuple(sorted((a, b))) not in ring_bond]
        ranks = list(range(n))
        neighbors = {i: [] for i in range(n)}
        for (a, b) in bonds:
            neighbors[a].append(b)
            neighbors[b].append(a)

    return _assemble(mol, n, bonds, rot, rings, ranks, neighbors, symbols)


_PT = Chem.GetPeriodicTable()
def _atomic_num(sym):
    try:
        return _PT.GetAtomicNumber(sym)
    except Exception:
        return {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}.get(sym, 6)


def precompute_all(h5_path, cache_path):
    """Build and cache one graph per unique SMILES. Keyed by smiles string."""
    import h5py
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    cache = {}
    n_fallback = 0
    with h5py.File(h5_path, "r") as h5:
        sm = [s.decode() if isinstance(s, bytes) else s for s in h5["index/smiles"][:]]
        tid = h5["index/task_id"][:]
        seen = {}
        for s, t in zip(sm, tid):
            if s not in seen:
                seen[s] = int(t)
        conf = h5["conformers"]
        for i, (s, t) in enumerate(seen.items()):
            g = conf[str(t)]
            symbols = [x.decode() if isinstance(x, bytes) else x for x in g["atomic_symbols"][:]]
            coords = g["coords"][:]
            charge = int(g.attrs.get("charge", 0))
            gr = build_graph(symbols, coords, charge)
            if not gr["used_rdkit"]:
                n_fallback += 1
            cache[s] = gr
            if (i + 1) % 500 == 0:
                print(f"  graphs {i+1}/{len(seen)} (fallback so far {n_fallback})")
    print(f"[graphs] {len(cache)} molecules, {n_fallback} used distance-graph fallback")
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)
    return cache


if __name__ == "__main__":
    import sys
    h5 = sys.argv[1] if len(sys.argv) > 1 else "geom_qm9s_30000.h5"
    precompute_all(h5, "confmatch_graphs.pkl")
