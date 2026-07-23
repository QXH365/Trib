#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Episodes from the h5 dataset + padded-dense collation.

One *episode* = one SMILES with its K candidate conformers (geometries) and their K spectra
(IR + Raman). Because the split is SMILES-disjoint (train 3826 / test 1173, zero overlap),
this is an inductive retrieval task: at test the model sees unseen molecules, is given K
candidate geometries and ONE query spectrum, and must pick the matching conformer.

Training uses the full K x K contrastive matrix within a group (each conformer's spectrum is a
query against all K candidates), which maximally reuses the K spectra per molecule.

Collation pads to (B, K, N, .) with masks. Molecules are tiny (N <= ~30, K <= 6), so dense
padded tensors are cheap and far simpler than sparse scatter.
"""

import hashlib

import numpy as np
import torch
from torch.utils.data import Dataset

Z_LIST = [1, 6, 7, 8, 9]                      # H C N O F  (QM9 elements)
Z_TO_IDX = {z: i + 1 for i, z in enumerate(Z_LIST)}   # 0 reserved for padding
N_Z = len(Z_LIST) + 1


def _rand_rotation():
    """Uniform SO(3) rotation matrix (same R applied to all K conformers of a group)."""
    q = np.random.randn(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def smiles_split(smiles, test_frac=0.1, seed=0):
    """Deterministic SMILES-level train/test assignment.

    Hashing the SMILES (rather than shuffling a list) means the assignment depends only on the
    string itself: the train and test datasets are built independently yet are guaranteed
    disjoint, and adding or reordering molecules never reshuffles the existing ones. The split
    stays at the SMILES level -- all conformers of a molecule land on the same side, which is
    what makes the task inductive.
    """
    h = hashlib.blake2b(f"{seed}:{smiles}".encode("utf-8"), digest_size=8).digest()
    return "test" if int.from_bytes(h, "big") / 2 ** 64 < test_frac else "train"


class EpisodeDataset(Dataset):
    def __init__(self, h5_path, graphs, split="train", augment=True,
                 log_ir=True, min_k=2, cache_in_ram=True,
                 test_frac=0.1, split_seed=0, use_h5_split=False, max_imag=None):
        import h5py
        self.h5_path = h5_path
        self.graphs = graphs
        self.augment = augment
        self.log_ir = log_ir
        self._h5 = None
        self.episodes = []   # list of (smiles, [task_ids])

        with h5py.File(h5_path, "r") as h5:
            sm = [s.decode() if isinstance(s, bytes) else s for s in h5["index/smiles"][:]]
            tid = h5["index/task_id"][:]
            if use_h5_split:
                sp = [s.decode() if isinstance(s, bytes) else s for s in h5["index/split"][:]]
            else:
                # ignore the split stored in the h5 (~76/24) and re-derive a 90/10 one
                sp = [smiles_split(s, test_frac, split_seed) for s in sm]
            # Optionally drop conformers with imaginary frequencies. n_imag_ir / n_imag_raman are
            # written by build_spectra_dataset.py and were never read by anything: a nonzero count
            # means the geometry is a transition state or a failed optimisation, i.e. not a
            # conformer at all, and those have been sitting in BOTH the train and the test split.
            # Any "Bayes ceiling" measured on a set containing them is measuring the wrong thing.
            n_imag_drop = 0
            conf_grp = h5["conformers"] if max_imag is not None else None
            groups = {}
            for s, p, t in zip(sm, sp, tid):
                if p != split:
                    continue
                if conf_grp is not None:
                    a = conf_grp[str(int(t))].attrs
                    n_im = max(int(a.get("n_imag_ir", 0)), int(a.get("n_imag_raman", 0)))
                    if n_im > max_imag:
                        n_imag_drop += 1
                        continue
                groups.setdefault(s, []).append(int(t))
            if n_imag_drop:
                print(f"[data] {split}: dropped {n_imag_drop} conformers with >{max_imag} "
                      f"imaginary frequencies")
            for s, ts in groups.items():
                if len(ts) >= min_k and s in graphs:
                    self.episodes.append((s, sorted(ts)))
        self.episodes.sort(key=lambda e: e[0])   # order must not depend on h5 iteration order

        self.wn = None
        self._ram = None
        if cache_in_ram:
            self._load_ram()

    def _load_ram(self):
        import h5py
        self._ram = {}
        with h5py.File(self.h5_path, "r") as h5:
            self.wn = h5["wavenumber_cm1"][:].astype(np.float32)
            conf = h5["conformers"]
            for _, ts in self.episodes:
                for t in ts:
                    if t in self._ram:
                        continue
                    g = conf[str(t)]
                    self._ram[t] = (
                        g["coords"][:].astype(np.float32),
                        g["ir_spectrum"][:].astype(np.float32),
                        g["raman_spectrum"][:].astype(np.float32),
                    )

    def _h5file(self):
        import h5py
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def _get_conf(self, t):
        if self._ram is not None:
            return self._ram[t]
        g = self._h5file()["conformers"][str(t)]
        return (g["coords"][:].astype(np.float32),
                g["ir_spectrum"][:].astype(np.float32),
                g["raman_spectrum"][:].astype(np.float32))

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        smiles, ts = self.episodes[i]
        gr = self.graphs[smiles]
        n = gr["n_atom"]
        K = len(ts)
        coords = np.zeros((K, n, 3), np.float32)
        ir = np.zeros((K, len(self.wn)), np.float32)
        raman = np.zeros((K, len(self.wn)), np.float32)
        for kk, t in enumerate(ts):
            c, a, b = self._get_conf(t)
            coords[kk] = c
            ir[kk] = a
            raman[kk] = b
        if self.augment:
            R = _rand_rotation().astype(np.float32)          # same R for all K
            coords = coords @ R.T
        # centre each conformer (translation invariance; PaiNN uses only differences anyway)
        coords = coords - coords.mean(axis=1, keepdims=True)
        if self.augment:
            # spectrum augmentation (regularisation): per-measurement additive noise + a small
            # SHARED calibration shift across the K spectra (so it adds no spurious discriminative
            # signal). physically negligible (<=3 cm^-1) but a strong regulariser against memorising.
            ir = ir + np.random.randn(*ir.shape).astype(np.float32) * 0.02 * ir.std()
            raman = raman + np.random.randn(*raman.shape).astype(np.float32) * 0.02 * raman.std()
            shift = int(np.random.randint(-3, 4))
            if shift:
                ir = _shift_spectrum(ir, shift)
                raman = _shift_spectrum(raman, shift)
        return {
            "z": gr["z"],
            "coords": coords,                 # (K,n,3)
            "edge_index": gr["edge_index"],
            "frag_id": gr["frag_id"],
            "n_frag": gr["n_frag"],
            "torsions": gr["torsions"],
            "tor_sym": gr["tor_sym"],
            "ir": ir, "raman": raman,
            "n_atom": n, "K": K,
        }


def _shift_spectrum(x, shift):
    """Shift along the wavenumber axis, filling the vacated edge instead of wrapping.

    np.roll wraps: a positive shift moves intensity from the high-wavenumber end round to the low
    end, i.e. it can drop an O-H stretch band at ~3400 cm^-1 into the far fingerprint region. The
    shift is only +-3 bins so the amount moved is small, but it is unphysical and it lands exactly
    on the fingerprint boundary. Edge-padding is what a real calibration offset does.
    """
    n = x.shape[-1]
    out = np.zeros_like(x)
    if shift > 0:
        out[..., shift:] = x[..., :n - shift]
        out[..., :shift] = x[..., :1]
    else:
        out[..., :n + shift] = x[..., -shift:]
        out[..., n + shift:] = x[..., -1:]
    return out


def _proc_spectrum(x, log_ir):
    # per-spectrum normalisation: log1p (IR spans 0..500) then standardise
    if log_ir:
        x = np.log1p(np.maximum(x, 0.0))
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True) + 1e-6
    return (x - mu) / sd


def collate(batch, k_fourier=3):
    B = len(batch)
    Nmax = max(b["n_atom"] for b in batch)
    Kmax = max(b["K"] for b in batch)
    Fmax = max(b["n_frag"] for b in batch)
    Tmax = max(1, max(len(b["torsions"]) for b in batch))
    W = batch[0]["ir"].shape[-1]
    n_modes = k_fourier + 1

    z = np.zeros((B, Nmax), np.int64)
    atom_mask = np.zeros((B, Nmax), np.float32)
    coords = np.zeros((B, Kmax, Nmax, 3), np.float32)
    conf_mask = np.zeros((B, Kmax), np.float32)
    adj = np.zeros((B, Nmax, Nmax), np.float32)
    frag_id = np.zeros((B, Nmax), np.int64)
    frag_mask = np.zeros((B, Fmax), np.float32)
    tors = np.zeros((B, Tmax, 4), np.int64)
    tor_mask = np.zeros((B, Tmax), np.float32)
    mode_mask = np.zeros((B, Tmax, n_modes), np.float32)
    ir = np.zeros((B, Kmax, W), np.float32)
    raman = np.zeros((B, Kmax, W), np.float32)

    for b, s in enumerate(batch):
        n, K = s["n_atom"], s["K"]
        z[b, :n] = np.array([Z_TO_IDX.get(int(zz), 0) for zz in s["z"]])
        atom_mask[b, :n] = 1.0
        coords[b, :K, :n] = s["coords"]
        conf_mask[b, :K] = 1.0
        for (i, j) in s["edge_index"].T:
            adj[b, i, j] = 1.0
            adj[b, j, i] = 1.0
        frag_id[b, :n] = s["frag_id"]
        frag_mask[b, :s["n_frag"]] = 1.0
        for ti, quad in enumerate(s["torsions"]):
            tors[b, ti] = quad
            tor_mask[b, ti] = 1.0
            nsym = int(s["tor_sym"][ti]) if len(s["tor_sym"]) else 1
            nsym = max(nsym, 1)
            for kk in range(n_modes):
                if kk % nsym == 0:
                    mode_mask[b, ti, kk] = 1.0
        ir[b, :K] = _proc_spectrum(s["ir"], True)
        raman[b, :K] = _proc_spectrum(s["raman"], False)

    return {
        "z": torch.from_numpy(z),
        "atom_mask": torch.from_numpy(atom_mask),
        "coords": torch.from_numpy(coords),
        "conf_mask": torch.from_numpy(conf_mask),
        "adj": torch.from_numpy(adj),
        "frag_id": torch.from_numpy(frag_id),
        "frag_mask": torch.from_numpy(frag_mask),
        "torsions": torch.from_numpy(tors),
        "tor_mask": torch.from_numpy(tor_mask),
        "mode_mask": torch.from_numpy(mode_mask),
        "ir": torch.from_numpy(ir),
        "raman": torch.from_numpy(raman),
    }
