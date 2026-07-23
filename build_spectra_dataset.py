#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 ir_pipeline / raman_pipeline 的计算结果按 task_id 合并成一个 HDF5 数据集。

每个构象需要同时有 IR 和 Raman 两条谱才会被收录; 只算出一条谱(或都没算出来)的
构象一律丢弃, 不做插值/补零。

数据来源(见 README):
  ir_pipeline/ir_results{,_extra}/shard*/task_<id>.npz
      字段: x,y(IR谱) / freq,inten / smiles / conf_index / geom_id / ...
      没有存优化后坐标, task_id 也没存成字段 -> 从文件名 task_<id>.npz 解析。
  raman_pipeline/raman_results{,_extra}/shard*/task_<id>.npz
      字段: x,y(Raman谱) / opt_symbols,opt_coords(优化后构象) / charge /
            task_id / smiles / conf_index / geom_id / ...
      (跑的是 run_shard_gpu_new.py, 比 run_shard_gpu.py 多存了优化构象)

两条流水线共用同一份 shard_packs(同一个 manifest 来的 task_id), 所以直接以
task_id 做 inner-join: 只有 IR、Raman 都成功的 task_id 才会写进最终数据集。
优化后构象只有 Raman 端落盘, 因为两边用的是同一理论级别(b3lypg/def2-tzvp)和
同一份初始几何, 这里以 Raman 结果里的 opt_symbols/opt_coords 作为该构象的
"优化后构象"。

输出 HDF5 结构:
  /wavenumber_cm1                      (n_grid,)               共享的谱图横轴(cm^-1)
  /index/task_id                       (N,) int64
  /index/smiles                        (N,) string
  /index/conf_index                    (N,) int64
  /index/geom_id                       (N,) string
  /index/n_heavy                       (N,) int64
  /index/split                         (N,) string
  /index/source                        (N,) string             base / extra
  /conformers/<task_id>/smiles         scalar string
  /conformers/<task_id>/atomic_symbols (n_atom,) string
  /conformers/<task_id>/coords         (n_atom, 3) float32      优化后坐标, Angstrom
  /conformers/<task_id>/ir_spectrum    (n_grid,) float32
  /conformers/<task_id>/raman_spectrum (n_grid,) float32
  /conformers/<task_id>/attrs: conf_index, geom_id, rel_energy, weight,
      n_heavy, split, charge, n_imag_ir, n_imag_raman, n_modes_ir,
      n_modes_raman, laser_nm, temperature, source

依赖: numpy, h5py (pip install h5py)

用法:
  python build_spectra_dataset.py --out spectra_dataset.h5
  # 自定义搜索路径(默认按当前仓库结构自动找):
  python build_spectra_dataset.py \
      --ir-root ir_pipeline/ir_results --ir-root ir_pipeline/ir_results_extra \
      --raman-root raman_pipeline/raman_results --raman-root raman_pipeline/raman_results_extra \
      --out spectra_dataset.h5
"""

import argparse
import glob
import os
import re
import sys
import time

import numpy as np
import h5py

TASK_RE = re.compile(r"task_(\d+)\.npz$")

DEFAULT_IR_ROOTS = [
    "ir_pipeline/ir_results",
    "ir_pipeline/ir_results_extra",
]
DEFAULT_RAMAN_ROOTS = [
    "raman_pipeline/raman_results",
    "raman_pipeline/raman_results_extra",
]


def source_tag(root):
    return "extra" if root.rstrip("/").endswith("_extra") else "base"


def iter_task_npz(root):
    """遍历 root/shard*/task_*.npz, 不会误吃 ._task_*.npz 之类的资源叉文件
    (glob 的 task_*.npz 要求文件名以 task_ 开头, ._ 开头的不匹配)。"""
    return glob.glob(os.path.join(root, "shard*", "task_*.npz"))


def load_ir_record(path):
    m = TASK_RE.search(os.path.basename(path))
    if not m:
        return None
    task_id = int(m.group(1))
    with np.load(path, allow_pickle=False) as d:
        rec = {
            "task_id": task_id,
            "smiles": str(d["smiles"]),
            "x": np.asarray(d["x"], dtype=np.float64),
            "ir_y": np.asarray(d["y"], dtype=np.float64),
            "conf_index": int(d["conf_index"]),
            "geom_id": str(d["geom_id"]),
            "rel_energy": float(d["rel_energy"]),
            "weight": float(d["weight"]),
            "n_heavy": int(d["n_heavy"]),
            "split": str(d["split"]),
            "n_imag_ir": int(d["n_imag"]),
            "n_modes_ir": int(d["n_modes"]),
        }
    return rec


def load_raman_record(path):
    with np.load(path, allow_pickle=False) as d:
        rec = {
            "task_id": int(d["task_id"]),
            "smiles": str(d["smiles"]),
            "x": np.asarray(d["x"], dtype=np.float64),
            "raman_y": np.asarray(d["y"], dtype=np.float64),
            "opt_symbols": [str(s) for s in d["opt_symbols"]],
            "opt_coords": np.asarray(d["opt_coords"], dtype=np.float64),
            "charge": int(d["charge"]),
            "conf_index": int(d["conf_index"]),
            "geom_id": str(d["geom_id"]),
            "rel_energy": float(d["rel_energy"]),
            "weight": float(d["weight"]),
            "n_heavy": int(d["n_heavy"]),
            "split": str(d["split"]),
            "n_imag_raman": int(d["n_imag"]),
            "n_modes_raman": int(d["n_modes"]),
            "laser_nm": float(d["laser_nm"]),
            "temperature": float(d["temperature"]),
        }
    return rec


def scan_roots(roots, loader, label):
    """扫描多个 root, 按 task_id 建索引; base/extra 之间 task_id 不应重复
    (两边用不同 shard_packs), 真撞上了就保留先出现的那份, 打印警告。"""
    records = {}
    for root in roots:
        if not os.path.isdir(root):
            print(f"[警告] {label} 目录不存在, 跳过: {root}")
            continue
        files = iter_task_npz(root)
        tag = source_tag(root)
        t0 = time.time()
        n_bad = 0
        for i, path in enumerate(files, 1):
            try:
                rec = loader(path)
            except Exception as e:
                n_bad += 1
                print(f"[跳过-读取失败] {path}: {type(e).__name__}: {e}")
                continue
            if rec is None:
                n_bad += 1
                continue
            tid = rec["task_id"]
            rec["source"] = tag
            if tid in records:
                print(f"[警告] {label} task_id={tid} 重复出现, 保留先扫到的那份"
                      f"(先: {records[tid]['source']}, 又见于: {tag})")
                continue
            records[tid] = rec
            if i % 5000 == 0:
                print(f"  {label} {root}: {i}/{len(files)} ({time.time()-t0:.0f}s)")
        print(f"[完成] {label} {root}: 读入 {len(files)-n_bad}/{len(files)} 个 npz")
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ir-root", action="append", dest="ir_roots", default=None,
                     help="IR 结果目录, 可重复传多个; 默认用 ir_results + ir_results_extra")
    ap.add_argument("--raman-root", action="append", dest="raman_roots", default=None,
                     help="Raman 结果目录, 可重复传多个; 默认用 raman_results + raman_results_extra")
    ap.add_argument("--out", default="spectra_dataset.h5", help="输出 HDF5 路径")
    ap.add_argument("--float64", action="store_true",
                     help="谱向量/坐标用 float64 存(默认 float32, 体积减半, 精度足够)")
    ap.add_argument("--compression", default="gzip", choices=["gzip", "lzf", "none"],
                     help="HDF5 数据集压缩方式")
    args = ap.parse_args()

    ir_roots = args.ir_roots or DEFAULT_IR_ROOTS
    raman_roots = args.raman_roots or DEFAULT_RAMAN_ROOTS
    dtype = np.float64 if args.float64 else np.float32
    compression = None if args.compression == "none" else args.compression

    print("=== 扫描 IR 结果 ===")
    ir_records = scan_roots(ir_roots, load_ir_record, "IR")
    print(f"IR 成功构象共 {len(ir_records)} 个\n")

    print("=== 扫描 Raman 结果 ===")
    raman_records = scan_roots(raman_roots, load_raman_record, "Raman")
    print(f"Raman 成功构象共 {len(raman_records)} 个\n")

    common_ids = sorted(set(ir_records) & set(raman_records))
    ir_only = len(ir_records) - len(common_ids)
    raman_only = len(raman_records) - len(common_ids)
    print(f"两条谱都成功的构象: {len(common_ids)} 个"
          f"(丢弃仅有 IR 的 {ir_only} 个, 仅有 Raman 的 {raman_only} 个)")
    if not common_ids:
        print("没有可用构象, 不生成文件。"); sys.exit(1)

    # 谱图横轴网格理论上两条流水线用的是同一套常数(X_MIN/X_MAX/X_N), 这里做一次
    # 一致性检查, 不一致说明理论级别/网格改过, 直接报错比悄悄用错网格安全。
    ref_x = ir_records[common_ids[0]]["x"]
    for tid in common_ids:
        if not (np.allclose(ir_records[tid]["x"], ref_x)
                and np.allclose(raman_records[tid]["x"], ref_x)):
            raise ValueError(f"task_id={tid} 的谱图横轴网格和其他构象不一致, "
                              f"说明混入了不同理论级别/网格的结果, 需要先排查。")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    str_dt = h5py.string_dtype(encoding="utf-8")

    print(f"\n写入 {args.out} ...")
    with h5py.File(args.out, "w") as h5:
        h5.attrs["description"] = "GEOM-QM9 conformer IR/Raman spectra (b3lypg/def2-tzvp)"
        h5.attrs["n_conformers"] = len(common_ids)
        h5.attrs["wavenumber_unit"] = "cm-1"
        h5.attrs["spectrum_unit"] = "arbitrary (Lorentzian-broadened)"
        h5.attrs["coords_unit"] = "Angstrom"
        h5.create_dataset("wavenumber_cm1", data=ref_x.astype(dtype),
                           compression=compression)

        # ---- 顶层索引表: 不用逐个打开 group 就能用 pandas 筛选 ----
        idx_task_id = np.array(common_ids, dtype=np.int64)
        idx_smiles = np.array([raman_records[t]["smiles"] for t in common_ids], dtype=object)
        idx_conf_index = np.array([raman_records[t]["conf_index"] for t in common_ids], dtype=np.int64)
        idx_geom_id = np.array([raman_records[t]["geom_id"] for t in common_ids], dtype=object)
        idx_n_heavy = np.array([raman_records[t]["n_heavy"] for t in common_ids], dtype=np.int64)
        idx_split = np.array([raman_records[t]["split"] for t in common_ids], dtype=object)
        idx_source = np.array([raman_records[t]["source"] for t in common_ids], dtype=object)

        grp_idx = h5.create_group("index")
        grp_idx.create_dataset("task_id", data=idx_task_id)
        grp_idx.create_dataset("smiles", data=idx_smiles, dtype=str_dt)
        grp_idx.create_dataset("conf_index", data=idx_conf_index)
        grp_idx.create_dataset("geom_id", data=idx_geom_id, dtype=str_dt)
        grp_idx.create_dataset("n_heavy", data=idx_n_heavy)
        grp_idx.create_dataset("split", data=idx_split, dtype=str_dt)
        grp_idx.create_dataset("source", data=idx_source, dtype=str_dt)

        # ---- 逐构象 group: smiles + 优化后构象 + IR/Raman 谱向量 ----
        grp_conf = h5.create_group("conformers")
        t0 = time.time()
        for i, tid in enumerate(common_ids, 1):
            ir_rec = ir_records[tid]
            ra_rec = raman_records[tid]
            if ir_rec["smiles"] != ra_rec["smiles"]:
                print(f"[警告] task_id={tid} 的 smiles 在 IR/Raman 结果里不一致: "
                      f"{ir_rec['smiles']!r} vs {ra_rec['smiles']!r}, 以 Raman 端为准")

            g = grp_conf.create_group(str(tid))
            g.create_dataset("smiles", data=ra_rec["smiles"], dtype=str_dt)
            g.create_dataset("atomic_symbols",
                              data=np.array(ra_rec["opt_symbols"], dtype=object), dtype=str_dt)
            g.create_dataset("coords", data=ra_rec["opt_coords"].astype(dtype),
                              compression=compression)
            g.create_dataset("ir_spectrum", data=ir_rec["ir_y"].astype(dtype),
                              compression=compression)
            g.create_dataset("raman_spectrum", data=ra_rec["raman_y"].astype(dtype),
                              compression=compression)

            g.attrs["task_id"] = tid
            g.attrs["conf_index"] = ra_rec["conf_index"]
            g.attrs["geom_id"] = ra_rec["geom_id"]
            g.attrs["rel_energy"] = ra_rec["rel_energy"]
            g.attrs["weight"] = ra_rec["weight"]
            g.attrs["n_heavy"] = ra_rec["n_heavy"]
            g.attrs["split"] = ra_rec["split"]
            g.attrs["charge"] = ra_rec["charge"]
            g.attrs["n_imag_ir"] = ir_rec["n_imag_ir"]
            g.attrs["n_imag_raman"] = ra_rec["n_imag_raman"]
            g.attrs["n_modes_ir"] = ir_rec["n_modes_ir"]
            g.attrs["n_modes_raman"] = ra_rec["n_modes_raman"]
            g.attrs["laser_nm"] = ra_rec["laser_nm"]
            g.attrs["temperature"] = ra_rec["temperature"]
            g.attrs["source"] = ra_rec["source"]

            if i % 5000 == 0:
                print(f"  写入 {i}/{len(common_ids)} ({time.time()-t0:.0f}s)")

    sz_mb = os.path.getsize(args.out) / 1024 ** 2
    print(f"\n完成: {args.out} | {len(common_ids)} 个构象 | {sz_mb:.1f} MB")


if __name__ == "__main__":
    main()
