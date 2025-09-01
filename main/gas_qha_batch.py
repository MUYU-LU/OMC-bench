#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, glob, shutil, argparse
import numpy as np
import pandas as pd
from ase.io import read
from ase.vibrations import Vibrations
from calculator_factory import CalculatorFactory

KB_eV_per_K = 8.617333262145e-5   # eV/K
EV_TO_CM1   = 8065.54429          # 1 eV = 8065.54429 cm^-1

def detect_linear_by_co2(xyz_path: str) -> bool:
    name = os.path.basename(xyz_path).lower()
    if "co2" in name:
        return True
    try:
        with open(xyz_path, "r", errors="ignore", encoding="utf-8") as f:
            return "co2" in f.read().lower()
    except Exception:
        return False

def select_vib_modes(energies_eV, natoms, is_linear, threshold_eV):
    dof = 3*natoms - (5 if is_linear else 6)
    e = np.real(np.array(energies_eV, dtype=np.complex128))
    pos = e[e > threshold_eV]
    if pos.size < dof:
        print(f"[警告] 过滤后仅 {pos.size} 模式 < 期望 {dof}；改用阈值 0。")
        pos = e[e > 0.0]
    pos.sort()
    return pos[-dof:] if pos.size >= dof else pos

def evib_vs_T(vib_eps_eV, Tgrid):
    zpe = 0.5 * np.sum(vib_eps_eV)
    def thermal(t):
        x = vib_eps_eV / (KB_eV_per_K * t)
        return np.nansum(vib_eps_eV / (np.exp(x) - 1.0))
    thermal_part = np.array([thermal(t) for t in Tgrid])
    return zpe + thermal_part, zpe

def process_one(xyz_path, calc, delta, Tgrid, target_t, threshold, out_root):
    """返回一行汇总：[name, linear/nonlinear, ZPE, T*, Evib(T*), cRT(T*), Hth(T*)]"""
    name = os.path.splitext(os.path.basename(xyz_path))[0]
    is_linear = detect_linear_by_co2(xyz_path)
    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[开始] {name}  ({'线性' if is_linear else '非线性'})  -> {out_dir}")

    atoms = read(xyz_path, index=0)
    atoms.calc = calc
    # print(atoms)
    vib_name = os.path.join(out_dir, "vib")
    if os.path.isdir(vib_name):
        shutil.rmtree(vib_name)
    vib = Vibrations(atoms, name=vib_name, delta=delta)
    vib.run()
    eps = vib.get_energies()  # eV
    with open(os.path.join(out_dir, "all_modes_eV.dat"), "w", encoding="utf-8") as f:
        f.write("# index  energy_eV  (imag=1 for imaginary)\n")
        for i, val in enumerate(eps):
            if np.isreal(val):
                f.write(f"{i+1:4d}  {val.real:16.10f}  0\n")
            else:
                f.write(f"{i+1:4d}  {val.imag:16.10f}  1\n")

    # vibrational mode energies（振动模的能量）
    vib_eps = select_vib_modes(eps, atoms.get_global_number_of_atoms(), is_linear, threshold)
    if np.size(vib_eps) == 0:
        raise ValueError(
            f"{name}: 没有可用的正振动能量（可能阈值过高或频率计算异常）。"
            "建议降低 --threshold（如 1e-6）或检查计算器/结构。"
        )

    np.savetxt(os.path.join(out_dir, "vib_energies_eV.dat"), vib_eps,
               header="vibrational mode energies (hbar*omega) in eV")
    np.savetxt(os.path.join(out_dir, "vib_freqs_cm-1.dat"), vib_eps * EV_TO_CM1,
               header="vibrational wavenumbers (cm^-1)")

    Evib_T, ZPE = evib_vs_T(vib_eps, Tgrid)
    c_coeff = 3.5 if is_linear else 4.0
    cRT = c_coeff * KB_eV_per_K * Tgrid
    Hth_T = Evib_T + cRT  # 不含电子能
    # 严格选取 target_t (K) 这一点；若不在 Tgrid 中则报错
    matches = np.where(np.isclose(Tgrid, target_t, rtol=0.0, atol=1e-12))[0]
    if matches.size == 0:
        raise ValueError(f"target_t={target_t} K 不在 Tgrid 中；请检查主程序是否已将其加入 Tgrid。")
    idx = int(matches[0])
    row = [name, "linear" if is_linear else "nonlinear",
           float(ZPE), float(Tgrid[idx]),
           float(Evib_T[idx]), float(cRT[idx]), float(Hth_T[idx])]
    vib.clean()
    print(f"[完成] {name} 输出完毕。")
    return row

def main():
    ap = argparse.ArgumentParser(description="Batch gas-phase QHA (thermal-only)")
    ap.add_argument('--input_dir', required=True, help="xyz文件目录")
    ap.add_argument('--model_name', required=True)
    ap.add_argument('--config_json', default="calculator_defs.json")
    ap.add_argument("--delta", type=float, default=0.01, help="Vibrations 位移（Å, 笛卡尔）")
    ap.add_argument("--outdir", default="results/task_5/gas_qha", help="输出根目录（<outdir>/<xyz前缀>/）")
    ap.add_argument("--threshold", type=float, default=1e-3, help="剔除近零频的能量阈值（eV）")
    args = ap.parse_args()

    xyz_list = sorted(glob.glob(os.path.join(args.input_dir, "*.extxyz")))
    if not xyz_list:
        raise FileNotFoundError(f"目录 {args.input_dir} 未找到 .xyz 文件。")
    os.makedirs(args.outdir, exist_ok=True)

    calc = CalculatorFactory.from_config(args.model_name, args.config_json)
    sublimation_exp_data_determine = pd.read_csv("sublimation_exp_data_determine.csv")
    summary_rows = []
    for xyz in xyz_list:
        name = os.path.splitext(os.path.basename(xyz))[0]
#        target_t = sublimation_exp_data_determine[sublimation_exp_data_determine["OMC"] == name]["Temperature"]
        # 默认温度网格，并把 target_t 加入网格（去重并升序）
        for omc in sublimation_exp_data_determine["OMC"].values:
            if omc in name:
                target_t = sublimation_exp_data_determine[sublimation_exp_data_determine["OMC"] == omc]["Temperature"]
                break
        Tgrid = np.arange(10.0, 310.0 + 1e-9, 10.0)
        Tgrid = np.unique(np.append(Tgrid, float(target_t)))

        try:
            row = process_one(xyz, calc, args.delta,
                              Tgrid, target_t, args.threshold, args.outdir)
            summary_rows.append(row)
        except Exception as e:
            print(f"[错误] 处理 {xyz} 失败：{e}")

    # 统一写出汇总
    summary_path = os.path.join(args.outdir, "gasqha_summary.csv")
    summary_df = pd.DataFrame(summary_rows, columns=[
        "OMC", "linear?", "ZPE(eV)", "T*(K)", "Evib(T*)(eV)", "cRT(T*)(eV)",
        "H_thermal(T*)(eV)"])
    summary_df["H_thermal(T*)(kJ/mol)"] = summary_df["H_thermal(T*)(eV)"] * 96.485
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[汇总] 已写出 {summary_path}")

if __name__ == "__main__":
    main()
