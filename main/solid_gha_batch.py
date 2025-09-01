#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, glob, shutil, argparse, json
import numpy as np
import pandas as pd
from ase.io import read, write
from tqdm.auto import tqdm
from ase import Atoms
from calculator_factory import CalculatorFactory
from phonopy.structure.atoms import PhonopyAtoms
from phonopy import Phonopy
from phonopy import PhonopyQHA  # QHA

# 并行相关
from joblib import Parallel, delayed

# 可选 torch，用于设定当前设备（若计算器基于 torch）
try:
    import torch
except Exception:
    torch = None


def get_supercell_matrix(cell, min_len=12.0):
    """
    根据cell矩阵，计算每个方向扩胞数，使得扩胞后每边不小于min_len（Å）。
    cell: (3, 3) ASE cell
    返回 3x3整数超胞矩阵
    """
    lengths = np.linalg.norm(cell, axis=1)
    mults = np.ceil(min_len / lengths).astype(int)
    mults = np.maximum(mults, 1)
    return np.diag(mults)


def _compute_forces_worker(idx, cell, symbols, scaled_positions,
                           gpu_list, model_name, config_json):
    """
    子进程任务：为第 idx 个位移超胞计算受力并去漂移。
    返回字典: {"idx": idx, "forces": ndarray} 或 {"idx": idx, "error": "..."}
    """
    try:
        # 绑定 GPU（若提供）
        if gpu_list:
            gpu_id = gpu_list[idx % len(gpu_list)]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        # 限制 OpenMP 线程，减少 CPU 抢占
        os.environ["OMP_NUM_THREADS"] = "1"

        # 设定当前 CUDA 设备为“可见设备0”
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.set_device(0)
            except Exception:
                pass  # 某些后端无 CUDA 或未使用 torch

        # 在子进程内创建 calculator（避免跨进程传递已初始化的 CUDA 上下文）
        calc = CalculatorFactory.from_config(model_name, config_json)

        sc_atoms = Atoms(
            cell=np.array(cell),
            symbols=list(symbols),
            scaled_positions=np.array(scaled_positions),
            pbc=True
        )
        sc_atoms.calc = calc

        forces = sc_atoms.get_forces()
        # 去漂移
        drift = forces.sum(axis=0)
        forces = forces - drift / forces.shape[0]

        return {"idx": idx, "forces": forces}

    except Exception as e:
        return {"idx": idx, "error": str(e)}


def phonons_one_volume(atoms, calc, scale, name, outdir,
                       distance=0.01, min_len=10.0,
                       model_name=None, config_json=None,
                       gpus=None, n_jobs=None):
    """
    对单一体积做声子与热性质计算（并行计算各位移超胞的受力）。
    - atoms: 原胞 ASE Atoms
    - calc:   已初始化的 calculator（用于原胞能量/体积等，位移超胞的受力在子进程中各自新建 calculator）
    - model_name/config_json: 传给 CalculatorFactory.from_config 的参数（worker 用）
    - gpus:   例如 [0,1,2,3]；None 表示不绑卡
    - n_jobs: 并行 worker 数；None 时取 len(gpus)*2 或 CPU 核数
    """
    # ===== 原胞性质（主进程、已有 calc）=====
    ml_atoms = atoms
    ml_atoms.calc = calc
    E0 = float(ml_atoms.get_potential_energy())  # eV / primitive cell
    V  = float(ml_atoms.get_volume())            # Å^3 / primitive cell
    cell = ml_atoms.get_cell()

    supercell_matrix = get_supercell_matrix(cell, min_len=min_len)
    print(f"[{name}] 超胞矩阵: {supercell_matrix.tolist()} (原胞a,b,c={np.linalg.norm(cell, axis=1).round(3)} Å)")

    ph_atoms = PhonopyAtoms(
        cell=ml_atoms.get_cell(),
        scaled_positions=ml_atoms.get_scaled_positions(),
        symbols=ml_atoms.get_chemical_symbols()
    )

    ph = Phonopy(
        ph_atoms,
        supercell_matrix=supercell_matrix,
        primitive_matrix=None,
        symprec=1e-3,
    )
    ph.generate_displacements(distance=distance, is_diagonal=False)

    print(f"位移了 {len(ph.supercells_with_displacements)} 个超胞")

    # ===== 多进程/多卡计算各位移超胞受力 =====
    # 准备任务载荷（避免跨进程传复杂对象，拆成基础数组/列表）
    tasks = []
    for idx, sc in enumerate(ph.supercells_with_displacements):
        tasks.append((
            idx,
            np.array(sc.cell),
            list(sc.symbols),
            np.array(sc.scaled_positions),
        ))

    # 计算并行度
    if n_jobs is None:
        if gpus:
            n_jobs = max(len(gpus) * 2, 1)
        else:
            try:
                n_jobs = os.cpu_count() or 1
            except Exception:
                n_jobs = 1

    # 并行执行
    results = Parallel(n_jobs=n_jobs)(
        delayed(_compute_forces_worker)(
            idx, cell, symbols, scaled_positions,
            gpus or [],  # worker 内部以是否为空判断是否绑卡
            model_name, config_json
        )
        for (idx, cell, symbols, scaled_positions) in tqdm(tasks)
    )

    # 检查错误并按 idx 排序聚合
    errors = [r for r in results if "error" in r]
    if errors:
        for er in errors[:5]:
            print(f"[ERROR] disp#{er['idx']}: {er['error']}")
        raise RuntimeError(f"{len(errors)} 个位移超胞计算失败，已打印部分错误。")

    results_sorted = sorted(results, key=lambda r: r["idx"])
    forcesets = [r["forces"] for r in results_sorted]

    # 回填给 phonopy
    ph.forces = forcesets
    ph.produce_force_constants()
    ph.symmetrize_force_constants()

    outdir = os.path.join(outdir, f"scale_{scale:.4f}")
    os.makedirs(outdir, exist_ok=True)

    out_yaml = os.path.join(outdir, f"{name}_ml.yaml")
    ph.save(filename=out_yaml, settings={'force_constants': True})

    # 采样 mesh，获得频率与热性质
    mesh = [20, 20, 20]  # 可按需调整
    ph.run_mesh(mesh)
    T = [t for t in range(0, 1001, 10)]
    ph.run_thermal_properties(temperatures=T)
    res = ph.get_thermal_properties_dict()

    # 也写一份 JSON 明细（保留）
    result = {
        "Material": name,
        "supercell_matrix": supercell_matrix.tolist(),
        "cell_a_b_c(Å)": np.linalg.norm(cell, axis=1).round(6).tolist(),
        "Entropy_0_1000K(J/mol/K)": res['entropy'].tolist()[3],
        "Free_energy_0_1000K(kj/mol)": res['free_energy'].tolist()[3],
        "Cv_0_1000K(J/mol/K)": res['heat_capacity'].tolist()[3],
        "yaml_path": out_yaml
    }
    json_file = os.path.join(outdir, f"{name}_ml.json")
    with open(json_file, 'w') as jf:
        json.dump(result, jf, indent=2)

    # phonopy 返回全温度数组，顺序与我们传入一致
    T = np.array(res["temperatures"], dtype=float)
    F_kJmol = np.array(res["free_energy"], dtype=float)     # kJ/mol
    S_JmolK = np.array(res["entropy"], dtype=float)         # J/mol/K
    Cv_JmolK = np.array(res["heat_capacity"], dtype=float)  # J/mol/K

    # ⚠️ 单位一致性：U = F + T*S/1000
    U_kJmol = F_kJmol + (T * S_JmolK) / 1000.0

    return V, E0, U_kJmol, F_kJmol, S_JmolK, Cv_JmolK


def main():
    ap = argparse.ArgumentParser(description="Evib^solid(T*) via Phonopy QHA API (harmonic).")
    ap.add_argument('--input_dir', required=True, help="xyz文件目录")
    ap.add_argument("--model_name", required=True)
    ap.add_argument('--config_json', default="calculator_defs.json")
    ap.add_argument("--vol-scales", default="0.97,0.98,0.99,1.00,1.01,1.02,1.03", help="多个体积做 QHA")
    ap.add_argument("--outdir", default="results/task_5/solid_qha")
    # 新增并行/多卡参数
    ap.add_argument('--gpus', nargs='+', type=int, default=None,
                    help="要使用的 GPU 列表，例如 --gpus 0 1 2 3；不提供则不绑卡")
    ap.add_argument('--n_jobs', type=int, default=None,
                    help="并行 worker 数（建议≥GPU数；默认=2×GPU数或CPU核数）")
    args = ap.parse_args()

    # 主进程里的 calculator 仅用于原胞能量/体积等
    calc = CalculatorFactory.from_config(args.model_name, args.config_json)
    scales = [float(x) for x in args.vol_scales.split(",")]
    sublimation_exp_data_determine = pd.read_csv("sublimation_exp_data_determine.csv")

    xyz_files = glob.glob(os.path.join(args.input_dir, "*.extxyz"))

    # 统一 CSV 汇总行
    all_summary_rows = []

    # 确保父目录存在
    os.makedirs(args.outdir, exist_ok=True)

    for xyz_file in xyz_files:
        atoms = read(xyz_file)
        name = os.path.splitext(os.path.basename(xyz_file))[0]

        # 从实验表中匹配 T*
        target_t = None
        for omc, temp in zip(sublimation_exp_data_determine["OMC"].values,
                             sublimation_exp_data_determine["Temperature"].values):
            if str(omc) in name:
                target_t = float(temp)
                print(f"[{name}] 目标温度 T* = {target_t} K")
                break
        if target_t is None:
            raise ValueError(f"未在 sublimation_exp_data_determine.csv 中为 {name} 找到匹配的 OMC/Temperature。")

        # 每个体系自己的根目录（保留 YAML/JSON 等明细）
        root = os.path.join(args.outdir, name)
        result_json = os.path.join(root, f"qhasolid_summary.json")
        if os.path.isfile(result_json):
            print(f"跳过已存在的 {result_json}")
            try:
                with open(result_json, 'r') as jf:
                    existing = json.load(jf)
                    all_summary_rows.append(existing)
            except Exception as e:
                print(f"读取已存在的 json 失败：{e}")
            continue
        else:
            # 若目录存在则清空；不存在则忽略错误
            try:
                shutil.rmtree(root)
            except Exception:
                pass
            os.makedirs(root, exist_ok=True)

        # 逐体积：收集 V、E0（eV），以及 U/F/S/Cv 的温度数组（kJ/mol / J/mol/K）
        V_list, E0_list = [], []
        U_grid, F_grid, S_grid, Cv_grid = [], [], [], []
        for s in scales:
            at = atoms.copy()
            scale = s
            at.set_cell(atoms.cell.array * scale, scale_atoms=True)

            V, E0, U_kJmol, F_kJmol, S_JmolK, Cv_JmolK = phonons_one_volume(
                at, calc, scale, name, root,
                model_name=args.model_name,
                config_json=args.config_json,
                gpus=args.gpus,
                n_jobs=args.n_jobs
            )
            V_list.append(V); E0_list.append(E0)
            U_grid.append(U_kJmol); F_grid.append(F_kJmol)
            S_grid.append(S_JmolK); Cv_grid.append(Cv_JmolK)

        V_arr = np.array(V_list, dtype=float)                 # (nV,)
        E0_eV = np.array(E0_list, dtype=float)                # (nV,)
        F_kJmol = np.stack(F_grid, axis=1)                    # (nT, nV)
        U_kJmol = np.stack(U_grid, axis=1)                    # (nT, nV)
        S_JmolK = np.stack(S_grid, axis=1)                    # (nT, nV)
        Cv_JmolK = np.stack(Cv_grid, axis=1)                  # (nT, nV)

        # 温度网格
        Tgrid = np.array([t for t in range(0, 1001, 10)], dtype=float)

        # === 用 PhonopyQHA 做 EOS 拟合 & 体积最小化（准谐振）===
        have_qha = len(scales) > 1
        if have_qha:
            qha = PhonopyQHA(volumes=V_arr,
                             electronic_energies=E0_eV,
                             temperatures=Tgrid,
                             free_energy=F_kJmol,
                             cv=Cv_JmolK,
                             entropy=S_JmolK,
                             eos="vinet",
                             verbose=False)
            Veq_T = qha.volume_temperature  # (nT,) 拟合得到的平衡体积
        else:
            # 仅一个体积时没有 QHA 拟合；退化为该体积
            Veq_T = np.full_like(Tgrid, fill_value=V_arr[0], dtype=float)

        # 寻找 T* 的插值区间
        if target_t <= Tgrid[0]:
            i0, w = 0, 0.0
        elif target_t >= Tgrid[-1]:
            i0, w = len(Tgrid)-2, 1.0
        else:
            i0 = int(np.searchsorted(Tgrid, target_t) - 1)
            t0, t1 = Tgrid[i0], Tgrid[i0+1]
            w = (target_t - t0) / (t1 - t0)

        # 在体积方向（同一温度）线性插值 U(T, V)，并在温度方向再插值到 T*
        def interp_along_volume(Veq, Urow, Vpoints):
            # Urow: 固定温度下各体积的 U_kJmol
            order = np.argsort(Vpoints)
            return float(np.interp(Veq, Vpoints[order], Urow[order]))

        if have_qha:
            U_T0 = interp_along_volume(Veq_T[i0],   U_kJmol[i0, :], V_arr)
            print("U_kJmol[i0]:", U_kJmol[i0, :])
            U_T1 = interp_along_volume(Veq_T[i0+1], U_kJmol[i0+1, :], V_arr)
            print("U_kJmol[i0+1]:", U_kJmol[i0+1, :])
        else:
            # 无 QHA：使用唯一体积列
            U_T0 = float(U_kJmol[i0, 0])
            U_T1 = float(U_kJmol[min(i0+1, len(Tgrid)-1), 0])

        E_vibration_e_kJmol = (1.0 - w) * U_T0 + w * U_T1
        Veq_vibration_A3 = float((1.0 - w) * Veq_T[i0] + w * Veq_T[min(i0+1, len(Tgrid)-1)])

        # === 写出本体系的 JSON 汇总 ===
        This_system = ({
            "OMC": name,
            "target_t": float(target_t),
            "E_vibration_e_kJmol": float(E_vibration_e_kJmol),
            "Veq_vibration_A3": Veq_vibration_A3,
            "EOS": "vinet" if have_qha else "",
            "nVolumes": len(V_arr),
            "Volumes_A3_per_prim": " ".join(f"{v:.4f}" for v in V_arr)
        })

        csv_path = os.path.join(root, f"qhasolid_summary.json")
        with open(csv_path, 'w') as jf:
            json.dump(This_system, jf, indent=2)

        # 追加到 CSV 汇总
        all_summary_rows.append({
            "OMC": name,
            "target_t": float(target_t),
            "E_vibration_e_kJmol": float(E_vibration_e_kJmol),
            "Veq_vibration_A3": Veq_vibration_A3,
            "EOS": "vinet" if have_qha else "",
            "nVolumes": len(V_arr),
            "Volumes_A3_per_prim": " ".join(f"{v:.4f}" for v in V_arr)
        })

        print("完成：", name)
        print(f"  Evib_solid(T*={float(target_t):.2f} K) = {E_vibration_e_kJmol:.8f} kJ/mol")
        print(f"  Veq(T*) = {Veq_vibration_A3:.4f} Å^3/prim")

    # === 统一写出 CSV 到 results/task_5/solid_qha ===
    final_csv = os.path.join(args.outdir, "qhasolid_summary_all.csv")
    pd.DataFrame(all_summary_rows).to_csv(final_csv, index=False)
    print("全部完成。汇总 CSV 写入：", final_csv)


if __name__ == "__main__":
    main()
