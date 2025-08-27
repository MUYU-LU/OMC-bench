import os
import glob
import yaml
import json
import numpy as np
import pandas as pd
from ase.io import read
from ase import Atoms
import phonopy
from calculator_factory import CalculatorFactory
from joblib import Parallel, delayed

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

def run_phonopy_on_ml_struct(xyz_path, calc, distance=0.01, outdir="./phonon_results", min_len=12.0):
    ml_atoms = read(xyz_path)
    name = os.path.splitext(os.path.basename(xyz_path))[0]
    cell = ml_atoms.get_cell()
    supercell_matrix = get_supercell_matrix(cell, min_len=min_len)
    print(f"[{name}] 超胞矩阵: {supercell_matrix.tolist()} (原胞a,b,c={np.linalg.norm(cell, axis=1).round(3)} Å)")

    ph_atoms = phonopy.structure.atoms.PhonopyAtoms(
        cell=ml_atoms.get_cell(),
        scaled_positions=ml_atoms.get_scaled_positions(),
        symbols=ml_atoms.get_chemical_symbols()
    )

    ph = phonopy.Phonopy(
        ph_atoms,
        supercell_matrix=supercell_matrix,
        primitive_matrix=None,
        symprec=1e-3,
    )
    ph.generate_displacements(distance=distance, is_diagonal=False)

    forcesets = []
    for sc in ph.supercells_with_displacements:
        sc_atoms = Atoms(
            cell=sc.cell,
            symbols=sc.symbols,
            scaled_positions=sc.scaled_positions,
            pbc=True
        )
        sc_atoms.calc = calc
        forces = sc_atoms.get_forces()
        drift = forces.sum(axis=0)
        for f in forces:
            f -= drift / forces.shape[0]
        forcesets.append(forces)
    ph.forces = forcesets
    ph.produce_force_constants()
    ph.symmetrize_force_constants()

    os.makedirs(outdir, exist_ok=True)
    out_yaml = os.path.join(outdir, f"{name}_ml.yaml")
    ph.save(filename=out_yaml, settings={'force_constants': True})

    # 重点：采样mesh，获得频率
    mesh = [20, 20, 20]  # 或者你想要的mesh参数
    ph.run_mesh(mesh)
    mesh_dict = ph.get_mesh_dict()
    w_max = np.max(mesh_dict['frequencies'])  # 直接取最大值
    T = [0, 75, 150, 300, 600]
    ph.run_thermal_properties(temperatures=T)
    res = ph.get_thermal_properties_dict()
    print(res['heat_capacity'].tolist())
    ph.run_total_dos()
    dos_dict = ph.get_total_dos_dict()

    result = {
        "Material": name,
        "supercell_matrix": supercell_matrix.tolist(),
        "cell_a_b_c(Å)": np.linalg.norm(cell, axis=1).round(6).tolist(),
        "w_max(THz)": float(w_max),
        "Entropy_300K(J/mol/K)": res['entropy'].tolist()[3],
        "Free_energy_300K(meV)": res['free_energy'].tolist()[3],
        "Cv_300K(J/mol/K)": res['heat_capacity'].tolist()[3],
        "DOS_freq": dos_dict['frequency_points'].tolist(),
        "DOS": dos_dict['total_dos'].tolist(),
        "yaml_path": out_yaml
    }
    json_file = os.path.join(outdir, f"{name}_ml.json")
    with open(json_file, 'w') as jf:
        json.dump(result, jf, indent=2)
    return result


def process_file(xyz_path, model_name, config_json, distance, outdir, min_len):
    name = os.path.splitext(os.path.basename(xyz_path))[0]
    json_file = os.path.join(outdir, f"{name}_ml.json")
    if os.path.exists(json_file):
        print(f"[{name}] 已存在JSON，跳过")
        # 已有json直接读出来
        with open(json_file, 'r') as jf:
            try:
                return json.load(jf)
            except Exception as e:
                print(f"  [警告] 读取JSON失败，尝试重新计算: {e}")
    try:
        calc = CalculatorFactory.from_config(model_name, config_json)
        return run_phonopy_on_ml_struct(
            xyz_path, calc, distance=distance, outdir=outdir, min_len=min_len
        )
    except Exception as e:
        print(f"[{name}] 处理失败: {xyz_path}")
        print(f"  错误信息: {e}")
        return None

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="ML结构自洽声子/热力学评测（自动扩胞到每边大于12Å，不依赖DFT基准yaml）"
    )
    parser.add_argument('--input_dir', required=True, help="xyz文件目录")
    parser.add_argument('--outdir', default="phonon_results", help="输出目录")
    parser.add_argument('--model_name', required=True)
    parser.add_argument('--config_json', default="calculator_defs.json")
    parser.add_argument('--distance', type=float, default=0.01)
    parser.add_argument('--n_jobs', type=int, default=4, help="并行进程数")
    parser.add_argument('--min_len', type=float, default=12.0, help="扩胞最小长度(Å)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    xyz_files = glob.glob(os.path.join(args.input_dir, "*.extxyz"))

    results = Parallel(n_jobs=args.n_jobs)(
        delayed(process_file)(
            xyz, args.model_name, args.config_json, args.distance, args.outdir, args.min_len
        ) for xyz in xyz_files
    )
    results = [r for r in results if r is not None]

    df = pd.DataFrame(results)
    summary_csv = os.path.join(args.outdir, 'ml_phonon_summary.csv')
    df.to_csv(summary_csv, index=False)
    print(f'全部自洽ML声子测试完成，结果输出到 {summary_csv}')

if __name__ == "__main__":
    main()
