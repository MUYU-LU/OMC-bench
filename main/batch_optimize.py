#!/usr/bin/env python3
import os
import argparse
import json
import pandas as pd
from joblib import Parallel, delayed

# 如果你用到 torch 相关的计算器就导入
try:
    import torch
except ImportError:
    torch = None

from ase.io import read, write
from ase.optimize import BFGS
from calculator_factory import CalculatorFactory
# 如需使用 FrechetCellFilter，请确保已正确导入
from ase.filters import FrechetCellFilter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch optimize CIFs in parallel using joblib with dynamic GPU mapping"
    )
    parser.add_argument('--input_dir', required=True,
                        help="存放 .cif 文件的目录")
    parser.add_argument('--output_dir', default='./results',
                        help="结果输出目录")
    parser.add_argument('--model_name', required=True,
                        help="在 calculator_defs.json 中定义的模型名称")
    parser.add_argument('--config_json', default='calculator_defs.json',
                        help="calculator_defs.json 的路径")
    parser.add_argument('--fmax', type=float, default=0.01,
                        help="BFGS 收敛力常数")
    parser.add_argument('--max_steps', type=int, default=3000,
                        help="BFGS 最多迭代步数")
    parser.add_argument('--ref_energy_csv', default=None,
                        help="用于能量对比的参考能量 CSV 文件")
    parser.add_argument('--compare', choices=['none', 'energy'],
                        default='none', help="是否与参考能量比较")
    parser.add_argument('--gpus', nargs='+', type=int, required=True,
                        help="要使用的 GPU 列表，例如 --gpus 0 1 2 3")
    parser.add_argument('--n_jobs', type=int, default=None,
                        help="joblib 的 n_jobs，推荐大于 GPU 数量以获得更高并发")
    return parser.parse_args()


def load_ref_energies(csv_path):
    df = pd.read_csv(csv_path)
    return {row["name"]: row for _, row in df.iterrows()}


def optimize_one(idx, cif_file, args, ref_infos):
    """
    对单个 CIF 进行优化，动态选择 GPU：
    gpu_id = args.gpus[idx % len(args.gpus)]
    """
    name = os.path.splitext(cif_file)[0]
    # individual result JSON
    indiv_dir = os.path.join(args.output_dir, 'individual_results')
    os.makedirs(indiv_dir, exist_ok=True)
    json_path = os.path.join(indiv_dir, f"{name}.json")
    if os.path.isfile(json_path):
        print(f"[SKIP] {name} exists, skipping.")
        return json.load(open(json_path))

    # 确定 GPU
    gpu_list = args.gpus
    gpu_id = gpu_list[idx % len(gpu_list)]

    # 限制 OpenMP 线程
    os.environ['OMP_NUM_THREADS'] = '1'
    # 绑定设备
    if gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    if torch and torch.cuda.is_available():
        torch.cuda.set_device(0)

    # 每个任务都 load calculator
    calc = CalculatorFactory.from_config(args.model_name, args.config_json)

    result = {
        "name": name,
        "converged": False,
        "steps": None,
        "energy_eV_cell": None,
        "energy_kjmol": None,
        "ref_energy": None,
        "delta_energy": None,
        "polymorph": None,
        "n_mol": None
    }

    try:
        atoms = read(os.path.join(args.input_dir, cif_file))
        atoms.calc = calc
        sf = FrechetCellFilter(atoms)
        opt = BFGS(sf, logfile=None)
        opt.run(fmax=args.fmax, steps=args.max_steps)
        result['converged'] = True
        result['steps'] = getattr(opt, 'nsteps', None)

        # 写结构
        xyz_dir = os.path.join(args.output_dir, 'optimized_xyz')
        os.makedirs(xyz_dir, exist_ok=True)
        write(os.path.join(xyz_dir, f"{name}_opt.extxyz"), atoms)

        # 能量
        e = atoms.get_potential_energy()
        result['energy_eV_cell'] = e
        if args.compare == 'energy' and args.ref_energy_csv:
            info = ref_infos.get(name)
            if info:
                n_mol = info['n_mol']
                ref_e = info['ref_energy']
                polymorph = info['polymorph']
                ek = e * 96.485 / n_mol
                result.update({
                    'energy_kjmol': ek,
                    'ref_energy': ref_e,
                    'delta_energy': ek - ref_e,
                    'n_mol': n_mol,
                    'polymorph': polymorph
                })
    except Exception as ex:
        print(f"[GPU {gpu_id}] {name} failed: {ex}")

    # 写 JSON
    with open(json_path, 'w') as jf:
        json.dump(result, jf, indent=2)
    return result


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'optimized_xyz'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'individual_results'), exist_ok=True)

    cif_files = sorted(f for f in os.listdir(args.input_dir) if f.endswith('.cif'))
    if not cif_files:
        print('输入目录中没有 .cif 文件，退出。')
        return

    ref_infos = {}
    if args.compare == 'energy' and args.ref_energy_csv:
        ref_infos = load_ref_energies(args.ref_energy_csv)

    # 任务列表，带全局 idx
    tasks = list(enumerate(cif_files))
    n_jobs = args.n_jobs or len(tasks)

    # 并行执行
    results = Parallel(n_jobs=n_jobs)(
        delayed(optimize_one)(idx, cif, args, ref_infos)
        for idx, cif in tasks
    )

    # 汇总
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.output_dir, 'results.csv'), index=False)

    # 按 polymorph 汇总 JSON
    if args.compare == 'energy' and args.ref_energy_csv:
        summary = {}
        for r in results:
            if r.get('converged') and r.get('polymorph'):
                summary.setdefault(r['polymorph'], []).append({
                    'name': r['name'], 'energy_kjmol': r['energy_kjmol']
                })
        for p in summary:
            summary[p] = sorted(summary[p], key=lambda x: x['energy_kjmol'])
        with open(os.path.join(args.output_dir, 'summary_by_polymorph.json'), 'w') as sf:
            json.dump(summary, sf, indent=2)

    fails = [r['name'] for r in results if not r['converged']]
    if fails:
        with open(os.path.join(args.output_dir, 'failed_list.txt'), 'w') as f:
            for n in fails:
                f.write(n + '\n')

    print('Done. Results in', args.output_dir)


if __name__ == '__main__':
    main()
