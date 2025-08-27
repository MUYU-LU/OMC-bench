import os, glob, shutil, argparse, numpy as np
from ase.io import read
from ase.vibrations import Vibrations
from mace.calculators.mace import MACECalculator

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

def process_one(xyz_path, model_path, device, delta, Tgrid, threshold, out_root):
    """返回一行汇总：[name, linear/nonlinear, ZPE, T*, Evib(T*), cRT(T*), Hth(T*)]"""
    name = os.path.splitext(os.path.basename(xyz_path))[0]
    is_linear = detect_linear_by_co2(xyz_path)
    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[开始] {name}  ({'线性' if is_linear else '非线性'})  -> {out_dir}")

    atoms = read(xyz_path, index=0)
    atoms.calc = MACECalculator(model_path, default_dtype="float64", device=device)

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

    vib_eps = select_vib_modes(eps, atoms.get_global_number_of_atoms(), is_linear, threshold)
    np.savetxt(os.path.join(out_dir, "vib_energies_eV.dat"), vib_eps,
               header="vibrational mode energies (hbar*omega) in eV")
    np.savetxt(os.path.join(out_dir, "vib_freqs_cm-1.dat"), vib_eps * EV_TO_CM1,
               header="vibrational wavenumbers (cm^-1)")

    Evib_T, ZPE = evib_vs_T(vib_eps, Tgrid)
    c_coeff = 3.5 if is_linear else 4.0
    cRT = c_coeff * KB_eV_per_K * Tgrid
    Hth_T = Evib_T + cRT  # 不含电子能

    np.savetxt(os.path.join(out_dir, "Evib_vs_T.dat"),
               np.column_stack([Tgrid, Evib_T]),
               header=f"T(K)  Evib(eV).  ZPE={ZPE:.8f} eV; delta={delta} Å; linear={is_linear}")
    np.savetxt(os.path.join(out_dir, "H_thermal_QHA_vs_T.dat"),
               np.column_stack([Tgrid, Evib_T, cRT, Hth_T]),
               header=("T(K)  Evib(eV)  cRT(eV)  H_thermal(eV)   "
                       f"[cRT={( '7/2' if is_linear else '4')} kB T; delta={delta} Å; linear={is_linear}]"))

    # 选取最接近 298.15 K 的一点
    idx_298 = int(round((298.15 - Tgrid[0]) / (Tgrid[1] - Tgrid[0])))
    idx_298 = max(0, min(idx_298, len(Tgrid)-1))
    row = [name, "linear" if is_linear else "nonlinear",
           float(ZPE), float(Tgrid[idx_298]),
           float(Evib_T[idx_298]), float(cRT[idx_298]), float(Hth_T[idx_298])]

    vib.clean()
    print(f"[完成] {name} 输出完毕。")
    return row

def main():
    ap = argparse.ArgumentParser(description="Batch gas-phase QHA (thermal-only)")
    ap.add_argument("--model", required=True, help="MACE 模型 .model 路径")
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    ap.add_argument("--delta", type=float, default=0.008, help="Vibrations 位移（Å, 笛卡尔）")
    ap.add_argument("--indir",  default="results/task_5/gas", help="输入 .xyz 目录")
    ap.add_argument("--outdir", default="results/task_5/gas_qha", help="输出根目录（<outdir>/<xyz前缀>/）")
    ap.add_argument("--threshold", type=float, default=1e-3, help="剔除近零频的能量阈值（eV）")
    args = ap.parse_args()

    Tgrid = np.arange(10.0, 310.0 + 1e-9, 10.0)
    xyz_list = sorted(glob.glob(os.path.join(args.indir, "*.xyz")))
    if not xyz_list:
        raise FileNotFoundError(f"目录 {args.indir} 未找到 .xyz 文件。")

    os.makedirs(args.outdir, exist_ok=True)

    summary_rows = []
    for xyz in xyz_list:
        try:
            row = process_one(xyz, args.model, args.device, args.delta,
                              Tgrid, args.threshold, args.outdir)
            summary_rows.append(row)
        except Exception as e:
            print(f"[错误] 处理 {xyz} 失败：{e}")

    # 统一写出汇总
    summary_path = os.path.join(args.outdir, "gasqha_summary.tsv")
    header = "name\tlinear?\tZPE(eV)\tT*(K)\tEvib(T*)(eV)\tcRT(T*)(eV)\tH_thermal(T*)(eV)"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for row in summary_rows:
            f.write("\t".join(map(str, row)) + "\n")
    print(f"\n[汇总] 已写出 {summary_path}")

if __name__ == "__main__":
    main()
