#!/usr/bin/env python3
import os
from pathlib import Path
import pandas as pd
import argparse
from ase.io import read, write
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch: extxyz→cif, and RMSD with pymatgen StructureMatcher."
    )
    parser.add_argument("--input_dir", required=True, help="Folder with optimized xyz (extxyz) files")
    parser.add_argument("--ref_dir", required=True, help="Folder with reference cif files")
    parser.add_argument("--output", default="structure_matcher_rmsd.csv", help="CSV output")
    parser.add_argument("--suffix", default="_opt.extxyz", help="Suffix for xyz (default: _opt.extxyz)")
    parser.add_argument("--ref_suffix", default=".cif", help="Suffix for ref cif (default: .cif)")
    return parser.parse_args()

def xyz2cif_batch(input_dir, output_dir, suffix):
    output_dir.mkdir(exist_ok=True)
    xyz_files = list(input_dir.glob(f"*{suffix}"))
    print(f"[INFO] Found {len(xyz_files)} xyz files to convert...")
    for xyz_file in xyz_files:
        try:
            atoms = read(str(xyz_file))
            # 去掉"_opt"等suffix，仅保留前缀
            prefix = xyz_file.stem.replace(suffix.replace(".extxyz", ""), "")
            cif_file = output_dir / f"{prefix}.cif"
            write(str(cif_file), atoms)
            print(f"[OK] {xyz_file.name} → {cif_file.name}")
        except Exception as e:
            print(f"[FAIL] {xyz_file.name}: {e}")

def batch_rmsd_match(opt_dir, ref_dir, output_csv, ref_suffix=".cif"):
    opt_structs = list(opt_dir.glob("*.cif"))
    results = []
    matcher = StructureMatcher(stol=1.2, ltol=0.3, angle_tol=10)
    for opt_cif in opt_structs:
        prefix = opt_cif.stem
        ref_cif = ref_dir / f"{prefix}{ref_suffix}"
        if not ref_cif.exists():
            print(f"Warning: reference structure not found for '{prefix}' ({ref_cif.name})")
            continue
        try:
            struct_opt = Structure.from_file(str(opt_cif))
            struct_ref = Structure.from_file(str(ref_cif))
            if matcher.fit(struct_ref, struct_opt):
                rmsd_val = matcher.get_rms_dist(struct_ref, struct_opt)
                if isinstance(rmsd_val, tuple):
                    rmsd_val = rmsd_val[0]
                results.append({
                    "name": prefix,
                    "opt_file": opt_cif.name,
                    "ref_file": ref_cif.name,
                    "rmsd": rmsd_val,
                    "matched": True
                })
                print(f"{opt_cif.name} vs {ref_cif.name}: RMSD = {rmsd_val:.4f}")
            else:
                print(f"{opt_cif.name} vs {ref_cif.name}: Not matched by StructureMatcher. Assign RMSD=1.0")
                results.append({
                    "name": prefix,
                    "opt_file": opt_cif.name,
                    "ref_file": ref_cif.name,
                    "rmsd": 1.0,
                    "matched": False
                })
        except Exception as e:
            print(f"Error comparing {opt_cif.name} vs {ref_cif.name}: {e}")
            results.append({
                "name": prefix,
                "opt_file": opt_cif.name,
                "ref_file": ref_cif.name,
                "rmsd": 1.0,
                "matched": False
            })

    if results:
        df = pd.DataFrame(results).sort_values("rmsd")
        df.to_csv(output_csv, index=False)
        mean_rmsd = df["rmsd"].mean()
        print(f"Done! Results saved to {output_csv}")
        print(f"Average RMSD: {mean_rmsd:.4f}")
    else:
        print("No valid RMSD results to save.")

def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    ref_dir = Path(args.ref_dir)
    cif_dir = input_dir.parent / "converted_cif"  # 自动在input_dir同级
    print(f"\n[INFO] Converted CIFs will be stored in: {cif_dir.resolve()}")
    print("\n=== Step 1: extxyz → cif 批量转换 ===")
    xyz2cif_batch(input_dir, cif_dir, args.suffix)
    print("\n=== Step 2: pymatgen RMSD 比对统计 ===")
    batch_rmsd_match(cif_dir, ref_dir, args.output, args.ref_suffix)

if __name__ == "__main__":
    main()

