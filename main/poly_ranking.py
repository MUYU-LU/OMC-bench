import os
import argparse
import json
import sys
import pandas as pd
from collections import OrderedDict

def load_ref_csv(csv_path):
    df = pd.read_csv(csv_path)
    # name->dict
    ref_map = {}
    for _, row in df.iterrows():
        name = str(row['name'])
        ref_map[name] = {
            "polymorph": row['polymorph'],
            "n_mol": row['n_mol'],
            "ref_energy": row['ref_energy']
        }
    # 多晶型->参考顺序
    poly_to_names = {}
    for poly, grp in df.groupby('polymorph'):
        sorted_names = grp.sort_values('ref_energy')['name'].tolist()
        poly_to_names[poly] = sorted_names
    return ref_map, poly_to_names

def load_results(input_dir, ref_map):
    summary = {}
    for fname in os.listdir(input_dir):
        if not fname.endswith('.json'):
            continue
        path = os.path.join(input_dir, fname)
        try:
            data = json.load(open(path))
        except Exception as e:
            print(f"[WARNING] Failed to load {fname}: {e}", file=sys.stderr)
            continue
        name = data.get('name', os.path.splitext(fname)[0])
        ref_info = ref_map.get(name, {})
        polymorph = data.get('polymorph') or ref_info.get("polymorph")
        n_mol = data.get('n_mol') or ref_info.get("n_mol")
        energy_kjmol = data.get('energy_kjmol')
        if energy_kjmol is None and "energy_eV_cell" in data and n_mol and n_mol != 0:
            try:
                energy_kjmol = float(data['energy_eV_cell']) * 96.4853 / float(n_mol)
            except Exception as e:
                print(f"[WARNING] Failed to convert energy for {fname}: {e}", file=sys.stderr)
                continue
        if polymorph is None or energy_kjmol is None:
            print(f"[INFO] Skipped {fname}: cannot determine polymorph/energy_kjmol", file=sys.stderr)
            continue
        summary.setdefault(polymorph, []).append({
            'name': name,
            'energy_kjmol': energy_kjmol
        })
    return summary

def validate_and_sort(summary):
    corrected = {}
    for poly, entries in summary.items():
        sorted_entries = sorted(entries, key=lambda x: x['energy_kjmol'])
        corrected[poly] = sorted_entries
    return corrected

def check_energy_jump(energies, threshold=300):
    energies = list(energies)
    for i in range(len(energies) - 1):
        if abs(energies[i+1] - energies[i]) > threshold:
            return True
    return False

def write_compare_with_energy(path, corrected, poly_to_names, print_to_stdout=True):
    result = {}
    n_total = 0
    n_match = 0
    for poly, entries in corrected.items():
        computed_names = [e['name'] for e in entries]
        computed_energies = [e['energy_kjmol'] for e in entries]
        expected = poly_to_names.get(poly, [])
        match_order = (computed_names == expected)
        has_big_jump = check_energy_jump(computed_energies, threshold=300)
        match = match_order and not has_big_jump
        if match:
            n_match += 1
        n_total += 1
        result[poly] = {
            "computed": computed_names,
            "computed_energies": computed_energies,
            "expected": expected,
            "match": match,
            "match_order": match_order,
            "has_big_jump": has_big_jump
        }
        if print_to_stdout:
            print(f"== {poly} ==")
            print(f"  computed: {computed_names}")
            print(f"  energies: {['%.2f' % e for e in computed_energies]}")
            print(f"  expected: {expected}")
            print(f"  match: {match} (order: {match_order}, big_jump: {has_big_jump})")
            print()
    accuracy = n_match / n_total if n_total else None
    # JSON最前面放准确率
    output_json = OrderedDict()
    output_json['accuracy'] = accuracy
    output_json['matched'] = n_match
    output_json['total'] = n_total
    output_json['details'] = result
    with open(path, 'w') as f:
        json.dump(output_json, f, indent=2, ensure_ascii=False)
    print(f"Accuracy: {accuracy:.3f} ({n_match}/{n_total})")
    print(f"Detailed results saved to {path}")

def main():
    parser = argparse.ArgumentParser(description="Compare polymorph orderings and save results.")
    parser.add_argument('--input_dir', required=True, help="Directory containing individual JSON files")
    parser.add_argument('--output', required=True, help="Output path for summary JSON")
    parser.add_argument('--ref_csv', required=True, help="Reference CSV path")
    args = parser.parse_args()

    ref_map, poly_to_names = load_ref_csv(args.ref_csv)
    summary = load_results(args.input_dir, ref_map)
    if not summary:
        print(f"[ERROR] No valid results in {args.input_dir}", file=sys.stderr)
        sys.exit(1)
    corrected = validate_and_sort(summary)
    write_compare_with_energy(args.output, corrected, poly_to_names)

if __name__ == '__main__':
    main()
