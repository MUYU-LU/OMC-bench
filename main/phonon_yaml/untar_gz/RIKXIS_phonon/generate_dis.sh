#!/usr/bin/env bash
set -euo pipefail

# 固定当前目录下的 POSCAR 文件和最小轴长
POSCAR="POSCAR"
min_axis=12

# 检查 POSCAR 文件是否存在
if [[ ! -f "$POSCAR" ]]; then
    echo "Error: '$POSCAR' not found in $(pwd)" >&2
    exit 1
fi

# --- 从 POSCAR 中读第 3–5 行晶格矢量，计算超胞倍数 ---
read n1 n2 n3 < <(
  awk -v min_axis="$min_axis" '
    NR>=3 && NR<=5 {
      len = sqrt($1*$1 + $2*$2 + $3*$3)
      f = min_axis / len
      i = int(f)
      if (f > i) i++
      if (i < 1) i = 1
      dims[NR-2] = i
    }
    END {
      if (length(dims) != 3) {
        # 未读到三条矢量，退回 1×1×1
        printf("1 1 1\n")
      } else {
        printf("%d %d %d\n", dims[1], dims[2], dims[3])
      }
    }
  ' "$POSCAR"
)

echo "→ Using supercell dimensions: ${n1}×${n2}×${n3}"

# --- 调用 phonopy 生成动态超胞 ---
phonopy -d --dim="${n1} ${n2} ${n3}" --pa auto -c "$POSCAR"
