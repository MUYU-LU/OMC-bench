# OBenchmark Cookbook | 有机分子晶体 ML 势能评测平台使用手册

---

## 目录导航

1. [项目简介](#1-项目简介)
2. [快速开始流程](#2-快速开始流程)
3. [脚本-任务-文件对照表](#3-脚本-任务-文件对照表)
4. [详细任务说明（含命令与参数解释）](#4-详细任务说明含命令与参数解释)
5. [关键文件格式举例](#5-关键文件格式举例)
6. [常见问题与排查](#6-常见问题与排查)
7. [项目结构一览](#7-项目结构一览)

---

## 1. 项目简介

本平台用于有机分子晶体机器学习势能模型的自动化评测，支持多卡并行或单卡并行：

- 批量结构的能量/力/应力误差评估
- 结构优化与 RMSD 批量对比
- Polymorph 能量归一化与分组排名
- ML 声子、热力学、DOS 计算与对标

全部脚本均支持命令行参数。

---

## 2. 快速开始流程

1. 安装依赖（Python>=3.9，ase，phonopy，numpy，pandas，scipy，tqdm，以及所需 ML 势能包）。
2. 配置好 `calculator_defs.json`（添加模型名及模型路径）。
3. 准备好输入结构、参考结构、能量表等数据。
4. 按“脚本-任务-文件对照表”选择脚本，核对输入，运行任务。
5. 查看输出文件或命令行结果。

> 建议先通读本手册，避免输入/输出文件格式误用。

---

## 3. 脚本-任务-文件对照表

| 任务编号 | 任务描述                    | 脚本文件                       | 主要输入文件/目录                                   | 主要输出文件/目录                                           |
|----------|-----------------------------|--------------------------------|----------------------------------------------------|-------------------------------------------------------------|
| 1        | xyz 批量能量/力/应力评测     | `evaluate_general_prediction.py` | `evaluation.xyz`                                   | `results/task_1/eval_results.csv`                           |
| 2-1      | 结构批量优化                | `batch_optimize.py`            | `Cocrystal_init_str/`                               | `results/task_2/optimized_xyz/`                             |
| 2-2      | 优化结构 RMSD 对比          | `calculate_RMSD_batch.py`      | `results/task_2/optimized_xyz/`, `ref_cif/`         | `results/task_2/rmsd_results.csv`                           |
| 3-1      | polymorph 结构批量优化      | `batch_optimize.py`            | `Polymorph_init_str`                                | `results/task_3/optimized_xyz/`, `results/task_3/individual_results` |
| 3-2      | polymorph 分组排名          | `poly_ranking.py`              | `results/task_3/individual_results/`, `ref_energy.csv` | `results/task_3/summary_by_polymorph.json`                  |
| 4-1      | 声子结构优化                | `batch_optimize.py`            | `phonon_init_str/`                                  | `results/task_4/optimized_xyz/`                             |
| 4-2      | ML 声子/热力学/DOS 计算     | `ml_phonon_benchmark.py`       | `results/task_4/optimized_xyz/`                     | `results/task_4/phonon_results`                             |
| 4-3      | 声子/热力学评测对比         | `compare_metrics_phonon.py`    | `phonon_benchmark_summary_ref.csv`, `results/task_4/phonon_results/ml_phonon_summary.csv` | `results/task_4/metrics_summary.csv`                        |

> 说明：所有模型配置需通过 `calculator_defs.json` 指定。

---

## 4. 详细任务说明（含命令与参数解释）

### 【任务1】批量能量/力/应力误差评测

**用途**：对 `evaluation.xyz` 多帧结构进行能量/力/应力批量误差统计。

**脚本**：`evaluate_general_prediction.py`

**示例命令**：

```bash
python evaluate_general_prediction.py \
    --xyz_file evaluation.xyz \
    --model_name mace_mp \
    --config_json calculator_defs.json \
    --output_csv results/task_1/eval_results.csv \
    --n_jobs 20
```

**输入要求**：

`evaluation.xyz` 每帧含 `REF_energy`、`REF_stress`、`REF_forces` 在第二行注释行。

**输出内容**：

`results/task_1/eval_results.csv` — 误差结果表，每帧误差/命令行总 MAE、RMSE。

---

### 【任务2】结构优化与 RMSD 评测

#### 1. 结构优化

**脚本**：`batch_optimize.py`

**命令示例**：

```bash
python batch_optimize.py \
    --input_dir Cocrystal_init_str \
    --output_dir results/task_2 \
    --model_name mace_mp \
    --config_json calculator_defs.json \
    --fmax 0.01 \
    --max_steps 3000 \
    --gpus 0 1 2 3 4 5 6 7 \
    --n_jobs 16
```

**输入**：`Cocrystal_init_str/` 下 `.cif` 结构。

**输出**：`results/task_2/optimized_xyz/` 下优化后 `.xyz` 文件。

#### 2. 批量 RMSD 比对

**脚本**：`calculate_RMSD_batch.py`

**命令示例**：

```bash
python calculate_RMSD_batch.py \
    --input_dir results/task_2/optimized_xyz \
    --ref_dir ref_cif \
    --output results/task_2/rmsd_results.csv
```

**输出**：`results/task_2/rmsd_results.csv` — 优化结构与参考结构 RMSD。

---

### 【任务3】Polymorph 能量排序与分组

#### 1. 结构优化

**脚本**：`batch_optimize.py`

**命令示例**：

```bash
python batch_optimize.py \
    --input_dir Polymorph_init_str \
    --output_dir results/task_3 \
    --model_name mace_mp \
    --config_json calculator_defs.json \
    --compare energy \
    --ref_energy_csv ref_energy.csv \
    --gpus 4 5 6 7 \
    --n_jobs 16
```

**输入**：`Polymorph_init_str/` (.cif)

**输出**：`results/task_3/optimized_xyz/`、`results/task_3/results.csv`

#### 2. Polymorph 分组排名

**脚本**：`poly_ranking.py`

**命令示例**：

```bash
python poly_ranking.py \
    --input_dir results/task_3/individual_results/ \
    --output results/task_3/summary_by_polymorph.json \
    --ref_csv ref_energy.csv
```

**输入**：`results/task_3/individual_results`、`ref_energy.csv`。

**输出**：`results/task_3/summary_by_polymorph.json`。

---

### 【任务4】ML 声子/热力学/DOS 评测与对比

#### 1. 结构优化

**脚本**：`batch_optimize.py`

**命令示例**：

```bash
python batch_optimize.py \
    --input_dir phonon_init_str \
    --output_dir results/task_4 \
    --model_name mace_mp \
    --config_json calculator_defs.json \
    --fmax 0.001 \
    --max_steps 3000 \
    --gpus 0 1 2 3 4 5 6 7 \
    --n_jobs 16
```

**输入**：`phonon_init_str/`。

**输出**：`results/task_4/optimized_xyz/`。

#### 2. ML 声子/热力学/DOS 批量计算

**脚本**：`ml_phonon_benchmark.py`

**命令示例**：

```bash
python ml_phonon_benchmark.py \
    --input_dir results/task_4/optimized_xyz \
    --outdir results/task_4/phonon_results \
    --model_name mace_mp \
    --config_json calculator_defs.json \
    --n_jobs 12
```

**输出**：`results/task_4/phonon_results/` 下每材料 `ml.yaml` 和 `json`，以及 `results/task_4/phonon_results/ml_phonon_summary.csv`。

#### 3. 声子/热力学评测对比

**脚本**：`compare_metrics_phonon.py`

**命令示例**：

```bash
python compare_metrics_phonon.py phonon_benchmark_summary_ref.csv results/task_4/phonon_results/ml_phonon_summary.csv
```

**输出**：`results/task_4/phonon_results/metrics_summary.csv`。

---

### 【任务5】升华焓计算评测

#### 1. 结构优化

**脚本**：`batch_optimize.py`

**命令示例**：<br>
#气体结构优化#
```bash
python batch_optimize.py \
    --input_dir X23_init_str/gas \
    --output_dir results/task_5/gas \
    --model_name mace_mp \
    --config_json calculator_defs.json \
    --fmax 0.0005 \
    --max_steps 3000 \
    --gpus 0 1 2 3 4 5 6 7 \
    --n_jobs 24
```
#固体结构优化#
```bash
python batch_optimize.py \
    --input_dir X23_init_str/solid \
    --output_dir results/task_5/solid \
    --model_name mace_mp \
    --config_json calculator_defs.json \
    --fmax 0.0005 \
    --max_steps 3000 \
    --gpus 0 1 2 3 4 5 6 7 \
    --n_jobs 24
```

#### 2. 振动能计算
#气体振动能计算
```bash
python gas_gha_batch.py \
    --input_dir results/task_5/gas/optimized_xyz \
    --model_name mace_mp \
    --config_json calculator_defs.json
```

#固体振动能计算
```bash
python solid_gha_batch.py \
    --input_dir results/task_5/solid/optimized_xyz \
    --model_name mace_mp \
    --config_json calculator_defs.json \
    --gpus 0 1 2 3 4 5 6 7\
    --n_jobs 24
```
#### 3. 升华焓对比
```bash
python compare_sublimation_energys.py \
    --



## 5. 关键文件格式举例

### 1) `calculator_defs.json`

```json
{
  "mace_test": {"arch": "mace", "path": "/path/to/mace_model.pt"}
}
```

---

### 2) `ref_energy.csv`

```
name,ref_energy,n_mol,polymorph
ABC,-237.0,2,ABC
ABC01,-239.1,2,ABC
```

---

### 3) xyz/cif 结构文件命名规范

- 优化后结构：`ABC_opt.extxyz`

---

## 6. 常见问题与排查

- **新增/切换模型**：编辑 `calculator_defs.json`，配置模型名、路径。
- **文件格式不符/字段缺失**：请参照“关键文件格式举例”检查输入格式与字段。
- **任务运行**：各任务可独立运行，也可串联；如部分结构失败或缺失，脚本会自动跳过并输出提示。

---

## 7. 项目结构一览

```
project_root/
├── calculator_factory.py           # 统一模型加载接口
├── calculator_defs.json            # 势能模型配置
├── batch_optimize.py               # 结构优化与能量
├── calculate_RMSD_batch.py         # 批量 RMSD 评测
├── evaluate_general_prediction.py  # 批量能量/力/应力误差
├── ml_phonon_benchmark.py          # 声子/热力学/DOS
├── compare_metrics_phonon.py       # 声子/热力学对比
├── poly_ranking.py                 # polymorph 排序
├── ref_energy.csv                  # 能量/分组表
├── ref_xyz/                        # 参考 xyz 结构
├── evaluation.xyz                  # 多帧标签 xyz
├── Cocrystal_init_str/             # 初始共晶结构
├── Polymorph_init_str/             # 初始 polymorph 结构
├── phonon_init_str/                # 初始声子结构
└── results/
    ├── task_1/
    ├── task_2/
    ├── task_3/
    ├── task_4/
    └── phonon_results/             # 声子/热力学输出
└── phonon_benchmark_summary_ref.csv
```

---

*文档结束。若需导出为单独 Markdown 文件、调整格式（如添加锚点、更多示例、表格美化等），或转换为 PDF/HTML，我可以继续帮你处理。*

