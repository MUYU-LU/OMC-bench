# OBenchmark Cookbook | User Manual for Organic Molecular Crystal MLIP Benchmark Platform

---

## Table of Contents

1. [Overview](#1-overview)
2. [Quick Start](#2-quick-start)
3. [Script–Task–File Map](#3-script–task–file-map)
4. [Detailed Tasks (commands and parameter notes)](#4-detailed-tasks-commands-and-parameter-notes)
5. [Key File Formats](#5-key-file-formats)
6. [FAQ & Troubleshooting](#6-faq--troubleshooting)
7. [Project Structure](#7-project-structure)

---

## 1. Overview

This platform automates benchmarking of machine-learning interatomic potentials(MLIP) for organic molecular crystals. It supports single-GPU or multi-GPU parallel runs.

Main capabilities:

- Batch evaluation of energy/forces/stress errors.
- Batch structure optimization and RMSD comparison.
- Polymorph normalization and grouped ranking.
- ML phonons, thermodynamics, and DOS calculations with reference comparison.
- Sublimation enthalpy evaluation.

All scripts accept command-line arguments.

Model configuration is supplied via `calculator_defs.json` (`--model_name`, `--config_json`).

---

## 2. Quick Start

1. Install dependencies as the followings:
```bash
# 1️⃣. Create and activate a clean conda environment
conda create -n omatbench python=3.10 -y
conda activate omatbench

# 2️⃣. Clone the repository
git clone https://github.com/MUYU-LU/Omatbench.git
cd Omatbench

# 3️⃣. Install in editable mode (with dependencies from setup.py)
pip install -e .
```

2. Configure `calculator_defs.json` (add model names and model file paths).
3. Prepare input structures, references, and energy tables.
4. Choose a script per the “Script–Task–File Map”, check inputs, run.
5. Inspect outputs or CLI summaries.

Notes:
- `--n_jobs` controls CPU-level structure batching.
- `--gpus` selects GPU device IDs (e.g., `--gpus 0 1 2`).

---

## 3. Script–Task–File Map

| Task ID | Description                            | Script                          | Main Inputs                                                          | Main Outputs                                                                                  |
|:------:|----------------------------------------|---------------------------------|----------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| 1      | Batch E/F/σ error on xyz               | `evaluate_general_prediction.py`| `evaluation.xyz`                                                     | `results/task_1/eval_results.csv`                                                             |
| 2-1    | Batch structure optimization           | `batch_optimize.py`             | `Cocrystal_init_str/`                                                | `results/task_2/optimized_xyz/`                                                               |
| 2-2    | RMSD comparison                        | `calculate_RMSD_batch.py`       | `results/task_2/optimized_xyz/`, `ref_cif/`                          | `results/task_2/rmsd_results.csv`                                                             |
| 3-1    | Polymorph optimization                 | `batch_optimize.py`             | `Polymorph_init_str/`                                                | `results/task_3/optimized_xyz/`, `results/task_3/individual_results/`, `results/task_3/results.csv` |
| 3-2    | Polymorph grouped ranking              | `poly_ranking.py`               | `results/task_3/individual_results/`, `ref_energy.csv`               | `results/task_3/summary_by_polymorph.json`                                                    |
| 4-1    | Phonon structures optimization         | `batch_optimize.py`             | `phonon_init_str/`                                                   | `results/task_4/optimized_xyz/`                                                               |
| 4-2    | ML Phonon/Thermo/DOS                   | `ml_phonon_benchmark.py`        | `results/task_4/optimized_xyz/`                                      | `results/task_4/phonon_results/` (per-material `ml.yaml`/`json`, `ml_phonon_summary.csv`)     |
| 4-3    | Phonon/Thermo metrics comparison       | `compare_metrics_phonon.py`     | `phonon_benchmark_summary_ref.csv`, `results/task_4/phonon_results/ml_phonon_summary.csv` | `results/task_4/metrics_summary.csv`                                                          |
| 5-1    | Gas optimization (X23/gas)             | `batch_optimize.py`             | `X23_init_str/gas/`                                                  | `results/task_5/gas/optimized_xyz/`                                                           |
| 5-2    | Solid optimization (X23/solid)         | `batch_optimize.py`             | `X23_init_str/solid/`                                                | `results/task_5/solid/optimized_xyz/`                                                         |
| 5-3    | Gas vibrational energy (GHA)           | `gas_gha_batch.py`              | `results/task_5/gas/optimized_xyz/`                                  | `results/task_5/gas/gas_qha/`                                                             |
| 5-4    | Solid vibrational energy (GHA)         | `solid_gha_batch.py`            | `results/task_5/solid/optimized_xyz/`                                | `results/task_5/solid/solid_qha/`                                                           |
| 5-5    | Sublimation enthalpy comparison        | `compare_sublimation_energys.py`| `default`                                                            | `results/task_5/sublimation_energies_metrics.csv`                                                      |

All models are specified via `calculator_defs.json`.

---

## 4. Detailed Tasks (commands and parameter notes)

### Task 1 — Batch energy/forces/stress error

**Script**: `evaluate_general_prediction.py`

**Example**:
```bash
python evaluate_general_prediction.py \
  --xyz_file evaluation.xyz \
  --model_name mace_mp \
  --config_json ../calculator_defs.json \
  --output_csv ../results/task_1/eval_results.csv \
  --n_jobs 20
```

**Input**: each frame of `evaluation.xyz` stores `REF_energy`, `REF_stress`, `REF_forces` in the second comment line.

**Output**: `results/task_1/eval_results.csv` with per-frame errors and overall MAE/RMSE on CLI.

---

### Task 2 — Optimization and RMSD

#### 2-1 Optimization

**Script**: `batch_optimize.py`

**Example**:
```bash
python batch_optimize.py \
  --input_dir Cocrystal_init_str \
  --output_dir ../results/task_2 \
  --model_name mace_mp \
  --config_json ../calculator_defs.json \
  --fmax 0.01 \
  --max_steps 3000 \
  --gpus 0 1 2 3 4 5 6 7 \
  --n_jobs 16
```

**Input**: `Cocrystal_init_str/*.cif`  
**Output**: `results/task_2/optimized_xyz/*.xyz`

#### 2-2 RMSD

**Script**: `calculate_RMSD_batch.py`

**Example**:
```bash
python calculate_RMSD_batch.py \
  --input_dir results/task_2/optimized_xyz \
  --ref_dir ref_cif \
  --output results/task_2/rmsd_results.csv
```

**Output**: `results/task_2/rmsd_results.csv`

---

### Task 3 — Polymorph ranking

#### 3-1 Optimization

**Script**: `batch_optimize.py`

**Example**:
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

**Input**: `Polymorph_init_str/*.cif`  
**Outputs**: `results/task_3/optimized_xyz/`, `results/task_3/results.csv`

#### 3-2 Grouped ranking

**Script**: `poly_ranking.py`

**Example**:
```bash
python poly_ranking.py \
  --input_dir results/task_3/individual_results/ \
  --output results/task_3/summary_by_polymorph.json \
  --ref_csv ref_energy.csv
```

**Inputs**: `results/task_3/individual_results/`, `ref_energy.csv`  
**Output**: `results/task_3/summary_by_polymorph.json`

---

### Task 4 — ML Phonon/Thermo/DOS and comparison

#### 4-1 Optimization

**Script**: `batch_optimize.py`

**Example**:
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

**Input**: `phonon_init_str/`  
**Output**: `results/task_4/optimized_xyz/`

#### 4-2 ML Phonon/Thermo/DOS

**Script**: `ml_phonon_benchmark.py`

**Example**:
```bash
python ml_phonon_benchmark.py \
  --input_dir results/task_4/optimized_xyz \
  --outdir results/task_4/phonon_results \
  --model_name mace_mp \
  --config_json calculator_defs.json \
  --n_jobs 12
```

**Outputs**: per-material `ml.yaml` and `json` files, and `results/task_4/phonon_results/ml_phonon_summary.csv`

#### 4-3 Metrics comparison

**Script**: `compare_metrics_phonon.py`

**Example**:
```bash
python compare_metrics_phonon.py phonon_benchmark_summary_ref.csv results/task_4/phonon_results/ml_phonon_summary.csv
```

**Output**: `results/task_4/phonon_results/metrics_summary.csv`

---

### Task 5 — Sublimation enthalpy

#### 5-1 Gas optimization

**Script**: `batch_optimize.py`

**Example**:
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

#### 5-2 Solid optimization

**Script**: `batch_optimize.py`

**Example**:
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

#### 5-3 Gas vibrational energy (GHA)

**Script**: `gas_gha_batch.py`

**Example**:
```bash
python gas_gha_batch.py \
  --input_dir results/task_5/gas/optimized_xyz \
  --model_name mace_mp \
  --config_json calculator_defs.json
```

#### 5-4 Solid vibrational energy (GHA)

**Script**: `solid_gha_batch.py`

**Example**:
```bash
python solid_gha_batch.py \
  --input_dir results/task_5/solid/optimized_xyz \
  --model_name mace_mp \
  --config_json calculator_defs.json \
  --gpus 0 1 2 3 4 5 6 7 \
  --n_jobs 24
```

#### 5-5 Sublimation enthalpy comparison

**Script**: `compare_sublimation_energys.py`

**Example**:
```bash
python compare_sublimation_energys.py
```

**Inputs**: `default`.  
**Output**: `results/task_5/sublimation_energies_metrics.csv`.

---

## 5. Key File Formats

### 1) `calculator_defs.json`
```json
{
  "mace_mp":   { "arch": "mace", "path": "/models/mace_mp.pt" },
  "mace_test": { "arch": "mace", "path": "/path/to/mace_model.pt" },
  ...
}
```

### 2) `ref_energy.csv`
```
name,ref_energy,n_mol,polymorph
ABC,-237.0,2,ABC
ABC01,-239.1,2,ABC
...
```

### 3) `evaluation.xyz` (per-frame labels in the second comment line)
```xyz
10
REF_energy=-123.456; REF_stress=[0.1,0.2,0.3,0.0,0.0,0.0]; REF_forces=[[0.01,0.02,0.03], ...]
C 0.0 0.0 0.0
...
```

### 4) Structure naming
- Optimized structures: `ABC_opt.extxyz`

### 5) `DMC_lattice_energy.csv`
```
OMC,DMC_lattice_kJmol,DMC_error_kJmol
cyclohexanedione,-88.3,1
acetic_acid,-71.7,0.6
...
```

### 6) `sublimation_exp_data_determine.csv`
```
OMC,Sublimation enthalpy,Temperature
cyclohexanedione,81.1,298
acetic_acid,67.7,290
...
```

---

## 6. FAQ & Troubleshooting

- *Model not found*: ensure `--model_name` matches a key in `calculator_defs.json` and `path` points to the model file.
- *Unit mismatch*: keep energy/stress/forces in eV, eV/Å³, eV/Å for the task 1-3, kj/mol for task 4-5.
- *Parallel settings*: `--n_jobs` sets structure-level parallelism; avoid oversubscription with BLAS by setting `OMP_NUM_THREADS=1` if needed.
- *GPU selection*: use `--gpus` to list device IDs.
- *Optimization convergence*: adjust `--fmax` or `--max_steps` if needed.
---

## 7. Project Structure
```
main/
├── calculator_factory.py                 # common: unified model loader
├── calculator_defs.json                  # common: model configuration (used in all tasks)
│
├── evaluate_general_prediction.py        # Task 1: batch energy/force/stress error
├── batch_optimize.py                     # Task 2, 3, 4, 5: structure optimization
├── calculate_RMSD_batch.py               # Task 2: RMSD comparison
├── poly_ranking.py                       # Task 3: polymorph grouping & ranking
├── ml_phonon_benchmark.py                # Task 4: ML phonon / thermodynamics / DOS
├── compare_metrics_phonon.py             # Task 4: phonon metrics comparison
├── gas_gha_batch.py                      # Task 5: gas vibrational energy (QHA/GHA)
├── solid_gha_batch.py                    # Task 5: solid vibrational energy (QHA/GHA)
├── compare_sublimation_energys.py        # Task 5: sublimation enthalpy comparison
│
├── evaluation.xyz                        # Task 1: xyz structures with reference labels
├── ref_energy.csv                        # Task 3: reference energies
├── phonon_benchmark_summary_ref.csv      # Task 4: reference phonon benchmark summary
├── DMC_lattice_energy.csv                # Task 5: DMC lattice energy
├── sublimation_exp_data_determine.csv    # Task 5: experimental reference data
│
├── Cocrystal_init_str/                   # Task 2: initial co-crystal structures
├── Polymorph_init_str/                   # Task 3: initial polymorph structures
├── phonon_init_str/                      # Task 4: initial phonon calculation structures
├── X23_init_str/                         # Task 5: initial X23 dataset structures
│   ├── gas/                              # Task 5: gas phase structures
│   └── solid/                            # Task 5: solid phase structures
│
└── results/
    ├── task_1/                           # Task 1 outputs (eval_results.csv)
    ├── task_2/                           # Task 2 outputs
    │   ├── optimized_xyz/                # Task 2: optimized structures
    │   └── individual_results/           # Task 2: per-structure details
    ├── task_3/                           # Task 3 outputs
    │   ├── optimized_xyz/                # Task 3: optimized polymorphs
    │   └── individual_results/           # Task 3: per-polymorph details
    ├── task_4/                           # Task 4 outputs
    │   ├── optimized_xyz/                # Task 4: optimized phonon structures
    │   ├── individual_results/           # Task 4: per-material results
    │   └── phonon_results/               # Task 4: phonon spectra, DOS, thermo
    └── task_5/                           # Task 5 outputs
        ├── gas/
        │   ├── optimized_xyz/            # Task 5: gas optimized structures
        │   └── individual_results/       # Task 5: per-molecule details
        ├── solid/
        │   ├── optimized_xyz/            # Task 5: solid optimized structures
        │   └── individual_results/       # Task 5: per-structure details
        ├── gas_qha/                      # Task 5: gas vibrational energy results
        └── solid_qha/                    # Task 5: solid vibrational energy results
     
```
