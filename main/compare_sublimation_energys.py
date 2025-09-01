import pandas as pd
# DMC lattice energy
DMC_lattice_energys = pd.read_csv('DMC_lattice_energy.csv')
# MLIP gas vibration energy
MLIP_gas_vibration_energys = pd.read_csv('results/task_5/gas_qha/gasqha_summary.csv')
MLIP_gas_vibration_energys["OMC"] = (
    MLIP_gas_vibration_energys["OMC"]
    .str.split("_")
    .apply(lambda x: "_".join(x[1:-1]))
)

# MLIP solid vibration energy
import glob, json
jsons_files = glob.glob('results/task_5/solid_qha/*/*.json')
MLIP_solid_vibration_energys = []
for js in jsons_files:
    with open(js, 'r') as f:
        data = json.load(f)
        MLIP_solid_vibration_energys.append(data)
MLIP_solid_vibration_energys = pd.DataFrame(MLIP_solid_vibration_energys)
MLIP_solid_vibration_energys["OMC"] = (
    MLIP_solid_vibration_energys["OMC"]
    .str.split("_")
    .apply(lambda x: "_".join(x[0:-1]))
)

# Merge gas and solid vibration energies
MLIP_vibration_energys_all = pd.merge(
    MLIP_gas_vibration_energys,
    MLIP_solid_vibration_energys,
    on='OMC'
)
MLIP_vibration_energys_all["delta_vibration_energy_kjmol"] = (
    MLIP_vibration_energys_all["H_thermal(T*)(kJ/mol)"]
    - MLIP_vibration_energys_all["E_vibration_e_kJmol"]
) # gas - solid

# Calculate sublimation energies
MLIP_sublimation_energys = DMC_lattice_energys.merge(
    MLIP_vibration_energys_all,
    on='OMC'
)
MLIP_sublimation_energys["sublimation_energy_kjmol"] = (
    MLIP_sublimation_energys["delta_vibration_energy_kjmol"]
    + (- MLIP_sublimation_energys["DMC_lattice_kJmol"])
)

# Compare with experimental data
ref_sublimation_energys = pd.read_csv('sublimation_exp_data_determine.csv')
all = MLIP_sublimation_energys.merge(ref_sublimation_energys, on='OMC')

errors = all["sublimation_energy_kjmol"] - all["Sublimation enthalpy"]

all["AbsError"] = errors.abs()
all["SqError"] = errors**2

MAE = errors.abs().mean()
RMSE = (errors**2).mean()**0.5

print("MAE:", MAE)
print("RMSE:", RMSE)

# 保存详细结果
all.to_csv('results/task_5/sublimation_energies_result.csv', index=False)

# 额外保存 MAE 和 RMSE
metrics = pd.DataFrame({
    "Metric": ["MAE", "RMSE"],
    "Value": [MAE, RMSE]
})
metrics.to_csv('results/task_5/sublimation_energies_metrics.csv', index=False)
