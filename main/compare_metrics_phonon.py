import pandas as pd
import numpy as np
from ast import literal_eval
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.integrate import simpson
from scipy.stats import entropy
from scipy.interpolate import interp1d

def normalize_name(s):
    # 只保留前面的主名部分，比如 OXAMID04_opt -> OXAMID04
    return s.split('_')[0]

def load_csv(path):
    print(path)
    df = pd.read_csv(path, converters={"DOS_freq": literal_eval, "DOS": literal_eval})
    df["Material"] = df["Material"].apply(normalize_name)
    return df.set_index("Material")

def calc_scalar_metrics(ref, pred, col):
    y_true = ref[col]
    y_pred = pred[col]
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

def calc_dos_metrics(ref, pred, n_points=1000):
    maes, rmses, kls = [], [], []
    for m in ref.index:
        if m not in pred.index:
            continue
        freq_ref = np.array(ref.loc[m, "DOS_freq"])
        dos_ref = np.array(ref.loc[m, "DOS"])
        freq_pred = np.array(pred.loc[m, "DOS_freq"])
        dos_pred = np.array(pred.loc[m, "DOS"])

        # 取两侧频率区间交集
        start = max(freq_ref[0], freq_pred[0])
        end = min(freq_ref[-1], freq_pred[-1])
        if end - start < 1e-5:
            continue
        freq_common = np.linspace(start, end, n_points)

        # 用线性插值（你可以改为 kind='cubic'）
        interp_ref = interp1d(freq_ref, dos_ref, kind="linear", fill_value=0, bounds_error=False)
        interp_pred = interp1d(freq_pred, dos_pred, kind="linear", fill_value=0, bounds_error=False)
        dos_ref_interp = interp_ref(freq_common)
        dos_pred_interp = interp_pred(freq_common)

        # 归一化（使用 simpson 积分）
        area_ref = simpson(dos_ref_interp, x=freq_common)
        area_pred = simpson(dos_pred_interp, x=freq_common)
        if area_ref == 0 or area_pred == 0:
            continue

        dos_ref_norm = dos_ref_interp / area_ref
        dos_pred_norm = dos_pred_interp / area_pred

        # MAE, RMSE (归一化后)
        maes.append(mean_absolute_error(dos_ref_norm, dos_pred_norm))
        rmses.append(np.sqrt(mean_squared_error(dos_ref_norm, dos_pred_norm)))

        # KL 散度
        epsilon = 1e-10
        p = dos_ref_norm + epsilon
        q = dos_pred_norm + epsilon
        p /= p.sum()
        q /= q.sum()
        kl = entropy(p, q)
        kls.append(kl)
    if maes:
        return np.mean(maes), np.mean(rmses), np.mean(kls)
    else:
        return np.nan, np.nan, np.nan

def main(ref_csv, pred_csv):
    ref = load_csv(ref_csv)
    pred = load_csv(pred_csv)
    # 只对重叠材料
    common = ref.index.intersection(pred.index)
    ref, pred = ref.loc[common], pred.loc[common]
    print(f"共有{len(common)}个材料可比对\n")

    columns = [
        "w_max(THz)",
        "Entropy_300K(J/mol/K)",
        "Free_energy_300K(meV)",
        "Cv_300K(J/mol/K)"
    ]

    results = []

    for col in columns:
        mae, rmse, r2 = calc_scalar_metrics(ref, pred, col)
        print(f"{col:30s}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")
        results.append({
            "Metric": col,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "KL": np.nan   # 占位，KL只对DOS有
        })

    dos_mae, dos_rmse, dos_kl = calc_dos_metrics(ref, pred)
    print(f"{'DOS(normed)':30s}: MAE={dos_mae:.4f}, RMSE={dos_rmse:.4f}, KL={dos_kl:.4f}")
    results.append({
        "Metric": "DOS(normed)",
        "MAE": dos_mae,
        "RMSE": dos_rmse,
        "R2": np.nan,   # 没有R2
        "KL": dos_kl
    })

    # 保存到CSV
    df_metrics = pd.DataFrame(results)
    out_csv = "results/task_4/metrics_summary.csv"
    df_metrics.to_csv(out_csv, index=False)
    print(f"\n所有指标保存到: {out_csv}")

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("用法: python compare_metrics_phonon.py phonon_benchmark_summary_ref.csv ml_phonon_benchmark_summary.csv")
        exit(1)
    main(sys.argv[1], sys.argv[2])
