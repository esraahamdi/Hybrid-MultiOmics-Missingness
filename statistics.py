# statistics.py (supports Control_seeds.xlsx as baseline)
# Reads per-seed Excel files named: Dynamic_42.xlsx, Exhaustive_42.xlsx, Imputation_42.xlsx, Hybrid_42.xlsx (optionally Baseline_42.xlsx)
# Also supports a single baseline file named: Control_seeds.xlsx  with columns:
#   Seed, Accuracy, Precision, Recall, F1, TN, FP, FN, TP
#
# Produces (in StatisticsResults/ next to this script):
#   - approach_summary_mean_sd.csv
#   - approach_summary_mean_sd_relative.csv               (if baseline available)
#   - approach_significance_pvalues.csv                   (Wilcoxon, Holm-adjusted, effect size r)
#   - per_scenario_summary_mean_sd.csv                    (if Scenario present)
#   - per_scenario_significance_pvalues.csv               (if Scenario present)
#   - per_scenario_<Scenario>_significance_pvalues.csv    (sanitized scenario name)

import os
import re
import glob
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, norm

# -----------------------------
# Paths / Config
# -----------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "Results")  # folder with all XLSX
PREFIXES = ["Baseline", "Dynamic", "Exhaustive", "Imputation", "Hybrid"]
FILENAME_RX = re.compile(r"^(Baseline|Dynamic|Exhaustive|Imputation|Hybrid)_(\d+)\.xlsx$", re.IGNORECASE)
METRICS = ["Accuracy", "F1", "Balanced Accuracy", "TrainTime", "TestTime", "TotalTime"]
TIME_COLS = ["TrainTime", "TestTime", "TotalTime"]
CONTROL_BASELINE_FILE = os.path.join(BASE_DIR, "Control_seeds.xlsx")

# Output folder
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "Statistics_Results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_csv(df: pd.DataFrame, filename: str):
    """Save a CSV into OUTPUT_DIR."""
    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=False)
    print(f"[INFO] Saved: {path}")

# -----------------------------
# Helpers
# -----------------------------
def safe_name(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', '_', str(s)).replace(' ', '_')

def find_per_seed_excels():
    # Only return once; no double-append
    candidates = sorted(glob.glob(os.path.join(BASE_DIR, "*.xlsx")))
    return [p for p in candidates if FILENAME_RX.match(os.path.basename(p))]

def read_excel_file(path):
    return pd.read_excel(path, sheet_name=0)

def normalize_columns(df):
    df.columns = df.columns.astype(str).str.strip()
    rename_map = {
        "F1 Score": "F1",
        "F1-Score": "F1",
        "Balanced Acc.": "Balanced Accuracy",
        "Balanced_Accuracy": "Balanced Accuracy",
        "BalancedAccuracy": "Balanced Accuracy",
        "Train Time": "TrainTime",
        "Test Time": "TestTime",
        "Avg Train Time (seconds)": "TrainTime",
        "Avg Test Time (seconds)": "TestTime",
        "Avg Total Time (seconds)": "TotalTime",
        " TN": "TN", " TP": "TP", " FP": "FP", " FN": "FN",
    }
    for k, v in list(rename_map.items()):
        if k in df.columns:
            df = df.rename(columns={k: v})
    # Case-normalize confusion matrix labels if needed
    lower_map = {c.lower(): c for c in df.columns}
    for raw, normd in [("tp", "TP"), ("tn", "TN"), ("fp", "FP"), ("fn", "FN")]:
        if raw in lower_map and normd not in df.columns:
            df = df.rename(columns={lower_map[raw]: normd})
    return df

def coerce_numeric(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def ensure_metrics(df):
    cols = set(df.columns)
    eps = 1e-12

    if "Balanced Accuracy" not in cols and {"TN", "FP", "FN", "TP"}.issubset(cols):
        tpr = df["TP"] / (df["TP"] + df["FN"] + eps)
        tnr = df["TN"] / (df["TN"] + df["FP"] + eps)
        df["Balanced Accuracy"] = 0.5 * (tpr + tnr)

    if "Accuracy" not in cols and {"TN", "FP", "FN", "TP"}.issubset(cols):
        total = df[["TN", "FP", "FN", "TP"]].sum(axis=1)
        total = total.replace(0, np.nan)
        df["Accuracy"] = (df["TN"] + df["TP"]) / total

    if "F1" not in cols and {"Precision", "Recall"}.issubset(cols):
        pr = df["Precision"].astype(float)
        rc = df["Recall"].astype(float)
        denom = (pr + rc).replace(0, np.nan)
        df["F1"] = 2 * (pr * rc) / denom

    if "TotalTime" not in cols:
        if "TrainTime" in df.columns or "TestTime" in df.columns:
            df["TotalTime"] = df.get("TrainTime", 0) + df.get("TestTime", 0)
    return df

def infer_approach_seed_from_filename(path):
    base = os.path.basename(path)
    m = FILENAME_RX.match(base)
    if not m:
        return None, None
    approach = m.group(1).capitalize()
    seed = int(m.group(2))
    return approach, seed

def aggregate_file(path):
    approach, seed_from_name = infer_approach_seed_from_filename(path)
    if not approach:
        return None
    try:
        df = read_excel_file(path)
    except Exception as e:
        print(f"[WARN] Failed to read {path}: {e}")
        return None

    df = normalize_columns(df)
    df = coerce_numeric(df, METRICS + ["Precision", "Recall", "TN", "FP", "FN", "TP"] + TIME_COLS + ["Seed"])
    df = ensure_metrics(df)

    if "Accuracy" not in df.columns and "F1" not in df.columns:
        print(f"[SKIP] {path}: no Accuracy/F1 (or derivable). Columns: {list(df.columns)}")
        return None

    df["Approach"] = approach
    if "Seed" not in df.columns or df["Seed"].isna().all():
        df["Seed"] = seed_from_name

    keep = ["Approach", "Seed"]
    if "Scenario" in df.columns:
        keep.append("Scenario")
    for c in METRICS + TIME_COLS:
        if c in df.columns:
            keep.append(c)
    keep = list(dict.fromkeys(keep))

    group_cols = ["Approach", "Seed"] + (["Scenario"] if "Scenario" in keep else [])
    group_cols = list(dict.fromkeys(group_cols))

    one = (df[keep]
           .groupby(group_cols, dropna=False)
           .mean(numeric_only=True)
           .reset_index())
    return one

def load_control_baseline():
    if not os.path.exists(CONTROL_BASELINE_FILE):
        return None
    try:
        base = read_excel_file(CONTROL_BASELINE_FILE)
    except Exception as e:
        print(f"[WARN] Failed to read {CONTROL_BASELINE_FILE}: {e}")
        return None
    base = normalize_columns(base)
    base = coerce_numeric(base, ["Seed", "Accuracy", "Precision", "Recall", "F1", "TN", "FP", "FN", "TP"])
    base = ensure_metrics(base)
    keep = ["Seed", "Accuracy", "F1", "Balanced Accuracy"]
    if "Scenario" in base.columns:
        keep.insert(1, "Scenario")
    base = base[[c for c in keep if c in base.columns]].copy()
    keys = ["Seed"] + (["Scenario"] if "Scenario" in base.columns else [])
    base = base.groupby(keys, dropna=False).mean(numeric_only=True).reset_index()
    base = base.rename(columns={m: f"{m}_Baseline" for m in ["Accuracy", "F1", "Balanced Accuracy"] if m in base.columns})
    return base

def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float).reshape(-1)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for k, idx in enumerate(order):
        adj_val = (m - k) * pvals[idx]
        running = max(running, adj_val)
        adj[idx] = min(running, 1.0)
    return adj

def _as_scalar_p(p):
    if isinstance(p, (np.ndarray, pd.Series)):
        p = np.asarray(p).reshape(-1)
        p = p[0] if p.size else np.nan
    try:
        p = float(p)
    except Exception:
        p = np.nan
    if np.isnan(p):
        return p
    return float(np.clip(p, 1e-323, 1.0))

def wilcoxon_effect_size(x, y, p_two_sided):
    n = len(x)
    p = _as_scalar_p(p_two_sided)
    if n == 0 or np.isnan(p):
        return np.nan
    z_mag = norm.isf(p / 2.0)
    sign = np.sign(np.nanmedian(x - y))
    return float(sign * z_mag / np.sqrt(n))

def run_wilcoxon_table(df, metrics_present, label):
    out_rows = []
    if "Hybrid" not in df["Approach"].unique():
        return None
    hy = df[df["Approach"] == "Hybrid"].set_index("Seed")
    for other in sorted(a for a in df["Approach"].unique() if a != "Hybrid"):
        ot = df[df["Approach"] == other].set_index("Seed")
        common = hy.join(ot, how="inner", lsuffix="_Hybrid", rsuffix=f"_{other}")
        if common.empty:
            continue
        for m in metrics_present:
            x = common[f"{m}_Hybrid"].dropna()
            y = common[f"{m}_{other}"].dropna()
            align = x.index.intersection(y.index)
            if len(align) < 2:
                continue
            stat, p = wilcoxon(x.loc[align], y.loc[align])
            p = _as_scalar_p(p)
            r = wilcoxon_effect_size(x.loc[align].values, y.loc[align].values, p)
            out_rows.append({
                "Comparison": f"Hybrid vs {other}",
                "Metric": m,
                "n_paired_seeds": int(len(align)),
                "p_value": float(p),
                "effect_size_r": float(r)
            })
    if not out_rows:
        return None
    pv = pd.DataFrame(out_rows)

    # Holm adjust within each metric
    rows = []
    for metric, g in pv.groupby("Metric", dropna=False):
        g = g.copy()
        g["p_value_holm"] = holm_adjust(g["p_value"].values)
        rows.append(g)
    pv = pd.concat(rows, ignore_index=True)

    # Save per-label CSV in OUTPUT_DIR
    save_csv(pv.sort_values(["Metric", "Comparison"]), f"{safe_name(label)}_significance_pvalues.csv")
    return pv

def run_wilcoxon_vs_baseline(agg, control_base, metrics_present, label="approach_vs_baseline"):
    if control_base is None:
        print("[INFO] No Control_seeds.xlsx loaded; skipping baseline Wilcoxon.")
        return None

    keys = ["Seed"] + (["Scenario"] if ("Scenario" in agg.columns and "Scenario" in control_base.columns) else [])
    if "Scenario" not in control_base.columns and "Scenario" in agg.columns:
        keys = ["Seed"]

    out_rows = []
    for ap in sorted([a for a in agg["Approach"].unique() if a.lower() != "baseline"]):
        sub = agg[agg["Approach"] == ap][keys + metrics_present].copy()
        merged = sub.merge(control_base, on=keys, how="inner")
        if merged.empty:
            print(f"[WARN] No overlap for {ap} vs Baseline on keys {keys}")
            continue

        for m in metrics_present:
            base_col = f"{m}_Baseline"
            if base_col not in merged.columns:
                continue
            x = merged[m].astype(float)
            y = merged[base_col].astype(float)
            mask = x.notna() & y.notna()
            x, y = x[mask], y[mask]
            if len(x) < 2:
                continue
            stat, p = wilcoxon(x, y)
            p = _as_scalar_p(p)
            r = wilcoxon_effect_size(x.values, y.values, p)
            out_rows.append({
                "Comparison": f"{ap} vs Baseline",
                "Metric": m,
                "n_paired_seeds": int(len(x)),
                "p_value": float(p),
                "effect_size_r": float(r),
            })

    if not out_rows:
        return None

    pv = pd.DataFrame(out_rows)
    rows = []
    for metric, g in pv.groupby("Metric", dropna=False):
        g = g.copy()
        g["p_value_holm"] = holm_adjust(g["p_value"].values)
        rows.append(g)
    pv = pd.concat(rows, ignore_index=True)

    save_csv(pv.sort_values(["Metric", "Comparison"]), f"{safe_name(label)}_significance_pvalues.csv")

    # Console preview
    try:
        pivot = pv.pivot(index="Comparison", columns="Metric", values="p_value_holm")
        print("\n=== Wilcoxon (vs Baseline, paired by Seed; Holm-adjusted) ===")
        print(pivot.applymap(lambda v: f"{v:.4g}"))
    except Exception:
        pass

    return pv

# -----------------------------
# Main
# -----------------------------
def main():
    print(f"[INFO] BASE_DIR: {BASE_DIR}")
    print(f"[INFO] OUTPUT_DIR: {OUTPUT_DIR}")

    files = find_per_seed_excels()
    if not files and not os.path.exists(CONTROL_BASELINE_FILE):
        raise SystemExit("No per-seed Excel files like 'Hybrid_42.xlsx' and no 'Control_seeds.xlsx' baseline found.")

    # Aggregate approach files
    rows = []
    for path in files:
        one = aggregate_file(path)
        if one is not None:
            rows.append(one)
    if not rows:
        if os.path.exists(CONTROL_BASELINE_FILE):
            print("[INFO] Only baseline file detected; no approach files to summarize.")
            return
        raise SystemExit("No usable metric rows found. Check your files/columns.")

    agg = pd.concat(rows, ignore_index=True)

    # Overall summary (mean ± SD per approach)
    metrics_present = [m for m in METRICS if m in agg.columns]
    metrics_present = list(dict.fromkeys(metrics_present))
    overall_summary = (agg.groupby("Approach")[metrics_present]
                         .agg(["mean", "std"])
                         .reset_index())
    overall_summary.columns = ["Approach"] + [f"{m}_{s}" for m, s in overall_summary.columns.tolist()[1:]]
    print("\n=== Mean ± SD per Approach (overall) ===")
    print(overall_summary.round(4))
    save_csv(overall_summary, "approach_summary_mean_sd.csv")

    # Relative-to-baseline (%) using Control_seeds.xlsx if present
    rel_outputs = []
    control_base = load_control_baseline()
    if control_base is not None:
        keys = ["Seed"] + (["Scenario"] if ("Scenario" in agg.columns and "Scenario" in control_base.columns) else [])
        if "Scenario" not in control_base.columns and "Scenario" in agg.columns:
            keys = ["Seed"]

        for ap in [a for a in agg["Approach"].unique() if a.lower() != "baseline"]:
            sub = agg[agg["Approach"] == ap][keys + metrics_present].copy()
            merged = sub.merge(control_base, on=keys, how="inner")
            if merged.empty:
                print(f"[WARN] No seed overlap between {ap} and Control_seeds.xlsx for keys {keys}")
                continue
            for m in metrics_present:
                base_col = f"{m}_Baseline"
                if base_col in merged.columns:
                    merged[f"{m}_rel%"] = 100.0 * merged[m] / merged[base_col]
            merged["Approach"] = ap
            rel_outputs.append(
                merged[keys + ["Approach"] + [f"{m}_rel%" for m in metrics_present if f"{m}_Baseline" in merged.columns]]
            )

        if rel_outputs:
            rel_all = pd.concat(rel_outputs, ignore_index=True)
            rel_summary = (rel_all.groupby("Approach")[[c for c in rel_all.columns if c.endswith("_rel%")]]
                                   .agg(["mean", "std"])
                                   .reset_index())
            rel_summary.columns = ["Approach"] + [f"{m}_{s}" for m, s in rel_summary.columns.tolist()[1:]]
            save_csv(rel_summary, "approach_summary_mean_sd_relative.csv")
            _ = run_wilcoxon_vs_baseline(agg, control_base, metrics_present, label="approach_vs_baseline")
    else:
        if "Baseline" in agg["Approach"].unique():
            keys = ["Seed"] + (["Scenario"] if "Scenario" in agg.columns else [])
            base = agg[agg["Approach"] == "Baseline"][keys + metrics_present].rename(
                columns={m: f"{m}_Baseline" for m in metrics_present}
            )
            for ap in [a for a in agg["Approach"].unique() if a != "Baseline"]:
                sub = agg[agg["Approach"] == ap][keys + metrics_present].copy()
                merged = sub.merge(base, on=keys, how="inner")
                if merged.empty:
                    continue
                for m in metrics_present:
                    merged[f"{m}_rel%"] = 100.0 * merged[m] / merged[f"{m}_Baseline"]
                merged["Approach"] = ap
                rel_outputs.append(merged[keys + ["Approach"] + [f"{m}_rel%" for m in metrics_present]])

            if rel_outputs:
                rel_all = pd.concat(rel_outputs, ignore_index=True)
                rel_summary = (rel_all.groupby("Approach")[[f"{m}_rel%" for m in metrics_present]]
                                       .agg(["mean", "std"])
                                       .reset_index())
                rel_summary.columns = ["Approach"] + [f"{m}_{s}" for m, s in rel_summary.columns.tolist()[1:]]
                save_csv(rel_summary, "approach_summary_mean_sd_relative.csv")

    # Wilcoxon tests: Hybrid vs others (paired by Seed) — overall
    overall_pv = run_wilcoxon_table(agg, metrics_present, "approach")
    if overall_pv is not None:
        print("\n=== Wilcoxon (overall, paired by Seed; Holm-adjusted) ===")
        pivot = overall_pv.pivot(index="Comparison", columns="Metric", values="p_value_holm")
        print(pivot.applymap(lambda v: f"{v:.4g}"))
        save_csv(overall_pv, "approach_significance_pvalues.csv")
    else:
        print("\n[INFO] No significance results produced.")

    # Per-scenario summaries & tests (if Scenario exists)
    if "Scenario" in agg.columns:
        per_sc_summ = (agg.groupby(["Scenario", "Approach"])[metrics_present]
                         .agg(["mean", "std"])
                         .reset_index())
        per_sc_summ.columns = ["Scenario", "Approach"] + [f"{m}_{s}" for m, s in per_sc_summ.columns.tolist()[2:]]
        save_csv(per_sc_summ, "per_scenario_summary_mean_sd.csv")

        per_sc_pvals = []
        for sc, df_sc in agg.groupby("Scenario"):
            label = f"per_scenario_{safe_name(sc)}"
            pv = run_wilcoxon_table(df_sc.copy(), metrics_present, label)
            if pv is not None:
                pv["Scenario"] = sc
                per_sc_pvals.append(pv)
        if per_sc_pvals:
            all_sc = pd.concat(per_sc_pvals, ignore_index=True)
            save_csv(all_sc, "per_scenario_significance_pvalues.csv")

    # Footer: list outputs found
    print("\nSaved files in:", OUTPUT_DIR)
    for fn in sorted(os.listdir(OUTPUT_DIR)):
        if fn.endswith(".csv"):
            print(" -", fn)

if __name__ == "__main__":
    main()
