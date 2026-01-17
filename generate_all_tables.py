# generate_tables.py
import os, re, glob
import numpy as np
import pandas as pd

# ============ CONFIG ============
INPUT_DIR = "Results"
BASELINE_FILE = os.path.join(INPUT_DIR, "Control_seeds.xlsx")

APPROACH_FILES = {
    "Dynamic Available-Case":    os.path.join(INPUT_DIR, "Dynamic_*.xlsx"),
    "Exhaustive Available-Case": os.path.join(INPUT_DIR, "Exhaustive_*.xlsx"),
    "Imputation-Based":          os.path.join(INPUT_DIR, "Imputation_*.xlsx"),
    "Hybrid Approach":           os.path.join(INPUT_DIR, "Hybrid_*.xlsx"),
    "Hybrid Approach_Avg": os.path.join(INPUT_DIR, "HybridKNN_*.xlsx"),
}

SCENARIOS = [
    "Same Pattern",
    "Light Generalization",
    "High Generalization",
    "Missing Omic",
    "Rich/Sparse (Train on Sparse)",
]

OUT_FILE = os.path.join(INPUT_DIR, "ALL_SCENARIOS_Summary_mean_sd.xlsx")

# ---- Helpers ----
def _canonize(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[\s/]+", " ", s)
    return s.lower()

SCENARIO_ALIASES = {
    _canonize("Same Pattern"): "Same Pattern",
    _canonize("Light Generalization"): "Light Generalization",
    _canonize("High Generalization"): "High Generalization",
    _canonize("Missing Omic"): "Missing Omic",
    _canonize("Sparse Train / Rich Test"): "Rich/Sparse (Train on Sparse)",
    _canonize("Sparse Train/Rich Test"): "Rich/Sparse (Train on Sparse)",
    _canonize("Rich/Sparse"): "Rich/Sparse (Train on Sparse)",
    _canonize("Rich / Sparse (Train on Sparse)"): "Rich/Sparse (Train on Sparse)",
    _canonize("Train on Sparse"): "Rich/Sparse (Train on Sparse)",
}

def normalize_scenario_label(raw) -> str:
    key = _canonize(raw)
    return SCENARIO_ALIASES.get(key, raw)

def extract_seed_from_filename(path: str) -> int:
    m = re.findall(r"(\d+)(?=\.xlsx$)", os.path.basename(path))
    return int(m[-1]) if m else -1

def safe_div(a, b):
    return np.nan if b in (None, 0) or pd.isna(b) else a / b

def balanced_accuracy_from_counts(tn, fp, fn, tp):
    sen = safe_div(tp, tp + fn)
    spe = safe_div(tn, tn + fp)
    return np.nan if pd.isna(sen) or pd.isna(spe) else 0.5 * (sen + spe)

def mean_sd_str(mean_val, sd_val, decimals=2, suffix=""):
    if pd.isna(mean_val): return ""
    if pd.isna(sd_val) or float(sd_val) == 0.0:
        return f"{mean_val:.{decimals}f}{suffix}"
    return f"{mean_val:.{decimals}f} ± {sd_val:.{decimals}f}{suffix}"

def ensure_columns(df, cols, fname=""):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {fname or 'a file'}")

def clean_sheet_name(name):
    bad = '[]:*?/\\'
    for ch in bad:
        name = name.replace(ch, '-')
    return name[:31]

def sanitize_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().replace({np.nan: ""})
    for c in out.columns:
        out[c] = out[c].astype(str)
    return out

def flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = []
    for col in df.columns.values:
        if isinstance(col, tuple):
            name = "_".join([c for c in col if c])
        else:
            name = str(col)
        if name.endswith("_"):
            name = name[:-1]
        new_cols.append(name)
    df.columns = new_cols
    return df

def load_baseline_means(baseline_path: str):
    base = pd.read_excel(baseline_path)
    ensure_columns(base, ["Seed","Accuracy","Precision","Recall","F1","TN","FP","FN","TP"], "Control_seeds.xlsx")
    base["BalancedAcc"] = base.apply(
        lambda r: balanced_accuracy_from_counts(r["TN"], r["FP"], r["FN"], r["TP"]), axis=1)
    return {
        "acc": float(base["Accuracy"].mean()),
        "f1":  float(base["F1"].mean()),
        "ba":  float(base["BalancedAcc"].mean()),
    }

# ============ CORE ============
def one_scenario_table(canonical_scenario_name: str, baseline_mean):
    """
    Seed+experiment aligned pipeline:
      1) Read all approach files, normalize scenario labels.
      2) Keep only the requested scenario's rows.
      3) ALIGN: keep only seeds present in ALL approaches.
      4) ALIGN per-seed: keep only experiment IDs common to ALL approaches for that seed.
      5) Per (Approach,Seed): average across aligned configs to get ABS metrics & Times.
      6) Aggregate across seeds (mean±SD).
      7) Compute REL metrics from ABS means using baseline MEAN (fixed denominator).
    """
    row_list = []  # we keep raw rows (with Experiment) to align later

    # --- Collect rows per file
    for approach, pattern in APPROACH_FILES.items():
        files = sorted(glob.glob(pattern))
        if not files:
            print(f"[WARN] No files matched pattern: {pattern}")
            continue

        for f in files:
            df = pd.read_excel(f)
            seed = df["Seed"].iloc[0] if "Seed" in df.columns else extract_seed_from_filename(f)
            ensure_columns(df, ["Scenario","Experiment","Accuracy","Precision","Recall","F1",
                                "TN","FP","FN","TP","TrainTime","TestTime"], f)

            df = df.copy()
            df["Scenario"] = df["Scenario"].apply(normalize_scenario_label)

            # exact match first, then fuzzy fallback
            use = df[df["Scenario"] == canonical_scenario_name].copy()
            if use.empty:
                canon_target = _canonize(canonical_scenario_name)
                mask = df["Scenario"].astype(str).apply(lambda s: _canonize(s).find(canon_target) != -1)
                use = df[mask].copy()
            if use.empty:
                continue

            # compute per-row BA & TotalTime
            use["BalancedAcc"] = use.apply(
                lambda r: balanced_accuracy_from_counts(r["TN"], r["FP"], r["FN"], r["TP"]), axis=1)
            use["TotalTime"] = use["TrainTime"] + use["TestTime"]

            # tag approach & seed, keep Experiments for later alignment
            use["Approach"] = approach
            use["Seed"] = seed
            row_list.append(use[["Approach","Seed","Experiment","Accuracy","F1","BalancedAcc",
                                 "TrainTime","TestTime","TotalTime"]])

    if not row_list:
        print(f"[NOTE] No usable rows found for scenario '{canonical_scenario_name}'.")
        return pd.DataFrame()

    df_all = pd.concat(row_list, ignore_index=True)

    # --- ALIGN: seeds present in ALL approaches
    seeds_by_app = df_all.groupby("Approach")["Seed"].unique().to_dict()
    common_seeds = set.intersection(*map(set, seeds_by_app.values()))
    if not common_seeds:
        print(f"[NOTE] No common seeds across approaches for '{canonical_scenario_name}'.")
        return pd.DataFrame()
    df_all = df_all[df_all["Seed"].isin(common_seeds)].copy()

    # --- ALIGN per-seed: experiments present in ALL approaches for that seed
    aligned_parts = []
    for seed in sorted(common_seeds):
        part = df_all[df_all["Seed"] == seed].copy()
        exps_by_app = part.groupby("Approach")["Experiment"].unique().to_dict()
        common_exps = set.intersection(*map(set, exps_by_app.values()))
        if not common_exps:
            continue
        aligned_parts.append(part[part["Experiment"].isin(common_exps)])
    if not aligned_parts:
        print(f"[NOTE] No aligned experiments after per-seed filtering for '{canonical_scenario_name}'.")
        return pd.DataFrame()

    df_aligned = pd.concat(aligned_parts, ignore_index=True)

    # --- Per (Approach,Seed), average across aligned configs (absolute + time)
    abs_df = (df_aligned.groupby(["Approach","Seed"], as_index=False)
              .agg({"Accuracy":"mean","F1":"mean","BalancedAcc":"mean"}))
    time_df = (df_aligned.groupby(["Approach","Seed"], as_index=False)
               .agg({"TrainTime":"mean","TestTime":"mean","TotalTime":"mean"}))

    # --- Aggregate across seeds (mean±SD)
    def agg_mean_sd(df, cols):
        return df.groupby("Approach", as_index=False).agg({c:["mean","std"] for c in cols})

    abs_agg  = flatten_cols(agg_mean_sd(abs_df,  ["Accuracy","F1","BalancedAcc"]))
    time_agg = flatten_cols(agg_mean_sd(time_df, ["TrainTime","TestTime","TotalTime"]))

    # --- Compute RELATIVE metrics from ABS means vs baseline MEAN
    denom_acc = baseline_mean["acc"]
    denom_f1  = baseline_mean["f1"]
    denom_ba  = baseline_mean["ba"]

    abs_agg.rename(columns={
        "Accuracy_mean":"AbsAccuracy_mean", "Accuracy_std":"AbsAccuracy_std",
        "F1_mean":"AbsF1_mean", "F1_std":"AbsF1_std",
        "BalancedAcc_mean":"AbsBalancedAcc_mean", "BalancedAcc_std":"AbsBalancedAcc_std",
    }, inplace=True)

    abs_agg["RelAccuracy_mean"]     = abs_agg["AbsAccuracy_mean"]    / denom_acc * 100.0
    abs_agg["RelAccuracy_std"]      = abs_agg["AbsAccuracy_std"]     / denom_acc * 100.0
    abs_agg["RelF1_mean"]           = abs_agg["AbsF1_mean"]          / denom_f1  * 100.0
    abs_agg["RelF1_std"]            = abs_agg["AbsF1_std"]           / denom_f1  * 100.0
    abs_agg["RelBalancedAcc_mean"]  = abs_agg["AbsBalancedAcc_mean"] / denom_ba   * 100.0
    abs_agg["RelBalancedAcc_std"]   = abs_agg["AbsBalancedAcc_std"]  / denom_ba   * 100.0

    # --- Merge absolute(+relative) with time
    merged = abs_agg.merge(time_agg, on="Approach", how="outer")

    # --- Pretty table
    out = pd.DataFrame({
        "Approach": merged["Approach"],
        # Absolute
        "Accuracy":          [mean_sd_str(m, s) for m,s in zip(merged["AbsAccuracy_mean"],    merged["AbsAccuracy_std"])],
        "F1 Score":          [mean_sd_str(m, s) for m,s in zip(merged["AbsF1_mean"],          merged["AbsF1_std"])],
        "Balanced Accuracy": [mean_sd_str(m, s) for m,s in zip(merged["AbsBalancedAcc_mean"], merged["AbsBalancedAcc_std"])],
        # Relative to baseline mean (%)
        "Accuracy (% of Baseline Mean)":      [mean_sd_str(m, s, 2, "%") for m,s in zip(merged["RelAccuracy_mean"],    merged["RelAccuracy_std"])],
        "F1 Score (% of Baseline Mean)":      [mean_sd_str(m, s, 2, "%") for m,s in zip(merged["RelF1_mean"],          merged["RelF1_std"])],
        "Balanced Acc. (% of Baseline Mean)": [mean_sd_str(m, s, 2, "%") for m,s in zip(merged["RelBalancedAcc_mean"], merged["RelBalancedAcc_std"])],
        # Times
        "Avg Train Time (seconds)": [mean_sd_str(m, s) for m,s in zip(merged["TrainTime_mean"], merged["TrainTime_std"])],
        "Avg Test Time (seconds)":  [mean_sd_str(m, s) for m,s in zip(merged["TestTime_mean"],  merged["TestTime_std"])],
        "Avg Total Time (seconds)": [mean_sd_str(m, s) for m,s in zip(merged["TotalTime_mean"], merged["TotalTime_std"])],
    })

    # Order rows
    order = ["Dynamic Available-Case","Exhaustive Available-Case","Imputation-Based","Hybrid Approach"]
    out["__order__"] = out["Approach"].apply(lambda a: order.index(a) if a in order else 999)
    out = out.sort_values("__order__").drop(columns="__order__").reset_index(drop=True)

    # ---- PRINT seed count used for this scenario
    print(f"✓ Scenario '{canonical_scenario_name}': used {len(common_seeds)} common seeds.")

    return out

# ---------- NEW: Overall table across scenarios (equal-weight across scenarios) ----------
def overall_all_scenarios_table(baseline_mean):
    """
    Builds an 'Overall (Across Scenarios)' table with the SAME columns as per-scenario tables.
    Method:
      * For each scenario:
          - Run the same alignment logic as one_scenario_table to get per (Approach,Seed) ABS means.
          - Aggregate across seeds to get per-scenario approach ABS MEANS (no SD carried forward).
      * Average those per-scenario MEANS across scenarios (equal weight per scenario).
      * Compute SD across scenarios (variability between scenarios).
      * Compute REL from the overall ABS means using the baseline mean denominators (fixed).
      * Times are averaged across scenarios; SD across scenarios reported similarly.
    Also prints the number of unique seeds observed across all scenarios (union).
    """
    # Collect per-scenario approach means (ABS + Times) and track seeds seen
    scenario_means = []   # list of DataFrames with columns: Approach, AbsAccuracy_mean, AbsF1_mean, AbsBalancedAcc_mean, TrainTime_mean, TestTime_mean, TotalTime_mean
    all_seeds_union = set()
    used_scenarios = []

    for sc in SCENARIOS:
        # re-run the alignment pipeline but stop at per-scenario approach means
        row_list = []
        for approach, pattern in APPROACH_FILES.items():
            files = sorted(glob.glob(pattern))
            if not files:
                continue
            for f in files:
                df = pd.read_excel(f)
                seed = df["Seed"].iloc[0] if "Seed" in df.columns else extract_seed_from_filename(f)
                ensure_columns(df, ["Scenario","Experiment","Accuracy","Precision","Recall","F1",
                                    "TN","FP","FN","TP","TrainTime","TestTime"], f)
                df = df.copy()
                df["Scenario"] = df["Scenario"].apply(normalize_scenario_label)
                use = df[df["Scenario"] == sc].copy()
                if use.empty:
                    canon_target = _canonize(sc)
                    mask = df["Scenario"].astype(str).apply(lambda s: _canonize(s).find(canon_target) != -1)
                    use = df[mask].copy()
                if use.empty:
                    continue
                use["BalancedAcc"] = use.apply(
                    lambda r: balanced_accuracy_from_counts(r["TN"], r["FP"], r["FN"], r["TP"]), axis=1)
                use["TotalTime"] = use["TrainTime"] + use["TestTime"]
                use["Approach"] = approach
                use["Seed"] = seed
                row_list.append(use[["Approach","Seed","Experiment","Accuracy","F1","BalancedAcc",
                                     "TrainTime","TestTime","TotalTime"]])

        if not row_list:
            continue

        df_all = pd.concat(row_list, ignore_index=True)

        # align seeds across approaches
        seeds_by_app = df_all.groupby("Approach")["Seed"].unique().to_dict()
        common_seeds = set.intersection(*map(set, seeds_by_app.values()))
        if not common_seeds:
            continue
        df_all = df_all[df_all["Seed"].isin(common_seeds)].copy()

        # align experiments per seed
        aligned_parts = []
        for seed in sorted(common_seeds):
            part = df_all[df_all["Seed"] == seed].copy()
            exps_by_app = part.groupby("Approach")["Experiment"].unique().to_dict()
            common_exps = set.intersection(*map(set, exps_by_app.values()))
            if not common_exps:
                continue
            aligned_parts.append(part[part["Experiment"].isin(common_exps)])
        if not aligned_parts:
            continue

        df_aligned = pd.concat(aligned_parts, ignore_index=True)

        # per (Approach,Seed) ABS means
        abs_df  = (df_aligned.groupby(["Approach","Seed"], as_index=False)
                   .agg({"Accuracy":"mean","F1":"mean","BalancedAcc":"mean"}))
        time_df = (df_aligned.groupby(["Approach","Seed"], as_index=False)
                   .agg({"TrainTime":"mean","TestTime":"mean","TotalTime":"mean"}))
        # per-scenario approach MEANS across seeds
        abs_means  = abs_df.groupby("Approach", as_index=False).agg({"Accuracy":"mean","F1":"mean","BalancedAcc":"mean"})
        time_means = time_df.groupby("Approach", as_index=False).agg({"TrainTime":"mean","TestTime":"mean","TotalTime":"mean"})
        scen_mean  = abs_means.merge(time_means, on="Approach", how="outer")
        scen_mean["__scenario__"] = sc
        scenario_means.append(scen_mean)

        # track seeds used here
        all_seeds_union |= set(abs_df["Seed"].unique())

    if not scenario_means:
        print("[NOTE] Overall table: no scenarios produced aligned data.")
        return pd.DataFrame()

    # stack per-scenario approach MEANS
    stacked = pd.concat(scenario_means, ignore_index=True)

    # overall = average across scenarios (equal weight per scenario)
    def agg_over_scenarios(df, cols):
        # compute mean and std ACROSS SCENARIOS for each approach
        agg = df.groupby("Approach", as_index=False).agg({c:["mean","std"] for c in cols})
        return flatten_cols(agg)

    overall_abs  = agg_over_scenarios(stacked, ["Accuracy","F1","BalancedAcc"])
    overall_time = agg_over_scenarios(stacked, ["TrainTime","TestTime","TotalTime"])

    # compute relative from overall absolute means (fixed denominator)
    denom_acc = baseline_mean["acc"]
    denom_f1  = baseline_mean["f1"]
    denom_ba  = baseline_mean["ba"]

    overall_abs.rename(columns={
        "Accuracy_mean":"AbsAccuracy_mean", "Accuracy_std":"AbsAccuracy_std",
        "F1_mean":"AbsF1_mean", "F1_std":"AbsF1_std",
        "BalancedAcc_mean":"AbsBalancedAcc_mean", "BalancedAcc_std":"AbsBalancedAcc_std",
    }, inplace=True)

    overall_abs["RelAccuracy_mean"]     = overall_abs["AbsAccuracy_mean"]    / denom_acc * 100.0
    overall_abs["RelAccuracy_std"]      = overall_abs["AbsAccuracy_std"]     / denom_acc * 100.0
    overall_abs["RelF1_mean"]           = overall_abs["AbsF1_mean"]          / denom_f1  * 100.0
    overall_abs["RelF1_std"]            = overall_abs["AbsF1_std"]           / denom_f1  * 100.0
    overall_abs["RelBalancedAcc_mean"]  = overall_abs["AbsBalancedAcc_mean"] / denom_ba   * 100.0
    overall_abs["RelBalancedAcc_std"]   = overall_abs["AbsBalancedAcc_std"]  / denom_ba   * 100.0

    merged = overall_abs.merge(overall_time, on="Approach", how="outer")

    out = pd.DataFrame({
        "Approach": merged["Approach"],
        # Absolute
        "Accuracy":          [mean_sd_str(m, s) for m,s in zip(merged["AbsAccuracy_mean"],    merged["AbsAccuracy_std"])],
        "F1 Score":          [mean_sd_str(m, s) for m,s in zip(merged["AbsF1_mean"],          merged["AbsF1_std"])],
        "Balanced Accuracy": [mean_sd_str(m, s) for m,s in zip(merged["AbsBalancedAcc_mean"], merged["AbsBalancedAcc_std"])],
        # Relative to baseline mean (%)
        "Accuracy (% of Baseline Mean)":      [mean_sd_str(m, s, 2, "%") for m,s in zip(merged["RelAccuracy_mean"],    merged["RelAccuracy_std"])],
        "F1 Score (% of Baseline Mean)":      [mean_sd_str(m, s, 2, "%") for m,s in zip(merged["RelF1_mean"],          merged["RelF1_std"])],
        "Balanced Acc. (% of Baseline Mean)": [mean_sd_str(m, s, 2, "%") for m,s in zip(merged["RelBalancedAcc_mean"], merged["RelBalancedAcc_std"])],
        # Times
        "Avg Train Time (seconds)": [mean_sd_str(m, s) for m,s in zip(merged["TrainTime_mean"], merged["TrainTime_std"])],
        "Avg Test Time (seconds)":  [mean_sd_str(m, s) for m,s in zip(merged["TestTime_mean"],  merged["TestTime_std"])],
        "Avg Total Time (seconds)": [mean_sd_str(m, s) for m,s in zip(merged["TotalTime_mean"], merged["TotalTime_std"])],
    })

    order = ["Dynamic Available-Case","Exhaustive Available-Case","Imputation-Based","Hybrid Approach"]
    out["__order__"] = out["Approach"].apply(lambda a: order.index(a) if a in order else 999)
    out = out.sort_values("__order__").drop(columns="__order__").reset_index(drop=True)

    # Print seed count info for overall
    print(f"✓ Overall table (all scenarios): used {len(all_seeds_union)} unique seeds across scenarios.")

    return out

# ============ RUN ============
baseline_mean = load_baseline_means(BASELINE_FILE)

with pd.ExcelWriter(OUT_FILE, engine="openpyxl", mode="w") as writer:
    pd.DataFrame({"Info":[
        "Scenario-wise mean±SD tables.",
        "Per seed: ALIGN experiments across approaches, then average across the 3 configs (absolute metrics).",
        "Relative metrics computed from absolute means vs the mean baseline across seeds (fixed denominator).",
        "Dynamic & Exhaustive metrics are guaranteed identical (only times may differ).",
        "The 'Overall (Across Scenarios)' sheet averages per-scenario approach means across scenarios (equal weight)."
    ]}).to_excel(writer, sheet_name="README", index=False)

    # Per-scenario sheets
    for sc in SCENARIOS:
        print(f"\n===== Building table for scenario: {sc} =====")
        tbl = one_scenario_table(sc, baseline_mean)
        if tbl.empty:
            print(f"[NOTE] No data for '{sc}'. Skipping.")
            continue
        sanitize_for_excel(tbl).to_excel(writer, sheet_name=clean_sheet_name(sc), index=False)

    # Overall sheet
    print(f"\n===== Building overall (across scenarios) table =====")
    overall_tbl = overall_all_scenarios_table(baseline_mean)
    if not overall_tbl.empty:
        sanitize_for_excel(overall_tbl).to_excel(writer, sheet_name="Overall (Across Scenarios)", index=False)

print(f"\n✔ Done! Tables written to: {OUT_FILE}\n")
