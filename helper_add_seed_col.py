import os, re, glob
import numpy as np
import pandas as pd

INPUT_DIR = "Results"
PATTERNS = ["Dynamic_*.xlsx", "Exhaustive_*.xlsx", "Imputation_*.xlsx", "Hybrid_*.xlsx"]

def extract_seed_from_filename(path: str):
    m = re.findall(r"(\d+)(?=\.xlsx$)", os.path.basename(path))
    return int(m[-1]) if m else np.nan

def main():
    changed, skipped = 0, 0
    for pat in PATTERNS:
        for path in sorted(glob.glob(os.path.join(INPUT_DIR, pat))):
            try:
                df = pd.read_excel(path)
            except Exception as e:
                print(f"[READ-ERR] {os.path.basename(path)}: {e}")
                continue

            seed_file = extract_seed_from_filename(path)

            # If Seed exists and is usable, leave as-is
            if "Seed" in df.columns and pd.to_numeric(df["Seed"], errors="coerce").notna().all():
                skipped += 1
                continue

            # Otherwise create/overwrite Seed from filename and validate rows are consistent
            df["Seed"] = seed_file
            if pd.isna(seed_file):
                print(f"[WARN] Could not parse seed from filename for {os.path.basename(path)}; left as NaN")

            # Write back next to original (safe, in-place overwrite is fine too)
            tmp = path.replace(".xlsx", ".tmp.seedfix.xlsx")
            df.to_excel(tmp, index=False)
            os.replace(tmp, path)
            changed += 1
            print(f"[FIXED] {os.path.basename(path)} → Seed={seed_file}")

    print(f"\n✔ Done. Fixed: {changed} file(s). Unchanged (already OK): {skipped} file(s).")

if __name__ == "__main__":
    main()
