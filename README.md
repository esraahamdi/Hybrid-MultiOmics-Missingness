#  Hybrid Approach for Handling Block-Wise Missingness in Multi-Omics Data

This repository contains the full experimental code and analysis pipeline for the paper:

> **Profile-Guided Hybrid Approach for Handling Block-Wise Missing Data in Multi-Omics Studies**

It includes all scripts used to simulate missingness scenarios, train models across multiple approaches, and perform statistical comparisons across experimental runs.

---

## 📂 Project Structure

| File / Folder | Description |
|----------------|-------------|
| `Results/` | Folder containing per-seed Excel result files (e.g., `Hybrid_42.xlsx`, `Imputation_42.xlsx`, etc.). |
| `Statistics_Results/` | Folder where generated CSV summary and statistical test outputs are saved. |
| `statistics.py` | Main analysis script that aggregates per-seed results, computes averages, relative performance, and Wilcoxon signed-rank tests. |
| `Hybrid.py`, `Imputation.py`, `Dynamic.py`, `Exhaustive.py`, `Control.py` | Training pipelines for each approach. |
| `helper_add_seed_col.py` | Adds seed identifiers to result files if missing. |
| `generate_all_tables.py` | Generates formatted summary tables for reporting. |
| `create_missingness_patterns.py` | Defines and applies the missingness scenarios used for evaluation. |
| `requirements.txt` / `environment.yml` | Dependency files for reproducibility. |
| `Data/` | Source and simulated datasets used for the experiments. |

---

## 🚀 Workflow Overview

The full experimental workflow follows these steps:

1. **Simulate Missingness Patterns**  
   Run the script to generate datasets representing different missingness configurations:  
   ```bash
   python create_missingness_patterns.py
   ```  
   - Output files are automatically placed under `Results/`.  
   - The repository already includes these simulated files — rerunning is optional.

2. **Train and Evaluate Each Approach**  
   Each approach can be executed independently to generate per-seed results:
   ```bash
   python Dynamic.py
   python Exhaustive.py
   python Imputation.py
   python Hybrid.py
   ```  
   - The existing `Results/` folder already includes all produced Excel result files, so rerunning is optional.

3. **Run Statistical Analysis**  
   Once the results exist (either preloaded or newly generated), aggregate and analyze them:
   ```bash
   python statistics.py
   ```  
   This creates summary and significance test files inside:
   ```
   Statistics_Results/
   ```

4. **(Optional) Regenerate Summary Tables**  
   To produce the formatted final tables used in the paper:
   ```bash
   python generate_all_tables.py
   ```

---

## ⚙️ Environment Setup

You can recreate the analysis environment using Conda:

```bash
conda env create -f environment.yml
conda activate hybridenv
```

Or, using pip:

```bash
pip install -r requirements.txt
```

---

## 🧠 Description

This project evaluates five strategies for handling block-wise missingness in multi-omics classification tasks:

- **Dynamic Available-Case**
- **Exhaustive Available-Case**
- **Imputation-Based**
- **Hybrid Approach (proposed)**
- **Complete-Data Baseline (Control)**

Five missingness scenarios are included:
1. Same-Pattern  
2. Light Generalization  
3. High Generalization  
4. Missing-Omic Simulation  
5. Sparse-to-Rich  

Each approach is evaluated over 15 random seeds using Accuracy, F1, and Balanced Accuracy, as well as runtime metrics (Train/Test/Total Time).  
Statistical significance is assessed using Wilcoxon signed-rank tests with Holm correction.

---

## 📦 Reproducibility Notes

- All generated data and result files are already included for transparency.  
- Every script can be re-run using the same filenames and folder structure to reproduce the study from scratch.  
- Outputs are deterministic per seed (default seeds are included in scripts).  
- Statistical results in `Statistics_Results/` exactly match those reported in the paper.

---
## 📜 License
MIT License