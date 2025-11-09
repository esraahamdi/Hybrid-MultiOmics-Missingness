

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def apply_missing_patterns(df_subset, patterns, percentages, source_ranges):
    df_curated = df_subset.copy()
    n_rows = df_curated.shape[0]
    available_indices = set(range(n_rows))
    
    for pattern, pct in zip(patterns, percentages):
        n_sample = int(pct * n_rows)
        selected_rows = np.random.choice(list(available_indices), size=n_sample, replace=False)
        available_indices -= set(selected_rows)

        for i, bit in enumerate(pattern):
            if bit == "0":
                start, end = source_ranges[i]
                df_curated.iloc[selected_rows, start:end] = np.nan
    return df_curated
df = pd.read_csv('Data/data.csv')
prefixes = ['cn', 'mu', 'rs', 'pp']

# Count headers that start with each prefix
counts = {prefix: sum(col.startswith(prefix) for col in df.columns) for prefix in prefixes}

print(counts)

trial = 16 #file number 
# Step 1: Stratified split (5% test set)
train_df, test_df = train_test_split(
    df, 
    test_size=0.05, 
    stratify=df['vital.status'], 
    random_state=42
)

# Define omic column ranges
rs_range = (0, 604)
cn_range = (604, 1464)
mu_range = (1464, 1713)
pp_range = (1713, 1936)
source_ranges = [rs_range, cn_range, mu_range, pp_range]

train_patterns = ["0001", "0100", "1000", "0110"] #1for present omic, 0 for missing omic
train_percentages = [0.1, 0.1, 0.10, 0.15] 

test_patterns = [ "1011", "1110","0111"] 
test_percentages = [0.15, 0.15,0.15]

# Step 2: Apply missingness directly without balancing
train_curated = apply_missing_patterns(train_df, train_patterns, train_percentages, source_ranges)
test_curated = apply_missing_patterns(test_df, test_patterns, test_percentages, source_ranges)

# Step 3: Control datasets (no missingness, no balancing)
train_control = train_df.copy()
test_control = test_df.copy()

# Step 4: Save outputs
train_curated.to_excel(f"Data/train_curated_{trial}.xlsx", index=False)
test_curated.to_excel(f"Data/test_curated_{trial}.xlsx", index=False)

train_control.to_excel(f"Data/train_control_{trial}.xlsx", index=False) #all controls are the same regardless of trial number. 
test_control.to_excel(f"Data/test_control_{trial}.xlsx", index=False)
