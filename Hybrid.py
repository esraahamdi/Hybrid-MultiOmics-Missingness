import os, glob, time, random, numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import resample
from sklearn.impute import KNNImputer
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K
from collections import Counter
import hashlib
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='tensorflow')

SEED = 42
os.environ["TF_DETERMINISTIC_OPS"] = "1"
tf.keras.utils.set_random_seed(SEED)

def set_all_seeds(seed: int =SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)

def focal_loss(gamma=2., alpha=0.25):
    def _loss(y_true, y_pred):
        eps = K.epsilon()
        y_pred = K.clip(y_pred, eps, 1. - eps)
        y_true = tf.cast(y_true, tf.float32)
        ce = -y_true * K.log(y_pred) - (1. - y_true) * K.log(1. - y_pred)
        weight = alpha * y_true * K.pow(1. - y_pred, gamma) + \
                 (1 - alpha) * (1. - y_true) * K.pow(y_pred, gamma)
        return K.mean(weight * ce)
    return _loss

def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")

def matching_profile(a: int, b: int) -> bool:
    return (a & b) == a

BLOCKS = {"rs": (0, 604), "cn": (604, 1464),
          "mu": (1464, 1713), "pp": (1713, 1936)}

def build_lstm(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(64, return_sequences=True),       Dropout(0.20),
        LSTM(32, return_sequences=True),       Dropout(0.20),
        LSTM(16),                              Dropout(0.20),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=Adam(1e-3),
                  loss=focal_loss(), metrics=["accuracy"])
    return model

def profile_vector(row) -> list[int]:
    return [1 if not row.iloc[s:e].isna().all() else 0 for s, e in BLOCKS.values()]

def decimal_from_bits(bits):
    return bits[0]*8 + bits[1]*4 + bits[2]*2 + bits[3]

def create_inmemory_subsets(df):
    n = len(df)
    avail = np.zeros((n, 4), dtype=int)
    arr   = df.to_numpy()
    for j,(s,e) in enumerate(BLOCKS.values()):
        avail[:, j] = ~np.isnan(arr[:, s:e]).all(axis=1)
    dec = avail.dot(np.array([8,4,2,1]))
    unique_dec = np.unique(dec)
    membership = [[d] for d in dec]
    for i, d in enumerate(dec):
        for u in unique_dec:
            if matching_profile(u, d) and u not in membership[i]:
                membership[i].append(u)
    # Build all required subsets as DataFrames in memory
    all_subsets = {}
    for u in unique_dec:
        rows = [df.iloc[i] for i in range(n) if u in membership[i]]
        sub_df = pd.DataFrame(rows)
        bits = list(map(int, bin(u)[2:].zfill(4)))
        drop_cols = []
        if bits[0]==0: drop_cols += list(range(*BLOCKS["rs"]))
        if bits[1]==0: drop_cols += list(range(*BLOCKS["cn"]))
        if bits[2]==0: drop_cols += list(range(*BLOCKS["mu"]))
        if bits[3]==0: drop_cols += list(range(*BLOCKS["pp"]))
        sub_df  = sub_df.drop(columns=sub_df.columns[drop_cols], errors="ignore")
        all_subsets[u] = sub_df
    return all_subsets

def run_experiment(exp_num, train_path, test_path, results, seed=SEED):
    set_all_seeds(seed)
    # ------------ TRAINING TIME -----------------
    train_start = time.time()
    train_df = pd.read_excel(train_path)
    all_subsets = create_inmemory_subsets(train_df)
    model_dict = {}
    for dec, df in all_subsets.items():
        set_all_seeds(seed)
        maj = df[df["vital.status"] == 0]
        mino = df[df["vital.status"] == 1]
        df_bal = pd.concat([maj, resample(mino, replace=True, n_samples=len(maj), random_state=seed)])
        df_bal = df_bal[df.columns]
        X = df_bal.drop(columns="vital.status"); y = df_bal["vital.status"]
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X).reshape(len(X),1,-1)
        Xtr,Xv,ytr,yv = train_test_split(X_scaled,y,test_size=.2, random_state=seed,stratify=y)
        m = build_lstm((1,Xtr.shape[2]))
        m.fit(tf.data.Dataset.from_tensor_slices((Xtr,ytr)).batch(16),
              validation_data=tf.data.Dataset.from_tensor_slices((Xv,yv)).batch(16),
              epochs=100, verbose=0)
        model_dict[dec] = (m, scaler, X.columns)
    train_time = time.time() - train_start

    # ------------ TEST TIME -----------------
    test_start = time.time()
    test_df = pd.read_excel(test_path)
    y_true, y_pred, direct_hit, repaired, skipped = [], [], 0, 0, 0
    for _, row in test_df.iterrows():
        bits = profile_vector(row); dec = decimal_from_bits(bits)
        if dec in model_dict:
            m, scaler, cols = model_dict[dec]
            row_df = pd.DataFrame([row.loc[cols]], columns=cols)
            x_scaled = scaler.transform(row_df).reshape(1,1,-1)
            y_pred.append(int(m.predict(x_scaled)[0][0] > 0.5))
            y_true.append(int(row["vital.status"]))
            continue
        compat = [(k, hamming_distance(dec,k)) for k in model_dict if matching_profile(dec, k)]
        if not compat:
            skipped += 1
            continue
        min_h = min(h for _,h in compat)
        best  = [k for k,h in compat if h==min_h]
        votes = []
        for k in best:
            m, scaler, cols = model_dict[k]
            fill_row = row.copy()
            sub_df = all_subsets[k]  # Use in-memory subset!
            feat   = sub_df[cols]
            sc     = MinMaxScaler().fit(feat)
            feat_s = pd.DataFrame(sc.transform(feat), columns=cols)
            known_mask = fill_row[cols].notna().values
            if not known_mask.any(): continue
            imputer  = KNNImputer(n_neighbors=10, weights="distance")
            feat_imp = pd.DataFrame(imputer.fit_transform(feat_s), columns=cols)
            row_scaled = sc.transform(pd.DataFrame([fill_row[cols]], columns=cols))[0]
            dists = euclidean_distances(
                        feat_imp.loc[:, known_mask].values,
                        row_scaled[known_mask].reshape(1,-1))
            closest_scaled  = feat_imp.iloc[np.argmin(dists)].values.reshape(1,-1)
            closest_unscaled = sc.inverse_transform(closest_scaled)[0]
            closest = pd.Series(closest_unscaled, index=cols)
            for blk_i,(s,e) in enumerate(BLOCKS.values()):
                if bits[blk_i]==0 and (k>>(3-blk_i))&1:
                    fill_row.iloc[s:e] = closest.iloc[
                        [c for c in range(len(cols))
                         if s<=test_df.columns.get_loc(cols[c])<e]]
            x = scaler.transform(fill_row[cols].fillna(0).to_frame().T).reshape(1,1,-1)
            votes.append(int(m.predict(x)[0][0] > 0.5))
        if votes:
            y_pred.append(Counter(votes).most_common(1)[0][0])
            y_true.append(int(row["vital.status"]))
        else:
            skipped += 1
    test_time = time.time() - test_start

    if y_true:
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score   (y_true, y_pred, zero_division=0)
        f1   = f1_score       (y_true, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        SCENARIO_MAP = {(1,2,3):"Same Pattern",(4,5,6):"Light Generalization",
                        (7,8,9):"High Generalization",(10,11,12):"Missing Omic",
                        (13,14,15):"Train on Sparse"}
        scenario = next((lbl for keys,lbl in SCENARIO_MAP.items() if exp_num in keys),"Unknown")
        results.append({
            "Scenario":scenario,"Experiment":exp_num,
            "Accuracy":round(acc,2),"Precision":round(prec,2),
            "Recall":round(rec,2),"F1":round(f1,2),
            "TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp),
            "TrainTime":round(train_time,2),"TestTime":round(test_time,2)
        })

if __name__ == "__main__":
    EXPERIMENTS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]  # set your experiment list here
    train_tpl = "Data/train_curated_{}.xlsx"
    test_tpl  = "Data/test_curated_{}.xlsx"
    results = []
    for eid in EXPERIMENTS:
        run_experiment(eid, train_tpl.format(eid), test_tpl.format(eid), results)
    cols = ["Scenario","Experiment","Accuracy","Precision","Recall","F1",
            "TN","FP","FN","TP","TrainTime","TestTime"]
    pd.DataFrame(results)[cols].to_excel(
    f"Hybrid_{SEED}.xlsx",
    index=False)
    print(f"\nSaved ➜ Hybrid_{SEED}.xlsx")
