import os, random, time, hashlib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K

SEED = 42 #change the seed here 
os.environ["TF_DETERMINISTIC_OPS"] = "1"
tf.keras.utils.set_random_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

def set_all_seeds(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    
BLOCKS = {"rs": (0,604), "cn": (604,1464), "mu": (1464,1713), "pp": (1713,1936)}

def bits_from_row(row):
    return [1 if not row.iloc[s:e].isna().all() else 0 for s,e in BLOCKS.values()]
def dec_from_bits(bits):
    return bits[0]*8 + bits[1]*4 + bits[2]*2 + bits[3]

def matching_profile(a, b):
    # True if a is subset of b
    return (a & b) == a

def balance_and_hash(df):
    maj  = df[df.vital_status == 0]
    mino = df[df.vital_status == 1]
    mino_up = resample(mino, replace=True, n_samples=len(maj), random_state=SEED)
    out = pd.concat([maj, mino_up])
    out = out[df.columns]
    h = hashlib.md5(out.round(6).to_numpy().tobytes()).hexdigest()
    return out, h

def focal_loss(g=2., a=0.25):
    def _loss(y_true, y_pred):
        eps = K.epsilon(); y_pred = K.clip(y_pred, eps, 1-eps)
        y_true = tf.cast(y_true, tf.float32)
        ce = -y_true*K.log(y_pred) - (1-y_true)*K.log(1-y_pred)
        w = a*y_true*K.pow(1-y_pred, g) + (1-a)*(1-y_true)*K.pow(y_pred, g)
        return K.mean(w*ce)
    return _loss

def build_lstm(shape):
    m = Sequential([
        Input(shape=shape),
        LSTM(64, return_sequences=True), Dropout(0.2),
        LSTM(32, return_sequences=True), Dropout(0.2),
        LSTM(16), Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    m.compile(optimizer=Adam(1e-3), loss=focal_loss(), metrics=["accuracy"])
    return m

EXPERIMENTS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]  # Replace with your experiment IDs as needed
train_tpl = "Data/train_curated_{}.xlsx"
test_tpl  = "Data/test_curated_{}.xlsx"
SCENARIO_MAP = {(1,2,3):"Same Pattern",(4,5,6):"Light Generalization",
                        (7,8,9):"High Generalization",(10,11,12):"Missing Omic",
                        (13,14,15):"Train on Sparse"}

results = []
for exp in EXPERIMENTS:
    train_start = time.time()
    df_train = pd.read_excel(os.path.expanduser(train_tpl.format(exp)))
    df_train.rename(columns={"vital.status": "vital_status"}, inplace=True)
    n = len(df_train)
    
    # 1. Compute all decimal profiles present in data
    avail = np.zeros((n,4), int)
    arr = df_train.to_numpy()
    for j, (s,e) in enumerate(BLOCKS.values()):
        avail[:,j] = ~np.isnan(arr[:,s:e]).all(axis=1)
    dec_vals = avail.dot(np.array([8,4,2,1]))
    decimal_values = dec_vals
    unique_decimals = list(range(1, 16))  # 1..15, all non-zero

    # 2. Build membership: for each training row, what profiles is it compatible with?
    membership = [[d] for d in decimal_values]
    for i, d in enumerate(decimal_values):
        for u in unique_decimals:
            if matching_profile(u, d) and u not in membership[i]:
                membership[i].append(u)

    # 3. For each possible profile, gather compatible rows just like Exp1
    model_dict = {}
    for profile in unique_decimals:
        set_all_seeds(SEED)
        rows = [df_train.iloc[i] for i in range(n) if profile in membership[i]]
        sub_df = pd.DataFrame(rows)
        # After dropping columns, always enforce column order
        bits = list(map(int, bin(profile)[2:].zfill(4)))
        drop = []
        if bits[0] == 0: drop += list(range(*BLOCKS["rs"]))
        if bits[1] == 0: drop += list(range(*BLOCKS["cn"]))
        if bits[2] == 0: drop += list(range(*BLOCKS["mu"]))
        if bits[3] == 0: drop += list(range(*BLOCKS["pp"]))
        sub_df = sub_df.drop(columns=sub_df.columns[drop], errors="ignore")
        sub_df = sub_df[[col for col in sub_df.columns if col in df_train.columns]]  # enforce col order
        sub_bal, h = balance_and_hash(sub_df)
        X = sub_bal.drop(columns="vital_status")
        y = sub_bal.vital_status
        scaler = MinMaxScaler()
        Xsc = scaler.fit_transform(X).reshape(len(X), 1, -1)
        Xtr, Xv, ytr, yv = train_test_split(Xsc, y, test_size=.2, random_state=SEED, shuffle=True, stratify=y)
        m = build_lstm((1, Xtr.shape[2]))
        m.fit(tf.data.Dataset.from_tensor_slices((Xtr, ytr)).batch(16),
              validation_data=tf.data.Dataset.from_tensor_slices((Xv, yv)).batch(16),
              epochs=100, verbose=0)
        model_dict[profile] = (m, scaler, X.columns)
    train_time = time.time() - train_start

    test_start = time.time()
    df_test = pd.read_excel(os.path.expanduser(test_tpl.format(exp)))
    df_test.rename(columns={"vital.status":"vital_status"}, inplace=True)
    y_true, y_pred = [], []
    for _, row in df_test.iterrows():
        bits = bits_from_row(row)
        dec = dec_from_bits(bits)
        m, sc, cols = model_dict[dec]
        row_df = pd.DataFrame([row.loc[cols]], columns=cols).fillna(0)
        x = sc.transform(row_df).reshape(1, 1, -1)
        y_pred.append(int(m.predict(x)[0][0] > 0.5))
        y_true.append(int(row.vital_status))
    test_time = time.time() - test_start

    acc = round(accuracy_score(y_true, y_pred), 2)
    prec = round(precision_score(y_true, y_pred, zero_division=0), 2)
    rec = round(recall_score(y_true, y_pred, zero_division=0), 2)
    f1 = round(f1_score(y_true, y_pred, zero_division=0), 2)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    scen = next((lbl for k,lbl in SCENARIO_MAP.items() if exp in k),"Unknown")
    results.append(dict(Scenario=scen,Experiment=exp,
                        Accuracy=acc,Precision=prec,Recall=rec,F1=f1,
                        TN=tn,FP=fp,FN=fn,TP=tp,
                        TrainTime=round(train_time,2), TestTime=round(test_time,2)))
pd.DataFrame(results).to_excel(f"Exhaustive_{SEED}.xlsx", index=False)
print(f"\nSaved ➜ Exhaustive_{SEED}.xlsx")
