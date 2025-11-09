# exp3_full_imputation_stratified_fair.py MODIFIED FOR TIMING
import os, random, time, hashlib
import numpy  as np
import pandas as pd
import tensorflow as tf
from sklearn.impute           import KNNImputer
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing    import MinMaxScaler
from sklearn.model_selection  import train_test_split
from sklearn.utils            import resample
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score, confusion_matrix)
from tensorflow.keras.models     import Sequential
from tensorflow.keras.layers     import LSTM, Dropout, Dense, Input
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend  as K

SEED = 42 # change seeds here 
os.environ["TF_DETERMINISTIC_OPS"] = "1"
tf.keras.utils.set_random_seed(SEED)
def set_all_seeds(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)

EXPERIMENTS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15] # adjust as needed
train_tpl = "Data/train_curated_{}.xlsx"
test_tpl  = "Data/test_curated_{}.xlsx"
SCENARIO_MAP = {(1,2,3):"Same Pattern",(4,5,6):"Light Generalization",
                        (7,8,9):"High Generalization",(10,11,12):"Missing Omic",
                        (13,14,15):"Train on Sparse"}

def focal_loss(g=2., a=0.25):
    def _loss(y_true,y_pred):
        eps = K.epsilon(); y_pred = K.clip(y_pred,eps,1-eps)
        y_true = tf.cast(y_true,tf.float32)
        ce = -y_true*K.log(y_pred) - (1-y_true)*K.log(1-y_pred)
        w  = a*y_true*K.pow(1-y_pred,g) + (1-a)*(1-y_true)*K.pow(y_pred,g)
        return K.mean(w*ce)
    return _loss

def build_lstm(shape):
    m = Sequential([
        Input(shape=shape),
        LSTM(64, return_sequences=True), Dropout(0.2),
        LSTM(32, return_sequences=True), Dropout(0.2),
        LSTM(16),                       Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    m.compile(optimizer=Adam(1e-3), loss=focal_loss(), metrics=["accuracy"])
    return m

def impute_knn_distance(df_scaled):
    imputer = KNNImputer(n_neighbors=10, weights="distance")
    df_imp  = pd.DataFrame(imputer.fit_transform(df_scaled),
                           columns=df_scaled.columns)
    for idx,row in df_scaled.iterrows():
        if row.isna().any():
            mask = row.notna().values
            if mask.sum()==0:
                continue
            dists = euclidean_distances(df_imp.values[:,mask],
                                        row.values[mask].reshape(1,-1))
            best = df_imp.iloc[np.argmin(dists)]
            for col in df_scaled.columns:
                if pd.isna(df_scaled.loc[idx,col]):
                    df_scaled.loc[idx,col] = best[col]
    return df_scaled

def upsample_balanced(df):
    maj  = df[df.vital_status==0]
    mino = df[df.vital_status==1]
    mino_up = resample(mino, replace=True, n_samples=len(maj),
                       random_state=SEED)
    out = pd.concat([maj, mino_up])
    out = out[df.columns] 
    h = hashlib.md5(out.round(6).to_numpy().tobytes()).hexdigest()
    return out, h

results=[]
for exp in EXPERIMENTS:
    set_all_seeds()
    scen = next((lbl for k,lbl in SCENARIO_MAP.items() if exp in k),"Unknown")

    # ─── TRAIN TIMING ──────────────────────────────────────
    train_start = time.time()

    df_train = pd.read_excel(os.path.expanduser(train_tpl.format(exp)))
    df_train.rename(columns={"vital.status":"vital_status"}, inplace=True)
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(
                    df_train.drop(columns="vital_status")),
                    columns=df_train.drop(columns="vital_status").columns)
    X_imp = impute_knn_distance(X_scaled.copy())
    df_train_imp = X_imp.copy()
    df_train_imp["vital_status"] = df_train.vital_status.values
    df_bal, h = upsample_balanced(df_train_imp)
    X = df_bal.drop(columns="vital_status"); y = df_bal.vital_status
    Xsc = X.values.reshape(len(X),1,-1)
    Xtr,Xv,ytr,yv = train_test_split(Xsc, y, test_size=.2, random_state=SEED, shuffle=True, stratify=y)
    model = build_lstm((1,Xtr.shape[2]))
    model.fit(tf.data.Dataset.from_tensor_slices((Xtr,ytr)).batch(16),
              validation_data=tf.data.Dataset.from_tensor_slices((Xv,yv)).batch(16),
              epochs=100, verbose=0)
    train_time = time.time() - train_start

    # ─── TEST TIMING ───────────────────────────────────────
    test_start = time.time()
    df_test = pd.read_excel(os.path.expanduser(test_tpl.format(exp)))
    df_test.rename(columns={"vital.status":"vital_status"}, inplace=True)
    X_test_scaled = pd.DataFrame(scaler.transform(
                        df_test.drop(columns="vital_status")),
                        columns=X.columns)
    X_test_imp = impute_knn_distance(X_test_scaled.copy())
    y_true = df_test.vital_status.astype(int).tolist()
    y_pred=[]
    for _, row in X_test_imp.iterrows():
        x = row.values.reshape(1,1,-1)
        p = model.predict(x, verbose=0)
        y_pred.append(int(p[0][0]>0.5))
    test_time = time.time() - test_start

    acc = round(accuracy_score(y_true,y_pred),2)
    prec= round(precision_score(y_true,y_pred,zero_division=0),2)
    rec = round(recall_score   (y_true,y_pred,zero_division=0),2)
    f1  = round(f1_score       (y_true,y_pred,zero_division=0),2)
    tn,fp,fn,tp = confusion_matrix(y_true,y_pred).ravel()

    results.append(dict(Scenario=scen,Experiment=exp,
                        Accuracy=acc,Precision=prec,Recall=rec,F1=f1,
                        TN=tn,FP=fp,FN=fn,TP=tp,
                        TrainTime=round(train_time,2), TestTime=round(test_time,2)))

(pd.DataFrame(results)
    .to_excel(f"Imputation_{SEED}.xlsx",index=False))
print(f"\nSaved ➜ Imputation_{SEED}.xlsx")
