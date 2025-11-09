# ────────────────────────────────────────────────
#   CONTROL PIPELINE  –  column-aligned version
# ────────────────────────────────────────────────
import os, random, numpy as np, pandas as pd, tensorflow as tf
from sklearn.preprocessing     import MinMaxScaler
from sklearn.model_selection   import train_test_split
from sklearn.utils             import resample
from sklearn.metrics           import (accuracy_score,
                                       classification_report,
                                       confusion_matrix)
from tensorflow.keras.models   import Sequential
from tensorflow.keras.layers   import Input, LSTM, Dropout, Dense
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
# ───────── reproducibility ─────────
SEED = 999 #change seeds here
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

os.environ["TF_DETERMINISTIC_OPS"] = "1"
tf.keras.utils.set_random_seed(SEED)

# ───────── focal-loss ─────────
def focal_loss(gamma=2., alpha=0.25):
    def _loss(y_true, y_pred):
        eps = K.epsilon()
        y_pred = K.clip(y_pred, eps, 1-eps)
        ce = -y_true*K.log(y_pred) - (1-y_true)*K.log(1-y_pred)
        w  = alpha*y_true*K.pow(1-y_pred, gamma) + \
             (1-alpha)*(1-y_true)*K.pow(y_pred, gamma)
        return K.mean(w*ce)
    return _loss

# ───────── preprocessing ─────────
def preprocess_df(df):
    if "vital.status" not in df.columns:
        raise ValueError("'vital.status' column is required.")

    maj  = df[df["vital.status"] == 0]
    mino = df[df["vital.status"] == 1]
    mino_up = resample(mino, replace=True,
                       n_samples=len(maj), random_state=SEED)
    df_bal = pd.concat([maj, mino_up])

    X = df_bal.drop(columns="vital.status")
    y = df_bal["vital.status"]

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X).reshape(len(X), 1, -1)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.20,
        random_state=SEED, shuffle=True, stratify=y
    )
    return X_tr, X_te, y_tr, y_te, scaler, X.columns.tolist()  # ← return col order

# ───────── model ─────────
def build_lstm_model(input_shape):
    m = Sequential([
        Input(shape=input_shape),
        LSTM(64, return_sequences=True), Dropout(0.2),
        LSTM(32, return_sequences=True), Dropout(0.2),
        LSTM(16),                       Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    m.compile(optimizer=Adam(1e-3), loss=focal_loss(), metrics=["accuracy"])
    return m

# ───────── train & evaluate (internal split) ─────────
def train_and_evaluate_on_df(df):
    X_tr, X_te, y_tr, y_te, scaler, col_order = preprocess_df(df)
    model = build_lstm_model((1, X_tr.shape[2]))

    model.fit(X_tr, y_tr, epochs=100, batch_size=16,
              validation_data=(X_te, y_te),
              verbose=0, shuffle=True)

    y_pred = (model.predict(X_te) > 0.5).astype(int)
    print(f"LSTM Accuracy (val split): {accuracy_score(y_te, y_pred):.4f}")
    print(classification_report(y_te, y_pred))
    print("="*50)
    return model, scaler, col_order

# ───────── external-test evaluation ─────────
def predict_and_evaluate(test_df, model, scaler, col_order):
    y_true, y_pred = [], []

    for _, row in test_df.iterrows():
        # build a **DataFrame** with the exact same columns/ordering
        row_df = pd.DataFrame([row[col_order]], columns=col_order)
        x_scaled = scaler.transform(row_df).reshape(1, 1, -1)
        pred = int((model.predict(x_scaled) > 0.5)[0][0])

        y_pred.append(pred)
        y_true.append(int(row["vital.status"]))

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)

    print(f"External Test Accuracy: {acc:.2f}")
    print(f"Precision (test): {prec:.2f}")
    print(f"Recall (test):    {rec:.2f}")
    print(f"F1 (test):        {f1:.2f}")
    print(classification_report(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2,2):
        tn, fp, fn, tp = cm.ravel()
        print(f"TN:{tn} FP:{fp} FN:{fn} TP:{tp}")
    else:
        print("Confusion matrix:\n", cm)
    print("="*50)

# ───────── RUN ─────────
train_df = pd.read_excel("Data/train_control.xlsx")
model, scaler, order = train_and_evaluate_on_df(train_df)

test_df = pd.read_excel("Data/test_control.xlsx")
predict_and_evaluate(test_df, model, scaler, order)
