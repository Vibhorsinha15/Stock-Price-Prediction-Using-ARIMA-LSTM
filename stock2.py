# evaluate_with_lstm.py
import warnings
warnings.filterwarnings("ignore")

import os, sys, traceback
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ========= CONFIG =========
CSV_FILENAME = "Quote-Equity-TATAMOTORS-EQ-01-08-2024-to-01-08-2025 (1).csv"
ARIMA_ORDER = (5,1,0)
TEST_SIZE = 60             # use last N days as test
TIME_STEP = 10             # sequence length for LSTM
LSTM_EPOCHS = 100
LSTM_BATCH = 16
LSTM_UNITS = 50
LSTM_DROPOUT = 0.2
VALIDATION_SPLIT = 0.15    # fraction of residual-windows used for validation
RANDOM_SEED = 42
# ===========================

def find_csv_path(name):
    # Try local and script directory
    if os.path.exists(name):
        return name
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(script_dir, name)
    if os.path.exists(candidate):
        return candidate
    raise FileNotFoundError(f"CSV file not found at {name} or {candidate}")

def load_series(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    # auto-detect columns
    date_col = None
    close_col = None
    for c in df.columns:
        if 'date' in c.lower(): date_col = c
        if 'close' in c.lower(): close_col = c
    if date_col is None:
        for c in df.columns:
            try:
                pd.to_datetime(df[c])
                date_col = c; break
            except: pass
    if close_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            close_col = numeric_cols[-1]
    if date_col is None or close_col is None:
        raise RuntimeError("Unable to auto-detect date/close columns. Columns: " + str(df.columns.tolist()))
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    df.sort_values(date_col, inplace=True)
    # clean price field
    df[close_col] = df[close_col].astype(str).str.replace(',', '', regex=False)
    df[close_col] = pd.to_numeric(df[close_col], errors='coerce')
    df = df.dropna(subset=[close_col])
    series = df.set_index(date_col)[close_col].astype(float)
    return series

def create_windows(arr, time_step=10):
    X, y = [], []
    for i in range(len(arr)-time_step):
        X.append(arr[i:i+time_step, 0])
        y.append(arr[i+time_step, 0])
    X = np.array(X); y = np.array(y)
    if X.size == 0:
        return np.empty((0,time_step,1)), np.empty((0,))
    return X.reshape(X.shape[0], X.shape[1], 1), y

def build_lstm(time_step, units=LSTM_UNITS, dropout=LSTM_DROPOUT):
    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=(time_step,1)),
        LSTM(units),
        Dropout(dropout),
        Dense(max(16, units//2), activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def main():
    try:
        csv_path = find_csv_path(CSV_FILENAME)
        series = load_series(csv_path)
    except Exception as e:
        print("ERROR loading CSV:", e)
        traceback.print_exc()
        sys.exit(1)

    np.random.seed(RANDOM_SEED)
    # train/test split
    dataset_length = len(series)
    test_size = TEST_SIZE if dataset_length > (TEST_SIZE*2) else max(1, int(0.2*dataset_length))
    train_series = series.iloc[:-test_size]
    test_series = series.iloc[-test_size:]

    # baseline (persistence)
    persistence_preds = []
    history = list(train_series.values)
    for t in range(len(test_series)):
        persistence_preds.append(history[-1])
        history.append(test_series.values[t])
    baseline_mae = mean_absolute_error(test_series.values, persistence_preds)
    baseline_rmse = np.sqrt(mean_squared_error(test_series.values, persistence_preds))

    # ARIMA fit on train
    try:
        arima_fit = ARIMA(train_series, order=ARIMA_ORDER).fit()
    except Exception as e:
        print("ARIMA fit failed:", e)
        traceback.print_exc()
        sys.exit(1)

    arima_forecast = arima_fit.forecast(steps=len(test_series))
    arima_vals = np.asarray(arima_forecast)
    arima_mae = mean_absolute_error(test_series.values, arima_vals)
    arima_rmse = np.sqrt(mean_squared_error(test_series.values, arima_vals))

    # residuals on train
    arima_train_pred = arima_fit.predict(start=train_series.index[0], end=train_series.index[-1])
    train_resid = train_series.values - np.asarray(arima_train_pred)

    # scale residuals
    scaler = MinMaxScaler()
    if len(train_resid) < 2:
        print("Not enough residual points for LSTM. Exiting.")
        sys.exit(1)
    scaled_train_resid = scaler.fit_transform(train_resid.reshape(-1,1))

    # create windows for LSTM
    X, y = create_windows(scaled_train_resid, time_step=TIME_STEP)
    if X.shape[0] < 5:
        # If windows too few, reduce time_step adaptively
        ts_new = max(1, int(len(scaled_train_resid)/3))
        TIME_STEP_LOCAL = ts_new
        X, y = create_windows(scaled_train_resid, time_step=TIME_STEP_LOCAL)
    else:
        TIME_STEP_LOCAL = TIME_STEP

    # Train/val split
    val_pct = VALIDATION_SPLIT
    split_ix = int((1-val_pct) * X.shape[0])
    X_tr, X_val = X[:split_ix], X[split_ix:]
    y_tr, y_val = y[:split_ix], y[split_ix:]

    # Build and train LSTM
    model = build_lstm(TIME_STEP_LOCAL)
    es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0)
    model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, callbacks=[es], verbose=0)

    # Recursive predict residuals for test horizon
    residuals = train_resid.copy().tolist()
    pred_resid = []
    for _ in range(len(test_series)):
        window = np.array(residuals[-TIME_STEP_LOCAL:]).reshape(-1,1)
        window_scaled = scaler.transform(window).reshape(1, TIME_STEP_LOCAL, 1)
        r_scaled = model.predict(window_scaled, verbose=0)[0][0]
        r = scaler.inverse_transform(np.array([[r_scaled]]))[0][0]
        pred_resid.append(r)
        residuals.append(r)

    predicted_resids = np.array(pred_resid)
    hybrid_forecast = arima_vals + predicted_resids

    # Evaluate
    y_true = np.asarray(test_series.values)
    hybrid_mae = mean_absolute_error(y_true, hybrid_forecast)
    hybrid_rmse = np.sqrt(mean_squared_error(y_true, hybrid_forecast))

    improvement_vs_baseline_pct = 100 * (baseline_mae - hybrid_mae) / baseline_mae if baseline_mae!=0 else float('nan')
    improvement_vs_arima_pct = 100 * (arima_mae - hybrid_mae) / arima_mae if arima_mae!=0 else float('nan')

    # Print results
    print("\n--- EVALUATION RESULTS (LSTM ENABLED) ---")
    print(f"DATASET_LENGTH: {dataset_length}")
    print(f"TEST_PERIOD: {test_series.index[0].date()} to {test_series.index[-1].date()} (TEST_SIZE={len(test_series)})")
    print(f"TIME_STEP_USED: {TIME_STEP_LOCAL}")
    print(f"RESIDUAL_MODEL: LSTM (units={LSTM_UNITS}, epochs up to {LSTM_EPOCHS}, batch={LSTM_BATCH})")
    print(f"BASELINE_MAE: {baseline_mae:.6f}    BASELINE_RMSE: {baseline_rmse:.6f}")
    print(f"ARIMA_MAE:    {arima_mae:.6f}    ARIMA_RMSE:    {arima_rmse:.6f}")
    print(f"HYBRID_MAE:   {hybrid_mae:.6f}    HYBRID_RMSE:   {hybrid_rmse:.6f}")
    print(f"IMPROVEMENT_VS_BASELINE_PCT: {improvement_vs_baseline_pct:.3f}")
    print(f"IMPROVEMENT_VS_ARIMA_PCT:    {improvement_vs_arima_pct:.3f}")

    # sample comparison
    comp_df = pd.DataFrame({
        "actual": y_true,
        "baseline_pred": persistence_preds,
        "arima_pred": arima_vals,
        "hybrid_pred": hybrid_forecast
    }, index=test_series.index)
    print("\nSample predictions (first 5 rows of test period):")
    print(comp_df.head().to_string())
    print("\n--- END ---\n")

if __name__ == "__main__":
    main()
