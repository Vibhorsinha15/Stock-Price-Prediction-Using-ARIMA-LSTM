# evaluate_forecast.py
import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import traceback
import sys

# ===== CONFIG =====
# If your CSV is in the same folder, put its exact filename here:
CSV_FILENAME = "Quote-Equity-TATAMOTORS-EQ-01-08-2024-to-01-08-2025 (1).csv"
# ARIMA order (you may tune this later)
ARIMA_ORDER = (5, 1, 0)
# Test size (use last N days)
TEST_SIZE = 60
# ==================

def find_csv_path(name):
    # try local file first
    if os.path.exists(name):
        return name
    # try same folder as script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(script_dir, name)
    if os.path.exists(candidate):
        return candidate
    raise FileNotFoundError(f"CSV file not found at {name} or {candidate}")

def load_series(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    # auto-detect date and price columns
    date_col = None
    close_col = None
    for c in df.columns:
        if 'date' in c.lower():
            date_col = c
        if 'close' in c.lower():
            close_col = c
    if date_col is None:
        for c in df.columns:
            try:
                pd.to_datetime(df[c])
                date_col = c
                break
            except Exception:
                pass
    if close_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) > 0:
            close_col = numeric_cols[-1]
    if date_col is None or close_col is None:
        raise RuntimeError(f"Unable to detect date/price columns. Columns: {df.columns.tolist()}")
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    df.sort_values(date_col, inplace=True)
    # clean price text and convert to float
    df[close_col] = df[close_col].astype(str).str.replace(',', '', regex=False)
    df[close_col] = pd.to_numeric(df[close_col], errors='coerce')
    df = df.dropna(subset=[close_col])
    series = df.set_index(date_col)[close_col].astype(float)
    return series

def main():
    try:
        csv_path = find_csv_path(CSV_FILENAME)
        series = load_series(csv_path)
    except Exception as e:
        print("ERROR while loading CSV:", str(e))
        traceback.print_exc()
        sys.exit(1)

    # dataset info
    dataset_length = len(series)
    test_size = TEST_SIZE if dataset_length > (TEST_SIZE*2) else max(1, int(0.2*dataset_length))
    train_series = series.iloc[:-test_size]
    test_series = series.iloc[-test_size:]

    # Baseline: persistence (last train value)
    persistence_preds = []
    history = list(train_series.values)
    for t in range(len(test_series)):
        persistence_preds.append(history[-1])
        history.append(test_series.values[t])
    baseline_mae = mean_absolute_error(test_series.values, persistence_preds)
    baseline_rmse = np.sqrt(mean_squared_error(test_series.values, persistence_preds))

    # Fit ARIMA on train only
    try:
        arima_fit = ARIMA(train_series, order=ARIMA_ORDER).fit()
    except Exception as e:
        print("ARIMA fit failed:", e)
        traceback.print_exc()
        sys.exit(1)

    arima_forecast = arima_fit.forecast(steps=len(test_series))
    # ensure numpy arrays
    arima_vals = np.asarray(arima_forecast)
    arima_mae = mean_absolute_error(test_series.values, arima_vals)
    arima_rmse = np.sqrt(mean_squared_error(test_series.values, arima_vals))

    # Residuals on train
    arima_train_pred = arima_fit.predict(start=train_series.index[0], end=train_series.index[-1])
    train_resid = train_series.values - np.asarray(arima_train_pred)

    # Scale residuals
    scaler = MinMaxScaler()
    if len(train_resid) < 2:
        scaled_train_resid = np.zeros((len(train_resid),1))
    else:
        scaled_train_resid = scaler.fit_transform(train_resid.reshape(-1,1))

    # create windows (for LSTM if later)
    def create_windows(arr, time_step=10):
        X, y = [], []
        for i in range(len(arr)-time_step):
            X.append(arr[i:i+time_step, 0])
            y.append(arr[i+time_step, 0])
        X = np.array(X); y = np.array(y)
        if X.size==0:
            return np.empty((0, time_step, 1)), np.empty((0,))
        return X.reshape(X.shape[0], X.shape[1], 1), y

    time_step = 10 if len(scaled_train_resid) > 20 else max(1, int(len(scaled_train_resid)/3))
    X_train, y_train = create_windows(scaled_train_resid, time_step=time_step)

    # For robustness in this environment: if we can't train LSTM, predict zero residuals
    predicted_resids = np.zeros(len(test_series))
    residual_model_used = "None (zero-residual fallback)"

    # Combine and evaluate
    hybrid_forecast = arima_vals + predicted_resids
    y_true = np.asarray(test_series.values)
    hybrid_mae = mean_absolute_error(y_true, hybrid_forecast)
    hybrid_rmse = np.sqrt(mean_squared_error(y_true, hybrid_forecast))

    improvement_vs_baseline_pct = 100 * (baseline_mae - hybrid_mae) / baseline_mae if baseline_mae != 0 else float('nan')
    improvement_vs_arima_pct = 100 * (arima_mae - hybrid_mae) / arima_mae if arima_mae != 0 else float('nan')

    # Print clean results
    output = {
        "DATASET_LENGTH": dataset_length,
        "TEST_PERIOD": f"{test_series.index[0].date()} to {test_series.index[-1].date()}",
        "TEST_SIZE": len(test_series),
        "TIME_STEP_FOR_RESIDUAL_MODEL": time_step,
        "RESIDUAL_MODEL_USED": residual_model_used,
        "BASELINE_MAE": float(round(baseline_mae, 6)),
        "BASELINE_RMSE": float(round(baseline_rmse, 6)),
        "ARIMA_MAE": float(round(arima_mae, 6)),
        "ARIMA_RMSE": float(round(arima_rmse, 6)),
        "HYBRID_MAE": float(round(hybrid_mae, 6)),
        "HYBRID_RMSE": float(round(hybrid_rmse, 6)),
        "IMPROVEMENT_VS_BASELINE_PCT": float(round(improvement_vs_baseline_pct, 3)),
        "IMPROVEMENT_VS_ARIMA_PCT": float(round(improvement_vs_arima_pct, 3))
    }

    # Print dictionary (easy to copy)
    print("\n--- EVALUATION RESULTS ---")
    for k,v in output.items():
        print(f"{k}: {v}")
    print("\nSample predictions (first 5 rows of test period):")
    comp_df = pd.DataFrame({
        "actual": y_true,
        "baseline_pred": persistence_preds,
        "arima_pred": arima_vals,
        "hybrid_pred": hybrid_forecast
    }, index=test_series.index)
    print(comp_df.head().to_string())
    print("\n--- END ---\n")

if __name__ == "__main__":
    main()
