import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# Load your CSV file
file_path = "C:/Users/KIIT/Desktop/python(ml)stocks/Quote-Equity-TATAMOTORS-EQ-01-08-2024-to-01-08-2025.csv"
df = pd.read_csv(file_path)

# Clean column names (remove trailing spaces)
df.columns = df.columns.str.strip()

# Parse dates and sort chronologically
df['Date'] = pd.to_datetime(df['Date'], format="%d-%b-%Y")
df.sort_values('Date', inplace=True)

# Remove commas from 'close' column and convert to float
df['close'] = df['close'].str.replace(',', '').astype(float)

# Use only the 'Date' and 'close' columns
data = df[['Date', 'close']].copy()
data.set_index('Date', inplace=True)

# Convert to numpy for modeling
stock_prices = data.values

# Fit ARIMA model
arima_order = (5, 1, 0)
arima_model = ARIMA(stock_prices, order=arima_order)
arima_fit = arima_model.fit()

# ARIMA residuals
arima_pred = arima_fit.predict(start=0, end=len(stock_prices) - 1)
arima_resid = stock_prices.flatten() - arima_pred

# Scale residuals for LSTM
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_resid = scaler.fit_transform(arima_resid.reshape(-1, 1))

# Prepare LSTM dataset
def create_lstm_dataset(data, time_step=10):
    X, Y = [], []
    for i in range(len(data) - time_step - 1):
        X.append(data[i:i+time_step, 0])
        Y.append(data[i + time_step, 0])
    return np.array(X), np.array(Y)

time_step = 10
X, Y = create_lstm_dataset(scaled_resid, time_step)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Build LSTM model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(time_step, 1)),
    LSTM(50),
    Dense(25),
    Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X, Y, epochs=10, batch_size=1, verbose=2)

# Predict future days
def predict_future(days, arima_fit, model, residuals, scaler, time_step):
    arima_forecast = arima_fit.forecast(steps=days)
    predicted_resid = []

    for _ in range(days):
        last_input = residuals[-time_step:].reshape(-1, 1)
        last_input_scaled = scaler.transform(last_input).reshape(1, time_step, 1)
        lstm_pred = model.predict(last_input_scaled, verbose=0)
        lstm_pred_rescaled = scaler.inverse_transform(lstm_pred)[0][0]
        predicted_resid.append(lstm_pred_rescaled)
        residuals = np.append(residuals, lstm_pred_rescaled)

    return arima_forecast + predicted_resid

# Forecast
days = int(input("Enter number of days to forecast: "))
predicted_prices = predict_future(days, arima_fit, model, arima_resid, scaler, time_step)

# Plot results
plt.figure(figsize=(12, 6))
plt.plot(data.index, stock_prices, label="Actual Prices")
future_dates = pd.date_range(start=data.index[-1] + pd.Timedelta(days=1), periods=days)
plt.plot(future_dates, predicted_prices, label="Predicted Prices")
plt.title("TATAMOTORS Price Forecast")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()
