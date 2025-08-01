
# 📈 Stock Price Prediction Using ARIMA + LSTM

This project demonstrates a hybrid time series forecasting model that combines **ARIMA** and **LSTM** to predict future stock prices. It is applied to historical stock data for **TATA Motors**, and can be adapted to other stocks as needed.

---

## 🔍 Overview

Stock price movements are influenced by both linear trends and non-linear patterns. This project utilizes:

- **ARIMA** (AutoRegressive Integrated Moving Average) to model linear components such as trends and seasonality.
- **LSTM** (Long Short-Term Memory), a deep learning model, to capture complex non-linear dependencies in the ARIMA residuals.
- The final forecast is a combination of ARIMA’s prediction and LSTM’s prediction of the residual errors.

---

## 📂 Project Structure

```
.
├── stock2.py            # Main script for training and forecasting
├── README.md            # Project documentation
└── data/
    └── Quote-Equity-TATAMOTORS-EQ-01-08-2024-to-01-08-2025.csv  # Historical stock price data
```

---

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/stock-price-arima-lstm.git
cd stock-price-arima-lstm
```

### 2. Install Dependencies

Make sure you have Python 3.7+ installed. Then run:

```bash
pip install pandas numpy matplotlib scikit-learn tensorflow statsmodels
```

---

## 📊 How It Works

### Step-by-Step Workflow

1. **Data Loading & Cleaning**
   - Reads a CSV file containing historical stock prices.
   - Parses and sorts date columns.
   - Cleans numerical data (removes commas, converts to floats).

2. **ARIMA Model**
   - Fits an ARIMA(5,1,0) model to the closing prices.
   - Generates initial predictions.
   - Computes residuals between actual values and ARIMA predictions.

3. **LSTM Model**
   - Scales residuals using MinMaxScaler.
   - Prepares data for LSTM using a sliding window (time step = 10).
   - Trains a two-layer LSTM model on the residuals.

4. **Hybrid Prediction**
   - Forecasts future values using ARIMA.
   - Predicts corresponding future residuals using LSTM.
   - Final forecast = ARIMA forecast + LSTM-predicted residuals.

5. **Visualization**
   - Plots actual vs predicted stock prices including future forecasts.

---

## 🚀 Usage

### Running the Script

```bash
python stock2.py
```

You’ll be prompted:

```
Enter number of days to forecast:
```

Enter an integer (e.g., 30), and a plot will appear showing:

- Historical stock prices
- Forecasted future prices

---

## 📈 Example Output

> The plot includes:
> - Blue line: Actual historical stock prices
> - Orange line: Predicted future prices (ARIMA + LSTM)

---

## 📌 Notes

- The script is tailored for **TATA Motors**, but you can use any stock as long as the CSV has the `Date` and `close` columns.
- ARIMA model order and LSTM architecture are customizable.
- Ensure the `Date` column is in the format: `DD-MMM-YYYY` (e.g., `01-Aug-2024`).

---

## ⚙️ Configuration

You can change the following parameters in `stock2.py`:

- `arima_order = (5, 1, 0)` — ARIMA model order
- `time_step = 10` — Number of past residuals used by LSTM
- `epochs = 10` — Number of training iterations for LSTM
- `batch_size = 1` — Training batch size

---

## 🧠 Technologies Used

- Python
- Pandas & NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Statsmodels (for ARIMA)

---

## 📎 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🙌 Acknowledgements

- [Statsmodels](https://www.statsmodels.org/) — for ARIMA time series models  
- [TensorFlow/Keras](https://www.tensorflow.org/) — for LSTM modeling  
- [Yahoo Finance](https://finance.yahoo.com/) — for stock data  
- [Pandas](https://pandas.pydata.org/) & [Matplotlib](https://matplotlib.org/) — for data processing and visualization

---

## ✨ Author

**Your Name**  
Feel free to fork the repo, improve it, and submit a pull request. Contributions are welcome!
