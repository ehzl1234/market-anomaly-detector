# 🔍 Market Anomaly Detector

Detect market regime changes, volatility spikes, and anomalous price movements using statistical analysis.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![yfinance](https://img.shields.io/badge/yfinance-Real_Data-green.svg)

## 🎯 Features

- **Regime Detection**: Classify market as Bull, Bear, Sideways, High/Low Volatility
- **Anomaly Detection**: Identify unusual price moves using z-scores
- **Risk Metrics**: VaR, CVaR, Maximum Drawdown
- **Real-time Data**: Live prices from Yahoo Finance

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app/dashboard.py
```

## 📊 Analysis Methods

### Market Regimes
| Regime | Criteria |
|--------|----------|
| Bull | Price > SMA50 > SMA200 |
| Bear | Price < SMA50 < SMA200 |
| High Vol | Current vol > 1.5x average |
| Sideways | No clear trend |

### Anomaly Detection
- **Z-Score Method**: Flag moves > 2.5 standard deviations
- **Volatility Spikes**: Detect unusual volatility increases

### Risk Metrics
- **VaR (Value at Risk)**: Maximum expected loss at 95% confidence
- **CVaR**: Expected loss given VaR breach

## 👤 Author

**Firdaus** - Quant Developer | [@ehzl1234](https://github.com/ehzl1234)
