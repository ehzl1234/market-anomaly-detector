"""
Market Regime and Anomaly Detection.
Identifies market regime changes, volatility spikes, and anomalous price movements.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from scipy import stats
from typing import Tuple, List
from enum import Enum
from dataclasses import dataclass


class MarketRegime(Enum):
    BULL = "Bull Market"
    BEAR = "Bear Market"
    SIDEWAYS = "Sideways/Consolidation"
    HIGH_VOL = "High Volatility"
    LOW_VOL = "Low Volatility"


@dataclass
class AnomalyEvent:
    """Detected anomaly in market data."""
    date: str
    event_type: str
    severity: str  # LOW, MEDIUM, HIGH, CRITICAL
    description: str
    price: float
    zscore: float


class MarketAnalyzer:
    """
    Analyzes market data for regime changes and anomalies.
    """
    
    def __init__(self, symbol: str = "^GSPC"):
        self.symbol = symbol
        self.data = None
    
    def fetch_data(self, period: str = "5y") -> pd.DataFrame:
        """Fetch market data from Yahoo Finance."""
        ticker = yf.Ticker(self.symbol)
        df = ticker.history(period=period)
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        
        # Calculate returns and volatility
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['volatility_20'] = df['returns'].rolling(20).std() * np.sqrt(252)
        df['volatility_60'] = df['returns'].rolling(60).std() * np.sqrt(252)
        
        # Z-scores
        df['return_zscore'] = (df['returns'] - df['returns'].rolling(60).mean()) / df['returns'].rolling(60).std()
        df['vol_zscore'] = (df['volatility_20'] - df['volatility_20'].rolling(60).mean()) / df['volatility_20'].rolling(60).std()
        
        # Moving averages
        df['sma_50'] = df['close'].rolling(50).mean()
        df['sma_200'] = df['close'].rolling(200).mean()
        
        self.data = df
        return df
    
    def detect_regime(self, window: int = 60) -> pd.Series:
        """
        Detect current market regime based on trend and volatility.
        """
        df = self.data.copy()
        
        regimes = []
        for i in range(len(df)):
            if i < window:
                regimes.append(MarketRegime.SIDEWAYS.value)
                continue
            
            # Calculate trend (using SMA comparison)
            price = df['close'].iloc[i]
            sma_50 = df['sma_50'].iloc[i]
            sma_200 = df['sma_200'].iloc[i]
            vol = df['volatility_20'].iloc[i]
            avg_vol = df['volatility_60'].iloc[i]
            
            # Regime logic
            if pd.isna(sma_200) or pd.isna(sma_50):
                regimes.append(MarketRegime.SIDEWAYS.value)
            elif vol > avg_vol * 1.5:
                regimes.append(MarketRegime.HIGH_VOL.value)
            elif vol < avg_vol * 0.5:
                regimes.append(MarketRegime.LOW_VOL.value)
            elif price > sma_50 > sma_200:
                regimes.append(MarketRegime.BULL.value)
            elif price < sma_50 < sma_200:
                regimes.append(MarketRegime.BEAR.value)
            else:
                regimes.append(MarketRegime.SIDEWAYS.value)
        
        df['regime'] = regimes
        self.data = df
        return pd.Series(regimes, index=df.index)
    
    def detect_anomalies(self, zscore_threshold: float = 3.0) -> List[AnomalyEvent]:
        """
        Detect price and volatility anomalies.
        """
        df = self.data.copy()
        anomalies = []
        
        for i in range(len(df)):
            row = df.iloc[i]
            
            if pd.isna(row['return_zscore']):
                continue
            
            # Price anomaly (large moves)
            if abs(row['return_zscore']) > zscore_threshold:
                severity = "CRITICAL" if abs(row['return_zscore']) > 4 else "HIGH" if abs(row['return_zscore']) > 3.5 else "MEDIUM"
                direction = "crash" if row['return_zscore'] < 0 else "spike"
                
                anomalies.append(AnomalyEvent(
                    date=str(row['date'].date()),
                    event_type=f"Price {direction.title()}",
                    severity=severity,
                    description=f"Unusual {direction}: {row['returns']:.2%} daily move",
                    price=row['close'],
                    zscore=row['return_zscore']
                ))
            
            # Volatility spike
            if row['vol_zscore'] > zscore_threshold:
                severity = "HIGH" if row['vol_zscore'] > 4 else "MEDIUM"
                anomalies.append(AnomalyEvent(
                    date=str(row['date'].date()),
                    event_type="Volatility Spike",
                    severity=severity,
                    description=f"Volatility surged to {row['volatility_20']:.1%} annualized",
                    price=row['close'],
                    zscore=row['vol_zscore']
                ))
        
        return anomalies
    
    def calculate_var(self, confidence: float = 0.95, window: int = 252) -> float:
        """
        Calculate Value at Risk (VaR).
        """
        returns = self.data['returns'].dropna().tail(window)
        var = np.percentile(returns, (1 - confidence) * 100)
        return var
    
    def calculate_cvar(self, confidence: float = 0.95, window: int = 252) -> float:
        """
        Calculate Conditional VaR (Expected Shortfall).
        """
        returns = self.data['returns'].dropna().tail(window)
        var = self.calculate_var(confidence, window)
        cvar = returns[returns <= var].mean()
        return cvar


def main():
    print("=" * 60)
    print("MARKET ANOMALY DETECTOR")
    print("=" * 60)
    
    analyzer = MarketAnalyzer("^GSPC")
    df = analyzer.fetch_data("5y")
    
    print(f"\nData: {len(df)} days")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    
    # Detect regimes
    regimes = analyzer.detect_regime()
    print(f"\nCurrent Regime: {regimes.iloc[-1]}")
    
    # Detect anomalies
    anomalies = analyzer.detect_anomalies()
    print(f"\nAnomalies detected: {len(anomalies)}")
    
    # Show recent anomalies
    print("\nRecent Anomalies:")
    for anomaly in anomalies[-5:]:
        print(f"  {anomaly.date}: {anomaly.event_type} ({anomaly.severity}) - {anomaly.description}")
    
    # Risk metrics
    var_95 = analyzer.calculate_var(0.95)
    cvar_95 = analyzer.calculate_cvar(0.95)
    print(f"\n95% VaR (Daily): {var_95:.2%}")
    print(f"95% CVaR (Daily): {cvar_95:.2%}")


if __name__ == "__main__":
    main()
