"""
Streamlit Dashboard for Market Anomaly Detection.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.anomaly_detector import MarketAnalyzer, MarketRegime

st.set_page_config(page_title="Market Anomaly Detector", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #ef4444 0%, #f59e0b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .regime-bull { background: #10b981; color: white; padding: 0.5rem 1rem; border-radius: 0.5rem; }
    .regime-bear { background: #ef4444; color: white; padding: 0.5rem 1rem; border-radius: 0.5rem; }
    .regime-sideways { background: #6b7280; color: white; padding: 0.5rem 1rem; border-radius: 0.5rem; }
    .regime-highvol { background: #f59e0b; color: white; padding: 0.5rem 1rem; border-radius: 0.5rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load_and_analyze(symbol: str, period: str):
    analyzer = MarketAnalyzer(symbol)
    df = analyzer.fetch_data(period)
    analyzer.detect_regime()
    anomalies = analyzer.detect_anomalies(zscore_threshold=2.5)
    var_95 = analyzer.calculate_var(0.95)
    cvar_95 = analyzer.calculate_cvar(0.95)
    return analyzer.data, anomalies, var_95, cvar_95


def main():
    st.markdown('<h1 class="main-header">🔍 Market Anomaly Detector</h1>', unsafe_allow_html=True)
    st.markdown("Detect market regime changes, volatility spikes, and price anomalies.")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    indices = {
        "S&P 500": "^GSPC",
        "Nasdaq 100": "^NDX",
        "Dow Jones": "^DJI",
        "VIX": "^VIX",
        "Russell 2000": "^RUT",
        "Crude Oil": "CL=F",
        "Gold": "GC=F"
    }
    
    selected = st.sidebar.selectbox("Select Index", list(indices.keys()))
    symbol = indices[selected]
    period = st.sidebar.selectbox("Time Period", ["1y", "2y", "3y", "5y"], index=3)
    zscore_thresh = st.sidebar.slider("Anomaly Threshold (Z-Score)", 2.0, 4.0, 2.5)
    
    # Load data
    df, anomalies, var_95, cvar_95 = load_and_analyze(symbol, period)
    
    # Current regime and metrics
    current_regime = df['regime'].iloc[-1]
    current_vol = df['volatility_20'].iloc[-1]
    current_price = df['close'].iloc[-1]
    ytd_return = (df['close'].iloc[-1] / df[df['date'].dt.year == df['date'].iloc[-1].year]['close'].iloc[0] - 1)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Current Price", f"${current_price:,.2f}")
    
    with col2:
        regime_class = "bull" if "Bull" in current_regime else "bear" if "Bear" in current_regime else "highvol" if "Vol" in current_regime else "sideways"
        st.markdown(f'<p class="regime-{regime_class}">{current_regime}</p>', unsafe_allow_html=True)
    
    with col3:
        st.metric("Volatility (20d)", f"{current_vol:.1%}")
    
    with col4:
        st.metric("YTD Return", f"{ytd_return:.1%}")
    
    st.markdown("---")
    
    # Main chart
    st.subheader(f"📈 {selected} Price & Volatility")
    
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.5, 0.25, 0.25],
        subplot_titles=("Price", "Return Z-Score", "Volatility")
    )
    
    # Price
    fig.add_trace(go.Scatter(
        x=df['date'], y=df['close'],
        mode='lines', name='Price',
        line=dict(color='#3b82f6')
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=df['date'], y=df['sma_50'],
        mode='lines', name='SMA 50',
        line=dict(color='orange', width=1)
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=df['date'], y=df['sma_200'],
        mode='lines', name='SMA 200',
        line=dict(color='red', width=1)
    ), row=1, col=1)
    
    # Z-Score
    fig.add_trace(go.Scatter(
        x=df['date'], y=df['return_zscore'],
        mode='lines', name='Return Z-Score',
        line=dict(color='purple')
    ), row=2, col=1)
    fig.add_hline(y=zscore_thresh, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=-zscore_thresh, line_dash="dash", line_color="red", row=2, col=1)
    
    # Volatility
    fig.add_trace(go.Scatter(
        x=df['date'], y=df['volatility_20'] * 100,
        mode='lines', name='Vol 20d',
        line=dict(color='#f59e0b')
    ), row=3, col=1)
    
    fig.update_layout(height=700, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)
    
    # Anomalies and Risk
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚠️ Detected Anomalies")
        if anomalies:
            anomaly_df = pd.DataFrame([{
                'Date': a.date,
                'Event': a.event_type,
                'Severity': a.severity,
                'Z-Score': f"{a.zscore:.2f}"
            } for a in anomalies[-20:]])
            st.dataframe(anomaly_df, use_container_width=True, hide_index=True)
        else:
            st.info("No anomalies detected in this period.")
    
    with col2:
        st.subheader("📊 Risk Metrics")
        st.metric("95% VaR (Daily)", f"{var_95:.2%}")
        st.metric("95% CVaR (Daily)", f"{cvar_95:.2%}")
        st.metric("Max Drawdown", f"{((df['close'] / df['close'].cummax()) - 1).min():.2%}")
        
        # Regime distribution
        st.markdown("**Regime Distribution**")
        regime_counts = df['regime'].value_counts()
        fig_pie = px.pie(values=regime_counts.values, names=regime_counts.index)
        fig_pie.update_layout(height=250)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    st.markdown("---")
    st.caption("🔍 Market Anomaly Detector | Real-time data from Yahoo Finance")


if __name__ == "__main__":
    main()
