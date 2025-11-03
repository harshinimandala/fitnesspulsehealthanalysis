import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
from sklearn.ensemble import IsolationForest

# --------------------------------------------------------
# 🧩 Utility: Load data automatically from Milestone 2
# --------------------------------------------------------
def load_data():
    default_file = "fitpulse_milestone2_results.csv"
    if os.path.exists(default_file):
        st.success("✅ Found data from Milestone 2. Loaded automatically.")
        return pd.read_csv(default_file, parse_dates=["timestamp"])
    else:
        st.warning("⚠️ Milestone 2 data not found. Please upload CSV manually.")
        uploaded_file = st.file_uploader("Upload your Milestone 2 CSV", type=["csv"])
        if uploaded_file:
            return pd.read_csv(uploaded_file, parse_dates=["timestamp"])
        else:
            st.stop()

# --------------------------------------------------------
# 🧩 Anomaly Detection Methods
# --------------------------------------------------------
def zscore_anomaly(df, column, threshold=3):
    df = df.copy()
    if df[column].isnull().all():
        df["zscore_anomaly"] = 0
        return df
    df["zscore"] = (df[column] - df[column].mean()) / df[column].std()
    df["zscore_anomaly"] = np.where(np.abs(df["zscore"]) > threshold, 1, 0)
    return df

def iqr_anomaly(df, column):
    df = df.copy()
    if df[column].isnull().all():
        df["iqr_anomaly"] = 0
        return df
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df["iqr_anomaly"] = np.where((df[column] < lower) | (df[column] > upper), 1, 0)
    return df

def isolationforest_anomaly(df, column):
    df = df.copy()
    clean = df[[column]].replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        st.warning(f"⚠️ Not enough data for Isolation Forest on {column}. Skipping this method.")
        df["iforest_anomaly"] = 0
        return df
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(clean)
    preds = model.predict(df[[column]].fillna(df[column].mean()))
    df["iforest_anomaly"] = np.where(preds == -1, 1, 0)
    return df

# --------------------------------------------------------
# 🧩 Alert System
# --------------------------------------------------------
def generate_alerts(df, column):
    alerts = []
    mean_val = df[column].mean()
    std_val = df[column].std() if df[column].std() != 0 else 1

    for i, row in df.iterrows():
        if row["zscore_anomaly"] == 1 or row["iqr_anomaly"] == 1 or row["iforest_anomaly"] == 1:
            if row[column] > mean_val + 2 * std_val:
                reason = f"{column.replace('_',' ').title()} unusually high."
            elif row[column] < mean_val - 2 * std_val:
                reason = f"{column.replace('_',' ').title()} unusually low."
            else:
                reason = f"Abnormal pattern detected in {column}."
            alerts.append(reason)
        else:
            alerts.append("Normal range.")
    df["alert_reason"] = alerts
    df["alert_flag"] = np.where(df["alert_reason"] != "Normal range.", 1, 0)
    return df

# --------------------------------------------------------
# 🧩 Visualization
# --------------------------------------------------------
def plot_anomalies(df, column, method):
    method_col = f"{method}_anomaly"
    fig = px.scatter(
        df,
        x="timestamp",
        y=column,
        color=df[method_col].astype(str),
        title=f"Anomalies in {column} detected using {method.upper()}",
        labels={method_col: "Anomaly (1=True, 0=False)"},
        color_discrete_map={"0": "blue", "1": "red"},
    )
    return fig

# --------------------------------------------------------
# 🚀 Main Streamlit App
# --------------------------------------------------------
def run_milestone3(forecast_df=None):
    st.set_page_config(page_title="FitPulse Milestone 3", page_icon="🚨", layout="wide")
    st.title("🚨 FitPulse Milestone 3: Smart Anomaly Detection & Alerts")
    st.markdown("Detect health anomalies, trigger alerts, and provide reasons for each abnormal reading.")

    # Load data
    df = load_data()
    st.write("### Data Preview")
    st.dataframe(df.head())

    # Metric
    metric = st.selectbox("Select the metric to analyze", ["heart_rate", "steps", "sleep"])

    # --- Step 1: Detect Anomalies ---
    st.subheader("🔹 Step 1: Detect Anomalies")
    df = zscore_anomaly(df, metric)
    df = iqr_anomaly(df, metric)
    df = isolationforest_anomaly(df, metric)
    df = generate_alerts(df, metric)
    st.success("✅ Anomalies detected and alerts generated.")

    # --- Step 2: Visualization ---
    st.subheader("🔹 Step 2: Visualization")
    method = st.selectbox("Select method for visualization", ["zscore", "iqr", "iforest"])
    fig = plot_anomalies(df, metric, method)
    st.plotly_chart(fig, use_container_width=True)

    # --- Step 3: Alerts Summary ---
    st.subheader("🚨 Step 3: Alerts Summary")
    alert_df = df[df["alert_flag"] == 1][["timestamp", metric, "alert_reason"]]
    if not alert_df.empty:
        st.warning(f"⚠️ {len(alert_df)} anomalies detected for {metric}.")
        st.dataframe(alert_df.head(10))
    else:
        st.success("🎉 No anomalies detected. All readings normal.")

    # --- Step 4: Download Report ---
    st.subheader("📊 Step 4: Download Report")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Full Anomaly Report (with Alerts & Reasons)",
        data=csv,
        file_name="fitpulse_milestone3_alert_report.csv",
        mime="text/csv",
    )

    st.success("Milestone 3 completed successfully ✅")

# --------------------------------------------------------
# Entry Point
# --------------------------------------------------------
if __name__ == "__main__":
    run_milestone3()

    
