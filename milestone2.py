# ============================================================
# 🩺 FitPulse Milestone 2 – Feature Modeling, Forecasting & Clustering
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from prophet import Prophet
from tsfresh.feature_extraction import extract_features
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
import os


# ============================================================
# MAIN FUNCTION CALLED FROM COMBINED APP
# ============================================================
def run_milestone2(input_df=None):
    st.title("📊 FitPulse – Milestone 2: Forecasting & Behavioral Clustering")
    st.markdown("""
    This module performs:
    - Time-series **feature extraction**
    - **Forecasting** health metrics using Prophet
    - **Clustering** user behavior patterns
    """)

    # ----------------------------------------
    # Load data (either from input_df or file)
    # ----------------------------------------
    def load_fitness_data():
        if input_df is not None and not input_df.empty:
            st.success("✅ Using data from Milestone 1 automatically.")
            return input_df
        elif os.path.exists("fitpulse_generated_data.csv"):
            st.info("📂 No direct input, loading data from Milestone 1 CSV.")
            df = pd.read_csv("fitpulse_generated_data.csv")
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df
        else:
            st.warning("⚠️ No data found. Please upload a CSV manually.")
            uploaded_file = st.file_uploader("Upload your fitness CSV", type=["csv"])
            if uploaded_file:
                df = pd.read_csv(uploaded_file)
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                return df
            else:
                st.stop()

    df = load_fitness_data()
    st.subheader("📋 Data Preview")
    st.dataframe(df.head())

    # ----------------------------------------
    # Sidebar options
    # ----------------------------------------
    st.sidebar.header("⚙️ Configuration")
    window = st.sidebar.slider("Feature Extraction Window", 10, 200, 60, step=10)
    forecast_period = st.sidebar.slider("Forecast Period (hours)", 10, 200, 50, step=10)
    cluster_method = st.sidebar.selectbox("Clustering Algorithm", ["kmeans", "dbscan"])
    clusters = st.sidebar.slider("Number of Clusters (for KMeans)", 2, 10, 3)

    # ----------------------------------------
    # Feature Extraction
    # ----------------------------------------
    def extract_time_features(df, column, window):
        df = df.copy().reset_index(drop=True)
        df["window_id"] = (df.index // window).astype(int)
        ts_features = extract_features(
            df[[column, "window_id"]],
            column_id="window_id",
            column_value=column,
            disable_progressbar=True
        )
        return ts_features

    # ----------------------------------------
    # Forecasting
    # ----------------------------------------
    def forecast_trend(df, column, periods=50):
        data = df[["timestamp", column]].rename(columns={"timestamp": "ds", column: "y"})
        model = Prophet(daily_seasonality=True)
        model.fit(data)
        future = model.make_future_dataframe(periods=periods, freq="H")
        forecast = model.predict(future)

        fig = px.line(forecast, x="ds", y="yhat",
                      title=f"{column.capitalize()} Forecast",
                      labels={"ds": "Time", "yhat": column})
        fig.add_scatter(x=data["ds"], y=data["y"], name="Actual", mode="lines")
        return forecast, fig

    # ----------------------------------------
    # Clustering
    # ----------------------------------------
    def perform_clustering(features, method="kmeans", n_clusters=3):
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.dropna(axis=1, how="any")

        if features.empty or features.shape[1] < 2:
            st.error("❌ Not enough valid features for clustering. Try changing window size.")
            st.stop()

        scaler = StandardScaler()
        scaled = scaler.fit_transform(features.fillna(0))

        if method == "kmeans":
            model = KMeans(n_clusters=n_clusters, random_state=42)
        else:
            model = DBSCAN(eps=0.5, min_samples=5)

        labels = model.fit_predict(scaled)
        features["Cluster"] = labels

        fig = px.scatter_3d(
            features.reset_index(),
            x=features.columns[0],
            y=features.columns[1],
            z=features.columns[2] if len(features.columns) > 2 else features.columns[0],
            color=labels.astype(str),
            title=f"Behavior Clustering ({method.upper()})"
        )
        return labels, fig

    # ----------------------------------------
    # Run processing
    # ----------------------------------------
    available_metrics = [col for col in df.columns if col not in ["timestamp"]]
    metric = st.selectbox("Select Metric for Analysis", available_metrics)

    # --- Step 1: Feature Extraction ---
    st.subheader("🔹 Step 1: Feature Extraction")
    features = extract_time_features(df, metric, window)
    st.dataframe(features.head())

    # --- Step 2: Forecasting ---
    st.subheader("🔹 Step 2: Forecasting Trends")
    forecast_df, forecast_fig = forecast_trend(df, metric, forecast_period)
    st.plotly_chart(forecast_fig, use_container_width=True)

    # --- Step 3: Clustering ---
    st.subheader("🔹 Step 3: Behavioral Clustering")
    labels, cluster_fig = perform_clustering(features, cluster_method, clusters)
    st.plotly_chart(cluster_fig, use_container_width=True)

    # --- Step 4: Download ---
    st.subheader("💾 Download Processed Data")
    df["Cluster"] = np.nan
    df.loc[:len(labels) - 1, "Cluster"] = labels[:len(df)]
    df.to_csv("fitpulse_milestone2_results.csv", index=False)
    st.download_button(
        label="⬇️ Download Analyzed Data as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="fitpulse_milestone2_results.csv",
        mime="text/csv",
    )

    st.success("✅ Milestone 2 completed successfully!")

    return df, forecast_df, labels


# ============================================================
# STANDALONE EXECUTION
# ============================================================
if __name__ == "__main__":
    run_milestone2()


