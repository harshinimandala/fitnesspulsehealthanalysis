# ============================================================
# 🩺 FitPulse Milestone 1 – Data Generation, Preprocessing & Visualization
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime, timedelta

def run_milestone1():
    # ----------------------------------------
    # ✅ FUNCTION for pipeline integration
    # ----------------------------------------
    def create_sample_data(num_rows=10000):
        """Generate synthetic health data and return as DataFrame"""
        np.random.seed(42)
        timestamps = pd.date_range(datetime.now() - timedelta(days=7), periods=num_rows, freq="min")

        heart_rate = np.random.normal(75, 10, num_rows).clip(45, 160)
        steps = np.random.randint(0, 500, num_rows)
        sleep_duration = np.random.normal(420, 60, num_rows).clip(180, 720)
        calories = (steps * 0.05 + heart_rate * 0.15).clip(100, 900)

        df = pd.DataFrame({
            "timestamp": timestamps,
            "heart_rate": heart_rate,
            "steps": steps,
            "sleep_duration": sleep_duration,
            "calories": calories
        })
        return df


    # ----------------------------------------
    # 🚀 STREAMLIT APP
    # ----------------------------------------
    st.set_page_config(page_title="FitPulse Milestone 1", layout="wide")
    st.title("🏥 FitPulse – Milestone 1: Data Generation & Preprocessing")

    # ======================================================
    # 🔹 SIDEBAR – DATA OPTIONS
    # ======================================================
    st.sidebar.header("📂 Data Options")
    data_option = st.sidebar.radio(
        "Choose Data Source:",
        ["📊 Generate Sample Data (10,000 Rows)", "📁 Upload CSV"]
    )

    # ======================================================
    # 🔹 LOAD OR GENERATE DATA
    # ======================================================
    if data_option == "📁 Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload your fitness data CSV", type=["csv"])
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            df.columns = [c.strip().lower() for c in df.columns]
            if "timestamp" not in df.columns:
                st.error("⚠️ The CSV must have a 'timestamp' column.")
                st.stop()
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            st.success("✅ Data uploaded successfully!")
        else:
            st.warning("Please upload a CSV file to continue.")
            st.stop()
    else:
        st.sidebar.subheader("⚙️ Sample Data Generation Settings")
        num_rows = st.sidebar.slider("Number of Records", 5000, 20000, 10000, step=1000)
        df = create_sample_data(num_rows)
        st.success(f"✅ Generated {num_rows} synthetic fitness records successfully!")

    # ======================================================
    # 🔹 SAVE DATA FOR NEXT MILESTONES
    # ======================================================
    df.to_csv("fitpulse_generated_data.csv", index=False)
    st.sidebar.success("💾 Data saved as fitpulse_generated_data.csv for next milestones")

    # ======================================================
    # 🔹 DOWNLOAD OPTION
    # ======================================================
    st.sidebar.header("⬇️ Download Data")
    csv = df.to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        label="Download Generated Data as CSV",
        data=csv,
        file_name="fitpulse_generated_data.csv",
        mime="text/csv",
    )

# =======================================================
# 🧹 STEP 1: DATA CLEANING
# ======================================================
    st.header("🧩 Step 1: Data Cleaning & Preprocessing")
    df = df.drop_duplicates().fillna(method="ffill").fillna(method="bfill")
    st.subheader("Cleaned Data Preview (First 10 Rows)")
    st.dataframe(df.head(10))

    # ======================================================
    # 📊 STEP 2: DESCRIPTIVE STATISTICS
    # ======================================================
    st.header("📊 Step 2: Descriptive Statistics")
    st.write("### Basic Summary Statistics")
    st.dataframe(df.describe())

    st.write("### Correlation Matrix")
    corr = df.corr(numeric_only=True)
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", title="Correlation Between Health Metrics")
    st.plotly_chart(fig_corr, use_container_width=True)

    # ======================================================
    # 📈 STEP 3: VISUALIZATIONS
    # ======================================================
    st.header("📈 Step 3: Health Data Visualization")
    col1, col2 = st.columns(2)

    with col1:
        st.write("### Heart Rate Over Time")
        fig1 = px.line(df.head(1000), x="timestamp", y="heart_rate", title="Heart Rate Trend", color_discrete_sequence=["red"])
        st.plotly_chart(fig1, use_container_width=True)

        st.write("### Sleep Duration Over Time")
        fig2 = px.line(df.head(1000), x="timestamp", y="sleep_duration", title="Sleep Duration Trend", color_discrete_sequence=["purple"])
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.write("### Steps Over Time")
        fig3 = px.line(df.head(1000), x="timestamp", y="steps", title="Steps Trend", color_discrete_sequence=["green"])
        st.plotly_chart(fig3, use_container_width=True)

        st.write("### Calories Burned Over Time")
        fig4 = px.line(df.head(1000), x="timestamp", y="calories", title="Calories Burned Trend", color_discrete_sequence=["orange"])
        st.plotly_chart(fig4, use_container_width=True)

    # ======================================================
    # 📋 STEP 4: SUMMARY
    # ======================================================
    st.header("📋 Step 4: Summary")
    st.markdown("""
    - Automatically generated **synthetic fitness dataset** of up to 20,000 records.
    - Includes key metrics: **Heart Rate**, **Steps**, **Sleep Duration**, and **Calories Burned**.
    - Performed **data cleaning** by removing duplicates and handling missing values.
    - Displayed **summary statistics** and **correlation matrix** for data insights.
    - Visualized time-based health trends for better understanding.
    """)

    st.success("✅ Milestone 1 Completed Successfully!")
    return df