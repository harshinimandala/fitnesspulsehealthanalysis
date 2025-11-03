import streamlit as st
import milestone1
import milestone2
import milestone3

# =====================================================
# 🩺 FitPulse Unified Dashboard
# =====================================================
def main():
    st.set_page_config(page_title="FitPulse Unified Dashboard", layout="wide")
    st.title("💪 FitPulse – Unified Health Monitoring Dashboard")

    st.sidebar.header("📘 Select Milestone Module")
    menu = [
        "Milestone 1 - Data Preprocessing",
        "Milestone 2 - Forecasting",
        "Milestone 3 - Anomaly Detection & Alerts"
    ]
    choice = st.sidebar.radio("Choose a module", menu)

    # =====================================================
    # Run Selected Milestone
    # =====================================================
    if choice == "Milestone 1 - Data Preprocessing":
        st.subheader("🏥 Milestone 1: Data Generation & Preprocessing")
        df = milestone1.run_milestone1()
        st.session_state["milestone1_data"] = df
        st.success("✅ Milestone 1 completed. Data stored for next milestones.")

    elif choice == "Milestone 2 - Forecasting":
        if "milestone1_data" not in st.session_state:
            st.warning("⚠️ Please run Milestone 1 first to generate or upload data.")
        else:
            st.subheader("📈 Milestone 2: Health Forecasting")
            df = st.session_state["milestone1_data"]
            forecast_df = milestone2.run_milestone2(df)
            st.session_state["forecast_data"] = forecast_df
            st.success("✅ Forecasting complete. Data ready for anomaly detection.")

    elif choice == "Milestone 3 - Anomaly Detection & Alerts":
        if "forecast_data" not in st.session_state:
            st.warning("⚠️ Please run Milestone 2 first to prepare forecast data.")
        else:
            st.subheader("🚨 Milestone 3: Health Anomaly Detection & Alerts")
            forecast_df = st.session_state["forecast_data"]
            milestone3.run_milestone3(forecast_df)

# =====================================================
# Main Entry Point
# =====================================================
if __name__ == "__main__":
    main()
