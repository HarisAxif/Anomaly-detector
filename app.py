import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(page_title="BMS Anomaly Detection", page_icon="🔋", layout="wide")

# Title
st.title("🔋 BMS Anomaly Detection System")
st.markdown("Upload your BMS data file to detect anomalies using machine learning.")

# =====================================================
# LOAD TRAINED MODEL
# =====================================================
@st.cache_resource
def load_model():
    try:
        scaler = joblib.load('scaler.pkl')
        model = joblib.load('random_forest_model.pkl')
        return scaler, model
    except FileNotFoundError:
        st.error("❌ Model files not found! Please run create_model.py first to train the model.")
        st.stop()

scaler, model = load_model()

# =====================================================
# REQUIRED FEATURES
# =====================================================
REQUIRED_FEATURES = [
    'voltage_v', 'current_a', 'soc_pct', 'max_cell_mv',
    'min_cell_mv', 'cell_diff_mv', 'max_temp_c', 'min_temp_c',
    'avg_temp_c', 'discharge_time_h', 'charge_mos', 'discharge_mos',
    'alarm_flags', 'soc_normalized', 'c_rate', 'cell_diff_ratio',
    'voltage_ratio', 'temp_deviation', 'charging'
]

# =====================================================
# FUNCTION TO PREDICT ANOMALIES
# =====================================================
def predict_anomalies_from_df(df):
    """
    Predict anomalies for the dataframe
    """
    # Check if all required features are present
    missing_features = [f for f in REQUIRED_FEATURES if f not in df.columns]
    if missing_features:
        st.error(f"❌ Missing features: {missing_features}")
        return None

    # Select only required features
    X = df[REQUIRED_FEATURES]

    # Handle missing values
    if X.isnull().sum().sum() > 0:
        st.warning(f"⚠️ Filling {X.isnull().sum().sum()} missing values with mean")
        X = X.fillna(X.mean())

    # Scale the data
    X_scaled = scaler.transform(X)

    # Make predictions
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)

    # Create results DataFrame
    results = df.copy()
    results['Prediction'] = ['Anomaly' if p == 1 else 'Normal' for p in predictions]
    results['Anomaly_Probability'] = probabilities[:, 1]
    results['Normal_Probability'] = probabilities[:, 0]
    results['Confidence'] = np.max(probabilities, axis=1)

    return results

# =====================================================
# FILE UPLOAD
# =====================================================
uploaded_file = st.file_uploader("Choose a BMS data file (CSV or Excel)", type=['csv', 'xlsx', 'xls'])

if uploaded_file is not None:
    # Load the file
    try:
        if uploaded_file.name.lower().endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success(f"✅ Loaded file: {uploaded_file.name}")
        st.write(f"**Rows:** {len(df)}, **Columns:** {len(df.columns)}")

        # Process predictions
        results = predict_anomalies_from_df(df)

        if results is not None:
            # =====================================================
            # DISPLAY RESULTS
            # =====================================================

            # Summary statistics
            anomaly_count = (results['Prediction'] == 'Anomaly').sum()
            normal_count = (results['Prediction'] == 'Normal').sum()
            total_samples = len(results)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Samples", total_samples)
            with col2:
                st.metric("Normal", f"{normal_count} ({normal_count/total_samples*100:.1f}%)")
            with col3:
                st.metric("Anomalies", f"{anomaly_count} ({anomaly_count/total_samples*100:.1f}%)")

            # =====================================================
            # GRAPHS
            # =====================================================

            st.header("📊 Visual Analysis")

            # Bar chart for Normal vs Anomalies
            fig1, ax1 = plt.subplots(figsize=(8, 6))
            categories = ['Normal', 'Anomaly']
            counts = [normal_count, anomaly_count]
            colors = ['#4CAF50', '#F44336']
            ax1.bar(categories, counts, color=colors)
            ax1.set_title('Prediction Distribution', fontsize=16, fontweight='bold')
            ax1.set_ylabel('Number of Samples', fontsize=12)
            ax1.grid(axis='y', alpha=0.3)

            # Add value labels on bars
            for i, v in enumerate(counts):
                ax1.text(i, v + max(counts)*0.01, str(v), ha='center', fontweight='bold')

            st.pyplot(fig1)

            # Line chart for Anomaly Probability over cycles
            fig2, ax2 = plt.subplots(figsize=(12, 6))
            cycles = range(1, len(results) + 1)
            anomaly_probs = results['Anomaly_Probability']

            ax2.plot(cycles, anomaly_probs, color='#2196F3', linewidth=2, label='Anomaly Probability')
            ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Threshold (0.5)')

            # Highlight anomalies
            anomaly_indices = results[results['Prediction'] == 'Anomaly'].index
            ax2.scatter([i+1 for i in anomaly_indices], anomaly_probs.iloc[anomaly_indices],
                       color='red', s=50, zorder=5, label='Detected Anomalies')

            ax2.set_title('Anomaly Probability Over Cycles', fontsize=16, fontweight='bold')
            ax2.set_xlabel('Cycle Number', fontsize=12)
            ax2.set_ylabel('Anomaly Probability', fontsize=12)
            ax2.legend()
            ax2.grid(alpha=0.3)

            st.pyplot(fig2)

            # Confidence distribution
            fig3, ax3 = plt.subplots(figsize=(10, 6))
            confidence_normal = results[results['Prediction'] == 'Normal']['Confidence']
            confidence_anomaly = results[results['Prediction'] == 'Anomaly']['Confidence']

            ax3.hist([confidence_normal, confidence_anomaly], bins=20, alpha=0.7,
                    label=['Normal', 'Anomaly'], color=['#4CAF50', '#F44336'])
            ax3.set_title('Prediction Confidence Distribution', fontsize=16, fontweight='bold')
            ax3.set_xlabel('Confidence Score', fontsize=12)
            ax3.set_ylabel('Frequency', fontsize=12)
            ax3.legend()
            ax3.grid(alpha=0.3)

            st.pyplot(fig3)

            # =====================================================
            # DETAILED RESULTS TABLE
            # =====================================================

            st.header("📋 Detailed Predictions")

            # Show first few rows
            st.dataframe(results[['Prediction', 'Anomaly_Probability', 'Normal_Probability', 'Confidence']].head(20))

            if len(results) > 20:
                st.info(f"Showing first 20 rows out of {len(results)}. Download the full results below.")

            # Download button
            csv = results.to_csv(index=False)
            st.download_button(
                label="📥 Download Full Results as CSV",
                data=csv,
                file_name=f"{uploaded_file.name.replace('.xlsx', '').replace('.csv', '')}_results.csv",
                mime='text/csv'
            )

    except Exception as e:
        st.error(f"❌ Error processing file: {e}")

else:
    st.info("👆 Please upload a BMS data file to get started.")

# =====================================================
# SIDEBAR INFO
# =====================================================
st.sidebar.header("ℹ️ About")
st.sidebar.markdown("""
This app uses a trained Random Forest model to detect anomalies in BMS (Battery Management System) data.

**Features analyzed:**
- Voltage, Current, SOC
- Cell voltages and differences
- Temperature metrics
- Charging parameters
- And more...

**Detection capabilities:**
- High current anomalies
- Cell overvoltage issues
- Temperature problems
- SOC abnormalities
""")

st.sidebar.header("🔧 Model Info")
st.sidebar.markdown("""
- **Algorithm:** Random Forest Classifier
- **Features:** 19 BMS parameters
- **Training:** Balanced for anomaly detection
""")