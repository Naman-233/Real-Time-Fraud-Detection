import streamlit as st
import joblib
import pandas as pd
import time
import os
from sklearn.preprocessing import StandardScaler  # <-- THIS IS THE FIX

# --- Page Configuration ---
st.set_page_config(
    page_title="Live Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

# --- Load Model ---
# Get the absolute path to the folder containing this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Join that path with the model filename
MODEL_PATH = os.path.join(BASE_DIR, 'fraud_model.joblib')

try:
    model = joblib.load(MODEL_PATH)
    st.success("Fraud detection model loaded successfully! 🛡️")
except FileNotFoundError:
    st.error(f"Model file 'fraud_model.joblib' not found! Looked in: {MODEL_PATH}")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# --- Load Data for Simulation ---
# Join the base path with the CSV filename
CSV_PATH = os.path.join(BASE_DIR, 'creditcard.csv')

try:
    # Read the file using the full, correct path
    full_data = pd.read_csv(CSV_PATH)
    st.info("Simulation data (creditcard.csv) loaded successfully. Ready to simulate.")
    
except FileNotFoundError:
    st.error(f"'creditcard.csv' not found for simulation data. Looked in: {CSV_PATH}")
    # Don't stop the app; just disable the simulation part
    full_data = None
except Exception as e:
    st.error(f"Error loading simulation data: {e}")
    full_data = None


# --- App Layout ---
st.title("Real-Time Fraud Detection (SOC Dashboard) 🕵️‍♂️")

# Get feature names from the model
try:
    feature_names = model.feature_names_in_
except AttributeError:
    # Fallback if model doesn't have feature_names_in_
    st.warning("Could not automatically get feature names. Using V1-V28 + Scaled_Amount/Time.")
    feature_names = [f'V{i}' for i in range(1, 29)] + ['Scaled_Amount', 'Scaled_Time']

st.header("Manual Transaction Check")
st.write("Enter the 30 transaction features to check for fraud.")

# Create input fields for all features
with st.expander("Click to enter transaction data"):
    input_data = {}
    cols = st.columns(5)
    for i, feature in enumerate(feature_names):
        # Use a consistent key for state
        input_data[feature] = cols[i % 5].number_input(feature, value=0.0, step=0.1, format="%.2f", key=f"manual_{feature}")

if st.button("Check Transaction"):
    # Convert input data to DataFrame
    input_df = pd.DataFrame([input_data])
    # Ensure column order matches model's expectations
    input_df = input_df[feature_names]
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    if prediction == 1:
        st.error(f"**ALERT!** Prediction: **FRAUD** (Confidence: {probability[1]:.2%})")
    else:
        st.success(f"Prediction: **NORMAL** (Confidence: {probability[0]:.2%})")

st.divider()

# --- Live Simulation ---
st.header("Live Transaction Feed (Simulation)")

if full_data is not None:
    st.write("This simulates a live feed of transactions being checked by the model.")

    if st.button("Start Simulation"):
        log_placeholder = st.empty()
        alert_placeholder = st.empty()
        
        # Use a small, random sample from the full data for the simulation
        simulator_data = full_data.sample(n=1000, random_state=42)
        
        # Pre-process this sample data just like the training data
        scaler = StandardScaler() # <-- THIS LINE WAS CAUSING THE ERROR
        # Create a copy to avoid SettingWithCopyWarning
        simulator_data_processed = simulator_data.copy()
        simulator_data_processed['Scaled_Amount'] = scaler.fit_transform(simulator_data['Amount'].values.reshape(-1, 1))
        simulator_data_processed['Scaled_Time'] = scaler.fit_transform(simulator_data['Time'].values.reshape(-1, 1))
        
        # Get the features for prediction
        simulator_features = simulator_data_processed[feature_names]
        # Get the actual labels to compare
        simulator_labels = simulator_data['Class']

        log_text = ""
        fraud_count = 0

        for (index, row), actual_label in zip(simulator_features.iterrows(), simulator_labels):
            transaction_df = pd.DataFrame([row])
            prediction = model.predict(transaction_df)[0]
            
            if prediction == 1:
                fraud_count += 1
                # THIS IS A FRAUD ALERT
                alert_placeholder.error(f"**FRAUD ALERT!** (Tx: {index}) Flagged as FRAUD. (Actual: {'FRAUD' if actual_label == 1 else 'NORMAL'}) | Total Alerts: {fraud_count}")
                log_text += f"[ALERT] Tx {index} flagged as FRAUD.\n"
            else:
                # This is a normal transaction
                log_text += f"[OK] Tx {index} checked as NORMAL.\n"
            
            log_placeholder.code(log_text.splitlines()[-20:], height=300) # Show last 20 logs
            
            time.sleep(0.2) # Pause to simulate real-time
            
        alert_placeholder.success(f"Simulation finished. Total transactions: 1000. Total alerts: {fraud_count}")
else:
    st.warning("Simulation disabled because 'creditcard.csv' could not be loaded.")