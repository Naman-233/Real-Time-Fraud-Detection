# Real-Time Credit Card Fraud Detection

This is a Python project that trains a Machine Learning model (RandomForestClassifier) to detect credit card fraud and presents a live "SOC Dashboard" to simulate real-time monitoring.

## Features
* **`train_model.py`**: Trains a RandomForestClassifier on the imbalanced dataset and saves the model as `fraud_model.joblib`.
* **`app.py`**: A Streamlit web application that:
    * Loads the trained model.
    * Provides a manual check for transactions.
    * Simulates a live feed of transactions and flags potential fraud in real-time.

---

## 🚀 How to Run

**1. Setup**

```bash
# Clone this repository
git clone [YOUR_GITHUB_REPO_URL_HERE]
cd [YOUR_FOLDER_NAME]

# Create a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install streamlit pandas scikit-learn