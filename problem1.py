import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib # Used to save the model
import warnings

warnings.filterwarnings('ignore')

print("--- [1] Loading Data ---")
try:
    data = pd.read_csv('creditcard.csv')
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Error: 'creditcard.csv' not found.")
    print("Please make sure 'creditcard.csv' is in the same folder as this script.")
    exit()

print("--- [2] Preprocessing Data ---")
# Scale 'Amount' and 'Time'
scaler = StandardScaler()
data['Scaled_Amount'] = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))
data['Scaled_Time'] = scaler.fit_transform(data['Time'].values.reshape(-1, 1))
data = data.drop(['Time', 'Amount'], axis=1)

# Define Features (X) and Target (y)
X = data.drop('Class', axis=1)
y = data['Class']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("--- [3] Training RandomForest Model ---")
# RandomForest is a powerful model for this
# class_weight='balanced_subsample' is key for imbalanced data
model = RandomForestClassifier(
    n_estimators=100, 
    class_weight='balanced_subsample', 
    random_state=42, 
    n_jobs=-1 # Use all available CPU cores
)

model.fit(X_train, y_train)
print("Model trained successfully.")

print("--- [4] Evaluating Model ---")
y_pred = model.predict(X_test)

print("\n**Confusion Matrix:**")
print(confusion_matrix(y_test, y_pred))

print("\n**Classification Report (This is what matters!):**")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))

print("--- [5] Saving Model ---")
# Save the trained model to a file
model_filename = 'fraud_model.joblib'
joblib.dump(model, model_filename)

print(f"\nSUCCESS: Model saved as '{model_filename}'")
print("You can now run the Streamlit app!")