# ===========================================
# House Price Prediction Project
# ===========================================

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

# Ignore warnings
import warnings
warnings.filterwarnings('ignore')

# ===========================================
# Step 2: Load Dataset
# ===========================================
df = pd.read_csv('train.csv')  # Download from Kaggle: House Prices - Advanced Regression Techniques
print("Dataset shape:", df.shape)
print(df.head())

# ===========================================
# Step 3: Exploratory Data Analysis (EDA)
# ===========================================
print("\nMissing Values:\n", df.isnull().sum().sort_values(ascending=False).head(20))

# Visualize SalePrice distribution
plt.figure(figsize=(8,5))
sns.histplot(df['SalePrice'], kde=True)
plt.title("SalePrice Distribution")
plt.show()

# Correlation heatmap (top correlated features)
corr = df.corr()
top_features = corr['SalePrice'].sort_values(ascending=False).head(10)
plt.figure(figsize=(8,5))
sns.barplot(x=top_features.values, y=top_features.index)
plt.title("Top Features Correlated with SalePrice")
plt.show()

# ===========================================
# Step 4: Handle Missing Values
# ===========================================
# Drop columns with more than 20% missing values
df.dropna(axis=1, thresh=0.8*len(df), inplace=True)

# Fill remaining numeric missing values with median, categorical with mode
for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

print("Missing values after cleaning:", df.isnull().sum().sum())

# ===========================================
# Step 5: Feature Selection
# ===========================================
# Target variable
y = df['SalePrice']
X = df.drop(['SalePrice', 'Id'], axis=1)

# Identify numeric and categorical columns
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

print("Numeric Features:", list(numeric_features))
print("Categorical Features:", list(categorical_features))

# ===========================================
# Step 6: Data Preprocessing Pipeline
# ===========================================
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# ===========================================
# Step 7: Train-Test Split
# ===========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===========================================
# Step 8: Models to Compare
# ===========================================
models = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=10),
    'Lasso': Lasso(alpha=0.001),
    'RandomForest': RandomForestRegressor(n_estimators=200, random_state=42)
}

results = []

for name, model in models.items():
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                ('model', model)])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results.append((name, rmse, r2))
    print(f"{name} -> RMSE: {rmse:.2f}, R²: {r2:.3f}")

# Convert results to DataFrame
results_df = pd.DataFrame(results, columns=['Model', 'RMSE', 'R2'])
print("\nModel Comparison:\n", results_df)

# ===========================================
# Step 9: Hyperparameter Tuning for RandomForest
# ===========================================
rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('model', RandomForestRegressor(random_state=42))])

param_grid = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [10, 20, None]
}

grid_search = GridSearchCV(rf_pipeline, param_grid, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
grid_search.fit(X_train, y_train)

print("\nBest Params:", grid_search.best_params_)
best_model = grid_search.best_estimator_

# Evaluate tuned model
y_pred_best = best_model.predict(X_test)
rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))
r2_best = r2_score(y_test, y_pred_best)
print(f"Tuned RandomForest -> RMSE: {rmse_best:.2f}, R²: {r2_best:.3f}")
