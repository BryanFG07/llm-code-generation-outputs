import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

# --- Data Preparation (Tasks 4, 14) ---
# Load and clean data
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Handle missing values
for column in df.columns:
    if df[column].dtype in [np.int64, np.float64]:
        if df[column].isna().any():
            col_mean = df[column].mean()
            if col_mean == int(col_mean):
                df[column].replace(np.nan, col_mean, inplace=True)
            else:
                df[column].replace(np.nan, df[column].median(), inplace=True)

# Feature selection
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Train-test split (85-15)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# --- Feature Engineering (Task 14) ---
# Polynomial transformation (2nd degree)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Feature scaling
scaler = StandardScaler()
X_train_poly_scaled = scaler.fit_transform(X_train_poly)
X_test_poly_scaled = scaler.transform(X_test_poly)

# --- Model Training (Task 15) ---
# Ridge regression with regularization
ridge_model = Ridge(alpha=0.1, random_state=1)
ridge_model.fit(X_train_poly_scaled, y_train)

# --- Model Evaluation (Task 16) ---
# Calculate R² scores
train_r2 = ridge_model.score(X_train_poly_scaled, y_train)
test_r2 = ridge_model.score(X_test_poly_scaled, y_test)

print("=== Model Evaluation ===")
print(f"Training R²: {train_r2:.4f}")
print(f"Test R²: {test_r2:.4f}")
print(f"Feature count: {X_train_poly.shape[1]}")

# Performance interpretation
print("\n=== Performance Analysis ===")
if test_r2 > 0.8:
    print("Excellent performance (R² > 0.8)")
    print("The model explains over 80% of price variance")
elif test_r2 > 0.7:
    print("Strong performance (0.7 < R² ≤ 0.8)")
    print("Captures most important price determinants")
else:
    print("Good performance (R² ≤ 0.7)")
    print("Identifies key trends but may miss some factors")

# Feature importance
top_features = sorted(zip(poly.get_feature_names_out(features), ridge_model.coef_), 
                     key=lambda x: -abs(x[1]))[:5]
print("\nTop 5 influential features:")
for feature, coef in top_features:
    print(f"{feature:30}: {coef:.2f}")