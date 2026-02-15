import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

# Load and clean data (as per Task 4)
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.columns:
    if df[column].dtype in [np.int64, np.float64]:
        if df[column].isna().any():
            col_mean = df[column].mean()
            if col_mean == int(col_mean):
                df[column].replace(np.nan, col_mean, inplace=True)
            else:
                df[column].replace(np.nan, df[column].median(), inplace=True)

# Prepare features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% training, 15% test) with random seed 1 (Task 14)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Polynomial transformation (Task 14 solution)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Standardization (Task 14 continuation)
scaler = StandardScaler()
X_train_poly_scaled = scaler.fit_transform(X_train_poly)
X_test_poly_scaled = scaler.transform(X_test_poly)

# Create and fit Ridge regression (Task 15 solution)
ridge_model = Ridge(alpha=0.1, random_state=1)
ridge_model.fit(X_train_poly_scaled, y_train)

# Evaluate model
train_score = ridge_model.score(X_train_poly_scaled, y_train)
test_score = ridge_model.score(X_test_poly_scaled, y_test)
print(f"Training R²: {train_score:.4f}")
print(f"Test R²: {test_score:.4f}")
print(f"Number of polynomial features: {X_train_poly.shape[1]}")

# Feature importance analysis
top_features_idx = np.argsort(-abs(ridge_model.coef_))[:5]
print("\nTop 5 most influential polynomial features:")
for idx in top_features_idx:
    feature_name = poly.get_feature_names_out(features)[idx]
    print(f"{feature_name:30}: coef = {ridge_model.coef_[idx]:.2f}")