import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# --- Task 14 Solution ---
# Load and clean data (from Task 4)
df = pd.read_csv('kc_house_data.csv')
for column in df.columns:
    if df.dtypes[column] != 'object':
        mean = df[column].mean()
        if mean.is_integer():
            replacement_value = int(mean)
        else:
            replacement_value = df[column].median()
        df[column].replace(np.nan, replacement_value, inplace=True)

# Prepare features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% training, 15% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Create polynomial transformer
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# --- Task 15 Solution ---
# Create preprocessing pipeline with scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)

# Create and fit Ridge regression
ridge = Ridge(alpha=0.1, random_state=1)
ridge.fit(X_train_scaled, y_train)

# Evaluate model
train_score = ridge.score(X_train_scaled, y_train)
test_score = ridge.score(X_test_scaled, y_test)

print("Model Performance:")
print(f"Training R²: {train_score:.4f}")
print(f"Test R²: {test_score:.4f}")
print(f"Number of polynomial features: {X_train_poly.shape[1]}")

# Show important polynomial features
coefs = ridge.coef_
top_features_idx = np.argsort(np.abs(coefs))[-5:]  # Top 5 most important
print("\nTop 5 influential polynomial features:")
for idx in reversed(top_features_idx):
    print(f"{poly.get_feature_names_out(features)[idx]}: {coefs[idx]:.2f}")