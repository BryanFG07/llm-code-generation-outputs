import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

# --- Data Loading & Preprocessing (Task 4) ---
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Handle missing values
for col in df.select_dtypes(include=['int64', 'float64']).columns:
    if pd.api.types.is_integer_dtype(df[col]) or df[col].mean().is_integer():
        fill_val = int(df[col].mean())
    else:
        fill_val = df[col].median()
    df[col].fillna(fill_val, inplace=True)

# --- Define Features & Split Data (85% train, 15% test) ---
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# --- Task 14: Second-Order Polynomial Transformation ---
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# --- Task 15: Ridge Regression with Polynomial Features ---
ridge_poly = Ridge(alpha=0.1)
ridge_poly.fit(X_train_poly, y_train)

# Calculate R² scores
train_r2 = ridge_poly.score(X_train_poly, y_train)
test_r2 = ridge_poly.score(X_test_poly, y_test)
print(f"Training R² (Polynomial + Ridge): {train_r2:.3f}")
print(f"Test R² (Polynomial + Ridge): {test_r2:.3f}")