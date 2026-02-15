import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# --- Data Loading & Preprocessing (Task 4) ---
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Handle missing values (Task 4 logic)
for col in df.select_dtypes(include=['int64', 'float64']).columns:
    if pd.api.types.is_integer_dtype(df[col]) or df[col].mean().is_integer():
        fill_val = int(df[col].mean())
    else:
        fill_val = df[col].median()
    df[col].fillna(fill_val, inplace=True)

# --- Define Features & Split Data (Task 12/14) ---
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# --- Task 14: Polynomial Transformation ---
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# --- Task 15: Ridge Regression (α=0.1) ---
ridge_poly = Ridge(alpha=0.1)
ridge_poly.fit(X_train_poly, y_train)

# --- Task 16: R² Evaluation on Test Data ---
test_r2 = ridge_poly.score(X_test_poly, y_test)
print(f"Test R² (Polynomial + Ridge): {test_r2:.3f}")