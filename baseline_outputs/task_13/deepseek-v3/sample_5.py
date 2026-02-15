import pandas as pd
import numpy as np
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

# --- Task 12: Ridge Regression Setup ---
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% train, 15% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Fit Ridge regression (α=0.1)
ridge = Ridge(alpha=0.1)
ridge.fit(X_train, y_train)

# --- Task 13: R² Evaluation on Test Data ---
test_r2 = ridge.score(X_test, y_test)
print(f"Test R²: {test_r2:.3f}")  # Expected ~0.67-0.70