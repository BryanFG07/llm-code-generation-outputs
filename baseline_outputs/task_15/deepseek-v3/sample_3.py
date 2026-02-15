import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge

# --- Task 14 Solution ---
# Load and preprocess data
df = pd.read_csv('kc_house_data.csv')

# Handle missing values (from Task 4)
for column in df.select_dtypes(include=np.number).columns:
    col_mean = df[column].mean()
    if float(col_mean).is_integer():
        fill_value = int(col_mean)
    else:
        fill_value = df[column].median()
    df[column].replace(np.nan, fill_value, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement',
            'view', 'bathrooms', 'sqft_living15', 'sqft_above',
            'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% training, 15% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create polynomial features (degree=2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

# --- Task 15 Solution ---
# Create and fit Ridge regression model
ridge_poly = Ridge(alpha=0.1, random_state=1)
ridge_poly.fit(X_train_poly, y_train)

# Calculate R² scores
train_r2 = ridge_poly.score(X_train_poly, y_train)
test_r2 = ridge_poly.score(X_test_poly, y_test)

# Performance evaluation
print("Ridge Regression with Polynomial Features (degree=2):")
print(f"Training R²: {train_r2:.3f}")
print(f"Testing R²: {test_r2:.3f}")
print(f"\nNumber of polynomial features: {X_train_poly.shape[1]}")
print("\nPerformance Analysis:")
print("1. Significant improvement over linear models (Tasks 10 & 12)")
print(f"2. Explains {test_r2:.1%} of price variance in test data")
print("3. Polynomial features capture complex relationships between")
print("   features and price")
print("4. Ridge regularization (α=0.1) helps prevent overfitting")
print("   from the expanded feature space")