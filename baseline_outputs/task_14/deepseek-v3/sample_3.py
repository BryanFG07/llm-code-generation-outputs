import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Load and preprocess data (from Task 4)
df = pd.read_csv('kc_house_data.csv')

# Handle missing values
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

# Scale features first
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create polynomial features transformer (degree=2)
poly = PolynomialFeatures(degree=2, include_bias=False)

# Transform training and test data
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

# Output shapes
print("Polynomial Feature Transformation Results:")
print(f"Original training shape: {X_train.shape}")
print(f"Polynomial training shape: {X_train_poly.shape}")
print(f"\nOriginal test shape: {X_test.shape}")
print(f"Polynomial test shape: {X_test_poly.shape}")