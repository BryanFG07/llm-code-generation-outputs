import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Load and clean data (from Task 4)
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(include=['int64','float64']).columns:
    if df[column].isna().any():
        if df[column].mean() == int(df[column].mean()):
            df[column].replace(np.nan, df[column].mean(), inplace=True)
        else:
            df[column].replace(np.nan, df[column].median(), inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% training, 15% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Standardize the data first
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create polynomial features transformer (degree=2)
poly = PolynomialFeatures(degree=2, include_bias=False)

# Transform training and test data
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

# Print shapes to verify transformation
print(f"Original training shape: {X_train_scaled.shape}")
print(f"Polynomial training shape: {X_train_poly.shape}")
print(f"\nOriginal test shape: {X_test_scaled.shape}")
print(f"Polynomial test shape: {X_test_poly.shape}")