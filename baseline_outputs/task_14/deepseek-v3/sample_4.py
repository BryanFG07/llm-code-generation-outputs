import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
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

# Split data (85% training, 15% test) with random seed 1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Create polynomial transformer (degree=2)
poly = PolynomialFeatures(degree=2, include_bias=False)

# Transform training data
X_train_poly = poly.fit_transform(X_train)
print(f"Original training features: {X_train.shape[1]}")
print(f"Polynomial training features: {X_train_poly.shape[1]}")

# Transform test data (using same polynomial features)
X_test_poly = poly.transform(X_test)
print(f"Polynomial test features: {X_test_poly.shape[1]}")

# Standardize the polynomial features
scaler = StandardScaler()
X_train_poly_scaled = scaler.fit_transform(X_train_poly)
X_test_poly_scaled = scaler.transform(X_test_poly)