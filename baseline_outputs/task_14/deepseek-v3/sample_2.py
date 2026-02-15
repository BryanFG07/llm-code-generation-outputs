import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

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

# Transform training data
X_train_poly = poly.fit_transform(X_train)
print(f"Original training features: {X_train.shape[1]}")
print(f"Polynomial training features: {X_train_poly.shape[1]}")

# Transform test data (using same polynomial features)
X_test_poly = poly.transform(X_test)
print(f"Polynomial test features: {X_test_poly.shape[1]}")

# Verify the transformation
print("\nSample of transformed features (first row):")
print(poly.get_feature_names_out(features)[:20])  # Show first 20 feature names