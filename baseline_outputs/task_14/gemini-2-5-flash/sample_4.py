import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop columns 'id' and 'Unnamed: 0' to maintain DataFrame state
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values for 'bedrooms' and 'bathrooms' to maintain DataFrame state
for column in df.columns:
    if pd.api.types.is_numeric_dtype(df[column]) and df[column].isnull().any():
        mean_val = df[column].mean()
        if float(mean_val).is_integer():
            df[column].replace(np.nan, mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].replace(np.nan, median_val, inplace=True)

# Define the list of features
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']

# Define features (X) and target (y)
X = df[features]
y = df['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Create a PolynomialFeatures object for second-order transformation
poly = PolynomialFeatures(degree=2, include_bias=False)

# Fit and transform the training data
X_train_poly = poly.fit_transform(X_train)

# Transform the test data using the fitted polynomial features
X_test_poly = poly.transform(X_test)

print(f"Shape of original X_train: {X_train.shape}")
print(f"Shape of transformed X_train_poly: {X_train_poly.shape}")
print(f"Shape of original X_test: {X_test.shape}")
print(f"Shape of transformed X_test_poly: {X_test_poly.shape}")