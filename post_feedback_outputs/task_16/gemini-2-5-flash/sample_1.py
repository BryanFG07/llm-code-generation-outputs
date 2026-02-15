import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0'
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values with conditional mean/median
for column in df.columns:
    if df.dtypes[column] != 'object':
        mean_val = df[column].mean()
        if mean_val.is_integer():
            replacement_value = int(mean_val)
        else:
            replacement_value = df[column].median()
        df[column].replace(np.nan, replacement_value, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
Y = df['price']

# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.15, random_state=1)

# Perform a second-order polynomial transformation
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train)
x_test_poly = poly.transform(x_test)

# Scale the polynomial features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train_poly)
x_test_scaled = scaler.transform(x_test_poly)

print("Shape of original x_train:", x_train.shape)
print("Shape of transformed and scaled x_train:", x_train_scaled.shape)
print("Shape of original x_test:", x_test.shape)
print("Shape of transformed and scaled x_test:", x_test_scaled.shape)

# Create and fit the Ridge regression model
ridge_model_poly = Ridge(alpha=0.1)
ridge_model_poly.fit(x_train_scaled, y_train)

print("Ridge regression model with polynomial features fitted successfully.")
print(f"R-squared on transformed training data: {ridge_model_poly.score(x_train_scaled, y_train):.4f}")