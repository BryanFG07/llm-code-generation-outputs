import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop initial unnecessary columns
df.drop(['id', 'date', 'Unnamed: 0'], axis=1, inplace=True)

# Fill missing values in 'bedrooms' and 'bathrooms' with their respective means/medians
for column in ['bedrooms', 'bathrooms']:
    if df[column].isnull().any():
        mean_val = df[column].mean()
        if mean_val == int(mean_val):
            df[column].fillna(mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].fillna(median_val, inplace=True)

# Define the list of features
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']

# Define independent variables (X) and target (y)
X = df[features]
y = df['price']

# Split the data into training and testing sets (85% training, 15% testing, random_state=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Perform a second-order polynomial transformation
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Create and fit a Ridge regression model with alpha=0.1 using the transformed training data
ridge_model_poly = Ridge(alpha=0.1)
ridge_model_poly.fit(X_train_poly, y_train)

# Make predictions on the transformed test set
y_pred_test_poly = ridge_model_poly.predict(X_test_poly)

# Calculate the R² value on the test set
r_squared_test_poly = r2_score(y_test, y_pred_test_poly)

print(f"The R² value for the Ridge regression model with polynomial features on the test set is: {r_squared_test_poly:.4f}")