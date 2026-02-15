import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Preprocessing steps (from previous tasks)
df = pd.read_csv('kc_house_data.csv')
df['date'] = pd.to_datetime(df['date'])
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

columns_with_nan = ['bedrooms', 'bathrooms']
for col in columns_with_nan:
    col_mean = df[col].mean()
    col_median = df[col].median()
    if col_mean % 1 == 0:
        df[col].replace(np.nan, col_mean, inplace=True)
    else:
        df[col].replace(np.nan, col_median, inplace=True)

# Features and target variable
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data into training and testing sets (85% training, 15% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Perform second-order polynomial transformation (from Task 14)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Create and fit the Ridge model with polynomial features (from Task 15)
ridge_model_poly = Ridge(alpha=0.1)
ridge_model_poly.fit(X_train_poly, y_train)

# Task 16: Calculate R^2 value using the transformed test data
y_pred_test_poly = ridge_model_poly.predict(X_test_poly)
r_squared_test_poly = r2_score(y_test, y_pred_test_poly)

print(f"R-squared value on polynomial test data: {r_squared_test_poly:.4f}")