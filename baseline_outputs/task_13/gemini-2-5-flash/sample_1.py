import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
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

# Features and target variable (from Task 12)
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data into training and testing sets (85% training, 15% testing) (from Task 12)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Create and fit the Ridge model (from Task 12)
ridge_model = Ridge(alpha=0.1)
ridge_model.fit(X_train, y_train)

# Task 13: Calculate R^2 value using the test data
y_pred_test = ridge_model.predict(X_test)
r_squared_test = r2_score(y_test, y_pred_test)

print(f"R-squared value on test data: {r_squared_test:.4f}")