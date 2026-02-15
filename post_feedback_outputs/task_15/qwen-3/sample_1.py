import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Load data from the provided CSV content
df = pd.read_csv('kc_house_data.csv')

# Drop irrelevant columns: 'id' and 'Unnamed: 0' (from index or extra column)
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Define feature list used in Tasks 12–15
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Handle missing values per Task 4: replace with mean if mean is integer, else median
for col in X.columns:
    if X[col].dtype in ['int64', 'float64']:
        col_mean = X[col].mean()
        if col_mean == int(col_mean):
            X[col].fillna(col_mean, inplace=True)
        else:
            X[col].fillna(X[col].median(), inplace=True)

# Split into 85% training and 15% testing with random_state=1
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.85, random_state=1)

# Apply second-order polynomial transformation
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Create and fit Ridge regression model with alpha=0.1
ridge_model = Ridge(alpha=0.1)
ridge_model.fit(X_train_poly, y_train)

# Predict on test set
y_pred = ridge_model.predict(X_test_poly)

# Calculate R² score
r2 = r2_score(y_test, y_pred)

# Output R²
print(r2)