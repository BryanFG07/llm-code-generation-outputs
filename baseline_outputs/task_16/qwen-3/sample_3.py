import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv('kc_house_data.csv')

# Remove irrelevant columns
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Handle missing values (based on Task 4 logic)
for col in df.columns:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        median_val = df[col].median()
        if isinstance(mean_val, np.integer) or (mean_val == int(mean_val)):
            df[col].fillna(int(mean_val), inplace=True)
        else:
            df[col].fillna(median_val, inplace=True)

# Define feature and target variables
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split the data into training (85%) and testing sets (15%) with fixed random state
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Perform second-order polynomial transformation
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)

# Create and fit Ridge regression model with alpha=0.1
ridge_model = Ridge(alpha=0.1)
ridge_model.fit(X_train_scaled, y_train)

# Predict prices using test data
y_pred = ridge_model.predict(X_test_scaled)

# Calculate R² value on test data
r2 = r2_score(y_test, y_pred)
print(f"R-squared: {r2:.4f}")