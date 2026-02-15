import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load data and handle missing values (as per Task 4)
df = pd.read_csv('kc_house_data.csv')
for col in df.select_dtypes(include=np.number).columns:
    if df[col].isna().any():
        col_mean = df[col].mean()
        df[col].fillna(int(col_mean) if col_mean == int(col_mean) else df[col].median(), inplace=True)

# Select specified features
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

print("Training Performance:")
print(f"R²: {r2_score(y_train, train_pred):.3f}")
print(f"MAE: ${mean_absolute_error(y_train, train_pred):,.0f}")
print(f"RMSE: ${mean_squared_error(y_train, train_pred, squared=False):,.0f}")

print("\nTest Performance:")
print(f"R²: {r2_score(y_test, test_pred):.3f}")
print(f"MAE: ${mean_absolute_error(y_test, test_pred):,.0f}")
print(f"RMSE: ${mean_squared_error(y_test, test_pred, squared=False):,.0f}")

# Show feature coefficients
print("\nFeature Coefficients:")
for feature, coef in zip(features, model.coef_):
    print(f"{feature}: {coef:.2f}")