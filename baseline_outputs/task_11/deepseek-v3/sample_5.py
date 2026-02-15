import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

# Load and preprocess data (as in Task 4)
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Handle missing values (Task 4 logic)
for col in df.select_dtypes(include=['int64', 'float64']).columns:
    if pd.api.types.is_integer_dtype(df[col]) or df[col].mean().is_integer():
        fill_val = int(df[col].mean())
    else:
        fill_val = df[col].median()
    df[col].fillna(fill_val, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Create pipeline
pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('polynomial', PolynomialFeatures(include_bias=False)),
    ('model', LinearRegression())
])

# Fit pipeline and calculate R²
pipeline.fit(X, y)
r2 = pipeline.score(X, y)
print(f"R²: {r2:.3f}")  # Expected ~0.75-0.80