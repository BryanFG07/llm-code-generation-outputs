import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

df = pd.read_csv('kc_house_data.csv')

df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.columns:
    if df[column].isnull().any():
        mean_val = df[column].mean()
        if mean_val == int(mean_val):
            df[column].fillna(mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].fillna(median_val, inplace=True)

features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Create the pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(include_bias=False)),
    ('regressor', LinearRegression())
])

# Fit the pipeline to the data
pipeline.fit(X, y)

# Make predictions
y_pred = pipeline.predict(X)

# Calculate R-squared score
r2 = r2_score(y, y_pred)

print(f"R-squared (R2) score for the pipeline model: {r2:.4f}")