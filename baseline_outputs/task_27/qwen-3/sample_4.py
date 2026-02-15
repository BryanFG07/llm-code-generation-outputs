import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Load data and drop unnecessary columns
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values with mean or median based on Task 4 logic
for col in df.columns:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        if mean_val == int(mean_val):
            df[col].fillna(mean_val, inplace=True)
        else:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms',
            'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Build the pipeline workflow
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('regressor', LinearRegression())
])

# Fit the pipeline
pipeline.fit(X, y)

# Predict and evaluate
y_pred = pipeline.predict(X)
r2 = r2_score(y, y_pred)

print(f"R-squared: {r2:.4f}")