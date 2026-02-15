import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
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

# Define the pipeline input
Input = [('scale', StandardScaler()), ('polynomial', PolynomialFeatures(include_bias=False)), ('model', LinearRegression())]

# Create the pipeline object
pipe = Pipeline(Input)

# Fit the pipeline
pipe.fit(X, y)

# Make predictions
y_pred_pipe = pipe.predict(X)

# Calculate the R² value
r_squared_pipe = r2_score(y, y_pred_pipe)

print(f"The R² value for the pipeline model is: {r_squared_pipe:.4f}")