import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' as per Task 3
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values as per Task 4
for column in df.columns:
    if df[column].isnull().any():
        if pd.api.types.is_numeric_dtype(df[column]):
            mean_val = df[column].mean()
            if mean_val.is_integer():
                replacement_value = mean_val
            else:
                replacement_value = df[column].median()
            df[column].fillna(replacement_value, inplace=True)

# Define the list of features
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']

# Define independent variables (X) and target (y)
X = df[features]
y = df['price']

# Create a linear regression model
lm = LinearRegression()

# Fit the model
lm.fit(X, y)

# Calculate the R-squared value
r_squared = lm.score(X, y)

print(f"The R-squared value for the multiple linear regression model is: {r_squared:.4f}")