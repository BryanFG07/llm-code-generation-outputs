import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop the specified columns (Task 3)
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Impute missing values (Task 4)
mean_bedrooms = df['bedrooms'].mean()
if mean_bedrooms == int(mean_bedrooms):
    df['bedrooms'].replace(np.nan, mean_bedrooms, inplace=True)
else:
    median_bedrooms = df['bedrooms'].median()
    df['bedrooms'].replace(np.nan, median_bedrooms, inplace=True)

mean_bathrooms = df['bathrooms'].mean()
if mean_bathrooms == int(mean_bathrooms):
    df['bathrooms'].replace(np.nan, mean_bathrooms, inplace=True)
else:
    median_bathrooms = df['bathrooms'].median()
    df['bathrooms'].replace(np.nan, median_bathrooms, inplace=True)

# Prepare the data for the model (Task 9)
X = df[['sqft_living']]
y = df['price']

# Create and fit the linear regression model
lm = LinearRegression()
lm.fit(X, y)

# Predict the prices
y_pred = lm.predict(X)

# Calculate the R-squared value
r_squared = r2_score(y, y_pred)

print(f"R-squared value: {r_squared}")