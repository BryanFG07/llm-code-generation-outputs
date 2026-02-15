import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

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

# Define the features (from previous tasks)
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']

# Prepare the data
X = df[features]
y = df['price']

# Split the data into training and testing sets (85% training, 15% testing, random_state=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Perform polynomial transformation on training data (from Task 14)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test) # Also transform test for completeness, though not explicitly used in THIS task step

# Create and fit a Ridge regression model using the transformed training data (Task 15)
ridge_model_poly = Ridge(alpha=0.1)
ridge_model_poly.fit(X_train_poly, y_train)

# Print the R-squared on training data to confirm fit and get a sense of performance
from sklearn.metrics import r2_score
y_train_pred_poly = ridge_model_poly.predict(X_train_poly)
r2_train_poly = r2_score(y_train, y_train_pred_poly)

print(f"R-squared value on polynomial-transformed training data: {r2_train_poly}")
print("\nFirst 5 rows of transformed X_train_poly (from Task 14 solution):")
print(pd.DataFrame(X_train_poly).head().to_markdown(index=False, numalign="left", stralign="left"))