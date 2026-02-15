import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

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

# Create a PolynomialFeatures object with degree=2 and no bias (Task 14)
poly = PolynomialFeatures(degree=2, include_bias=False)

# Fit the transformer on the training data
X_train_poly = poly.fit_transform(X_train)

# Transform both training and test data
X_test_poly = poly.transform(X_test)

# Print the shapes to confirm transformation
print(f"Shape of original X_train: {X_train.shape}")
print(f"Shape of transformed X_train_poly: {X_train_poly.shape}")
print(f"Shape of original X_test: {X_test.shape}")
print(f"Shape of transformed X_test_poly: {X_test_poly.shape}")

# Also print the first 5 rows of transformed training data as a DataFrame for clarity
# Note: Column names are not preserved by PolynomialFeatures, so they will be generic.
print("\nFirst 5 rows of transformed X_train_poly:")
print(pd.DataFrame(X_train_poly).head().to_markdown(index=False, numalign="left", stralign="left"))

print("\nFirst 5 rows of transformed X_test_poly:")
print(pd.DataFrame(X_test_poly).head().to_markdown(index=False, numalign="left", stralign="left"))