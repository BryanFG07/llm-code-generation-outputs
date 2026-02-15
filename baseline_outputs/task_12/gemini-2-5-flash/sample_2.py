import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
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

# Define the features for the model (Task 12)
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']

# Prepare the data
X = df[features]
y = df['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1) # 85% training means 15% testing

# Create a Ridge regression object with alpha = 0.1
ridge_model = Ridge(alpha=0.1)

# Fit the Ridge model using the training data
ridge_model.fit(X_train, y_train)

# Print the coefficients to confirm the model was fitted
print("Ridge model coefficients:")
for feature, coef in zip(features, ridge_model.coef_):
    print(f"{feature}: {coef}")
print(f"Intercept: {ridge_model.intercept_}")