import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop columns 'id' and 'Unnamed: 0' to maintain DataFrame state
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values for 'bedrooms' and 'bathrooms' to maintain DataFrame state
for column in df.columns:
    if pd.api.types.is_numeric_dtype(df[column]) and df[column].isnull().any():
        mean_val = df[column].mean()
        if float(mean_val).is_integer():
            df[column].replace(np.nan, mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].replace(np.nan, median_val, inplace=True)

# Define the list of features
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']

# Define features (X) and target (y)
X = df[features]
y = df['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1) # 85% training, so 15% testing

# Create a Ridge regression object
ridge_model = Ridge(alpha=0.1)

# Fit the Ridge model using the training data (Solution from previous task)
ridge_model.fit(X_train, y_train)

# Calculate the R-squared value using the test data
r_squared_test = ridge_model.score(X_test, y_test)

print(f"The R-squared value on the test data for the Ridge regression model is: {r_squared_test}")