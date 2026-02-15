import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' from axis 1, modifying the original dataframe directly
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Iterate through each column to replace missing values (from previous tasks, specifically Task 4)
for column in df.columns:
    if df[column].isnull().any():
        mean_value = df[column].mean()
        if mean_value == int(mean_value):
            df[column].fillna(mean_value, inplace=True)
        else:
            median_value = df[column].median()
            df[column].fillna(median_value, inplace=True)

# Define the features (independent variables) and the target variable (dependent variable)
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model's performance using R-squared
r_squared = r2_score(y_test, y_pred)

print(f"R-squared score: {r_squared:.4f}")