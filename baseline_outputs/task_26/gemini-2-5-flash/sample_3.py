import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Preprocessing steps from previous tasks (consistent with Task 4)
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)
df['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce')
df['bathrooms'] = pd.to_numeric(df['bathrooms'], errors='coerce')

for column in df.columns:
    if df[column].isnull().any():
        if pd.api.types.is_numeric_dtype(df[column]):
            column_mean = df[column].mean()
            if column_mean == int(column_mean):
                df[column].fillna(column_mean, inplace=True)
            else:
                column_median = df[column].median()
                df[column].fillna(column_median, inplace=True)

# Define features (X) and target (y)
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and fit the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model's performance using R-squared
r_squared = r2_score(y_test, y_pred)

print(f"R-squared score: {r_squared}")