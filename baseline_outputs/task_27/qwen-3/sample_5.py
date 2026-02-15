import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Select relevant features and target variable
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Handle missing values according to Task 4 instructions
for col in X.columns:
    if X[col].isnull().sum() > 0:
        mean_val = X[col].mean()
        median_val = X[col].median()
        if mean_val == int(mean_val):  # If mean is an integer
            X[col].fillna(mean_val, inplace=True)
        else:  # Use median otherwise
            X[col].fillna(median_val, inplace=True)

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the pipeline with named steps
pipeline = Pipeline([
    ('scaler', StandardScaler()),                      # Step 1: Scale the features
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),  # Step 2: Add polynomial features
    ('regressor', LinearRegression())                  # Step 3: Apply linear regression
])

# Fit the pipeline on the training data
pipeline.fit(X_train, y_train)

# Calculate R² score on test data
r2_score = pipeline.score(X_test, y_test)

print(f'R-squared (R²) on test set: {r2_score:.4f}')