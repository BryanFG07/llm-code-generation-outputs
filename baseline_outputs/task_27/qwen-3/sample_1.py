import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove irrelevant columns
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)

# Handle missing values
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if (df[col].mean() % 1 == 0):
            df[col].fillna(df[col].mean(), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

# Define features and target variable
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build the sequential workflow using a pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Step 1: Scale the features
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),  # Step 2: Polynomial transformation
    ('regressor', LinearRegression())  # Step 3: Apply linear regression
])

# Fit the pipeline on the training data
pipeline.fit(X_train, y_train)

# Predict on test data
y_pred = pipeline.predict(X_test)

# Calculate R² score
r2 = r2_score(y_test, y_pred)

# Output the R² value
print(f"R-squared (R²) on test data: {r2}")