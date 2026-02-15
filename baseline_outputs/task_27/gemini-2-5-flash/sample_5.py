import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Apply Task 4 preprocessing: Replace missing values
for column in df.select_dtypes(exclude='object'):
    mean_val = df[column].mean()
    replacement_value = mean_val if pd.isna(mean_val) or mean_val.is_integer() else df[column].median()
    df[column].fillna(replacement_value, inplace=True)

# Define features (X) and target (y)
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build the sequential workflow (pipeline)
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('regressor', LinearRegression())
])

# Fit the pipeline to the training data
pipeline.fit(X_train, y_train)

# Make predictions on the test set
y_pred = pipeline.predict(X_test)

# Calculate the R-squared value
r2 = r2_score(y_test, y_pred)

print(f"R-squared: {r2:.3f}")