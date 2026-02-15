import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv('kc_house_data.csv')

# Remove irrelevant columns
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Handle missing values (based on Task 4 logic)
for col in df.columns:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        median_val = df[col].median()
        if isinstance(mean_val, np.integer) or (mean_val == int(mean_val)):
            df[col].fillna(int(mean_val), inplace=True)
        else:
            df[col].fillna(median_val, inplace=True)

# Define feature and target variables
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split the data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create pipeline with standardization, polynomial features, and linear regression
Input = [('scale', StandardScaler()), ('polynomial', PolynomialFeatures(include_bias=False)), ('model', LinearRegression())]
pipeline = Pipeline(Input)

# Fit the pipeline on training data
pipeline.fit(X_train, y_train)

# Predict prices on test data
y_pred = pipeline.predict(X_test)

# Calculate R² value on test data
r2 = r2_score(y_test, y_pred)
print(f"R-squared: {r2:.4f}")