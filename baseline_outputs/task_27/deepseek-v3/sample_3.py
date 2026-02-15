import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load and clean data (as per Task 4)
df = pd.read_csv('kc_house_data.csv')
for col in df.select_dtypes(include=np.number).columns:
    if df[col].isna().any():
        col_mean = df[col].mean()
        df[col].fillna(int(col_mean) if col_mean == int(col_mean) else df[col].median(), inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create pipeline with sequential workflow
pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Step 1: Scale features
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),  # Step 2: Polynomial transformation
    ('regressor', LinearRegression())  # Step 3: Linear regression
])

# Fit the pipeline
pipeline.fit(X_train, y_train)

# Evaluate
train_r2 = r2_score(y_train, pipeline.predict(X_train))
test_r2 = r2_score(y_test, pipeline.predict(X_test))

print(f"Training R²: {train_r2:.4f}")
print(f"Test R²: {test_r2:.4f}")
print(f"R² Difference: {train_r2 - test_r2:.4f}")

# Describe performance
if (train_r2 - test_r2) > 0.1:
    print("\nPerformance Warning: Model may be overfitting (large gap between train and test R²)")
else:
    print("\nPerformance Good: Model generalizes well to unseen data")
    
print(f"\nThe polynomial regression model explains {test_r2*100:.1f}% of variance in house prices")
print(f"using quadratic relationships between the {len(features)} input features.")