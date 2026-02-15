import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

# Load dataset
df = pd.read_csv('kc_house_data.csv')

# Apply missing value handling logic from Task 4
for column in df.columns:
    if df.dtypes[column] != 'object':
        mean = df[column].mean()
        if mean.is_integer():
            replacement_value = int(mean)
        else:
            replacement_value = df[column].median()
        df[column].replace(np.nan, replacement_value, inplace=True)

# Define features and target
features = ["floors", "waterfront", "lat", "bedrooms", "sqft_basement", "view",
            "bathrooms", "sqft_living15", "sqft_above", "grade", "sqft_living"]
X = df[features]
y = df['price']

# Split data into training (85%) and testing (15%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Generate polynomial features (degree=2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Create Ridge regression object with alpha=0.1
ridge_model = Ridge(alpha=0.1)

# Fit the Ridge model on the polynomial-transformed training data
ridge_model.fit(X_train_poly, y_train)

# Evaluate the model on the test set
r2_score = ridge_model.score(X_test_poly, y_test)

# Output R² score
print(f"R² value on test data: {r2_score:.4f}")