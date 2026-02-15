import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

# Load and clean data (from Task 4)
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(include=['int64','float64']).columns:
    if df[column].isna().any():
        if df[column].mean() == int(df[column].mean()):
            df[column].replace(np.nan, df[column].mean(), inplace=True)
        else:
            df[column].replace(np.nan, df[column].median(), inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create pipeline
pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('polynomial', PolynomialFeatures(include_bias=False)),
    ('model', LinearRegression())
])

# Fit pipeline
pipeline.fit(X_train, y_train)

# Evaluate
r_squared = pipeline.score(X_test, y_test)
print(f"R² Score: {r_squared:.4f}")