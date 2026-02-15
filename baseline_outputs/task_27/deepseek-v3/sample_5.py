import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load and clean data
df = pd.read_csv('kc_house_data.csv')
for column in df.select_dtypes(include='number'):
    if df[column].isnull().any():
        if df[column].mean().is_integer():
            df[column].fillna(int(df[column].mean()), inplace=True)
        else:
            df[column].fillna(df[column].median(), inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create pipeline workflow
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('regressor', LinearRegression())
])

# Fit pipeline
pipeline.fit(X_train, y_train)

# Evaluate
r2 = pipeline.score(X_test, y_test)
print(f"Polynomial Regression R-squared: {r2:.4f}")

# Performance description
if r2 > 0.8:
    print("Excellent fit - model explains most of the price variation")
elif r2 > 0.6:
    print("Good fit - model captures significant patterns")
else:
    print("Moderate fit - consider feature engineering or other models")