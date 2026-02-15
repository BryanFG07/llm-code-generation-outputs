import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load and prepare data
df = pd.read_csv('kc_house_data.csv')
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Create pipeline workflow
pipeline = Pipeline([
    ('scaler', StandardScaler()),          # Step 1: Scale features
    ('poly', PolynomialFeatures(degree=2)), # Step 2: Polynomial transformation
    ('model', LinearRegression())          # Step 3: Linear regression
])

# Split and fit model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# Evaluate
r2 = pipeline.score(X_test, y_test)
print(f"R² Score: {r2:.3f}")

# Performance Description
if r2 > 0.8:
    print("Excellent fit - model explains over 80% of price variance")
elif r2 > 0.7:
    print("Good fit - model explains 70-80% of price variance")
else:
    print("Moderate fit - consider feature engineering or different model")