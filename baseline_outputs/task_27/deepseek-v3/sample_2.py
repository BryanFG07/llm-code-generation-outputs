import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load and preprocess data (incorporating Task 4's solution)
df = pd.read_csv('kc_house_data.csv')

# Handle missing values as per Task 4
for column in df.columns:
    if df[column].isna().any():
        if df[column].dtype in ['int64', 'float64']:
            if df[column].mean().is_integer():
                df[column].fillna(int(df[column].mean()), inplace=True)
            else:
                df[column].fillna(df[column].median(), inplace=True)

# Select features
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
train_score = pipeline.score(X_train, y_train)
test_score = pipeline.score(X_test, y_test)

print(f"Training R-squared: {train_score:.3f}")
print(f"Testing R-squared: {test_score:.3f}")