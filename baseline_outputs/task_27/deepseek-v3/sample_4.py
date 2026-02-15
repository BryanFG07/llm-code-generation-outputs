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

# Create pipeline
workflow = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('regressor', LinearRegression())
])

# Split and fit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
workflow.fit(X_train, y_train)

# Evaluate
r2 = workflow.score(X_test, y_test)
print(f"R² Score: {r2:.3f}")
print(f"Number of features: {workflow['poly'].n_output_features_}")