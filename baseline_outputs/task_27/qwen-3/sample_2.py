import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split the data into training and test sets (80-20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build the pipeline as a list of tuples
pipeline_steps = [
    ('scaler', StandardScaler()),                      # Step 1: Scale features
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),  # Step 2: Apply polynomial transformation (degree=2)
    ('regressor', LinearRegression())                   # Step 3: Fit linear regression model
]

# Create and fit the pipeline
model = Pipeline(pipeline_steps)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Calculate R² score
r2 = r2_score(y_test, y_pred)
print(f"R-squared: {r2:.4f}")