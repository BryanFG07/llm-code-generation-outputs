import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv('kc_house_data.csv')

# Define feature and target variables
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Fit linear regression model
model = LinearRegression()
model.fit(X, y)

# Predict prices
y_pred = model.predict(X)

# Calculate R² value
r2 = r2_score(y, y_pred)
print(f"R-squared: {r2:.4f}")