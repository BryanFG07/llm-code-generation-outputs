import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Define the feature and target variable
X = df[['sqft_living']]
y = df['price']

# Initialize and fit the linear regression model
model = LinearRegression()
model.fit(X, y)

# Predict the prices
y_pred = model.predict(X)

# Calculate the R² score
r2 = r2_score(y, y_pred)

# Print the R² value
print(f'R² value: {r2:.4f}')