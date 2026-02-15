import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Prepare the data
X = df[['sqft_living']]
y = df['price']

# Fit the linear regression model
model = LinearRegression()
model.fit(X, y)

# Predict the prices
y_pred = model.predict(X)

# Evaluate the model
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

# Output performance metrics
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")