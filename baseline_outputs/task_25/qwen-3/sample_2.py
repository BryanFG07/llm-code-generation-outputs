import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Prepare the data
X = df[['sqft_living']]
y = df['price']

# Fit the linear regression model
model = LinearRegression()
model.fit(X, y)

# Predict on the same dataset
y_pred = model.predict(X)

# Calculate performance metrics
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = mean_squared_error(y, y_pred, squared=False)

# Print performance metrics
print(f"R-squared: {r2:.4f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

# Plot actual vs predicted values
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='blue', alpha=0.5, label='Actual')
plt.plot(X, y_pred, color='red', label='Predicted')
plt.title('Linear Regression: Price vs sqft_living')
plt.xlabel('sqft_living')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.show()