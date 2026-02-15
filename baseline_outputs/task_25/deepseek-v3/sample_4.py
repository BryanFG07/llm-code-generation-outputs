import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split

# Load and prepare data
df = pd.read_csv('kc_house_data.csv')
X = df[['sqft_living']]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)

print(f"R-squared: {r2:.3f}")
print(f"RMSE: ${rmse:,.0f}")
print(f"Coefficient: {model.coef_[0]:.2f} (price per sqft)")
print(f"Intercept: ${model.intercept_:,.0f}")