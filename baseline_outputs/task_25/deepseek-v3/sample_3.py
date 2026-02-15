import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

df = pd.read_csv('kc_house_data.csv')
X = df[['sqft_living']]
y = df['price']

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print(f"R-squared: {r2:.3f}")
print(f"RMSE: ${rmse:,.0f}")
print(f"Coefficient: {model.coef_[0]:.2f}")
print(f"Intercept: ${model.intercept_:,.0f}")