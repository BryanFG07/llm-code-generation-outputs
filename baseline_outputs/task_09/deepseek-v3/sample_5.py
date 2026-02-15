import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv('kc_house_data.csv')

# Prepare features and target
X = df[['sqft_living']]
y = df['price']

# Fit model
model = LinearRegression()
model.fit(X, y)

# Calculate R² score
r2 = model.score(X, y)
print(f"R² score: {r2:.3f}")