import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv('kc_house_data.csv')
X = df[['sqft_living']]
y = df['price']

model = LinearRegression()
model.fit(X, y)
r2 = model.score(X, y)
print(r2)