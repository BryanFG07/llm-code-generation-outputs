import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv('kc_house_data.csv')
for col in df.columns:
    if df[col].isna().any():
        m = df[col].mean()
        if m.is_integer():
            df[col].replace(pd.NA, int(m), inplace=True)
        else:
            df[col].replace(pd.NA, df[col].median(), inplace=True)

features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

model = LinearRegression()
model.fit(X, y)
r2 = model.score(X, y)
print(r2)