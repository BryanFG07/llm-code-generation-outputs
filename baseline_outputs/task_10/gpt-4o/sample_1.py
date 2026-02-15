import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)
for col in df.columns:
    if df[col].isna().any():
        mean = df[col].mean()
        if mean.is_integer():
            df[col].replace(np.nan, mean, inplace=True)
        else:
            df[col].replace(np.nan, df[col].median(), inplace=True)

features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement',
            'view', 'bathrooms', 'sqft_living15', 'sqft_above',
            'grade', 'sqft_living']
X = df[features]
y = df['price']
model = LinearRegression()
model.fit(X, y)
r2 = model.score(X, y)
print(r2)