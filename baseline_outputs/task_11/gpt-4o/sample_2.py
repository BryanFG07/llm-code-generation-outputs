import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

df = pd.read_csv('kc_house_data.csv')
for col in df.columns:
    if df[col].isna().any():
        m = df[col].mean()
        if float(m).is_integer():
            df[col].replace(np.nan, int(m), inplace=True)
        else:
            df[col].replace(np.nan, df[col].median(), inplace=True)

features = [
    'floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement',
    'view', 'bathrooms', 'sqft_living15', 'sqft_above',
    'grade', 'sqft_living'
]
X = df[features]
y = df['price']

pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('polynomial', PolynomialFeatures(include_bias=False)),
    ('model', LinearRegression())
])
pipeline.fit(X, y)
r2 = pipeline.score(X, y)
print(r2)