import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("kc_house_data.csv")
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.columns:
    if df[col].isna().any():
        mean_val = df[col].mean()
        if float(mean_val).is_integer():
            df[col].replace(np.nan, mean_val, inplace=True)
        else:
            median_val = df[col].median()
            df[col].replace(np.nan, median_val, inplace=True)

features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

pipe = Pipeline([
    ('scale', StandardScaler()),
    ('polynomial', PolynomialFeatures(include_bias=False)),
    ('model', LinearRegression())
])

pipe.fit(X, y)
predictions = pipe.predict(X)
r2 = r2_score(y, predictions)
print(r2)