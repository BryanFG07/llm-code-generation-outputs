import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv('kc_house_data.csv')
df['date'] = pd.to_datetime(df['date'])
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

columns_with_nan = ['bedrooms', 'bathrooms']
for col in columns_with_nan:
    col_mean = df[col].mean()
    col_median = df[col].median()
    if col_mean % 1 == 0:
        df[col].replace(np.nan, col_mean, inplace=True)
    else:
        df[col].replace(np.nan, col_median, inplace=True)

Input = [('scale', StandardScaler()), ('polynomial', PolynomialFeatures(include_bias=False)), ('model', LinearRegression())]
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']

pipeline = Pipeline(Input)

X = df[features]
y = df['price']

pipeline.fit(X, y)

y_pred = pipeline.predict(X)
r_squared = r2_score(y, y_pred)

print(f"R-squared value: {r_squared:.4f}")