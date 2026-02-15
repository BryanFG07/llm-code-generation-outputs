import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)
for col in df.columns:
    if df[col].isna().any():
        m = df[col].mean()
        if m.is_integer():
            df[col].replace(np.nan, m, inplace=True)
        else:
            df[col].replace(np.nan, df[col].median(), inplace=True)

features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement',
            'view', 'bathrooms', 'sqft_living15', 'sqft_above',
            'grade', 'sqft_living']
X = df[features]
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.85, random_state=1)

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

ridge = Ridge(alpha=0.1)
ridge.fit(X_train_poly, y_train)
r2_test = ridge.score(X_test_poly, y_test)
print(r2_test)