import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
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

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.85, random_state=1)

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

ridge_model = Ridge(alpha=0.1)
ridge_model.fit(X_train_poly, y_train)
predictions = ridge_model.predict(X_test_poly)
r2 = r2_score(y_test, predictions)
print(r2)