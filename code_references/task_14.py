import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
df = pd.read_csv('kc_house_data.csv')
features =["floors","waterfront","lat","bedrooms","sqft_basement","view","bathrooms","sqft_living15","sqft_above","grade","sqft_living"]
for column in df.columns:
    if df.dtypes[column] != 'object':
        mean = df[column].mean()
        if mean.is_integer():
            replacement_value = int(mean)
        else:
            replacement_value = df[column].median()
        df[column].replace(np.nan, replacement_value, inplace=True)
X = df[features]
Y = df['price']
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.15, random_state=1)
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train)
x_test_poly = poly.transform(x_test)
