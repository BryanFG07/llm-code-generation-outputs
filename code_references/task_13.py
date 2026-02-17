import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
df = pd.read_csv('kc_house_data.csv')
for column in df.columns:
    if df.dtypes[column] != 'object':
        mean = df[column].mean()
        if mean.is_integer():
            replacement_value = int(mean)
        else:
            replacement_value = df[column].median()
        df[column].replace(np.nan, replacement_value, inplace=True)
features = ['floors','waterfront','lat','bedrooms','sqft_basement','view','bathrooms','sqft_living15','sqft_above','grade','sqft_living']
X = df[features]
Y = df['price']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.15, random_state=1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge_model = Ridge(alpha=0.1)
ridge_model.fit(X_train_scaled, Y_train)
r2 = ridge_model.score(X_test_scaled, Y_test)
print("R^2:", r2)

