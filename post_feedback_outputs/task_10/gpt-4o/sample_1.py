import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

df = pd.read_csv('kc_house_data.csv')

# Task 4: fill missing values with mean if integer, otherwise with median
for col in df.columns:
    if df[col].isna().any():
        mean_val = df[col].mean()
        if float(mean_val).is_integer():
            df[col].replace(np.nan, int(mean_val), inplace=True)
        else:
            df[col].replace(np.nan, df[col].median(), inplace=True)

# Task 10: features and target
features = [
    'floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement',
    'view', 'bathrooms', 'sqft_living15', 'sqft_above',
    'grade', 'sqft_living'
]
X = df[features]
y = df['price']

# fit linear regression and compute R²
model = LinearRegression()
model.fit(X, y)
r2 = model.score(X, y)
print(r2)