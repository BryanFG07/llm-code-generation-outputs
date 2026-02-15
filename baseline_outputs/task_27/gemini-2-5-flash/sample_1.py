import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

df = pd.read_csv('kc_house_data.csv')

df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(exclude='object'):
    mean_val = df[column].mean()
    replacement_value = mean_val if pd.isna(mean_val) or mean_val == int(mean_val) else df[column].median()
    df[column].fillna(replacement_value, inplace=True)

features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

pipeline = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(degree=2),
    LinearRegression()
)

pipeline.fit(X, y)

r_squared = pipeline.score(X, y)

print(f"The R-squared score of the pipeline model is: {r_squared:.4f}")