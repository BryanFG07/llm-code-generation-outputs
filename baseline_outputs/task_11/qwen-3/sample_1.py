import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv('kc_house_data.csv')

# Drop unnecessary columns
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Impute missing values per Task 4 instructions
for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        col_mean = df[col].mean()
        if col_mean == int(col_mean):
            df[col].fillna(col_mean, inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Create the pipeline
Input = [('scale', StandardScaler()), ('polynomial', PolynomialFeatures(include_bias=False)), ('model', LinearRegression())]
pipe = Pipeline(Input)

# Fit the pipeline
pipe.fit(X, y)

# Predict and calculate R²
y_pred = pipe.predict(X)
r2 = r2_score(y, y_pred)

print(r2)