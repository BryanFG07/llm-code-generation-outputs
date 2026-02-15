import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop the specified columns (Task 3)
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Impute missing values (Task 4)
mean_bedrooms = df['bedrooms'].mean()
if mean_bedrooms == int(mean_bedrooms):
    df['bedrooms'].replace(np.nan, mean_bedrooms, inplace=True)
else:
    median_bedrooms = df['bedrooms'].median()
    df['bedrooms'].replace(np.nan, median_bedrooms, inplace=True)

mean_bathrooms = df['bathrooms'].mean()
if mean_bathrooms == int(mean_bathrooms):
    df['bathrooms'].replace(np.nan, mean_bathrooms, inplace=True)
else:
    median_bathrooms = df['bathrooms'].median()
    df['bathrooms'].replace(np.nan, median_bathrooms, inplace=True)

# Define the list of features and the pipeline steps (Task 11)
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
Input = [('scale', StandardScaler()), ('polynomial', PolynomialFeatures(include_bias=False)), ('model', LinearRegression())]

# Create the pipeline object
pipe = Pipeline(Input)

# Prepare the data for the model
X_pipeline = df[features]
y_pipeline = df['price']

# Fit the pipeline
pipe.fit(X_pipeline, y_pipeline)

# Make predictions
y_pred_pipeline = pipe.predict(X_pipeline)

# Calculate the R-squared value
r_squared_pipeline = r2_score(y_pipeline, y_pred_pipeline)

print(f"R-squared value for the pipeline model: {r_squared_pipeline}")