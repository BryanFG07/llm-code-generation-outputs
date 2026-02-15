import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop irrelevant columns
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Handle missing values using replace() based on mean/median logic from Task 4
for col in df.columns:
    if df[col].isnull().sum() > 0:
        col_mean = df[col].mean()
        col_median = df[col].median()
        if col_mean == int(col_mean):
            df.replace({col: {pd.NA: int(col_mean)}}, inplace=True)
            df.replace({col: {float('nan'): int(col_mean)}}, inplace=True)
        else:
            df.replace({col: {pd.NA: col_median}}, inplace=True)
            df.replace({col: {float('nan'): col_median}}, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Create the pipeline
pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('polynomial', PolynomialFeatures(include_bias=False)),
    ('model', LinearRegression())
])

# Fit the pipeline
pipeline.fit(X, y)

# Predict and calculate R²
y_pred = pipeline.predict(X)
r2 = r2_score(y, y_pred)

# Print R² value
print(f'R² value: {r2:.4f}')