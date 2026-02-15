import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop irrelevant columns
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values using replace() based on mean/median logic from Task 4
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

# Define feature set and target variable
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms',
            'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Fit linear regression model
model = LinearRegression()
model.fit(X, y)

# Predict prices and calculate R² score
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)

# Print the R² value
print(f'R² value: {r2:.4f}')