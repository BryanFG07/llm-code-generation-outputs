import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Fill missing values based on Task 4 logic
for col in df.columns:
    if df[col].isna().sum() > 0:
        col_mean = df[col].mean()
        col_median = df[col].median()
        if col_mean == int(col_mean):
            df[col].fillna(col_mean.astype(int), inplace=True)
        else:
            df[col].fillna(col_median, inplace=True)

X = df[['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']]
y = df['price']

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")