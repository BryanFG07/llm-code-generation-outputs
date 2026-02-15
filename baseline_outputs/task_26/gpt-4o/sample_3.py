import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("kc_house_data.csv")
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.columns:
    if df[col].isna().any():
        mean = df[col].mean()
        if mean == int(mean):
            df[col].fillna(int(mean), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement',
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']
model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)
print(r2_score(y, predictions))