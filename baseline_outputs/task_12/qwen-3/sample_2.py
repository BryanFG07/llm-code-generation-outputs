import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

df = pd.read_csv('kc_house_data.csv')

features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms',
            'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

ridge = Ridge(alpha=0.1)
ridge.fit(X_train, y_train)

print(f"Ridge model coefficients: {ridge.coef_}")
print(f"Ridge model intercept: {ridge.intercept_}")