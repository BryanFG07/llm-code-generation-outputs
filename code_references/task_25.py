import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
df = pd.read_csv('kc_house_data.csv')
X = df[['sqft_living']]
Y = df['price']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
lm = LinearRegression()
lm.fit(X_train, Y_train)
r2 = lm.score(X_test, Y_test)
print("R^2: ", r2)
