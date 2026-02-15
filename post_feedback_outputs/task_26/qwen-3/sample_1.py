import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove irrelevant columns
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)

# Handle missing values
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if (df[col].mean() % 1 == 0):
            df[col].fillna(df[col].mean(), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

# Define features and target variable
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit the linear regression model on training data only
model = LinearRegression()
model.fit(X_train, y_train)

# Predict prices on test data
y_pred = model.predict(X_test)

# Evaluate the model using test data
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Output performance metrics
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")