import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load the data
df = pd.read_csv('kc_house_data.csv')

# Select relevant features and target variable
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view', 'bathrooms',
            'sqft_living15', 'sqft_above', 'grade', 'sqft_living', 'price']
df = df[features]

# Handle missing values according to Task 4 instructions
for col in df.columns:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        median_val = df[col].median()
        if mean_val == int(mean_val):  # If mean is an integer
            df[col].fillna(mean_val, inplace=True)
        else:  # Use median otherwise
            df[col].fillna(median_val, inplace=True)

# Separate features and target variable
X = df.drop('price', axis=1)
y = df['price']

# Split the data into training and test sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate the model using built-in score method
r2_score = model.score(X_test, y_test)
mse = np.mean((model.predict(X_test) - y_test) ** 2)

print(f'Mean Squared Error: {mse:.2f}')
print(f'R-squared: {r2_score:.4f}')