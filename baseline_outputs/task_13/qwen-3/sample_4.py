import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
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
            df.replace({col: {np.nan: int(col_mean)}}, inplace=True)
        else:
            df.replace({col: {np.nan: col_median}}, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split the data into training and testing sets (85% train, 15% test) with random_state=1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Create a Ridge regression object with alpha=0.1
ridge_model = Ridge(alpha=0.1)

# Fit the model on the training data
ridge_model.fit(X_train, y_train)

# Predict on test data
y_pred = ridge_model.predict(X_test)

# Calculate R² score on test data
r2 = r2_score(y_test, y_pred)

# Print R² value
print(f'R² value on test data: {r2:.4f}')