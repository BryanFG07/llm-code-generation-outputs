import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

# Load and preprocess data (as in Task 4)
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Handle missing values (Task 4 logic)
for col in df.select_dtypes(include=['int64', 'float64']).columns:
    if pd.api.types.is_integer_dtype(df[col]) or df[col].mean().is_integer():
        fill_val = int(df[col].mean())
    else:
        fill_val = df[col].median()
    df[col].fillna(fill_val, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% training, 15% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Create and fit Ridge regression
ridge = Ridge(alpha=0.1)
ridge.fit(X_train, y_train)

# Calculate R² score
train_score = ridge.score(X_train, y_train)
test_score = ridge.score(X_test, y_test)
print(f"Training R²: {train_score:.3f}")
print(f"Test R²: {test_score:.3f}")