import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load and preprocess data (from Task 4)
df = pd.read_csv('kc_house_data.csv')

# Handle missing values
for column in df.select_dtypes(include=np.number).columns:
    col_mean = df[column].mean()
    if float(col_mean).is_integer():
        fill_value = int(col_mean)
    else:
        fill_value = df[column].median()
    df[column].replace(np.nan, fill_value, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement',
            'view', 'bathrooms', 'sqft_living15', 'sqft_above',
            'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% training, 15% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and fit Ridge regression model
ridge_model = Ridge(alpha=0.1, random_state=1)
ridge_model.fit(X_train_scaled, y_train)

# Calculate R² scores
train_r2 = ridge_model.score(X_train_scaled, y_train)
test_r2 = ridge_model.score(X_test_scaled, y_test)

print(f"Training R²: {train_r2:.3f}")
print(f"Testing R²: {test_r2:.3f}")