import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load and clean data (as per Task 4)
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.columns:
    if df[column].dtype in [np.int64, np.float64]:
        if df[column].isna().any():
            col_mean = df[column].mean()
            if col_mean == int(col_mean):
                df[column].replace(np.nan, col_mean, inplace=True)
            else:
                df[column].replace(np.nan, df[column].median(), inplace=True)

# Prepare features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% training, 15% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and fit Ridge regression
ridge_model = Ridge(alpha=0.1, random_state=1)
ridge_model.fit(X_train_scaled, y_train)

# Evaluate
r_squared = ridge_model.score(X_test_scaled, y_test)
print(f"R² score: {r_squared:.3f}")
print(f"Coefficients: {ridge_model.coef_}")