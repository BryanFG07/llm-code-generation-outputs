import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load and clean data (from Task 4)
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(include=['int64','float64']).columns:
    if df[column].isna().any():
        if df[column].mean() == int(df[column].mean()):
            df[column].replace(np.nan, df[column].mean(), inplace=True)
        else:
            df[column].replace(np.nan, df[column].median(), inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data (85% training, 15% test) - Task 12
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and fit Ridge regression - Task 12
ridge = Ridge(alpha=0.1, random_state=1)
ridge.fit(X_train_scaled, y_train)

# Calculate R² score - Task 13
r_squared = ridge.score(X_test_scaled, y_test)
print(f"R² Score: {r_squared:.4f}")

# Performance interpretation
if r_squared >= 0.7:
    performance = "strong"
elif r_squared >= 0.5:
    performance = "moderate"
else:
    performance = "weak"

print(f"\nPerformance Evaluation:")
print(f"- The model shows {performance} predictive power (R² = {r_squared:.2f})")
print(f"- Ridge regularization (α=0.1) helps prevent overfitting")
print(f"- Key predictive features: 'sqft_living', 'grade', and 'waterfront' typically contribute most")
print(f"- The model explains about {r_squared*100:.0f}% of price variance in the test data")