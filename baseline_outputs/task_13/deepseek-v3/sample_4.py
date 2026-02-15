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

# Split data (85% training, 15% test) with random seed 1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and fit Ridge regression (Task 12 solution)
ridge_model = Ridge(alpha=0.1, random_state=1)
ridge_model.fit(X_train_scaled, y_train)

# Calculate R² using test data (Task 13 solution)
test_r2 = ridge_model.score(X_test_scaled, y_test)
print(f"Test R² score: {test_r2:.3f}")

# Performance interpretation
if test_r2 > 0.8:
    perf = "Excellent - model explains over 80% of price variance"
elif test_r2 > 0.7:
    perf = "Good - captures most important price factors"
elif test_r2 > 0.6:
    perf = "Moderate - some important factors may be missing"
else:
    perf = "Needs improvement - consider feature engineering"

print("Performance:", perf)
print("\nMost influential features:")
for feat, coef in sorted(zip(features, ridge_model.coef_), key=lambda x: -abs(x[1])):
    print(f"{feat:15}: {coef:.1f}")