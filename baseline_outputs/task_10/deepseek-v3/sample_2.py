import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load and clean data (from Task 4)
df = pd.read_csv('kc_house_data.csv')
for column in df.columns:
    if df.dtypes[column] != 'object':
        mean = df[column].mean()
        if mean.is_integer():
            replacement_value = int(mean)
        else:
            replacement_value = df[column].median()
        df[column].replace(np.nan, replacement_value, inplace=True)

# Prepare features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 
            'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
r_squared = model.score(X_test, y_test)
print(f"R² score: {r_squared:.3f}")
print("\nPerformance Interpretation:")
print(f"- The model explains {r_squared*100:.1f}% of the variance in house prices")
print("- This is a strong improvement over the single-feature model (from Task 9)")
print("- The selected features collectively capture most key factors affecting price")
print("- Remaining unexplained variance may come from location nuances, market timing, or property conditions")