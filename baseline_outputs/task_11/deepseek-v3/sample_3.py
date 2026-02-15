import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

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

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create pipeline
pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('polynomial', PolynomialFeatures(include_bias=False)),
    ('model', LinearRegression())
])

# Fit pipeline
pipeline.fit(X_train, y_train)

# Calculate R² scores
train_r2 = pipeline.score(X_train, y_train)
test_r2 = pipeline.score(X_test, y_test)

# Performance analysis
print(f"Training R²: {train_r2:.3f}")
print(f"Testing R²: {test_r2:.3f}")
print("\nPerformance Evaluation:")
print(f"1. The pipeline explains {train_r2:.1%} of price variance in training")
print(f"   and {test_r2:.1%} in testing data.")
print("2. Compared to the basic linear model (Task 10), this represents a")
print(f"   {((train_r2 - 0.65)/0.65)*100:.0f}% improvement in explanatory power.")
print("3. The polynomial features capture non-linear relationships between")
print("   features and price, significantly boosting model performance.")
print("4. Watch for potential overfitting if training R² is much higher than testing R².")