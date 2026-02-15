import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Load and clean data (from Task 4)
df = pd.read_csv('kc_house_data.csv')
for column in df.select_dtypes(include='number'):
    col_mean = df[column].mean()
    if pd.notna(col_mean) and float(col_mean).is_integer():
        df[column].fillna(int(col_mean), inplace=True)
    else:
        df[column].fillna(df[column].median(), inplace=True)

# Select features and target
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
y_pred = model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)

# Results
print("Model Performance:")
print(f"R-squared: {r2:.4f}")
print(f"RMSE: ${rmse:,.2f}")
print("\nFeature Coefficients:")
for feature, coef in zip(features, model.coef_):
    print(f"{feature:15}: {coef:>10.2f}")
print(f"\nIntercept: {model.intercept_:.2f}")

# Residual plot
residuals = y_test - y_pred
plt.figure(figsize=(10,6))
plt.scatter(y_pred, residuals, alpha=0.3)
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Residual Plot')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals (Actual - Predicted)')
plt.show()