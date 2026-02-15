import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Load and clean data
df = pd.read_csv('kc_house_data.csv')

# Handle missing values as per Task 4
for col in df.select_dtypes(include=np.number).columns:
    if df[col].isna().any():
        col_mean = df[col].mean()
        df[col].fillna(int(col_mean) if col_mean == int(col_mean) else df[col].median(), inplace=True)

# Select and prepare features
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement',
           'view', 'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Evaluate model
def evaluate_model(model, X, y, dataset_name):
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    print(f"\n{dataset_name} Performance:")
    print(f"R²: {r2:.4f}")
    print(f"MAE: ${mae:,.0f}")
    print(f"RMSE: ${rmse:,.0f}")
    return r2, mae, rmse

# Get performance metrics
train_r2, train_mae, train_rmse = evaluate_model(model, X_train_scaled, y_train, "Training")
test_r2, test_mae, test_rmse = evaluate_model(model, X_test_scaled, y_test, "Test")

# Feature importance analysis
coefficients = pd.DataFrame({
    'Feature': features,
    'Coefficient': model.coef_,
    'Abs_Coefficient': np.abs(model.coef_)
}).sort_values('Abs_Coefficient', ascending=False)

print("\nFeature Importance:")
print(coefficients.to_string(index=False))

# Check for overfitting
print(f"\nOverfitting Check (R² difference): {train_r2 - test_r2:.4f}")
if (train_r2 - test_r2) > 0.1:
    print("Warning: Potential overfitting detected!")
else:
    print("Model generalizes well to unseen data.")