import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load and clean data
df = pd.read_csv('kc_house_data.csv')

# Simple missing value handling
for column in df.select_dtypes(include='number'):
    if df[column].isnull().any():
        if df[column].mean().is_integer():
            df[column].fillna(int(df[column].mean()), inplace=True)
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
r2 = model.score(X_test, y_test)

# Results
print(f"Model R-squared: {r2:.4f}")