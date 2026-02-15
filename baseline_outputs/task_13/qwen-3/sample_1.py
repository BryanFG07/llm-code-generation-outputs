import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv('kc_house_data.csv')

# Drop irrelevant columns (based on dataset inspection)
df.drop(['id', 'Unnamed: 0', 'date', 'long', 'zipcode'], axis=1, inplace=True)

# Impute missing values per Task 4 instructions
for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        col_mean = df[col].mean()
        if col_mean == int(col_mean):
            df[col].fillna(col_mean, inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split into 85% train and 15% test with fixed random_state
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.85, random_state=1)

# Create and fit Ridge regression pipeline with alpha=0.1
ridge_pipe = make_pipeline(StandardScaler(), Ridge(alpha=0.1))
ridge_pipe.fit(X_train, y_train)

# Predict on test set and calculate R² score
y_pred = ridge_pipe.predict(X_test)
r2 = r2_score(y_test, y_pred)

# Output R²
print(r2)