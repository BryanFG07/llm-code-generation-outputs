import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

# Load data
df = pd.read_csv('kc_house_data.csv')

# Drop irrelevant columns
df.drop(['id', 'Unnamed: 0', 'date', 'long', 'zipcode'], axis=1, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split into 85% train and 15% test with fixed random_state
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.85, random_state=1)

# Create PolynomialFeatures object for degree=2
poly = PolynomialFeatures(degree=2, include_bias=False)

# Fit and transform training data
X_train_poly = poly.fit_transform(X_train)

# Transform test data using the same transformer
X_test_poly = poly.transform(X_test)

# Optional: Show shapes of transformed data
print("Training data shape after polynomial transformation:", X_train_poly.shape)
print("Test data shape after polynomial transformation:", X_test_poly.shape)