import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Load data
df = pd.read_csv('kc_house_data.csv')

# Drop irrelevant columns
df.drop(['id', 'Unnamed: 0', 'date', 'long', 'zipcode', 'yr_built', 'yr_renovated', 'sqft_lot',
         'condition', 'sqft_above', 'sqft_basement', 'sqft_living15', 'sqft_lot15'], 
        axis=1, inplace=True)

# Define feature list and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data: 85% train, 15% test, with fixed random_state
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.85, random_state=1)

# Create and fit Ridge regression model with alpha=0.1
ridge_model = Ridge(alpha=0.1)
ridge_model.fit(X_train, y_train)

# Print coefficients (optional)
print("Ridge model coefficients:", ridge_model.coef_)
print("Ridge model intercept:", ridge_model.intercept_)