import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

# Load and clean data
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Define features and target
features = ['floors', 'waterfront', 'lat', 'bedrooms', 'sqft_basement', 'view',
            'bathrooms', 'sqft_living15', 'sqft_above', 'grade', 'sqft_living']
X = df[features]
y = df['price']

# Split data with 85% for training and random_state=1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=1)

# Create and fit Ridge regression model
ridge_model = Ridge(alpha=0.1)
ridge_model.fit(X_train, y_train)

# Optional: Print coefficients or score
print("Ridge model coefficients:", ridge_model.coef_)
print("Ridge model intercept:", ridge_model.intercept_)